#include "models/qwen4/execution/forward.h"

#include "infernix/ops/causal_conv1d_silu.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/gated_delta_net.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/gdn_gating.h"
#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/ggml_rows.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/kv_cache_append.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/ple.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/recurrent_loop.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/top_logprobs.h"
#include "ops/offloaded_sparse_moe/cpu/miss_request.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/resident_moe.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rope.h"
#include "infernix/ops/rows.h"
#include "infernix/ops/scatter.h"
#include "infernix/ops/sigmoid_mul.h"
#include "infernix/ops/silu_mul.h"
#include "infernix/ops/speculative_round.h"

#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::qwen4::execution {
namespace {

std::int32_t dim(std::uint64_t v) { return static_cast<std::int32_t>(v); }

ops::offloaded_moe::ExpertActivation expert_activation(const TextConfig& c) {
    return c.moe.a16_experts ? ops::offloaded_moe::ExpertActivation::kA16 : ops::offloaded_moe::ExpertActivation::kA4;
}

void project(const Tensor& x, const LinearParameters& p, Tensor& out, WorkspaceArena& work, cudaStream_t s,
             ops::LinearRoutes routes) {
    if (p.is_ggml()) {
        ops::ggml_linear(x, p.ggml, out, p.input_perm, p.perm_block, work, s, routes);
        return;
    }
    ops::linear(x, p.weight, out, p.policy, work, s, routes);
}

// project() with the output's consecutive row ranges written to `parts` (split_rows's bits). A route
// that stores the ranges itself skips the complete output and its copy.
void project_rows(const Tensor& x, const LinearParameters& p, std::span<Tensor* const> parts, WorkspaceArena& work,
                  cudaStream_t s, ops::LinearRoutes routes) {
    if (p.is_ggml()) {
        std::int32_t rows = 0;
        for (const Tensor* part : parts) { rows += part->ne[0]; }
        auto scope       = work.scope();
        Tensor projected = work.alloc(DType::BF16, {rows, x.ne[1]});
        project(x, p, projected, work, s, routes);
        ops::split_rows(projected, parts, s);
        return;
    }
    ops::linear_rows(x, p.weight, parts, p.policy, work, s, routes);
}

// project_rows(x, first, first_parts) and project_rows(x, second, second_parts), two projections of one
// input, as one ops::linear_group (one launch where the pair has a composition) when neither is a GGUF
// import and both take the same policy.
void project_group(const Tensor& x, const LinearParameters& first, std::span<Tensor* const> first_parts,
                   ops::LinearRoutes first_routes, const LinearParameters& second,
                   std::span<Tensor* const> second_parts, ops::LinearRoutes second_routes, WorkspaceArena& work,
                   cudaStream_t s) {
    if (!first.is_ggml() && !second.is_ggml() && first.policy == second.policy) {
        ops::linear_group(x, first.weight, first_parts, first_routes, second.weight, second_parts, second_routes,
                          first.policy, work, s);
        return;
    }
    project_rows(x, first, first_parts, work, s, first_routes);
    project_rows(x, second, second_parts, work, s, second_routes);
}

// Token rows: BF16, or a GGUF import's IQ4_XS rows decoded exactly (an id outside the vocabulary
// writes kErrorTokenId to `error`).
void embed_tokens(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t s, std::uint32_t* error) {
    const DeviceFault fault{.word = error, .value = kErrorTokenId};
    if (table.layout == QuantLayout::GgmlRows) {
        ops::ggml_embedding(ids, table, out, s, fault);
    } else {
        ops::embedding(ids, table, out, s, fault);
    }
}

// FP32 logits of the text head (BF16, Q8 or a GGUF import's ggml rows) for the columns of x.
void text_head_logits(const Parameters& parameters, const Tensor& x, Tensor& logits, WorkspaceArena& work,
                      cudaStream_t s) {
    if (parameters.output_head_q8 && parameters.output_head_q8->is_ggml()) {
        ops::ggml_linear(x, parameters.output_head_q8->ggml, logits, nullptr, 0, work, s, ops::LinearRoutes::Exact);
    } else if (parameters.output_head_q8) {
        ops::projection_fp32(x, parameters.output_head_q8->weight, logits, s, ops::ProjectionFp32Route::Fast);
    } else {
        const Tensor* head[] = {&parameters.output_head};
        ops::projection_fp32(x, head, logits, s);
    }
}

// The shared expert's SiLU(gate) * up: one fused call for Q8 weights (gate and up stay FP32); BF16
// weights (recipe A) or LoRA-active layers project, split, add LoRA deltas and multiply.
void shared_swiglu(const Tensor& x, const LinearParameters& gate_up, Tensor& out, WorkspaceArena& work,
                   cudaStream_t s, ops::LinearRoutes routes,
                   const common::loop::LoraPairView* lora_gate = nullptr,
                   const common::loop::LoraPairView* lora_up   = nullptr) {
    const bool has_lora = lora_gate != nullptr || lora_up != nullptr;
    // Q8 (Dense8) at every width; BF16 (the bit-exact artifact) on its register-streamed route at decode
    // and verification widths, the tuned GEMM then SwiGLU beyond.
    if (!has_lora && (gate_up.weight.qtype == QType::Q8_G32_FP16 ||
                      (gate_up.weight.qtype == QType::BF16 && x.ne[1] <= 16))) {
        ops::linear_swiglu(x, gate_up.weight, out, gate_up.policy, work, s);
        return;
    }
    auto scope = work.scope();
    const std::int32_t I = out.ne[0], T = out.ne[1];
    Tensor gate = work.alloc(DType::BF16, {I, T});
    Tensor up   = work.alloc(DType::BF16, {I, T});
    if (gate_up.is_ggml() && gate_up.input_perm == nullptr) {
        // A GGUF import: the gate and up rows straight into their own tensors (no split copy).
        const std::int32_t bounds[] = {0, I, 2 * I};
        Tensor* parts[]             = {&gate, &up};
        ops::ggml_linear(x, ops::ggml_split_segments(gate_up.ggml, x.ne[0], bounds), parts, nullptr, 0, work, s, routes);
    } else {
        Tensor* parts[] = {&gate, &up};
        project_rows(x, gate_up, parts, work, s, routes);
    }
    if (lora_gate != nullptr) { ops::lora_add(x, lora_gate->a, lora_gate->b_eff, gate, work, s); }
    if (lora_up != nullptr) { ops::lora_add(x, lora_up->a, lora_up->b_eff, up, work, s); }
    ops::silu_mul(gate, up, out, s);
}

ops::GdnChunkArithmetic gdn_arithmetic_for(const Parameters& parameters) noexcept {
    for (const auto& layer : parameters.layers) {
        if (const auto* gdn = std::get_if<GdnParameters>(&layer.mixer)) {
            const LinearParameters& proj = gdn->projection;
            if (proj.is_ggml() || proj.weight.qtype == QType::BF16) {
                return ops::GdnChunkArithmetic::Fp16Accumulate;
            }
            if (proj.weight.qtype == QType::FP8_E4M3FN_ROW_BF16) {
                return ops::GdnChunkArithmetic::Compensated;
            }
            return ops::GdnChunkArithmetic::Exact;
        }
    }
    return ops::GdnChunkArithmetic::Exact;
}

} // namespace

ops::QsaGeometry qsa_geometry(const TextConfig& c) {
    return {.heads          = dim(c.attention.heads),
            .kv_heads       = dim(c.attention.kv_heads),
            .head_dim       = dim(c.attention.head_dim),
            .index_heads    = dim(c.qsa.index_heads),
            .index_head_dim = dim(c.qsa.index_head_dim),
            .rotary_dim     = dim(c.rope.rotary_dim),
            .budget         = dim(c.qsa.budget),
            .ratio          = dim(c.qsa.compress_ratio),
            .theta          = c.rope.theta,
            .eps            = c.rms_norm_eps,
            .yarn_factor    = c.rope.yarn_factor,
            .original_positions = dim(c.max_position_embeddings)};
}

Forward::Forward(const Parameters& parameters, DeviceContext& device, WorkspaceArena& work,
                 ForwardState state, ForwardKV kv, ForwardExperts experts, std::int32_t max_context)
    : parameters_(parameters), config_(parameters.model.config().text), device_(device), work_(work),
      state_(std::move(state)), kv_(std::move(kv)), experts_(std::move(experts)), max_context_(max_context),
      gdn_arithmetic_(gdn_arithmetic_for(parameters)),
      rope_(ops::prepare_rope(dim(config_.rope.rotary_dim), config_.rope.theta,
                              {config_.rope.yarn_factor, config_.max_position_embeddings})) {
    const auto& full_config = parameters_.model.config();
    if (state_.gdn == nullptr || state_.gdn->layer_count() != full_config.state_gdn_layers() ||
        state_.qsa_tails.size() != full_config.state_attention_layers() ||
        kv_.layers.size() != full_config.state_attention_layers() ||
        experts_.frames.size() != config_.num_hidden_layers) {
        throw std::invalid_argument("Qwen4 forward: state, KV or expert residency is incomplete");
    }
    if (experts_.split != nullptr) {
        const auto E   = static_cast<std::size_t>(config_.moe.experts);
        split_offsets_ = PinnedHostBuffer((E + 1) * sizeof(std::int32_t));
        split_columns_.assign(E, 0);
        split_cpu_.assign(E, 0);
        CUDA_CHECK(cudaEventCreateWithFlags(&split_ready_, cudaEventDisableTiming | cudaEventBlockingSync));
    }
    if (const auto& dflash2 = parameters_.model.config().dflash2) { draft_taps_ = dflash2->target_layer_ids; }
}

Forward::~Forward() {
    if (split_ready_ != nullptr) { (void)cudaEventDestroy(split_ready_); }
}

ops::LinearRoutes Forward::production_dense_routes() noexcept {
    return ops::LinearRoutes::Q8SlicedK | ops::LinearRoutes::Fp8A8Pair | ops::LinearRoutes::GgmlBf16Wide |
           ops::LinearRoutes::Q8HcSlicedK | ops::LinearRoutes::Bf16IndexMma;
}

ops::offloaded_moe::WideA16 Forward::wide_a16(const TextConfig& c) noexcept {
    if (c.ggml_experts) { return ops::offloaded_moe::WideA16::kGgmlBf16; }
    if (!c.exact_experts && c.moe.a16_experts) { return ops::offloaded_moe::WideA16::kA4Residual; }
    return ops::offloaded_moe::WideA16::kExact;
}

ops::LinearRoutes Forward::dense_routes() const noexcept {
    const ops::LinearRoutes routes = production_dense_routes();
    if (eager_chunk_) { return routes; }
    return static_cast<ops::LinearRoutes>(static_cast<std::uint8_t>(routes) &
                                          ~static_cast<std::uint8_t>(ops::LinearRoutes::GgmlBf16Wide));
}

std::size_t Forward::workspace_bytes(const TextConfig& c, std::int32_t columns, std::int32_t max_context,
                                     KvCacheStorage storage) {
    const auto wide = wide_a16(c);
    // The workspace a call of `columns` columns needs at its peak: the residual that lives across
    // the whole call plus the largest of the phases the call runs. Every phase below opens its own
    // scope on the arena and rolls back before a later phase allocates (embed, the PLE's scope
    // inside a layer, each hyper-connection mix's op scope, the GDN recurrence's chunk scratch, each
    // attention part's scope, the shared expert's gate/up scope, the finish's MTP sub-chunks and
    // head), so the peak is the residual plus a maximum, not a sum. One phase is the layer's own
    // frame: the arena is a bump allocator, so a layer's injects, mixes, its token mixer's tensors
    // and its MoE's buffers are all still live together when the shared expert runs — the widest
    // point of a GDN layer, which holds more rows than a QSA one at every width. The op scratch
    // terms stay the ops' own capacity queries; the projections take none on the native formats
    // (a GGUF import encodes its inputs, covered by the ggml terms).
    const std::size_t t = static_cast<std::size_t>(std::max(columns, 1));
    const std::size_t h = c.hidden_size, w = c.residual_width(), k = c.moe.top_k;
    const std::size_t s = c.hc.streams, rank = c.hc.rank, bf = 2;
    const auto align = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; }; // per allocation
    const auto plane = [align](std::size_t rows, std::size_t width, std::size_t bytes) {
        return align(rows * width * bytes);
    };
    const auto ggml = [align, t](std::int32_t input_rows) {
        return align(ops::ggml_linear_workspace_bytes(input_rows, dim(t)));
    };

    // A hyper-connection mix's op scope at `n` columns: the composed route's normalized, z (the
    // down rows with the injects), m and u planes — u only where the up+collapse fusion does not
    // serve the weights, and the fused narrow route's FP32 split-K partials — beside them, and a
    // GGUF import's encoding of its input columns.
    const auto mix_scope = [&](std::size_t n) {
        return plane(w, n, bf) + plane(w, n, bf) + plane(rank + s, n, bf) + plane(rank, n, bf) +
               plane(s * (rank + s), n, 4) + (c.ggml_weights ? ggml(dim(w)) : 0) + 5 * 256;
    };

    // The MoE's frame at `n` columns: the router logits, the routing, the dispatch, the routed
    // experts' outputs and workspace, the shared expert's product and output, its gate/up scope
    // (a composed weight format; Q8's fused swiglu allocates none) and the combine's y (a layer
    // walk's un-fused call; a fused inject keeps none).
    const auto moe = [&](std::size_t n) {
        const std::size_t e = k * n, jobs = std::min<std::size_t>(c.moe.experts, e);
        std::size_t bytes = plane(c.moe.experts + 1, n, 4) +          // the router logits
                            align((2 * k + 1) * n * 4) +              // the routing ids, weights, shared gate
                            ops::moe_dispatch_bytes(dim(c.moe.experts), dim(e)) + plane(h, e, bf) + // outputs
                            ops::moe_experts_workspace_bytes(dim(jobs), dim(e), dim(n), expert_activation(c),
                                                             wide, expert_geometry(c)) +
                            plane(c.moe.shared_intermediate, n, bf) + // the shared expert's product
                            plane(h, n, bf) +                          // and output
                            2 * plane(c.moe.shared_intermediate, n, bf) + // its gate/up scope
                            plane(h, n, bf);                           // the combine's y
        if (c.ggml_weights) { // the shared expert's projections encode their inputs
            bytes += ggml(dim(h)) + ggml(dim(c.moe.shared_intermediate));
        }
        return bytes + 10 * 256;
    };

    // embed: the token embedding's rows the stream expand reads.
    const std::size_t embed = plane(h, t, bf) + 256;

    // The PLE injection's scope (before the layer's mixes): the embedded rows, the projection's
    // split output, and the gated and normalized planes.
    const std::size_t ple = plane(c.ple.embed_dim, t, bf) + plane(w + h, t, bf) + plane(w, t, bf) +
                            plane(h, t, bf) + 2 * plane(w, t, bf) +
                            (c.ggml_weights ? ggml(dim(c.ple.embed_dim)) : 0) + 6 * 256;

    // One QSA block's attention at `n` columns: the projections' six outputs, the attend scope
    // (the exact route's normalized q and k, and the attention workspace the op's own query sizes)
    // and the output gate's projection.
    const auto qsa_part = [&](std::size_t n) {
        const std::size_t qw = c.attention.query_width(), kw = c.attention.key_width();
        const std::size_t ih = c.qsa.index_heads * c.qsa.index_head_dim, id = c.qsa.index_head_dim;
        return plane(qw, n, bf) * 2 +                    // q, gate
               plane(kw, n, bf) * 2 +                    // k, v
               plane(ih, n, bf) + plane(id, n, bf) +     // the index query and key
               plane(qw, n, bf) +                       // out
               plane(c.attention.heads * c.attention.head_dim, n, bf) + // the exact route's normalized q
               plane(kw, n, bf) +                       // and k (the attend scope's other rows)
               align(ops::qsa_attention_workspace_bytes(qsa_geometry(c), dim(n), max_context, storage)) +
               plane(h, n, bf) +                         // the output projection's y
               (c.ggml_weights ? ggml(dim(h)) : 0) + 9 * 256;
    };

    // A QSA layer's frame: the injects and the attention mix's x, the attention block (a mixed
    // call's parts attend in sequence, each in its own scope, so its widest part bounds them), the
    // mlp mix's x, and the MoE — all live together at the shared expert.
    const std::size_t qsa_layer = plane(s, t, 4) + plane(h, t, bf) + qsa_part(t) + plane(h, t, bf) +
                                  mix_scope(t) + moe(t);

    // A GDN layer's frame: the injects, the attention mix's x, the block's projections (qkv, z and
    // the control rows; the gates at wide calls; q, k, v and the recurrence's output rows), the
    // mixer's y, the mlp mix's x, and the MoE.
    const std::size_t gdn_before = // live while the recurrence's chunk scratch is carved
        plane(s, t, 4) + plane(h, t, bf) + plane(c.gdn.conv_channels(), t, bf) + plane(c.gdn.value_width(), t, bf) +
        plane(2 * c.gdn.value_heads, t, bf) + 2 * plane(c.gdn.value_heads, t, 4) +
        2 * plane(c.gdn.key_width(), t, bf) + 2 * plane(c.gdn.value_width(), t, bf);
    const std::size_t gdn_layer =
        std::max(gdn_before + align(ops::gated_delta_net_workspace_capacity_bytes(dim(c.gdn.key_heads),
                                                                                   dim(c.gdn.value_heads), 1,
                                                                                   dim(t))), // the recurrence
                 gdn_before + plane(c.gdn.value_width(), t, bf) +      // the normalized output rows
                     plane(h, t, bf) * 2 +                            // the mixer's y, the mlp mix's x
                     mix_scope(t) + moe(t)) +
        (c.ggml_weights ? ggml(dim(h)) + ggml(dim(c.gdn.value_width())) : 0); // the control/output encodings

    // finish: the MTP chunk's sub-chunk scope (rows and the block's own tensors at at most
    // kMtpChunkColumns columns; kv-only, so no MoE or head), or the head at the call's width (a
    // scored call's logit columns span it): the gathered columns, the final mix's scope and x, and
    // the head's rows.
    const std::size_t mtp_n = std::min(t, static_cast<std::size_t>(kMtpChunkColumns));
    const std::size_t mtp_chunk = 3 * plane(w, mtp_n, bf) + // rows, the block's hidden norm and residual
                                  3 * plane(h, mtp_n, bf) + // the embedding, its norm and projection
                                  plane(s, mtp_n, 4) + plane(h, mtp_n, bf) + // the injects, the mix's x
                                  qsa_part(mtp_n) + mix_scope(mtp_n) +
                                  (c.ggml_weights ? ggml(dim(h)) + ggml(dim(w)) : 0) + 11 * 256;
    const std::size_t head = plane(w, t, bf) + mix_scope(t) + 2 * plane(h, t, bf) +
                             (c.ggml_weights ? ggml(dim(w)) + ggml(dim(h)) : 0) + 4 * 256;

    const std::size_t phase = std::max({embed, ple, std::max(qsa_layer, gdn_layer), std::max(mtp_chunk, head)});
    // The residual that lives across the call, the largest phase, and the slack the op capacity
    // queries above already carry per allocation (256 B each) plus one lump.
    return plane(w, t, bf) + phase + (64ULL << 20);
}

std::size_t Forward::workspace_bytes(const Config& config, std::int32_t columns, std::int32_t max_context,
                                     KvCacheStorage storage) {
    std::size_t bytes = workspace_bytes(config.text, columns, max_context, storage);
    if (!config.loop_adapter) { return bytes; }
    const TextConfig& c = config.text;
    const auto& lc      = *config.loop_adapter;
    const std::size_t t = static_cast<std::size_t>(std::max(columns, 1));
    const std::size_t w = c.residual_width(), bf = 2;
    const auto align    = [](std::size_t n) { return (n + 255) / 256 * 256; };
    const auto plane    = [align](std::size_t rows, std::size_t width, std::size_t elem) {
        return align(rows * width * elem);
    };
    std::size_t extra = 2 * plane(w, t, bf); // anchor + m_prev
    if (lc.cd_omega != 0.0F && lc.cd_ref_first && lc.num_passes >= 3U) {
        extra += plane(w, t, bf); // s_0
    }
    if (!lc.mixer_core_exit) {
        extra += static_cast<std::size_t>(lc.core_len()) * plane(w, t, bf); // v1 layer_taps
    }
    std::size_t op_scratch = 0;
    if (lc.entry_rank > 0) {
        op_scratch = std::max(op_scratch, ops::recurrent_workspace_entry_workspace_bytes(
                                              dim(c.hc.streams), dim(c.hidden_size),
                                              dim(lc.entry_rank), dim(t)));
    }
    if (lc.mixer_rank > 0) {
        op_scratch = std::max(op_scratch, ops::recurrent_cross_pass_mixer_workspace_bytes(
                                              dim(c.hc.streams), dim(c.hidden_size),
                                              dim(lc.mixer_rank), dim(t)));
    }
    const std::size_t lora_scratch =
        lc.max_lora_rank > 0 ? 2 * ops::lora_add_workspace_bytes(dim(lc.max_lora_rank), dim(t)) : 0;
    return bytes + extra + op_scratch + lora_scratch + 16 * 256;
}

std::uint32_t Forward::virtual_layers() const noexcept {
    return parameters_.model.config().virtual_layers();
}

const common::loop::LoraPairView*
Forward::loop_lora(std::uint32_t pass, std::uint32_t physical_layer, LoopLoraSlot slot) const noexcept {
    if (parameters_.loop_adapter == nullptr) { return nullptr; }
    return parameters_.loop_adapter->lora(pass, physical_layer, static_cast<std::uint16_t>(slot));
}

void Forward::begin_call(const ForwardBatch& batch, const Tensor* logits) {
    const std::int32_t T = batch.ids.ne[0];
    if (batch.verify != nullptr && (batch.width < 2 || batch.verify->gdn.spec.width != batch.width ||
                                    batch.verify->gdn.spec.record_capacity < batch.batch)) {
        throw std::invalid_argument("Qwen4 forward: verification records do not match the call");
    }
    const ForwardPrefillPart* part = batch.prefill_part;
    if (part != nullptr &&
        (part->width <= 0 || part->rope_positions.ne[0] != part->width || part->rope_positions.ne[1] != 3 ||
         part->block_start_rope.ne[0] != 1 || part->block_start_rope.ne[1] != 3 || part->slots.ne[0] != 1 ||
         part->table_rows.ne[0] != 1 || part->host_slots.size() != 1 || batch.mtp_chunk != nullptr ||
         batch.vision != nullptr || (batch.verify == nullptr && batch.width != 1))) {
        throw std::invalid_argument("Qwen4 forward: the mixed call's prefill part is invalid");
    }
    const std::int32_t decode_columns = T - (part != nullptr ? part->width : 0);
    if (batch.batch <= 0 || batch.width <= 0 || batch.batch * batch.width != decode_columns ||
        (logits != nullptr && (logits->dtype != DType::FP32 || logits->ne[1] != batch.logit_columns.ne[0] ||
                               logits->ne[0] != dim(config_.vocab_size)))) {
        throw std::invalid_argument("Qwen4 forward: batch geometry is invalid");
    }
    if (batch.rope_positions.ne[0] != decode_columns || batch.rope_positions.ne[1] != 3 ||
        batch.block_start_rope.ne[0] != batch.batch || batch.block_start_rope.ne[1] != 3) {
        throw std::invalid_argument("Qwen4 forward: RoPE positions must be [T, 3] and block starts [batch, 3]");
    }
    const std::uint32_t vlayers = virtual_layers();
    for (const auto& events : batch.layer_waits) {
        if (!events.empty() && events.size() != vlayers + 1U) {
            throw std::invalid_argument("Qwen4 forward: layer waits do not match the layers");
        }
    }
    // Prefill chunks, forced tokens and mixed calls run eagerly; decode and verification rounds may
    // be captured.
    eager_chunk_ = part != nullptr || (batch.verify == nullptr && batch.width > 1);
    work_.reset();
}

void Forward::wait_layer(const ForwardBatch& batch, std::size_t entry) {
    for (const auto& events : batch.layer_waits) {
        if (!events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events[entry], 0)); }
    }
}

void Forward::run(const ForwardBatch& batch, Tensor& logits, const ForwardTap* tap) {
    begin_call(batch, &logits);
    const std::int32_t T = batch.ids.ne[0];
    const std::int32_t W = dim(config_.residual_width());
    Tensor residual = work_.alloc(DType::BF16, {W, T});
    embed(batch, residual);
    if (parameters_.loop_adapter == nullptr) {
        for (std::uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
            layer(l, batch, residual, tap);
        }
        finish(batch, residual, &logits);
        return;
    }

    const cudaStream_t s         = device_.stream;
    const std::int32_t H         = dim(config_.hidden_size);
    const std::int32_t S         = dim(config_.hc.streams);
    constexpr float kLoopNormEps = 1.0e-6F;

    const auto& full_cfg = parameters_.model.config();
    const auto& lc       = *full_cfg.loop_adapter;
    const auto& sched    = full_cfg.loop_schedule;
    const auto& adapter  = *parameters_.loop_adapter;

    Tensor anchor = work_.alloc(DType::BF16, {W, T});
    Tensor m_prev = work_.alloc(DType::BF16, {W, T});
    Tensor s_0;
    if (lc.cd_omega != 0.0F && lc.cd_ref_first && lc.num_passes >= 3U) {
        s_0 = work_.alloc(DType::BF16, {W, T});
    }
    std::vector<Tensor> layer_taps;
    if (!lc.mixer_core_exit) {
        layer_taps.reserve(lc.core_len());
        for (std::uint32_t i = 0; i < lc.core_len(); ++i) {
            layer_taps.push_back(work_.alloc(DType::BF16, {W, T}));
        }
    }

    const std::size_t n_steps = sched.steps.size();
    for (std::size_t v = 0; v < n_steps; ++v) {
        const auto& step = sched.steps[v];
        const std::uint32_t next_phys =
            (v + 1U < n_steps) ? sched.steps[v + 1U].physical_layer : ~std::uint32_t{0};

        if (step.run_workspace_entry) {
            const auto we = adapter.workspace_entry(step.pass - 1U);
            ops::recurrent_workspace_entry(anchor, m_prev, we.norm_s_w, we.norm_a_w, we.entry_a,
                                           we.entry_b, we.gs_eff, we.gm_eff, S, H, kLoopNormEps,
                                           lc.mul_ref_rms, residual, work_, s);
        }
        if (step.core_step >= 0) {
            if (const auto* mx = adapter.cross_pass_mixer(step.pass - 1U, step.physical_layer)) {
                const Tensor& prev_src =
                    lc.mixer_core_exit ? m_prev
                                       : layer_taps[static_cast<std::size_t>(step.core_step)];
                ops::recurrent_cross_pass_mixer(residual, prev_src, mx->norm_w, mx->mix_a,
                                                mx->mix_b, mx->g_eff, mx->dk_eff, S, H,
                                                kLoopNormEps, residual, work_, s);
            }
        }
        if (!lc.mixer_core_exit && step.physical_layer >= lc.core_start &&
            step.physical_layer < lc.core_end && !step.is_final_core_pass) {
            Tensor& tap_dst =
                layer_taps[static_cast<std::size_t>(step.physical_layer - lc.core_start)];
            CUDA_CHECK(cudaMemcpyAsync(tap_dst.data, residual.data, residual.bytes(),
                                       cudaMemcpyDeviceToDevice, s));
        }

        layer_step(step.virtual_layer, step.physical_layer, step.state_slot, step.pass, next_phys,
                   step.is_final_pass_for_layer, batch, residual, tap);

        if (step.save_anchor_after) {
            CUDA_CHECK(cudaMemcpyAsync(anchor.data, residual.data, residual.bytes(),
                                       cudaMemcpyDeviceToDevice, s));
        }
        if (step.save_mprev_after) {
            if (step.is_final_core_pass) {
                if (lc.cd_omega != 0.0F) {
                    const Tensor& ref = (s_0.data != nullptr) ? s_0 : m_prev;
                    ops::loop_cd_hidden(residual, ref, lc.cd_omega, S, H, lc.cd_global_rms,
                                        kLoopNormEps, residual, s);
                }
            } else {
                CUDA_CHECK(cudaMemcpyAsync(m_prev.data, residual.data, residual.bytes(),
                                           cudaMemcpyDeviceToDevice, s));
                if (step.pass == 0U && s_0.data != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(s_0.data, residual.data, residual.bytes(),
                                               cudaMemcpyDeviceToDevice, s));
                }
            }
        }
    }
    finish(batch, residual, &logits);
}

void Forward::embed(const ForwardBatch& batch, Tensor& residual) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = batch.ids.ne[0], H = dim(config_.hidden_size);
    auto scope = work_.scope();
    Tensor x0  = work_.alloc(DType::BF16, {H, T});
    embed_tokens(batch.ids, parameters_.token_embedding, x0, s, experts_.error);
    if (batch.vision != nullptr && batch.vision->columns.data != nullptr) {
        ops::scatter(batch.vision->embeddings, batch.vision->columns, x0, s);
    }
    ops::hyper_connection_expand(x0, dim(config_.hc.streams), residual, s);
}

void Forward::layer(std::uint32_t layer, const ForwardBatch& batch, Tensor& residual, const ForwardTap* tap) {
    const std::uint32_t next_phys =
        layer + 1U < config_.num_hidden_layers ? layer + 1U : ~std::uint32_t{0};
    layer_step(layer, layer, config_.compact_layer_indices[layer], 0U, next_phys, true, batch,
               residual, tap);
}

void Forward::layer_step(std::uint32_t virtual_layer, std::uint32_t physical_layer,
                         std::uint32_t state_slot, std::uint32_t pass,
                         std::uint32_t next_physical_layer, bool capture_tap,
                         const ForwardBatch& batch, Tensor& residual, const ForwardTap* tap) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = batch.ids.ne[0];
    const auto& block    = parameters_.layers[physical_layer];
    const std::uint32_t vlayers = virtual_layers();
    const auto tap_slot = [&](const std::vector<Tensor>* vec) -> Tensor* {
        if (vec == nullptr) { return nullptr; }
        if (vec->size() == vlayers) { return const_cast<Tensor*>(&vec->at(virtual_layer)); }
        if (!capture_tap) { return nullptr; }
        return const_cast<Tensor*>(&vec->at(physical_layer));
    };
    wait_layer(batch, virtual_layer);
    try {
        auto scope = work_.scope();
        if (block.ple && pass == 0U) { ple(*block.ple, residual, batch); }
        Tensor inject = work_.alloc(DType::FP32, {dim(config_.hc.streams), T});
        Tensor xa     = mix(block.attn_hc, residual, &inject);
        Tensor y      = mixer(physical_layer, state_slot, pass, batch, xa);
        Tensor xm     = mix(block.mlp_hc, residual, &inject, nullptr, &y);
        // The combine injects its output directly unless a tap records it.
        Tensor* moe_out_tap     = tap != nullptr ? tap_slot(tap->moe_outputs) : nullptr;
        const bool fused_inject = moe_out_tap == nullptr;
        Tensor ym = moe(block.moe, xm, physical_layer, pass, next_physical_layer,
                        tap != nullptr ? tap_slot(tap->routes) : nullptr, &batch, -1,
                        fused_inject ? &inject : nullptr, fused_inject ? &residual : nullptr);
        if (!fused_inject) { ops::hyper_connection_inject(ym, inject, residual, s); }
        if (tap != nullptr) {
            const std::pair<std::vector<Tensor>*, const Tensor*> copies[] = {
                {tap->mixer_inputs, &xa}, {tap->mixer_outputs, &y}, {tap->moe_inputs, &xm}, {tap->moe_outputs, &ym}};
            for (const auto& [targets, source] : copies) {
                Tensor* dst = tap_slot(targets);
                if (dst != nullptr &&
                    cudaMemcpyAsync(dst->data, source->data, source->bytes(),
                                    cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                    throw std::runtime_error("Qwen4 forward: block tap copy failed");
                }
            }
        }
    } catch (const std::exception& error) {
        throw std::runtime_error("qwen4/layers/" + std::to_string(physical_layer) + ": " + error.what());
    }
    if (capture_tap) {
        // A mixed call's decode rows end at its prefill part; each part's features are its last n columns.
        const ForwardPrefillPart* part = batch.prefill_part;
        const std::int32_t D           = residual.ne[1] - (part != nullptr ? part->width : 0);
        if (batch.draft_features.data != nullptr) {
            const std::int32_t n = batch.draft_features.ne[1];
            if (n > D) { throw std::invalid_argument("Qwen4 forward: DFlash2 features exceed the call"); }
            capture_draft_features(physical_layer, residual.slice(1, D - n, n), batch.draft_features);
        }
        if (part != nullptr && part->draft_features.data != nullptr) {
            const std::int32_t n = part->draft_features.ne[1];
            if (n > part->width) { throw std::invalid_argument("Qwen4 forward: DFlash2 features exceed the call"); }
            capture_draft_features(physical_layer, residual.slice(1, residual.ne[1] - n, n), part->draft_features);
        }
    }
    if (tap != nullptr) {
        if (Tensor* copy = tap_slot(tap->residuals)) {
            if (cudaMemcpyAsync(copy->data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, s) !=
                cudaSuccess) {
                throw std::runtime_error("Qwen4 forward: residual tap copy failed");
            }
        }
    }
}

void Forward::capture_draft_features(std::uint32_t layer, const Tensor& residual, const Tensor& features) {
    const auto& taps = draft_taps_;
    const auto it    = std::find(taps.begin(), taps.end(), layer);
    if (it == taps.end()) { return; }
    const std::int32_t H = dim(config_.hidden_size);
    if (features.ne[1] != residual.ne[1] || features.ne[0] != H * static_cast<std::int32_t>(taps.size())) {
        throw std::invalid_argument("Qwen4 forward: DFlash2 features do not match the residual");
    }
    Tensor out = features.slice(0, static_cast<std::int32_t>(it - taps.begin()) * H, H);
    ops::hyper_connection_stream_mean(residual, dim(config_.hc.streams), out, device_.stream);
}

Tensor Forward::mixer(std::uint32_t physical_layer, std::uint32_t state_slot, std::uint32_t pass,
                      const ForwardBatch& batch, const Tensor& xa) {
    const auto& block    = parameters_.layers[physical_layer];
    const std::int32_t T = batch.ids.ne[0];
    if (config_.layer_types[physical_layer] == MixerKind::Gdn) {
        return gdn(std::get<GdnParameters>(block.mixer), xa, state_slot, physical_layer, pass, batch);
    }
    // A verification call records the raw index keys for the tail commit.
    const ForwardPrefillPart* part = batch.prefill_part;
    const std::int32_t D           = part != nullptr ? T - part->width : T;
    const Tensor positions         = part != nullptr ? batch.positions.slice(0, 0, D) : batch.positions;
    const AttentionCall call{.layer       = kv_.layers.at(state_slot),
                             .tails       = state_.qsa_tails.at(state_slot),
                             .key_records = batch.verify != nullptr
                                                ? batch.verify->qsa_keys.slice(3, static_cast<std::int32_t>(state_slot), 1)
                                                      .view({dim(config_.qsa.index_head_dim), D})
                                                : Tensor{},
                             .update_tails     = batch.verify == nullptr,
                             .positions        = positions,
                             .rope_positions   = batch.rope_positions,
                             .block_start_rope = batch.block_start_rope,
                             .slots            = batch.slots,
                             .table_rows       = batch.table_rows,
                             .batch            = batch.batch,
                             .width            = batch.width};
    if (part == nullptr) {
        return attention(std::get<AttentionParameters>(block.mixer), xa, call, physical_layer, pass);
    }
    const Tensor prefill_positions = batch.positions.slice(0, D, part->width);
    const AttentionCall prefill{.layer            = kv_.layers.at(state_slot),
                                .tails            = state_.qsa_tails.at(state_slot),
                                .positions        = prefill_positions,
                                .rope_positions   = part->rope_positions,
                                .block_start_rope = part->block_start_rope,
                                .slots            = part->slots,
                                .table_rows       = part->table_rows,
                                .batch            = 1,
                                .width            = part->width};
    return attention(std::get<AttentionParameters>(block.mixer), xa, call, physical_layer, pass, &prefill);
}

void Forward::layer_mixer(std::uint32_t layer, const ForwardBatch& batch, Tensor& residual, Tensor& xm, Tensor& inject) {
    const auto& block    = parameters_.layers[layer];
    wait_layer(batch, layer);
    try {
        auto scope = work_.scope();
        if (block.ple) { ple(*block.ple, residual, batch); }
        Tensor xa = mix(block.attn_hc, residual, &inject);
        Tensor y  = mixer(layer, config_.compact_layer_indices[layer], 0U, batch, xa);
        (void)mix(block.mlp_hc, residual, &inject, &xm, &y);
    } catch (const std::exception& error) {
        throw std::runtime_error("qwen4/layers/" + std::to_string(layer) + ": " + error.what());
    }
}

void Forward::layer_moe(std::uint32_t layer, const ForwardBatch& batch, const Tensor& xm, const Tensor& inject,
                        Tensor& residual, std::int32_t route_columns) {
    const cudaStream_t s = device_.stream;
    const std::uint32_t next_phys =
        layer + 1U < config_.num_hidden_layers ? layer + 1U : ~std::uint32_t{0};
    try {
        auto scope = work_.scope();
        Tensor ym  = moe(parameters_.layers[layer].moe, xm, layer, 0U, next_phys, nullptr, &batch, route_columns);
        ops::hyper_connection_inject(ym, inject, residual, s);
    } catch (const std::exception& error) {
        throw std::runtime_error("qwen4/layers/" + std::to_string(layer) + ": " + error.what());
    }
}

std::size_t Forward::moe_workspace_bytes(const TextConfig& c, std::int32_t columns) {
    const std::size_t t = static_cast<std::size_t>(columns);
    const std::size_t h = c.hidden_size, k = c.moe.top_k;
    std::size_t bytes = (c.moe.experts + 1) * t * 4 + k * t * 8 + t * 4; // router logits, routing
    bytes += ops::moe_dispatch_bytes(dim(c.moe.experts), dim(k * t));
    bytes += h * k * t * 2 + ops::moe_experts_workspace_bytes(dim(c.moe.experts), dim(k * t), std::max(columns, 1),
                                                             expert_activation(c), wide_a16(c), expert_geometry(c));
    bytes += 2 * std::size_t(c.moe.shared_intermediate) * t * 2 * 3 + h * t * 2 * 2; // shared expert, y
    if (c.ggml_weights) { // the shared expert's projections encode their inputs
        bytes += ops::ggml_linear_workspace_bytes(dim(h), std::max(columns, 1)) +
                 ops::ggml_linear_workspace_bytes(dim(c.moe.shared_intermediate), std::max(columns, 1));
    }
    return bytes + (16ULL << 20); // alignment slack
}

void Forward::finish(const ForwardBatch& batch, Tensor& residual, Tensor* logits) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = batch.ids.ne[0], H = dim(config_.hidden_size), W = dim(config_.residual_width());
    if (batch.residual_out.data != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(batch.residual_out.data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, s));
    }
    wait_layer(batch, virtual_layers());
    if (batch.mtp_chunk != nullptr) {
        // The chunk's MTP cells from its live residuals, then its last residual becomes pending.
        const MtpChunk& chunk = *batch.mtp_chunk;
        const std::int32_t cells = (chunk.prepend ? 1 : 0) + chunk.columns;
        const std::size_t column = static_cast<std::size_t>(W) * 2;
        if (chunk.columns < 0 || chunk.columns > T || batch.batch != 1 ||
            (cells > 0 && (chunk.ids.ne[0] != cells || chunk.positions.ne[0] != cells ||
                           chunk.rope_positions == nullptr || chunk.block_start_rope == nullptr))) {
            throw std::invalid_argument("Qwen4 forward: MTP chunk does not match the call");
        }
        // Cell v is `saved` (v = 0 when prepending) or chunk column v - prepend; sub-chunks bound
        // the drafter's workspace.
        const std::int32_t first_column = chunk.prepend ? -1 : 0;
        for (std::int32_t begin = 0; begin < cells; begin += kMtpChunkColumns) {
            const std::int32_t n = std::min(kMtpChunkColumns, cells - begin);
            auto scope  = work_.scope();
            Tensor rows = work_.alloc(DType::BF16, {W, n});
            auto* out   = static_cast<std::byte*>(rows.data);
            std::int32_t from = first_column + begin;
            if (from < 0) {
                CUDA_CHECK(cudaMemcpyAsync(out, chunk.saved.data, column, cudaMemcpyDeviceToDevice, s));
                out += column;
                from = 0;
            }
            const std::int32_t rest = first_column + begin + n - from;
            if (rest > 0) {
                CUDA_CHECK(cudaMemcpyAsync(out, static_cast<const std::byte*>(residual.data) + column * from,
                                           column * rest, cudaMemcpyDeviceToDevice, s));
            }
            const std::int32_t k = begin / kMtpChunkColumns;
            MtpCall call{.residuals        = rows,
                         .ids              = chunk.ids.slice(0, begin, n),
                         .positions        = chunk.positions.slice(0, begin, n),
                         .rope_positions   = Tensor(chunk.rope_positions + 3 * static_cast<std::size_t>(begin),
                                                    DType::I32, {n, 3}),
                         .block_start_rope = Tensor(chunk.block_start_rope + 3 * static_cast<std::size_t>(k),
                                                    DType::I32, {1, 3}),
                         .slots            = batch.slots,
                         .table_rows       = batch.table_rows,
                         .batch            = 1,
                         .width            = n,
                         .kv_only          = true,
                         .vision           = chunk.vision != nullptr ? &chunk.vision[k] : nullptr};
            mtp_block(call, rows);
        }
        CUDA_CHECK(cudaMemcpyAsync(chunk.saved.data, static_cast<const std::byte*>(residual.data) + column * (T - 1),
                                   column, cudaMemcpyDeviceToDevice, s));
    }
    if (batch.head_residual_out.data != nullptr) {
        // The pre-LM-head residual of the call's last column (the MTP saved column's counterpart):
        // the zero-token resume's head_logits runs on exactly this state, so the resumed first
        // token reproduces the cold draw bit-for-bit.
        const std::size_t column = static_cast<std::size_t>(W) * 2;
        CUDA_CHECK(cudaMemcpyAsync(batch.head_residual_out.data,
                                   static_cast<const std::byte*>(residual.data) + column * (T - 1), column,
                                   cudaMemcpyDeviceToDevice, s));
    }
    if (logits == nullptr) { return; }
    auto scope = work_.scope();
    Tensor head;
    if (batch.logit_columns.ne[0] < T) {
        // Gather the logit columns before the final mix, so the head runs the mix at the
        // logit width — the same function at the same width head_logits runs — instead of
        // the call's full width: the hyper-connection mix routes by column count, and the
        // wide composed route differs from the narrow fused one in low bits, so a call's
        // logits would otherwise depend on the call's width.
        Tensor columns = work_.alloc(DType::BF16, {W, batch.logit_columns.ne[0]});
        ops::gather_columns(residual, batch.logit_columns, columns, s);
        head = mix(parameters_.final_mixer, columns, nullptr);
    } else {
        // At full width the old order stands: decode and verify rounds keep their kernels
        // byte-for-byte (gathering the whole residual would move the wider tensor instead).
        Tensor final_x = mix(parameters_.final_mixer, residual, nullptr);
        head           = work_.alloc(DType::BF16, {H, batch.logit_columns.ne[0]});
        ops::gather_columns(final_x, batch.logit_columns, head, s);
    }
    text_head_logits(parameters_, head, *logits, work_, s);
}

void Forward::head_logits(const Tensor& residuals, Tensor& logits) {
    if (residuals.dtype != DType::BF16 || residuals.ne[0] != dim(config_.residual_width()) ||
        logits.dtype != DType::FP32 || logits.ne[0] != dim(config_.vocab_size) ||
        logits.ne[1] != residuals.ne[1]) {
        throw std::invalid_argument(
            "Qwen4 forward: head logits need BF16 [S*H, n] residuals and FP32 [V, n] logits");
    }
    work_.reset();
    auto scope           = work_.scope();
    const Tensor final_x = mix(parameters_.final_mixer, residuals, nullptr);
    text_head_logits(parameters_, final_x, logits, work_, device_.stream);
}

Tensor Forward::mix(const HyperConnectionParameters& p, const Tensor& residual, Tensor* inject, Tensor* into,
                    const Tensor* pending) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = residual.ne[1], H = dim(config_.hidden_size);
    const std::int32_t S = dim(config_.hc.streams), rank = dim(config_.hc.rank);
    Tensor x = into != nullptr ? *into : work_.alloc(DType::BF16, {H, T});
    const auto policy = p.down.policy;
    if (pending != nullptr) {
        // `pending` (a mixer's output) joins the residual with the injects in `inject` first.
        Tensor updated = residual; // updated in place
        ops::hyper_connection_inject_mix(*pending, *inject, updated, p.norm, p.down.weight, p.up.weight, policy, S,
                                         rank, config_.rms_norm_eps, x, p.combine ? inject : nullptr, work_, s,
                                         dense_routes());
        return x;
    }
    ops::hyper_connection_mix(residual, p.norm, p.down.weight, p.up.weight, policy, S, rank, config_.rms_norm_eps, x,
                              p.combine ? inject : nullptr, work_, s, dense_routes());
    return x;
}

void Forward::ple(const PleParameters& p, Tensor& residual, const ForwardBatch& batch) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = residual.ne[1], W = residual.ne[0], H = dim(config_.hidden_size);
    auto scope = work_.scope();
    if (const NgramRowGate* gate = batch.ngram_gate) {
        // ple_embed is a plain launch (no PDL), so stream order holds it behind the copy. A host that
        // never publishes fails the round through the error word, and the stream drains.
        const DeviceFault fault{.word = experts_.error, .value = config_.ple.layer << 16U | kErrorRowGateTimeout};
        upload_pinned_when(batch.ngram_rows.data, gate->pinned_rows, batch.ngram_rows.bytes(), gate->ready,
                           gate->expected, gate->wait_stats, gate->wait_row, fault, s);
    }
    const NgramRowFormat format = batch.ngram_format.value_or(config_.ple.table.format);
    Tensor e;
    if (format == NgramRowFormat::Bf16) {
        // BF16 rows are the embedding itself: rows [W, heads] of a column are e[h * W + j] (ple_embed's
        // order), so the rows are read in place.
        if (batch.ngram_rows.ne[0] != 2 * dim(config_.ple.head_width())) {
            throw std::invalid_argument("Qwen4 forward: BF16 n-gram rows must be 2 x head width bytes");
        }
        e = Tensor(batch.ngram_rows.data, DType::BF16, {dim(config_.ple.embed_dim), T});
    } else {
        e = work_.alloc(DType::BF16, {dim(config_.ple.embed_dim), T});
        if (format == NgramRowFormat::Iq4Nl) {
            ops::ple_embed_iq4_nl(batch.ngram_rows, e, s);
        } else {
            const Tensor& scale = batch.ngram_scale.data != nullptr ? batch.ngram_scale : p.ngram_scale;
            if (scale.data == nullptr) {
                throw std::invalid_argument("Qwen4 forward: FP8 n-gram rows need their table's scale");
            }
            ops::ple_embed(batch.ngram_rows, scale, e, s);
        }
    }
    Tensor kv = work_.alloc(DType::BF16, {W + H, T});
    project(e, p.projection, kv, work_, s, ops::LinearRoutes::Exact);
    Tensor key = work_.alloc(DType::BF16, {W, T});
    Tensor value = work_.alloc(DType::BF16, {H, T});
    Tensor* parts[] = {&key, &value};
    ops::split_rows(kv, parts, s);
    Tensor gated      = work_.alloc(DType::BF16, {W, T});
    // A verification call records the convolution inputs for its commit and leaves the history.
    const ForwardPrefillPart* part = batch.prefill_part;
    Tensor normalized = batch.verify != nullptr && part == nullptr ? batch.verify->ple_inputs.view({W, T})
                                                                   : work_.alloc(DType::BF16, {W, T});
    ops::ple_gate(key, value, residual, p.key_norm, p.query_norm, p.conv_norm, dim(config_.hc.streams),
                  config_.rms_norm_eps, gated, normalized, s);
    if (part == nullptr) {
        ops::ple_conv_inject(gated, normalized, p.convolution, dim(config_.ple.conv_dilation), state_.ple_conv,
                             batch.slots, batch.verify != nullptr ? Tensor{} : batch.slots, residual, s);
        return;
    }
    // A mixed call: the decode rows' convolution (and their verification record), then the prefill
    // row's, each over its own columns.
    const std::int32_t D = T - part->width;
    if (batch.verify != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(batch.verify->ple_inputs.data, normalized.data,
                                   static_cast<std::size_t>(W) * D * 2, cudaMemcpyDeviceToDevice, s));
    }
    Tensor decode_residual = residual.slice(1, 0, D), prefill_residual = residual.slice(1, D, part->width);
    ops::ple_conv_inject(gated.slice(1, 0, D), normalized.slice(1, 0, D), p.convolution,
                         dim(config_.ple.conv_dilation), state_.ple_conv, batch.slots,
                         batch.verify != nullptr ? Tensor{} : batch.slots, decode_residual, s);
    ops::ple_conv_inject(gated.slice(1, D, part->width), normalized.slice(1, D, part->width), p.convolution,
                         dim(config_.ple.conv_dilation), state_.ple_conv, part->slots, part->slots,
                         prefill_residual, s);
}

Tensor Forward::gdn(const GdnParameters& p, const Tensor& x, std::uint32_t index,
                    std::uint32_t physical_layer, std::uint32_t pass, const ForwardBatch& batch) {
    const cudaStream_t s = device_.stream;
    const auto& g        = config_.gdn;
    const std::int32_t T = x.ne[1], H = dim(config_.hidden_size);
    const std::int32_t C = dim(g.conv_channels()), KW = dim(g.key_width()), VW = dim(g.value_width());
    const std::int32_t NV = dim(g.value_heads), NK = dim(g.key_heads), DK = dim(g.key_head_dim),
                       DV = dim(g.value_head_dim);
    const auto* lora_qkv = loop_lora(pass, physical_layer, LoopLoraSlot::GdnQkv);
    const auto* lora_z   = loop_lora(pass, physical_layer, LoopLoraSlot::GdnZ);
    const auto* lora_a   = loop_lora(pass, physical_layer, LoopLoraSlot::GdnA);
    const auto* lora_b   = loop_lora(pass, physical_layer, LoopLoraSlot::GdnB);
    const auto* lora_out = loop_lora(pass, physical_layer, LoopLoraSlot::GdnOut);
    // A verification call projects its convolution inputs straight into the replay records (a
    // mixed call copies its decode rows' columns there).
    const ForwardPrefillPart* part = batch.prefill_part;
    ops::GdnReplayRecordLayer records;
    if (batch.verify != nullptr) { records = batch.verify->gdn.layer(static_cast<std::int32_t>(index), batch.batch); }
    // gdn-conv-fused: a decode call's Q8 projection runs the causal convolution in its epilogue, from
    // the FP32 projection rather than its BF16 rounding. Verification, prefill, mixed, and LoRA-active
    // calls stay composed so LoRA deltas are added to qkv before causal_conv1d_silu.
    const bool decode     = batch.verify == nullptr && batch.width <= 1 && part == nullptr;
    const bool fused_conv = decode && p.projection.weight.qtype == QType::Q8_G32_FP16 && lora_qkv == nullptr;
    Tensor qkv;
    if (!fused_conv) {
        qkv = batch.verify != nullptr && part == nullptr ? records.conv.view({C, T}) : work_.alloc(DType::BF16, {C, T});
    }
    Tensor z  = work_.alloc(DType::BF16, {VW, T});
    Tensor ab = work_.alloc(DType::BF16, {2 * NV, T}); // the control projection: a's rows, then b's
    Tensor q, k, v;
    const bool ggml = p.projection.is_ggml() && p.projection.input_perm == nullptr;
    if (fused_conv) {
        q = work_.alloc(DType::BF16, {KW, T});
        k = work_.alloc(DType::BF16, {KW, T});
        v = work_.alloc(DType::BF16, {VW, T});
        auto layer          = state_.gdn->layer_view(index);
        const Tensor x_rows = x.view({H, 1, T});
        Tensor q_rows = q.view({KW, 1, T}), k_rows = k.view({KW, 1, T}), v_rows = v.view({VW, 1, T}),
               z_rows = z.view({VW, 1, T});
        ops::gdn_input_proj_conv_snapshot(x_rows, p.projection.weight, p.convolution, layer.conv, batch.slots,
                                          batch.slots, q_rows, k_rows, v_rows, z_rows, dense_routes(), s);
        project(x, p.control, ab, work_, s, ops::LinearRoutes::Exact);
    } else if (ggml && p.control.is_ggml() && p.control.input_perm == nullptr) {
        // A GGUF import's two projections of x in one call (one encoding of x), each part written to
        // its own tensor.
        std::vector<ops::GgmlSegment> segments = p.projection.ggml;
        for (ops::GgmlSegment segment : p.control.ggml) {
            segment.out_offset += C + VW;
            segments.push_back(segment);
        }
        const std::int32_t bounds[] = {0, C, C + VW, C + VW + 2 * NV};
        Tensor* parts[]             = {&qkv, &z, &ab};
        ops::ggml_linear(x, ops::ggml_split_segments(segments, x.ne[0], bounds), parts, nullptr, 0, work_, s,
                         dense_routes());
    } else {
        if (ggml) {
            // A GGUF import's projection (its control projection BF16): qkv and z in their own tensors.
            const std::int32_t bounds[] = {0, C, C + VW};
            Tensor* parts[]             = {&qkv, &z};
            ops::ggml_linear(x, ops::ggml_split_segments(p.projection.ggml, x.ne[0], bounds), parts, nullptr, 0, work_, s,
                             dense_routes());
        } else if (p.projection.weight.qtype == QType::Q8_G32_FP16) {
            // Q8 (Dense8): the projection writes q/k/v and z to their destinations itself.
            ops::gdn_input_proj(x, p.projection.weight, qkv, z, s, dense_routes());
        } else {
            Tensor* parts[]    = {&qkv, &z};
            Tensor* ab_parts[] = {&ab};
            project_group(x, p.projection, parts, dense_routes(), p.control, ab_parts, ops::LinearRoutes::Exact, work_,
                          s);
        }
        if (ggml || p.projection.weight.qtype == QType::Q8_G32_FP16) {
            project(x, p.control, ab, work_, s, ops::LinearRoutes::Exact);
        }
    }
    if (lora_qkv != nullptr) { ops::lora_add(x, lora_qkv->a, lora_qkv->b_eff, qkv, work_, s); }
    if (lora_z != nullptr) { ops::lora_add(x, lora_z->a, lora_z->b_eff, z, work_, s); }
    if (lora_a != nullptr) {
        Tensor a_view = ab.slice(0, 0, NV);
        ops::lora_add(x, lora_a->a, lora_a->b_eff, a_view, work_, s);
    }
    if (lora_b != nullptr) {
        Tensor b_view = ab.slice(0, NV, NV);
        ops::lora_add(x, lora_b->a, lora_b->b_eff, b_view, work_, s);
    }
    // A one-row pure verification call of at most kGdnReplayConvMaxWidth columns evaluates its
    // convolution and gates inside the recurrence (gated_delta_net_replay_record_conv, the same
    // bits as the composed kernels below). DFlash2 and MTP verify at most 8 columns; wider
    // verifications (n-gram, wide trees), mixed calls and multi-row verification keep the composed
    // path — on this GPU the fused kernel's redundant convolution reads scale with the row count
    // and it measured slower from two rows up, while at one row it measured faster at every width
    // (design §11.6).
    const bool replay_conv = batch.verify != nullptr && part == nullptr && batch.batch == 1 &&
                             batch.width <= ops::kGdnReplayConvMaxWidth && NK == 16 && NV == 48 &&
                             DK == 128 && DV == 128;
    // Verification and prefill chunks evaluate the gates once for their recurrence; decode evaluates
    // them inside the recurrent update, except a GGUF import's (its third input holds A itself), whose
    // decode takes them from gdn_gating_direct too. A mixed call's prefill part needs them.
    Tensor gate, beta;
    if (!replay_conv && (batch.verify != nullptr || batch.width > 1 || g.a_direct || part != nullptr)) {
        gate = work_.alloc(DType::FP32, {NV, T});
        beta = work_.alloc(DType::FP32, {NV, T});
        if (g.a_direct) {
            ops::gdn_gating_direct(ab.slice(0, 0, NV), ab.slice(0, NV, NV), p.a_log, p.dt_bias, gate, beta, s);
        } else {
            ops::gdn_gating(ab.slice(0, 0, NV), ab.slice(0, NV, NV), p.a_log, p.dt_bias, gate, beta, s);
        }
    }

    if (!fused_conv && !replay_conv) {
        q = work_.alloc(DType::BF16, {KW, T});
        k = work_.alloc(DType::BF16, {KW, T});
        v = work_.alloc(DType::BF16, {VW, T});
    }
    Tensor o = work_.alloc(DType::BF16, {DV, NV, T});
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(DK)));
    // The recurrence of one part: `rows` sequences of `width` positions in columns [first, first + n).
    const auto recur = [&](std::int32_t first, std::int32_t rows, std::int32_t width, bool verify, const Tensor& slots,
                           std::span<const std::int32_t> host_slots) {
        const std::int32_t n = rows * width;
        const bool whole     = first == 0 && n == T;
        const auto cols      = [&](const Tensor& t, int d) { return whole || t.data == nullptr ? t : t.slice(d, first, n); };
        Tensor pq = cols(q, 1), pk = cols(k, 1), pv = cols(v, 1), pqkv = cols(qkv, 1), po = cols(o, 2);
        Tensor pgate = cols(gate, 1), pbeta = cols(beta, 1);
        if (verify) {
            // Speculative verification: the convolution and recurrence run from the live states
            // without changing them, and the recurrence's inputs are recorded for the commit fold.
            const std::int32_t Wd = width, B = rows;
            auto layer = state_.gdn->layer_view(index);
            if (replay_conv) {
                // The whole call is one verification (part == nullptr): the fused record kernel
                // evaluates the convolution and gates itself, from the records' conv inputs and the
                // control projection, without materializing q, k, v, g or beta.
                Tensor o_rows = po.view({DV, NV, Wd, B});
                ops::gated_delta_net_replay_record_conv(pqkv.view({C, Wd, B}), p.convolution, layer.conv,
                                                        ab.slice(0, 0, NV), ab.slice(0, NV, NV), p.a_log,
                                                        p.dt_bias, g.a_direct, scale, layer.recurrent, slots,
                                                        records.key, records.value, records.gate, o_rows, s);
                return;
            }
            ops::causal_conv1d_silu_from_states_split(pqkv.view({C, Wd, B}), p.convolution, layer.conv, slots, pq, pk,
                                                      pv, s);
            Tensor o_rows = po.view({DV, NV, Wd, B});
            ops::gated_delta_net_replay_record(pq.view({DK, NK, Wd, B}), pk.view({DK, NK, Wd, B}),
                                               pv.view({DV, NV, Wd, B}), pgate.view({NV, Wd, B}),
                                               pbeta.view({NV, Wd, B}), scale, layer.recurrent, Tensor{}, slots,
                                               records.key, records.value, records.gate, o_rows, s);
        } else if (width > 1) {
            // One sequence of several positions (a prefill chunk): chunked recurrence.
            if (rows != 1) { throw std::invalid_argument("Qwen4 GDN: multi-position calls hold one sequence"); }
            if (host_slots.empty()) { throw std::invalid_argument("Qwen4 GDN: missing host slot"); }
            const std::int32_t slot = host_slots[0];
            Tensor conv_state = state_.gdn->conv_slot(index, slot);
            ops::causal_conv1d_silu_split(pqkv, p.convolution, conv_state, conv_state, pq, pk, pv, s);
            Tensor state = state_.gdn->recurrent_slot(index, slot);
            ops::gated_delta_net(pq.view({DK, NK, n}), pk.view({DK, NK, n}), pv.view({DV, NV, n}), pgate, pbeta, scale,
                                 /*normalize_qk=*/true, work_, state, state, po, device_.execution_view(),
                                 gdn_arithmetic_);
        } else {
            // One position per sequence (decode): the recurrent update with device-chosen slots.
            auto layer = state_.gdn->layer_view(index);
            if (!fused_conv) {
                ops::causal_conv1d_silu_snapshot_split(pqkv.view({C, 1, n}), p.convolution, layer.conv, Tensor{},
                                                       slots, slots, pq, pk, pv, s);
            }
            Tensor o_batch = po.view({DV, NV, 1, n});
            if (g.a_direct) {
                ops::gated_delta_net_batch_update(pq.view({DK, NK, 1, n}), pk.view({DK, NK, 1, n}),
                                                  pv.view({DV, NV, 1, n}), pgate.view({NV, 1, n}),
                                                  pbeta.view({NV, 1, n}), scale, /*normalize_qk=*/true,
                                                  layer.recurrent, slots, slots, o_batch, s);
            } else {
                // The gates are evaluated inside the update from the control projection (no gdn_gating kernel).
                ops::gated_delta_net_batch_update_gating(pq.view({DK, NK, 1, n}), pk.view({DK, NK, 1, n}),
                                                         pv.view({DV, NV, 1, n}), cols(ab.slice(0, 0, NV), 1),
                                                         cols(ab.slice(0, NV, NV), 1), p.a_log, p.dt_bias, scale,
                                                         /*normalize_qk=*/true, layer.recurrent, slots, slots, o_batch,
                                                         s);
            }
        }
    };
    if (part == nullptr) {
        recur(0, batch.batch, batch.width, batch.verify != nullptr, batch.slots, batch.host_slots);
    } else {
        // A mixed call: the decode rows (their verification record copied from the call's inputs),
        // then the prefill row.
        const std::int32_t D = T - part->width;
        if (batch.verify != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(records.conv.data, qkv.data, static_cast<std::size_t>(C) * D * 2,
                                       cudaMemcpyDeviceToDevice, s));
        }
        recur(0, batch.batch, batch.width, batch.verify != nullptr, batch.slots, batch.host_slots);
        recur(D, 1, part->width, false, part->slots, part->host_slots);
    }
    Tensor normed      = work_.alloc(DType::BF16, {DV, NV * T});
    const Tensor rows  = o.view({DV, NV * T});
    const Tensor gates = z.view({DV, NV * T});
    ops::gated_rmsnorm(rows, p.norm, gates,
                       g.output_gate == GateActivation::Sigmoid ? ops::RmsGate::Sigmoid : ops::RmsGate::Silu,
                       config_.rms_norm_eps, normed, device_.execution_view().on_stream(s));
    Tensor y = work_.alloc(DType::BF16, {H, T});
    project(normed.view({VW, T}), p.output, y, work_, s, dense_routes());
    if (lora_out != nullptr) {
        ops::lora_add(normed.view({VW, T}), lora_out->a, lora_out->b_eff, y, work_, s);
    }
    return y;
}

Tensor Forward::attention(const AttentionParameters& p, const Tensor& x, const AttentionCall& call,
                          std::uint32_t physical_layer, std::uint32_t pass,
                          const AttentionCall* prefill) {
    const cudaStream_t s = device_.stream;
    const auto& a        = config_.attention;
    const std::int32_t T = x.ne[1], H = dim(config_.hidden_size);
    const std::int32_t QW = dim(a.query_width()), KW = dim(a.key_width()), D = dim(a.head_dim);
    const std::int32_t IH = dim(config_.qsa.index_heads), ID = dim(config_.qsa.index_head_dim);
    const std::int32_t index_rows = IH * ID + ID;
    Tensor q = work_.alloc(DType::BF16, {D, dim(a.heads), T});
    Tensor gate = work_.alloc(DType::BF16, {QW, T});
    Tensor k = work_.alloc(DType::BF16, {D, dim(a.kv_heads), T});
    Tensor v = work_.alloc(DType::BF16, {D, dim(a.kv_heads), T});
    Tensor iq = work_.alloc(DType::BF16, {ID, IH, T});
    Tensor ik = call.key_records.data != nullptr && prefill == nullptr ? call.key_records.view({ID, T})
                                                                       : work_.alloc(DType::BF16, {ID, T});
    const bool ggml = p.projection.is_ggml() && p.projection.input_perm == nullptr &&
                      (!p.index_projection || (p.index_projection->is_ggml() && p.index_projection->input_perm == nullptr));
    if (ggml) {
        // A GGUF import: the projection and the index projection of x in one call (one encoding of
        // x), each part written to its own tensor.
        std::vector<ops::GgmlSegment> segments = p.projection.ggml;
        if (p.index_projection) {
            for (ops::GgmlSegment segment : p.index_projection->ggml) {
                segment.out_offset += 2 * QW + 2 * KW;
                segments.push_back(segment);
            }
        }
        Tensor qf = q.view({QW, T}), kf = k.view({KW, T}), vf = v.view({KW, T}), iqf = iq.view({IH * ID, T});
        const std::int32_t bounds[] = {0, QW, 2 * QW, 2 * QW + KW, 2 * QW + 2 * KW, 2 * QW + 2 * KW + IH * ID,
                                       2 * QW + 2 * KW + index_rows};
        Tensor* parts[] = {&qf, &gate, &kf, &vf, &iqf, &ik};
        ops::ggml_linear(x, ops::ggml_split_segments(segments, x.ne[0], bounds), parts, nullptr, 0, work_, s,
                         dense_routes());
    } else {
        Tensor qf = q.view({QW, T}), kf = k.view({KW, T}), vf = v.view({KW, T}), iqf = iq.view({IH * ID, T});
        if (p.index_projection) {
            Tensor* parts[]       = {&qf, &gate, &kf, &vf};
            Tensor* index_parts[] = {&iqf, &ik};
            project_group(x, p.projection, parts, dense_routes(), *p.index_projection, index_parts, dense_routes(),
                          work_, s);
        } else {
            Tensor* parts[] = {&qf, &gate, &kf, &vf, &iqf, &ik};
            project_rows(x, p.projection, parts, work_, s, dense_routes());
        }
    }
    const auto* lora_q = loop_lora(pass, physical_layer, LoopLoraSlot::AttnQ);
    const auto* lora_k = loop_lora(pass, physical_layer, LoopLoraSlot::AttnK);
    const auto* lora_v = loop_lora(pass, physical_layer, LoopLoraSlot::AttnV);
    const auto* lora_o = loop_lora(pass, physical_layer, LoopLoraSlot::AttnO);
    if (lora_q != nullptr) {
        Tensor qf = q.view({QW, T});
        if (lora_q->is_split()) {
            ops::lora_add_pair(x, lora_q->a, lora_q->b_eff, lora_q->b_eff_split, qf, gate, work_, s);
        } else {
            ops::lora_add(x, lora_q->a, lora_q->b_eff, qf, work_, s);
        }
    }
    if (lora_k != nullptr) {
        Tensor kf = k.view({KW, T});
        ops::lora_add(x, lora_k->a, lora_k->b_eff, kf, work_, s);
    }
    if (lora_v != nullptr) {
        Tensor vf = v.view({KW, T});
        ops::lora_add(x, lora_v->a, lora_v->b_eff, vf, work_, s);
    }
    if (prefill != nullptr && call.key_records.data != nullptr) {
        // A mixed verification call: its decode rows' raw index keys lead the call's columns.
        CUDA_CHECK(cudaMemcpyAsync(call.key_records.data, ik.data, call.key_records.bytes(), cudaMemcpyDeviceToDevice, s));
    }
    const std::int32_t KVH = dim(a.kv_heads);
    const ops::QsaGeometry geometry = qsa_geometry(config_);
    Tensor out = call.kv_only ? Tensor{} : work_.alloc(DType::BF16, {D, dim(a.heads), T});
    // One part's preparation (K/V append, pooled keys, Q and index query) and attention over the
    // call's columns [first, first + c.batch * c.width).
    const auto attend = [&](const AttentionCall& c, std::int32_t first) -> bool {
        auto scope           = work_.scope();
        const std::int32_t n = c.batch * c.width;
        const bool whole     = first == 0 && n == T;
        const auto cols      = [&](const Tensor& t, int d) { return whole ? t : t.slice(d, first, n); };
        Tensor pq = cols(q, 2), pk = cols(k, 2), pv = cols(v, 2), piq = cols(iq, 2), pik = cols(ik, 1);
        // The vector-quantized storages' exact window is addressed by the sequences' state slots.
        ops::QsaKVLayer layer = c.layer;
        if (layer.kv.window.present()) { layer.kv.window.slots = c.slots; }
        const bool vq = layer.kv.storage == KvCacheStorage::Vq2 || layer.kv.storage == KvCacheStorage::Q4KeyVq2Value;
        const ops::QsaBatch qsa_batch{.block_tables     = kv_.block_tables,
                                      .table_rows       = c.table_rows,
                                      .positions        = c.positions,
                                      .tail_slots       = c.slots,
                                      .rope_positions   = c.rope_positions,
                                      .block_start_rope = c.block_start_rope,
                                      .batch            = c.batch,
                                      .width            = c.width,
                                      .update_tails     = c.update_tails};
        // qsa-prepare-fused: every call (decode, verification, prefill and MTP chunks alike, so a
        // position's stored K and pooled keys do not depend on which route wrote them, as Replay and
        // prefix-cache equivalence require) normalizes and rotates Q, K, the index query and the
        // pooled keys and appends K/V and the tails in one kernel, FP32 from the projection rows into
        // the cache codec. Q and the index query are prepared in place.
        Tensor qn = pq;
        ops::QsaAppend append{};
        if (ops::qsa_prepare_supports(layer.kv.storage)) {
            const ops::QsaPrepareInputs inputs{.q = pq, .k = pk, .v = pv, .index_q = piq, .index_k = pik};
            const ops::QsaPrepareNorms norms{.query       = p.query_norm,
                                             .key         = p.key_norm,
                                             .index_query = p.index_query_norm,
                                             .index_key   = p.index_key_norm};
            Tensor q_out  = c.kv_only ? Tensor{} : pq;
            Tensor iq_out = c.kv_only ? Tensor{} : piq;
            ops::qsa_prepare(inputs, norms, c.tails, layer, qsa_batch, geometry, q_out, iq_out, s);
            if (c.kv_only) { return false; }
        } else {
            qn        = work_.alloc(DType::BF16, {D, dim(a.heads), n});
            Tensor kn = work_.alloc(DType::BF16, {D, dim(a.kv_heads), n});
            {
                Tensor qn_rows = qn.view({D, dim(a.heads) * n});
                Tensor kn_rows = kn.view({D, dim(a.kv_heads) * n});
                ops::rmsnorm(pq.view({D, dim(a.heads) * n}), p.query_norm, config_.rms_norm_eps, true, qn_rows, s);
                ops::rmsnorm(pk.view({D, dim(a.kv_heads) * n}), p.key_norm, config_.rms_norm_eps, true, kn_rows, s);
            }
            ops::rope(c.rope_positions, rope_, qn, kn, device_.execution_view().on_stream(s));

            // Append K/V of every sequence through its device-chosen table row, then the pooled index
            // keys. qsa_attention appends the vector-quantized storages' K/V itself (a wide call stages
            // its window rows); a K/V-only call appends here.
            append = ops::QsaAppend{.k = kn.view({D, KVH, c.width, c.batch}), .v = pv.view({D, KVH, c.width, c.batch})};
            if (!vq || c.kv_only) {
                const PagedKVBatchLayerView view{.k_pages       = layer.kv.k_pages,
                                                 .v_pages       = layer.kv.v_pages,
                                                 .k_scale_pages = layer.kv.k_scale_pages,
                                                 .v_scale_pages = layer.kv.v_scale_pages,
                                                 .block_tables  = kv_.block_tables,
                                                 .head_dim      = layer.kv.head_dim,
                                                 .num_kv_heads  = layer.kv.num_kv_heads,
                                                 .storage       = layer.kv.storage,
                                                 .window        = layer.kv.window};
                ops::kv_cache_append_batch(append.k, append.v, c.positions.view({c.width, c.batch}), c.table_rows,
                                           view, s);
            }
            ops::qsa_pool_keys(pik, p.index_key_norm, c.tails, layer, qsa_batch, geometry, s);
            if (c.kv_only) { return false; }
            ops::qsa_index_query(piq, p.index_query_norm, c.rope_positions, geometry, s);
        }
        Tensor pout               = cols(out, 2);
        const std::size_t scratch = ops::qsa_attention_workspace_bytes(geometry, n, max_context_, layer.kv.storage);
        const DeviceSpan span     = work_.alloc_bytes(scratch);
        ops::qsa_attention(qn, piq, layer, qsa_batch, geometry,
                           static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))), max_context_, span.data,
                           span.bytes, pout, s, vq ? &append : nullptr);
        return true;
    };
    if (!attend(call, 0)) { return Tensor{}; }
    if (prefill != nullptr) { (void)attend(*prefill, call.batch * call.width); }
    // Output gate: out * sigmoid(gate), then o_proj.
    Tensor gated = out.view({QW, T});
    ops::sigmoid_mul(gate, gated, s);
    Tensor y = work_.alloc(DType::BF16, {H, T});
    project(gated, p.output, y, work_, s, dense_routes());
    if (lora_o != nullptr) { ops::lora_add(gated, lora_o->a, lora_o->b_eff, y, work_, s); }
    return y;
}

Tensor Forward::moe(const MoeParameters& p, const Tensor& x, std::uint32_t layer, std::uint32_t pass,
                    std::uint32_t next_physical_layer, Tensor* route_tap,
                    const ForwardBatch* batch, std::int32_t route_columns, const Tensor* inject, Tensor* residual) {
    const cudaStream_t s = device_.stream;
    const auto& m        = config_.moe;
    const std::int32_t T = x.ne[1], H = dim(config_.hidden_size), E = dim(m.experts), K = dim(m.top_k);
    Tensor logits = work_.alloc(DType::FP32, {E + 1, T});
    ops::MoeRouting routing{work_.alloc(DType::I32, {K, T}), work_.alloc(DType::FP32, {K, T}),
                            work_.alloc(DType::FP32, {T})};
    const DeviceSpan dispatch_bytes = work_.alloc_bytes(ops::moe_dispatch_bytes(E, K * T));
    ops::MoeDispatch dispatch       = ops::carve_moe_dispatch(dispatch_bytes.data, E, K * T);
    Tensor outputs = work_.alloc(DType::BF16, {H, K * T});
    const std::int32_t max_jobs = std::min(E, K * T);
    // The residual A4 route exists for NVFP4 W4A16 banks only; its layout carries no x limbs, which the
    // GGUF and block-FP8 wide routes read, so another bank keeps the exact layout whatever the flag.
    // ggml-bf16-prefill takes a GGUF bank's wide jobs in prefill calls onto the BF16 planes.
    const QType gate_up_format = p.bank->planes.gate_up_format;
    const bool ggml_bank       = gate_up_format != QType::NVFP4_MUL && gate_up_format != QType::FP8_E4M3FN_B128;
    const auto wide_a16 = gate_up_format == QType::NVFP4_MUL &&
                                  p.bank->activation == ops::offloaded_moe::ExpertActivation::kA16
                              ? ops::offloaded_moe::WideA16::kA4Residual
                          : ggml_bank && ops::has_route(dense_routes(), ops::LinearRoutes::GgmlBf16Wide)
                              ? ops::offloaded_moe::WideA16::kGgmlBf16
                              : ops::offloaded_moe::WideA16::kExact;
    const DeviceSpan expert_ws = work_.alloc_bytes(ops::moe_experts_workspace_bytes(
        max_jobs, K * T, T, p.bank->activation, wide_a16, expert_geometry(config_)));
    const std::int32_t I = dim(m.shared_intermediate);
    Tensor product = work_.alloc(DType::BF16, {I, T});
    Tensor shared  = work_.alloc(DType::BF16, {H, T});
    const auto* lora_router  = loop_lora(pass, layer, LoopLoraSlot::MoeRouter);
    const auto* lora_sh_gate = loop_lora(pass, layer, LoopLoraSlot::SharedGate);
    const auto* lora_sh_up   = loop_lora(pass, layer, LoopLoraSlot::SharedUp);
    const auto* lora_sh_down = loop_lora(pass, layer, LoopLoraSlot::SharedDown);
    // Pre-allocate router LoRA scratch before forking `shared_stream`, so the main stream does not
    // touch `work_` while `shared_stream` allocates from it.
    Tensor router_lora_tmp;
    if (lora_router != nullptr) {
        const std::int32_t chunk = std::min(T, ops::kRecurrentLoopChunkTokens);
        router_lora_tmp          = work_.alloc(DType::FP32, {lora_router->a.ne[1], chunk});
    }
    // The shared expert reads only x. In decode and verification calls it runs on its own stream from
    // here (forked below, after the routed experts' activation encoding), beside the router, the
    // route and the routed experts; every buffer the routed experts use is allocated above, so its
    // scoped workspace lies past them, and this stream allocates nothing more until the join.
    // Otherwise (prefill chunks) it runs after the routed experts are enqueued, while the host
    // computes the CPU-served misses.
    const bool side = !eager_chunk_ && experts_.shared_stream != nullptr;
    // The route log holds the call's last `logged` columns: all of them (written by the dispatch), or
    // the trailing ones (a layer walk's grouped call logs its last chunk), copied from the routing.
    const std::int32_t logged = route_columns < 0 ? T : std::min(route_columns, T);
    std::int32_t* route_log   = nullptr;
    std::int32_t* log_tail    = nullptr;
    if (experts_.route_log != nullptr) {
        if (static_cast<std::size_t>(K) * logged > experts_.route_stride) {
            throw std::invalid_argument("Qwen4 MoE: route log is too small for this call");
        }
        std::int32_t* log = experts_.route_log + layer * experts_.route_stride;
        if (logged == T) {
            route_log = log;
        } else {
            log_tail = log;
        }
    }
    // Without a route tap or a streamed prefill chunk (whose host-side split reads the dispatch), the
    // route waits until the experts' source is known, so its kernel also plans the CPU-served misses.
    const bool streamed_chunk = eager_chunk_ && batch != nullptr && batch->stream && experts_.stream != nullptr &&
                                experts_.stream->active();
    const bool route_plans = route_tap == nullptr && !streamed_chunk;
    ops::MoeExpertSource source{.frame_base   = experts_.frame_bases.empty() ? nullptr : experts_.frame_bases.at(layer),
                                .frames       = experts_.frames.at(layer),
                                .host_records = reinterpret_cast<const std::uint8_t*>(p.bank->planes.device_records),
                                .record_stride = p.bank->planes.record_stride,
                                .scales        = p.device_scales,
                                .activation    = p.bank->activation,
                                .staging_base  = experts_.staging_base,
                                .staging_slots = experts_.staging_slots,
                                .cpu           = experts_.cpu.empty() ? ops::MoeCpuChannel{} : experts_.cpu.at(layer)};
    source.geometry = expert_geometry(config_);
    if (!experts_.host_tables.empty()) {
        source.host_records = nullptr; // the banks hold no records in tier mode
        source.host_table   = experts_.host_tables.at(layer);
        if (!experts_.fetch.empty()) { source.fetch = experts_.fetch.at(layer); }
    }
    source.error = experts_.error;
    // --expert-tail-skip acts in generation rounds only; prefill, forced and scored tokens stay exact.
    if (batch != nullptr && batch->decode_round) { source.tail_skip_rank = experts_.tail_skip_rank; }
    // Every expert holds a frame (ForwardExperts::resident): no call can miss, so it runs as one pass
    // over every job, with no staging, fork, landing, CPU or fetch channel (the same arithmetic per
    // expert, so the same bits).
    if (experts_.resident) {
        source.staging_slots = 0;
        source.cpu           = ops::MoeCpuChannel{};
        source.fetch         = ops::MoeFetchChannel{};
    } else if (eager_chunk_ && experts_.overlap_stream != nullptr) {
        // Prefill chunks (one sequence of many positions, run eagerly) overlap staging with compute.
        source.overlap_stream = experts_.overlap_stream;
        for (int i = 0; i < 5; ++i) { source.overlap_events[i] = experts_.overlap_events[static_cast<std::size_t>(i)]; }
    } else if (experts_.overlap_stream != nullptr) {
        // Decode and verification calls (one pass, possibly graph-captured): resident experts
        // compute while the misses stage on the same side stream.
        source.fork_stream    = experts_.overlap_stream;
        source.fork_events[0] = experts_.overlap_events[0];
        source.fork_events[1] = experts_.overlap_events[1];
        if (experts_.landing != nullptr) {
            source.landing       = experts_.landing + static_cast<std::size_t>(layer) * experts_.landing_slots;
            source.landed        = experts_.landed + static_cast<std::size_t>(layer) * experts_.landing_slots;
            source.landing_slots = experts_.landing_slots;
        }
    }
    // While the host computes this call's misses, the CPU wait warms the next layer's weights into L2
    // in the order its dense chain reads them. A one-column call (plain decode) warms the chain up to
    // 40 MiB, a wider call keeps the smaller set of both mixer projections and 16 MiB of the input
    // (the per-size measurements are design §8.6). A GGUF import's
    // projections warm their segments in order.
    if (source.cpu.max_jobs > 0 && next_physical_layer < config_.num_hidden_layers) {
        const auto& next = parameters_.layers[next_physical_layer];
        const bool whole_chain = T == 1;
        constexpr std::size_t kChainWarm = 40ULL << 20, kInputWarm = 16ULL << 20;
        std::array<std::pair<const void*, std::size_t>, 16> chain{};
        std::size_t spans = 0;
        const auto add = [&](const void* data, std::size_t bytes) {
            if (spans < chain.size()) { chain[spans++] = {data, bytes}; }
        };
        // A linear's weights, at most `cap` bytes of them.
        const auto add_linear = [&](const LinearParameters& linear, std::int32_t k, std::size_t cap) {
            if (!linear.is_ggml()) {
                add(linear.weight.payload, std::min(linear.weight.payload_bytes, cap));
                return;
            }
            for (const auto& segment : linear.ggml) {
                const std::size_t bytes = static_cast<std::size_t>(segment.rows) * ops::ggml_row_bytes(segment.format, k);
                add(segment.data, std::min(bytes, cap));
                cap -= std::min(bytes, cap);
                if (cap == 0) { break; }
            }
        };
        add(next.attn_hc.down.weight.payload, next.attn_hc.down.weight.payload_bytes);
        add(next.attn_hc.up.weight.payload, next.attn_hc.up.weight.payload_bytes);
        const LinearParameters* input  = nullptr;
        const LinearParameters* output = nullptr;
        const LinearParameters* extra  = nullptr; // GDN control or the separate QSA index projection
        std::int32_t output_k          = 0;
        if (config_.layer_types[next_physical_layer] == MixerKind::Gdn) {
            const auto& g = std::get<GdnParameters>(next.mixer);
            input = &g.projection, extra = &g.control, output = &g.output;
            output_k = dim(config_.gdn.value_width());
        } else {
            const auto& a = std::get<AttentionParameters>(next.mixer);
            input = &a.projection, output = &a.output;
            output_k = dim(config_.attention.query_width());
            if (a.index_projection) { extra = &*a.index_projection; }
        }
        add_linear(*input, H, whole_chain ? ~std::size_t{0} : kInputWarm);
        if (whole_chain) {
            if (extra != nullptr) { add_linear(*extra, H, ~std::size_t{0}); }
            add_linear(*output, output_k, ~std::size_t{0});
            add(next.mlp_hc.down.weight.payload, next.mlp_hc.down.weight.payload_bytes);
            add(next.mlp_hc.up.weight.payload, next.mlp_hc.up.weight.payload_bytes);
            add(next.moe.router.data, next.moe.router.bytes());
            add_linear(next.moe.shared_gate_up, H, ~std::size_t{0});
            add_linear(next.moe.shared_down, dim(config_.moe.shared_intermediate), ~std::size_t{0});
        }
        std::size_t left = whole_chain ? kChainWarm : ~std::size_t{0};
        int i = 0;
        for (std::size_t n = 0; n < spans && i < ops::MoeL2Warm::kSpans && left >= 16; ++n) {
            const auto [data, bytes] = chain[n];
            if (data == nullptr || reinterpret_cast<std::uintptr_t>(data) % 16 != 0 || bytes < 16) { continue; }
            const std::size_t take  = std::min(bytes, left);
            source.l2_warm.ptr[i]   = data;
            source.l2_warm.bytes[i] = take;
            left -= take;
            ++i;
        }
    }
    // The layer's frame pool: its pitch is the layer's own record stride.
    const std::uint64_t pitch = experts_.frame_pitches.empty() ? 0 : experts_.frame_pitches.at(layer);
    const auto& planes = p.bank->planes;
    if (planes.gate_up_format != QType::NVFP4_MUL) {
        // A GGUF import's or block-FP8 bank: its own record size in frames of its pool's pitch, the
        // exact A16 kernels on every column count, and CPU-served misses through the exact CPU
        // route; the SSD tier's fetch channel hands over its records like any other. Stages copy the
        // record rounded up to 16 bytes (the stride's zero padding).
        source.ggml = ops::MoeGgmlBank{.gate_up_format = planes.gate_up_format,
                                       .down_format    = planes.down_format,
                                       .gate_row_bytes = static_cast<std::uint32_t>(planes.gate_row_bytes),
                                       .down_row_bytes = static_cast<std::uint32_t>(planes.down_row_bytes),
                                       .record_bytes   = (planes.record_bytes + 15) / 16 * 16};
    }
    source.frame_stride = pitch;
    if (pitch != 0 && pitch != source.record_stride) {
        throw std::invalid_argument("Qwen4 MoE: the layer's frame pitch differs from its bank's record stride");
    }
    source.wide_a16 = wide_a16;
    // The routed experts' activation encoding needs x alone, so a side-stream call runs it beside
    // the router and the route (it followed the route on the call's critical path; the measured
    // gains and the fork's own cost are design §8.3). A call without one
    // (W4A4, or one the in-place plan's fused kernel encodes) forks nothing: the fork and join
    // are not free (design §8.3).
    const bool early = side && ops::moe_experts_prepares(x, source, K, max_jobs, expert_ws.data, outputs);
    if (early) {
        CUDA_CHECK(cudaEventRecord(experts_.shared_events[2], s));
        CUDA_CHECK(cudaStreamWaitEvent(experts_.shared_stream, experts_.shared_events[2], 0));
        ops::moe_experts_prepare(x, source, K, max_jobs, expert_ws.data, outputs, experts_.shared_stream);
        CUDA_CHECK(cudaEventRecord(experts_.shared_events[3], experts_.shared_stream));
    }
    if (side) {
        CUDA_CHECK(cudaEventRecord(experts_.shared_events[0], s));
        CUDA_CHECK(cudaStreamWaitEvent(experts_.shared_stream, experts_.shared_events[0], 0));
        shared_swiglu(x, p.shared_gate_up, product, work_, experts_.shared_stream, dense_routes(),
                      lora_sh_gate, lora_sh_up);
        project(product, p.shared_down, shared, work_, experts_.shared_stream, dense_routes());
        if (lora_sh_down != nullptr) {
            ops::lora_add(product, lora_sh_down->a, lora_sh_down->b_eff, shared, work_,
                          experts_.shared_stream);
        }
        CUDA_CHECK(cudaEventRecord(experts_.shared_events[1], experts_.shared_stream));
    }
    const Tensor* rows[] = {&p.router, &p.shared_score};
    ops::projection_fp32(x, rows, logits, s);
    if (lora_router != nullptr) {
        Tensor router_logits = logits.slice(0, 0, E);
        ops::lora_add(x, lora_router->a, lora_router->b_eff, router_logits, router_lora_tmp, s);
    }
    if (!route_plans) { ops::moe_route_dispatch(logits, K, routing, dispatch, route_log, s); }
    if (route_tap != nullptr &&
        cudaMemcpyAsync(route_tap->data, routing.ids.data, routing.ids.bytes(), cudaMemcpyDeviceToDevice, s) !=
            cudaSuccess) {
        throw std::runtime_error("Qwen4 forward: route tap copy failed");
    }
    // A streamed prefill chunk: the layer's copied-ahead experts are read from the ring.
    offload::ExpertStream* const streaming = streamed_chunk ? experts_.stream : nullptr;
    if (streaming != nullptr && streaming->gated()) {
        // A gated call (design §10.6): the layer's routing decides which experts the link copies
        // and which the CPU serves. The CPU takes exactly the experts the stream leaves out: every
        // narrow miss is offered (no PCIe share), capped at the policy's count.
        CUDA_CHECK(cudaMemcpyAsync(split_offsets_.data(), dispatch.offsets, (static_cast<std::size_t>(E) + 1) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaEventRecord(split_ready_, s));
        CUDA_CHECK(cudaEventSynchronize(split_ready_));
        const auto* offsets = static_cast<const std::int32_t*>(split_offsets_.data());
        for (std::int32_t e = 0; e < E; ++e) { split_columns_[static_cast<std::size_t>(e)] = offsets[e + 1] - offsets[e]; }
        std::fill(split_cpu_.begin(), split_cpu_.end(), std::uint8_t{0});
        const std::uint32_t cpu = batch->split && experts_.split != nullptr && source.cpu.max_jobs > 0
                                      ? experts_.split->choose(layer, split_columns_, split_cpu_)
                                      : 0U;
        split_streamed_experts_ += streaming->plan_layer(layer, split_columns_, split_cpu_);
        split_cpu_experts_ += cpu;
        if (cpu > 0) {
            source.cpu.max_columns        = ops::offloaded_moe::kMaxCpuCallColumns;
            source.cpu.pcie_divisor       = 0;
            source.cpu.pcie_share         = 0;
            source.cpu.wide_share         = 0;
            source.cpu.wide_share_from    = 0;
            source.cpu.one_column_divisor = 0;
            source.cpu.one_column_divisor_device = nullptr;
            source.cpu.wide_from          = 1;
            source.cpu.wide_jobs          = static_cast<std::int32_t>(cpu);
        } else {
            source.cpu = ops::MoeCpuChannel{};
        }
    }
    if (streaming != nullptr) {
        streaming->before_experts(layer, s);
        source.prefetched      = streaming->slots(layer);
        source.prefetch_base   = streaming->base(layer);
        source.prefetch_stride = streaming->pitch(layer);
        // Every expert not resident when the chunk began has a ring slot and every record is in RAM:
        // the call stages nothing, so it runs as one pass over every job instead of staging passes of
        // half the slots (13 for a 16,384-column call of the layer walk). An expert a decode round
        // evicted since is read in place from its host record (the same bytes, so the same bits).
        if (streaming->complete(layer) && experts_.host_tables.empty()) {
            source.staging_slots  = 0;
            source.overlap_stream = nullptr;
        }
    }
    const ops::MoeRoutePlan planned =
        route_plans ? ops::moe_route_dispatch_plan(logits, K, routing, dispatch, route_log, x, source, max_jobs,
                                                   expert_ws.data, outputs, s)
                    : ops::MoeRoutePlan::None;
    if (log_tail != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(log_tail, static_cast<const std::int32_t*>(routing.ids.data) + static_cast<std::size_t>(K) * (T - logged),
                                   static_cast<std::size_t>(K) * logged * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
    }
    if (early) { CUDA_CHECK(cudaStreamWaitEvent(s, experts_.shared_events[3], 0)); }
    ops::moe_experts(x, dispatch, source, K, max_jobs, expert_ws.data, outputs, s, /*wait_for_cpu=*/false, planned,
                     /*x_prepared=*/early);
    if (streaming != nullptr && batch->release_stream) { streaming->after_experts(layer, s); }
    if (!side) {
        shared_swiglu(x, p.shared_gate_up, product, work_, s, dense_routes(), lora_sh_gate, lora_sh_up);
        project(product, p.shared_down, shared, work_, s, dense_routes());
        if (lora_sh_down != nullptr) {
            ops::lora_add(product, lora_sh_down->a, lora_sh_down->b_eff, shared, work_, s);
        }
    }
    ops::moe_experts_cpu_wait(x, dispatch, source, max_jobs, expert_ws.data, outputs, s);
    if (side) { CUDA_CHECK(cudaStreamWaitEvent(s, experts_.shared_events[1], 0)); }
    if (inject != nullptr) {
        ops::moe_combine_inject(outputs, routing, shared, *inject, *residual, s);
        return Tensor{};
    }
    Tensor y = work_.alloc(DType::BF16, {H, T});
    ops::moe_combine(outputs, routing, shared, y, s);
    return y;
}


void Forward::run_mtp(const MtpCall& call) {
    if (!parameters_.mtp || !kv_.mtp || state_.mtp_tails.data == nullptr) {
        throw std::logic_error("Qwen4 forward: the MTP drafter is not loaded");
    }
    if (call.batch <= 0 || call.width <= 0 || call.ids.numel() != call.batch * call.width ||
        call.residuals.ne[1] != call.batch * call.width || (!call.kv_only && call.width != 1) ||
        call.rope_positions.ne[0] != call.batch * call.width || call.rope_positions.ne[1] != 3 ||
        call.block_start_rope.ne[0] != call.batch || call.block_start_rope.ne[1] != 3) {
        throw std::invalid_argument("Qwen4 forward: MTP call geometry is invalid");
    }
    eager_chunk_ = false;
    work_.reset();
    const std::int32_t W = dim(config_.residual_width()), T = call.batch * call.width;
    Tensor rows = work_.alloc(DType::BF16, {W, T});
    CUDA_CHECK(cudaMemcpyAsync(rows.data, call.residuals.data, rows.bytes(), cudaMemcpyDeviceToDevice, device_.stream));
    mtp_block(call, rows);
}

void Forward::mtp_block(const MtpCall& call, Tensor& rows) {
    const cudaStream_t s = device_.stream;
    const auto& p        = *parameters_.mtp;
    const std::int32_t H = dim(config_.hidden_size), W = dim(config_.residual_width()), S = dim(config_.hc.streams);
    const std::int32_t T = call.batch * call.width;
    try {
        auto scope = work_.scope();
        // Input fusion: R = fc_hidden(per stream of RMSNorm_{S*H}(rows)) + fc_embedding(RMSNorm_H(embed(id))).
        Tensor x0 = work_.alloc(DType::BF16, {H, T});
        embed_tokens(call.ids, parameters_.token_embedding, x0, s, experts_.error);
        if (call.vision != nullptr && call.vision->columns.data != nullptr) {
            ops::scatter(call.vision->embeddings, call.vision->columns, x0, s);
        }
        Tensor e = work_.alloc(DType::BF16, {H, T});
        ops::rmsnorm(x0, p.embedding_norm, config_.rms_norm_eps, true, e, s);
        Tensor ep = work_.alloc(DType::BF16, {H, T});
        project(e, p.embedding_projection, ep, work_, s, ops::LinearRoutes::Exact);
        Tensor hn = work_.alloc(DType::BF16, {W, T});
        ops::rmsnorm(rows, p.hidden_norm, config_.rms_norm_eps, true, hn, s);
        Tensor residual = work_.alloc(DType::BF16, {W, T});
        {
            Tensor per_stream = residual.view({H, S * T});
            project(hn.view({H, S * T}), p.hidden_projection, per_stream, work_, s, ops::LinearRoutes::Exact);
        }
        ops::hyper_connection_inject(ep, state_.mtp_ones.slice(1, 0, T), residual, s);

        Tensor inject = work_.alloc(DType::FP32, {S, T});
        Tensor xa     = mix(p.attn_hc, residual, &inject);
        const AttentionCall attention_call{.layer        = *kv_.mtp,
                                           .tails        = state_.mtp_tails,
                                           .key_records  = call.key_records,
                                           .update_tails = call.kv_only && call.key_records.data == nullptr,
                                           .kv_only          = call.kv_only,
                                           .positions        = call.positions,
                                           .rope_positions   = call.rope_positions,
                                           .block_start_rope = call.block_start_rope,
                                           .slots            = call.slots,
                                           .table_rows   = call.table_rows,
                                           .batch        = call.batch,
                                           .width        = call.width};
        Tensor y = attention(p.attention, xa, attention_call, ~std::uint32_t{0}, 0U);
        if (call.kv_only) { return; }

        // MoE over the device-resident experts, with the shared expert.
        Tensor xm = mix(p.mlp_hc, residual, &inject, nullptr, &y);
        const auto& m        = config_.moe;
        const std::int32_t E = dim(m.experts), K = dim(m.top_k), I = dim(m.intermediate);
        Tensor logits = work_.alloc(DType::FP32, {E + 1, T});
        const Tensor* router_rows[] = {&p.router, &p.shared_score};
        ops::projection_fp32(xm, router_rows, logits, s);
        ops::MoeRouting routing{work_.alloc(DType::I32, {K, T}), work_.alloc(DType::FP32, {K, T}),
                                work_.alloc(DType::FP32, {T})};
        ops::moe_route(logits, K, routing, s);
        Tensor outputs = work_.alloc(DType::BF16, {H, K * T});
        const DeviceSpan expert_ws = work_.alloc_bytes(ops::resident_moe_workspace_bytes(K * T, I));
        ops::resident_moe_experts(xm, routing.ids, p.experts_gate_up, p.experts_down, E, I, expert_ws.data,
                                  expert_ws.bytes, outputs, s);
        const std::int32_t SI = dim(m.shared_intermediate);
        Tensor product = work_.alloc(DType::BF16, {SI, T});
        shared_swiglu(xm, p.shared_gate_up, product, work_, s, ops::LinearRoutes::Exact);
        Tensor shared = work_.alloc(DType::BF16, {H, T});
        project(product, p.shared_down, shared, work_, s, ops::LinearRoutes::Exact);
        ops::moe_combine_inject(outputs, routing, shared, inject, residual, s);
        CUDA_CHECK(cudaMemcpyAsync(call.residual_out.data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, s));

        // The draft token: argmax of the draft head (the proposal head's rows mapped to token ids,
        // or the text head over the public tokens).
        Tensor final_x = mix(p.final_mixer, residual, nullptr);
        const auto& head            = parameters_.draft_head;
        const std::int32_t rows_out = head.rows ? head.rows->weight.n : dim(config_.vocab_size);
        Tensor head_logits = work_.alloc(DType::FP32, {rows_out, T});
        if (head.rows) {
            ops::projection_fp32(final_x, head.rows->weight, head_logits, s);
        } else {
            text_head_logits(parameters_, final_x, head_logits, work_, s);
        }
        Tensor drafts = call.drafts;
        Tensor narrow = work_.alloc(DType::BF16, {rows_out, T});
        ops::cast_fp32_to_bf16(head_logits, narrow, s);
        if (call.sample_configs != nullptr) {
            // Sampled drafts: the head's top rows, one draw each under the column's sampler; the top
            // row's log-probability is also the --spec-min-p confidence.
            const std::int32_t valid = head.rows ? rows_out : dim(parameters_.model.resources().public_token_count);
            Tensor sample_rows     = call.sample_rows;
            Tensor sample_logprobs = call.sample_logprobs;
            ops::top_logprobs(narrow, valid, sample_rows, sample_logprobs, s);
            Tensor candidates = call.draft_candidates;
            Tensor q          = call.draft_q;
            Tensor confidence = call.draft_logprobs.data != nullptr
                                    ? Tensor(call.draft_logprobs.data, DType::FP32, {T})
                                    : Tensor{};
            ops::speculative_sample_sparse_drafts(
                sample_rows, sample_logprobs, head.rows ? static_cast<const std::int32_t*>(head.token_ids.data) : nullptr,
                call.sample_configs, call.positions, call.draft_step, drafts, candidates, q, confidence, s);
        } else if (head.rows) {
            ops::argmax(narrow, head.token_ids, drafts, rows_out, s);
        } else {
            ops::argmax(narrow, drafts, dim(parameters_.model.resources().public_token_count), s);
        }
        if (call.draft_logprobs.data != nullptr && call.sample_configs == nullptr) {
            // The top row's log-probability over the head's rows: the draft's own (same rows, same
            // tie order as the argmax above).
            const std::int32_t valid = head.rows ? rows_out : dim(parameters_.model.resources().public_token_count);
            Tensor top_row = work_.alloc(DType::I32, {1, T});
            Tensor logprob(call.draft_logprobs.data, DType::FP32, {1, T});
            ops::top_logprobs(narrow, valid, top_row, logprob, s);
        }
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("qwen4/mtp: ") + error.what());
    }
}

std::size_t Forward::mtp_workspace_bytes(const TextConfig& c, std::int32_t kv_columns, std::int32_t draft_columns,
                                         std::int32_t vocabulary_rows, std::int32_t max_context,
                                         KvCacheStorage storage) {
    const std::size_t t = static_cast<std::size_t>(std::max(std::min(kv_columns, kMtpChunkColumns), draft_columns));
    const std::size_t d = static_cast<std::size_t>(draft_columns);
    // One block at t columns (as the text forward sizes it), the input fusion's and the copied
    // residuals; the draft head's logits and the resident experts only at full steps, which run
    // one column per sequence.
    return workspace_bytes(c, static_cast<std::int32_t>(t), max_context, storage) +
           std::size_t(c.residual_width()) * t * 2 * 4 + std::size_t(c.hidden_size) * t * 2 * 4 +
           std::size_t(vocabulary_rows) * d * 6 +
           ops::resident_moe_workspace_bytes(dim(c.moe.top_k * d), dim(c.moe.intermediate));
}

} // namespace infernix::models::qwen4::execution
