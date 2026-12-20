#include "models/deepseek_v41/execution/forward.h"

#include "infernix/ops/activation_quant.h"
#include "infernix/ops/complex_rope.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/hashed_embedding.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/mhc.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rows.h"
#include "infernix/ops/silu_mul.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::deepseek_v41::execution {
namespace {

constexpr std::size_t kAlign = 256;
// Caps the transient FP32 indexer score matrix during wide eager prefill by tiling columns in
// strips (bit-exact; decode rounds T <= 8 never tile).
constexpr std::size_t kIndexerScoreBudgetBytes = 64ULL << 20;

std::int32_t dim(std::uint64_t v) noexcept { return static_cast<std::int32_t>(v); }

std::size_t aligned(std::size_t bytes) noexcept { return (bytes + kAlign - 1U) / kAlign * kAlign; }

ops::offloaded_moe::Geometry expert_geometry(const TextConfig& c) noexcept {
    return {.hidden       = dim(c.hidden_size),
            .intermediate = dim(c.moe_intermediate),
            .swiglu_limit = c.swiglu_limit};
}

std::int32_t indexer_tile_columns(std::int32_t score_width, std::int32_t columns) noexcept {
    if (columns <= 8) { return columns; }
    const std::size_t col_bytes = static_cast<std::size_t>(score_width) * sizeof(float);
    const std::size_t by_budget = std::max<std::size_t>(8U, kIndexerScoreBudgetBytes / col_bytes);
    return static_cast<std::int32_t>(std::min<std::size_t>(static_cast<std::size_t>(columns), by_budget));
}

void project(const Tensor& x, const LinearParameters& p, Tensor& out, WorkspaceArena& work,
             cudaStream_t s) {
    ops::linear(x, p.weight, out, p.policy, work, s);
}

} // namespace

std::int32_t Forward::score_width_for(std::int32_t context_limit, std::int32_t ratio) noexcept {
    const std::int32_t r   = std::max<std::int32_t>(ratio, 1);
    const std::int32_t len = std::max<std::int32_t>(1, context_limit / r);
    return ((len + 1) + 7) & ~7;
}

Forward::Forward(const Parameters& parameters, DeviceContext& device, WorkspaceArena& work,
                 ForwardKV kv, ForwardExperts experts, std::int32_t max_context)
    : parameters_(parameters), config_(parameters.model.config()), text_(config_.text),
      device_(device), work_(work), kv_(std::move(kv)), experts_(std::move(experts)),
      max_context_(max_context) {
    if (kv_.window_ring.size() != text_.num_hidden_layers ||
        kv_.compressed_kv.size() != text_.kv_source_layers.size() ||
        kv_.index_k.size() != parameters_.index_key_owner_count() ||
        kv_.compressor_kv_state.size() != parameters_.compressor_state_count() ||
        kv_.compressor_score_state.size() != parameters_.compressor_state_count() ||
        experts_.frames.size() != text_.num_hidden_layers) {
        throw std::invalid_argument(
            "DeepSeek-V4.1 forward: caches or expert residency are incomplete");
    }
    if (config_.engram.present && config_.engram.layer_ids.size() > kMaxEngramLayers) {
        throw std::invalid_argument("DeepSeek-V4.1 forward: too many Engram layers");
    }
}

std::size_t Forward::workspace_bytes(const Config& config, std::int32_t columns,
                                     std::int32_t max_context) {
    const TextConfig& c = config.text;
    const std::size_t t = static_cast<std::size_t>(std::max<std::int32_t>(columns, 1));
    const std::size_t h = c.hidden_size, s = c.hc_streams, d = c.head_dim;
    const std::size_t qw = c.query_width(), rows = (2U + s) * s;
    const std::size_t i = c.moe_intermediate, e = c.experts, k = c.top_k;
    const std::size_t bf = 2, f32 = 4;

    const std::int32_t cand_ratio =
        c.has_candidate_source ? static_cast<std::int32_t>(c.compress_ratios[c.candidate_source_layer]) : 1;
    const std::int32_t cand_sw =
        c.has_candidate_source ? score_width_for(max_context, cand_ratio) : 0;
    const std::int32_t cand_mask_w = (cand_sw + 7) / 8;
    const std::size_t across =
        aligned(s * h * t * bf) + aligned(s * t * f32) +
        aligned(static_cast<std::size_t>(c.index_topk) * t * 4U) + aligned(t * 4U) +
        (c.has_candidate_source ? aligned(static_cast<std::size_t>(cand_mask_w) * t) : 0U);

    // Peak EXL3 linear workspace across every projection shape in the model.
    const auto exl3_ws = [&](std::int32_t n_out, std::int32_t k_in) {
        return ops::linear_workspace_capacity_bytes(QType::EXL3_MUL1_2_5, n_out, k_in,
                                                    ops::LinearPolicy::A16Only, 1,
                                                    static_cast<std::int32_t>(t));
    };
    const std::size_t linear_peak = std::max({
        exl3_ws(dim(c.q_lora_rank), dim(h)),
        exl3_ws(dim(qw), dim(c.q_lora_rank)),
        exl3_ws(dim(d), dim(h)),
        exl3_ws(dim(c.index_heads * c.index_head_dim), dim(c.q_lora_rank)),
        exl3_ws(dim(h), dim(c.o_groups * c.o_lora_rank)),
        exl3_ws(dim(i), dim(h)),
        exl3_ws(dim(h), dim(i)),
        exl3_ws(dim(c.vocab_size), dim(h)),
        ops::linear_grouped_workspace_capacity_bytes(
            QType::EXL3_MUL1_2_5, dim(c.o_groups), dim(c.o_lora_rank), dim(qw / c.o_groups),
            ops::LinearPolicy::A16Only, 1, static_cast<std::int32_t>(t)),
    });

    // Engram phase.
    std::size_t engram_phase = 0;
    if (config.engram.present) {
        const std::size_t n_hash =
            static_cast<std::size_t>(config.engram.max_ngram_size - 1U) * config.engram.n_heads;
        engram_phase = aligned(n_hash * config.engram.head_dim * t * bf) +
                       aligned((s + 1U) * h * t * f32);
    }

    // Layer-persistent attn_pre.
    const std::size_t per_layer = aligned(s * t * f32);

    // Attention half-block: common buffers + max(compressor/indexer, attention/out).
    const std::size_t attn_common =
        aligned(rows * t * f32) + aligned(s * t * f32) + aligned(s * s * t * f32) +
        aligned(h * t * bf) + 2U * aligned(c.q_lora_rank * t * bf) + aligned(qw * t * bf) +
        2U * aligned(d * t * bf);

    const std::int32_t max_sw     = score_width_for(max_context, 1);
    const std::int32_t idx_tile   = std::max(indexer_tile_columns(max_sw, static_cast<std::int32_t>(t)),
                                             std::min<std::int32_t>(static_cast<std::int32_t>(t), 8));
    const std::int32_t block_size = c.has_candidate_source && c.candidate_block_size
                                        ? static_cast<std::int32_t>(c.candidate_block_size)
                                        : 8;
    const std::int32_t num_blocks = (max_sw + block_size - 1) / block_size;
    const std::size_t idx_rows    = static_cast<std::size_t>(c.index_heads) * c.index_head_dim;
    const std::size_t comp_idx =
        2U * aligned(d * t * f32) + aligned(d * t * bf) +
        aligned(static_cast<std::size_t>(c.index_head_dim) * t * f32) +
        aligned(idx_rows * t * bf) + aligned(static_cast<std::size_t>(c.index_heads) * 64U * t) +
        aligned(static_cast<std::size_t>(c.index_heads) * 4U * t) +
        aligned(static_cast<std::size_t>(c.index_heads) * t * f32) +
        aligned(static_cast<std::size_t>(max_sw) * static_cast<std::size_t>(idx_tile) * f32) +
        aligned(static_cast<std::size_t>(num_blocks) * static_cast<std::size_t>(idx_tile) * f32) +
        aligned(ops::paged_indexer_select_workspace_bytes(idx_tile, std::max(1, max_context))) +
        aligned(linear_peak);

    const std::size_t attn_body =
        aligned(qw * t * bf) +
        aligned(ops::paged_sparse_latent_attention_workspace_bytes(
            dim(c.heads), dim(d), static_cast<std::int32_t>(t), 0)) +
        aligned(static_cast<std::size_t>(c.o_groups) * c.o_lora_rank * t * bf) +
        aligned(h * t * bf) + aligned(linear_peak);

    const std::size_t attn_phase = attn_common + std::max(comp_idx, attn_body);

    // FFN half-block (mHC + offloaded EXL3 MoE + shared SwiGLU expert).
    const auto entries          = static_cast<std::int32_t>(k * t);
    const std::int32_t max_jobs = std::min(static_cast<std::int32_t>(e), entries);
    const std::size_t moe_ws_t  = ops::moe_experts_workspace_bytes(
        max_jobs, entries, static_cast<std::int32_t>(t),
        ops::offloaded_moe::ExpertActivation::kA16, ops::offloaded_moe::WideA16::kExact,
        expert_geometry(c), ops::offloaded_moe::ExpertBankKind::kExl3);
    const std::int32_t narrow_t = std::min<std::int32_t>(static_cast<std::int32_t>(t), 8);
    const std::size_t moe_ws_n  = ops::moe_experts_workspace_bytes(
        std::min(static_cast<std::int32_t>(e), static_cast<std::int32_t>(k * narrow_t)),
        static_cast<std::int32_t>(k * narrow_t), narrow_t,
        ops::offloaded_moe::ExpertActivation::kA16, ops::offloaded_moe::WideA16::kExact,
        expert_geometry(c), ops::offloaded_moe::ExpertBankKind::kExl3);
    const std::size_t moe_ws = std::max(moe_ws_t, moe_ws_n);
    const std::size_t ffn_phase =
        aligned(rows * t * f32) + aligned(s * t * f32) + aligned(s * s * t * f32) +
        aligned(h * t * bf) + aligned(h * t * bf) + aligned(e * t * f32) + aligned(k * t * 4U) +
        aligned(k * t * f32) + aligned(t * f32) +
        aligned(ops::moe_dispatch_bytes(static_cast<std::int32_t>(e), entries)) +
        aligned(h * k * t * bf) + aligned(moe_ws) + 3U * aligned(i * t * bf) +
        aligned(h * t * bf) + aligned(linear_peak);

    // Head phase.
    const std::size_t head_phase = 3U * aligned(h * t * bf) + aligned(linear_peak);

    const std::size_t peak =
        std::max({engram_phase, per_layer + attn_phase, per_layer + ffn_phase, head_phase});
    constexpr std::size_t kSlack = 16ULL << 20;
    return across + peak + kSlack;
}

std::int32_t Forward::active_context_limit(const ForwardBatch& batch) const noexcept {
    if (eager_ && batch.max_position >= 0) {
        return std::min(max_context_, std::max<std::int32_t>(1, batch.max_position + 1));
    }
    return max_context_;
}

void Forward::run(const ForwardBatch& batch, Tensor* logits, const ForwardTap* tap) {
    const bool want_logits = logits != nullptr && batch.logit_columns.data != nullptr &&
                             batch.logit_columns.ne[0] > 0;
    if (want_logits && (logits->dtype != DType::BF16 || !logits->is_contiguous() ||
                        logits->ne[0] != dim(text_.vocab_size) ||
                        logits->ne[1] != batch.logit_columns.ne[0])) {
        throw std::invalid_argument("DeepSeek-V4.1 forward: logits shape mismatch");
    }
    begin_call(batch);
    const std::int32_t T = batch.ids.ne[0], S = dim(text_.hc_streams);
    CallColumns columns{
        .residual     = work_.alloc(DType::BF16, {dim(text_.residual_width()), T}),
        .prev_pre     = work_.alloc(DType::FP32, {S, T}),
        .topk_indices = work_.alloc(DType::I32, {dim(text_.index_topk), T}),
        .topk_counts  = work_.alloc(DType::I32, {T}),
    };
    if (text_.has_candidate_source) {
        const std::int32_t cand_ratio =
            static_cast<std::int32_t>(text_.compress_ratios[text_.candidate_source_layer]);
        const std::int32_t cand_sw = score_width_for(active_context_limit(batch), cand_ratio);
        columns.candidate_mask     = work_.alloc(DType::U8, {(cand_sw + 7) / 8, T});
    }
    embed(batch, columns);
    for (std::uint32_t l = 0; l < text_.num_hidden_layers; ++l) {
        step(l, batch, columns, {}, tap);
    }
    finish(batch, columns, want_logits ? logits : nullptr);
}

void Forward::begin_call(const ForwardBatch& batch) {
    const std::int32_t T = batch.ids.ne[0];
    const bool verify    = batch.verify != nullptr;
    if (batch.batch <= 0 || batch.width <= 0 || batch.batch * batch.width != T ||
        (batch.width > 1 && batch.batch != 1 && !verify) || batch.batch > 8 ||
        batch.positions.ne[0] != T || batch.table_rows.ne[0] != batch.batch) {
        throw std::invalid_argument("DeepSeek-V4.1 forward: batch geometry is invalid");
    }
    if (verify) {
        if (batch.verify->window_kv.size() != text_.num_hidden_layers ||
            batch.verify->comp_kv.size() != parameters_.compressor_state_count() ||
            batch.verify->comp_score.size() != parameters_.compressor_state_count()) {
            throw std::invalid_argument("DeepSeek-V4.1 forward: verify records are incomplete");
        }
    }
    if (batch.feature_out.data != nullptr) {
        if (!config_.dspark) {
            throw std::invalid_argument("DeepSeek-V4.1 forward: feature tap requires DSpark config");
        }
        const std::int32_t m = batch.feature_out.ne[1];
        if (batch.feature_out.dtype != DType::BF16 || !batch.feature_out.is_contiguous() ||
            batch.feature_out.ne[0] != dim(config_.dspark->feature_width()) || m <= 0 ||
            batch.feature_offset < 0 || batch.feature_offset + m > T) {
            throw std::invalid_argument("DeepSeek-V4.1 forward: feature_out shape mismatch");
        }
    }
    if (config_.engram.present) {
        const std::size_t n_hash    = parameters_.engram_meta.n_hash_cols;
        const std::size_t row_bytes = static_cast<std::size_t>(config_.engram.head_dim) +
                                      static_cast<std::size_t>(config_.engram.head_dim) /
                                          static_cast<std::size_t>(config_.engram.block_size);
        for (std::size_t i = 0; i < config_.engram.layer_ids.size(); ++i) {
            const Tensor& raw = batch.engram_raw[i];
            if (raw.data == nullptr || raw.dtype != DType::U8 || !raw.is_contiguous() ||
                raw.ne[0] != static_cast<std::int32_t>(n_hash * row_bytes) || raw.ne[1] != T) {
                throw std::invalid_argument(
                    "DeepSeek-V4.1 forward: Engram raw rows are missing or misshaped");
            }
        }
    }
    // A speculative verify round runs like a decode round (fork stream, landing frames, max_context_).
    eager_ = batch.width > 1 && !verify;
    work_.reset();
}

void Forward::embed(const ForwardBatch& batch, CallColumns& columns) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = batch.ids.ne[0], H = dim(text_.hidden_size), S = dim(text_.hc_streams);
    {
        auto scope = work_.scope();
        Tensor x0  = work_.alloc(DType::BF16, {H, T});
        ops::embedding(batch.ids, parameters_.token_embedding, x0, s,
                       DeviceFault{.word = experts_.error, .value = kErrorTokenId});
        ops::hyper_connection_expand(x0, S, columns.residual, s);
    }
    ops::mhc_init_pre_one_hot(columns.prev_pre, S, s);
}

void Forward::step(std::uint32_t layer_idx, const ForwardBatch& batch, CallColumns& columns,
                   StreamUse stream, const ForwardTap* tap) {
    stream_ = stream;
    try {
        layer(layer_idx, batch, columns, tap);
    } catch (const std::exception& error) {
        throw std::runtime_error("deepseek_v41/layers/" + std::to_string(layer_idx) + ": " +
                                 error.what());
    }
    if (tap != nullptr && tap->residuals != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(tap->residuals->at(layer_idx).data, columns.residual.data,
                                   columns.residual.bytes(), cudaMemcpyDeviceToDevice,
                                   device_.stream));
    }
}

void Forward::finish(const ForwardBatch& batch, const CallColumns& columns, Tensor* logits) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = columns.residual.ne[1], H = dim(text_.hidden_size),
                       S = dim(text_.hc_streams);
    const bool want_hidden      = batch.hidden_out.data != nullptr;
    const bool want_head_hidden = batch.head_hidden_out.data != nullptr;
    const bool want_logits      = logits != nullptr && batch.logit_columns.data != nullptr &&
                             batch.logit_columns.ne[0] > 0;
    if (!want_hidden && !want_head_hidden && !want_logits) { return; }

    auto scope   = work_.scope();
    Tensor x_all = work_.alloc(DType::BF16, {H, T});
    ops::mhc_collapse(columns.residual, columns.prev_pre, S, x_all, s);

    if (want_hidden) {
        if (batch.hidden_out.dtype != DType::BF16 || !batch.hidden_out.is_contiguous() ||
            batch.hidden_out.ne[0] != H || batch.hidden_out.ne[1] != T) {
            throw std::invalid_argument("DeepSeek-V4.1 forward: hidden_out shape mismatch");
        }
        CUDA_CHECK(cudaMemcpyAsync(batch.hidden_out.data, x_all.data, x_all.bytes(),
                                   cudaMemcpyDeviceToDevice, s));
    }
    if (want_head_hidden) {
        if (batch.head_hidden_out.dtype != DType::BF16 || !batch.head_hidden_out.is_contiguous() ||
            batch.head_hidden_out.ne[0] != H || batch.head_hidden_out.ne[1] != 1) {
            throw std::invalid_argument("DeepSeek-V4.1 forward: head_hidden_out shape mismatch");
        }
        CUDA_CHECK(cudaMemcpyAsync(batch.head_hidden_out.data,
                                   static_cast<const std::byte*>(x_all.data) +
                                       static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H) * 2U,
                                   static_cast<std::size_t>(H) * 2U, cudaMemcpyDeviceToDevice, s));
    }
    if (want_logits) {
        const std::int32_t n = batch.logit_columns.ne[0];
        Tensor selected      = work_.alloc(DType::BF16, {H, n});
        ops::gather_columns(x_all, batch.logit_columns, selected, s);
        head(selected, *logits);
    }
}

void Forward::head_logits(const Tensor& hidden, Tensor& logits) {
    const std::int32_t H = dim(text_.hidden_size), V = dim(text_.vocab_size);
    if (hidden.dtype != DType::BF16 || !hidden.is_contiguous() || hidden.ne[0] != H ||
        hidden.ne[1] <= 0 || logits.dtype != DType::BF16 || !logits.is_contiguous() ||
        logits.ne[0] != V || logits.ne[1] != hidden.ne[1]) {
        throw std::invalid_argument(
            "DeepSeek-V4.1 forward: head_logits needs BF16 [H, n] hidden and BF16 [V, n] logits");
    }
    work_.reset();
    head(hidden, logits);
}

void Forward::commit_verified(const ForwardVerifyRecords& verify, const Tensor& positions,
                              const Tensor& table_rows, const Tensor& counts, std::int32_t batch,
                              std::int32_t width) {
    const cudaStream_t s = device_.stream;
    if (verify.window_kv.size() != text_.num_hidden_layers ||
        verify.comp_kv.size() != parameters_.compressor_state_count() ||
        verify.comp_score.size() != parameters_.compressor_state_count()) {
        throw std::invalid_argument("DeepSeek-V4.1 commit_verified: verify records are incomplete");
    }
    for (std::uint32_t l = 0; l < text_.num_hidden_layers; ++l) {
        ops::window_ring_write_committed(verify.window_kv[l], positions, table_rows, counts, batch,
                                         width, kv_.window_ring[l], s);
        const std::int32_t cs_idx = parameters_.compressor_state_index(l);
        if (cs_idx >= 0) {
            const std::int32_t ratio = static_cast<std::int32_t>(text_.compress_ratios[l]);
            ops::compressor_state_commit(verify.comp_kv[cs_idx], verify.comp_score[cs_idx],
                                         positions, table_rows, counts, batch, width, ratio,
                                         kv_.compressor_kv_state[cs_idx],
                                         kv_.compressor_score_state[cs_idx], s);
        }
    }
}

void Forward::head(const Tensor& hidden, Tensor& logits) {
    const cudaStream_t s = device_.stream;
    const std::int32_t n = hidden.ne[1], H = dim(text_.hidden_size);
    auto scope    = work_.scope();
    Tensor normed = work_.alloc(DType::BF16, {H, n});
    ops::rmsnorm(hidden, parameters_.final_norm, text_.rms_norm_eps, /*unit_offset=*/false, normed,
                 s);
    project(normed, parameters_.output_head, logits, work_, s);
}

void Forward::engram_gate(std::uint32_t layer_idx, std::uint32_t engram_idx,
                          const ForwardBatch& batch, Tensor& residual) {
    const cudaStream_t s      = device_.stream;
    const std::int32_t T      = residual.ne[1];
    const std::int32_t H      = dim(text_.hidden_size);
    const std::int32_t S      = dim(text_.hc_streams);
    const std::int32_t n_hash = static_cast<std::int32_t>(parameters_.engram_meta.n_hash_cols);
    const std::int32_t hdim   = static_cast<std::int32_t>(config_.engram.head_dim);
    const std::int32_t bsize  = static_cast<std::int32_t>(config_.engram.block_size);
    const EngramParameters& e = *parameters_.layers[layer_idx].engram;

    auto scope       = work_.scope();
    Tensor engram_x  = work_.alloc(DType::BF16, {n_hash * hdim, T});
    Tensor engram_kv = work_.alloc(DType::FP32, {(S + 1) * H, T});
    ops::hashed_embedding_dequant_mxfp8(batch.engram_raw[engram_idx], hdim, bsize, engram_x, s);
    ops::projection_fp32(engram_x, e.wkv, engram_kv, s, &work_);
    ops::hashed_embedding_gate(residual, engram_kv, e.q_weight, e.k_weight, text_.rms_norm_eps,
                               1.0e-6F, residual, s);
}

void Forward::layer(std::uint32_t layer_idx, const ForwardBatch& batch, CallColumns& columns,
                    const ForwardTap* tap) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = columns.residual.ne[1], H = dim(text_.hidden_size),
                       S = dim(text_.hc_streams), rows = (2 + S) * S;
    const BlockParameters& block = parameters_.layers[layer_idx];

    if (block.engram) {
        const auto engram_idx = text_.engram_index(layer_idx);
        if (!engram_idx) { throw std::logic_error("missing Engram index for layer"); }
        engram_gate(layer_idx, *engram_idx, batch, columns.residual);
    }

    // DSpark taps the attention input (stream mean of residual) of each target_layer_ids entry.
    if (batch.feature_out.data != nullptr && config_.dspark) {
        const auto& taps = config_.dspark->target_layer_ids;
        for (std::size_t idx = 0; idx < taps.size(); ++idx) {
            if (taps[idx] == layer_idx) {
                const std::int32_t m = batch.feature_out.ne[1];
                const Tensor src     = (batch.feature_offset == 0 && m == T)
                                           ? columns.residual
                                           : columns.residual.slice(1, batch.feature_offset, m);
                Tensor dst = batch.feature_out.slice(0, static_cast<std::int32_t>(idx) * H, H);
                ops::hyper_connection_stream_mean(src, S, dst, s);
                break;
            }
        }
    }

    auto layer_scope = work_.scope();
    Tensor attn_pre  = work_.alloc(DType::FP32, {S, T});

    // ---- Attention half-block ----
    {
        auto scope       = work_.scope();
        Tensor projected = work_.alloc(DType::FP32, {rows, T});
        Tensor post      = work_.alloc(DType::FP32, {S, T});
        Tensor comb      = work_.alloc(DType::FP32, {S, S, T});
        Tensor comb_2d   = comb.view({S * S, T});
        ops::projection_fp32(columns.residual, block.attn_hc.fn, projected, s, &work_);
        ops::mhc_mix_projected(columns.residual, projected, block.attn_hc.base, block.attn_hc.scale,
                               S, dim(text_.hc_sinkhorn_iters), text_.rms_norm_eps, text_.hc_eps,
                               attn_pre, post, comb_2d, s);
        Tensor x_norm = work_.alloc(DType::BF16, {H, T});
        ops::mhc_collapse_rmsnorm(columns.residual, columns.prev_pre, block.input_norm, S,
                                  text_.rms_norm_eps, x_norm, s);
        const Tensor y = attention(layer_idx, block.attention, x_norm, batch, columns);
        ops::mhc_update(y, post, comb, columns.residual, columns.residual, s);
    }

    // ---- FFN half-block ----
    {
        auto scope       = work_.scope();
        Tensor projected = work_.alloc(DType::FP32, {rows, T});
        Tensor post      = work_.alloc(DType::FP32, {S, T});
        Tensor comb      = work_.alloc(DType::FP32, {S, S, T});
        Tensor comb_2d   = comb.view({S * S, T});
        ops::projection_fp32(columns.residual, block.ffn_hc.fn, projected, s, &work_);
        // Write ffn_pre directly into columns.prev_pre (attn_pre was already saved above and
        // columns.prev_pre was already consumed by the attention half-block).
        ops::mhc_mix_projected(columns.residual, projected, block.ffn_hc.base, block.ffn_hc.scale,
                               S, dim(text_.hc_sinkhorn_iters), text_.rms_norm_eps, text_.hc_eps,
                               columns.prev_pre, post, comb_2d, s);
        Tensor x_norm = work_.alloc(DType::BF16, {H, T});
        ops::mhc_collapse_rmsnorm(columns.residual, attn_pre, block.post_attention_norm, S,
                                  text_.rms_norm_eps, x_norm, s);
        Tensor* route_tap =
            tap != nullptr && tap->routes != nullptr ? &tap->routes->at(layer_idx) : nullptr;
        const Tensor y = moe(layer_idx, block.moe, x_norm, route_tap);
        ops::mhc_update(y, post, comb, columns.residual, columns.residual, s);
    }
}

Tensor Forward::attention(std::uint32_t layer_idx, const AttentionParameters& a,
                          const Tensor& x_norm, const ForwardBatch& batch, CallColumns& columns) {
    const cudaStream_t s      = device_.stream;
    const std::int32_t T      = x_norm.ne[1];
    const std::int32_t H      = dim(text_.hidden_size);
    const std::int32_t D      = dim(text_.head_dim);
    const std::int32_t QW     = dim(text_.query_width());
    const std::int32_t QR     = dim(text_.q_lora_rank);
    const std::uint32_t ratio = text_.compress_ratios[layer_idx];
    const ops::ComplexRopeTable& rope =
        ratio > 0 ? parameters_.rope_compressed : parameters_.rope_window;
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(D));

    const ops::LatentBatch latent_batch{
        .block_tables = kv_.block_tables,
        .table_rows   = batch.table_rows,
        .positions    = batch.positions,
        .batch        = batch.batch,
        .width        = batch.width,
    };

    const bool verify = batch.verify != nullptr;
    Tensor qr_raw  = work_.alloc(DType::BF16, {QR, T});
    Tensor qr_norm = work_.alloc(DType::BF16, {QR, T});
    Tensor q       = work_.alloc(DType::BF16, {QW, T});
    Tensor kv_raw  = work_.alloc(DType::BF16, {D, T});
    Tensor kv      = verify ? batch.verify->window_kv[layer_idx] : work_.alloc(DType::BF16, {D, T});

    project(x_norm, a.query_down, qr_raw, work_, s);
    ops::rmsnorm(qr_raw, a.query_norm, text_.rms_norm_eps, false, qr_norm, s);
    project(qr_norm, a.query_up, q, work_, s);
    ops::complex_rope(q, batch.positions, dim(text_.heads), D, rope, false, s);

    project(x_norm, a.latent, kv_raw, work_, s);
    ops::rmsnorm(kv_raw, a.latent_norm, text_.rms_norm_eps, false, kv, s);
    ops::complex_rope(kv, batch.positions, 1, D, rope, false, s);
    ops::activation_quant_inplace(kv, 32, ops::SimQuantCodec::Fp8E4m3, ops::SimScaleFormat::E8M0, s);

    // ---- Compressor + Paged KV/Index-K Append ----
    if (a.compressor) {
        auto scope                       = work_.scope();
        const CompressorParameters& comp = *a.compressor;
        const std::int32_t kv_idx        = parameters_.kv_source_index(layer_idx);
        const std::int32_t cs_idx        = parameters_.compressor_state_index(layer_idx);
        Tensor comp_kv = (verify && comp.ratio > 1) ? batch.verify->comp_kv[cs_idx]
                                                    : work_.alloc(DType::FP32, {D, T});
        Tensor latent_norm = work_.alloc(DType::BF16, {D, T});
        ops::projection_fp32(x_norm, comp.wkv, comp_kv, s, &work_);
        if (comp.ratio == 1) {
            ops::compressor_pool_norm_batched(comp_kv, nullptr, comp.norm, text_.rms_norm_eps, 1,
                                              latent_batch, nullptr, nullptr, latent_norm, s);
        } else {
            Tensor comp_score = verify ? batch.verify->comp_score[cs_idx]
                                       : work_.alloc(DType::FP32, {D, T});
            ops::projection_fp32(x_norm, *comp.wgate, comp_score, s, &work_);
            ops::compressor_pool_norm_batched(comp_kv, &comp_score, comp.norm, text_.rms_norm_eps,
                                              comp.ratio, latent_batch,
                                              &kv_.compressor_kv_state[cs_idx],
                                              &kv_.compressor_score_state[cs_idx], latent_norm, s,
                                              /*update_state=*/!verify);
        }
        if (a.indexer && text_.owns_index_key(layer_idx)) {
            const std::int32_t ik_idx = parameters_.index_key_owner_index(layer_idx);
            Tensor k_raw              = work_.alloc(DType::FP32, {dim(text_.index_head_dim), T});
            ops::projection_fp32(latent_norm, a.indexer->key, k_raw, s, &work_);
            ops::paged_index_k_append_mxfp4(k_raw, a.indexer->key_norm, text_.rms_norm_eps, rope,
                                            latent_batch, kv_.index_k[ik_idx], s);
        }
        ops::paged_compressed_kv_append_nvfp4(latent_norm, rope, latent_batch,
                                              kv_.compressed_kv[kv_idx], s);
    }

    // ---- SM120a MXFP4 DSA Indexer (candidate blocks + exact top-k) ----
    if (a.indexer) {
        auto scope                  = work_.scope();
        const IndexerParameters& ix = *a.indexer;
        const std::int32_t ih = dim(text_.index_heads), id = dim(text_.index_head_dim);
        Tensor idx_q   = work_.alloc(DType::BF16, {ih * id, T});
        Tensor q_data  = work_.alloc(DType::U8, {ih * 64, T});
        Tensor q_scale = work_.alloc(DType::U8, {ih * 4, T});
        Tensor weights = work_.alloc(DType::FP32, {ih, T});

        project(qr_norm, ix.query_up, idx_q, work_, s);
        ops::index_q_rope_quant_mxfp4(idx_q, batch.positions, ih, id, rope, q_data, q_scale, s);
        ops::projection_fp32(x_norm, ix.weights, weights, s, &work_);

        const std::uint32_t owner_layer = parameters_.index_key_owner_for(layer_idx);
        const std::int32_t owner_idx    = parameters_.index_key_owner_index(owner_layer);
        if (owner_idx < 0) { throw std::logic_error("index source has no index-key owner"); }

        const std::int32_t ctx_limit = active_context_limit(batch);
        const std::int32_t r         = static_cast<std::int32_t>(ratio);
        const std::int32_t max_clen  = std::max<std::int32_t>(1, ctx_limit / r);
        const std::int32_t sw        = score_width_for(ctx_limit, r);
        const bool candidate_source =
            text_.has_candidate_source && layer_idx == text_.candidate_source_layer;
        const bool uses_candidates =
            text_.has_candidate_source && layer_idx > text_.candidate_source_layer;
        if ((candidate_source || uses_candidates) &&
            (columns.candidate_mask.data == nullptr ||
             columns.candidate_mask.ne[0] != (sw + 7) / 8)) {
            throw std::logic_error("candidate mask width differs from indexer score width");
        }

        const std::int32_t tile =
            (batch.batch == 1) ? indexer_tile_columns(sw, T) : T;
        Tensor scores = work_.alloc(DType::FP32, {sw, tile});
        Tensor block_scores;
        const std::int32_t bsize = text_.has_candidate_source && text_.candidate_block_size
                                       ? dim(text_.candidate_block_size)
                                       : 8;
        const std::int32_t num_blocks = (sw + bsize - 1) / bsize;
        if (candidate_source) { block_scores = work_.alloc(DType::FP32, {num_blocks, tile}); }
        const std::size_t sel_bytes = ops::paged_indexer_select_workspace_bytes(tile, max_clen);
        const DeviceSpan sel_ws     = work_.alloc_bytes(sel_bytes);

        for (std::int32_t col0 = 0; col0 < T; col0 += tile) {
            const std::int32_t sub = std::min(tile, T - col0);
            const bool sliced      = sub != T;
            const Tensor qd_sub    = sliced ? q_data.slice(1, col0, sub) : q_data;
            const Tensor qs_sub    = sliced ? q_scale.slice(1, col0, sub) : q_scale;
            const Tensor w_sub     = sliced ? weights.slice(1, col0, sub) : weights;
            const Tensor pos_sub   = sliced ? batch.positions.slice(0, col0, sub) : batch.positions;
            Tensor sc_sub          = (sub == tile) ? scores : scores.slice(1, 0, sub);
            Tensor topk_sub =
                sliced ? columns.topk_indices.slice(1, col0, sub) : columns.topk_indices;
            Tensor cnt_sub = sliced ? columns.topk_counts.slice(0, col0, sub) : columns.topk_counts;

            const ops::LatentBatch sub_batch{
                .block_tables = kv_.block_tables,
                .table_rows   = batch.table_rows,
                .positions    = pos_sub,
                .batch        = batch.batch,
                .width        = sliced ? sub : batch.width,
            };
            Tensor mask_sub;
            const Tensor* mask_ptr = nullptr;
            if (uses_candidates) {
                mask_sub = sliced ? columns.candidate_mask.slice(1, col0, sub)
                                  : columns.candidate_mask;
                mask_ptr = &mask_sub;
            }
            ops::paged_indexer_scores_mxfp4(qd_sub, qs_sub, kv_.index_k[owner_idx], w_sub,
                                            sub_batch, sw, 1.0F / 64.0F, mask_ptr, sc_sub, s);
            if (candidate_source) {
                Tensor bs_sub = (sub == tile) ? block_scores : block_scores.slice(1, 0, sub);
                Tensor m_dst  = sliced ? columns.candidate_mask.slice(1, col0, sub)
                                       : columns.candidate_mask;
                ops::paged_indexer_candidate_blocks(sc_sub, pos_sub, r, sw, bsize,
                                                    dim(text_.candidate_topk_blocks), bs_sub, m_dst,
                                                    s);
            }
            ops::paged_indexer_select(sc_sub, pos_sub, r, sw, dim(text_.index_topk), max_clen,
                                      sel_ws.data, sel_ws.bytes, topk_sub, cnt_sub, s);
        }
    }

    // ---- Sparse Latent Attention + Window Ring Write + Grouped Output Projection ----
    Tensor y = work_.alloc(DType::BF16, {H, T});
    {
        auto scope      = work_.scope();
        Tensor attn_out = work_.alloc(DType::BF16, {QW, T});
        const ops::PagedFp4CacheView* compressed_ptr = nullptr;
        const Tensor* topk_idx_ptr                   = nullptr;
        const Tensor* topk_cnt_ptr                   = nullptr;
        if (ratio > 0) {
            const std::uint32_t owner_layer = parameters_.kv_source_for(layer_idx);
            const std::int32_t owner_idx    = parameters_.kv_source_index(owner_layer);
            if (owner_idx < 0) { throw std::logic_error("compressed layer has no KV source"); }
            compressed_ptr = &kv_.compressed_kv[owner_idx];
            topk_idx_ptr   = &columns.topk_indices;
            topk_cnt_ptr   = &columns.topk_counts;
        }
        const std::size_t attn_ws_bytes =
            ops::paged_sparse_latent_attention_workspace_bytes(dim(text_.heads), D, T, 0);
        const DeviceSpan attn_ws =
            attn_ws_bytes > 0 ? work_.alloc_bytes(attn_ws_bytes) : DeviceSpan{};
        ops::paged_sparse_latent_attention(q, kv, kv_.window_ring[layer_idx], compressed_ptr,
                                           topk_idx_ptr, topk_cnt_ptr, a.sink, latent_batch,
                                           dim(text_.window_size), attn_scale, 0, attn_ws.data,
                                           attn_ws.bytes, attn_out, s);
        if (!verify) {
            ops::window_ring_write_batched(kv, latent_batch, kv_.window_ring[layer_idx], s);
        }
        ops::complex_rope(attn_out, batch.positions, dim(text_.heads), D, rope, true, s);
        ops::activation_quant_inplace(attn_out, 32, ops::SimQuantCodec::Fp8E4m3,
                                      ops::SimScaleFormat::E8M0, s);

        Tensor attn_groups = work_.alloc(DType::BF16, {dim(text_.o_groups * text_.o_lora_rank), T});
        ops::linear_grouped(attn_out, std::span<const Weight>(a.wo_a_weights), attn_groups,
                            a.wo_a_policy, work_, s);
        project(attn_groups, a.wo_b, y, work_, s);
    }
    return y;
}

Tensor Forward::moe(std::uint32_t layer_idx, const MoeParameters& p, const Tensor& x_norm,
                    Tensor* route_tap) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = x_norm.ne[1], H = dim(text_.hidden_size), I = dim(text_.moe_intermediate),
                       E = dim(text_.experts), K = dim(text_.top_k);
    Tensor y   = work_.alloc(DType::BF16, {H, T});
    auto scope = work_.scope();

    Tensor router_logits = work_.alloc(DType::FP32, {E, T});
    ops::MoeRouting routing{work_.alloc(DType::I32, {K, T}), work_.alloc(DType::FP32, {K, T}),
                            work_.alloc(DType::FP32, {T})};
    const DeviceSpan dispatch_bytes = work_.alloc_bytes(ops::moe_dispatch_bytes(E, K * T));
    ops::MoeDispatch dispatch       = ops::carve_moe_dispatch(dispatch_bytes.data, E, K * T);
    Tensor outputs                  = work_.alloc(DType::BF16, {H, K * T});
    const std::int32_t max_jobs     = std::min(E, K * T);
    const auto geometry             = expert_geometry(text_);
    const auto& planes              = p.bank->planes;
    const DeviceSpan expert_ws      = work_.alloc_bytes(ops::moe_experts_workspace_bytes(
        max_jobs, K * T, T, ops::offloaded_moe::ExpertActivation::kA16,
        ops::offloaded_moe::WideA16::kExact, geometry, ops::offloaded_moe::ExpertBankKind::kExl3));

    std::int32_t* route_log = nullptr;
    if (experts_.route_log != nullptr) {
        if (static_cast<std::size_t>(K) * static_cast<std::size_t>(T) > experts_.route_stride) {
            throw std::invalid_argument("DeepSeek-V4.1 MoE: route log is too small for this call");
        }
        route_log = experts_.route_log + layer_idx * experts_.route_stride;
    }
    const std::uint64_t pitch =
        experts_.frame_pitches.empty() ? 0 : experts_.frame_pitches.at(layer_idx);
    if (pitch != 0 && pitch != planes.record_stride) {
        throw std::invalid_argument(
            "DeepSeek-V4.1 MoE: frame pitch differs from bank record stride");
    }

    ops::MoeExpertSource source{
        .frame_base    = experts_.frame_bases.empty() ? nullptr : experts_.frame_bases.at(layer_idx),
        .frames        = experts_.frames.at(layer_idx),
        .host_records  = reinterpret_cast<const std::uint8_t*>(planes.device_records),
        .record_stride = planes.record_stride,
        .scales        = nullptr,
        .activation    = ops::offloaded_moe::ExpertActivation::kA16,
        .wide_a16      = ops::offloaded_moe::WideA16::kExact,
        .geometry      = geometry,
        .staging_base  = experts_.staging_base,
        .staging_slots = experts_.staging_slots,
        .cpu           = experts_.cpu.empty() ? ops::MoeCpuChannel{} : experts_.cpu.at(layer_idx),
        .frame_stride  = pitch,
        .bank          = ops::MoeWeightBank{
            .gate_up_format = planes.gate_up_format,
            .down_format    = planes.down_format,
            .record_bytes   = (planes.record_bytes + 15U) / 16U * 16U,
        },
    };
    if (!experts_.host_tables.empty()) {
        source.host_records = nullptr;
        source.host_table   = experts_.host_tables.at(layer_idx);
        if (!experts_.fetch.empty()) { source.fetch = experts_.fetch.at(layer_idx); }
    }
    source.error = experts_.error;

    if (experts_.resident) {
        source.staging_slots = 0;
        source.cpu           = ops::MoeCpuChannel{};
        source.fetch         = ops::MoeFetchChannel{};
    } else if (eager_ && experts_.overlap_stream != nullptr) {
        source.overlap_stream = experts_.overlap_stream;
        for (int i = 0; i < 5; ++i) {
            source.overlap_events[i] = experts_.overlap_events[static_cast<std::size_t>(i)];
        }
    } else if (fork_experts_ && experts_.overlap_stream != nullptr) {
        source.fork_stream    = experts_.overlap_stream;
        source.fork_events[0] = experts_.overlap_events[0];
        source.fork_events[1] = experts_.overlap_events[1];
        if (experts_.landing != nullptr) {
            const auto offset =
                static_cast<std::size_t>(layer_idx) * static_cast<std::size_t>(experts_.landing_slots);
            source.landing       = experts_.landing + offset;
            source.landed        = experts_.landed + offset;
            source.landing_slots = experts_.landing_slots;
        }
    }

    // Warm the next layer's dense weights into L2 while the host computes CPU-served misses.
    if (source.cpu.max_jobs > 0 && layer_idx + 1 < text_.num_hidden_layers) {
        const auto& next          = parameters_.layers[layer_idx + 1];
        const std::size_t l2_size = device_.props.l2CacheSize > 0
                                        ? static_cast<std::size_t>(device_.props.l2CacheSize)
                                        : 0;
        std::size_t left = l2_size > 0
                               ? (T == 1 ? (l2_size * 7) / 8 : (l2_size * 3) / 4)
                               : (T == 1 ? 40ULL << 20 : 16ULL << 20);
        int spans        = 0;
        const auto add   = [&](const void* data, std::size_t bytes) {
            if (spans == ops::MoeL2Warm::kSpans || left < 16 || data == nullptr ||
                reinterpret_cast<std::uintptr_t>(data) % 16 != 0 || bytes < 16) {
                return;
            }
            const std::size_t take      = std::min(bytes, left);
            source.l2_warm.ptr[spans]   = data;
            source.l2_warm.bytes[spans] = take;
            left -= take;
            ++spans;
        };
        const auto add_linear = [&](const LinearParameters& linear) {
            add(linear.weight.payload, linear.weight.payload_bytes);
        };
        add(next.attn_hc.fn.data, next.attn_hc.fn.bytes());
        add_linear(next.attention.query_down);
        add_linear(next.attention.latent);
        add_linear(next.attention.query_up);
        add_linear(next.attention.wo_b);
    }

    // Streamed prefill chunk: read copied-ahead experts from the ExpertStream ring.
    offload::ExpertStream* const streaming =
        eager_ && !experts_.resident && experts_.stream != nullptr && experts_.stream->active()
            ? experts_.stream
            : nullptr;
    if (streaming != nullptr) {
        if (stream_.first) { streaming->before_experts(layer_idx, s); }
        source.prefetched      = streaming->slots(layer_idx);
        source.prefetch_base   = streaming->base(layer_idx);
        source.prefetch_stride = streaming->pitch(layer_idx);
        if (streaming->complete(layer_idx)) {
            source.staging_slots  = 0;
            source.overlap_stream = nullptr;
            source.fetch          = ops::MoeFetchChannel{};
            source.cpu            = ops::MoeCpuChannel{};
        }
    }

    ops::projection_fp32(x_norm, p.router, router_logits, s, &work_);
    const ops::MoeRoutePlan planned = ops::moe_route_dispatch_plan_noaux_tc(
        router_logits, p.router_bias, text_.routed_scaling_factor, K, routing, dispatch, route_log,
        x_norm, source, max_jobs, expert_ws.data, outputs, s, ops::NoauxScore::SqrtSoftplus);
    if (route_tap != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(route_tap->data, routing.ids.data, routing.ids.bytes(),
                                   cudaMemcpyDeviceToDevice, s));
    }
    ops::moe_experts(x_norm, dispatch, source, K, max_jobs, expert_ws.data, outputs, s,
                     /*wait_for_cpu=*/false, planned);
    if (streaming != nullptr && stream_.last) { streaming->after_experts(layer_idx, s); }

    // Shared SwiGLU expert overlaps CPU-served misses (or fork staging/compute).
    Tensor shared_gate = work_.alloc(DType::BF16, {I, T});
    Tensor shared_up   = work_.alloc(DType::BF16, {I, T});
    Tensor shared_prod = work_.alloc(DType::BF16, {I, T});
    Tensor shared_down = work_.alloc(DType::BF16, {H, T});
    project(x_norm, p.shared_w1, shared_gate, work_, s);
    project(x_norm, p.shared_w3, shared_up, work_, s);
    ops::silu_mul_clamped(shared_gate, shared_up, text_.swiglu_limit, shared_prod, s);
    project(shared_prod, p.shared_w2, shared_down, work_, s);

    ops::moe_experts_cpu_wait(x_norm, dispatch, source, max_jobs, expert_ws.data, outputs, s);
    ops::moe_combine(outputs, routing, shared_down, y, s);
    return y;
}

} // namespace infernix::models::deepseek_v41::execution
