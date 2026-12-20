#include "models/deepseek_v41/execution/dspark.h"
#include "models/deepseek_v41/execution/forward.h"

#include "infernix/ops/activation_quant.h"
#include "infernix/ops/complex_rope.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/low_rank_transition_head.h"
#include "infernix/ops/mhc.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "infernix/ops/prepare_masked_block.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/silu_mul.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::deepseek_v41::execution {
namespace {

constexpr std::size_t kAlign = 256;

std::int32_t dim(std::uint64_t v) noexcept { return static_cast<std::int32_t>(v); }
std::size_t aligned(std::size_t bytes) noexcept { return (bytes + kAlign - 1U) / kAlign * kAlign; }

void project(const Tensor& x, const LinearParameters& p, Tensor& out, WorkspaceArena& work,
             cudaStream_t s) {
    ops::linear(x, p.weight, out, p.policy, work, s);
}

ops::offloaded_moe::Geometry dspark_geometry(const DSparkConfig& c) noexcept {
    return {.hidden       = dim(c.hidden_size),
            .intermediate = dim(c.moe_intermediate),
            .swiglu_limit = c.swiglu_limit};
}

} // namespace

DSpark::DSpark(const Parameters& parameters, DeviceContext& device, WorkspaceArena& work,
               std::vector<ops::WindowRingView> ring, const std::int32_t* identity_frames,
               std::int32_t token_domain, std::uint32_t* error)
    : parameters_(parameters), p_(parameters.dspark.value()),
      config_(*parameters.model.config().dspark), device_(device), work_(work),
      ring_(std::move(ring)), identity_frames_(identity_frames), token_domain_(token_domain),
      error_(error) {
    if (ring_.size() != config_.num_hidden_layers || p_.layers.size() != config_.num_hidden_layers ||
        identity_frames_ == nullptr || token_domain_ <= 0 ||
        token_domain_ > dim(config_.vocab_size)) {
        throw std::invalid_argument("DeepSeek-V4.1 DSpark: incomplete ring, frames, or domain");
    }
}

std::size_t DSpark::workspace_bytes(const Config& config, std::int32_t max_batch,
                                    std::int32_t context_columns) {
    if (!config.dspark) { return 0; }
    const DSparkConfig& c = *config.dspark;
    const std::size_t bf = 2, f32 = 4;
    const std::size_t h = c.hidden_size, s = c.hc_streams, d = c.head_dim;
    const std::size_t qw = c.query_width(), rows = (2U + s) * s;
    const std::size_t i = c.moe_intermediate, e = c.experts, k = c.top_k;
    const std::size_t v = c.vocab_size;

    const auto exl3_ws = [&](std::int32_t n_out, std::int32_t k_in, std::int32_t cols) {
        return std::max(
            ops::linear_workspace_capacity_bytes(QType::EXL3_MUL1_3, n_out, k_in,
                                                 ops::LinearPolicy::A16Only, 1, cols),
            ops::linear_workspace_capacity_bytes(QType::EXL3_MUL1_2_5, n_out, k_in,
                                                 ops::LinearPolicy::A16Only, 1, cols));
    };

    // Materialize peak (up to context_columns columns).
    const std::int32_t ct = std::max<std::int32_t>(context_columns, 1);
    const std::size_t mat_lin =
        std::max(exl3_ws(dim(h), dim(c.feature_width()), ct), exl3_ws(dim(d), dim(h), ct));
    const std::size_t mat_peak =
        2U * aligned(h * ct * bf) + 2U * aligned(d * ct * bf) + aligned(mat_lin);

    // Propose peak (T = max_batch * block_size).
    const std::int32_t pt = std::max<std::int32_t>(max_batch, 1) * dim(c.block_size);
    const std::size_t prop_lin = std::max({
        exl3_ws(dim(c.q_lora_rank), dim(h), pt),
        exl3_ws(dim(qw), dim(c.q_lora_rank), pt),
        exl3_ws(dim(d), dim(h), pt),
        exl3_ws(dim(h), dim(c.o_groups * c.o_lora_rank), pt),
        exl3_ws(dim(i), dim(h), pt),
        exl3_ws(dim(h), dim(i), pt),
        exl3_ws(dim(v), dim(h), pt),
        ops::linear_grouped_workspace_capacity_bytes(
            QType::EXL3_MUL1_3, dim(c.o_groups), dim(c.o_lora_rank), dim(qw / c.o_groups),
            ops::LinearPolicy::A16Only, 1, pt),
    });

    const std::size_t across = aligned(s * h * pt * bf) + aligned(s * pt * f32);
    const std::size_t per_layer = aligned(s * pt * f32);
    const std::size_t attn_phase =
        aligned(rows * pt * f32) + aligned(s * pt * f32) + aligned(s * s * pt * f32) +
        aligned(h * pt * bf) + 2U * aligned(c.q_lora_rank * pt * bf) + 2U * aligned(qw * pt * bf) +
        2U * aligned(d * pt * bf) +
        aligned(ops::window_block_latent_attention_workspace_bytes(dim(c.heads), dim(d), pt, 0)) +
        aligned(static_cast<std::size_t>(c.o_groups) * c.o_lora_rank * pt * bf) +
        aligned(h * pt * bf) + aligned(prop_lin);

    const std::int32_t entries  = dim(k) * pt;
    const std::int32_t max_jobs = std::min(dim(e), entries);
    const std::size_t moe_ws    = ops::moe_experts_workspace_bytes(
        max_jobs, entries, pt, ops::offloaded_moe::ExpertActivation::kA16,
        ops::offloaded_moe::WideA16::kExact, dspark_geometry(c),
        ops::offloaded_moe::ExpertBankKind::kExl3);
    const std::size_t ffn_phase =
        aligned(rows * pt * f32) + aligned(s * pt * f32) + aligned(s * s * pt * f32) +
        2U * aligned(h * pt * bf) + aligned(e * pt * f32) + aligned(k * pt * 4U) +
        aligned(k * pt * f32) + aligned(pt * f32) +
        aligned(ops::moe_dispatch_bytes(dim(e), entries)) + aligned(h * k * pt * bf) +
        aligned(moe_ws) + 3U * aligned(i * pt * bf) + aligned(h * pt * bf) + aligned(prop_lin);

    const std::size_t head_phase =
        2U * aligned(h * pt * bf) + aligned(v * pt * bf) +
        aligned(ops::low_rank_transition_sample_workspace_bytes(std::max<std::int32_t>(max_batch, 1))) +
        aligned(prop_lin);

    const std::size_t prop_peak =
        across + std::max({per_layer + attn_phase, per_layer + ffn_phase, head_phase});

    constexpr std::size_t kSlack = 8ULL << 20;
    return std::max(mat_peak, prop_peak) + kSlack;
}

void DSpark::materialize(const DSparkContextCall& call) {
    const cudaStream_t s = device_.stream;
    const std::int32_t B = call.batch, W = call.width, T = B * W;
    const std::int32_t H = dim(config_.hidden_size), D = dim(config_.head_dim);
    if (B <= 0 || W <= 0 || call.features.dtype != DType::BF16 ||
        !call.features.is_contiguous() || call.features.ne[0] != dim(config_.feature_width()) ||
        call.features.ne[1] != T || call.positions.ne[0] != T || call.table_rows.ne[0] != B ||
        call.counts.ne[0] != B) {
        throw std::invalid_argument("DeepSeek-V4.1 DSpark materialize: invalid call geometry");
    }

    work_.reset();
    Tensor main_raw = work_.alloc(DType::BF16, {H, T});
    Tensor main_x   = work_.alloc(DType::BF16, {H, T});
    project(call.features, p_.main_proj, main_raw, work_, s);
    ops::rmsnorm(main_raw, p_.main_norm, config_.rms_norm_eps, /*unit_offset=*/false, main_x, s);

    Tensor kv_raw = work_.alloc(DType::BF16, {D, T});
    Tensor kv     = work_.alloc(DType::BF16, {D, T});
    for (std::uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
        const auto& a = p_.layers[l].attention;
        project(main_x, a.latent, kv_raw, work_, s);
        ops::rmsnorm(kv_raw, a.latent_norm, config_.rms_norm_eps, /*unit_offset=*/false, kv, s);
        ops::complex_rope(kv, call.positions, 1, D, p_.rope_window, /*inverse=*/false, s);
        ops::activation_quant_inplace(kv, 32, ops::SimQuantCodec::Fp8E4m3,
                                      ops::SimScaleFormat::E8M0, s);
        ops::window_ring_write_committed(kv, call.positions, call.table_rows, call.counts, B, W,
                                         ring_[l], s);
    }
}

void DSpark::propose(const DSparkProposalCall& call) {
    const cudaStream_t s = device_.stream;
    const std::int32_t B = call.batch, W = call.width, T = B * W;
    const std::int32_t H = dim(config_.hidden_size), S = dim(config_.hc_streams),
                       D = dim(config_.head_dim), QW = dim(config_.query_width()),
                       QR = dim(config_.q_lora_rank), I = dim(config_.moe_intermediate),
                       E = dim(config_.experts), K = dim(config_.top_k),
                       V = dim(config_.vocab_size), rows = (2 + S) * S;
    if (B < 1 || B > 8 || W != dim(config_.block_size) || call.configs == nullptr) {
        throw std::invalid_argument("DeepSeek-V4.1 DSpark propose: invalid batch or block width");
    }

    work_.reset();

    // 1. Build [anchor, noise, noise, noise, noise] ids and [F, F+1, F+2, F+3, F+4] positions.
    Tensor ids_2d = call.ids;
    Tensor pos_2d = call.positions;
    ops::prepare_masked_block(call.anchors, call.frontiers, call.valid_columns,
                              dim(config_.noise_token_id), ids_2d, pos_2d, s);
    const Tensor ids_flat = ids_2d.view({T});
    const Tensor pos_flat = pos_2d.view({T});

    // 2. Embed draft block + expand to S=4 mHC streams + initialize pre_mix = [1, 0, 0, 0].
    Tensor residual = work_.alloc(DType::BF16, {S * H, T});
    Tensor prev_pre = work_.alloc(DType::FP32, {S, T});
    {
        auto scope = work_.scope();
        Tensor x0  = work_.alloc(DType::BF16, {H, T});
        ops::embedding(ids_flat, parameters_.token_embedding, x0, s,
                       DeviceFault{.word = error_, .value = kErrorTokenId});
        ops::hyper_connection_expand(x0, S, residual, s);
    }
    ops::mhc_init_pre_one_hot(prev_pre, S, s);

    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(D));
    const auto geometry    = dspark_geometry(config_);

    // 3. Three DSpark blocks (identical mHC + bidirectional sliding-window attention + resident MoE).
    for (std::uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
        const DSparkBlockParameters& block = p_.layers[l];
        auto layer_scope                   = work_.scope();
        Tensor attn_pre                    = work_.alloc(DType::FP32, {S, T});

        // ---- Attention half-block ----
        {
            auto scope       = work_.scope();
            Tensor projected = work_.alloc(DType::FP32, {rows, T});
            Tensor post      = work_.alloc(DType::FP32, {S, T});
            Tensor comb      = work_.alloc(DType::FP32, {S, S, T});
            Tensor comb_2d   = comb.view({S * S, T});
            ops::projection_fp32(residual, block.attn_hc.fn, projected, s, &work_);
            ops::mhc_mix_projected(residual, projected, block.attn_hc.base, block.attn_hc.scale, S,
                                   dim(config_.hc_sinkhorn_iters), config_.rms_norm_eps,
                                   config_.hc_eps, attn_pre, post, comb_2d, s);

            Tensor x_norm = work_.alloc(DType::BF16, {H, T});
            ops::mhc_collapse_rmsnorm(residual, prev_pre, block.input_norm, S, config_.rms_norm_eps,
                                      x_norm, s);

            const auto& a   = block.attention;
            Tensor qr_raw   = work_.alloc(DType::BF16, {QR, T});
            Tensor qr_norm  = work_.alloc(DType::BF16, {QR, T});
            Tensor q        = work_.alloc(DType::BF16, {QW, T});
            Tensor kv_raw   = work_.alloc(DType::BF16, {D, T});
            Tensor kv       = work_.alloc(DType::BF16, {D, T});
            Tensor attn_out = work_.alloc(DType::BF16, {QW, T});

            project(x_norm, a.query_down, qr_raw, work_, s);
            ops::rmsnorm(qr_raw, a.query_norm, config_.rms_norm_eps, false, qr_norm, s);
            project(qr_norm, a.query_up, q, work_, s);
            ops::complex_rope(q, pos_flat, dim(config_.heads), D, p_.rope_window, false, s);

            project(x_norm, a.latent, kv_raw, work_, s);
            ops::rmsnorm(kv_raw, a.latent_norm, config_.rms_norm_eps, false, kv, s);
            ops::complex_rope(kv, pos_flat, 1, D, p_.rope_window, false, s);
            ops::activation_quant_inplace(kv, 32, ops::SimQuantCodec::Fp8E4m3,
                                          ops::SimScaleFormat::E8M0, s);

            const std::size_t attn_ws_bytes =
                ops::window_block_latent_attention_workspace_bytes(dim(config_.heads), D, T, 0);
            const DeviceSpan attn_ws =
                attn_ws_bytes > 0 ? work_.alloc_bytes(attn_ws_bytes) : DeviceSpan{};
            ops::window_block_latent_attention(q, kv, ring_[l], a.sink, call.frontiers,
                                               call.table_rows, B, W, dim(config_.window_size),
                                               attn_scale, 0, attn_ws.data, attn_ws.bytes, attn_out,
                                               s);
            ops::complex_rope(attn_out, pos_flat, dim(config_.heads), D, p_.rope_window,
                              /*inverse=*/true, s);
            ops::activation_quant_inplace(attn_out, 32, ops::SimQuantCodec::Fp8E4m3,
                                          ops::SimScaleFormat::E8M0, s);

            Tensor attn_groups =
                work_.alloc(DType::BF16, {dim(config_.o_groups * config_.o_lora_rank), T});
            ops::linear_grouped(attn_out, std::span<const Weight>(a.wo_a_weights), attn_groups,
                                a.wo_a_policy, work_, s);
            Tensor attn_y = work_.alloc(DType::BF16, {H, T});
            project(attn_groups, a.wo_b, attn_y, work_, s);
            ops::mhc_update(attn_y, post, comb, residual, residual, s);
        }

        // ---- FFN / MoE half-block (100% VRAM-resident EXL3 routed experts + shared SwiGLU) ----
        {
            auto scope       = work_.scope();
            Tensor projected = work_.alloc(DType::FP32, {rows, T});
            Tensor post      = work_.alloc(DType::FP32, {S, T});
            Tensor comb      = work_.alloc(DType::FP32, {S, S, T});
            Tensor comb_2d   = comb.view({S * S, T});
            ops::projection_fp32(residual, block.ffn_hc.fn, projected, s, &work_);
            ops::mhc_mix_projected(residual, projected, block.ffn_hc.base, block.ffn_hc.scale, S,
                                   dim(config_.hc_sinkhorn_iters), config_.rms_norm_eps,
                                   config_.hc_eps, prev_pre, post, comb_2d, s);

            Tensor x_norm = work_.alloc(DType::BF16, {H, T});
            ops::mhc_collapse_rmsnorm(residual, attn_pre, block.post_attention_norm, S,
                                      config_.rms_norm_eps, x_norm, s);

            const auto& m         = block.moe;
            const auto& planes    = m.bank->planes;
            const auto* dev_ptr   = reinterpret_cast<const std::uint8_t*>(planes.device_records);
            Tensor router_logits  = work_.alloc(DType::FP32, {E, T});
            ops::MoeRouting routing{work_.alloc(DType::I32, {K, T}),
                                    work_.alloc(DType::FP32, {K, T}),
                                    work_.alloc(DType::FP32, {T})};
            const DeviceSpan d_span = work_.alloc_bytes(ops::moe_dispatch_bytes(E, K * T));
            ops::MoeDispatch dispatch = ops::carve_moe_dispatch(d_span.data, E, K * T);
            Tensor outputs            = work_.alloc(DType::BF16, {H, K * T});
            const std::int32_t max_jobs = std::min(E, K * T);
            const DeviceSpan expert_ws  = work_.alloc_bytes(ops::moe_experts_workspace_bytes(
                max_jobs, K * T, T, ops::offloaded_moe::ExpertActivation::kA16,
                ops::offloaded_moe::WideA16::kExact, geometry,
                ops::offloaded_moe::ExpertBankKind::kExl3));

            ops::MoeExpertSource source{
                .frame_base    = dev_ptr,
                .frames        = identity_frames_,
                .host_records  = dev_ptr,
                .error         = error_,
                .record_stride = planes.record_stride,
                .scales        = nullptr,
                .activation    = ops::offloaded_moe::ExpertActivation::kA16,
                .wide_a16      = ops::offloaded_moe::WideA16::kExact,
                .geometry      = geometry,
                .staging_base  = nullptr,
                .staging_slots = 0,
                .frame_stride  = planes.record_stride,
                .bank          = ops::MoeWeightBank{
                    .gate_up_format = planes.gate_up_format,
                    .down_format    = planes.down_format,
                    .record_bytes   = (planes.record_bytes + 15U) / 16U * 16U,
                },
            };

            ops::projection_fp32(x_norm, m.router, router_logits, s, &work_);
            const ops::MoeRoutePlan planned = ops::moe_route_dispatch_plan_noaux_tc(
                router_logits, m.router_bias, config_.routed_scaling_factor, K, routing, dispatch,
                nullptr, x_norm, source, max_jobs, expert_ws.data, outputs, s,
                ops::NoauxScore::SqrtSoftplus);
            ops::moe_experts(x_norm, dispatch, source, K, max_jobs, expert_ws.data, outputs, s,
                             /*wait_for_cpu=*/false, planned);

            Tensor sh_gate = work_.alloc(DType::BF16, {I, T});
            Tensor sh_up   = work_.alloc(DType::BF16, {I, T});
            Tensor sh_prod = work_.alloc(DType::BF16, {I, T});
            Tensor sh_down = work_.alloc(DType::BF16, {H, T});
            project(x_norm, m.shared_w1, sh_gate, work_, s);
            project(x_norm, m.shared_w3, sh_up, work_, s);
            ops::silu_mul_clamped(sh_gate, sh_up, config_.swiglu_limit, sh_prod, s);
            project(sh_prod, m.shared_w2, sh_down, work_, s);

            Tensor moe_y = work_.alloc(DType::BF16, {H, T});
            ops::moe_combine(outputs, routing, sh_down, moe_y, s);
            ops::mhc_update(moe_y, post, comb, residual, residual, s);
        }
    }

    // 4. Final collapse, frozen target LM head, and sequential Markov + confidence head.
    {
        auto scope         = work_.scope();
        Tensor h_collapsed = work_.alloc(DType::BF16, {H, T});
        Tensor h_normed    = work_.alloc(DType::BF16, {H, T});
        Tensor base_logits = work_.alloc(DType::BF16, {V, T});
        ops::mhc_collapse(residual, prev_pre, S, h_collapsed, s);
        ops::rmsnorm(h_collapsed, p_.final_norm, config_.rms_norm_eps, false, h_normed, s);
        project(h_normed, parameters_.output_head, base_logits, work_, s);

        const std::size_t lrt_bytes = ops::low_rank_transition_sample_workspace_bytes(B);
        const DeviceSpan lrt_ws     = work_.alloc_bytes(lrt_bytes);
        Tensor drafts_out           = call.drafts;
        Tensor cands_out            = call.candidates;
        Tensor q_out                = call.proposal_q;
        Tensor conf_out             = call.confidence;
        ops::low_rank_transition_sample(base_logits, h_collapsed, p_.markov_w1, p_.markov_w2,
                                        p_.confidence_proj, call.anchors, call.frontiers,
                                        call.configs, token_domain_, B, W, lrt_ws.data,
                                        lrt_ws.bytes, drafts_out, cands_out, q_out, conf_out, s);
    }
}

} // namespace infernix::models::deepseek_v41::execution
