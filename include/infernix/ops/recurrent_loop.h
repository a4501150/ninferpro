#pragma once

// Model-agnostic recurrent-depth loop and low-rank adapter Ops (all FP32 arithmetic over
// column-major [features, columns] tensors).
//
// Conventions:
//   - Activation matrices are contiguous BF16 [features, T] (column t is contiguous).
//   - Weight matrices are FP32:
//       * input projections A: [in_dim, rank]  (row r of A is contiguous: a[r * in_dim + k])
//       * output projections B: [out_dim, rank] (column r of B is contiguous: b[r * out_dim + o])
//   - Norm weights are 1.0-centered FP32 [streams * hidden] (x * inv_rms * w).
//   - All Ops are deterministic, CUDA-Graph safe, and own no persistent mutable device state.

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

inline constexpr std::int32_t kRecurrentLoopChunkTokens = 512;

/// Transient workspace capacity for recurrent_workspace_entry over T in [1, max_tokens].
[[nodiscard]] std::size_t recurrent_workspace_entry_workspace_bytes(std::int32_t streams,
                                                                    std::int32_t hidden,
                                                                    std::int32_t rank,
                                                                    std::int32_t max_tokens);

/// Transient workspace capacity for recurrent_cross_pass_mixer over T in [1, max_tokens].
[[nodiscard]] std::size_t recurrent_cross_pass_mixer_workspace_bytes(std::int32_t streams,
                                                                     std::int32_t hidden,
                                                                     std::int32_t rank,
                                                                     std::int32_t max_tokens);

/// Transient workspace capacity for lora_add / lora_add_pair over T in [1, max_tokens].
[[nodiscard]] std::size_t lora_add_workspace_bytes(std::int32_t rank, std::int32_t max_tokens);

/// Multi-stream workspace entry for an extra recurrent pass:
///   ns      = PerStreamRMSNorm(prev_state, norm_s_w, eps)
///   na      = PerStreamRMSNorm(anchor,     norm_a_w, eps)
///   rms_a   = sqrt(mean_d(anchor^2) + eps) per stream
///   s_hat   = mul_ref_rms ? ns * rms_a : ns * (rms_a / sqrt(mean_d(ns^2) + eps))
///   delta   = entry_b @ (entry_a @ [ns; na])
///   out     = bf16(anchor + gs_eff * (s_hat - anchor) + gm_eff * delta)
///
/// `anchor`, `prev_state`, `out`: contiguous BF16 [S*H, T] (`out` may alias `prev_state` or `anchor`).
/// `norm_s_w`, `norm_a_w`, `gs_eff`, `gm_eff`: contiguous FP32 [S*H].
/// `entry_a`: contiguous FP32 [2*S*H, R]; `entry_b`: contiguous FP32 [S*H, R].
void recurrent_workspace_entry(const Tensor& anchor, const Tensor& prev_state,
                               const Tensor& norm_s_w, const Tensor& norm_a_w,
                               const Tensor& entry_a, const Tensor& entry_b,
                               const Tensor& gs_eff, const Tensor& gm_eff,
                               std::int32_t streams, std::int32_t hidden, float eps,
                               bool mul_ref_rms, Tensor& out, WorkspaceArena& workspace,
                               cudaStream_t stream);

/// Multi-stream cross-pass residual mixer before a core block:
///   u     = PerStreamRMSNorm(prev_state, norm_w, eps)
///   delta = mix_b @ (mix_a @ u)
///   out   = bf16(x + dk_eff * x + g_eff * delta)
///
/// `x`, `prev_state`, `out`: contiguous BF16 [S*H, T] (`out` may alias `x`).
/// `norm_w`, `g_eff`, `dk_eff`: contiguous FP32 [S*H].
/// `mix_a`: contiguous FP32 [S*H, R]; `mix_b`: contiguous FP32 [S*H, R].
void recurrent_cross_pass_mixer(const Tensor& x, const Tensor& prev_state,
                                const Tensor& norm_w, const Tensor& mix_a, const Tensor& mix_b,
                                const Tensor& g_eff, const Tensor& dk_eff,
                                std::int32_t streams, std::int32_t hidden, float eps,
                                Tensor& out, WorkspaceArena& workspace, cudaStream_t stream);

/// Low-rank additive projection: y += b_eff @ (a @ x) in FP32, rounded once to y's dtype.
///
/// `x`: contiguous BF16 [K, T].
/// `a`: contiguous FP32 [K, R]; `b_eff`: contiguous FP32 [N, R].
/// `y`: BF16 or FP32 [N, T] with contiguous dim 0 and column stride nb[1] >= N * sizeof(elem).
/// `tmp`: caller-provided scratch FP32 [R, min(T, kRecurrentLoopChunkTokens)] (avoids arena use
/// on concurrent streams).
void lora_add(const Tensor& x, const Tensor& a, const Tensor& b_eff, Tensor& y, Tensor& tmp,
              cudaStream_t stream);

/// Convenience overload carving `tmp` from `workspace` in a local scope.
void lora_add(const Tensor& x, const Tensor& a, const Tensor& b_eff, Tensor& y,
              WorkspaceArena& workspace, cudaStream_t stream);

/// Paired low-rank additive projection sharing one input projection `tmp = a @ x`:
///   y0 += b_eff_0 @ tmp
///   y1 += b_eff_1 @ tmp
void lora_add_pair(const Tensor& x, const Tensor& a, const Tensor& b_eff_0, const Tensor& b_eff_1,
                   Tensor& y0, Tensor& y1, WorkspaceArena& workspace, cudaStream_t stream);

/// Ratio-preserving contrastive hidden extrapolation between two pass states:
///   ext = cur + omega * (cur - ref)
///   out = bf16(ext * (rms(cur) / rms(ext)))
///
/// When `global_rms` is true, RMS is computed over all `S*H` elements of each column; when false,
/// RMS is computed independently per stream of `H` elements. `out` may alias `cur`.
void loop_cd_hidden(const Tensor& cur, const Tensor& ref, float omega, std::int32_t streams,
                    std::int32_t hidden, bool global_rms, float eps, Tensor& out,
                    cudaStream_t stream);

} // namespace infernix::ops
