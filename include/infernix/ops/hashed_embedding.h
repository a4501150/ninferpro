#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/// Dequantizes raw MXFP8 (E4M3 data + E8M0 block scales) hashed embedding rows directly on GPU.
/// Each row stores `head_dim` FP8 E4M3FN bytes followed by `head_dim / block_size` E8M0 scale
/// bytes (`row_bytes = head_dim + head_dim / block_size`).
///   raw_rows: contiguous U8 [n_hash_cols * row_bytes, T]
///   out_bf16: contiguous BF16 [n_hash_cols * head_dim, T]
void hashed_embedding_dequant_mxfp8(const Tensor& raw_rows, int head_dim, int block_size,
                                    Tensor& out_bf16, cudaStream_t stream);

/// Engram-style gated residual update:
///   residual: BF16 [S*H, T]; kv: FP32 [(S+1)*H, T] (rows 0..S*H-1 are `key` in stream-major
///   order, rows S*H..(S+1)*H-1 are the shared `value`); q_weight, k_weight: BF16 [H, S];
///   out: BF16 [S*H, T] (may alias residual).
/// Per (token t, stream s), over d in [0,H):
///   rstd = rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps)
///   dot  = sum_d h_d * (q_weight[d,s]*k_weight[d,s]) * key_d * rstd * H^-0.5
///   gate = sigmoid(copysign(sqrt(max(|dot|, clamp_value)), dot))
///   out[s*H+d, t] = BF16(h_d + gate * value_d)
/// where h = FP32(residual) and key = kv[s*H+d, t], value = kv[S*H+d, t].
void hashed_embedding_gate(const Tensor& residual, const Tensor& kv, const Tensor& q_weight,
                           const Tensor& k_weight, float eps, float clamp_value, Tensor& out,
                           cudaStream_t stream);

} // namespace infernix::ops
