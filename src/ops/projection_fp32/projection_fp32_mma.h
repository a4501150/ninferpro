#pragma once

// The tensor-core routes of projection_fp32: BF16 vocabulary heads at 1..16 columns, and
// q8_g32_fp16 vocabulary heads at every width (int8 codes widen exactly to BF16 and MMA
// accumulates each 32-element group in FP32 before applying its FP16 scale in FP32). Private to
// the Op.

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

inline constexpr int kProjectionMmaMaxColumns = 16;

[[nodiscard]] bool projection_fp32_bf16_mma_supported(int rows, int k, int columns) noexcept;
// BF16 [rows, K] row-major weight; out FP32 [rows, T].
void projection_fp32_bf16_mma(const Tensor& x, const void* weight, int rows, Tensor& out, cudaStream_t stream);

[[nodiscard]] bool projection_fp32_q8_mma_supported(int rows, int k, int padded_k, int columns) noexcept;
// Row-split q8_g32_fp16 [rows, K] weight; out FP32 [rows, T]. Column-invariant across every T.
void projection_fp32_q8_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops::detail
