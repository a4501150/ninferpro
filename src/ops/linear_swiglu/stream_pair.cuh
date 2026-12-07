#pragma once

// Register-streamed small-T LinearSwiGLU template (gate/up [2*M, K] -> [M], e.g. shared experts).
// Each warp owns one output row i, preloads every K-chunk of gate row i and up row M + i into
// registers via WeightTrait before streaming x in kPassCols-column passes, reduces each column
// with the lane-chunk butterfly order (lane l owns k = 8l + 256m, fmaf in k order), and writes
// bf16(SiLU(gate) * up) in FP32. Column outputs are invariant to batch width.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {

inline constexpr int kStreamPairWarps    = 4; // output rows per CTA
inline constexpr int kStreamPairPassCols = 8;

__device__ __forceinline__ void stream_pair_widen_bf16x8(uint4 bits, float (&dst)[8]) {
    const float2 a = bf16x2_bits_to_float2(bits.x);
    const float2 b = bf16x2_bits_to_float2(bits.y);
    const float2 c = bf16x2_bits_to_float2(bits.z);
    const float2 d = bf16x2_bits_to_float2(bits.w);
    dst[0] = a.x;
    dst[1] = a.y;
    dst[2] = b.x;
    dst[3] = b.y;
    dst[4] = c.x;
    dst[5] = c.y;
    dst[6] = d.x;
    dst[7] = d.y;
}

template <int kK, class WeightTrait>
__global__ __launch_bounds__(kStreamPairWarps * 32) void linear_swiglu_stream_pair_kernel(
    const __nv_bfloat16* __restrict__ x, WeightTrait weights, int m_rows, int columns,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kChunks = kK / 256;
    static_assert(kK % 256 == 0);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int i    = static_cast<int>(blockIdx.x) * kStreamPairWarps + warp;
    if (i >= m_rows) { return; }

    typename WeightTrait::template Storage<kChunks> held;
    weights.load(held, m_rows, i, lane);

#pragma unroll 1
    for (int c0 = 0; c0 < columns; c0 += kStreamPairPassCols) {
        const int pass = min(kStreamPairPassCols, columns - c0);
        float gate[kStreamPairPassCols];
        float up[kStreamPairPassCols];
#pragma unroll
        for (int c = 0; c < kStreamPairPassCols; ++c) {
            gate[c] = 0.0F;
            up[c]   = 0.0F;
        }
#pragma unroll
        for (int m = 0; m < kChunks; ++m) {
            const int kk = m * 256 + lane * 8;
            float wg[8];
            float wu[8];
            weights.decode(held, 0, m, wg);
            weights.decode(held, 1, m, wu);
#pragma unroll
            for (int c = 0; c < kStreamPairPassCols; ++c) {
                if (c < pass) {
                    float xv[8];
                    stream_pair_widen_bf16x8(
                        load_ldg<uint4>(x + static_cast<std::int64_t>(c0 + c) * kK + kk), xv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        gate[c] = fmaf(wg[j], xv[j], gate[c]);
                        up[c]   = fmaf(wu[j], xv[j], up[c]);
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < kStreamPairPassCols; ++c) {
            if (c < pass) {
                const float g = warp_sum(gate[c]);
                const float u = warp_sum(up[c]);
                if (lane == 0) {
                    out[static_cast<std::int64_t>(c0 + c) * m_rows + i] =
                        __float2bfloat16_rn(silu(g) * u);
                }
            }
        }
    }
}

template <class WeightTrait>
void launch_linear_swiglu_stream_pair(const __nv_bfloat16* x, WeightTrait weights, int k,
                                      int m_rows, int columns, __nv_bfloat16* out,
                                      const char* label, cudaStream_t stream) {
    const int blocks = (m_rows + kStreamPairWarps - 1) / kStreamPairWarps;
    if (k == 2560) {
        linear_swiglu_stream_pair_kernel<2560><<<blocks, kStreamPairWarps * 32, 0, stream>>>(
            x, weights, m_rows, columns, out);
    } else if (k == 2048) {
        linear_swiglu_stream_pair_kernel<2048><<<blocks, kStreamPairWarps * 32, 0, stream>>>(
            x, weights, m_rows, columns, out);
    } else {
        throw std::invalid_argument(std::string(label) + ": unsupported K");
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(error));
    }
}

} // namespace infernix::ops::detail
