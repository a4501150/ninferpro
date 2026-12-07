// Register-streamed Q8 LinearSwiGLU for small T (shared expert gate/up [1280,2560] -> [640] or
// [1024,2048] -> [512]). Instantiates the shared stream_pair.cuh template with Q8 row-group loads.

#include "core/weight.h"
#include "ops/linear_swiglu/q8/q8_linear_swiglu_kernels.h"
#include "ops/linear_swiglu/stream_pair.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

struct Q8StreamPairWeights {
    const std::uint8_t* __restrict__ codes;
    const std::uint8_t* __restrict__ scales;
    int padded_k;

    template <int kChunks>
    struct Storage {
        uint2 code[2][kChunks];
        float scale[2][kChunks];
    };

    template <int kChunks>
    __device__ __forceinline__ void load(Storage<kChunks>& s, int m_rows, int row_in_half,
                                         int lane) const {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const std::int64_t row        = static_cast<std::int64_t>(h) * m_rows + row_in_half;
            const std::uint8_t* code_row  = codes + row * padded_k;
            const std::uint8_t* scale_row = scales + row * (padded_k / 32) * 2;
#pragma unroll
            for (int m = 0; m < kChunks; ++m) {
                const int kk  = m * 256 + lane * 8;
                s.code[h][m]  = ld_nc_na<uint2>(code_row + kk);
                s.scale[h][m] = __half2float(
                    __ushort_as_half(ld_nc_na<std::uint16_t>(scale_row + (kk / 32) * 2)));
            }
        }
    }

    template <int kChunks>
    __device__ __forceinline__ void decode(const Storage<kChunks>& s, int half, int chunk,
                                           float (&w)[8]) const {
        const uint2 code  = s.code[half][chunk];
        const float scale = s.scale[half][chunk];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = static_cast<float>(
                       static_cast<std::int8_t>((i < 4 ? code.x : code.y) >> ((i & 3) * 8))) *
                   scale;
        }
    }
};

} // namespace

void q8_linear_swiglu_stream_pair_launch(const Tensor& x, const Weight& w, Tensor& out,
                                         cudaStream_t stream) {
    const int m_rows = out.ne[0], columns = x.ne[1];
    if ((x.ne[0] != 2560 && x.ne[0] != 2048) || w.k != x.ne[0] || w.n != 2 * m_rows ||
        columns <= 0) {
        throw std::invalid_argument("Q8 LinearSwiGLU stream pair: unsupported problem");
    }
    const Q8StreamPairWeights weights{static_cast<const std::uint8_t*>(w.qdata),
                                      static_cast<const std::uint8_t*>(w.scales),
                                      w.padded_shape[1]};
    launch_linear_swiglu_stream_pair(static_cast<const __nv_bfloat16*>(x.data), weights, x.ne[0],
                                     m_rows, columns, static_cast<__nv_bfloat16*>(out.data),
                                     "Q8 LinearSwiGLU stream pair", stream);
}

} // namespace infernix::ops::detail
