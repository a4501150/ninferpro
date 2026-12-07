// Register-streamed BF16 LinearSwiGLU for small T (shared expert gate/up [1280,2560] -> [640] or
// [1024,2048] -> [512]). Instantiates the shared stream_pair.cuh template with BF16 vector loads.

#include "core/weight.h"
#include "ops/linear_swiglu/bf16/bf16_linear_swiglu_kernels.h"
#include "ops/linear_swiglu/stream_pair.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

struct Bf16StreamPairWeights {
    const __nv_bfloat16* __restrict__ data;
    int stride;

    template <int kChunks>
    struct Storage {
        uint4 w[2][kChunks];
    };

    template <int kChunks>
    __device__ __forceinline__ void load(Storage<kChunks>& s, int m_rows, int row_in_half,
                                         int lane) const {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const __nv_bfloat16* row =
                data + (static_cast<std::int64_t>(h) * m_rows + row_in_half) * stride;
#pragma unroll
            for (int m = 0; m < kChunks; ++m) {
                s.w[h][m] = ld_nc_na<uint4>(row + m * 256 + lane * 8);
            }
        }
    }

    template <int kChunks>
    __device__ __forceinline__ void decode(const Storage<kChunks>& s, int half, int chunk,
                                           float (&w)[8]) const {
        stream_pair_widen_bf16x8(s.w[half][chunk], w);
    }
};

} // namespace

bool bf16_linear_swiglu_stream_pair_supported(const Tensor& x, const Weight& w,
                                              const Tensor& out) noexcept {
    const int stride = w.padded_shape[1] >= w.k ? w.padded_shape[1] : w.k;
    return w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous && w.qdata != nullptr &&
           reinterpret_cast<std::uintptr_t>(w.qdata) % 16 == 0 && stride % 8 == 0 &&
           (x.ne[0] == 2560 || x.ne[0] == 2048) && w.k == x.ne[0] && w.n == 2 * out.ne[0] &&
           x.ne[1] >= 1 && x.ne[1] <= kBf16LinearSwiGluStreamMaxColumns;
}

void bf16_linear_swiglu_stream_pair_launch(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    if (!bf16_linear_swiglu_stream_pair_supported(x, w, out)) {
        throw std::invalid_argument("BF16 LinearSwiGLU stream pair: unsupported problem");
    }
    const int stride = w.padded_shape[1] >= w.k ? w.padded_shape[1] : w.k;
    const Bf16StreamPairWeights weights{static_cast<const __nv_bfloat16*>(w.qdata), stride};
    launch_linear_swiglu_stream_pair(static_cast<const __nv_bfloat16*>(x.data), weights, x.ne[0],
                                     out.ne[0], x.ne[1], static_cast<__nv_bfloat16*>(out.data),
                                     "BF16 LinearSwiGLU stream pair", stream);
}

} // namespace infernix::ops::detail
