#include "core/weight.h"
#include "ops/common/math.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/q8/q8_gemv_launch.cuh"
#include "ops/linear_swiglu/q8/q8_linear_swiglu_kernels.h"

#include <cuda_bf16.h>

namespace infernix::ops::detail {
namespace {

struct Q8SwiGluPairEpilogue {
    __device__ __forceinline__ float apply_pair(int, int, float gate, float up) const {
        return silu(gate) * up;
    }
};

using Q8SwiGluDecodeR16Schedule = Q8A16GemvSchedule<16, 1, 2, 2048, 8>;

} // namespace

void q8_linear_swiglu_decode_pair_r16_launch(const Tensor& x, const Weight& w, Tensor& out,
                                             cudaStream_t stream) {
    launch_q8_a16_gemv<Q8SwiGluDecodeR16Schedule, Q8GemvPairedRows>(
        q8_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        Q8SwiGluPairEpilogue{}, stream);
}

} // namespace infernix::ops::detail
