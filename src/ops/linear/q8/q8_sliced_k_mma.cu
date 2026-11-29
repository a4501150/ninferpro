#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"
#include "ops/linear/q8/q8_launch.h"

namespace infernix::ops::detail {
void launch_q8_a16_sliced_r16_t8_w8_s1(const Tensor& x, const Weight& w, Tensor& out,
                                       cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_instances::SlicedR16T8W8S1>(
        q8_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

void launch_q8_a16_sliced_r16_t8_w8_s1_rows(const Tensor& x, const Weight& w,
                                            const LinearBf16RowParts& targets,
                                            cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_instances::SlicedR16T8W8S1>(
        q8_linear_operands(x, w), targets, LinearIdentityEpilogue{}, stream);
}

void launch_q8_a16_sliced_r16_t16_w8_s2(const Tensor& x, const Weight& w, Tensor& out,
                                        cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_instances::SlicedR16T16W8S2>(
        q8_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

void launch_q8_a16_sliced_r16_t16_w8_s2_rows(const Tensor& x, const Weight& w,
                                             const LinearBf16RowParts& targets,
                                             cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_instances::SlicedR16T16W8S2>(
        q8_linear_operands(x, w), targets, LinearIdentityEpilogue{}, stream);
}

void launch_q8_a16_sliced_r16_t16_w4_s2(const Tensor& x, const Weight& w, Tensor& out,
                                        cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_instances::SlicedR16T16W4S2>(
        q8_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

void launch_q8_a16_sliced_r16_t32_w4_s2(const Tensor& x, const Weight& w, Tensor& out,
                                        cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<q8_instances::SlicedR16T32W4S2>(
        q8_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}
} // namespace infernix::ops::detail
