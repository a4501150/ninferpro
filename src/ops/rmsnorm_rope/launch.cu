#include "ops/rmsnorm_rope/launch.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/rmsnorm_rope/kernel.cuh"

#include <cstdint>

namespace infernix::ops::detail {
namespace {

template <bool Pair, int QHeads, int KHeads, class Coefficients = NativeRopeCoefficients>
void launch_fixed(const Tensor& positions, const Tensor* q_norm_weight, const Tensor& k_norm_weight,
                  Tensor* q, Tensor& k, std::int32_t tokens, cudaStream_t stream, float epsilon,
                  const Coefficients& coefficients = {}) {
    constexpr int kQBlocks = (QHeads + 7) / 8;
    constexpr int kKBlocks = (KHeads + 7) / 8;
    constexpr int kThreads = (!Pair && KHeads < 8) ? KHeads * 32 : 256;
    const dim3 grid(tokens, Pair ? (kQBlocks + kKBlocks) : kKBlocks);
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(grid), dim3(kThreads), 0, stream},
        rmsnorm_rope_d128_kernel<Pair, QHeads, KHeads, Coefficients>,
        static_cast<const std::int32_t*>(positions.data),
        q_norm_weight == nullptr ? nullptr : static_cast<const __nv_bfloat16*>(q_norm_weight->data),
        static_cast<const __nv_bfloat16*>(k_norm_weight.data),
        q == nullptr ? nullptr : static_cast<__nv_bfloat16*>(q->data),
        static_cast<__nv_bfloat16*>(k.data), epsilon, coefficients));
}

// One warp per head, three heads per block. Measured optimum on sm_120a; the plateau is flat from
// two to nine heads per block, and both ends are worse - one warp per block does not hide the load
// latency, all eighteen heads in one block leaves four blocks for the whole card.
constexpr int kTextHeadsPerBlock = 3;

template <int QHeads, int KHeads>
void launch_text(const Tensor& positions, const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                 const Tensor& q_in, const Tensor& k_in, Tensor& q_out, Tensor& k_out,
                 std::int32_t tokens, cudaStream_t stream) {
    constexpr int kGroups = (QHeads + KHeads + kTextHeadsPerBlock - 1) / kTextHeadsPerBlock;
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(static_cast<unsigned>(tokens * kGroups)), dim3(kTextHeadsPerBlock * 32), 0, stream},
        rmsnorm_rope_d256_text_kernel<QHeads, KHeads, kTextHeadsPerBlock>,
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const __nv_bfloat162*>(q_norm_weight.data),
        static_cast<const __nv_bfloat162*>(k_norm_weight.data),
        static_cast<const __nv_bfloat162*>(q_in.data),
        static_cast<const __nv_bfloat162*>(k_in.data), static_cast<__nv_bfloat162*>(q_out.data),
        static_cast<__nv_bfloat162*>(k_out.data), tokens));
}

} // namespace

void rmsnorm_rope_pair_launch(const Tensor& positions, const Tensor& q_norm_weight,
                              const Tensor& k_norm_weight, Tensor& q, Tensor& k,
                              std::int32_t tokens, cudaStream_t stream) {
    if (q.ne[1] == 16 && k.ne[1] == 2) {
        launch_fixed<true, 16, 2>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, stream,
                                  detail::kRmsnormRopeD128Epsilon);
    } else {
        launch_fixed<true, 32, 8>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, stream,
                                  detail::kRmsnormRopeD128Epsilon);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rope_single_launch(const Tensor& positions, const Tensor& norm_weight, Tensor& x,
                                std::int32_t tokens, cudaStream_t stream) {
    if (x.ne[1] == 2) {
        launch_fixed<false, 16, 2>(positions, nullptr, norm_weight, nullptr, x, tokens, stream,
                                   detail::kRmsnormRopeD128Epsilon);
    } else {
        launch_fixed<false, 32, 8>(positions, nullptr, norm_weight, nullptr, x, tokens, stream,
                                   detail::kRmsnormRopeD128Epsilon);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rope_prepared_launch(const Tensor& positions, const Tensor* q_norm_weight,
                              const Tensor& k_norm_weight, const PreparedRope& prepared,
                              float epsilon, Tensor* q, Tensor& k, std::int32_t tokens,
                              cudaStream_t stream) {
    const PreparedRopeCoefficients coefficients{prepared};
    if (q != nullptr) {
        if (q->ne[1] == 16 && k.ne[1] == 2) {
            launch_fixed<true, 16, 2>(positions, q_norm_weight, k_norm_weight, q, k, tokens, stream,
                                      epsilon, coefficients);
        } else {
            launch_fixed<true, 32, 8>(positions, q_norm_weight, k_norm_weight, q, k, tokens, stream,
                                      epsilon, coefficients);
        }
    } else {
        if (k.ne[1] == 2) {
            launch_fixed<false, 16, 2>(positions, nullptr, k_norm_weight, nullptr, k, tokens,
                                       stream, epsilon, coefficients);
        } else {
            launch_fixed<false, 32, 8>(positions, nullptr, k_norm_weight, nullptr, k, tokens,
                                       stream, epsilon, coefficients);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rope_text_launch(const Tensor& positions, const Tensor& q_norm_weight,
                              const Tensor& k_norm_weight, const Tensor& q_in, const Tensor& k_in,
                              Tensor& q_out, Tensor& k_out, std::int32_t tokens,
                              cudaStream_t stream) {
    if (q_in.ne[1] == 16) {
        launch_text<16, 2>(positions, q_norm_weight, k_norm_weight, q_in, k_in, q_out, k_out,
                           tokens, stream);
    } else {
        launch_text<24, 4>(positions, q_norm_weight, k_norm_weight, q_in, k_in, q_out, k_out,
                           tokens, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
