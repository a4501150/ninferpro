#include "ops/linear/q8/q8_gemv_launch.cuh"
#include "ops/linear/q8/q8_grouped_sliced_k_launch.cuh"
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_mma_launch.cuh"
#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"
#include "ops/linear/q8/q8_stream_launch.cuh"
#include "ops/gdn_input_proj/q8/q8_gdn_conv_columns.cuh"

#include <stdexcept>

namespace infernix::ops::detail {
namespace {
// Qwen4-35B-A3B GDN q/k/v/z projection [12288,2048]: register-streamed decode up to 8 columns,
// MMA tiles beyond; fast routes mirror [16384,2560] specialized for K=2048.
template <int MaxCols, int ColsPerPass>
using Stream = Q8A16StreamSchedule<2048, 2, 1, 8, MaxCols, ColsPerPass, Q8StreamX::Shared, 2>;

template <class Output, class Epilogue>
void launch_decode_routes(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                          cudaStream_t stream) {
    if (operands.tokens <= 4) return launch_q8_a16_stream<Stream<4, 4>>(operands, output, epilogue, stream);
    launch_q8_a16_stream<Stream<8, 8>>(operands, output, epilogue, stream);
}

template <class Output>
void launch_routes(const Q8LinearOperands& operands, Output output, cudaStream_t stream) {
    const LinearIdentityEpilogue epilogue{};
    const std::int32_t tokens = operands.tokens;
    if (tokens <= 8) return launch_decode_routes(operands, output, epilogue, stream);
    if (tokens <= 64) return launch_q8_a16_mma<q8_instances::MmaR32T64>(operands, output, epilogue, stream);
    if (tokens <= 96) return launch_q8_a16_mma<q8_instances::MmaR32T96>(operands, output, epilogue, stream);
    launch_q8_a16_mma<q8_instances::MmaR64T128>(operands, output, epilogue, stream);
}

using FastGemv     = Q8A16GemvSchedule<8, 1, 2, 2048, 8>;
using FastSliced8  = Q8A16SlicedKMmaSchedule<8, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                                             Q8ActivationStage::PaddedZero, 2048>;
using FastGrouped  = Q8A16GroupedSlicedKMmaSchedule<16, 2, 2, 2, 1, 2048, Cache::cg, Cache::ca, true>;
using FastSliced24 = Q8A16SlicedKMmaSchedule<24, 4, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                                             Q8ActivationStage::PaddedZero, 2048>;
using FastSliced32 = Q8A16SlicedKMmaSchedule<32, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                                             Q8ActivationStage::PaddedZero, 2048>;
using FastSliced40 = Q8A16SlicedKMmaSchedule<40, 4, 2, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                                             Q8ActivationStage::PaddedZero, 2048>;
using FastMma48    = Q8A16MmaSchedule<64, 48, 128, 16, 24, 1, 2>;
using FastMma63    = Q8A16MmaSchedule<32, 64, 64, 32, 16, 2, 3>;
using FastMma64    = Q8A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>;
using FastMma96    = Q8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>;
using FastMma128   = Q8A16MmaSchedule<64, 128, 64, 32, 32, 2, 2, Q8MmaFragmentPipeline::Serial, Cache::cg,
                                      Cache::cg, Cache::ca, false, 2048, 16>;
using FastMma512   = Q8A16MmaSchedule<64, 64, 64, 32, 16, 2, 3, Q8MmaFragmentPipeline::Serial, Cache::cg,
                                      Cache::cg, Cache::ca, false, 2048, 16>;

template <class Output, class Epilogue>
void launch_fast_decode_routes(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                               cudaStream_t stream) {
    if (operands.tokens <= 1) return launch_q8_a16_gemv<FastGemv>(operands, output, epilogue, stream);
    launch_q8_a16_sliced_k_mma<FastSliced8>(operands, output, epilogue, stream);
}

template <class Output>
void launch_fast_routes(const Q8LinearOperands& operands, Output output, cudaStream_t stream) {
    const LinearIdentityEpilogue epilogue{};
    const std::int32_t tokens = operands.tokens;
    if (tokens <= 8) return launch_fast_decode_routes(operands, output, epilogue, stream);
    if (tokens <= 16) return launch_q8_a16_grouped_sliced_k_mma<FastGrouped>(operands, output, epilogue, stream);
    if (tokens <= 24) return launch_q8_a16_sliced_k_mma<FastSliced24>(operands, output, epilogue, stream);
    if (tokens <= 32) return launch_q8_a16_sliced_k_mma<FastSliced32>(operands, output, epilogue, stream);
    if (tokens <= 40) return launch_q8_a16_sliced_k_mma<FastSliced40>(operands, output, epilogue, stream);
    if (tokens <= 48) return launch_q8_a16_mma<FastMma48>(operands, output, epilogue, stream);
    if (tokens <= 63) return launch_q8_a16_mma<FastMma63>(operands, output, epilogue, stream);
    if (tokens <= 64) return launch_q8_a16_mma<FastMma64>(operands, output, epilogue, stream);
    if (tokens <= 96) return launch_q8_a16_mma<FastMma96>(operands, output, epilogue, stream);
    if (tokens <= 128) return launch_q8_a16_mma<FastMma128>(operands, output, epilogue, stream);
    if ((tokens > 320 && tokens <= 384) || (tokens > 448 && tokens < 512)) {
        return launch_routes(operands, output, stream);
    }
    if (tokens <= 512) return launch_q8_a16_mma<FastMma512>(operands, output, epilogue, stream);
    launch_q8_a16_mma<FastMma128>(operands, output, epilogue, stream);
}

void launch_linear(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_routes(q8_linear_operands(x, weight),
                  LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]}, stream);
}

void launch_linear_fast(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_fast_routes(q8_linear_operands(x, weight),
                       LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]}, stream);
}
} // namespace

Q8Launch select_q8_n12288_k2048(std::int32_t) { return launch_linear; }

Q8Launch select_q8_n12288_k2048_fast(std::int32_t) { return launch_linear_fast; }

void launch_q8_n12288_k2048_split(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                  LinearRoutes routes, cudaStream_t stream) {
    const LinearBf16SegmentedOutput<8192, 4096> output{
        {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)}};
    if (has_route(routes, LinearRoutes::Q8SlicedK)) {
        launch_fast_routes(q8_linear_operands(x, weight), output, stream);
        return;
    }
    launch_routes(q8_linear_operands(x, weight), output, stream);
}

void launch_q8_n12288_k2048_conv_snapshot(const Tensor& x, const Weight& weight,
                                          const Tensor& conv_weight, Tensor& conv_states,
                                          const Tensor& initial_state_slots,
                                          const Tensor& snapshot_base_slots, Tensor& query,
                                          Tensor& key, Tensor& value, Tensor& z, LinearRoutes routes,
                                          cudaStream_t stream) {
    const Q8LinearOperands operands = q8_linear_operands(x, weight);
    if (operands.tokens < 1 || operands.tokens > 8) {
        throw std::invalid_argument("Q8 [12288,2048] fused GDN convolution covers 1..8 sequences");
    }
    const GdnConvSnapshotColumnsOutput<2048, 2048, 4096, 4096> output{
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<__nv_bfloat16*>(conv_states.data),
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        static_cast<__nv_bfloat16*>(query.data),
        static_cast<__nv_bfloat16*>(key.data),
        static_cast<__nv_bfloat16*>(value.data),
        static_cast<__nv_bfloat16*>(z.data),
    };
    const GdnConvSnapshotRowEpilogue epilogue{};
    if (has_route(routes, LinearRoutes::Q8SlicedK)) {
        launch_fast_decode_routes(operands, output, epilogue, stream);
        return;
    }
    launch_decode_routes(operands, output, epilogue, stream);
}

} // namespace infernix::ops::detail
