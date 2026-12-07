#include "core/weight.h"
#include "ops/linear/q4/q4_mma_launch.cuh"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_kernels.h"
#include "ops/linear_swiglu/row_major_mma_epilogue.cuh"

#include <cstdint>

namespace infernix::ops::detail {
namespace {

using GateUpC40Schedule =
    Q4A16MmaSchedule<64, 40, 64, 64, 8, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg,
                     Q4ScaleLoad::Pair32>;
using GateUpC128Schedule =
    Q4A16MmaSchedule<64, 128, 64, 64, 16, 2, 1, Q4MmaFragmentPipeline::Serial, Cache::cg, Cache::cg,
                     Q4ScaleLoad::Pair32>;

template <class Schedule>
void launch_route(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q4_a16_mma<Schedule, SwiGluRowMajorMmaRows<Schedule>>(
        q4_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        SwiGluRowMajorMmaEpilogue{}, stream);
}

} // namespace

void q4_linear_swiglu_mma_split_half_pair_r32_c128_launch(const Tensor& x, const Weight& weight,
                                                          Tensor& out, cudaStream_t stream) {
    launch_route<GateUpC128Schedule>(x, weight, out, stream);
}

void q4_linear_swiglu_mma_split_half_pair_r32_c128_tail_launch(const Tensor& x,
                                                               const Weight& weight, Tensor& out,
                                                               cudaStream_t stream) {
    // One 128-column folded tile is the widest block the 48 KiB static shared budget allows, so a
    // wider extent is served by several of them in one multi-column-tile launch. A remainder of at
    // most kNarrowTailCols columns measured cheaper on the narrow routes than a second 128-wide
    // tile that would be almost entirely empty, so that remainder is launched on its own; any wider
    // remainder keeps the single wide launch.
    constexpr std::int32_t kBlockCols      = GateUpC128Schedule::kBlockTokens;
    constexpr std::int32_t kNarrowTailCols = 40;
    constexpr std::int32_t kExactTailCols  = 24;

    const std::int32_t tokens = x.ne[1];
    const std::int32_t blocks = tokens / kBlockCols;
    const std::int32_t tail   = tokens - blocks * kBlockCols;
    if (blocks == 0 || tail == 0 || tail > kNarrowTailCols) {
        q4_linear_swiglu_mma_split_half_pair_r32_c128_launch(x, weight, out, stream);
        return;
    }

    const std::int32_t wide_cols = blocks * kBlockCols;
    const Tensor x_wide          = x.slice(1, 0, wide_cols);
    Tensor out_wide              = out.slice(1, 0, wide_cols);
    q4_linear_swiglu_mma_split_half_pair_r32_c128_launch(x_wide, weight, out_wide, stream);
    const Tensor x_tail = x.slice(1, wide_cols, tail);
    Tensor out_tail     = out.slice(1, wide_cols, tail);
    if (tail == 1) {
        // The exact small-T tiled route starts at two columns.
        q4_linear_swiglu_gemv_pair_launch(x_tail, weight, out_tail, stream);
    } else if (tail <= kExactTailCols) {
        q4_linear_swiglu_small_t_tiled_launch(x_tail, weight, out_tail, stream);
    } else {
        launch_route<GateUpC40Schedule>(x_tail, weight, out_tail, stream);
    }
}

} // namespace infernix::ops::detail
