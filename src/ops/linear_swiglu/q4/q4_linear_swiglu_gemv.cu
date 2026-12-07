#include "core/weight.h"
#include "ops/common/math.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/q4/q4_gemv_launch.cuh"
#include "ops/linear/q4/q4_sliced_k_launch.cuh"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_kernels.h"

#include <cuda_bf16.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace infernix::ops::detail {
namespace {

constexpr int kN            = 34816;
constexpr int kK            = 5120;
constexpr int kIntermediate = kN / 2;

struct Q4SwiGluSmallTRows {
    static constexpr int kOutputRowsPerCta = 8;

    __host__ __device__ int output_rows(int rows) const { return rows / 2; }

    __device__ __forceinline__ int weight_row(int output_row0, int local_row) const {
        return output_row0 + (local_row & 7) + (local_row >= 8 ? kIntermediate : 0);
    }
};

struct Q4SwiGluSmallTEpilogue {
    template <class Output>
    __device__ __forceinline__ void store_fragment(const Output& output, int row, int token,
                                                   float4 projected, int rows,
                                                   int token_end) const {
        if (row >= rows / 2) return;
        if (token < token_end) output.store(row, token, silu(projected.x) * projected.z);
        if (token + 1 < token_end) output.store(row, token + 1, silu(projected.y) * projected.w);
    }
};

struct Q4SwiGluPairEpilogue {
    __device__ __forceinline__ float apply_pair(int, int, float gate, float up) const {
        return silu(gate) * up;
    }
};

using Q4SwiGluGemvPairSchedule =
    Q4A16GemvSchedule<4, 1, 16, 3, Q4GemvActivationAccess::CtaSharedFullK,
                      Q4GemvLaneMapping::PackedByte2, Q4GemvDecodeMode::ScalarInteger,
                      Q4GemvCodeTransfer::AsyncVector16, Q4GemvScaleAccess::SharedPair32,
                      Cache::ca, kK / 64, 1>;

using SmallTLauncher = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

template <int ActiveCols>
void launch_small_t_active(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    // Wider tiles are shared-memory limited before six CTAs can be resident.
    // Match launch bounds to that limit instead of forcing register spills.
    constexpr int kMinBlocks = ActiveCols <= 8    ? 6
                               : ActiveCols <= 16 ? 4
                               : ActiveCols <= 24 ? 3
                                                  : 2;
    using Schedule =
        Q4A16SlicedKMmaSchedule<16, (ActiveCols + 7) / 8 * 8, 8, 1, Cache::cg, Cache::ca,
                                kMinBlocks, kK, ActiveCols, Q4SlicedKReduction::Pairwise>;
    launch_q4_a16_sliced_k_mma<Schedule>(
        q4_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), kIntermediate},
        Q4SwiGluSmallTEpilogue{}, stream, Q4SwiGluSmallTRows{});
}

template <std::size_t... Offsets>
constexpr auto make_small_t_launchers(std::index_sequence<Offsets...>) {
    return std::array<SmallTLauncher, sizeof...(Offsets)>{
        &launch_small_t_active<8 * (1 + static_cast<int>(Offsets))>...};
}

constexpr auto kSmallTLaunchers = make_small_t_launchers(std::make_index_sequence<4>{});

} // namespace

void q4_linear_swiglu_gemv_pair_launch(const Tensor& x, const Weight& w, Tensor& out,
                                       cudaStream_t stream) {
    if (w.n != kN || w.k != kK || w.padded_shape[1] != kK) {
        throw std::invalid_argument("q4 linear_swiglu GEMV requires weight [34816,5120]");
    }
    launch_q4_a16_gemv<Q4SwiGluGemvPairSchedule, false, false, false, Q4GemvPairedRows>(
        q4_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), kIntermediate},
        Q4SwiGluPairEpilogue{}, stream);
}

void q4_linear_swiglu_small_t_tiled_launch(const Tensor& x, const Weight& w, Tensor& out,
                                           cudaStream_t stream) {
    if (x.ne[1] < 2 || x.ne[1] > 32) {
        throw std::invalid_argument("Q4 LinearSwiGLU exact small-T requires T=2..32");
    }
    kSmallTLaunchers[static_cast<std::size_t>((x.ne[1] - 1) / 8)](x, w, out, stream);
}

} // namespace infernix::ops::detail
