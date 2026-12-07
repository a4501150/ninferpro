#pragma once

#include "ops/linear/nvfp4/nvfp4_schedule.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_operands.h"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/vector_output.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

template <int Values>
struct alignas(Values / 2) Nvfp4CodePack {
    static_assert(Values == 8 || Values == 16 || Values == 32);
    std::uint32_t words[Values / 8];
};

static_assert(sizeof(Nvfp4CodePack<8>) == 4);
static_assert(sizeof(Nvfp4CodePack<16>) == 8);
static_assert(sizeof(Nvfp4CodePack<32>) == 16);

template <Nvfp4CodeCache Cache, int Values>
__device__ __forceinline__ Nvfp4CodePack<Values> load_nvfp4_codes(const std::uint8_t* pointer) {
    if constexpr (Cache == Nvfp4CodeCache::Default) {
        return load_vec<Nvfp4CodePack<Values>>(pointer);
    } else if constexpr (Values == 8) {
        Nvfp4CodePack<Values> result;
        asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(result.words[0]) : "l"(pointer));
        return result;
    } else if constexpr (Values == 16) {
        Nvfp4CodePack<Values> result;
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n"
                     : "=r"(result.words[0]), "=r"(result.words[1])
                     : "l"(pointer));
        return result;
    } else {
        Nvfp4CodePack<Values> result;
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(result.words[0]), "=r"(result.words[1]), "=r"(result.words[2]),
                       "=r"(result.words[3])
                     : "l"(pointer));
        return result;
    }
}

template <int StaticK>
struct Nvfp4GemvExtent {
    static_assert(StaticK > 0 && (StaticK % 64) == 0);
    __device__ __forceinline__ explicit Nvfp4GemvExtent(int) {}
    __device__ __forceinline__ constexpr int input_rows() const { return StaticK; }
    __device__ __forceinline__ constexpr int groups_per_row() const { return StaticK / 16; }
    __device__ __forceinline__ constexpr int scale_tiles_per_row() const { return StaticK / 64; }
    __device__ __forceinline__ constexpr int code_bytes_per_row() const { return StaticK / 2; }
};

template <>
struct Nvfp4GemvExtent<0> {
    int k;
    __device__ __forceinline__ explicit Nvfp4GemvExtent(int input_k) : k(input_k) {}
    __device__ __forceinline__ int input_rows() const { return k; }
    __device__ __forceinline__ int groups_per_row() const { return k >> 4; }
    __device__ __forceinline__ int scale_tiles_per_row() const { return k >> 6; }
    __device__ __forceinline__ int code_bytes_per_row() const { return k >> 1; }
};

template <class Geometry, class Schedule>
struct Nvfp4A16GemvSharedStorage {
    static constexpr int kRawScaleBytes = Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw
                                              ? Schedule::kBlockRows * Geometry::kGroupsPerRow
                                              : 16;
    alignas(16) std::uint8_t raw_scales[kRawScaleBytes];
};

template <class Extent, class Schedule>
__device__ __forceinline__ void
stage_nvfp4_scales(const std::uint8_t* __restrict__ scales, std::uint8_t* raw_scales,
                   Extent extent, int m_tile, int rmod_base) {
    if constexpr (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        constexpr int kQuartetsPerCta = Schedule::kBlockRows / 4;
        const int scale_tiles         = extent.scale_tiles_per_row();
        const int groups_per_row      = extent.groups_per_row();
        const int tasks               = scale_tiles * kQuartetsPerCta;
        for (int task = static_cast<int>(threadIdx.x); task < tasks; task += Schedule::kThreads) {
            const int scale_tile = task / kQuartetsPerCta;
            const int quartet    = task - scale_tile * kQuartetsPerCta;
            const std::int64_t source_offset =
                static_cast<std::int64_t>(m_tile * scale_tiles + scale_tile) * 512 +
                static_cast<std::int64_t>(rmod_base + quartet) * 16;
            const uint4 packed           = load_vec<uint4>(scales + source_offset);
            const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (int quartile = 0; quartile < 4; ++quartile) {
                const int local_row = quartet * 4 + quartile;
                auto* destination   = reinterpret_cast<std::uint32_t*>(
                    raw_scales + local_row * groups_per_row + scale_tile * 4);
                *destination = words[quartile];
            }
        }
        __syncthreads();
    }
}

template <class Extent>
__device__ __forceinline__ std::int64_t nvfp4_scale_offset(int parent_row, int group,
                                                           Extent extent) {
    const int m_tile       = parent_row / 128;
    const int row_inner    = parent_row - m_tile * 128;
    const int scale_tile   = group / 4;
    const int scale_lane   = group & 3;
    const int row_mod32    = row_inner & 31;
    const int row_quartile = row_inner >> 5;
    return static_cast<std::int64_t>(m_tile * extent.scale_tiles_per_row() + scale_tile) * 512 +
           row_mod32 * 16 + row_quartile * 4 + scale_lane;
}

template <class Geometry>
__device__ __forceinline__ std::int64_t nvfp4_scale_offset(int parent_row, int group) {
    return nvfp4_scale_offset(parent_row, group, Nvfp4GemvExtent<Geometry::kInputRows>{0});
}

template <class Extent, class Schedule>
__device__ __forceinline__ std::uint32_t
load_staged_scale_word(const std::uint8_t* raw_scales, Extent extent, int local_row, int phase,
                       int lane) {
    constexpr int kSubgroupWidth  = 64 / Schedule::kValuesPerLane;
    constexpr int kGroupsPerPhase = (32 * Schedule::kValuesPerLane) / 16;
    const int subgroup_lane       = lane & (kSubgroupWidth - 1);
    const int group_base          = phase * kGroupsPerPhase + (lane / kSubgroupWidth) * 4;
    std::uint32_t word            = 0;
    if (subgroup_lane == 0) {
        word = *reinterpret_cast<const std::uint32_t*>(
            raw_scales + local_row * extent.groups_per_row() + group_base);
    }
    return __shfl_sync(0xffffffffU, word, 0, kSubgroupWidth);
}

template <class Extent, class Schedule>
__device__ __forceinline__ void load_nvfp4_coefficients(
    const std::uint8_t* __restrict__ scales, const std::uint8_t* raw_scales, Extent extent,
    int parent_row, int local_row, int phase, int lane, float inverse_weight_divisor,
    float (&coefficients)[Schedule::kValuesPerLane < 16 ? 1 : Schedule::kValuesPerLane / 16]) {
    constexpr int kGroupsPerLane =
        Schedule::kValuesPerLane < 16 ? 1 : Schedule::kValuesPerLane / 16;
    constexpr int kLanesPerGroup =
        Schedule::kValuesPerLane < 16 ? 16 / Schedule::kValuesPerLane : 1;
    const int value_begin = phase * 32 * Schedule::kValuesPerLane + lane * Schedule::kValuesPerLane;
    const int group_begin = value_begin / 16;

    if constexpr (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        constexpr int kSubgroupWidth = 64 / Schedule::kValuesPerLane;
        const int subgroup_lane      = lane & (kSubgroupWidth - 1);
        const int first_byte         = (subgroup_lane / kLanesPerGroup) * kGroupsPerLane;
        const std::uint32_t word =
            load_staged_scale_word<Extent, Schedule>(raw_scales, extent, local_row, phase, lane);
#pragma unroll
        for (int group = 0; group < kGroupsPerLane; ++group) {
            const auto scale    = static_cast<std::uint8_t>(word >> (8 * (first_byte + group)));
            coefficients[group] = decode_nvfp4_e4m3(scale) * inverse_weight_divisor;
        }
    } else {
#pragma unroll
        for (int group = 0; group < kGroupsPerLane; ++group) {
            const std::uint8_t scale =
                scales[nvfp4_scale_offset(parent_row, group_begin + group, extent)];
            coefficients[group] = decode_nvfp4_e4m3(scale) * inverse_weight_divisor;
        }
    }
}

template <class Extent, class Schedule>
__device__ __forceinline__ void
compute_nvfp4_rows(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
                   const std::uint8_t* __restrict__ scales, const std::uint8_t* raw_scales,
                   Extent extent, float inverse_weight_divisor,
                   const int (&parent_rows)[Schedule::kRowsPerWarp], int flat_row0, int lane,
                   float (&accumulators)[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains]) {
    constexpr int kValuesPerPhase = 32 * Schedule::kValuesPerLane;
    constexpr int kGroupsPerLane =
        Schedule::kValuesPerLane < 16 ? 1 : Schedule::kValuesPerLane / 16;
    const auto* activation_pairs = reinterpret_cast<const std::uint32_t*>(x);
    const int code_bytes_per_row = extent.code_bytes_per_row();

    auto run_phase = [&](int phase) {
        float coefficients[Schedule::kRowsPerWarp][kGroupsPerLane];
        Nvfp4CodePack<Schedule::kValuesPerLane> row_codes[Schedule::kRowsPerWarp];
#pragma unroll
        for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
            load_nvfp4_coefficients<Extent, Schedule>(
                scales, raw_scales, extent, parent_rows[local_row], flat_row0 + local_row, phase,
                lane, inverse_weight_divisor, coefficients[local_row]);
            const std::int64_t code_offset =
                static_cast<std::int64_t>(parent_rows[local_row]) * code_bytes_per_row +
                phase * (kValuesPerPhase / 2) + lane * (Schedule::kValuesPerLane / 2);
            row_codes[local_row] = load_nvfp4_codes<Schedule::kCodeCache, Schedule::kValuesPerLane>(
                codes + code_offset);
        }

#pragma unroll
        for (int pair = 0; pair < Schedule::kPairsPerLane; ++pair) {
            const int activation_index =
                phase * (kValuesPerPhase / 2) + lane * Schedule::kPairsPerLane + pair;
            const float2 activation = bf16x2_bits_to_float2(activation_pairs[activation_index]);
            const int group         = ((lane * Schedule::kValuesPerLane & 15) + pair * 2) / 16;
#pragma unroll
            for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
                const std::uint32_t word  = row_codes[local_row].words[pair / 4];
                const std::uint8_t packed = static_cast<std::uint8_t>(word >> (8 * (pair & 3)));
                const float2 code         = decode_nvfp4_e2m1x2(packed);
                const float coefficient   = coefficients[local_row][group];
                constexpr int kChainMask  = Schedule::kAccumulatorChains - 1;
                accumulators[local_row][(2 * pair) & kChainMask] =
                    fmaf(code.x * coefficient, activation.x,
                         accumulators[local_row][(2 * pair) & kChainMask]);
                accumulators[local_row][(2 * pair + 1) & kChainMask] =
                    fmaf(code.y * coefficient, activation.y,
                         accumulators[local_row][(2 * pair + 1) & kChainMask]);
            }
        }
    };

    if constexpr (Schedule::kStaticK > 0) {
        static_assert((Schedule::kStaticK % kValuesPerPhase) == 0);
        constexpr int kPhases = Schedule::kStaticK / kValuesPerPhase;
#pragma unroll
        for (int phase = 0; phase < kPhases; ++phase) { run_phase(phase); }
    } else {
        const int phases = extent.input_rows() / kValuesPerPhase;
        for (int phase = 0; phase < phases; ++phase) { run_phase(phase); }
    }
}

// SIMT rows follow the stored M128 scale permutation. A paired policy maps
// adjacent local rows to the two semantic branches owned by the same warp.
template <class Schedule, class Rows>
__device__ __forceinline__ int nvfp4_a16_parent_row(int block, int local, int rows, Rows policy) {
    constexpr int branches = Rows::kPaired ? 2 : 1;
    const int flat         = block * (Schedule::kBlockRows / branches) + local / branches;
    const int physical     = (flat / 128) * 128 + ((flat & 127) >> 2) + (flat & 3) * 32;
    if constexpr (Rows::kPaired)
        return policy.weight_row(physical, local & 1, rows);
    else
        return policy.weight_row(0, physical, rows);
}

template <class Extent, class Schedule, class Rows>
__device__ __forceinline__ void
nvfp4_stage_a16_scales(const std::uint8_t* scales, std::uint8_t* raw_scales, Extent extent,
                       int block, int rows, Rows policy) {
    if constexpr ([] {
                      if constexpr (requires { Rows::kContiguous; })
                          return Rows::kContiguous;
                      else
                          return false;
                  }()) {
        constexpr int ctas = 128 / Schedule::kBlockRows;
        const int tile = block / ctas, within = block % ctas;
        stage_nvfp4_scales<Extent, Schedule>(scales, raw_scales, extent, tile,
                                             within * (Schedule::kBlockRows / 4));
    } else if constexpr (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        const int scale_tiles    = extent.scale_tiles_per_row();
        const int groups_per_row = extent.groups_per_row();
        for (int item = threadIdx.x; item < Schedule::kBlockRows * scale_tiles;
             item += Schedule::kThreads) {
            const int local  = item / scale_tiles;
            const int group  = (item % scale_tiles) * 4;
            const int parent = nvfp4_a16_parent_row<Schedule>(block, local, rows, policy);
            cp_async<4>(raw_scales + local * groups_per_row + group,
                        scales + nvfp4_scale_offset(parent, group, extent));
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();
    }
}

template <class Schedule, class Output, class Epilogue, class Rows>
__device__ __forceinline__ void nvfp4_a16_gemv_body(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::uint8_t* raw_scales, float alpha, Output output,
    Epilogue epilogue, Rows policy, int rows, int input_rows) {
    using Extent = Nvfp4GemvExtent<Schedule::kStaticK>;
    const Extent extent{input_rows};
    static_assert(Schedule::kBlockRows % 4 == 0 && 128 % Schedule::kBlockRows == 0);
    static_assert(!Rows::kPaired || Schedule::kRowsPerWarp % 2 == 0);
    const int block = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // The scales and codes are immutable: a programmatic dependent stages the scales before it waits.
    nvfp4_stage_a16_scales<Extent, Schedule>(scales, raw_scales, extent, block, rows, policy);
    pdl::enter_streaming();
    const int local0 = warp * Schedule::kRowsPerWarp;
    int parent[Schedule::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Schedule::kRowsPerWarp; ++r)
        parent[r] = nvfp4_a16_parent_row<Schedule>(block, local0 + r, rows, policy);
    float accumulators[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains] = {};
    compute_nvfp4_rows<Extent, Schedule>(x, codes, scales, raw_scales, extent, alpha, parent,
                                         local0, lane, accumulators);
    pdl::trigger_dependents();
    float totals[Schedule::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
        float sum = 0;
#pragma unroll
        for (int c = 0; c < Schedule::kAccumulatorChains; ++c) sum += accumulators[r][c];
        totals[r] = warp_reduce_sum(sum);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Schedule::kRowsPerWarp; r += Rows::kPaired ? 2 : 1) {
            if constexpr (Rows::kPaired)
                epilogue.apply_pair(output, parent[r], 0, totals[r], totals[r + 1]);
            else {
                const float value[1]{totals[r]};
                linear_finish_row(output, epilogue, parent[r], 0, value, 1);
            }
        }
    }
}

template <class Schedule, class Output, class Epilogue, class Rows>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void nvfp4_a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, float alpha, Output output, Epilogue epilogue,
    Rows policy, int rows) {
    using Geometry = Nvfp4Geometry<128, Schedule::kStaticK>;
    __shared__ Nvfp4A16GemvSharedStorage<Geometry, Schedule> shared;
    nvfp4_a16_gemv_body<Schedule>(x, codes, scales, shared.raw_scales, alpha, output, epilogue,
                                  policy, rows, Schedule::kStaticK);
}

template <class Schedule, class Output, class Epilogue, class Rows>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_a16_gemv_dynamic_kernel(const __nv_bfloat16* __restrict__ x,
                              const std::uint8_t* __restrict__ codes,
                              const std::uint8_t* __restrict__ scales, float alpha, Output output,
                              Epilogue epilogue, Rows policy, int rows, int input_rows) {
    static_assert(Schedule::kStaticK == 0);
    extern __shared__ std::uint8_t dyn_raw_scales[];
    nvfp4_a16_gemv_body<Schedule>(x, codes, scales, dyn_raw_scales, alpha, output, epilogue, policy,
                                  rows, input_rows);
}
} // namespace infernix::ops::detail
