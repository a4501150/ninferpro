#pragma once

// Qwen4 (Qwen3.8-Flash-Next) decode-width schedules shared between each shape's standalone route
// and its composed ops::linear_group pair so both launch paths produce identical bits.

#include "ops/linear/bf16/bf16_schedule.cuh"
#include "ops/linear/fp8/fp8_schedule.cuh"

namespace infernix::ops::detail {

// GDN query/key/value/z [16384, 2560] and attention query/gate/key/value [13312, 2560] across
// T = 1..16: one 4-K-warp sliced-K schedule (12 KiB SMEM, 4 CTAs/SM), column-invariant across
// T = 1..16 and composed with the paired BF16 projection in linear_group.
using Fp8N16384K2560Decode =
    Fp8A16SlicedKMmaSchedule<4, 16, 4, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 1, 1>;
using Fp8N13312K2560Decode =
    Fp8A16SlicedKMmaSchedule<4, 16, 4, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 1, 1>;

// GDN a/b [96, 2560] at T = 1 (NInfer 81c8ce09's route).
using Bf16N96K2560Gemv = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2560>;
// ... and at T = 2..16 (2 warps/row, so 4-warp and 8-warp CTAs reduce identically; 4-warp matches
// the 128-thread FP8 decode block in composed launches).
using Bf16N96K2560Simt =
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>;
using Bf16N96K2560Simt4W =
    Bf16A16SimtSchedule<4, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>;

} // namespace infernix::ops::detail
