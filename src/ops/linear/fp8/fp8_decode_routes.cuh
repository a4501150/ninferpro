#pragma once

// Decode-width schedules of the FP8 shapes that ops::linear_group also composes: the shape's own
// route and the composed launch take the same type, so they produce the same bits.

#include "ops/linear/fp8/fp8_schedule.cuh"

namespace infernix::ops::detail {
// Qwen3.8-Flash-Next GDN query/key/value/z [16384, 2560] and attention query/gate/key/value
// [13312, 2560] across T = 1..16: one 4-K-warp sliced-K schedule (12 KiB SMEM, 4 CTAs/SM),
// column-invariant across T = 1..16 and composed with the paired BF16 projection in linear_group.
using Fp8N16384K2560Decode =
    Fp8A16SlicedKMmaSchedule<4, 16, 4, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 1, 1>;
using Fp8N13312K2560Decode =
    Fp8A16SlicedKMmaSchedule<4, 16, 4, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 1, 1>;
} // namespace infernix::ops::detail
