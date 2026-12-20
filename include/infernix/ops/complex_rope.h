#pragma once

#include "core/device.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Complex-valued tail RoPE (adjacent-pair convention) with the reference YaRN frequency ramp.
 *
 * For head h, column t (position p = positions[t]), and pair i in [0, rotary_dim/2):
 *   d0 = head_dim - rotary_dim + 2*i, d1 = d0 + 1
 *   a = FP32(x[h*head_dim + d0, t]); b = FP32(x[h*head_dim + d1, t])
 *   angle = p * inv_freq[i]; c = cos(angle), s = sin(angle)  (s negated when inverse)
 *   x'[d0] = BF16(a*c - b*s); x'[d1] = BF16(a*s + b*c)
 *
 * inv_freq[i] = theta^(-2i/rotary_dim). With original_max_positions > 0 (YaRN), let
 *   d(beta) = rotary_dim * ln(original / (2*pi*beta)) / (2 ln theta)
 *   low = max(floor(d(beta_fast)), 0), high = min(ceil(d(beta_slow)), rotary_dim - 1)
 *   ramp = clamp((i - low) / max(high - low, 1e-3), 0, 1)
 *   inv_freq[i] = inv_freq[i] * ((1 - ramp) + ramp / factor)
 * (no cos/sin magnitude scaling, matching the reference precompute_freqs_cis).
 *
 * x is contiguous BF16 [heads*head_dim, T] with element (head*head_dim + d, t) at
 * (head*head_dim + d) + t * (heads*head_dim). positions is contiguous I32 [T].
 */
struct ComplexRopeTable {
    int rotary_dim = 0;
    int pairs      = 0;
    float inv_freq[128]{};
};

ComplexRopeTable prepare_complex_rope(int rotary_dim, float theta, float factor = 1.0F,
                                      std::int32_t original_max_positions = 0,
                                      float beta_fast = 32.0F, float beta_slow = 1.0F);

void complex_rope(const Tensor& x, const Tensor& positions, int heads, int head_dim,
                  const ComplexRopeTable& table, bool inverse, cudaStream_t stream);

} // namespace infernix::ops
