#pragma once

// NVFP4 W4A16 activation block encoding (A16Act) shared by nvfp4_expert.cu and moe_layer.cu's
// fused route_dispatch_plan / route_dispatch_resolve kernels.

#include "ops/common/canonical_math.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"
#include "ops/offloaded_sparse_moe/expert_layout.h"

#include <cstdint>

namespace infernix::ops::offloaded_moe::backend {

// An encoded A16 block in the layout the NVFP4 dp4a loop reads: four elements' bytes per word.
struct A16Act {
    std::uint32_t lo[4];
    std::uint32_t mid[4];
    std::int32_t hi[4];
};

static_assert(sizeof(A16Act) * kGateUpBlocks == wide::kA16XRowBytes);

inline constexpr int kEncodeActsThreads = kGateUpBlocks; // one 16-element block per thread

__device__ __forceinline__ int dp4a_su(int a, std::uint32_t b, int c) {
    int d;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ unsigned a16_block_key(const unsigned (&words)[8]) {
    unsigned m = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        m = max(m, max(words[w] & 0x7FFFU, (words[w] >> 16) & 0x7FFFU));
    }
    return m;
}

__device__ __forceinline__ int a16_column_exponent(unsigned k) {
    return k >= 0x7F80U ? canon::kA16NonFinite : max(static_cast<int>(k >> 7), 1);
}

__device__ __forceinline__ void a16_encode_scales(int e, float& s1, float& s2) {
    const int k  = 147 - e;
    const int k1 = k >> 1;
    const int k2 = k - k1;
    s1           = __int_as_float((k1 + 127) << 23);
    s2           = __int_as_float((k2 + 127) << 23);
}

__device__ __forceinline__ std::uint32_t a16_value_scaled(std::uint16_t h, float s1, float s2) {
    const float f = __uint_as_float(static_cast<std::uint32_t>(h) << 16);
    return static_cast<std::uint32_t>(__float2int_rn(canon::mul_rn(canon::mul_rn(f, s1), s2)));
}

__device__ __forceinline__ A16Act a16_encode_block_scaled(const unsigned (&words)[8], float s1,
                                                          float s2) {
    A16Act out;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const unsigned w0      = words[2 * q];
        const unsigned w1      = words[2 * q + 1];
        const std::uint32_t x0 = a16_value_scaled(static_cast<std::uint16_t>(w0 & 0xFFFFU), s1, s2);
        const std::uint32_t x1 = a16_value_scaled(static_cast<std::uint16_t>(w0 >> 16), s1, s2);
        const std::uint32_t x2 = a16_value_scaled(static_cast<std::uint16_t>(w1 & 0xFFFFU), s1, s2);
        const std::uint32_t x3 = a16_value_scaled(static_cast<std::uint16_t>(w1 >> 16), s1, s2);
        out.lo[q]  = __byte_perm(__byte_perm(x0, x1, 0x0040U), __byte_perm(x2, x3, 0x0040U), 0x5410U);
        out.mid[q] = __byte_perm(__byte_perm(x0, x1, 0x0051U), __byte_perm(x2, x3, 0x0051U), 0x5410U);
        out.hi[q]  = static_cast<std::int32_t>(
            __byte_perm(__byte_perm(x0, x1, 0x0062U), __byte_perm(x2, x3, 0x0062U), 0x5410U));
    }
    return out;
}

__device__ __forceinline__ A16Act a16_encode_block(const unsigned (&words)[8], int e) {
    if (e == canon::kA16NonFinite) { return A16Act{}; }
    float s1, s2;
    a16_encode_scales(e, s1, s2);
    return a16_encode_block_scaled(words, s1, s2);
}

} // namespace infernix::ops::offloaded_moe::backend
