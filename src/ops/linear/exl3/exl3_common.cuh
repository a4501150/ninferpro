#pragma once

#include "core/exl3_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::exl3 {

inline constexpr float kInvSqrt128 = 0.08838834764831845f;

// Ring position -> row-major 16x16 tile element (r * 16 + c).
// Lane l in [0..31] owns ring positions 8*l + j (j in [0..7]), which match the exact register
// fragment layout of mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 Matrix A (transposed
// tile W_hat^T [M=16 out rows, K=16]):
//   j = 0,1 -> a0: m = l>>2,     k = 2*(l&3) + 0,1
//   j = 2,3 -> a2: m = l>>2,     k = 2*(l&3) + 8,9
//   j = 4,5 -> a1: m = (l>>2)+8, k = 2*(l&3) + 0,1
//   j = 6,7 -> a3: m = (l>>2)+8, k = 2*(l&3) + 8,9
__device__ __forceinline__ int ring_row(int i) {
    const int t = i >> 3;
    const int j = i & 7;
    return (t & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
}

__device__ __forceinline__ int ring_col(int i) {
    const int t = i >> 3;
    const int j = i & 7;
    return (t >> 2) + ((j & 4) ? 8 : 0);
}

// Decode two 16-bit mul1 codebook windows into one packed half2 (w0 in low half, w1 in high half).
__device__ __forceinline__ unsigned decode_mul1_x2(uint32_t w0, uint32_t w1) {
    const uint32_t p0   = w0 * 0x83DCD12Du;
    const uint32_t p1   = w1 * 0x83DCD12Du;
    const uint32_t sum0 = __dp4a(p0, 0x01010101u, 0x6400u);
    const uint32_t sum1 = __dp4a(p1, 0x01010101u, 0x6400u);
    const unsigned h01  = __byte_perm(sum0, sum1, 0x5410u);
    const unsigned inv  = 0x1EEE1EEEu;
    const unsigned bias = 0xC931C931u;
    const __half2 res   = __hfma2(*reinterpret_cast<const __half2*>(&h01),
                                  *reinterpret_cast<const __half2*>(&inv),
                                  *reinterpret_cast<const __half2*>(&bias));
    return *reinterpret_cast<const unsigned*>(&res);
}

template <int Pos>
__device__ __forceinline__ uint32_t bfe16_const(uint32_t src) {
    if constexpr (Pos == 0) {
        return src & 0xFFFFu;
    } else if constexpr (Pos == 16) {
        return src >> 16;
    } else if constexpr (Pos == 8) {
        return __byte_perm(src, 0u, 0x7721u);
    } else {
        uint32_t dst;
        asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(Pos));
        return dst;
    }
}

// Precomputed per-lane bit-extraction constants packed in 1 register for hot K loops.
template <int BitsX2>
struct DqLaneMeta {
    uint32_t pack = 0;

    __device__ __forceinline__ explicit DqLaneMeta(int lane) {
        if constexpr (BitsX2 == 5) {
            constexpr int kWords = 20;
            constexpr int kSpan  = 24;
            const int e7         = 20 * lane + 20 + 640;
            const int e3         = e7 - 10;
            const uint32_t lo7   = static_cast<uint32_t>(((e7 - kSpan) >> 5) % kWords);
            const uint32_t hi7   = static_cast<uint32_t>(((e7 - 1) >> 5) % kWords);
            const uint32_t s7    = static_cast<uint32_t>((-e7) & 31);
            const uint32_t lo3   = static_cast<uint32_t>(((e3 - kSpan) >> 5) % kWords);
            const uint32_t hi3   = static_cast<uint32_t>(((e3 - 1) >> 5) % kWords);
            const uint32_t s3    = static_cast<uint32_t>((-e3) & 31);
            pack = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
        } else if constexpr (BitsX2 == 6) {
            constexpr int kWords = 24;
            const int e7         = 24 * lane + 24 + 768;
            const uint32_t lo    = static_cast<uint32_t>(((e7 - 37) >> 5) % kWords);
            const uint32_t hi    = static_cast<uint32_t>(((e7 - 1) >> 5) % kWords);
            const uint32_t s     = static_cast<uint32_t>((-e7) & 31);
            pack                 = lo | (hi << 8) | (s << 16);
        } else if constexpr (BitsX2 == 10) {
            constexpr int kWords = 40;
            const int e7         = 40 * lane + 40 + 1280;
            const uint32_t i2    = static_cast<uint32_t>(((e7 - 1) >> 5) % kWords);
            const uint32_t i1    = (i2 == 0u) ? (kWords - 1u) : (i2 - 1u);
            const uint32_t i0    = (i1 == 0u) ? (kWords - 1u) : (i1 - 1u);
            const uint32_t s     = static_cast<uint32_t>((-e7) & 31);
            pack                 = i0 | (i1 << 6) | (i2 << 12) | (s << 18);
        } else if constexpr (BitsX2 == 12) {
            constexpr int kWords = 48;
            const int e7         = 48 * lane + 48 + 1536;
            const uint32_t i2    = static_cast<uint32_t>(((e7 - 1) >> 5) % kWords);
            const uint32_t i1    = (i2 == 0u) ? (kWords - 1u) : (i2 - 1u);
            const uint32_t i0    = (i1 == 0u) ? (kWords - 1u) : (i1 - 1u);
            const uint32_t s     = (lane & 1) ? 0u : 16u;
            pack                 = i0 | (i1 << 6) | (i2 << 12) | (s << 18);
        }
    }
};

// Decode 8 ring-ordered mul1 weights for this lane directly into mma.m16n8k16 Matrix A registers
// (a0, a1, a2, a3) from a 32-bit word view of one 16x16 trellis tile.
template <int BitsX2>
__device__ __forceinline__ void dq_mma_a(const uint32_t* __restrict__ words,
                                         DqLaneMeta<BitsX2> meta, unsigned& a0, unsigned& a1,
                                         unsigned& a2, unsigned& a3) {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (BitsX2 == 5) {
        const uint32_t p  = meta.pack;
        const uint32_t t7 = __funnelshift_r(words[(p >> 5) & 31u], words[p & 31u], (p >> 10) & 31u);
        w7                = t7 & 0xFFFFu;
        w6                = bfe16_const<3>(t7);
        w5                = bfe16_const<5>(t7);
        w4                = bfe16_const<8>(t7);
        const uint32_t t3 =
            __funnelshift_r(words[(p >> 20) & 31u], words[(p >> 15) & 31u], (p >> 25) & 31u);
        w3 = t3 & 0xFFFFu;
        w2 = bfe16_const<3>(t3);
        w1 = bfe16_const<5>(t3);
        w0 = bfe16_const<8>(t3);
    } else if constexpr (BitsX2 == 6) {
        const uint32_t p      = meta.pack;
        const uint32_t a      = words[p & 31u];
        const uint32_t b      = words[(p >> 8) & 31u];
        const uint32_t s      = (p >> 16) & 31u;
        const uint64_t merged = ((static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b)) >> s;
        const uint32_t lo32   = static_cast<uint32_t>(merged);
        const uint32_t hi32   = static_cast<uint32_t>(merged >> 12);
        w7                    = lo32 & 0xFFFFu;
        w6                    = bfe16_const<3>(lo32);
        w5                    = bfe16_const<6>(lo32);
        w4                    = bfe16_const<9>(lo32);
        w3                    = hi32 & 0xFFFFu;
        w2                    = bfe16_const<3>(hi32);
        w1                    = bfe16_const<6>(hi32);
        w0                    = bfe16_const<9>(hi32);
    } else if constexpr (BitsX2 == 10) {
        const uint32_t p   = meta.pack;
        const uint32_t u0  = words[p & 63u];
        const uint32_t u1  = words[(p >> 6) & 63u];
        const uint32_t u2  = words[(p >> 12) & 63u];
        const uint32_t s   = (p >> 18) & 31u;
        const uint32_t lo  = __funnelshift_r(u2, u1, s);
        const uint32_t mid = __funnelshift_r(u1, u0, s);
        const uint32_t m0  = __funnelshift_r(lo, mid, 20);
        w7                 = lo & 0xFFFFu;
        w6                 = bfe16_const<5>(lo);
        w5                 = bfe16_const<10>(lo);
        w4                 = bfe16_const<15>(lo);
        w3                 = m0 & 0xFFFFu;
        w2                 = bfe16_const<5>(m0);
        w1                 = bfe16_const<10>(m0);
        w0                 = bfe16_const<15>(m0);
    } else if constexpr (BitsX2 == 12) {
        const uint32_t p   = meta.pack;
        const uint32_t u0  = words[p & 63u];
        const uint32_t u1  = words[(p >> 6) & 63u];
        const uint32_t u2  = words[(p >> 12) & 63u];
        const uint32_t s   = (p >> 18) & 31u;
        const uint32_t lo  = __funnelshift_r(u2, u1, s);
        const uint32_t mid = __funnelshift_r(u1, u0, s);
        const uint32_t m0  = __funnelshift_r(lo, mid, 18);
        w7                 = lo & 0xFFFFu;
        w6                 = bfe16_const<6>(lo);
        w5                 = bfe16_const<12>(lo);
        w4                 = m0 & 0xFFFFu;
        w3                 = bfe16_const<6>(m0);
        w2                 = bfe16_const<12>(m0);
        w1                 = bfe16_const<4>(mid);
        w0                 = bfe16_const<10>(mid);
    }
    a0 = decode_mul1_x2(w0, w1);
    a2 = decode_mul1_x2(w2, w3);
    a1 = decode_mul1_x2(w4, w5);
    a3 = decode_mul1_x2(w6, w7);
}

// Normalized 128-point Sylvester Walsh-Hadamard transform in registers across one warp (zero smem).
// Lane l holds consecutive elements [4*l + 0, 4*l + 1, 4*l + 2, 4*l + 3].
__device__ __forceinline__ void warp_hadamard_128(float& v0, float& v1, float& v2, float& v3,
                                                  int lane) {
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    float h0       = s0 + s1;
    float h1       = d0 + d1;
    float h2       = s0 - s1;
    float h3       = d0 - d1;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const float sign = (lane & stride) ? -1.0f : 1.0f;
        h0               = fmaf(h0, sign, __shfl_xor_sync(0xFFFFFFFFu, h0, stride));
        h1               = fmaf(h1, sign, __shfl_xor_sync(0xFFFFFFFFu, h1, stride));
        h2               = fmaf(h2, sign, __shfl_xor_sync(0xFFFFFFFFu, h2, stride));
        h3               = fmaf(h3, sign, __shfl_xor_sync(0xFFFFFFFFu, h3, stride));
    }
    v0 = h0 * kInvSqrt128;
    v1 = h1 * kInvSqrt128;
    v2 = h2 * kInvSqrt128;
    v3 = h3 * kInvSqrt128;
}

} // namespace infernix::ops::exl3
