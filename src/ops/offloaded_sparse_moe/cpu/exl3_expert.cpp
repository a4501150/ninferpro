#include "ops/offloaded_sparse_moe/cpu/exl3_expert.h"

#include "ops/common/canonical_math.h"
#include "ops/offloaded_sparse_moe/cpu/x86_mad.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace infernix::ops::offloaded_moe {
namespace {

inline constexpr float kInvSqrt128 = 0.08838834764831845F;

inline std::uint16_t exact_dyadic_to_fp16(std::int32_t num) noexcept {
    // Converts exact dyadic rational num * 2^-18 (|num| <= 905216) to IEEE binary16 (RNE).
    if (num == 0) { return 0; }
    const std::uint16_t sign = num < 0 ? 0x8000U : 0U;
    const std::uint32_t mag  = static_cast<std::uint32_t>(num < 0 ? -num : num);
    if (mag < 16U) {
        // Subnormal: mag * 2^-18 = (mag * 64) * 2^-24 (exact in FP16).
        return static_cast<std::uint16_t>(sign | (mag << 6));
    }
    int msb = 0;
    for (std::uint32_t v = mag >> 1; v != 0U; v >>= 1) { ++msb; }
    int exp_biased            = msb - 3; // (msb - 18) + 15
    std::uint32_t significand = 0;
    if (msb <= 10) {
        significand = mag << (10 - msb);
    } else {
        const int shift          = msb - 10;
        const std::uint32_t q    = mag >> shift;
        const std::uint32_t rem  = mag & ((1U << shift) - 1U);
        const std::uint32_t half = 1U << (shift - 1);
        significand              = q + ((rem > half || (rem == half && (q & 1U) != 0U)) ? 1U : 0U);
        if (significand == 2048U) {
            significand = 1024U;
            ++exp_biased;
        }
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp_biased) << 10) |
                                      (significand & 0x3FFU));
}

inline float fp16_to_f32_exact(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x3FFU;
    if (exp == 0U) {
        if (mant == 0U) { return canon::f32_from_bits(sign); }
        int e           = -14;
        std::uint32_t m = mant;
        while ((m & 0x400U) == 0U) {
            m <<= 1;
            --e;
        }
        m &= 0x3FFU;
        return canon::f32_from_bits(sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31U) { return canon::f32_from_bits(sign | 0x7F800000U | (mant << 13)); }
    return canon::f32_from_bits(sign | ((exp + 112U) << 23) | (mant << 13));
}

struct Mul1SumTable {
    alignas(64) float entries[1024]{};
    Mul1SumTable() noexcept {
        // Exact match to GPU decode_mul1_x2: __hfma(fp16(0x6400 + s), fp16(0x1EEE), fp16(0xC931)).
        // 0x1EEE = 1774 * 2^-18; 0xC931 = -1329 * 2^-7 = -2721792 * 2^-18.
        for (int s = 0; s <= 1020; ++s) {
            const std::int32_t num = (1024 + s) * 1774 - 2721792;
            entries[s]             = fp16_to_f32_exact(exact_dyadic_to_fp16(num));
        }
    }
};

inline const Mul1SumTable& mul1_sum_table() noexcept {
    static const Mul1SumTable table;
    return table;
}

inline std::uint32_t funnel_r(std::uint32_t lo, std::uint32_t hi, std::uint32_t shift) noexcept {
    const std::uint32_t s = shift & 31U;
    return s == 0U ? lo : ((lo >> s) | (hi << (32U - s)));
}

inline float decode_mul1_scalar(std::uint32_t w) noexcept {
    const std::uint32_t p = (w & 0xFFFFU) * 0x83DCD12DU;
    const std::uint32_t s =
        (p & 0xFFU) + ((p >> 8) & 0xFFU) + ((p >> 16) & 0xFFU) + ((p >> 24) & 0xFFU);
    return mul1_sum_table().entries[s];
}

// Extract the 8 ring-ordered 16-bit windows (w0..w7) for a given warp lane (0..31),
// bit-identical to GPU exl3::dq_mma_a<BitsX2>.
//   w0..w3 -> m = (lane >> 2),     k = {2*tid+0, 2*tid+1, 2*tid+8, 2*tid+9}
//   w4..w7 -> m = (lane >> 2) + 8, k = {2*tid+0, 2*tid+1, 2*tid+8, 2*tid+9}
template <int BitsX2>
inline void extract_lane_windows(const std::uint32_t* words, int lane, std::uint32_t (&w)[8]) noexcept {
    if constexpr (BitsX2 == 5) {
        constexpr int kWords = 20;
        const int e7         = 20 * lane + 20 + 640;
        const int e3         = e7 - 10;
        const int lo7        = ((e7 - 24) >> 5) % kWords;
        const int hi7        = ((e7 - 1) >> 5) % kWords;
        const std::uint32_t s7 = static_cast<std::uint32_t>((-e7) & 31);
        const int lo3        = ((e3 - 24) >> 5) % kWords;
        const int hi3        = ((e3 - 1) >> 5) % kWords;
        const std::uint32_t s3 = static_cast<std::uint32_t>((-e3) & 31);
        const std::uint32_t t7 = funnel_r(words[hi7], words[lo7], s7);
        const std::uint32_t t3 = funnel_r(words[hi3], words[lo3], s3);
        w[0] = (t3 >> 8) & 0xFFFFU;
        w[1] = (t3 >> 5) & 0xFFFFU;
        w[2] = (t3 >> 3) & 0xFFFFU;
        w[3] = t3 & 0xFFFFU;
        w[4] = (t7 >> 8) & 0xFFFFU;
        w[5] = (t7 >> 5) & 0xFFFFU;
        w[6] = (t7 >> 3) & 0xFFFFU;
        w[7] = t7 & 0xFFFFU;
    } else if constexpr (BitsX2 == 6) {
        constexpr int kWords   = 24;
        const int e7           = 24 * lane + 24 + 768;
        const int lo           = ((e7 - 37) >> 5) % kWords;
        const int hi           = ((e7 - 1) >> 5) % kWords;
        const std::uint32_t s  = static_cast<std::uint32_t>((-e7) & 31);
        const std::uint64_t m  = ((static_cast<std::uint64_t>(words[lo]) << 32) | words[hi]) >> s;
        const std::uint32_t l3 = static_cast<std::uint32_t>(m);
        const std::uint32_t h3 = static_cast<std::uint32_t>(m >> 12);
        w[0] = (h3 >> 9) & 0xFFFFU;
        w[1] = (h3 >> 6) & 0xFFFFU;
        w[2] = (h3 >> 3) & 0xFFFFU;
        w[3] = h3 & 0xFFFFU;
        w[4] = (l3 >> 9) & 0xFFFFU;
        w[5] = (l3 >> 6) & 0xFFFFU;
        w[6] = (l3 >> 3) & 0xFFFFU;
        w[7] = l3 & 0xFFFFU;
    } else if constexpr (BitsX2 == 10) {
        constexpr int kWords    = 40;
        const int e7            = 40 * lane + 40 + 1280;
        const int i2            = ((e7 - 1) >> 5) % kWords;
        const int i1            = i2 == 0 ? kWords - 1 : i2 - 1;
        const int i0            = i1 == 0 ? kWords - 1 : i1 - 1;
        const std::uint32_t s   = static_cast<std::uint32_t>((-e7) & 31);
        const std::uint32_t lo  = funnel_r(words[i2], words[i1], s);
        const std::uint32_t mid = funnel_r(words[i1], words[i0], s);
        const std::uint32_t m0  = funnel_r(lo, mid, 20U);
        w[0] = (m0 >> 15) & 0xFFFFU;
        w[1] = (m0 >> 10) & 0xFFFFU;
        w[2] = (m0 >> 5) & 0xFFFFU;
        w[3] = m0 & 0xFFFFU;
        w[4] = (lo >> 15) & 0xFFFFU;
        w[5] = (lo >> 10) & 0xFFFFU;
        w[6] = (lo >> 5) & 0xFFFFU;
        w[7] = lo & 0xFFFFU;
    } else if constexpr (BitsX2 == 12) {
        constexpr int kWords    = 48;
        const int e7            = 48 * lane + 48 + 1536;
        const int i2            = ((e7 - 1) >> 5) % kWords;
        const int i1            = i2 == 0 ? kWords - 1 : i2 - 1;
        const int i0            = i1 == 0 ? kWords - 1 : i1 - 1;
        const std::uint32_t s   = (lane & 1) ? 0U : 16U;
        const std::uint32_t lo  = funnel_r(words[i2], words[i1], s);
        const std::uint32_t mid = funnel_r(words[i1], words[i0], s);
        const std::uint32_t m0  = funnel_r(lo, mid, 18U);
        w[0] = (mid >> 10) & 0xFFFFU;
        w[1] = (mid >> 4) & 0xFFFFU;
        w[2] = (m0 >> 12) & 0xFFFFU;
        w[3] = (m0 >> 6) & 0xFFFFU;
        w[4] = m0 & 0xFFFFU;
        w[5] = (lo >> 12) & 0xFFFFU;
        w[6] = (lo >> 6) & 0xFFFFU;
        w[7] = lo & 0xFFFFU;
    }
}

// Canonical 7-stage 128-point Sylvester Walsh-Hadamard transform (bit-exact with GPU warp Hadamard).
void hadamard_128_scalar(float v[128]) noexcept {
    for (int step = 1; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += (step << 1)) {
            for (int i = 0; i < step; ++i) {
                const float a        = v[base + i];
                const float b        = v[base + i + step];
                v[base + i]          = canon::add_rn(a, b);
                v[base + i + step]   = canon::add_rn(a, -b);
            }
        }
    }
    for (int i = 0; i < 128; ++i) { v[i] = canon::mul_rn(v[i], kInvSqrt128); }
}

template <int BitsX2>
void matrix_blocks_scalar(const std::uint8_t* payload, int n, int k, const float* const* xh,
                          int ncols, int nb_begin, int nb_end, std::uint16_t* const* out_bf16) {
    constexpr int kTileWords32 = 4 * BitsX2;
    const auto dg              = exl3::dense_geometry(
        BitsX2 == 5 ? QType::EXL3_MUL1_2_5
                    : (BitsX2 == 6 ? QType::EXL3_MUL1_3
                                   : (BitsX2 == 10 ? QType::EXL3_MUL1_5 : QType::EXL3_MUL1_6)),
        static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k));
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(payload);
    const auto* svh     = reinterpret_cast<const std::uint16_t*>(payload + dg.svh_offset);
    const int k_tiles   = k / 16;
    const int tn_total  = n / 16;
    const std::size_t row_stride = static_cast<std::size_t>(tn_total) * kTileWords32;

    for (int nb = nb_begin; nb < nb_end; ++nb) {
        alignas(64) float acc[8][4][kMaxColumns][16]{}; // [tile][tid][col][m]
        for (int tk = 0; tk < k_tiles; ++tk) {
            const std::uint32_t* w_base =
                trellis + static_cast<std::size_t>(tk) * row_stride +
                static_cast<std::size_t>(nb * 8) * kTileWords32;
            const int k_off = tk * 16;
            for (int t = 0; t < 8; ++t) {
                const std::uint32_t* tile = w_base + static_cast<std::size_t>(t) * kTileWords32;
                for (int tid = 0; tid < 4; ++tid) {
                    const int k_idx[4] = {k_off + 2 * tid, k_off + 2 * tid + 1,
                                          k_off + 2 * tid + 8, k_off + 2 * tid + 9};
                    for (int g = 0; g < 8; ++g) {
                        std::uint32_t win[8];
                        extract_lane_windows<BitsX2>(tile, 4 * g + tid, win);
                        float wf[8];
                        for (int j = 0; j < 8; ++j) { wf[j] = decode_mul1_scalar(win[j]); }
                        for (int c = 0; c < ncols; ++c) {
                            const float x0 = xh[c][k_idx[0]];
                            const float x1 = xh[c][k_idx[1]];
                            const float x2 = xh[c][k_idx[2]];
                            const float x3 = xh[c][k_idx[3]];
                            float a_lo     = acc[t][tid][c][g];
                            a_lo           = canon::fma_rn(wf[0], x0, a_lo);
                            a_lo           = canon::fma_rn(wf[1], x1, a_lo);
                            a_lo           = canon::fma_rn(wf[2], x2, a_lo);
                            a_lo           = canon::fma_rn(wf[3], x3, a_lo);
                            acc[t][tid][c][g] = a_lo;
                            float a_hi     = acc[t][tid][c][g + 8];
                            a_hi           = canon::fma_rn(wf[4], x0, a_hi);
                            a_hi           = canon::fma_rn(wf[5], x1, a_hi);
                            a_hi           = canon::fma_rn(wf[6], x2, a_hi);
                            a_hi           = canon::fma_rn(wf[7], x3, a_hi);
                            acc[t][tid][c][g + 8] = a_hi;
                        }
                    }
                }
            }
        }
        const int n_base = nb * 128;
        for (int c = 0; c < ncols; ++c) {
            alignas(64) float out128[128];
            for (int t = 0; t < 8; ++t) {
                for (int m = 0; m < 16; ++m) {
                    const float s01     = canon::add_rn(acc[t][0][c][m], acc[t][1][c][m]);
                    const float s23     = canon::add_rn(acc[t][2][c][m], acc[t][3][c][m]);
                    out128[t * 16 + m]  = canon::add_rn(s01, s23);
                }
            }
            hadamard_128_scalar(out128);
            std::uint16_t* dst = out_bf16[c] + n_base;
            for (int i = 0; i < 128; ++i) {
                dst[i] = canon::f32_to_bf16_rn(
                    canon::mul_rn(out128[i], fp16_to_f32_exact(svh[n_base + i])));
            }
        }
    }
}

#if defined(INFERNIX_CPU_X86)

// Precomputed permute & shift tables for 2.5 bpw (BitsX2 == 5) AVX-512 full-vector extraction.
struct Bits5Avx512Tables {
    alignas(64) std::int32_t lo_idx[4][16];
    alignas(64) std::int32_t hi_idx[4][16];
    alignas(64) std::int32_t shift[4][16];
    alignas(64) std::int32_t rshift[4][16];

    Bits5Avx512Tables() noexcept {
        for (int tid = 0; tid < 4; ++tid) {
            for (int m = 0; m < 16; ++m) {
                const int g    = m & 7;
                const int lane = 4 * g + tid;
                const int e    = (m < 8) ? (20 * lane + 20 + 640 - 10) : (20 * lane + 20 + 640);
                lo_idx[tid][m] = ((e - 24) >> 5) % 20;
                hi_idx[tid][m] = ((e - 1) >> 5) % 20;
                const int s    = (-e) & 31;
                shift[tid][m]  = s;
                rshift[tid][m] = 32 - s;
            }
        }
    }
};

inline const Bits5Avx512Tables& bits5_avx512_tables() noexcept {
    static const Bits5Avx512Tables tables;
    return tables;
}

INFERNIX_TARGET("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")
inline void hadamard_128_avx512_regs(__m512 (&r)[8]) noexcept {
    // Stages 0..3 within each 16-lane ZMM register.
    for (int j = 0; j < 8; ++j) {
        __m512 x = r[j];
        // Stage 0: step = 1
        __m512 p = _mm512_permute_ps(x, 0xB1);
        x        = _mm512_mask_sub_ps(_mm512_add_ps(x, p), 0xAAAAU, p, x);
        // Stage 1: step = 2
        p = _mm512_permute_ps(x, 0x4E);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, p), 0xCCCCU, p, x);
        // Stage 2: step = 4
        p = _mm512_shuffle_f32x4(x, x, 0xB1);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, p), 0xF0F0U, p, x);
        // Stage 3: step = 8
        p    = _mm512_shuffle_f32x4(x, x, 0x4E);
        r[j] = _mm512_mask_sub_ps(_mm512_add_ps(x, p), 0xFF00U, p, x);
    }
    // Stage 4: step = 16
    for (int j = 0; j < 8; j += 2) {
        const __m512 a = r[j];
        const __m512 b = r[j + 1];
        r[j]           = _mm512_add_ps(a, b);
        r[j + 1]       = _mm512_sub_ps(a, b);
    }
    // Stage 5: step = 32
    for (int j = 0; j < 8; j += 4) {
        for (int k = 0; k < 2; ++k) {
            const __m512 a = r[j + k];
            const __m512 b = r[j + k + 2];
            r[j + k]       = _mm512_add_ps(a, b);
            r[j + k + 2]   = _mm512_sub_ps(a, b);
        }
    }
    // Stage 6: step = 64 + inv_sqrt128 scale
    const __m512 inv = _mm512_set1_ps(kInvSqrt128);
    for (int j = 0; j < 4; ++j) {
        const __m512 a = r[j];
        const __m512 b = r[j + 4];
        r[j]           = _mm512_mul_ps(_mm512_add_ps(a, b), inv);
        r[j + 4]       = _mm512_mul_ps(_mm512_sub_ps(a, b), inv);
    }
}

INFERNIX_TARGET("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")
inline void store_f32x16_to_bf16_canon(__m512 v, std::uint16_t* dst) noexcept {
    // Exact canonical BF16 RNE matching canon::f32_to_bf16_rn (NaN -> 0x7FC0).
    const __m512i u       = _mm512_castps_si512(v);
    const __m512i abs_u   = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));
    const __mmask16 isnan = _mm512_cmpgt_epu32_mask(abs_u, _mm512_set1_epi32(0x7F800000));
    const __m512i lsb     = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_srli_epi32(
        _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), lsb), 16);
    const __m512i fixed = _mm512_mask_mov_epi32(rounded, isnan, _mm512_set1_epi32(0x7FC0));
    const __m256i packed = _mm512_cvtepi32_epi16(fixed);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), packed);
}

INFERNIX_TARGET("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")
void input_hadamard_avx512(const std::uint16_t* x_bf16, const std::uint16_t* suh_f16,
                           int block_begin, int block_end, float* xh_out) noexcept {
    for (int b = block_begin; b < block_end; ++b) {
        const int base = b * 128;
        __m512 r[8];
        for (int j = 0; j < 8; ++j) {
            const __m256i x16 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bf16 + base + j * 16));
            const __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(x16), 16));
            const __m256i s16 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(suh_f16 + base + j * 16));
            const __m512 sf = _mm512_cvtph_ps(s16);
            r[j]            = _mm512_mul_ps(xf, sf);
        }
        hadamard_128_avx512_regs(r);
        for (int j = 0; j < 8; ++j) { _mm512_storeu_ps(xh_out + base + j * 16, r[j]); }
    }
}

template <int BitsX2, int NCols>
INFERNIX_TARGET("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")
void matrix_blocks_avx512_impl(const std::uint8_t* payload, int n, int k, const float* const* xh,
                               int nb_begin, int nb_end, std::uint16_t* const* out_bf16,
                               int prefetch_bytes) {
    constexpr int kTileWords32 = 4 * BitsX2;
    const auto dg              = exl3::dense_geometry(
        BitsX2 == 5 ? QType::EXL3_MUL1_2_5
                    : (BitsX2 == 6 ? QType::EXL3_MUL1_3
                                   : (BitsX2 == 10 ? QType::EXL3_MUL1_5 : QType::EXL3_MUL1_6)),
        static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k));
    const auto* trellis          = reinterpret_cast<const std::uint32_t*>(payload);
    const auto* svh              = reinterpret_cast<const std::uint16_t*>(payload + dg.svh_offset);
    const float* lut             = mul1_sum_table().entries;
    const int k_tiles            = k / 16;
    const int tn_total           = n / 16;
    const std::size_t row_stride = static_cast<std::size_t>(tn_total) * kTileWords32;
    const int pf_tiles           = prefetch_bytes > 0 ? std::max(1, prefetch_bytes / (8 * kTileWords32 * 4)) : 0;

    const __m512i kMul   = _mm512_set1_epi32(static_cast<int>(0x83DCD12DU));
    const __m512i kOnes  = _mm512_set1_epi32(0x01010101);
    const __m512i kZero  = _mm512_setzero_si512();
    const __m512i kMask16 = _mm512_set1_epi32(0xFFFF);

    __m512i b5_lo[4], b5_hi[4], b5_sh[4], b5_rsh[4];
    if constexpr (BitsX2 == 5) {
        const auto& tbl = bits5_avx512_tables();
        for (int tid = 0; tid < 4; ++tid) {
            b5_lo[tid]  = _mm512_load_si512(tbl.lo_idx[tid]);
            b5_hi[tid]  = _mm512_load_si512(tbl.hi_idx[tid]);
            b5_sh[tid]  = _mm512_load_si512(tbl.shift[tid]);
            b5_rsh[tid] = _mm512_load_si512(tbl.rshift[tid]);
        }
    }

    for (int nb = nb_begin; nb < nb_end; ++nb) {
        alignas(64) float acc[8][4][NCols][16];
        std::memset(acc, 0, sizeof(acc));

        for (int tk = 0; tk < k_tiles; ++tk) {
            const std::uint32_t* w_base =
                trellis + static_cast<std::size_t>(tk) * row_stride +
                static_cast<std::size_t>(nb * 8) * kTileWords32;
            if (pf_tiles > 0 && tk + pf_tiles < k_tiles) {
                const char* pf = reinterpret_cast<const char*>(
                    trellis + static_cast<std::size_t>(tk + pf_tiles) * row_stride +
                    static_cast<std::size_t>(nb * 8) * kTileWords32);
                constexpr int kBurstBytes = 8 * kTileWords32 * 4;
                for (int off = 0; off < kBurstBytes; off += 64) { _mm_prefetch(pf + off, _MM_HINT_T0); }
            }
            const int k_off = tk * 16;

            for (int t = 0; t < 8; ++t) {
                const std::uint32_t* tile = w_base + static_cast<std::size_t>(t) * kTileWords32;
                if constexpr (BitsX2 == 5) {
                    const __m512i z0 = _mm512_loadu_si512(tile);
                    const __m512i z1 = _mm512_maskz_loadu_epi32(0x000FU, tile + 16);
                    for (int tid = 0; tid < 4; ++tid) {
                        __m512 a[NCols];
                        for (int c = 0; c < NCols; ++c) { a[c] = _mm512_load_ps(acc[t][tid][c]); }
                        const __m512i lo_v = _mm512_permutex2var_epi32(z0, b5_lo[tid], z1);
                        const __m512i hi_v = _mm512_permutex2var_epi32(z0, b5_hi[tid], z1);
                        const __m512i T    = _mm512_or_si512(_mm512_srlv_epi32(hi_v, b5_sh[tid]),
                                                             _mm512_sllv_epi32(lo_v, b5_rsh[tid]));
                        const int k_idx[4] = {k_off + 2 * tid, k_off + 2 * tid + 1,
                                              k_off + 2 * tid + 8, k_off + 2 * tid + 9};
                        const __m512i wv[4] = {
                            _mm512_and_si512(_mm512_srli_epi32(T, 8), kMask16),
                            _mm512_and_si512(_mm512_srli_epi32(T, 5), kMask16),
                            _mm512_and_si512(_mm512_srli_epi32(T, 3), kMask16),
                            _mm512_and_si512(T, kMask16),
                        };
                        for (int sk = 0; sk < 4; ++sk) {
                            const __m512i prod = _mm512_mullo_epi32(wv[sk], kMul);
                            const __m512i bsum = _mm512_dpbusd_epi32(kZero, prod, kOnes);
                            const __m512 wf    = _mm512_i32gather_ps(bsum, lut, 4);
                            const int kk       = k_idx[sk];
                            for (int c = 0; c < NCols; ++c) {
                                a[c] = _mm512_fmadd_ps(wf, _mm512_set1_ps(xh[c][kk]), a[c]);
                            }
                        }
                        for (int c = 0; c < NCols; ++c) { _mm512_store_ps(acc[t][tid][c], a[c]); }
                    }
                } else {
                    for (int tid = 0; tid < 4; ++tid) {
                        __m512 a[NCols];
                        for (int c = 0; c < NCols; ++c) { a[c] = _mm512_load_ps(acc[t][tid][c]); }
                        alignas(64) std::uint32_t wbuf[4][16];
                        for (int g = 0; g < 8; ++g) {
                            std::uint32_t win[8];
                            extract_lane_windows<BitsX2>(tile, 4 * g + tid, win);
                            for (int sk = 0; sk < 4; ++sk) {
                                wbuf[sk][g]     = win[sk];
                                wbuf[sk][g + 8] = win[sk + 4];
                            }
                        }
                        const int k_idx[4] = {k_off + 2 * tid, k_off + 2 * tid + 1,
                                              k_off + 2 * tid + 8, k_off + 2 * tid + 9};
                        for (int sk = 0; sk < 4; ++sk) {
                            const __m512i wv   = _mm512_load_si512(wbuf[sk]);
                            const __m512i prod = _mm512_mullo_epi32(wv, kMul);
                            const __m512i bsum = _mm512_dpbusd_epi32(kZero, prod, kOnes);
                            const __m512 wf    = _mm512_i32gather_ps(bsum, lut, 4);
                            const int kk       = k_idx[sk];
                            for (int c = 0; c < NCols; ++c) {
                                a[c] = _mm512_fmadd_ps(wf, _mm512_set1_ps(xh[c][kk]), a[c]);
                            }
                        }
                        for (int c = 0; c < NCols; ++c) { _mm512_store_ps(acc[t][tid][c], a[c]); }
                    }
                }
            }
        }

        // Epilogue: 4-way canonical reduction + in-register 128-pt Hadamard + svh + BF16 store.
        const int n_base = nb * 128;
        __m512 svh_v[8];
        for (int t = 0; t < 8; ++t) {
            const __m256i s16 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(svh + n_base + t * 16));
            svh_v[t] = _mm512_cvtph_ps(s16);
        }
        for (int c = 0; c < NCols; ++c) {
            __m512 r[8];
            for (int t = 0; t < 8; ++t) {
                const __m512 s01 = _mm512_add_ps(_mm512_load_ps(acc[t][0][c]), _mm512_load_ps(acc[t][1][c]));
                const __m512 s23 = _mm512_add_ps(_mm512_load_ps(acc[t][2][c]), _mm512_load_ps(acc[t][3][c]));
                r[t]             = _mm512_add_ps(s01, s23);
            }
            hadamard_128_avx512_regs(r);
            std::uint16_t* dst = out_bf16[c] + n_base;
            for (int t = 0; t < 8; ++t) {
                store_f32x16_to_bf16_canon(_mm512_mul_ps(r[t], svh_v[t]), dst + t * 16);
            }
        }
    }
}

INFERNIX_TARGET("avx2,fma,f16c")
inline __m256 decode8_avx2(const std::uint32_t* ptr, const float* lut, __m256i kMul, __m256i kEvenB,
                           __m256i kLo16) noexcept {
    const __m256i wv = _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr));
    const __m256i p  = _mm256_mullo_epi32(wv, kMul);
    const __m256i s0 = _mm256_and_si256(p, kEvenB);
    const __m256i s1 = _mm256_and_si256(_mm256_srli_epi32(p, 8), kEvenB);
    const __m256i s  = _mm256_add_epi32(s0, s1);
    const __m256i bs = _mm256_add_epi32(_mm256_and_si256(s, kLo16), _mm256_srli_epi32(s, 16));
    return _mm256_i32gather_ps(lut, bs, 4);
}

template <int BitsX2, int NCols>
INFERNIX_TARGET("avx2,fma,f16c")
void matrix_blocks_avx2_impl(const std::uint8_t* payload, int n, int k, const float* const* xh,
                             int nb_begin, int nb_end, std::uint16_t* const* out_bf16,
                             int prefetch_bytes) {
    constexpr int kTileWords32 = 4 * BitsX2;
    const auto dg              = exl3::dense_geometry(
        BitsX2 == 5 ? QType::EXL3_MUL1_2_5
                    : (BitsX2 == 6 ? QType::EXL3_MUL1_3
                                   : (BitsX2 == 10 ? QType::EXL3_MUL1_5 : QType::EXL3_MUL1_6)),
        static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k));
    const auto* trellis          = reinterpret_cast<const std::uint32_t*>(payload);
    const auto* svh              = reinterpret_cast<const std::uint16_t*>(payload + dg.svh_offset);
    const float* lut             = mul1_sum_table().entries;
    const int k_tiles            = k / 16;
    const int tn_total           = n / 16;
    const std::size_t row_stride = static_cast<std::size_t>(tn_total) * kTileWords32;
    const int pf_tiles           = prefetch_bytes > 0 ? std::max(1, prefetch_bytes / (8 * kTileWords32 * 4)) : 0;

    const __m256i kMul    = _mm256_set1_epi32(static_cast<int>(0x83DCD12DU));
    const __m256i kEvenB  = _mm256_set1_epi32(0x00FF00FF);
    const __m256i kLo16   = _mm256_set1_epi32(0x0000FFFF);

    for (int nb = nb_begin; nb < nb_end; ++nb) {
        alignas(32) float acc[8][4][NCols][16];
        std::memset(acc, 0, sizeof(acc));

        for (int tk = 0; tk < k_tiles; ++tk) {
            const std::uint32_t* w_base =
                trellis + static_cast<std::size_t>(tk) * row_stride +
                static_cast<std::size_t>(nb * 8) * kTileWords32;
            if (pf_tiles > 0 && tk + pf_tiles < k_tiles) {
                const char* pf = reinterpret_cast<const char*>(
                    trellis + static_cast<std::size_t>(tk + pf_tiles) * row_stride +
                    static_cast<std::size_t>(nb * 8) * kTileWords32);
                constexpr int kBurstBytes = 8 * kTileWords32 * 4;
                for (int off = 0; off < kBurstBytes; off += 64) { _mm_prefetch(pf + off, _MM_HINT_T0); }
            }
            const int k_off = tk * 16;
            for (int t = 0; t < 8; ++t) {
                const std::uint32_t* tile = w_base + static_cast<std::size_t>(t) * kTileWords32;
                for (int tid = 0; tid < 4; ++tid) {
                    __m256 a_lo[NCols], a_hi[NCols];
                    for (int c = 0; c < NCols; ++c) {
                        a_lo[c] = _mm256_load_ps(acc[t][tid][c]);
                        a_hi[c] = _mm256_load_ps(acc[t][tid][c] + 8);
                    }
                    alignas(32) std::uint32_t wbuf[4][16];
                    for (int g = 0; g < 8; ++g) {
                        std::uint32_t win[8];
                        extract_lane_windows<BitsX2>(tile, 4 * g + tid, win);
                        for (int sk = 0; sk < 4; ++sk) {
                            wbuf[sk][g]     = win[sk];
                            wbuf[sk][g + 8] = win[sk + 4];
                        }
                    }
                    const int k_idx[4] = {k_off + 2 * tid, k_off + 2 * tid + 1,
                                          k_off + 2 * tid + 8, k_off + 2 * tid + 9};
                    for (int sk = 0; sk < 4; ++sk) {
                        const __m256 wf_lo = decode8_avx2(wbuf[sk], lut, kMul, kEvenB, kLo16);
                        const __m256 wf_hi = decode8_avx2(wbuf[sk] + 8, lut, kMul, kEvenB, kLo16);
                        const int kk       = k_idx[sk];
                        for (int c = 0; c < NCols; ++c) {
                            const __m256 xv = _mm256_set1_ps(xh[c][kk]);
                            a_lo[c]         = _mm256_fmadd_ps(wf_lo, xv, a_lo[c]);
                            a_hi[c]         = _mm256_fmadd_ps(wf_hi, xv, a_hi[c]);
                        }
                    }
                    for (int c = 0; c < NCols; ++c) {
                        _mm256_store_ps(acc[t][tid][c], a_lo[c]);
                        _mm256_store_ps(acc[t][tid][c] + 8, a_hi[c]);
                    }
                }
            }
        }

        const int n_base = nb * 128;
        for (int c = 0; c < NCols; ++c) {
            alignas(32) float out128[128];
            for (int t = 0; t < 8; ++t) {
                for (int half = 0; half < 16; half += 8) {
                    const __m256 s01 =
                        _mm256_add_ps(_mm256_load_ps(acc[t][0][c] + half), _mm256_load_ps(acc[t][1][c] + half));
                    const __m256 s23 =
                        _mm256_add_ps(_mm256_load_ps(acc[t][2][c] + half), _mm256_load_ps(acc[t][3][c] + half));
                    _mm256_store_ps(out128 + t * 16 + half, _mm256_add_ps(s01, s23));
                }
            }
            hadamard_128_scalar(out128);
            std::uint16_t* dst = out_bf16[c] + n_base;
            for (int i = 0; i < 128; ++i) {
                dst[i] = canon::f32_to_bf16_rn(
                    canon::mul_rn(out128[i], fp16_to_f32_exact(svh[n_base + i])));
            }
        }
    }
}

bool host_has_fma_f16c() noexcept {
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    }();
    return ok;
}

template <int BitsX2>
void dispatch_matrix_blocks(CpuIsa isa, const std::uint8_t* payload, int n, int k,
                            const float* const* xh, int ncols, int nb_begin, int nb_end,
                            std::uint16_t* const* out_bf16, int prefetch_bytes) {
    if (isa == CpuIsa::kAvx512Vnni && host_has_fma_f16c()) {
        switch (ncols) {
        case 1: matrix_blocks_avx512_impl<BitsX2, 1>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 2: matrix_blocks_avx512_impl<BitsX2, 2>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 3: matrix_blocks_avx512_impl<BitsX2, 3>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 4: matrix_blocks_avx512_impl<BitsX2, 4>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 5: matrix_blocks_avx512_impl<BitsX2, 5>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 6: matrix_blocks_avx512_impl<BitsX2, 6>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 7: matrix_blocks_avx512_impl<BitsX2, 7>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 8: matrix_blocks_avx512_impl<BitsX2, 8>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        default: break;
        }
    }
    if ((isa == CpuIsa::kAvx2 || isa == CpuIsa::kAvxVnni) && host_has_fma_f16c()) {
        switch (ncols) {
        case 1: matrix_blocks_avx2_impl<BitsX2, 1>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 2: matrix_blocks_avx2_impl<BitsX2, 2>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 3: matrix_blocks_avx2_impl<BitsX2, 3>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 4: matrix_blocks_avx2_impl<BitsX2, 4>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 5: matrix_blocks_avx2_impl<BitsX2, 5>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 6: matrix_blocks_avx2_impl<BitsX2, 6>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 7: matrix_blocks_avx2_impl<BitsX2, 7>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        case 8: matrix_blocks_avx2_impl<BitsX2, 8>(payload, n, k, xh, nb_begin, nb_end, out_bf16, prefetch_bytes); return;
        default: break;
        }
    }
    matrix_blocks_scalar<BitsX2>(payload, n, k, xh, ncols, nb_begin, nb_end, out_bf16);
}

#else

template <int BitsX2>
void dispatch_matrix_blocks(CpuIsa, const std::uint8_t* payload, int n, int k,
                            const float* const* xh, int ncols, int nb_begin, int nb_end,
                            std::uint16_t* const* out_bf16, int) {
    matrix_blocks_scalar<BitsX2>(payload, n, k, xh, ncols, nb_begin, nb_end, out_bf16);
}

#endif

} // namespace

bool exl3_cpu_supported(const ExpertFormat& format, const Geometry& geometry) noexcept {
    return format.kind() == ExpertBankKind::kExl3 && format.down == format.gate_up && geometry.hidden > 0 &&
           geometry.intermediate > 0 && (geometry.hidden % 128) == 0 &&
           (geometry.intermediate % 128) == 0;
}

float exl3_mul1_decode_host(std::uint16_t window) noexcept { return decode_mul1_scalar(window); }

void exl3_input_hadamard(CpuIsa isa, const std::uint16_t* x_bf16, const std::uint16_t* suh_f16,
                         int block_begin, int block_end, float* xh_out) {
#if defined(INFERNIX_CPU_X86)
    if (isa == CpuIsa::kAvx512Vnni && host_has_fma_f16c()) {
        input_hadamard_avx512(x_bf16, suh_f16, block_begin, block_end, xh_out);
        return;
    }
#else
    (void)isa;
#endif
    for (int b = block_begin; b < block_end; ++b) {
        const int base = b * 128;
        float buf[128];
        for (int i = 0; i < 128; ++i) {
            buf[i] = canon::mul_rn(canon::bf16_to_f32(x_bf16[base + i]),
                                   fp16_to_f32_exact(suh_f16[base + i]));
        }
        hadamard_128_scalar(buf);
        std::memcpy(xh_out + base, buf, sizeof(buf));
    }
}

void exl3_swiglu_down_xh(CpuIsa isa, const std::uint16_t* gate_bf16, const std::uint16_t* up_bf16,
                         const std::uint16_t* down_suh_f16, int block_begin, int block_end,
                         float swiglu_limit, float* xh_down_out) {
    alignas(64) std::uint16_t h_block[128];
    for (int b = block_begin; b < block_end; ++b) {
        const int base = b * 128;
        if (swiglu_limit > 0.0F) {
            swiglu_bf16_clamped_n(isa, gate_bf16 + base, up_bf16 + base, 128, h_block, swiglu_limit);
        } else {
            swiglu_bf16_n(isa, gate_bf16 + base, up_bf16 + base, 128, h_block);
        }
        exl3_input_hadamard(isa, h_block, down_suh_f16 + base, 0, 1, xh_down_out + base);
    }
}

void exl3_matrix_blocks(CpuIsa isa, QType format, const std::uint8_t* matrix_payload, int n, int k,
                        const float* const* xh, int ncols, int nb_begin, int nb_end,
                        std::uint16_t* const* out_bf16, int prefetch_bytes) {
    if (ncols < 1 || ncols > kMaxColumns) {
        throw std::invalid_argument("offloaded_moe exl3: ncols must be in [1, 8]");
    }
    if (!cpu_isa_supported(isa)) {
        throw std::invalid_argument("offloaded_moe exl3: unsupported CPU ISA");
    }
    if (n <= 0 || k <= 0 || (n % 128) != 0 || (k % 128) != 0) {
        throw std::invalid_argument("offloaded_moe exl3: n and k must be positive multiples of 128");
    }
    switch (format) {
    case QType::EXL3_MUL1_2_5:
        dispatch_matrix_blocks<5>(isa, matrix_payload, n, k, xh, ncols, nb_begin, nb_end, out_bf16,
                                  prefetch_bytes);
        return;
    case QType::EXL3_MUL1_3:
        dispatch_matrix_blocks<6>(isa, matrix_payload, n, k, xh, ncols, nb_begin, nb_end, out_bf16,
                                  prefetch_bytes);
        return;
    case QType::EXL3_MUL1_5:
        dispatch_matrix_blocks<10>(isa, matrix_payload, n, k, xh, ncols, nb_begin, nb_end, out_bf16,
                                   prefetch_bytes);
        return;
    case QType::EXL3_MUL1_6:
        dispatch_matrix_blocks<12>(isa, matrix_payload, n, k, xh, ncols, nb_begin, nb_end, out_bf16,
                                   prefetch_bytes);
        return;
    default:
        throw std::invalid_argument("offloaded_moe exl3: unsupported format");
    }
}

void exl3_expert_forward(CpuIsa isa, const std::uint8_t* record, const ExpertFormat& format,
                         int ncols, const std::uint16_t* const* x, std::uint16_t* const* y,
                         const Geometry& geometry, int prefetch_bytes) {
    if (!exl3_cpu_supported(format, geometry)) {
        throw std::invalid_argument("offloaded_moe exl3: unsupported format or geometry");
    }
    if (ncols < 1 || ncols > kMaxColumns) {
        throw std::invalid_argument("offloaded_moe exl3: ncols must be in [1, 8]");
    }
    const int H        = geometry.hidden;
    const int I        = geometry.intermediate;
    const int h_blocks = H / 128;
    const int i_blocks = I / 128;
    const auto eg      = exl3::expert_geometry(format.gate_up, 1, static_cast<std::uint64_t>(H),
                                               static_cast<std::uint64_t>(I));

    const std::uint8_t* gate_ptr = record;
    const std::uint8_t* up_ptr   = record + eg.up_offset;
    const std::uint8_t* down_ptr = record + eg.down_offset;
    const auto* gate_suh         = reinterpret_cast<const std::uint16_t*>(gate_ptr + eg.gate.suh_offset);
    const auto* up_suh           = reinterpret_cast<const std::uint16_t*>(up_ptr + eg.gate.suh_offset);
    const auto* down_suh         = reinterpret_cast<const std::uint16_t*>(down_ptr + eg.down.suh_offset);

    std::vector<float> xh_gate_buf(static_cast<std::size_t>(ncols) * H);
    std::vector<float> xh_up_buf(static_cast<std::size_t>(ncols) * H);
    std::vector<float> xh_down_buf(static_cast<std::size_t>(ncols) * I);
    std::vector<std::uint16_t> gate_bf16(static_cast<std::size_t>(ncols) * I);
    std::vector<std::uint16_t> up_bf16(static_cast<std::size_t>(ncols) * I);

    const float* xh_gate_ptrs[kMaxColumns]{};
    const float* xh_up_ptrs[kMaxColumns]{};
    const float* xh_down_ptrs[kMaxColumns]{};
    std::uint16_t* gate_ptrs[kMaxColumns]{};
    std::uint16_t* up_ptrs[kMaxColumns]{};

    for (int c = 0; c < ncols; ++c) {
        float* xg = xh_gate_buf.data() + static_cast<std::size_t>(c) * H;
        float* xu = xh_up_buf.data() + static_cast<std::size_t>(c) * H;
        exl3_input_hadamard(isa, x[c], gate_suh, 0, h_blocks, xg);
        exl3_input_hadamard(isa, x[c], up_suh, 0, h_blocks, xu);
        xh_gate_ptrs[c] = xg;
        xh_up_ptrs[c]   = xu;
        gate_ptrs[c]    = gate_bf16.data() + static_cast<std::size_t>(c) * I;
        up_ptrs[c]      = up_bf16.data() + static_cast<std::size_t>(c) * I;
    }

    exl3_matrix_blocks(isa, format.gate_up, gate_ptr, I, H, xh_gate_ptrs, ncols, 0, i_blocks,
                       gate_ptrs, prefetch_bytes);
    exl3_matrix_blocks(isa, format.gate_up, up_ptr, I, H, xh_up_ptrs, ncols, 0, i_blocks, up_ptrs,
                       prefetch_bytes);

    for (int c = 0; c < ncols; ++c) {
        float* xd = xh_down_buf.data() + static_cast<std::size_t>(c) * I;
        exl3_swiglu_down_xh(isa, gate_ptrs[c], up_ptrs[c], down_suh, 0, i_blocks,
                            geometry.swiglu_limit, xd);
        xh_down_ptrs[c] = xd;
    }

    exl3_matrix_blocks(isa, format.down, down_ptr, H, I, xh_down_ptrs, ncols, 0, h_blocks, y,
                       prefetch_bytes);
}

} // namespace infernix::ops::offloaded_moe
