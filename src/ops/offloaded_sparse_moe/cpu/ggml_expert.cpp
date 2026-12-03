#include "ops/offloaded_sparse_moe/cpu/ggml_expert.h"

#include "core/ggml_format.h"
#include "ops/offloaded_sparse_moe/cpu/fp8_expert.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "ops/offloaded_sparse_moe/cpu/x86_mad.h"

#if defined(INFERNIX_CPU_X86)
#    define INFERNIX_GGML_X86 1
#endif

namespace infernix::ops::offloaded_moe {
namespace {

// Slices per block (the period of the d words).
constexpr int block_slices(QType q) {
    return q == QType::GGML_IQ4_NL || q == QType::GGML_Q8_0 ? 1 : q == QType::GGML_Q2_0 ? 2 : 8;
}

// The slice's X values from its limbs.
void limbs_to_x(const CpuLimbSlice& l, std::int32_t (&x)[32]) {
    for (int e = 0; e < 32; ++e) { x[e] = static_cast<std::int32_t>(l.hi[e]) * 2048 + l.lo[e]; }
}

// ------------------------------------------------------------------------------------- scalar

// The reference form: ggml_exact.h's chunks and terms, chunk by chunk.
template <QType F>
void row_sums_scalar(const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,
                     const CpuLimbSlice* const* columns, int ncols, ggml::I128* r) {
    constexpr int kBlockSlices = block_slices(F);
    constexpr int kBlockBytes  = static_cast<int>(ggml_block_bytes(F));
    for (int row = row_begin; row < row_end; ++row) {
        const std::uint8_t* w = matrix + static_cast<std::size_t>(row) * row_bytes;
        for (int c = 0; c < ncols; ++c) {
            ggml::I128 acc;
            for (int s = 0; s < slices; ++s) {
                std::int32_t x[32];
                limbs_to_x(columns[c][s], x);
                const std::uint8_t* block = w + static_cast<std::size_t>(s / kBlockSlices) * kBlockBytes;
                for (int p = 0; p < 4; ++p) {
                    ggml::accumulate(acc, ggml::chunk<F>(block, 4 * (s % kBlockSlices) + p), x + 8 * p);
                }
            }
            r[static_cast<std::size_t>(row - row_begin) * ncols + c] = acc;
        }
    }
}

#if defined(INFERNIX_GGML_X86)

template <int Bytes>
inline void prefetch_span(const std::uint8_t* ptr, int distance) {
    if (distance > 0) {
        const char* p = reinterpret_cast<const char*>(ptr) + distance;
        for (int off = 0; off < Bytes; off += 64) { _mm_prefetch(p + off, _MM_HINT_T0); }
    }
}

// ------------------------------------------------------------------------- AVX2 slice decoding

struct Decoded {
    __m256i q;      // 32 signed byte codes, element e in byte e
    int sub0, sub1; // elements 0-15, 16-31
    std::uint16_t d;
};

// Formats whose sub-scale is identically 1 (no code * sub multiply needed).
template <QType F>
inline constexpr bool kUnitSub =
    F == QType::GGML_Q8_0 || F == QType::GGML_IQ4_NL || F == QType::GGML_Q2_0;

// Formats whose two slice halves can have different sub-scales.
template <QType F>
inline constexpr bool kHalfSubs = F == QType::GGML_IQ2_S || F == QType::GGML_Q2_K || F == QType::GGML_Q3_K;

inline std::uint16_t u16(const std::uint8_t* p) {
    std::uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline std::uint32_t u32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// 0xFF in byte e where bit e of `bits` is set.
INFERNIX_TARGET("avx2")
inline __m256i sign_mask(std::uint32_t bits) {
    const __m256i v    = _mm256_set1_epi32(static_cast<int>(bits));
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3,
                                          3, 3, 3, 3, 3);
    const __m256i bit  = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(v, shuf), bit), bit);
}

INFERNIX_TARGET("avx2")
inline __m256i apply_signs(__m256i g, std::uint32_t bits) {
    const __m256i m = sign_mask(bits);
    return _mm256_sub_epi8(_mm256_xor_si256(g, m), m);
}

// kvalues_iq4nl of 16 bytes' low nibbles (elements 0-15) and high nibbles (16-31).
INFERNIX_TARGET("avx2")
inline __m256i iq4nl_codes(const std::uint8_t* qs) {
    const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ggml::k_kvalues_iq4nl));
    const __m128i m4    = _mm_set1_epi8(0x0F);
    const __m128i q     = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i lo    = _mm_shuffle_epi8(table, _mm_and_si128(q, m4));
    const __m128i hi    = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
    return _mm256_set_m128i(hi, lo);
}

// The IQ grid entries are read by scalar loads, not vpgather (microcoded and slow on hybrid CPUs'
// efficiency cores): the scalar loads measured faster end to end (MoE offload design §5.2).
template <QType F>
INFERNIX_TARGET("avx2")
inline Decoded decode(const std::uint8_t* row, int s) {
    Decoded o;
    if constexpr (F == QType::GGML_Q8_0) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s) * 34;
        o.d    = u16(b);
        o.sub0 = o.sub1 = 1;
        o.q    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2));
    } else if constexpr (F == QType::GGML_IQ4_NL) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s) * 18;
        o.d    = u16(b);
        o.sub0 = o.sub1 = 1;
        o.q    = iq4nl_codes(b + 2);
    } else if constexpr (F == QType::GGML_IQ4_XS) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 8) * 136;
        const int ib          = s % 8;
        o.d                   = u16(b);
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((u16(b + 2) >> (2 * ib)) & 3) << 4);
        o.sub0 = o.sub1 = ls - 32;
        o.q             = iq4nl_codes(b + 8 + 16 * ib);
    } else if constexpr (F == QType::GGML_Q2_0) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 2) * 18;
        o.d    = u16(b);
        o.sub0 = o.sub1 = 1;
        std::uint64_t q;
        std::memcpy(&q, b + 2 + 8 * (s % 2), 8);
        // Element 4i + j is bits 2j of byte i: t_j holds them in byte i, then the bytes interleave.
        const __m128i m   = _mm_set1_epi8(3);
        const __m128i v   = _mm_cvtsi64_si128(static_cast<long long>(q));
        const __m128i t0  = _mm_and_si128(v, m);
        const __m128i t1  = _mm_and_si128(_mm_srli_epi64(v, 2), m);
        const __m128i t2  = _mm_and_si128(_mm_srli_epi64(v, 4), m);
        const __m128i t3  = _mm_and_si128(_mm_srli_epi64(v, 6), m);
        const __m128i t01 = _mm_unpacklo_epi8(t0, t1);
        const __m128i t23 = _mm_unpacklo_epi8(t2, t3);
        const __m256i u   = _mm256_set_m128i(_mm_unpackhi_epi16(t01, t23), _mm_unpacklo_epi16(t01, t23));
        o.q               = _mm256_sub_epi8(u, _mm256_set1_epi8(1));
    } else if constexpr (F == QType::GGML_IQ3_S) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 8) * 110;
        const int sb          = s % 8;
        o.d                   = u16(b);
        o.sub0 = o.sub1        = 2 * ((b[106 + sb / 2] >> (4 * (sb % 2))) & 0xF) + 1;
        // Entry k: qs[k] | bit k of qh << 8.
        const std::uint8_t* qs = b + 2 + 8 * sb;
        const unsigned qh      = b[66 + sb];
        const auto e = [&](int k) { return static_cast<int>(ggml::k_iq3s_grid[qs[k] | (((qh >> k) & 1U) << 8)]); };
        o.q = apply_signs(_mm256_setr_epi32(e(0), e(1), e(2), e(3), e(4), e(5), e(6), e(7)), u32(b + 74 + 4 * sb));
    } else if constexpr (F == QType::GGML_IQ3_XXS) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 8) * 98;
        const int ib          = s % 8;
        o.d                   = u16(b);
        const std::uint32_t aux = u32(b + 66 + 4 * ib);
        o.sub0 = o.sub1 = 2 * static_cast<int>(aux >> 28) + 1;
        const std::uint8_t* qs = b + 2 + 8 * ib;
        const auto e           = [&](int k) { return static_cast<int>(ggml::k_iq3xxs_grid[qs[k]]); };
        const __m256i g        = _mm256_setr_epi32(e(0), e(1), e(2), e(3), e(4), e(5), e(6), e(7));
        const std::uint32_t signs = static_cast<std::uint32_t>(ggml::k_ksigns_iq2xs[aux & 127]) |
                                    static_cast<std::uint32_t>(ggml::k_ksigns_iq2xs[(aux >> 7) & 127]) << 8 |
                                    static_cast<std::uint32_t>(ggml::k_ksigns_iq2xs[(aux >> 14) & 127]) << 16 |
                                    static_cast<std::uint32_t>(ggml::k_ksigns_iq2xs[(aux >> 21) & 127]) << 24;
        o.q = apply_signs(g, signs);
    } else if constexpr (F == QType::GGML_Q4_K) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 8) * 144;
        const int sb          = s % 8;
        o.d                   = u16(b);
        int m;
        ggml::scale_min_k4(sb, b + 4, o.sub0, m);
        o.sub1          = o.sub0;
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16 + 32 * (sb / 2)));
        o.q = _mm256_and_si256(_mm256_srl_epi16(q, _mm_cvtsi32_si128(4 * (sb % 2))), _mm256_set1_epi8(0x0F));
    } else if constexpr (F == QType::GGML_Q2_K) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 8) * 84;
        const int sb = s % 8, half = sb / 4, plane = sb % 4;
        o.d             = u16(b + 80);
        o.sub0          = b[8 * half + 2 * plane] & 0xF;
        o.sub1          = b[8 * half + 2 * plane + 1] & 0xF;
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16 + 32 * half));
        o.q = _mm256_and_si256(_mm256_srl_epi16(q, _mm_cvtsi32_si128(2 * plane)), _mm256_set1_epi8(3));
    } else if constexpr (F == QType::GGML_Q3_K) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 8) * 110;
        const int sb = s % 8, half = sb / 4, plane = sb % 4;
        o.d            = u16(b + 108);
        const auto sub = [&](int i) {
            return (((b[96 + i % 8] >> (4 * (i / 8))) & 0xF) | (((b[104 + i % 4] >> (2 * (i / 4))) & 3) << 4)) - 32;
        };
        o.sub0           = sub(8 * half + 2 * plane);
        o.sub1           = sub(8 * half + 2 * plane + 1);
        const __m256i q  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 32 + 32 * half));
        const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
        const __m256i lo = _mm256_and_si256(_mm256_srl_epi16(q, _mm_cvtsi32_si128(2 * plane)), _mm256_set1_epi8(3));
        const __m256i hi = _mm256_and_si256(_mm256_srl_epi16(hm, _mm_cvtsi32_si128(4 * half + plane)), _mm256_set1_epi8(1));
        o.q = _mm256_sub_epi8(_mm256_or_si256(lo, _mm256_slli_epi16(hi, 2)), _mm256_set1_epi8(4));
    } else if constexpr (F == QType::GGML_IQ2_S) {
        const std::uint8_t* b = row + static_cast<std::size_t>(s / 8) * 82;
        const int ib          = s % 8;
        o.d                   = u16(b);
        const int sc          = b[74 + ib];
        o.sub0                = 2 * (sc & 0xF) + 1;
        o.sub1                = 2 * (sc >> 4) + 1;
        const std::uint8_t* qs = b + 2 + 4 * ib;
        const unsigned qh      = b[66 + ib];
        const int i0 = qs[0] | ((qh << 8) & 0x300), i1 = qs[1] | ((qh << 6) & 0x300);
        const int i2 = qs[2] | ((qh << 4) & 0x300), i3 = qs[3] | ((qh << 2) & 0x300);
        const __m256i g =
            _mm256_setr_epi64x(static_cast<long long>(ggml::k_iq2s_grid[i0]), static_cast<long long>(ggml::k_iq2s_grid[i1]),
                               static_cast<long long>(ggml::k_iq2s_grid[i2]), static_cast<long long>(ggml::k_iq2s_grid[i3]));
        o.q = apply_signs(g, u32(b + 34 + 4 * ib));
    }
    return o;
}

// ------------------------------------------------------------------------ AVX2 dot products
//
// The sub-scales go into the codes (|code * sub| <= 127 * 32 = 4064, or Q8_0's 128 * 1: a signed
// 16-bit word), so a column's slice is four 16-bit multiply-adds (vpmaddwd, or vpdpwssd with VNNI)
// against its two limb planes: per lane |w * x| < 2^24 per pair, below 2^29 over the four slices of
// a unit.

struct Weights {
    __m256i lo, hi; // code * sub as int16: elements 0-15, 16-31
};

INFERNIX_TARGET("avx2")
inline Weights scaled(const Decoded& d) {
    return {_mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(d.q)), _mm256_set1_epi16(static_cast<short>(d.sub0))),
            _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(d.q, 1)), _mm256_set1_epi16(static_cast<short>(d.sub1)))};
}

using x86::Avx2Mad;
using x86::AvxVnniMad;
using x86::hsum8;

// Slices per unit (one int32 accumulation), and units per block.
template <QType F>
inline constexpr int kUnitSlices = F == QType::GGML_IQ4_NL || F == QType::GGML_Q8_0 ? 1 : F == QType::GGML_Q2_0 ? 2 : 4;

// The min terms of a row's blocks (Q4_K, Q2_K): - mant(dmin) * sum(min * X sum) per block from the
// columns' 16-element X sums, the integers of ggml_exact.h's chunk terms (|min * sum| < 2^31 per
// half, a block's sum < 2^36).
template <QType F>
inline constexpr bool kMinTerms = F == QType::GGML_Q4_K || F == QType::GGML_Q2_K;

template <QType F, int NC>
inline void add_min_terms(const std::uint8_t* w, int slices, const CpuLimbSlice* const* columns, int c0, ggml::I128* out) {
    constexpr int kBlockBytes = static_cast<int>(ggml_block_bytes(F));
    for (int blk = 0; blk < slices / 8; ++blk) {
        const std::uint8_t* b = w + static_cast<std::size_t>(blk) * kBlockBytes;
        int mins[16]; // per 16 elements
        std::uint16_t dmin;
        if constexpr (F == QType::GGML_Q4_K) {
            dmin = u16(b + 2);
            for (int j = 0; j < 8; ++j) {
                int sc;
                ggml::scale_min_k4(j, b + 4, sc, mins[2 * j]);
                mins[2 * j + 1] = mins[2 * j];
            }
        } else {
            dmin = u16(b + 82);
            for (int j = 0; j < 16; ++j) { mins[j] = b[j] >> 4; }
        }
        std::int64_t mant;
        int shift;
        bool negative;
        ggml::f16_parts(dmin, mant, shift, negative);
        for (int k = 0; k < NC; ++k) {
            const CpuLimbSlice* col = columns[c0 + k] + 8 * blk;
            std::int64_t m          = 0;
            for (int j = 0; j < 16; ++j) { m += static_cast<std::int64_t>(mins[j]) * col[j / 2].sum[j % 2]; }
            ggml::add_shifted(out[k], (negative ? mant : -mant) * m, shift);
        }
    }
}

// Rows [row_begin, row_end) against NC columns. Each unit's lane vectors are kept in a batch of
// eight, reduced together, and each block's exact P = 2048 sum(w * hi) + sum(w * lo) (int64,
// |P| < 2^42) enters R as mant(d) * P * 2^(e(d) - 1). One copy per ISA, each for its target.
#define INFERNIX_GGML_ROW_SUMS(Name, Target, Mad)                                                                      \
    template <QType F, int NC>                                                                                         \
    INFERNIX_TARGET(Target)                                                                                            \
    void Name##_n(const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,                   \
                  const CpuLimbSlice* const* columns, int c0, int ncols, ggml::I128* r, int prefetch_bytes) {          \
        constexpr int kUnit          = kUnitSlices<F>;                                                                 \
        constexpr int kUnitsPerBlock = block_slices(F) / kUnit;                                                        \
        constexpr int kBlockBytes    = static_cast<int>(ggml_block_bytes(F));                                          \
        static_assert(8 % kUnitsPerBlock == 0, "a batch holds whole blocks");                                         \
        const int units = slices / kUnit;                                                                              \
        for (int row = row_begin; row < row_end; ++row) {                                                              \
            const std::uint8_t* w = matrix + static_cast<std::size_t>(row) * row_bytes;                                \
            ggml::I128 out[NC];                                                                                        \
            __m256i batch_lo[NC][8], batch_hi[NC][8];                                                                  \
            std::uint16_t batch_d[8];                                                                                  \
            int n = 0;                                                                                                 \
            prefetch_span<(8 / kUnitsPerBlock) * kBlockBytes>(w, prefetch_bytes);                                      \
            for (int u = 0; u < units; ++u) {                                                                          \
                __m256i lo[NC], hi[NC];                                                                                \
                for (int k = 0; k < NC; ++k) { lo[k] = hi[k] = _mm256_setzero_si256(); }                               \
                std::uint16_t d = 0;                                                                                   \
                for (int j = 0; j < kUnit; ++j) {                                                                      \
                    const int s       = u * kUnit + j;                                                                 \
                    const Decoded dw  = decode<F>(w, s);                                                               \
                    const Weights sw  = scaled(dw);                                                                    \
                    d                 = dw.d;                                                                          \
                    for (int k = 0; k < NC; ++k) {                                                                     \
                        const CpuLimbSlice& l = columns[c0 + k][s];                                                    \
                        const auto* xl = reinterpret_cast<const __m256i*>(l.lo);                                       \
                        const auto* xh = reinterpret_cast<const __m256i*>(l.hi);                                       \
                        lo[k] = Mad::mad(Mad::mad(lo[k], sw.lo, _mm256_load_si256(xl)), sw.hi, _mm256_load_si256(xl + 1)); \
                        hi[k] = Mad::mad(Mad::mad(hi[k], sw.lo, _mm256_load_si256(xh)), sw.hi, _mm256_load_si256(xh + 1)); \
                    }                                                                                                  \
                }                                                                                                      \
                for (int k = 0; k < NC; ++k) {                                                                         \
                    batch_lo[k][n] = lo[k];                                                                            \
                    batch_hi[k][n] = hi[k];                                                                            \
                }                                                                                                      \
                batch_d[n++] = d;                                                                                      \
                if (n == 8 || u + 1 == units) {                                                                        \
                    for (int k = 0; k < NC; ++k) {                                                                     \
                        for (int b = n; b < 8; ++b) { batch_lo[k][b] = batch_hi[k][b] = _mm256_setzero_si256(); }      \
                        alignas(32) std::int32_t sl[8], sh[8];                                                         \
                        _mm256_store_si256(reinterpret_cast<__m256i*>(sl), hsum8(batch_lo[k]));                       \
                        _mm256_store_si256(reinterpret_cast<__m256i*>(sh), hsum8(batch_hi[k]));                       \
                        for (int b = 0; b < n; b += kUnitsPerBlock) {                                                  \
                            std::int64_t p = 0;                                                                        \
                            for (int i = 0; i < kUnitsPerBlock; ++i) {                                                 \
                                p += static_cast<std::int64_t>(sh[b + i]) * 2048 + sl[b + i];                          \
                            }                                                                                          \
                            std::int64_t mant;                                                                         \
                            int shift;                                                                                 \
                            bool negative;                                                                             \
                            ggml::f16_parts(batch_d[b], mant, shift, negative);                                        \
                            ggml::add_shifted(out[k], (negative ? -mant : mant) * p, shift);                           \
                        }                                                                                              \
                    }                                                                                                  \
                    n = 0;                                                                                             \
                    if (u + 1 < units) {                                                                               \
                        prefetch_span<(8 / kUnitsPerBlock) * kBlockBytes>(                                             \
                            w + static_cast<std::size_t>((u + 1) / kUnitsPerBlock) * kBlockBytes, prefetch_bytes);     \
                    }                                                                                                  \
                }                                                                                                      \
            }                                                                                                          \
            if constexpr (kMinTerms<F>) { add_min_terms<F, NC>(w, slices, columns, c0, out); }                         \
            for (int k = 0; k < NC; ++k) { r[static_cast<std::size_t>(row - row_begin) * ncols + c0 + k] = out[k]; }  \
        }                                                                                                              \
    }                                                                                                                  \
    template <QType F>                                                                                                 \
    void Name(const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,                       \
              const CpuLimbSlice* const* columns, int ncols, ggml::I128* r, int prefetch_bytes) {                      \
        for (int c0 = 0; c0 < ncols; c0 += 4) {                                                                        \
            switch (std::min(4, ncols - c0)) {                                                                         \
            case 1: Name##_n<F, 1>(matrix, row_bytes, slices, row_begin, row_end, columns, c0, ncols, r, prefetch_bytes); break; \
            case 2: Name##_n<F, 2>(matrix, row_bytes, slices, row_begin, row_end, columns, c0, ncols, r, prefetch_bytes); break; \
            case 3: Name##_n<F, 3>(matrix, row_bytes, slices, row_begin, row_end, columns, c0, ncols, r, prefetch_bytes); break; \
            default: Name##_n<F, 4>(matrix, row_bytes, slices, row_begin, row_end, columns, c0, ncols, r, prefetch_bytes); break; \
            }                                                                                                          \
        }                                                                                                              \
    }

INFERNIX_GGML_ROW_SUMS(row_sums_avx2, "avx2", Avx2Mad)
INFERNIX_GGML_ROW_SUMS(row_sums_avxvnni, "avx2,avxvnni", AvxVnniMad)
#undef INFERNIX_GGML_ROW_SUMS

// ------------------------------------------------------------------- AVX-512 (512-bit vectors)
//
// A slice's 32 weights (code * sub, int16) are one zmm and each limb plane of a column one zmm, so
// a column's slice is two vpdpwssd (the 256-bit routes take four), and all of a call's columns
// (up to kMaxColumns, 16 accumulators of the 32 zmm registers) share each decoded slice: a call
// decodes every slice once (the 256-bit routes take columns four at a time). A unit's 16 lanes
// fold to 8 (lane i + lane i + 8: per lane at most 16 products, the 256-bit routes' bound) before
// the same batch reduction, so every block's P is the same exact integer: the same bits.
INFERNIX_TARGET("avx2,avx512f,avx512bw")
inline __m256i fold16(__m512i v) { return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1)); }

// Index tables for vpermw: broadcast sub-scale pair (2*s, 2*s+1) into (0..15, 16..31) for Q3_K/Q2_K,
// or splat sub-scale s across all 32 int16 lanes for Q4_K.
constexpr std::array<std::array<std::int16_t, 32>, 8> make_pair_perm() {
    std::array<std::array<std::int16_t, 32>, 8> t{};
    for (int s = 0; s < 8; ++s) {
        for (int i = 0; i < 16; ++i) {
            t[s][i]      = static_cast<std::int16_t>(2 * s);
            t[s][16 + i] = static_cast<std::int16_t>(2 * s + 1);
        }
    }
    return t;
}
constexpr std::array<std::array<std::int16_t, 32>, 8> make_splat_perm() {
    std::array<std::array<std::int16_t, 32>, 8> t{};
    for (int s = 0; s < 8; ++s) {
        for (int i = 0; i < 32; ++i) { t[s][i] = static_cast<std::int16_t>(s); }
    }
    return t;
}
alignas(64) constexpr auto kPairPerm  = make_pair_perm();
alignas(64) constexpr auto kSplatPerm = make_splat_perm();

INFERNIX_TARGET("avx2,avx512f")
inline std::int64_t dot16_min_avx512(__m512i mn32, const CpuLimbSlice* col) {
    const auto s64 = [&](int s) {
        long long v;
        std::memcpy(&v, col[s].sum, 8);
        return v;
    };
    const __m512i sums   = _mm512_set_epi64(s64(7), s64(6), s64(5), s64(4), s64(3), s64(2), s64(1), s64(0));
    const __m512i even_p = _mm512_mul_epi32(mn32, sums);
    const __m512i odd_p  = _mm512_mul_epi32(_mm512_srli_epi64(mn32, 32), _mm512_srli_epi64(sums, 32));
    return _mm512_reduce_add_epi64(_mm512_add_epi64(even_p, odd_p));
}

// K-quant block loop (Q4_K, Q3_K, Q2_K: 8 slices = 2 units per 256-element block). Looping by block
// in 4-block batches unpacks all block sub-scales into one vector register (vpermw per slice, zero
// scalar GPR spills), loads Q3_K's high-bit mask once per block, and fuses Q4_K/Q2_K min terms via
// vpmuldq into the batch flush while out[NC] is already live and the 4 blocks are hot in L1d.
template <QType F, int NC>
INFERNIX_TARGET("avx2,avx512f,avx512bw,avx512vl,avx512vnni")
void row_sums_avx512_kquant_n(const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,
                              const CpuLimbSlice* const* columns, int ncols, ggml::I128* r, int prefetch_bytes) {
    constexpr int kBlockBytes = static_cast<int>(ggml_block_bytes(F));
    const int blocks          = slices / 8;
    for (int row = row_begin; row < row_end; ++row) {
        const std::uint8_t* w = matrix + static_cast<std::size_t>(row) * row_bytes;
        ggml::I128 out[NC];
        for (int blk0 = 0; blk0 < blocks; blk0 += 4) {
            const int nb = std::min(4, blocks - blk0);
            __m256i batch_lo[NC][8], batch_hi[NC][8];
            std::uint16_t batch_d[4];
            std::uint16_t batch_dmin[4];
            std::int64_t batch_min[NC][4];
            prefetch_span<4 * kBlockBytes>(w + static_cast<std::size_t>(blk0) * kBlockBytes, prefetch_bytes);
            for (int bi = 0; bi < nb; ++bi) {
                const int blk         = blk0 + bi;
                const std::uint8_t* b = w + static_cast<std::size_t>(blk) * kBlockBytes;
                if constexpr (F == QType::GGML_Q4_K) {
                    batch_d[bi]    = u16(b);
                    batch_dmin[bi] = u16(b + 2);
                    const std::uint32_t w0  = u32(b + 4);
                    const std::uint32_t w1  = u32(b + 8);
                    const std::uint32_t w2  = u32(b + 12);
                    const std::uint32_t sc0 = w0 & 0x3F3F3F3FU;
                    const std::uint32_t sc1 = (w2 & 0x0F0F0F0FU) | ((w0 >> 2) & 0x30303030U);
                    const std::uint32_t mn0 = w1 & 0x3F3F3F3FU;
                    const std::uint32_t mn1 = ((w2 >> 4) & 0x0F0F0F0FU) | ((w1 >> 2) & 0x30303030U);
                    const __m128i sc8       = _mm_cvtsi64_si128(
                        static_cast<long long>(static_cast<std::uint64_t>(sc0) | (static_cast<std::uint64_t>(sc1) << 32)));
                    const __m128i mn8 = _mm_cvtsi64_si128(
                        static_cast<long long>(static_cast<std::uint64_t>(mn0) | (static_cast<std::uint64_t>(mn1) << 32)));
                    const __m512i sc_zmm = _mm512_castsi128_si512(_mm_cvtepu8_epi16(sc8));
                    const __m256i mask4  = _mm256_set1_epi8(0x0F);
#define INFERNIX_Q4K_HALF(H)                                                                                           \
    do {                                                                                                               \
        __m512i lo[NC], hi[NC];                                                                                        \
        for (int k = 0; k < NC; ++k) { lo[k] = hi[k] = _mm512_setzero_si512(); }                                       \
        for (int p = 0; p < 2; ++p) {                                                                                  \
            const __m256i q   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16 + 64 * (H) + 32 * p));      \
            const int sb0     = 4 * (H) + 2 * p;                                                                       \
            const __m512i sub0 = _mm512_permutexvar_epi16(                                                             \
                _mm512_load_si512(reinterpret_cast<const __m512i*>(kSplatPerm[sb0].data())), sc_zmm);                  \
            const __m512i sub1 = _mm512_permutexvar_epi16(                                                             \
                _mm512_load_si512(reinterpret_cast<const __m512i*>(kSplatPerm[sb0 + 1].data())), sc_zmm);              \
            const __m512i sw0 = _mm512_mullo_epi16(_mm512_cvtepi8_epi16(_mm256_and_si256(q, mask4)), sub0);            \
            const __m512i sw1 = _mm512_mullo_epi16(                                                                    \
                _mm512_cvtepi8_epi16(_mm256_and_si256(_mm256_srli_epi16(q, 4), mask4)), sub1);                         \
            const int s0 = 8 * blk + sb0;                                                                              \
            for (int k = 0; k < NC; ++k) {                                                                             \
                const CpuLimbSlice& l0 = columns[k][s0];                                                               \
                lo[k]                  = _mm512_dpwssd_epi32(lo[k], sw0, _mm512_loadu_si512(l0.lo));                   \
                hi[k]                  = _mm512_dpwssd_epi32(hi[k], sw0, _mm512_loadu_si512(l0.hi));                   \
                const CpuLimbSlice& l1 = columns[k][s0 + 1];                                                           \
                lo[k]                  = _mm512_dpwssd_epi32(lo[k], sw1, _mm512_loadu_si512(l1.lo));                   \
                hi[k]                  = _mm512_dpwssd_epi32(hi[k], sw1, _mm512_loadu_si512(l1.hi));                   \
            }                                                                                                          \
        }                                                                                                              \
        for (int k = 0; k < NC; ++k) {                                                                                 \
            batch_lo[k][2 * bi + (H)] = fold16(lo[k]);                                                                 \
            batch_hi[k][2 * bi + (H)] = fold16(hi[k]);                                                                 \
        }                                                                                                              \
    } while (false)
                    INFERNIX_Q4K_HALF(0);
                    INFERNIX_Q4K_HALF(1);
#undef INFERNIX_Q4K_HALF
                    const __m512i mn32 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(mn8, mn8));
                    for (int k = 0; k < NC; ++k) { batch_min[k][bi] = dot16_min_avx512(mn32, columns[k] + 8 * blk); }
                } else if constexpr (F == QType::GGML_Q3_K) {
                    batch_d[bi]          = u16(b + 108);
                    const __m256i hm_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
                    const __m128i lo_raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 96));
                    const __m128i lo16 =
                        _mm_and_si128(_mm_unpacklo_epi64(lo_raw, _mm_srli_epi16(lo_raw, 4)), _mm_set1_epi8(0x0F));
                    const __m128i hi_raw = _mm_set1_epi32(static_cast<int>(u32(b + 104)));
                    const __m128i hi16 =
                        _mm_slli_epi16(_mm_and_si128(_mm_srlv_epi32(hi_raw, _mm_setr_epi32(0, 2, 4, 6)),
                                                     _mm_set1_epi8(3)),
                                       4);
                    const __m512i sc_zmm = _mm512_castsi256_si512(
                        _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_or_si128(lo16, hi16)), _mm256_set1_epi16(32)));
                    const __m256i mask3 = _mm256_set1_epi8(3);
                    const __m256i mask1 = _mm256_set1_epi8(1);
                    const __m256i bias4 = _mm256_set1_epi8(4);
#define INFERNIX_Q3K_STEP(H, P)                                                                                        \
    do {                                                                                                               \
        const int s      = 8 * blk + 4 * (H) + (P);                                                                    \
        const __m256i ql = (P) == 0 ? q : _mm256_srli_epi16(q, 2 * (P));                                               \
        const __m256i qh = (P) == 0 ? hm : _mm256_srli_epi16(hm, (P));                                                 \
        const __m256i q8 = _mm256_sub_epi8(                                                                            \
            _mm256_or_si256(_mm256_and_si256(ql, mask3), _mm256_slli_epi16(_mm256_and_si256(qh, mask1), 2)), bias4);   \
        const __m512i sub = _mm512_permutexvar_epi16(                                                                  \
            _mm512_load_si512(reinterpret_cast<const __m512i*>(kPairPerm[4 * (H) + (P)].data())), sc_zmm);             \
        const __m512i sw = _mm512_mullo_epi16(_mm512_cvtepi8_epi16(q8), sub);                                          \
        for (int k = 0; k < NC; ++k) {                                                                                 \
            const CpuLimbSlice& l = columns[k][s];                                                                     \
            lo[k]                 = _mm512_dpwssd_epi32(lo[k], sw, _mm512_loadu_si512(l.lo));                          \
            hi[k]                 = _mm512_dpwssd_epi32(hi[k], sw, _mm512_loadu_si512(l.hi));                          \
        }                                                                                                              \
    } while (false)
#define INFERNIX_Q3K_HALF(H)                                                                                           \
    do {                                                                                                               \
        __m512i lo[NC], hi[NC];                                                                                        \
        for (int k = 0; k < NC; ++k) { lo[k] = hi[k] = _mm512_setzero_si512(); }                                       \
        const __m256i q  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 32 + 32 * (H)));                    \
        const __m256i hm = (H) != 0 ? _mm256_srli_epi16(hm_raw, 4) : hm_raw;                                           \
        INFERNIX_Q3K_STEP(H, 0);                                                                                       \
        INFERNIX_Q3K_STEP(H, 1);                                                                                       \
        INFERNIX_Q3K_STEP(H, 2);                                                                                       \
        INFERNIX_Q3K_STEP(H, 3);                                                                                       \
        for (int k = 0; k < NC; ++k) {                                                                                 \
            batch_lo[k][2 * bi + (H)] = fold16(lo[k]);                                                                 \
            batch_hi[k][2 * bi + (H)] = fold16(hi[k]);                                                                 \
        }                                                                                                              \
    } while (false)
                    INFERNIX_Q3K_HALF(0);
                    INFERNIX_Q3K_HALF(1);
#undef INFERNIX_Q3K_HALF
#undef INFERNIX_Q3K_STEP
                } else { // QType::GGML_Q2_K
                    batch_d[bi]          = u16(b + 80);
                    batch_dmin[bi]       = u16(b + 82);
                    const __m128i sm     = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
                    const __m128i m4     = _mm_set1_epi8(0x0F);
                    const __m512i sc_zmm = _mm512_castsi256_si512(_mm256_cvtepu8_epi16(_mm_and_si128(sm, m4)));
                    const __m128i mn_u8  = _mm_and_si128(_mm_srli_epi16(sm, 4), m4);
                    const __m256i mask3  = _mm256_set1_epi8(3);
#define INFERNIX_Q2K_STEP(H, P)                                                                                        \
    do {                                                                                                               \
        const int s       = 8 * blk + 4 * (H) + (P);                                                                   \
        const __m256i ql  = (P) == 0 ? q : _mm256_srli_epi16(q, 2 * (P));                                              \
        const __m256i q8  = _mm256_and_si256(ql, mask3);                                                               \
        const __m512i sub = _mm512_permutexvar_epi16(                                                                  \
            _mm512_load_si512(reinterpret_cast<const __m512i*>(kPairPerm[4 * (H) + (P)].data())), sc_zmm);             \
        const __m512i sw = _mm512_mullo_epi16(_mm512_cvtepi8_epi16(q8), sub);                                          \
        for (int k = 0; k < NC; ++k) {                                                                                 \
            const CpuLimbSlice& l = columns[k][s];                                                                     \
            lo[k]                 = _mm512_dpwssd_epi32(lo[k], sw, _mm512_loadu_si512(l.lo));                          \
            hi[k]                 = _mm512_dpwssd_epi32(hi[k], sw, _mm512_loadu_si512(l.hi));                          \
        }                                                                                                              \
    } while (false)
#define INFERNIX_Q2K_HALF(H)                                                                                           \
    do {                                                                                                               \
        __m512i lo[NC], hi[NC];                                                                                        \
        for (int k = 0; k < NC; ++k) { lo[k] = hi[k] = _mm512_setzero_si512(); }                                       \
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 16 + 32 * (H)));                     \
        INFERNIX_Q2K_STEP(H, 0);                                                                                       \
        INFERNIX_Q2K_STEP(H, 1);                                                                                       \
        INFERNIX_Q2K_STEP(H, 2);                                                                                       \
        INFERNIX_Q2K_STEP(H, 3);                                                                                       \
        for (int k = 0; k < NC; ++k) {                                                                                 \
            batch_lo[k][2 * bi + (H)] = fold16(lo[k]);                                                                 \
            batch_hi[k][2 * bi + (H)] = fold16(hi[k]);                                                                 \
        }                                                                                                              \
    } while (false)
                    INFERNIX_Q2K_HALF(0);
                    INFERNIX_Q2K_HALF(1);
#undef INFERNIX_Q2K_HALF
#undef INFERNIX_Q2K_STEP
                    const __m512i mn32 = _mm512_cvtepu8_epi32(mn_u8);
                    for (int k = 0; k < NC; ++k) { batch_min[k][bi] = dot16_min_avx512(mn32, columns[k] + 8 * blk); }
                }
            }
            std::int64_t d_mant[4], m_mant[4];
            int d_shift[4], m_shift[4];
            for (int bi = 0; bi < nb; ++bi) {
                std::int64_t mant;
                int shift;
                bool negative;
                ggml::f16_parts(batch_d[bi], mant, shift, negative);
                d_mant[bi]  = negative ? -mant : mant;
                d_shift[bi] = shift;
                if constexpr (kMinTerms<F>) {
                    ggml::f16_parts(batch_dmin[bi], mant, shift, negative);
                    m_mant[bi]  = negative ? mant : -mant;
                    m_shift[bi] = shift;
                }
            }
            for (int k = 0; k < NC; ++k) {
                for (int i = 2 * nb; i < 8; ++i) { batch_lo[k][i] = batch_hi[k][i] = _mm256_setzero_si256(); }
                alignas(32) std::int32_t sl[8], sh[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(sl), hsum8(batch_lo[k]));
                _mm256_store_si256(reinterpret_cast<__m256i*>(sh), hsum8(batch_hi[k]));
                for (int bi = 0; bi < nb; ++bi) {
                    const std::int64_t p = (static_cast<std::int64_t>(sh[2 * bi]) * 2048 + sl[2 * bi]) +
                                           (static_cast<std::int64_t>(sh[2 * bi + 1]) * 2048 + sl[2 * bi + 1]);
                    ggml::add_shifted(out[k], d_mant[bi] * p, d_shift[bi]);
                    if constexpr (kMinTerms<F>) {
                        ggml::add_shifted(out[k], m_mant[bi] * batch_min[k][bi], m_shift[bi]);
                    }
                }
            }
        }
        for (int k = 0; k < NC; ++k) { r[static_cast<std::size_t>(row - row_begin) * ncols + k] = out[k]; }
    }
}

template <QType F, int NC>
INFERNIX_TARGET("avx2,avx512f,avx512bw,avx512vl,avx512vnni")
void row_sums_avx512_n(const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,
                       const CpuLimbSlice* const* columns, int ncols, ggml::I128* r, int prefetch_bytes) {
    if constexpr (F == QType::GGML_Q4_K || F == QType::GGML_Q3_K || F == QType::GGML_Q2_K) {
        row_sums_avx512_kquant_n<F, NC>(matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r,
                                        prefetch_bytes);
    } else {
        constexpr int kUnit          = kUnitSlices<F>;
        constexpr int kUnitsPerBlock = block_slices(F) / kUnit;
        constexpr int kBlockBytes    = static_cast<int>(ggml_block_bytes(F));
        constexpr int kBatchBytes    = (8 / kUnitsPerBlock) * kBlockBytes;
        static_assert(8 % kUnitsPerBlock == 0, "a batch holds whole blocks");
        static_assert(!kMinTerms<F>, "min-term formats use row_sums_avx512_kquant_n");
        const int units = slices / kUnit;
        for (int row = row_begin; row < row_end; ++row) {
            const std::uint8_t* w = matrix + static_cast<std::size_t>(row) * row_bytes;
            ggml::I128 out[NC];
            __m256i batch_lo[NC][8], batch_hi[NC][8];
            std::uint16_t batch_d[8];
            int n = 0;
            prefetch_span<kBatchBytes>(w, prefetch_bytes);
            for (int u = 0; u < units; ++u) {
                __m512i lo[NC], hi[NC];
                for (int k = 0; k < NC; ++k) { lo[k] = hi[k] = _mm512_setzero_si512(); }
                std::uint16_t d = 0;
                for (int j = 0; j < kUnit; ++j) {
                    const int s      = u * kUnit + j;
                    const Decoded dw = decode<F>(w, s);
                    __m512i sw       = _mm512_cvtepi8_epi16(dw.q);
                    if constexpr (!kUnitSub<F>) {
                        __m512i sub;
                        if constexpr (kHalfSubs<F>) { // elements 0-15 and 16-31 have their own sub-scales
                            sub = _mm512_inserti64x4(
                                _mm512_castsi256_si512(_mm256_set1_epi16(static_cast<short>(dw.sub0))),
                                _mm256_set1_epi16(static_cast<short>(dw.sub1)), 1);
                        } else {
                            sub = _mm512_set1_epi16(static_cast<short>(dw.sub0));
                        }
                        sw = _mm512_mullo_epi16(sw, sub);
                    }
                    d = dw.d;
                    for (int k = 0; k < NC; ++k) {
                        const CpuLimbSlice& l = columns[k][s];
                        lo[k] = _mm512_dpwssd_epi32(lo[k], sw, _mm512_loadu_si512(l.lo));
                        hi[k] = _mm512_dpwssd_epi32(hi[k], sw, _mm512_loadu_si512(l.hi));
                    }
                }
                for (int k = 0; k < NC; ++k) {
                    batch_lo[k][n] = fold16(lo[k]);
                    batch_hi[k][n] = fold16(hi[k]);
                }
                batch_d[n++] = d;
                if (n == 8 || u + 1 == units) {
                    for (int k = 0; k < NC; ++k) {
                        for (int b = n; b < 8; ++b) { batch_lo[k][b] = batch_hi[k][b] = _mm256_setzero_si256(); }
                        alignas(32) std::int32_t sl[8], sh[8];
                        _mm256_store_si256(reinterpret_cast<__m256i*>(sl), hsum8(batch_lo[k]));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(sh), hsum8(batch_hi[k]));
                        for (int b = 0; b < n; b += kUnitsPerBlock) {
                            std::int64_t p = 0;
                            for (int i = 0; i < kUnitsPerBlock; ++i) { p += static_cast<std::int64_t>(sh[b + i]) * 2048 + sl[b + i]; }
                            std::int64_t mant;
                            int shift;
                            bool negative;
                            ggml::f16_parts(batch_d[b], mant, shift, negative);
                            ggml::add_shifted(out[k], (negative ? -mant : mant) * p, shift);
                        }
                    }
                    n = 0;
                    if (u + 1 < units) {
                        prefetch_span<kBatchBytes>(
                            w + static_cast<std::size_t>((u + 1) / kUnitsPerBlock) * kBlockBytes, prefetch_bytes);
                    }
                }
            }
            for (int k = 0; k < NC; ++k) { r[static_cast<std::size_t>(row - row_begin) * ncols + k] = out[k]; }
        }
    }
}

template <QType F>
void row_sums_avx512(const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,
                     const CpuLimbSlice* const* columns, int ncols, ggml::I128* r, int prefetch_bytes) {
    static_assert(kMaxColumns == 8, "one pass serves up to eight columns");
    switch (ncols) {
#    define INFERNIX_GGML_NC(n)                                                                                        \
    case n:                                                                                                            \
        row_sums_avx512_n<F, n>(matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r, prefetch_bytes);     \
        return;
        INFERNIX_GGML_NC(1)
        INFERNIX_GGML_NC(2)
        INFERNIX_GGML_NC(3)
        INFERNIX_GGML_NC(4)
        INFERNIX_GGML_NC(5)
        INFERNIX_GGML_NC(6)
        INFERNIX_GGML_NC(7)
    default:
        row_sums_avx512_n<F, 8>(matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r, prefetch_bytes);
        return;
#    undef INFERNIX_GGML_NC
    }
}

#endif // INFERNIX_GGML_X86

template <QType F>
void row_sums_format(CpuIsa isa, const std::uint8_t* matrix, int row_bytes, int slices, int row_begin, int row_end,
                     const CpuLimbSlice* const* columns, int ncols, ggml::I128* r, int prefetch_bytes) {
    switch (isa) {
#if defined(INFERNIX_GGML_X86)
    case CpuIsa::kAvx2: row_sums_avx2<F>(matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r, prefetch_bytes); return;
    case CpuIsa::kAvxVnni: row_sums_avxvnni<F>(matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r, prefetch_bytes); return;
    case CpuIsa::kAvx512Vnni:
        row_sums_avx512<F>(matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r, prefetch_bytes);
        return;
#endif
    default:
        (void)prefetch_bytes;
        row_sums_scalar<F>(matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r);
        return;
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("offloaded_moe ggml: ") + message); }
}

} // namespace

bool ggml_cpu_supported(const GgmlExpertFormat& format, const Geometry& geometry) noexcept {
    const bool default_geometry = geometry.hidden == kDefaultGeometry.hidden &&
                                  geometry.intermediate == kDefaultGeometry.intermediate &&
                                  geometry.swiglu_limit == kDefaultGeometry.swiglu_limit;
    if (format.gate_up == QType::FP8_E4M3FN_B128) { // fp8_expert.cpp
        return default_geometry && format.down == QType::FP8_E4M3FN_B128 && format.gate_row_bytes == kHidden &&
               format.down_row_bytes == kIntermediate;
    }
    bool pair = false;
    if (default_geometry) {
        pair = (format.gate_up == QType::GGML_IQ2_S || format.gate_up == QType::GGML_IQ3_XXS ||
                format.gate_up == QType::GGML_IQ3_S || format.gate_up == QType::GGML_IQ4_XS) &&
               (format.down == QType::GGML_IQ4_NL || format.down == QType::GGML_Q2_0);
    } else if (registered_geometry(geometry.hidden, geometry.intermediate, geometry.swiglu_limit) != nullptr) {
        // The GPU's pairs at GLM-5.3-Flash's geometry.
        pair = (format.gate_up == QType::GGML_Q4_K && format.down == QType::GGML_Q3_K) ||
               (format.gate_up == QType::GGML_Q3_K && (format.down == QType::GGML_Q3_K || format.down == QType::GGML_Q2_K)) ||
               (format.gate_up == QType::GGML_Q2_K && format.down == QType::GGML_Q2_K) ||
               (format.gate_up == QType::GGML_Q8_0 && format.down == QType::GGML_Q8_0);
    }
    const auto hidden = static_cast<std::uint32_t>(geometry.hidden), inter = static_cast<std::uint32_t>(geometry.intermediate);
    return pair && format.gate_row_bytes == hidden / ggml_block_elems(format.gate_up) * ggml_block_bytes(format.gate_up) &&
           format.down_row_bytes == inter / ggml_block_elems(format.down) * ggml_block_bytes(format.down);
}

void ggml_encode_slices(const std::uint16_t* v, int emax, int slice_begin, int slice_end, CpuLimbSlice* out) {
    for (int s = slice_begin; s < slice_end; ++s) {
        CpuLimbSlice& l = out[s];
        if (emax == canon::kA16NonFinite) {
            std::memset(&l, 0, sizeof(l));
            continue;
        }
        const std::uint16_t* vs = v + static_cast<std::size_t>(s) * 32;
        std::int32_t sum0 = 0, sum1 = 0;
        for (int k = 0; k < 16; ++k) {
            const std::int32_t x = canon::a16_value(vs[k], emax);
            l.lo[k]              = static_cast<std::int16_t>(x & 2047);
            l.hi[k]              = static_cast<std::int16_t>(x >> 11);
            sum0 += x;
        }
        for (int k = 16; k < 32; ++k) {
            const std::int32_t x = canon::a16_value(vs[k], emax);
            l.lo[k]              = static_cast<std::int16_t>(x & 2047);
            l.hi[k]              = static_cast<std::int16_t>(x >> 11);
            sum1 += x;
        }
        l.sum[0] = sum0;
        l.sum[1] = sum1;
    }
}

int ggml_encode_column(const std::uint16_t* v, int n, CpuLimbSlice* out) {
    require(n % 32 == 0, "a column is whole 32-element slices");
    const int emax = canon::a16_column_exponent(v, n);
    ggml_encode_slices(v, emax, 0, n / 32, out);
    return emax;
}

void ggml_row_sums(CpuIsa isa, QType format, const std::uint8_t* matrix, int row_bytes, int slices, int row_begin,
                   int row_end, const CpuLimbSlice* const* columns, int ncols, ggml::I128* r, int prefetch_bytes) {
    require(cpu_isa_supported(isa), "unsupported CPU ISA");
#define INFERNIX_GGML_FORMAT(Q)                                                                                        \
    case Q:                                                                                                            \
        require(slices % block_slices(Q) == 0, "K is not whole blocks");                                               \
        row_sums_format<Q>(isa, matrix, row_bytes, slices, row_begin, row_end, columns, ncols, r, prefetch_bytes);     \
        return;
    switch (format) {
        INFERNIX_GGML_FORMAT(QType::GGML_IQ2_S)
        INFERNIX_GGML_FORMAT(QType::GGML_IQ3_XXS)
        INFERNIX_GGML_FORMAT(QType::GGML_IQ3_S)
        INFERNIX_GGML_FORMAT(QType::GGML_IQ4_XS)
        INFERNIX_GGML_FORMAT(QType::GGML_IQ4_NL)
        INFERNIX_GGML_FORMAT(QType::GGML_Q2_0)
        INFERNIX_GGML_FORMAT(QType::GGML_Q4_K)
        INFERNIX_GGML_FORMAT(QType::GGML_Q3_K)
        INFERNIX_GGML_FORMAT(QType::GGML_Q2_K)
        INFERNIX_GGML_FORMAT(QType::GGML_Q8_0)
    default:
        throw std::invalid_argument("offloaded_moe ggml: not an expert format of the CPU route");
    }
#undef INFERNIX_GGML_FORMAT
}

void ggml_gate_up(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format,
                  const CpuLimbSlice* const* x, const int* x_emax, int ncols, int i_begin, int i_end,
                  std::uint16_t* const* h, const Geometry& geometry, int prefetch_bytes) {
    if (format.gate_up == QType::FP8_E4M3FN_B128) {
        fp8_gate_up(isa, record, x, x_emax, ncols, i_begin, i_end, h);
        return;
    }
    constexpr int kUnit = 16;
    ggml::I128 g[kUnit * kMaxColumns], u[kUnit * kMaxColumns];
    const int row_bytes = static_cast<int>(format.gate_row_bytes);
    const std::uint8_t* up = record + static_cast<std::size_t>(geometry.intermediate) * row_bytes;
    const float limit      = geometry.swiglu_limit;
    for (int i0 = i_begin; i0 < i_end; i0 += kUnit) {
        const int i1    = std::min(i_end, i0 + kUnit);
        const int count = i1 - i0;
        ggml_row_sums(isa, format.gate_up, record, row_bytes, geometry.hidden / 32, i0, i1, x, ncols, g, prefetch_bytes);
        ggml_row_sums(isa, format.gate_up, up, row_bytes, geometry.hidden / 32, i0, i1, x, ncols, u, prefetch_bytes);
        for (int c = 0; c < ncols; ++c) {
            std::uint16_t gv[kUnit], uv[kUnit];
            for (int i = 0; i < count; ++i) {
                const std::size_t at = static_cast<std::size_t>(i) * ncols + c;
                gv[i]                = ggml::output_bf16(g[at], x_emax[c], format.gate_up);
                uv[i]                = ggml::output_bf16(u[at], x_emax[c], format.gate_up);
            }
            if (limit > 0.0F) {
                swiglu_bf16_clamped_n(isa, gv, uv, count, &h[c][i0], limit);
            } else {
                swiglu_bf16_n(isa, gv, uv, count, &h[c][i0]);
            }
        }
    }
}

void ggml_down(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format, const CpuLimbSlice* const* h,
               const int* h_emax, int ncols, int row_begin, int row_end, std::uint16_t* const* y,
               const Geometry& geometry, int prefetch_bytes) {
    if (format.down == QType::FP8_E4M3FN_B128) {
        fp8_down(isa, record, h, h_emax, ncols, row_begin, row_end, y);
        return;
    }
    constexpr int kRows = 32;
    ggml::I128 r[kRows * kMaxColumns];
    const std::uint8_t* down = record + 2 * static_cast<std::size_t>(geometry.intermediate) * format.gate_row_bytes;
    for (int r0 = row_begin; r0 < row_end; r0 += kRows) {
        const int r1 = std::min(row_end, r0 + kRows);
        ggml_row_sums(isa, format.down, down, static_cast<int>(format.down_row_bytes), geometry.intermediate / 32, r0, r1,
                      h, ncols, r, prefetch_bytes);
        for (int row = r0; row < r1; ++row) {
            for (int c = 0; c < ncols; ++c) {
                y[c][row] = ggml::output_bf16(r[static_cast<std::size_t>(row - r0) * ncols + c], h_emax[c], format.down);
            }
        }
    }
}

void ggml_expert_forward(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format, int ncols,
                         const std::uint16_t* const* x, std::uint16_t* const* y, const Geometry& geometry,
                         int prefetch_bytes) {
    require(ncols >= 1 && ncols <= kMaxColumns && ggml_cpu_supported(format, geometry), "unsupported expert or width");
    const int hidden = geometry.hidden, inter = geometry.intermediate;
    static thread_local std::vector<CpuLimbSlice> xs, hs;
    static thread_local std::vector<std::uint16_t> hv;
    xs.resize(static_cast<std::size_t>(kMaxColumns) * (hidden / 32));
    hs.resize(static_cast<std::size_t>(kMaxColumns) * (inter / 32));
    hv.resize(static_cast<std::size_t>(kMaxColumns) * inter);
    int x_emax[kMaxColumns], h_emax[kMaxColumns];
    const CpuLimbSlice* xp[kMaxColumns];
    const CpuLimbSlice* hp[kMaxColumns];
    std::uint16_t* hvp[kMaxColumns];
    for (int c = 0; c < ncols; ++c) {
        CpuLimbSlice* xc = &xs[static_cast<std::size_t>(c) * (hidden / 32)];
        x_emax[c]        = ggml_encode_column(x[c], hidden, xc);
        xp[c]            = xc;
        hvp[c]           = &hv[static_cast<std::size_t>(c) * inter];
    }
    ggml_gate_up(isa, record, format, xp, x_emax, ncols, 0, inter, hvp, geometry, prefetch_bytes);
    for (int c = 0; c < ncols; ++c) {
        CpuLimbSlice* hc = &hs[static_cast<std::size_t>(c) * (inter / 32)];
        h_emax[c]        = ggml_encode_column(hvp[c], inter, hc);
        hp[c]            = hc;
    }
    ggml_down(isa, record, format, hp, h_emax, ncols, 0, hidden, y, geometry, prefetch_bytes);
}

} // namespace infernix::ops::offloaded_moe
