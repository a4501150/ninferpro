#pragma once

// CPU route of offloaded_sparse_moe for GGUF (ggml) expert banks (docs/maintainer/
// qwen3_8-flash-next-design.md §17.3, §6.3): one routed expert computed in place from its host record
// (gate rows, up rows, down rows, each verbatim GGUF blocks) with the exact arithmetic of
// ops/ggml/ggml_exact.h. Every output is the exact int128 sum rounded once, so every ISA variant
// returns the bits of the GPU kernels.
//
// A column's A16 integers X (|X| < 2^21) are stored per 32-element slice as two signed 16-bit
// planes, X = hi * 2^11 + lo with lo in [0, 2047] and hi in [-1024, 1023]. A weight slice's codes
// times its sub-scales fit 16 bits (|code * sub| <= 4064), so 16-bit multiply-adds (vpmaddwd,
// vpdpwssd) give the exact sums sum sub * code * X = 2^11 sum w * hi + sum w * lo.
//
// The expert formats are IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS (gate/up) and IQ4_NL and Q2_0 (down) at
// the default geometry, and GLM-5.3-Flash's K-quants at its own (Q4_K, Q3_K, Q2_K gate/up; Q3_K,
// Q2_K down). The min terms of Q4_K and Q2_K come from each column's 16-element X sums.

#include "core/weight.h"
#include "ops/ggml/ggml_exact.h"
#include "ops/offloaded_sparse_moe/expert_layout.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <cstdint>

namespace infernix::ops::offloaded_moe {

// A ggml bank's record geometry (MoeGgmlBank's formats and row sizes, host side).
struct GgmlExpertFormat {
    QType gate_up                = QType::NVFP4_MUL; // NVFP4_MUL: not a ggml bank
    QType down                   = QType::NVFP4_MUL;
    std::uint32_t gate_row_bytes = 0;
    std::uint32_t down_row_bytes = 0;

    [[nodiscard]] bool valid() const noexcept { return gate_up != QType::NVFP4_MUL; }
};

// One encoded 32-element slice of a column.
struct CpuLimbSlice {
    alignas(32) std::int16_t lo[32]; // X & 2047
    std::int16_t hi[32];             // X >> 11
    std::int32_t sum[2];             // sum of X over elements 0-15, 16-31
};

inline constexpr int kGgmlXSlices = kHidden / 32;       // 80
inline constexpr int kGgmlHSlices = kIntermediate / 32; // 20

// Whether this CPU route computes a format pair (the GPU's launch_pass_ggml pairs) at `geometry`.
[[nodiscard]] bool ggml_cpu_supported(const GgmlExpertFormat& format,
                                      const Geometry& geometry = kDefaultGeometry) noexcept;

// Encodes BF16 v[0..n) (n a multiple of 32) under its column exponent, which it returns
// (canon::kA16NonFinite for a non-finite column: its X are zero and its outputs NaN).
int ggml_encode_column(const std::uint16_t* v, int n, CpuLimbSlice* out);

// Encodes 32-element slices [slice_begin, slice_end) of a column whose exponent is already known.
void ggml_encode_slices(const std::uint16_t* v, int emax, int slice_begin, int slice_end, CpuLimbSlice* out);

// Exact R of rows [row_begin, row_end) of a matrix of `format` rows (row_bytes apart, `slices`
// 32-element slices each) against `ncols` encoded columns: r[(row - row_begin) * ncols + c].
void ggml_row_sums(CpuIsa isa, QType format, const std::uint8_t* matrix, int row_bytes, int slices, int row_begin,
                   int row_end, const CpuLimbSlice* const* columns, int ncols, ggml::I128* r,
                   int prefetch_bytes = kDefaultPrefetchBytes);

// Phase A for intermediates [i_begin, i_end): gate and up rows, SwiGLU; writes h[col][i] in BF16.
// (SwiGLU clamped at the geometry's limit.)
void ggml_gate_up(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format,
                  const CpuLimbSlice* const* x, const int* x_emax, int ncols, int i_begin, int i_end,
                  std::uint16_t* const* h, const Geometry& geometry = kDefaultGeometry,
                  int prefetch_bytes = kDefaultPrefetchBytes);

// Phase B for down rows [row_begin, row_end): writes y[col][row] in BF16.
void ggml_down(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format, const CpuLimbSlice* const* h,
               const int* h_emax, int ncols, int row_begin, int row_end, std::uint16_t* const* y,
               const Geometry& geometry = kDefaultGeometry, int prefetch_bytes = kDefaultPrefetchBytes);

// Whole expert on one thread: y[col][0..hidden) from BF16 x[col][0..hidden), ncols <= kMaxColumns.
void ggml_expert_forward(CpuIsa isa, const std::uint8_t* record, const GgmlExpertFormat& format, int ncols,
                         const std::uint16_t* const* x, std::uint16_t* const* y,
                         const Geometry& geometry = kDefaultGeometry, int prefetch_bytes = kDefaultPrefetchBytes);

} // namespace infernix::ops::offloaded_moe
