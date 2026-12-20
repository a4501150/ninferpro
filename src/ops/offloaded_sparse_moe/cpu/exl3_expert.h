#pragma once

// CPU narrow route of offloaded_sparse_moe for EXL3 trellis ("mul1") expert banks: one routed
// expert computed in place from its host record (gate, up, down dense EXL3 payloads, 256-byte
// aligned, records padded to 4 KiB; core/exl3_format.h).
//
// Arithmetic contract (FP64-oracle qualified against exl3_expert.cu narrow route):
//   1. Input Hadamard: xh[128*b + i] = H_128(x[128*b..] * fp16(suh[128*b..])) in canonical FP32.
//   2. Tile accumulation: for each 16x16 trellis tile, weights decoded by the exact mul1 FP16 FMA
//      codebook; 4 K-lane accumulators (tid = 0..3 -> k in {2*tid, 2*tid+1, 2*tid+8, 2*tid+9})
//      accumulated across tk = 0..K/16-1 with single-rounding FMA (fma_rn), then reduced as
//      ((acc[0] + acc[1]) + (acc[2] + acc[3])) with add_rn.
//   3. Output Hadamard + scale: canonical H_128, multiply by fp16(svh), round to BF16.
//   4. SwiGLU: canon::swiglu_bf16 / canon::swiglu_bf16_clamped on BF16 gate and up outputs.
//
// Every CPU ISA (scalar, AVX2, AVX-512 VNNI) and the GPU narrow route produce identical BF16 bits.

#include "core/exl3_format.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"
#include "ops/offloaded_sparse_moe/expert_layout.h"

#include <cstdint>

namespace infernix::ops::offloaded_moe {

// Whether this CPU route computes `format` at `geometry`.
[[nodiscard]] bool exl3_cpu_supported(const ExpertFormat& format,
                                      const Geometry& geometry = kDefaultGeometry) noexcept;

// Exact mul1 codebook value of a 16-bit trellis window (identical to GPU decode_mul1_x2).
[[nodiscard]] float exl3_mul1_decode_host(std::uint16_t window) noexcept;

// Computes 128-element blocks [block_begin, block_end) of xh = H_128(x_bf16 * fp16(suh_f16)).
void exl3_input_hadamard(CpuIsa isa, const std::uint16_t* x_bf16, const std::uint16_t* suh_f16,
                         int block_begin, int block_end, float* xh_out);

// Computes 128-element blocks [block_begin, block_end) of SwiGLU(gate, up) fused with down's
// input Hadamard: h = swiglu[_clamped](gate, up); xh_down = H_128(h * fp16(down_suh_f16)).
void exl3_swiglu_down_xh(CpuIsa isa, const std::uint16_t* gate_bf16, const std::uint16_t* up_bf16,
                         const std::uint16_t* down_suh_f16, int block_begin, int block_end,
                         float swiglu_limit, float* xh_down_out);

// Computes 128-row output blocks [nb_begin, nb_end) of one EXL3 dense matrix payload [n, k]
// against `ncols` (1..kMaxColumns) pre-transformed FP32 xh columns; writes BF16 outputs to
// out_bf16[c][128*nb .. 128*nb + 127].
void exl3_matrix_blocks(CpuIsa isa, QType format, const std::uint8_t* matrix_payload, int n, int k,
                        const float* const* xh, int ncols, int nb_begin, int nb_end,
                        std::uint16_t* const* out_bf16, int prefetch_bytes = kDefaultPrefetchBytes);

// Whole expert on one thread: y[col][0..hidden) from BF16 x[col][0..hidden), ncols <= kMaxColumns.
void exl3_expert_forward(CpuIsa isa, const std::uint8_t* record, const ExpertFormat& format,
                         int ncols, const std::uint16_t* const* x, std::uint16_t* const* y,
                         const Geometry& geometry = kDefaultGeometry,
                         int prefetch_bytes       = kDefaultPrefetchBytes);

} // namespace infernix::ops::offloaded_moe
