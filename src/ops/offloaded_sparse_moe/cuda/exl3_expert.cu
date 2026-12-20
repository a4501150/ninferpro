// EXL3 trellis ("mul1") CUDA backend for offloaded_sparse_moe (ExpertBankKind::kExl3).
//
// Both narrow (T <= 8, decode) and wide (T > 8, prefill) routes use SM120a FP16 Tensor Core MMA
// (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) over unified FP16 Hadamard activations,
// matching `exl3_linear.cu` (`exl3_gemm_narrow_kernel` / `exl3_gemm_wide_kernel`).
//
// Narrow route (expert entry count <= 8):
//   - Unified FP16 input Hadamard H_128(x * fp16(suh)) -> __half xh_buf.
//   - 4-stage cp.async.cg trellis weight pipeline + dq_mma_a<BitsX2> + mma_f16 (covers all 1..8
//     columns per expert in a single MMA instruction with 4 warps, BM = 128).
//   - Fixed deterministic Split-K (`kNarrowSplitK`) independent of batch size (1..8) and pass size
//     so outputs are bit-exact across batch size, VRAM/RAM/SSD placement, staging, fork_stream,
//     and CUDA Graph replay.
//   - Output Hadamard H_128 + fp16(svh) + canon::f32_to_bf16_rn + canon::swiglu_bf16[_clamped].
//
// Wide route (expert entry count > 8, prefill chunks):
//   - SM120a FP16 Tensor Core grouped GEMM, BM = 128 (8 warps, 1 N-tile/warp), BN = 64 (adaptive
//     1/2/4/8 MMA token-groups per tile), BK = 16, 3-stage cp.async pipeline, kXStride = 24.

#include "ops/offloaded_sparse_moe/cuda/backend.h"

#include "core/exl3_format.h"
#include "core/pdl.cuh"
#include "ops/common/canonical_math.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/exl3/exl3_common.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops::offloaded_moe::backend {
namespace {

namespace moe = offloaded_moe;

// Fixed deterministic Split-K factor for pure narrow calls (T <= 8): chosen independently of T
// and pass size so T=1..8 and all VRAM/RAM/staging placements sum K-tiles identically.
// At 1x1 (6 experts): Gate+Up launches 36*8*6 = 1728 CTAs (9.2 CTAs/SM on 188-SM Blackwell),
// keeping even 1-expert staged passes above a full wave.
constexpr int kNarrowSplitK = 8;

__device__ __forceinline__ void exl3_load_bf16x4(const std::uint16_t* ptr, float& v0, float& v1,
                                                 float& v2, float& v3) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    v0              = canon::bf16_to_f32(static_cast<std::uint16_t>(raw.x & 0xFFFFU));
    v1              = canon::bf16_to_f32(static_cast<std::uint16_t>(raw.x >> 16));
    v2              = canon::bf16_to_f32(static_cast<std::uint16_t>(raw.y & 0xFFFFU));
    v3              = canon::bf16_to_f32(static_cast<std::uint16_t>(raw.y >> 16));
}

__device__ __forceinline__ void exl3_load_f16x4(const __half* ptr, float& v0, float& v1, float& v2,
                                                float& v3) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    v0              = lo.x;
    v1              = lo.y;
    v2              = hi.x;
    v3              = hi.y;
}

__device__ __forceinline__ void exl3_store_bf16x4(float v0, float v1, float v2, float v3,
                                                  std::uint16_t* dst) {
    const std::uint32_t lo = static_cast<std::uint32_t>(canon::f32_to_bf16_rn(v0)) |
                             (static_cast<std::uint32_t>(canon::f32_to_bf16_rn(v1)) << 16);
    const std::uint32_t hi = static_cast<std::uint32_t>(canon::f32_to_bf16_rn(v2)) |
                             (static_cast<std::uint32_t>(canon::f32_to_bf16_rn(v3)) << 16);
    *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
}

__device__ __forceinline__ void exl3_store_f16x4(float v0, float v1, float v2, float v3,
                                                 __half* dst) {
    const __half2 lo = __floats2half2_rn(v0, v1);
    const __half2 hi = __floats2half2_rn(v2, v3);
    uint2 out;
    out.x                          = *reinterpret_cast<const unsigned*>(&lo);
    out.y                          = *reinterpret_cast<const unsigned*>(&hi);
    *reinterpret_cast<uint2*>(dst) = out;
}

__device__ __forceinline__ void exl3_canon_warp_hadamard_128(float& v0, float& v1, float& v2,
                                                             float& v3, int lane) {
    const float s0 = __fadd_rn(v0, v1);
    const float d0 = __fadd_rn(v0, -v1);
    const float s1 = __fadd_rn(v2, v3);
    const float d1 = __fadd_rn(v2, -v3);
    float h0       = __fadd_rn(s0, s1);
    float h1       = __fadd_rn(d0, d1);
    float h2       = __fadd_rn(s0, -s1);
    float h3       = __fadd_rn(d0, -d1);
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const float p0 = __shfl_xor_sync(0xFFFFFFFFU, h0, stride);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFU, h1, stride);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFU, h2, stride);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFU, h3, stride);
        const bool hi  = (lane & stride) != 0;
        h0             = hi ? __fadd_rn(p0, -h0) : __fadd_rn(h0, p0);
        h1             = hi ? __fadd_rn(p1, -h1) : __fadd_rn(h1, p1);
        h2             = hi ? __fadd_rn(p2, -h2) : __fadd_rn(h2, p2);
        h3             = hi ? __fadd_rn(p3, -h3) : __fadd_rn(h3, p3);
    }
    v0 = __fmul_rn(h0, infernix::ops::exl3::kInvSqrt128);
    v1 = __fmul_rn(h1, infernix::ops::exl3::kInvSqrt128);
    v2 = __fmul_rn(h2, infernix::ops::exl3::kInvSqrt128);
    v3 = __fmul_rn(h3, infernix::ops::exl3::kInvSqrt128);
}

// ------------------------------------------------------------------ narrow-only (T <= 8) kernels

// Computes FP16 xh_gate (plane 0) and xh_up (plane 1) for all active narrow jobs in [base, base+jobs).
// Grid: (ceil(2 * (H/128) / 4), jobs), block: 128 (4 warps, 1 warp per 128-element block).
__global__ void __launch_bounds__(128) exl3_narrow_xh_gate_up_kernel(
    const std::uint16_t* __restrict__ x, MoeDispatch dispatch, MoeExpertSource source, int top_k,
    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
    int base, PassPhase phase, int H, int xh_stride, int entries, std::uint64_t up_offset,
    std::uint64_t gate_suh_offset, std::uint16_t* __restrict__ xh_buf) {
    const int job = base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count) { return; }
    if (flags != nullptr && flags[job] != 0) { return; }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= 0 || count > moe::kMaxColumns) { return; }
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) { return; }

    const int h_blocks = H >> 7;
    const int warp_id  = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int global_b = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (global_b >= 2 * h_blocks) { return; }

    const bool is_up = global_b >= h_blocks;
    const int blk    = is_up ? (global_b - h_blocks) : global_b;
    const int elem   = (blk << 7) + (lane << 2);

    const auto* suh = reinterpret_cast<const __half*>(
        record + (is_up ? up_offset : 0ULL) + gate_suh_offset);
    float s0, s1, s2, s3;
    exl3_load_f16x4(suh + elem, s0, s1, s2, s3);

    __half* plane = reinterpret_cast<__half*>(xh_buf) +
                    (is_up ? static_cast<std::size_t>(entries) * xh_stride : 0ULL);
    for (int c = 0; c < count; ++c) {
        const int entry = first + c;
        const int tok   = dispatch.entries[entry] / top_k;
        float v0, v1, v2, v3;
        exl3_load_bf16x4(x + static_cast<std::size_t>(tok) * H + elem, v0, v1, v2, v3);
        v0 = __fmul_rn(v0, s0);
        v1 = __fmul_rn(v1, s1);
        v2 = __fmul_rn(v2, s2);
        v3 = __fmul_rn(v3, s3);
        exl3_canon_warp_hadamard_128(v0, v1, v2, v3, lane);
        exl3_store_f16x4(v0, v1, v2, v3, plane + static_cast<std::size_t>(entry) * xh_stride + elem);
    }
    pdl::trigger_dependents();
}

// Core SM120a FP16 Tensor Core narrow EXL3 block body: 128 output rows (nb), 1..8 entries in one
// mma.sync.aligned.m16n8k16 instruction, 4-stage cp.async.cg pipeline, covering K-slice [tk_start, tk_end).
// When WaitPdl is true, issues the 3 immutable weight prologue stages before waiting on the
// preceding xh producer via pdl::enter_streaming(), overlapping weight DRAM loads with Hadamard.
template <int BitsX2, bool WaitPdl = false>
__device__ __forceinline__ void exl3_narrow_mma_loop(
    const std::uint32_t* __restrict__ w_base, std::size_t tile_row_stride, int tk_start, int iters,
    const __half* __restrict__ xh_first, std::size_t xh_entry_stride, int count, int tid,
    int warp_id, int lane, std::uint32_t (&smem_w)[4][8 * 4 * BitsX2],
    float (&smem_epi)[8][128]) {
    constexpr int kTileWords32  = 4 * BitsX2;
    constexpr int kBlockWords32 = 8 * kTileWords32;
    constexpr int kVec4Count    = kBlockWords32 / 4; // 40, 48, 80, or 96 (always <= 128)
    constexpr int kStages       = 4;

    const std::uint32_t* w_slice = w_base + static_cast<std::size_t>(tk_start) * tile_row_stride;

#pragma unroll
    for (int p = 0; p < kStages - 1; ++p) {
        if (p < iters && tid < kVec4Count) {
            cp_async<16, Cache::cg>(&smem_w[p][tid * 4],
                                    w_slice + static_cast<std::size_t>(p) * tile_row_stride +
                                        tid * 4);
        }
        cp_commit();
    }

    if constexpr (WaitPdl) { pdl::enter_streaming(); }

    const infernix::ops::exl3::DqLaneMeta<BitsX2> meta(lane);
    const int b_tok = lane >> 2;
    const int b_k   = (lane & 3) * 2;

    float c00 = 0.0F, c01 = 0.0F, c02 = 0.0F, c03 = 0.0F;
    float c10 = 0.0F, c11 = 0.0F, c12 = 0.0F, c13 = 0.0F;

    for (int i = 0; i < iters; ++i) {
        cp_wait<kStages - 2>();
        __syncthreads();

        const int next_i = i + (kStages - 1);
        if (next_i < iters && tid < kVec4Count) {
            const int dst_stage = next_i & (kStages - 1);
            cp_async<16, Cache::cg>(&smem_w[dst_stage][tid * 4],
                                    w_slice + static_cast<std::size_t>(next_i) * tile_row_stride +
                                        tid * 4);
        }
        cp_commit();

        const int tk = tk_start + i;
        unsigned b0 = 0U, b1 = 0U;
        if (b_tok < count) {
            const __half* xp =
                xh_first + static_cast<std::size_t>(b_tok) * xh_entry_stride + (tk << 4);
            b0 = *reinterpret_cast<const unsigned*>(xp + b_k);
            b1 = *reinterpret_cast<const unsigned*>(xp + b_k + 8);
        }

        const int stage        = i & (kStages - 1);
        const std::uint32_t* w = &smem_w[stage][(warp_id * 2) * kTileWords32];

        unsigned a0, a1, a2, a3;
        infernix::ops::exl3::dq_mma_a<BitsX2>(w, meta, a0, a1, a2, a3);
        mma_f16(c00, c01, c02, c03, a0, a1, a2, a3, b0, b1);

        infernix::ops::exl3::dq_mma_a<BitsX2>(w + kTileWords32, meta, a0, a1, a2, a3);
        mma_f16(c10, c11, c12, c13, a0, a1, a2, a3, b0, b1);
    }

    cp_wait<0>();
    __syncthreads();

    const int g_row = lane >> 2;
    const int c_col = (lane & 3) * 2;
    const int r0    = warp_id * 32 + g_row;
    const int r1    = r0 + 16;
    if (c_col < count) {
        smem_epi[c_col][r0]     = c00;
        smem_epi[c_col][r0 + 8] = c02;
        smem_epi[c_col][r1]     = c10;
        smem_epi[c_col][r1 + 8] = c12;
    }
    if (c_col + 1 < count) {
        smem_epi[c_col + 1][r0]     = c01;
        smem_epi[c_col + 1][r0 + 8] = c03;
        smem_epi[c_col + 1][r1]     = c11;
        smem_epi[c_col + 1][r1 + 8] = c13;
    }
    __syncthreads();
}

// Narrow-only Gate+Up fused grid: grid = (2 * (I/128), split_k, jobs), 128 threads/CTA.
template <int BitsX2, bool kSplitK>
__global__ void __launch_bounds__(128) exl3_narrow_gate_up_kernel(
    MoeDispatch dispatch, MoeExpertSource source,
    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
    int base, PassPhase phase, int H, int I, int xh_stride, int entries, int split_k,
    int partials_stride, std::uint64_t up_offset, std::uint64_t gate_svh_offset,
    const std::uint16_t* __restrict__ xh_buf, std::uint16_t* __restrict__ exl3_gu,
    float* __restrict__ partials) {
    constexpr int kTileWords32  = 4 * BitsX2;
    constexpr int kBlockWords32 = 8 * kTileWords32;
    __shared__ union {
        std::uint32_t w[4][kBlockWords32];
        float epi[8][128];
    } smem;

    const int job = base + static_cast<int>(blockIdx.z);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) {
        pdl::enter_streaming();
        return;
    }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= 0 || count > moe::kMaxColumns) {
        pdl::enter_streaming();
        return;
    }
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) {
        pdl::enter_streaming();
        return;
    }

    const int i_blocks = I >> 7;
    const bool is_up   = static_cast<int>(blockIdx.x) >= i_blocks;
    const int nb       = is_up ? (static_cast<int>(blockIdx.x) - i_blocks) : static_cast<int>(blockIdx.x);
    const int s_idx    = kSplitK ? static_cast<int>(blockIdx.y) : 0;
    const std::uint8_t* payload = record + (is_up ? up_offset : 0ULL);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int k_tiles  = H >> 4;
    const int tk_start = kSplitK ? (k_tiles * s_idx) / split_k : 0;
    const int tk_end   = kSplitK ? (k_tiles * (s_idx + 1)) / split_k : k_tiles;
    const int iters    = tk_end - tk_start;
    if (iters <= 0) {
        pdl::enter_streaming();
        return;
    }

    const int tn_total                = I >> 4;
    const std::size_t tile_row_stride = static_cast<std::size_t>(tn_total) * kTileWords32;
    const std::uint32_t* w_base =
        reinterpret_cast<const std::uint32_t*>(payload) + static_cast<std::size_t>(nb * 8) * kTileWords32;
    const __half* xh_first =
        reinterpret_cast<const __half*>(xh_buf) +
        (is_up ? static_cast<std::size_t>(entries) * xh_stride : 0ULL) +
        static_cast<std::size_t>(first) * xh_stride;

    exl3_narrow_mma_loop<BitsX2, true>(w_base, tile_row_stride, tk_start, iters, xh_first,
                                       static_cast<std::size_t>(xh_stride), count, tid, warp_id,
                                       lane, smem.w, smem.epi);

    const int n_loc             = (nb << 7) + (lane << 2);
    const std::size_t gu_stride = static_cast<std::size_t>(2 * I);
    const int gu_off            = (is_up ? I : 0) + n_loc;
    if constexpr (!kSplitK) {
        const auto* svh = reinterpret_cast<const __half*>(payload + gate_svh_offset);
        float s0, s1, s2, s3;
        exl3_load_f16x4(svh + n_loc, s0, s1, s2, s3);
        for (int c = warp_id; c < count; c += 4) {
            const float4 vals = *reinterpret_cast<const float4*>(&smem.epi[c][lane << 2]);
            float v0 = vals.x, v1 = vals.y, v2 = vals.z, v3 = vals.w;
            exl3_canon_warp_hadamard_128(v0, v1, v2, v3, lane);
            exl3_store_bf16x4(__fmul_rn(v0, s0), __fmul_rn(v1, s1), __fmul_rn(v2, s2),
                              __fmul_rn(v3, s3),
                              exl3_gu + static_cast<std::size_t>(first + c) * gu_stride + gu_off);
        }
    } else {
        for (int c = warp_id; c < count; c += 4) {
            const float4 vals = *reinterpret_cast<const float4*>(&smem.epi[c][lane << 2]);
            float* dst = partials +
                         (static_cast<std::size_t>(first + c) * split_k + s_idx) *
                             static_cast<std::size_t>(partials_stride) +
                         gu_off;
            *reinterpret_cast<float4*>(dst) = vals;
        }
    }
    pdl::trigger_dependents();
}

// Fused deterministic Split-K reduction + Gate/Up Hadamard + svh + SwiGLU + Down suh + Hadamard
// for narrow decode (gu_split_k > 1): eliminates exl3_gu global round-trip and 1 kernel launch per
// pass while preserving bit-exact BF16 Gate/Up rounding semantics. Grid = (I/128, jobs).
__global__ void __launch_bounds__(128) exl3_narrow_gu_reduce_swiglu_xh_down_kernel(
    MoeDispatch dispatch, MoeExpertSource source,
    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
    int base, PassPhase phase, int I, int xh_stride, int split_k, int partials_stride,
    float swiglu_limit, std::uint64_t up_offset, std::uint64_t gate_svh_offset,
    std::uint64_t down_offset, std::uint64_t down_suh_offset, const float* __restrict__ partials,
    std::uint16_t* __restrict__ xh_buf) {
    const int job = base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) {
        pdl::enter();
        return;
    }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= 0 || count > moe::kMaxColumns) {
        pdl::enter();
        return;
    }
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) {
        pdl::enter();
        return;
    }

    const int nb      = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int n_loc   = (nb << 7) + (lane << 2);

    // Pre-load immutable gate_svh, up_svh, and down_suh before waiting on Gate+Up partials.
    float gs0, gs1, gs2, gs3;
    float us0, us1, us2, us3;
    float ds0, ds1, ds2, ds3;
    exl3_load_f16x4(reinterpret_cast<const __half*>(record + gate_svh_offset) + n_loc, gs0, gs1,
                    gs2, gs3);
    exl3_load_f16x4(reinterpret_cast<const __half*>(record + up_offset + gate_svh_offset) + n_loc,
                    us0, us1, us2, us3);
    exl3_load_f16x4(reinterpret_cast<const __half*>(record + down_offset + down_suh_offset) + n_loc,
                    ds0, ds1, ds2, ds3);

    pdl::enter();

    const std::size_t p_stride = static_cast<std::size_t>(partials_stride);
    __half* xh_h               = reinterpret_cast<__half*>(xh_buf);
    const auto swiglu_one      = [&](std::uint16_t g, std::uint16_t u) -> float {
        const std::uint16_t h = swiglu_limit > 0.0F ? canon::swiglu_bf16_clamped(g, u, swiglu_limit)
                                                    : canon::swiglu_bf16(g, u);
        return canon::bf16_to_f32(h);
    };

    for (int c = warp_id; c < count; c += 4) {
        const int entry = first + c;
        const float* g_base =
            partials + static_cast<std::size_t>(entry) * split_k * p_stride + n_loc;
        const float* u_base = g_base + I;

        float gv0 = 0.0F, gv1 = 0.0F, gv2 = 0.0F, gv3 = 0.0F;
        float uv0 = 0.0F, uv1 = 0.0F, uv2 = 0.0F, uv3 = 0.0F;
        for (int s = 0; s < split_k; ++s) {
            const float4 gp = *reinterpret_cast<const float4*>(g_base + s * p_stride);
            const float4 up = *reinterpret_cast<const float4*>(u_base + s * p_stride);
            gv0             = __fadd_rn(gv0, gp.x);
            gv1             = __fadd_rn(gv1, gp.y);
            gv2             = __fadd_rn(gv2, gp.z);
            gv3             = __fadd_rn(gv3, gp.w);
            uv0             = __fadd_rn(uv0, up.x);
            uv1             = __fadd_rn(uv1, up.y);
            uv2             = __fadd_rn(uv2, up.z);
            uv3             = __fadd_rn(uv3, up.w);
        }
        exl3_canon_warp_hadamard_128(gv0, gv1, gv2, gv3, lane);
        exl3_canon_warp_hadamard_128(uv0, uv1, uv2, uv3, lane);

        const std::uint16_t g0 = canon::f32_to_bf16_rn(__fmul_rn(gv0, gs0));
        const std::uint16_t g1 = canon::f32_to_bf16_rn(__fmul_rn(gv1, gs1));
        const std::uint16_t g2 = canon::f32_to_bf16_rn(__fmul_rn(gv2, gs2));
        const std::uint16_t g3 = canon::f32_to_bf16_rn(__fmul_rn(gv3, gs3));
        const std::uint16_t u0 = canon::f32_to_bf16_rn(__fmul_rn(uv0, us0));
        const std::uint16_t u1 = canon::f32_to_bf16_rn(__fmul_rn(uv1, us1));
        const std::uint16_t u2 = canon::f32_to_bf16_rn(__fmul_rn(uv2, us2));
        const std::uint16_t u3 = canon::f32_to_bf16_rn(__fmul_rn(uv3, us3));

        float v0 = __fmul_rn(swiglu_one(g0, u0), ds0);
        float v1 = __fmul_rn(swiglu_one(g1, u1), ds1);
        float v2 = __fmul_rn(swiglu_one(g2, u2), ds2);
        float v3 = __fmul_rn(swiglu_one(g3, u3), ds3);
        exl3_canon_warp_hadamard_128(v0, v1, v2, v3, lane);
        exl3_store_f16x4(v0, v1, v2, v3,
                         xh_h + static_cast<std::size_t>(entry) * xh_stride + n_loc);
    }
    pdl::trigger_dependents();
}

// Narrow single-matrix kernel (Down on narrow decode calls).
// Grid = (N/128, split_k, jobs), 128 threads/CTA.
// TargetMode: 0 = Gate -> exl3_gu[entry, 0..I), 1 = Up -> exl3_gu[entry, I..2I), 2 = Down -> outputs[dispatch.entries[entry], 0..H).
template <int BitsX2, int TargetMode, bool kSplitK>
__global__ void __launch_bounds__(128) exl3_narrow_matrix_kernel(
    MoeDispatch dispatch, MoeExpertSource source,
    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
    const std::int32_t* __restrict__ has_narrow_flag, int base, PassPhase phase, int N, int K,
    int xh_stride, int split_k, int partials_stride, std::uint64_t payload_offset,
    std::uint64_t svh_offset, const std::uint16_t* __restrict__ xh_buf,
    std::uint16_t* __restrict__ dst_buf, float* __restrict__ partials) {
    if (has_narrow_flag != nullptr && *has_narrow_flag == 0) {
        pdl::enter_streaming();
        return;
    }
    constexpr int kTileWords32  = 4 * BitsX2;
    constexpr int kBlockWords32 = 8 * kTileWords32;
    __shared__ union {
        std::uint32_t w[4][kBlockWords32];
        float epi[8][128];
    } smem;

    const int job = base + static_cast<int>(blockIdx.z);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) {
        pdl::enter_streaming();
        return;
    }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= 0 || count > moe::kMaxColumns) {
        pdl::enter_streaming();
        return;
    }
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) {
        pdl::enter_streaming();
        return;
    }

    const int nb                = static_cast<int>(blockIdx.x);
    const int s_idx             = kSplitK ? static_cast<int>(blockIdx.y) : 0;
    const std::uint8_t* payload = record + payload_offset;
    const int tid               = static_cast<int>(threadIdx.x);
    const int warp_id           = tid >> 5;
    const int lane              = tid & 31;
    const int k_tiles           = K >> 4;
    const int tk_start          = kSplitK ? (k_tiles * s_idx) / split_k : 0;
    const int tk_end            = kSplitK ? (k_tiles * (s_idx + 1)) / split_k : k_tiles;
    const int iters             = tk_end - tk_start;
    if (iters <= 0) {
        pdl::enter_streaming();
        return;
    }

    const int tn_total                = N >> 4;
    const std::size_t tile_row_stride = static_cast<std::size_t>(tn_total) * kTileWords32;
    const std::uint32_t* w_base =
        reinterpret_cast<const std::uint32_t*>(payload) + static_cast<std::size_t>(nb * 8) * kTileWords32;
    const __half* xh_first =
        reinterpret_cast<const __half*>(xh_buf) + static_cast<std::size_t>(first) * xh_stride;

    exl3_narrow_mma_loop<BitsX2, true>(w_base, tile_row_stride, tk_start, iters, xh_first,
                                       static_cast<std::size_t>(xh_stride), count, tid, warp_id,
                                       lane, smem.w, smem.epi);

    const int n_loc = (nb << 7) + (lane << 2);
    if constexpr (!kSplitK) {
        const auto* svh = reinterpret_cast<const __half*>(payload + svh_offset);
        float s0, s1, s2, s3;
        exl3_load_f16x4(svh + n_loc, s0, s1, s2, s3);

        for (int c = warp_id; c < count; c += 4) {
            const float4 vals = *reinterpret_cast<const float4*>(&smem.epi[c][lane << 2]);
            float v0 = vals.x, v1 = vals.y, v2 = vals.z, v3 = vals.w;
            exl3_canon_warp_hadamard_128(v0, v1, v2, v3, lane);
            std::uint16_t* dst = nullptr;
            if constexpr (TargetMode == 0) {
                dst = dst_buf + static_cast<std::size_t>(first + c) * (2 * N) + n_loc;
            } else if constexpr (TargetMode == 1) {
                dst = dst_buf + static_cast<std::size_t>(first + c) * (2 * N) + N + n_loc;
            } else {
                const int out_col = dispatch.entries[first + c];
                dst               = dst_buf + static_cast<std::size_t>(out_col) * N + n_loc;
            }
            exl3_store_bf16x4(__fmul_rn(v0, s0), __fmul_rn(v1, s1), __fmul_rn(v2, s2),
                              __fmul_rn(v3, s3), dst);
        }
    } else {
        for (int c = warp_id; c < count; c += 4) {
            const float4 vals = *reinterpret_cast<const float4*>(&smem.epi[c][lane << 2]);
            float* dst = partials +
                         (static_cast<std::size_t>(first + c) * split_k + s_idx) *
                             static_cast<std::size_t>(partials_stride) +
                         n_loc;
            *reinterpret_cast<float4*>(dst) = vals;
        }
    }
    pdl::trigger_dependents();
}

// Deterministic Split-K reduction + Hadamard + svh for narrow Down: grid = (H/128, jobs).
__global__ void __launch_bounds__(128) exl3_narrow_down_reduce_kernel(
    MoeDispatch dispatch, MoeExpertSource source,
    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
    int base, PassPhase phase, int H, int split_k, int partials_stride, std::uint64_t down_offset,
    std::uint64_t down_svh_offset, const float* __restrict__ partials,
    std::uint16_t* __restrict__ dst_buf) {
    const int job = base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) {
        pdl::enter();
        return;
    }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= 0 || count > moe::kMaxColumns) {
        pdl::enter();
        return;
    }
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) {
        pdl::enter();
        return;
    }

    const int nb                = static_cast<int>(blockIdx.x);
    const int warp_id           = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int n_loc             = (nb << 7) + (lane << 2);
    const std::uint8_t* payload = record + down_offset;
    const auto* svh             = reinterpret_cast<const __half*>(payload + down_svh_offset);
    float s0, s1, s2, s3;
    exl3_load_f16x4(svh + n_loc, s0, s1, s2, s3);

    pdl::enter();

    const std::size_t p_stride = static_cast<std::size_t>(partials_stride);
    for (int c = warp_id; c < count; c += 4) {
        const float* entry_base =
            partials + static_cast<std::size_t>(first + c) * split_k * p_stride + n_loc;
        float v0 = 0.0F, v1 = 0.0F, v2 = 0.0F, v3 = 0.0F;
        for (int s = 0; s < split_k; ++s) {
            const float4 p = *reinterpret_cast<const float4*>(entry_base + s * p_stride);
            v0             = __fadd_rn(v0, p.x);
            v1             = __fadd_rn(v1, p.y);
            v2             = __fadd_rn(v2, p.z);
            v3             = __fadd_rn(v3, p.w);
        }
        exl3_canon_warp_hadamard_128(v0, v1, v2, v3, lane);
        const int out_col = dispatch.entries[first + c];
        exl3_store_bf16x4(__fmul_rn(v0, s0), __fmul_rn(v1, s1), __fmul_rn(v2, s2),
                          __fmul_rn(v3, s3), dst_buf + static_cast<std::size_t>(out_col) * H + n_loc);
    }
    pdl::trigger_dependents();
}

// ------------------------------------------------------------------ mixed narrow + wide kernels

__global__ void __launch_bounds__(256) exl3_plan_wide_pass_kernel(
    MoeDispatch dispatch, const std::int32_t* __restrict__ flags, int base, int jobs,
    std::int32_t* __restrict__ tiles, std::int32_t* __restrict__ pass_tiles) {
    constexpr int kTileCols = moe::wide::kExl3WideTileColumns;
    __shared__ int warp_totals[8];
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    const int total_jobs = *dispatch.job_count;
    const int limit      = min(base + jobs, total_jobs);

    int tile_base = 0;
    for (int chunk = 0; chunk < jobs; chunk += 256) {
        const int j = base + chunk + tid;
        int n_tiles = 0;
        if (j < limit && (flags == nullptr || flags[j] == 0)) {
            const int expert = dispatch.jobs[j];
            const int cols   = dispatch.offsets[expert + 1] - dispatch.offsets[expert];
            if (cols > 0) { n_tiles = (cols + kTileCols - 1) / kTileCols; }
        }
        int v = n_tiles;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int o = __shfl_up_sync(0xFFFFFFFFU, v, off);
            if (lane >= off) { v += o; }
        }
        if (lane == 31) { warp_totals[warp] = v; }
        __syncthreads();
        if (warp == 0) {
            int wv = lane < 8 ? warp_totals[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int o = __shfl_up_sync(0xFFFFFFFFU, wv, off);
                if (lane >= off) { wv += o; }
            }
            if (lane < 8) { warp_totals[lane] = wv; }
        }
        __syncthreads();
        const int wp    = warp > 0 ? warp_totals[warp - 1] : 0;
        const int first = tile_base + wp + v - n_tiles;
        for (int i = 0; i < n_tiles; ++i) {
            tiles[2 * (first + i)]     = j;
            tiles[2 * (first + i) + 1] = i * kTileCols;
        }
        tile_base += warp_totals[7];
        if (chunk + 256 < jobs) { __syncthreads(); }
    }
    if (tid == 0) {
        pass_tiles[0] = tile_base;
        pass_tiles[1] = 0;
    }
}

// Entry-tiled FP16 single-matrix input Hadamard for wide calls: distributes skewed hot experts
// across 64-entry tiles and 4 warps per CTA (<= 16 entries per warp) instead of looping serially.
// Grid: (H/128, tile_grid), block: 128 (4 warps sharing one 128-element suh block).
__global__ void __launch_bounds__(128) exl3_xh_matrix_tiled_kernel(
    const std::uint16_t* __restrict__ x, MoeDispatch dispatch, MoeExpertSource source, int top_k,
    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ pass_tiles, PassPhase phase, int H, int xh_stride,
    std::uint64_t payload_offset, std::uint64_t suh_offset, std::uint16_t* __restrict__ xh_buf) {
    constexpr int kTileCols = moe::wide::kExl3WideTileColumns;
    const int total_tiles   = pass_tiles[0];
    if (static_cast<int>(blockIdx.y) >= total_tiles) { return; }

    const int blk     = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int elem    = (blk << 7) + (lane << 2);
    __half* xh_h      = reinterpret_cast<__half*>(xh_buf);

    for (int tile = static_cast<int>(blockIdx.y); tile < total_tiles;
         tile += static_cast<int>(gridDim.y)) {
        const int job              = tiles[2 * tile];
        const int col_off          = tiles[2 * tile + 1];
        const int expert           = dispatch.jobs[job];
        const int first_entry      = dispatch.offsets[expert] + col_off;
        const int count            = min(kTileCols, dispatch.offsets[expert + 1] - first_entry);
        const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
        if (record == nullptr || count <= 0) { continue; }

        const auto* suh = reinterpret_cast<const __half*>(record + payload_offset + suh_offset);
        float s0, s1, s2, s3;
        exl3_load_f16x4(suh + elem, s0, s1, s2, s3);

        for (int c = warp_id; c < count; c += 4) {
            const int entry = first_entry + c;
            const int tok   = dispatch.entries[entry] / top_k;
            float v0, v1, v2, v3;
            exl3_load_bf16x4(x + static_cast<std::size_t>(tok) * H + elem, v0, v1, v2, v3);
            v0 = __fmul_rn(v0, s0);
            v1 = __fmul_rn(v1, s1);
            v2 = __fmul_rn(v2, s2);
            v3 = __fmul_rn(v3, s3);
            exl3_canon_warp_hadamard_128(v0, v1, v2, v3, lane);
            exl3_store_f16x4(v0, v1, v2, v3,
                             xh_h + static_cast<std::size_t>(entry) * xh_stride + elem);
        }
    }
}

// Entry-tiled fused SwiGLU + down FP16 input Hadamard for wide calls.
// Grid: (I/128, tile_grid), block: 128 (4 warps sharing one 128-element down_suh block).
__global__ void __launch_bounds__(128) exl3_swiglu_xh_down_tiled_kernel(
    MoeDispatch dispatch, MoeExpertSource source,
    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ pass_tiles, PassPhase phase, int I, int xh_stride,
    float swiglu_limit, std::uint64_t down_offset, std::uint64_t down_suh_offset,
    const std::uint16_t* __restrict__ exl3_gu, std::uint16_t* __restrict__ xh_buf) {
    constexpr int kTileCols = moe::wide::kExl3WideTileColumns;
    const int total_tiles   = pass_tiles[0];
    if (static_cast<int>(blockIdx.y) >= total_tiles) { return; }

    const int blk            = static_cast<int>(blockIdx.x);
    const int warp_id        = static_cast<int>(threadIdx.x) >> 5;
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int elem           = (blk << 7) + (lane << 2);
    const std::size_t gu_row = static_cast<std::size_t>(2 * I);
    __half* xh_h             = reinterpret_cast<__half*>(xh_buf);
    const auto swiglu_one    = [&](std::uint16_t g, std::uint16_t u) -> float {
        const std::uint16_t h = swiglu_limit > 0.0F ? canon::swiglu_bf16_clamped(g, u, swiglu_limit)
                                                    : canon::swiglu_bf16(g, u);
        return canon::bf16_to_f32(h);
    };

    for (int tile = static_cast<int>(blockIdx.y); tile < total_tiles;
         tile += static_cast<int>(gridDim.y)) {
        const int job              = tiles[2 * tile];
        const int col_off          = tiles[2 * tile + 1];
        const int expert           = dispatch.jobs[job];
        const int first_entry      = dispatch.offsets[expert] + col_off;
        const int count            = min(kTileCols, dispatch.offsets[expert + 1] - first_entry);
        const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
        if (record == nullptr || count <= 0) { continue; }

        const auto* suh = reinterpret_cast<const __half*>(record + down_offset + down_suh_offset);
        float s0, s1, s2, s3;
        exl3_load_f16x4(suh + elem, s0, s1, s2, s3);

        for (int c = warp_id; c < count; c += 4) {
            const int entry         = first_entry + c;
            const std::uint16_t* gp = exl3_gu + static_cast<std::size_t>(entry) * gu_row + elem;
            const uint2 gr          = *reinterpret_cast<const uint2*>(gp);
            const uint2 ur          = *reinterpret_cast<const uint2*>(gp + I);
            float v0 = __fmul_rn(swiglu_one(static_cast<std::uint16_t>(gr.x & 0xFFFFU),
                                            static_cast<std::uint16_t>(ur.x & 0xFFFFU)),
                                 s0);
            float v1 = __fmul_rn(swiglu_one(static_cast<std::uint16_t>(gr.x >> 16),
                                            static_cast<std::uint16_t>(ur.x >> 16)),
                                 s1);
            float v2 = __fmul_rn(swiglu_one(static_cast<std::uint16_t>(gr.y & 0xFFFFU),
                                            static_cast<std::uint16_t>(ur.y & 0xFFFFU)),
                                 s2);
            float v3 = __fmul_rn(swiglu_one(static_cast<std::uint16_t>(gr.y >> 16),
                                            static_cast<std::uint16_t>(ur.y >> 16)),
                                 s3);
            exl3_canon_warp_hadamard_128(v0, v1, v2, v3, lane);
            exl3_store_f16x4(v0, v1, v2, v3,
                             xh_h + static_cast<std::size_t>(entry) * xh_stride + elem);
        }
    }
}

// Fused SwiGLU + down FP16 input Hadamard for narrow calls when gu_split_k == 1.
__global__ void __launch_bounds__(128) exl3_swiglu_xh_down_kernel(
    MoeDispatch dispatch, MoeExpertSource source,
    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
    int base, PassPhase phase, int I, int xh_stride, float swiglu_limit,
    std::uint64_t down_offset, std::uint64_t down_suh_offset,
    const std::uint16_t* __restrict__ exl3_gu, std::uint16_t* __restrict__ xh_buf) {
    pdl::enter();
    const int job = base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count) { return; }
    if (flags != nullptr && flags[job] != 0) { return; }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= 0) { return; }
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) { return; }

    const int i_blocks = I >> 7;
    const int warp_id  = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int blk      = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (blk >= i_blocks) { return; }
    const int elem = (blk << 7) + (lane << 2);

    const auto* suh = reinterpret_cast<const __half*>(record + down_offset + down_suh_offset);
    float s0, s1, s2, s3;
    exl3_load_f16x4(suh + elem, s0, s1, s2, s3);

    const std::size_t gu_row = static_cast<std::size_t>(2 * I);
    __half* xh_h             = reinterpret_cast<__half*>(xh_buf);
    const auto swiglu_one    = [&](std::uint16_t g, std::uint16_t u) -> float {
        const std::uint16_t h = swiglu_limit > 0.0F ? canon::swiglu_bf16_clamped(g, u, swiglu_limit)
                                                    : canon::swiglu_bf16(g, u);
        return canon::bf16_to_f32(h);
    };

    for (int c = 0; c < count; ++c) {
        const int entry         = first + c;
        const std::uint16_t* gp = exl3_gu + static_cast<std::size_t>(entry) * gu_row + elem;
        const uint2 gr          = *reinterpret_cast<const uint2*>(gp);
        const uint2 ur          = *reinterpret_cast<const uint2*>(gp + I);
        float v0 = __fmul_rn(swiglu_one(static_cast<std::uint16_t>(gr.x & 0xFFFFU),
                                        static_cast<std::uint16_t>(ur.x & 0xFFFFU)),
                             s0);
        float v1 = __fmul_rn(swiglu_one(static_cast<std::uint16_t>(gr.x >> 16),
                                        static_cast<std::uint16_t>(ur.x >> 16)),
                             s1);
        float v2 = __fmul_rn(swiglu_one(static_cast<std::uint16_t>(gr.y & 0xFFFFU),
                                        static_cast<std::uint16_t>(ur.y & 0xFFFFU)),
                             s2);
        float v3 = __fmul_rn(swiglu_one(static_cast<std::uint16_t>(gr.y >> 16),
                                        static_cast<std::uint16_t>(ur.y >> 16)),
                             s3);
        exl3_canon_warp_hadamard_128(v0, v1, v2, v3, lane);
        exl3_store_f16x4(v0, v1, v2, v3, xh_h + static_cast<std::size_t>(entry) * xh_stride + elem);
    }
    pdl::trigger_dependents();
}

// Adaptive tile body for exl3_wide_gemm_kernel specialized on kActiveGroups (1, 2, 4, or 8 groups
// of 8 cols) so small-count experts skip unused X cp.async, MMA ops, and epilogue passes.
template <int BitsX2, int TargetMode, int kActiveGroups, class Smem>
__device__ __forceinline__ void exl3_wide_tile_compute(
    Smem& smem, const MoeDispatch& dispatch, const std::uint8_t* payload,
    const std::uint32_t* w_base, std::size_t tile_row_stride, int k_tiles, int N,
    std::uint64_t svh_offset, const __half* xh_h, int xh_stride, int first_entry, int count,
    int tid, int warp_id, int lane, int r0, int n_loc,
    const infernix::ops::exl3::DqLaneMeta<BitsX2>& meta, std::uint16_t* dst_buf) {
    constexpr int kTileWords32  = 4 * BitsX2;
    constexpr int kBlockWords32 = 8 * kTileWords32;
    constexpr int kVec4Count    = kBlockWords32 / 4;
    constexpr int kXStride      = 24;
    constexpr int kStages       = 3;
    constexpr int kActiveCols   = kActiveGroups * 8;

    const int b_tok       = lane >> 2;
    const int b_k         = (lane & 3) * 2;
    const int x_tok       = tid >> 1;
    const int x_chunk     = tid & 1;
    const bool x_load     = (tid < kActiveCols * 2);
    const int w_idx       = tid - 128;
    const bool w_load     = (w_idx >= 0 && w_idx < kVec4Count);
    const int c_col       = (lane & 3) * 2;
    const __half* dummy_x = xh_h;

    const int x_bytes = (x_tok < count) ? 16 : 0;
    const __half* x_src_base =
        (x_tok < count)
            ? (xh_h + static_cast<std::size_t>(first_entry + x_tok) * xh_stride + x_chunk * 8)
            : dummy_x;

    auto issue_stage = [&](int stage, int tk_idx) {
        if (x_load) {
            const __half* src = (x_bytes != 0) ? (x_src_base + (tk_idx << 4)) : dummy_x;
            cp_async_zfill<16, Cache::ca>(&smem.pipe.x[stage][x_tok * kXStride + x_chunk * 8], src,
                                          x_bytes);
        } else if (w_load) {
            cp_async<16, Cache::cg>(&smem.pipe.w[stage][w_idx * 4],
                                    w_base + static_cast<std::size_t>(tk_idx) * tile_row_stride +
                                        w_idx * 4);
        }
    };

#pragma unroll
    for (int p = 0; p < kStages - 1; ++p) {
        if (p < k_tiles) { issue_stage(p, p); }
        cp_commit();
    }

    float c[kActiveGroups][4];
#pragma unroll
    for (int ng = 0; ng < kActiveGroups; ++ng) {
        c[ng][0] = 0.0F;
        c[ng][1] = 0.0F;
        c[ng][2] = 0.0F;
        c[ng][3] = 0.0F;
    }

    int cur_stage = 0;
    int dst_stage = kStages - 1;
    for (int tk = 0; tk < k_tiles; ++tk) {
        cp_wait<kStages - 2>();
        __syncthreads();

        const int next_tk = tk + (kStages - 1);
        if (next_tk < k_tiles) { issue_stage(dst_stage, next_tk); }
        cp_commit();

        unsigned a0, a1, a2, a3;
        infernix::ops::exl3::dq_mma_a<BitsX2>(&smem.pipe.w[cur_stage][warp_id * kTileWords32], meta,
                                              a0, a1, a2, a3);

        const __half* xs = &smem.pipe.x[cur_stage][b_tok * kXStride + b_k];
#pragma unroll
        for (int ng = 0; ng < kActiveGroups; ++ng) {
            const __half* xp  = xs + (ng * 8) * kXStride;
            const unsigned b0 = *reinterpret_cast<const unsigned*>(xp);
            const unsigned b1 = *reinterpret_cast<const unsigned*>(xp + 8);
            mma_f16(c[ng][0], c[ng][1], c[ng][2], c[ng][3], a0, a1, a2, a3, b0, b1);
        }

        cur_stage = (cur_stage + 1 == kStages) ? 0 : (cur_stage + 1);
        dst_stage = (dst_stage + 1 == kStages) ? 0 : (dst_stage + 1);
    }

    cp_wait<0>();
    __syncthreads();

    const auto* svh = reinterpret_cast<const __half*>(payload + svh_offset);
    float s0, s1, s2, s3;
    exl3_load_f16x4(svh + n_loc, s0, s1, s2, s3);

    constexpr int kPasses = (kActiveGroups + 1) / 2;
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int ng0               = pass * 2;
        smem.epi[c_col][r0]         = c[ng0][0];
        smem.epi[c_col][r0 + 8]     = c[ng0][2];
        smem.epi[c_col + 1][r0]     = c[ng0][1];
        smem.epi[c_col + 1][r0 + 8] = c[ng0][3];
        if constexpr (kActiveGroups >= 2) {
            const int ng1               = pass * 2 + 1;
            smem.epi[c_col + 8][r0]     = c[ng1][0];
            smem.epi[c_col + 8][r0 + 8] = c[ng1][2];
            smem.epi[c_col + 9][r0]     = c[ng1][1];
            smem.epi[c_col + 9][r0 + 8] = c[ng1][3];
        }
        __syncthreads();

        constexpr int kSubs = (kActiveGroups == 1) ? 1 : 2;
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
            const int t_loc = warp_id + sub * 8;
            const int c_idx = pass * 16 + t_loc;
            if (c_idx < count) {
                const float4 vals = *reinterpret_cast<const float4*>(&smem.epi[t_loc][lane << 2]);
                float v0 = vals.x, v1 = vals.y, v2 = vals.z, v3 = vals.w;
                exl3_canon_warp_hadamard_128(v0, v1, v2, v3, lane);
                std::uint16_t* dst = nullptr;
                if constexpr (TargetMode == 0) {
                    dst = dst_buf + static_cast<std::size_t>(first_entry + c_idx) * (2 * N) + n_loc;
                } else if constexpr (TargetMode == 1) {
                    dst = dst_buf + static_cast<std::size_t>(first_entry + c_idx) * (2 * N) + N + n_loc;
                } else {
                    const int out_col = dispatch.entries[first_entry + c_idx];
                    dst               = dst_buf + static_cast<std::size_t>(out_col) * N + n_loc;
                }
                exl3_store_bf16x4(__fmul_rn(v0, s0), __fmul_rn(v1, s1), __fmul_rn(v2, s2),
                                  __fmul_rn(v3, s3), dst);
            }
        }
        __syncthreads();
    }
}

// Wide SM120a FP16 Tensor Core grouped EXL3 GEMM (BM = 128, BN = 64, BK = 16, 3-stage cp.async),
// handling every active job (count >= 1) in a single persistent tile pass at >= 3 CTAs/SM.
// TargetMode: 0 = Gate, 1 = Up, 2 = Down.
template <int BitsX2, int TargetMode>
__global__ void __launch_bounds__(256, 3) exl3_wide_gemm_kernel(
    MoeDispatch dispatch, MoeExpertSource source,
    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ pass_tiles, PassPhase phase, int N, int K, int xh_stride,
    std::uint64_t payload_offset, std::uint64_t svh_offset, const std::uint16_t* __restrict__ xh_buf,
    std::uint16_t* __restrict__ dst_buf) {
    constexpr int kBN           = moe::wide::kExl3WideTileColumns; // 64
    constexpr int kTileWords32  = 4 * BitsX2;
    constexpr int kBlockWords32 = 8 * kTileWords32;
    constexpr int kXStride      = 24; // 48B: 16B aligned + 0 bank conflicts
    constexpr int kStages       = 3;

    const int total_tiles = pass_tiles[0];
    if (static_cast<int>(blockIdx.y) >= total_tiles) { return; }

    __shared__ union {
        struct {
            __half x[kStages][kBN * kXStride];
            std::uint32_t w[kStages][kBlockWords32];
        } pipe;
        float epi[16][128];
    } smem;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int nb       = static_cast<int>(blockIdx.x);
    const int k_tiles  = K >> 4;
    const int tn_total = N >> 4;
    const std::size_t tile_row_stride = static_cast<std::size_t>(tn_total) * kTileWords32;

    const infernix::ops::exl3::DqLaneMeta<BitsX2> meta(lane);
    const int g_row    = lane >> 2;
    const int r0       = warp_id * 16 + g_row;
    const int n_loc    = (nb << 7) + (lane << 2);
    const __half* xh_h = reinterpret_cast<const __half*>(xh_buf);

    for (int tile = static_cast<int>(blockIdx.y); tile < total_tiles;
         tile += static_cast<int>(gridDim.y)) {
        const int job              = tiles[2 * tile];
        const int col_off          = tiles[2 * tile + 1];
        const int expert           = dispatch.jobs[job];
        const int first_entry      = dispatch.offsets[expert] + col_off;
        const int count            = min(kBN, dispatch.offsets[expert + 1] - first_entry);
        const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
        if (record == nullptr || count <= 0) { continue; }

        const std::uint8_t* payload = record + payload_offset;
        const std::uint32_t* w_base =
            reinterpret_cast<const std::uint32_t*>(payload) +
            static_cast<std::size_t>(nb * 8) * kTileWords32;

        if (count <= 8) {
            exl3_wide_tile_compute<BitsX2, TargetMode, 1>(
                smem, dispatch, payload, w_base, tile_row_stride, k_tiles, N, svh_offset, xh_h,
                xh_stride, first_entry, count, tid, warp_id, lane, r0, n_loc, meta, dst_buf);
        } else if (count <= 16) {
            exl3_wide_tile_compute<BitsX2, TargetMode, 2>(
                smem, dispatch, payload, w_base, tile_row_stride, k_tiles, N, svh_offset, xh_h,
                xh_stride, first_entry, count, tid, warp_id, lane, r0, n_loc, meta, dst_buf);
        } else if (count <= 32) {
            exl3_wide_tile_compute<BitsX2, TargetMode, 4>(
                smem, dispatch, payload, w_base, tile_row_stride, k_tiles, N, svh_offset, xh_h,
                xh_stride, first_entry, count, tid, warp_id, lane, r0, n_loc, meta, dst_buf);
        } else {
            exl3_wide_tile_compute<BitsX2, TargetMode, 8>(
                smem, dispatch, payload, w_base, tile_row_stride, k_tiles, N, svh_offset, xh_h,
                xh_stride, first_entry, count, tid, warp_id, lane, r0, n_loc, meta, dst_buf);
        }
    }
}

template <int BitsX2>
void launch_pass_exl3_bits(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                           int top_k, const std::uint8_t* const* job_records,
                           const std::int32_t* flags, int base, int jobs,
                           const moe::wide::ExpertsWorkspace& layout, int columns_out,
                           bf16* outputs, cudaStream_t stream, PassPhase phase) {
    const int H         = source.geometry.hidden;
    const int I         = source.geometry.intermediate;
    const int columns   = columns_out / top_k;
    const int xh_stride = H >= I ? H : I;
    const int h_blocks  = H / 128;
    const int i_blocks  = I / 128;
    const auto eg       = infernix::exl3::expert_geometry(source.bank.gate_up_format, 1,
                                                          static_cast<std::uint64_t>(H),
                                                          static_cast<std::uint64_t>(I));
    const auto* x_u16   = reinterpret_cast<const std::uint16_t*>(x);
    auto* out_u16       = reinterpret_cast<std::uint16_t*>(outputs);

    if (columns <= moe::kMaxColumns) {
        const int partials_stride = std::max(2 * I, H);
        const int gu_split_k =
            layout.exl3_partials != nullptr ? std::min(kNarrowSplitK, std::max(1, (H >> 4) / 16)) : 1;
        const int dn_split_k =
            layout.exl3_partials != nullptr ? std::min(kNarrowSplitK, std::max(1, (I >> 4) / 16)) : 1;

        const dim3 xh_grid((2 * h_blocks + 3) / 4, static_cast<unsigned>(jobs));
        // Serialized launch (not a PDL consumer): on PassPhase::Staged this follows stage_kernel,
        // so launching eagerly as a consumer would park CTAs on SMs for the full PCIe copy duration
        // and starve concurrent PassPhase::Resident work on the main stream.
        exl3_narrow_xh_gate_up_kernel<<<xh_grid, 128, 0, stream>>>(
            x_u16, dispatch, source, top_k, job_records, flags, base, phase, H, xh_stride,
            columns_out, eg.up_offset, eg.gate.suh_offset, layout.exl3_xh);
        check_launch("exl3 narrow xh gate_up");

        const dim3 gu_grid(static_cast<unsigned>(2 * i_blocks), static_cast<unsigned>(gu_split_k),
                           static_cast<unsigned>(jobs));
        if (gu_split_k > 1) {
            CUDA_CHECK(pdl::launch_consumer(
                {gu_grid, dim3(128), 0, stream}, exl3_narrow_gate_up_kernel<BitsX2, true>,
                dispatch, source, job_records, flags, base, phase, H, I, xh_stride, columns_out,
                gu_split_k, partials_stride, eg.up_offset, eg.gate.svh_offset, layout.exl3_xh,
                layout.exl3_gu, layout.exl3_partials));
            const dim3 fused_grid(static_cast<unsigned>(i_blocks), static_cast<unsigned>(jobs));
            CUDA_CHECK(pdl::launch_consumer(
                {fused_grid, dim3(128), 0, stream}, exl3_narrow_gu_reduce_swiglu_xh_down_kernel,
                dispatch, source, job_records, flags, base, phase, I, xh_stride, gu_split_k,
                partials_stride, source.geometry.swiglu_limit, eg.up_offset, eg.gate.svh_offset,
                eg.down_offset, eg.down.suh_offset, layout.exl3_partials, layout.exl3_xh));
        } else {
            CUDA_CHECK(pdl::launch_consumer(
                {gu_grid, dim3(128), 0, stream}, exl3_narrow_gate_up_kernel<BitsX2, false>,
                dispatch, source, job_records, flags, base, phase, H, I, xh_stride, columns_out,
                gu_split_k, partials_stride, eg.up_offset, eg.gate.svh_offset, layout.exl3_xh,
                layout.exl3_gu, layout.exl3_partials));
            const dim3 sw_grid((i_blocks + 3) / 4, static_cast<unsigned>(jobs));
            CUDA_CHECK(pdl::launch_consumer(
                {sw_grid, dim3(128), 0, stream}, exl3_swiglu_xh_down_kernel,
                dispatch, source, job_records, flags, base, phase, I, xh_stride,
                source.geometry.swiglu_limit, eg.down_offset, eg.down.suh_offset, layout.exl3_gu,
                layout.exl3_xh));
        }

        const dim3 dn_grid(static_cast<unsigned>(h_blocks), static_cast<unsigned>(dn_split_k),
                           static_cast<unsigned>(jobs));
        if (dn_split_k > 1) {
            CUDA_CHECK(pdl::launch_consumer(
                {dn_grid, dim3(128), 0, stream}, exl3_narrow_matrix_kernel<BitsX2, 2, true>,
                dispatch, source, job_records, flags, static_cast<const std::int32_t*>(nullptr),
                base, phase, H, I, xh_stride, dn_split_k, partials_stride, eg.down_offset,
                eg.down.svh_offset, layout.exl3_xh, out_u16, layout.exl3_partials));
            const dim3 red_grid(static_cast<unsigned>(h_blocks), static_cast<unsigned>(jobs));
            CUDA_CHECK(pdl::launch_consumer(
                {red_grid, dim3(128), 0, stream}, exl3_narrow_down_reduce_kernel,
                dispatch, source, job_records, flags, base, phase, H, dn_split_k, partials_stride,
                eg.down_offset, eg.down.svh_offset, layout.exl3_partials, out_u16));
        } else {
            CUDA_CHECK(pdl::launch_consumer(
                {dn_grid, dim3(128), 0, stream}, exl3_narrow_matrix_kernel<BitsX2, 2, false>,
                dispatch, source, job_records, flags, static_cast<const std::int32_t*>(nullptr),
                base, phase, H, I, xh_stride, dn_split_k, partials_stride, eg.down_offset,
                eg.down.svh_offset, layout.exl3_xh, out_u16, layout.exl3_partials));
        }
        return;
    }

    // Wide call (T > 8): plan 64-entry tiles covering every active job (count >= 1), then run
    // tiled Gate -> Up -> SwiGLU -> Down in a single unified pass per matrix (zero narrow fallback).
    exl3_plan_wide_pass_kernel<<<1, 256, 0, stream>>>(dispatch, flags, base, jobs, layout.tiles,
                                                      layout.pass_tiles);
    check_launch("exl3 plan wide");

    const int max_pass_tiles =
        jobs + (columns_out + moe::wide::kExl3WideTileColumns - 1) / moe::wide::kExl3WideTileColumns;
    const int tile_grid = max_pass_tiles < 1024 ? max_pass_tiles : 1024;
    const dim3 xh_grid(static_cast<unsigned>(h_blocks), static_cast<unsigned>(tile_grid));
    const dim3 gu_wide_grid(static_cast<unsigned>(i_blocks), static_cast<unsigned>(tile_grid));
    const dim3 sw_grid(static_cast<unsigned>(i_blocks), static_cast<unsigned>(tile_grid));
    const dim3 dn_wide_grid(static_cast<unsigned>(h_blocks), static_cast<unsigned>(tile_grid));

    // Gate
    exl3_xh_matrix_tiled_kernel<<<xh_grid, 128, 0, stream>>>(
        x_u16, dispatch, source, top_k, job_records, layout.tiles, layout.pass_tiles, phase, H,
        xh_stride, 0ULL, eg.gate.suh_offset, layout.exl3_xh);
    check_launch("exl3 wide xh gate");
    exl3_wide_gemm_kernel<BitsX2, 0><<<gu_wide_grid, 256, 0, stream>>>(
        dispatch, source, job_records, layout.tiles, layout.pass_tiles, phase, I, H, xh_stride,
        0ULL, eg.gate.svh_offset, layout.exl3_xh, layout.exl3_gu);
    check_launch("exl3 wide gate");

    // Up
    exl3_xh_matrix_tiled_kernel<<<xh_grid, 128, 0, stream>>>(
        x_u16, dispatch, source, top_k, job_records, layout.tiles, layout.pass_tiles, phase, H,
        xh_stride, eg.up_offset, eg.gate.suh_offset, layout.exl3_xh);
    check_launch("exl3 wide xh up");
    exl3_wide_gemm_kernel<BitsX2, 1><<<gu_wide_grid, 256, 0, stream>>>(
        dispatch, source, job_records, layout.tiles, layout.pass_tiles, phase, I, H, xh_stride,
        eg.up_offset, eg.gate.svh_offset, layout.exl3_xh, layout.exl3_gu);
    check_launch("exl3 wide up");

    // SwiGLU + Down xh
    exl3_swiglu_xh_down_tiled_kernel<<<sw_grid, 128, 0, stream>>>(
        dispatch, source, job_records, layout.tiles, layout.pass_tiles, phase, I, xh_stride,
        source.geometry.swiglu_limit, eg.down_offset, eg.down.suh_offset, layout.exl3_gu,
        layout.exl3_xh);
    check_launch("exl3 wide swiglu");

    // Down
    exl3_wide_gemm_kernel<BitsX2, 2><<<dn_wide_grid, 256, 0, stream>>>(
        dispatch, source, job_records, layout.tiles, layout.pass_tiles, phase, H, I, xh_stride,
        eg.down_offset, eg.down.svh_offset, layout.exl3_xh, out_u16);
    check_launch("exl3 wide down");
}

void launch_pass_exl3(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                      int top_k, const std::uint8_t* const* job_records, const std::int32_t* flags,
                      int base, int jobs, const moe::wide::ExpertsWorkspace& layout,
                      int columns_out, bf16* outputs, cudaStream_t stream, PassPhase phase) {
    switch (source.bank.gate_up_format) {
    case QType::EXL3_MUL1_2_5:
        launch_pass_exl3_bits<5>(x, dispatch, source, top_k, job_records, flags, base, jobs, layout,
                                 columns_out, outputs, stream, phase);
        return;
    case QType::EXL3_MUL1_3:
        launch_pass_exl3_bits<6>(x, dispatch, source, top_k, job_records, flags, base, jobs, layout,
                                 columns_out, outputs, stream, phase);
        return;
    case QType::EXL3_MUL1_5:
        launch_pass_exl3_bits<10>(x, dispatch, source, top_k, job_records, flags, base, jobs,
                                  layout, columns_out, outputs, stream, phase);
        return;
    case QType::EXL3_MUL1_6:
        launch_pass_exl3_bits<12>(x, dispatch, source, top_k, job_records, flags, base, jobs,
                                  layout, columns_out, outputs, stream, phase);
        return;
    default:
        throw std::invalid_argument("offloaded_sparse_moe: unsupported EXL3 format");
    }
}

} // namespace

void exl3_launch_pass(const PassArgs& a) {
    launch_pass_exl3(a.x, a.dispatch, a.source, a.top_k, a.job_records, a.flags, a.base, a.jobs,
                     a.layout, a.columns_out, a.outputs, a.stream, a.phase);
}

} // namespace infernix::ops::offloaded_moe::backend
