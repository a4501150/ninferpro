#include "core/device.h"
#include "core/exl3_format.h"
#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/exl3/exl3_common.cuh"
#include "ops/linear/exl3/exl3_dispatch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops::exl3 {
namespace {

constexpr int kMaxGroups    = 16;
constexpr int kMaxWideChunk = 2048;

struct Exl3GroupTable {
    const std::uint32_t* trellis[kMaxGroups];
    const __half* suh[kMaxGroups];
    const __half* svh[kMaxGroups];
    int groups = 1;
};

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* ptr, float& v0, float& v1,
                                            float& v2, float& v3) {
    const uint2 raw       = *reinterpret_cast<const uint2*>(ptr);
    const float2 lo       = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi       = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    v0                    = lo.x;
    v1                    = lo.y;
    v2                    = hi.x;
    v3                    = hi.y;
}

__device__ __forceinline__ void load_f16x4(const __half* ptr, float& v0, float& v1, float& v2,
                                           float& v3) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    v0              = lo.x;
    v1              = lo.y;
    v2              = hi.x;
    v3              = hi.y;
}

__device__ __forceinline__ void store_f32x4_as_f16(const float v0, const float v1, const float v2,
                                                   const float v3, __half* ptr) {
    const __half2 lo = __floats2half2_rn(v0, v1);
    const __half2 hi = __floats2half2_rn(v2, v3);
    uint2 out;
    out.x                            = *reinterpret_cast<const unsigned*>(&lo);
    out.y                            = *reinterpret_cast<const unsigned*>(&hi);
    *reinterpret_cast<uint2*>(ptr)   = out;
}

__device__ __forceinline__ void store_f32x4_as_bf16(const float v0, const float v1, const float v2,
                                                    const float v3, __nv_bfloat16* ptr) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v0, v1);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v2, v3);
    uint2 out;
    out.x                          = *reinterpret_cast<const unsigned*>(&lo);
    out.y                          = *reinterpret_cast<const unsigned*>(&hi);
    *reinterpret_cast<uint2*>(ptr) = out;
}

int choose_narrow_split_k(int total_n_blocks, int k) {
    if (total_n_blocks >= 752) { return 1; }
    const int k_tiles = k / 16;
    const int min_k   = 16;
    const int max_sk  = std::min(24, std::max(1, k_tiles / min_k));
    const int target  = (752 + total_n_blocks - 1) / total_n_blocks;
    return std::clamp(target, 1, max_sk);
}

int choose_wide_split_k(int total_n_blocks, int t_blocks, int k) {
    const int ctas = total_n_blocks * t_blocks;
    if (ctas >= 128) { return 1; }
    const int k_tiles = k / 16;
    const int max_sk  = std::min(32, std::max(1, k_tiles / 8));
    const int target  = (256 + ctas - 1) / ctas;
    return std::clamp(target, 1, max_sk);
}

std::size_t align256(std::size_t n) { return (n + 255) / 256 * 256; }

std::size_t call_workspace_bytes(int groups, int n_g, int k_g, int t_chunk) {
    const std::size_t xh_bytes = align256(static_cast<std::size_t>(groups) * k_g * t_chunk * sizeof(__half));
    const int total_nb         = groups * (n_g / 128);
    int split_k                = 1;
    if (t_chunk <= 8) {
        split_k = choose_narrow_split_k(total_nb, k_g);
    } else {
        const int bn       = (t_chunk <= 32) ? 32 : 64;
        const int t_blocks = (t_chunk + bn - 1) / bn;
        split_k            = choose_wide_split_k(total_nb, t_blocks, k_g);
    }
    const std::size_t partial_bytes =
        (split_k > 1)
            ? align256(static_cast<std::size_t>(split_k) * groups * n_g * t_chunk * sizeof(float))
            : 0;
    return xh_bytes + partial_bytes + 512;
}

// One warp per (token, group, 128-element K-block): scales by suh, runs 128-point register
// Hadamard, and writes FP16 X_had laid out as [G, T, K_g] (contiguous [K_g, T] per group).
template <bool Grouped>
__global__ __launch_bounds__(128) void exl3_input_hadamard_kernel(
    const __nv_bfloat16* __restrict__ x, const __half* __restrict__ suh_single,
    Exl3GroupTable table, __half* __restrict__ xh, int k_g, int groups, int col0, int cols) {
    const int warp_global = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int kb_per_grp  = k_g >> 7;
    const int kb_per_tok  = kb_per_grp * groups;
    if (warp_global >= kb_per_tok * cols) {
        pdl::enter();
        return;
    }

    const int t      = warp_global / kb_per_tok;
    const int rem    = warp_global - t * kb_per_tok;
    const int g      = Grouped ? (rem / kb_per_grp) : 0;
    const int kb     = Grouped ? (rem - g * kb_per_grp) : rem;
    const int k_loc  = (kb << 7) + (lane << 2);
    const int k_all  = groups * k_g;
    const int k_glob = g * k_g + k_loc;

    // Pre-load immutable suh before waiting on the producer of x.
    float s0, s1, s2, s3;
    const __half* suh_ptr = Grouped ? table.suh[g] : suh_single;
    load_f16x4(suh_ptr + k_loc, s0, s1, s2, s3);

    pdl::enter();

    float x0, x1, x2, x3;
    load_bf16x4(x + static_cast<std::size_t>(col0 + t) * k_all + k_glob, x0, x1, x2, x3);

    float v0 = x0 * s0;
    float v1 = x1 * s1;
    float v2 = x2 * s2;
    float v3 = x3 * s3;
    warp_hadamard_128(v0, v1, v2, v3, lane);

    store_f32x4_as_f16(v0, v1, v2, v3,
                       xh + (static_cast<std::size_t>(g) * cols + t) * k_g + k_loc);
    pdl::trigger_dependents();
}

// Narrow-T (1 <= T <= 8) Tensor Core EXL3 GEMM.
// One CTA covers BM = 128 output rows (8 N-tiles of 16) and a K-slice [tk_start, tk_end).
// 4 warps (128 threads), 2 N-tiles per warp, 4-stage cp.async pipeline for trellis weights.
// When split_k == 1, runs warp_hadamard_128 + svh scale directly in the epilogue and writes BF16.
// When split_k > 1, writes FP32 partials for deterministic reduction + Hadamard.
template <int BitsX2, bool Grouped>
__global__ __launch_bounds__(128) void exl3_gemm_narrow_kernel(
    const __half* __restrict__ xh, const std::uint32_t* __restrict__ trellis_single,
    const __half* __restrict__ svh_single, Exl3GroupTable table,
    __nv_bfloat16* __restrict__ out, float* __restrict__ partials, int n_g, int k_g, int groups,
    int col0, int cols, int split_k) {
    constexpr int kTileWords32  = 4 * BitsX2;
    constexpr int kBlockWords32 = 8 * kTileWords32;
    constexpr int kVec4Count    = kBlockWords32 / 4; // 40, 48, 80, or 96 (always <= 128)
    constexpr int kStages       = 4;

    __shared__ union {
        std::uint32_t w[kStages][kBlockWords32];
        float epi[8][128];
    } smem;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int nb      = static_cast<int>(blockIdx.x);
    const int s_idx   = static_cast<int>(blockIdx.y);
    const int g       = Grouped ? static_cast<int>(blockIdx.z) : 0;

    const int k_tiles  = k_g >> 4;
    const int tn_total = n_g >> 4;
    const int tk_start = (k_tiles * s_idx) / split_k;
    const int tk_end   = (k_tiles * (s_idx + 1)) / split_k;
    const int iters    = tk_end - tk_start;
    if (iters <= 0) {
        pdl::enter_streaming();
        return;
    }

    const std::uint32_t* trellis = Grouped ? table.trellis[g] : trellis_single;
    const __half* xh_g           = xh + static_cast<std::size_t>(g) * cols * k_g;

    const std::size_t tile_row_stride = static_cast<std::size_t>(tn_total) * kTileWords32;
    const std::uint32_t* w_base =
        trellis + (static_cast<std::size_t>(tk_start) * tn_total + nb * 8) * kTileWords32;

    // Prologue: prefetch kStages - 1 = 3 immutable weight stages BEFORE waiting on xh.
#pragma unroll
    for (int p = 0; p < kStages - 1; ++p) {
        if (p < iters && tid < kVec4Count) {
            cp_async<16, Cache::cg>(&smem.w[p][tid * 4],
                                    w_base + static_cast<std::size_t>(p) * tile_row_stride +
                                        tid * 4);
        }
        cp_commit();
    }

    pdl::enter_streaming();

    const DqLaneMeta<BitsX2> meta(lane);
    const int b_tok = lane >> 2;
    const int b_k   = (lane & 3) * 2;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    for (int i = 0; i < iters; ++i) {
        cp_wait<kStages - 2>();
        __syncthreads();

        const int next_i = i + (kStages - 1);
        if (next_i < iters && tid < kVec4Count) {
            const int dst_stage = next_i & (kStages - 1);
            cp_async<16, Cache::cg>(&smem.w[dst_stage][tid * 4],
                                    w_base + static_cast<std::size_t>(next_i) * tile_row_stride +
                                        tid * 4);
        }
        cp_commit();

        const int tk = tk_start + i;
        unsigned b0 = 0u, b1 = 0u;
        if (b_tok < cols) {
            const __half* xp = xh_g + static_cast<std::size_t>(b_tok) * k_g + (tk << 4);
            b0               = *reinterpret_cast<const unsigned*>(xp + b_k);
            b1               = *reinterpret_cast<const unsigned*>(xp + b_k + 8);
        }

        const int stage        = i & (kStages - 1);
        const std::uint32_t* w = &smem.w[stage][(warp_id * 2) * kTileWords32];

        unsigned a0, a1, a2, a3;
        dq_mma_a<BitsX2>(w, meta, a0, a1, a2, a3);
        mma_f16(c00, c01, c02, c03, a0, a1, a2, a3, b0, b1);

        dq_mma_a<BitsX2>(w + kTileWords32, meta, a0, a1, a2, a3);
        mma_f16(c10, c11, c12, c13, a0, a1, a2, a3, b0, b1);
    }

    cp_wait<0>();
    __syncthreads();

    // Scatter MMA accumulators to smem.epi[t][row_in_128].
    const int g_row = lane >> 2;
    const int c_col = (lane & 3) * 2;
    const int r0    = warp_id * 32 + g_row;
    const int r1    = r0 + 16;
    if (c_col < cols) {
        smem.epi[c_col][r0]     = c00;
        smem.epi[c_col][r0 + 8] = c02;
        smem.epi[c_col][r1]     = c10;
        smem.epi[c_col][r1 + 8] = c12;
    }
    if (c_col + 1 < cols) {
        smem.epi[c_col + 1][r0]     = c01;
        smem.epi[c_col + 1][r0 + 8] = c03;
        smem.epi[c_col + 1][r1]     = c11;
        smem.epi[c_col + 1][r1 + 8] = c13;
    }
    __syncthreads();

    const int n_loc = (nb << 7) + (lane << 2);
    if (split_k == 1) {
        const __half* svh_ptr = Grouped ? table.svh[g] : svh_single;
        float s0, s1, s2, s3;
        load_f16x4(svh_ptr + n_loc, s0, s1, s2, s3);
        const int n_all = groups * n_g;
        for (int t = warp_id; t < cols; t += 4) {
            const float4 vals = *reinterpret_cast<const float4*>(&smem.epi[t][lane << 2]);
            float v0 = vals.x, v1 = vals.y, v2 = vals.z, v3 = vals.w;
            warp_hadamard_128(v0, v1, v2, v3, lane);
            store_f32x4_as_bf16(v0 * s0, v1 * s1, v2 * s2, v3 * s3,
                                out + static_cast<std::size_t>(col0 + t) * n_all + g * n_g + n_loc);
        }
    } else {
        for (int t = warp_id; t < cols; t += 4) {
            const float4 vals = *reinterpret_cast<const float4*>(&smem.epi[t][lane << 2]);
            float* dst =
                partials +
                ((static_cast<std::size_t>(g) * split_k + s_idx) * cols + t) * n_g + n_loc;
            *reinterpret_cast<float4*>(dst) = vals;
        }
    }
    pdl::trigger_dependents();
}

// Wide-T (T > 8) Tensor Core EXL3 GEMM.
// One CTA covers BM = 128 output rows (8 warps, 1 N-tile per warp -> zero duplicate dequant)
// and BN in {32, 64} tokens (4 or 8 MMA token-groups). 3-stage cp.async pipeline.
// Bank-conflict-free smem_x stride = 24 halves (48 bytes).
template <int BitsX2, int BN, bool Grouped>
__global__ __launch_bounds__(256) void exl3_gemm_wide_kernel(
    const __half* __restrict__ xh, const std::uint32_t* __restrict__ trellis_single,
    const __half* __restrict__ svh_single, Exl3GroupTable table,
    __nv_bfloat16* __restrict__ out, float* __restrict__ partials, int n_g, int k_g, int groups,
    int col0, int cols, int t_blocks, int split_k) {
    constexpr int kTileWords32  = 4 * BitsX2;
    constexpr int kBlockWords32 = 8 * kTileWords32;
    constexpr int kVec4Count    = kBlockWords32 / 4; // 40, 48, 80, or 96 (<= 128)
    constexpr int kXStride      = 24;                // 48B: 16B aligned + 0 bank conflicts
    constexpr int kStages       = 3;
    constexpr int kNGroups      = BN / 8;

    __shared__ union {
        struct {
            __half x[kStages][BN * kXStride];
            std::uint32_t w[kStages][kBlockWords32];
        } pipe;
        float epi[16][128];
    } smem;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int nb      = static_cast<int>(blockIdx.x);
    const int by      = static_cast<int>(blockIdx.y);
    const int tb      = by % t_blocks;
    const int s_idx   = by / t_blocks;
    const int g       = Grouped ? static_cast<int>(blockIdx.z) : 0;

    const int k_tiles  = k_g >> 4;
    const int tn_total = n_g >> 4;
    const int tk_start = (k_tiles * s_idx) / split_k;
    const int tk_end   = (k_tiles * (s_idx + 1)) / split_k;
    const int iters    = tk_end - tk_start;
    if (iters <= 0) { return; }

    const int t_base             = tb * BN;
    const std::uint32_t* trellis = Grouped ? table.trellis[g] : trellis_single;
    const __half* xh_g           = xh + static_cast<std::size_t>(g) * cols * k_g;

    const std::size_t tile_row_stride = static_cast<std::size_t>(tn_total) * kTileWords32;
    const std::uint32_t* w_base =
        trellis + (static_cast<std::size_t>(tk_start) * tn_total + nb * 8) * kTileWords32;

    const int x_tok    = tid >> 1;
    const int x_chunk8 = tid & 1;
    const int x_t_glob = t_base + x_tok;
    const bool x_valid = (tid < BN * 2);
    const int x_bytes  = (x_t_glob < cols) ? 16 : 0;
    const __half* x_src_base =
        (x_t_glob < cols)
            ? (xh_g + static_cast<std::size_t>(x_t_glob) * k_g + (tk_start << 4) + x_chunk8 * 8)
            : xh_g;

    const int w_idx    = tid - 128;
    const bool w_valid = (w_idx >= 0 && w_idx < kVec4Count);

    auto issue_stage = [&](int stage, int iter_idx) {
        if (x_valid) {
            const __half* src = (x_bytes != 0) ? (x_src_base + (iter_idx << 4)) : xh_g;
            cp_async_zfill<16, Cache::ca>(
                &smem.pipe.x[stage][x_tok * kXStride + x_chunk8 * 8], src, x_bytes);
        } else if (w_valid) {
            cp_async<16, Cache::cg>(&smem.pipe.w[stage][w_idx * 4],
                                    w_base + static_cast<std::size_t>(iter_idx) * tile_row_stride +
                                        w_idx * 4);
        }
    };

    // Prologue: prefetch kStages - 1 = 2 stages.
#pragma unroll
    for (int p = 0; p < kStages - 1; ++p) {
        if (p < iters) { issue_stage(p, p); }
        cp_commit();
    }

    const DqLaneMeta<BitsX2> meta(lane);
    const int b_tok = lane >> 2;
    const int b_k   = (lane & 3) * 2;

    float c[kNGroups][4];
#pragma unroll
    for (int ng = 0; ng < kNGroups; ++ng) {
        c[ng][0] = 0.0f;
        c[ng][1] = 0.0f;
        c[ng][2] = 0.0f;
        c[ng][3] = 0.0f;
    }

    int cur_stage = 0;
    int dst_stage = kStages - 1;
    for (int i = 0; i < iters; ++i) {
        cp_wait<kStages - 2>();
        __syncthreads();

        const int next_i = i + (kStages - 1);
        if (next_i < iters) { issue_stage(dst_stage, next_i); }
        cp_commit();

        unsigned a0, a1, a2, a3;
        dq_mma_a<BitsX2>(&smem.pipe.w[cur_stage][warp_id * kTileWords32], meta, a0, a1, a2, a3);

        const __half* xs = &smem.pipe.x[cur_stage][b_tok * kXStride + b_k];
#pragma unroll
        for (int ng = 0; ng < kNGroups; ++ng) {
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

    // Epilogue in 16-token passes (reusing 8 KiB of smem).
    const int n_loc = (nb << 7) + (lane << 2);
    const int n_all = groups * n_g;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (split_k == 1) {
        const __half* svh_ptr = Grouped ? table.svh[g] : svh_single;
        load_f16x4(svh_ptr + n_loc, s0, s1, s2, s3);
    }

    const int g_row = lane >> 2;
    const int c_col = (lane & 3) * 2;
    const int r0    = warp_id * 16 + g_row;

#pragma unroll
    for (int pass = 0; pass < BN / 16; ++pass) {
        const int ng0 = pass * 2;
        const int ng1 = pass * 2 + 1;
        smem.epi[c_col][r0]          = c[ng0][0];
        smem.epi[c_col][r0 + 8]      = c[ng0][2];
        smem.epi[c_col + 1][r0]      = c[ng0][1];
        smem.epi[c_col + 1][r0 + 8]  = c[ng0][3];
        smem.epi[c_col + 8][r0]      = c[ng1][0];
        smem.epi[c_col + 8][r0 + 8]  = c[ng1][2];
        smem.epi[c_col + 9][r0]      = c[ng1][1];
        smem.epi[c_col + 9][r0 + 8]  = c[ng1][3];
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int t_loc  = warp_id + sub * 8;
            const int t_glob = t_base + pass * 16 + t_loc;
            if (t_glob < cols) {
                const float4 vals = *reinterpret_cast<const float4*>(&smem.epi[t_loc][lane << 2]);
                if (split_k == 1) {
                    float v0 = vals.x, v1 = vals.y, v2 = vals.z, v3 = vals.w;
                    warp_hadamard_128(v0, v1, v2, v3, lane);
                    store_f32x4_as_bf16(v0 * s0, v1 * s1, v2 * s2, v3 * s3,
                                        out + static_cast<std::size_t>(col0 + t_glob) * n_all +
                                            g * n_g + n_loc);
                } else {
                    float* dst =
                        partials +
                        ((static_cast<std::size_t>(g) * split_k + s_idx) * cols + t_glob) * n_g +
                        n_loc;
                    *reinterpret_cast<float4*>(dst) = vals;
                }
            }
        }
        if (pass + 1 < BN / 16) { __syncthreads(); }
    }
}

// Deterministic Split-K reduction + fused 128-point register Hadamard + svh scale -> BF16.
template <bool Grouped>
__global__ __launch_bounds__(128) void exl3_splitk_reduce_hadamard_kernel(
    const float* __restrict__ partials, const __half* __restrict__ svh_single,
    Exl3GroupTable table, __nv_bfloat16* __restrict__ out, int n_g, int groups, int col0, int cols,
    int split_k) {
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int warp_global =
        static_cast<int>(blockIdx.x) * warps_per_cta + (static_cast<int>(threadIdx.x) >> 5);
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int nb_per_grp  = n_g >> 7;
    const int nb_per_tok  = nb_per_grp * groups;
    if (warp_global >= nb_per_tok * cols) {
        pdl::enter();
        return;
    }

    const int t     = warp_global / nb_per_tok;
    const int rem   = warp_global - t * nb_per_tok;
    const int g     = Grouped ? (rem / nb_per_grp) : 0;
    const int nb    = Grouped ? (rem - g * nb_per_grp) : rem;
    const int n_loc = (nb << 7) + (lane << 2);

    // Pre-load immutable svh before waiting on GEMM partials.
    const __half* svh_ptr = Grouped ? table.svh[g] : svh_single;
    float s0, s1, s2, s3;
    load_f16x4(svh_ptr + n_loc, s0, s1, s2, s3);

    pdl::enter();

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    const std::size_t slice_stride = static_cast<std::size_t>(cols) * n_g;
    const float* base =
        partials + (static_cast<std::size_t>(g) * split_k * cols + t) * n_g + n_loc;
    for (int s = 0; s < split_k; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(base + static_cast<std::size_t>(s) * slice_stride);
        v0 += p.x;
        v1 += p.y;
        v2 += p.z;
        v3 += p.w;
    }

    warp_hadamard_128(v0, v1, v2, v3, lane);

    const int n_all = groups * n_g;
    store_f32x4_as_bf16(v0 * s0, v1 * s1, v2 * s2, v3 * s3,
                        out + static_cast<std::size_t>(col0 + t) * n_all + g * n_g + n_loc);
    pdl::trigger_dependents();
}

template <int BitsX2, bool Grouped>
void launch_impl(const Tensor& x, const std::uint32_t* trellis_single, const __half* suh_single,
                 const __half* svh_single, const Exl3GroupTable& table, int groups, int n_g,
                 int k_g, Tensor& out, WorkspaceArena* workspace, cudaStream_t stream) {
    const int t_total = x.ne[1];
    const int chunk   = std::min(t_total, kMaxWideChunk);

    auto scope = workspace->scope();
    auto* xh = static_cast<__half*>(
        workspace->alloc_bytes(static_cast<std::size_t>(groups) * k_g * chunk * sizeof(__half)).data);

    const int total_nb = groups * (n_g >> 7);
    const int max_sk   = (chunk <= 8)
                             ? choose_narrow_split_k(total_nb, k_g)
                             : choose_wide_split_k(
                                   total_nb, (chunk + ((chunk <= 32) ? 32 : 64) - 1) /
                                                 ((chunk <= 32) ? 32 : 64),
                                   k_g);
    float* partials = nullptr;
    if (max_sk > 1) {
        partials = static_cast<float*>(
            workspace
                ->alloc_bytes(static_cast<std::size_t>(max_sk) * groups * n_g * chunk *
                              sizeof(float))
                .data);
    }

    const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
    auto* outp     = static_cast<__nv_bfloat16*>(out.data);

    for (int col0 = 0; col0 < t_total; col0 += chunk) {
        const int cols = std::min(chunk, t_total - col0);

        // 1. Input suh scale + 128-point register Hadamard -> FP16 X_had.
        const int in_warps = groups * (k_g >> 7) * cols;
        if (cols <= 8) {
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(static_cast<unsigned>((in_warps + 3) / 4)), dim3(128), 0, stream},
                exl3_input_hadamard_kernel<Grouped>, xp, suh_single, table, xh, k_g, groups, col0,
                cols));
        } else {
            exl3_input_hadamard_kernel<Grouped>
                <<<(in_warps + 3) / 4, 128, 0, stream>>>(xp, suh_single, table, xh, k_g, groups,
                                                         col0, cols);
        }

        // 2. Tensor Core EXL3 GEMM (+ fused output Hadamard when split_k == 1).
        int split_k = 1;
        if (cols <= 8) {
            split_k = choose_narrow_split_k(total_nb, k_g);
            if (split_k > 1 && partials == nullptr) { split_k = 1; }
            const dim3 grid(static_cast<unsigned>(n_g >> 7), static_cast<unsigned>(split_k),
                            static_cast<unsigned>(groups));
            CUDA_CHECK(pdl::launch_consumer(
                {grid, dim3(128), 0, stream}, exl3_gemm_narrow_kernel<BitsX2, Grouped>, xh,
                trellis_single, svh_single, table, outp, partials, n_g, k_g, groups, col0, cols,
                split_k));
        } else if (cols <= 32) {
            constexpr int kBN  = 32;
            const int t_blocks = (cols + kBN - 1) / kBN;
            split_k            = choose_wide_split_k(total_nb, t_blocks, k_g);
            if (split_k > 1 && partials == nullptr) { split_k = 1; }
            const dim3 grid(n_g >> 7, t_blocks * split_k, groups);
            exl3_gemm_wide_kernel<BitsX2, kBN, Grouped><<<grid, 256, 0, stream>>>(
                xh, trellis_single, svh_single, table, outp, partials, n_g, k_g, groups, col0,
                cols, t_blocks, split_k);
        } else {
            constexpr int kBN  = 64;
            const int t_blocks = (cols + kBN - 1) / kBN;
            split_k            = choose_wide_split_k(total_nb, t_blocks, k_g);
            if (split_k > 1 && partials == nullptr) { split_k = 1; }
            const dim3 grid(n_g >> 7, t_blocks * split_k, groups);
            exl3_gemm_wide_kernel<BitsX2, kBN, Grouped><<<grid, 256, 0, stream>>>(
                xh, trellis_single, svh_single, table, outp, partials, n_g, k_g, groups, col0,
                cols, t_blocks, split_k);
        }

        // 3. Deterministic Split-K reduce + fused output Hadamard + svh (only when split_k > 1).
        if (split_k > 1) {
            const int out_warps = groups * (n_g >> 7) * cols;
            if (cols <= 8) {
                const int red_blk  = (out_warps <= 64) ? 32 : 128;
                const int red_grid = (out_warps <= 64) ? out_warps : ((out_warps + 3) / 4);
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>(red_grid)), dim3(static_cast<unsigned>(red_blk)),
                     0, stream},
                    exl3_splitk_reduce_hadamard_kernel<Grouped>, partials, svh_single, table, outp,
                    n_g, groups, col0, cols, split_k));
            } else {
                exl3_splitk_reduce_hadamard_kernel<Grouped>
                    <<<(out_warps + 3) / 4, 128, 0, stream>>>(partials, svh_single, table, outp,
                                                              n_g, groups, col0, cols, split_k);
            }
        }
    }

    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("exl3 linear launch: ") + cudaGetErrorString(error));
    }
}

template <bool Grouped>
void dispatch_bits(QType qtype, const Tensor& x, const std::uint32_t* trellis_single,
                   const __half* suh_single, const __half* svh_single,
                   const Exl3GroupTable& table, int groups, int n_g, int k_g, Tensor& out,
                   WorkspaceArena* workspace, cudaStream_t stream) {
    switch (qtype) {
    case QType::EXL3_MUL1_2_5:
        launch_impl<5, Grouped>(x, trellis_single, suh_single, svh_single, table, groups, n_g, k_g,
                                out, workspace, stream);
        return;
    case QType::EXL3_MUL1_3:
        launch_impl<6, Grouped>(x, trellis_single, suh_single, svh_single, table, groups, n_g, k_g,
                                out, workspace, stream);
        return;
    case QType::EXL3_MUL1_5:
        launch_impl<10, Grouped>(x, trellis_single, suh_single, svh_single, table, groups, n_g, k_g,
                                 out, workspace, stream);
        return;
    case QType::EXL3_MUL1_6:
        launch_impl<12, Grouped>(x, trellis_single, suh_single, svh_single, table, groups, n_g, k_g,
                                 out, workspace, stream);
        return;
    default:
        break;
    }
    throw std::invalid_argument("exl3 linear: unsupported format");
}

} // namespace

void dispatch_typed(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena* workspace,
                    cudaStream_t stream) {
    if (workspace == nullptr) { throw std::invalid_argument("exl3 linear requires caller workspace"); }
    if (x.data == nullptr || out.data == nullptr || x.dtype != DType::BF16 ||
        out.dtype != DType::BF16 || !x.is_contiguous() || !out.is_contiguous() ||
        x.ne[2] != 1 || x.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1 || x.ne[0] <= 0 ||
        x.ne[1] <= 0 || out.ne[0] <= 0 || out.ne[1] <= 0) {
        throw std::invalid_argument("exl3 linear: x/out must be contiguous BF16 [K,T] and [N,T]");
    }
    if (w.n <= 0 || w.k <= 0 || (w.n & 127) != 0 || (w.k & 127) != 0) {
        throw std::invalid_argument("exl3 linear: unsupported shape");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("exl3 linear: expected [K,T] x [N,K] -> [N,T]");
    }
    Exl3GroupTable empty{};
    dispatch_bits<false>(w.qtype, x, static_cast<const std::uint32_t*>(w.qdata),
                         static_cast<const __half*>(w.scales), static_cast<const __half*>(w.qhigh),
                         empty, 1, w.n, w.k, out, workspace, stream);
}

void dispatch_grouped_typed(const Tensor& x, std::span<const Weight> weights, Tensor& out,
                            WorkspaceArena* workspace, cudaStream_t stream) {
    if (workspace == nullptr) {
        throw std::invalid_argument("exl3 linear_grouped requires caller workspace");
    }
    const int groups = static_cast<int>(weights.size());
    if (groups <= 0 || groups > kMaxGroups) {
        throw std::invalid_argument("exl3 linear_grouped: groups must be in [1, 16]");
    }
    const QType qtype = weights[0].qtype;
    const int n_g     = weights[0].n;
    const int k_g     = weights[0].k;
    if (!infernix::exl3::is_exl3(qtype) || n_g <= 0 || k_g <= 0 || (n_g & 127) != 0 ||
        (k_g & 127) != 0) {
        throw std::invalid_argument("exl3 linear_grouped: invalid weight format or shape");
    }
    if (x.data == nullptr || out.data == nullptr || x.dtype != DType::BF16 ||
        out.dtype != DType::BF16 || !x.is_contiguous() || !out.is_contiguous() ||
        x.ne[2] != 1 || x.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1 || x.ne[1] <= 0 ||
        x.ne[0] != groups * k_g || out.ne[0] != groups * n_g || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("exl3 linear_grouped: tensor shape/dtype mismatch");
    }
    Exl3GroupTable table{};
    table.groups = groups;
    for (int g = 0; g < groups; ++g) {
        const Weight& w = weights[g];
        if (w.qtype != qtype || w.n != n_g || w.k != k_g || w.qdata == nullptr ||
            w.scales == nullptr || w.qhigh == nullptr) {
            throw std::invalid_argument("exl3 linear_grouped: inconsistent group weights");
        }
        table.trellis[g] = static_cast<const std::uint32_t*>(w.qdata);
        table.suh[g]     = static_cast<const __half*>(w.scales);
        table.svh[g]     = static_cast<const __half*>(w.qhigh);
    }
    if (groups == 1) {
        dispatch_bits<false>(qtype, x, table.trellis[0], table.suh[0], table.svh[0], table, 1, n_g,
                             k_g, out, workspace, stream);
    } else {
        dispatch_bits<true>(qtype, x, nullptr, nullptr, nullptr, table, groups, n_g, k_g, out,
                            workspace, stream);
    }
}

} // namespace infernix::ops::exl3

namespace infernix::ops::detail {

std::size_t exl3_linear_grouped_workspace_capacity_bytes(std::int32_t groups,
                                                         std::int32_t output_rows_per_group,
                                                         std::int32_t input_rows_per_group,
                                                         std::int32_t min_tokens,
                                                         std::int32_t max_tokens) {
    if (groups <= 0 || groups > exl3::kMaxGroups || output_rows_per_group <= 0 ||
        input_rows_per_group <= 0 || (output_rows_per_group & 127) != 0 ||
        (input_rows_per_group & 127) != 0) {
        throw std::invalid_argument("exl3 linear workspace: unsupported shape");
    }
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("exl3 linear workspace: invalid token interval");
    }
    const int t_cap   = std::min<int>(max_tokens, exl3::kMaxWideChunk);
    const int t_lo    = std::min<int>(min_tokens, t_cap);
    std::size_t worst = exl3::call_workspace_bytes(groups, output_rows_per_group,
                                                   input_rows_per_group, t_cap);
    if (t_lo <= 8) {
        worst = std::max(
            worst, exl3::call_workspace_bytes(groups, output_rows_per_group, input_rows_per_group,
                                              std::min(t_cap, 8)));
    }
    if (t_cap >= 9 && t_lo <= 32) {
        worst = std::max(
            worst, exl3::call_workspace_bytes(groups, output_rows_per_group, input_rows_per_group,
                                              std::min(t_cap, 32)));
    }
    // Check largest wide-64 chunk where split_k > 1 (at most total_nb * t_blocks < 128).
    const int total_nb = groups * (output_rows_per_group >> 7);
    if (t_cap > 32 && total_nb < 128) {
        const int max_tb = (127 / total_nb);
        if (max_tb >= 1) {
            const int t_sk = std::clamp(max_tb * 64, std::max(t_lo, 33), t_cap);
            worst = std::max(worst, exl3::call_workspace_bytes(groups, output_rows_per_group,
                                                               input_rows_per_group, t_sk));
        }
    }
    return worst;
}

std::size_t exl3_linear_workspace_capacity_bytes(std::int32_t output_rows, std::int32_t input_rows,
                                                 std::int32_t min_tokens, std::int32_t max_tokens) {
    return exl3_linear_grouped_workspace_capacity_bytes(1, output_rows, input_rows, min_tokens,
                                                        max_tokens);
}

void exl3_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena* workspace, cudaStream_t stream) {
    if (!valid_linear_policy(policy)) { throw std::invalid_argument("exl3 linear: unsupported policy"); }
    if (!infernix::exl3::is_exl3(weight.qtype)) { throw std::invalid_argument("exl3 linear: weight is not EXL3"); }
    if (weight.scales == nullptr || weight.qhigh == nullptr || weight.qdata == nullptr) {
        throw std::invalid_argument("exl3 linear: weight planes are missing");
    }
    exl3::dispatch_typed(x, weight, out, workspace, stream);
}

void exl3_dispatch_grouped(const Tensor& x, std::span<const Weight> weights, Tensor& out,
                           LinearPolicy policy, WorkspaceArena* workspace, cudaStream_t stream) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("exl3 linear_grouped: unsupported policy");
    }
    exl3::dispatch_grouped_typed(x, weights, out, workspace, stream);
}

} // namespace infernix::ops::detail
