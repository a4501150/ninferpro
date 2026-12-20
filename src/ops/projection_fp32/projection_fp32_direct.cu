#include "infernix/ops/projection_fp32.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

__host__ __device__ __forceinline__ bool is_aligned(const void* p, std::uintptr_t align) {
    return (reinterpret_cast<std::uintptr_t>(p) & (align - 1)) == 0;
}

// Narrow-T (1 <= T <= 8) vectorized row-parallel GEMV with optional deterministic Split-K.
// Grid: (n, split_k). Each CTA processes K4-slice [i_begin, i_end) for row `blockIdx.x` across
// all T columns simultaneously, reading W[row, :] once via 16-byte float4 loads.
template <int kThreads, int kMaxT, bool kSplitK>
__global__ __launch_bounds__(kThreads) void projection_f32_narrow_vec4_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    int k, int n, int t_count, int split_k) {
    constexpr int kWarps = kThreads / 32;
    pdl::enter_streaming();
    const int row        = static_cast<int>(blockIdx.x);
    if (row >= n) { return; }

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int s_idx = kSplitK ? static_cast<int>(blockIdx.y) : 0;

    const int k4      = k >> 2;
    const int i_begin = kSplitK ? (k4 * s_idx) / split_k : 0;
    const int i_end   = kSplitK ? (k4 * (s_idx + 1)) / split_k : k4;

    const float4* w4     = reinterpret_cast<const float4*>(w + static_cast<std::size_t>(row) * k);
    const uint2* x4_base = reinterpret_cast<const uint2*>(x);

    float acc[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) { acc[t] = 0.0F; }

    for (int i = i_begin + tid; i < i_end; i += kThreads) {
        const float4 wv = __ldg(w4 + i);
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (kMaxT == 1 || t < t_count) {
                const uint2 xv = __ldg(x4_base + static_cast<std::size_t>(t) * k4 + i);
                const float2 lo =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 hi =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                acc[t] = fmaf(wv.x, lo.x, acc[t]);
                acc[t] = fmaf(wv.y, lo.y, acc[t]);
                acc[t] = fmaf(wv.z, hi.x, acc[t]);
                acc[t] = fmaf(wv.w, hi.y, acc[t]);
            }
        }
    }

    __shared__ float warp_sums[kMaxT][kWarps];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        if (kMaxT == 1 || t < t_count) {
            float v = acc[t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
            }
            if (lane == 0) { warp_sums[t][warp] = v; }
        }
    }
    __syncthreads();

    if (warp == 0 && lane < t_count) {
        float total = 0.0F;
#pragma unroll
        for (int w_idx = 0; w_idx < kWarps; ++w_idx) { total += warp_sums[lane][w_idx]; }
        if constexpr (kSplitK) {
            out[(static_cast<std::size_t>(s_idx) * t_count + lane) * n + row] = total;
        } else {
            out[static_cast<std::size_t>(lane) * n + row] = total;
        }
    }
    pdl::trigger_dependents();
}

__global__ __launch_bounds__(256) void projection_f32_splitk_reduce_kernel(
    const float* __restrict__ partials, float* __restrict__ out, int total_nt, int split_k) {
    pdl::enter();
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_nt) { return; }
    float sum = 0.0F;
    for (int s = 0; s < split_k; ++s) {
        sum += partials[static_cast<std::size_t>(s) * total_nt + idx];
    }
    out[idx] = sum;
    pdl::trigger_dependents();
}

template <int kThreads, bool kSplitK>
void launch_narrow_vec4(const __nv_bfloat16* xp, const float* wp, float* dst, int k, int n, int t,
                        int split_k, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>(kSplitK ? split_k : 1));
    const pdl::LaunchConfig cfg{grid, dim3(kThreads), 0, stream};
    if (t == 1) {
        CUDA_CHECK(pdl::launch_consumer(cfg, projection_f32_narrow_vec4_kernel<kThreads, 1, kSplitK>,
                                        xp, wp, dst, k, n, 1, split_k));
    } else if (t <= 2) {
        CUDA_CHECK(pdl::launch_consumer(cfg, projection_f32_narrow_vec4_kernel<kThreads, 2, kSplitK>,
                                        xp, wp, dst, k, n, t, split_k));
    } else if (t <= 4) {
        CUDA_CHECK(pdl::launch_consumer(cfg, projection_f32_narrow_vec4_kernel<kThreads, 4, kSplitK>,
                                        xp, wp, dst, k, n, t, split_k));
    } else if (t <= 6) {
        CUDA_CHECK(pdl::launch_consumer(cfg, projection_f32_narrow_vec4_kernel<kThreads, 6, kSplitK>,
                                        xp, wp, dst, k, n, t, split_k));
    } else {
        CUDA_CHECK(pdl::launch_consumer(cfg, projection_f32_narrow_vec4_kernel<kThreads, 8, kSplitK>,
                                        xp, wp, dst, k, n, t, split_k));
    }
}

// Exact 3-term BF16 decomposition of 4 FP32 weights: b0 + b1 + b2 reproduces w to <= 0.5 ULP of
// FP32 (8 + 8 + 8 = 24 significand bits), enabling full-precision SM120a BF16 Tensor Core MMA.
__device__ __forceinline__ void split_f32x4_to_bf16x3(float4 wv, uint2& b0, uint2& b1, uint2& b2) {
    const __nv_bfloat162 p0_lo = __float22bfloat162_rn(make_float2(wv.x, wv.y));
    const __nv_bfloat162 p0_hi = __float22bfloat162_rn(make_float2(wv.z, wv.w));
    const float2 f0_lo         = __bfloat1622float2(p0_lo);
    const float2 f0_hi         = __bfloat1622float2(p0_hi);
    const float2 r1_lo         = make_float2(wv.x - f0_lo.x, wv.y - f0_lo.y);
    const float2 r1_hi         = make_float2(wv.z - f0_hi.x, wv.w - f0_hi.y);

    const __nv_bfloat162 p1_lo = __float22bfloat162_rn(r1_lo);
    const __nv_bfloat162 p1_hi = __float22bfloat162_rn(r1_hi);
    const float2 f1_lo         = __bfloat1622float2(p1_lo);
    const float2 f1_hi         = __bfloat1622float2(p1_hi);
    const float2 r2_lo         = make_float2(r1_lo.x - f1_lo.x, r1_lo.y - f1_lo.y);
    const float2 r2_hi         = make_float2(r1_hi.x - f1_hi.x, r1_hi.y - f1_hi.y);

    const __nv_bfloat162 p2_lo = __float22bfloat162_rn(r2_lo);
    const __nv_bfloat162 p2_hi = __float22bfloat162_rn(r2_hi);

    b0 = make_uint2(*reinterpret_cast<const unsigned*>(&p0_lo),
                    *reinterpret_cast<const unsigned*>(&p0_hi));
    b1 = make_uint2(*reinterpret_cast<const unsigned*>(&p1_lo),
                    *reinterpret_cast<const unsigned*>(&p1_hi));
    b2 = make_uint2(*reinterpret_cast<const unsigned*>(&p2_lo),
                    *reinterpret_cast<const unsigned*>(&p2_hi));
}

// Wide-T (T > 8, K % 8 == 0, 16-byte aligned) 3-term BF16 Tensor Core MMA kernel with double-
// buffered cp.async X staging, bank-conflict-free XOR swizzling, and optional deterministic Split-K.
// Grid: (ceil(n/kBM), ceil(t/kBN), split_k).
template <int kBM, int kBN, int kWarpsM, int kWarpsN, bool kSplitK>
__global__ __launch_bounds__(kWarpsM * kWarpsN * 32) void projection_f32_wide_tc_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    int k, int n, int t_count, int split_k) {
    constexpr int kBK         = 32;
    constexpr int kThreads    = kWarpsM * kWarpsN * 32;
    constexpr int kWarpM      = kBM / kWarpsM;
    constexpr int kWarpN      = kBN / kWarpsN;
    constexpr int kMTiles     = kWarpM / 16;
    constexpr int kNTiles     = kWarpN / 8;
    constexpr int kNTiles2    = kWarpN / 16;
    constexpr int kWPerThread = (kBM * (kBK / 8)) / kThreads;
    constexpr int kXPerThread = (kBN * (kBK / 8)) / kThreads;
    static_assert((kBM * (kBK / 8)) % kThreads == 0);
    static_assert((kBN * (kBK / 8)) % kThreads == 0);
    static_assert(kWarpM % 16 == 0 && kWarpN % 16 == 0);

    __shared__ alignas(16) __nv_bfloat16 sx[2][kBN][kBK];
    __shared__ alignas(16) __nv_bfloat16 sw[2][3][kBM][kBK];

    const int n0    = static_cast<int>(blockIdx.x) * kBM;
    const int t0    = static_cast<int>(blockIdx.y) * kBN;
    const int s_idx = kSplitK ? static_cast<int>(blockIdx.z) : 0;

    const int k_tiles    = (k + kBK - 1) / kBK;
    const int tile_begin = kSplitK ? (k_tiles * s_idx) / split_k : 0;
    const int tile_end   = kSplitK ? (k_tiles * (s_idx + 1)) / split_k : k_tiles;
    if (tile_begin >= tile_end) { return; }

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = (warp / kWarpsN) * kWarpM;
    const int warp_n = (warp % kWarpsN) * kWarpN;

    float acc[kMTiles][kNTiles][4];
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kNTiles; ++ni) {
            acc[mi][ni][0] = 0.0F;
            acc[mi][ni][1] = 0.0F;
            acc[mi][ni][2] = 0.0F;
            acc[mi][ni][3] = 0.0F;
        }
    }

    auto issue_x = [&](int stage, int kb) {
#pragma unroll
        for (int u = 0; u < kXPerThread; ++u) {
            const int idx    = tid + u * kThreads;
            const int r      = idx >> 2;
            const int c      = idx & 3;
            const int swiz_c = c ^ ((r >> 1) & 3);
            const int tt     = t0 + r;
            const int kk     = kb + (c << 3);
            void* dst        = &sx[stage][r][swiz_c << 3];
            if (tt < t_count && kk < k) {
                cp_async<16, Cache::ca>(dst, x + static_cast<std::size_t>(tt) * k + kk);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        cp_commit();
    };

    float4 w_lo[kWPerThread];
    float4 w_hi[kWPerThread];

    auto prefetch_w = [&](int kb) {
#pragma unroll
        for (int u = 0; u < kWPerThread; ++u) {
            const int idx = tid + u * kThreads;
            const int r   = idx >> 2;
            const int c   = idx & 3;
            const int nn  = n0 + r;
            const int kk  = kb + (c << 3);
            if (nn < n && kk < k) {
                const float* p = w + static_cast<std::size_t>(nn) * k + kk;
                w_lo[u]        = __ldg(reinterpret_cast<const float4*>(p));
                w_hi[u]        = __ldg(reinterpret_cast<const float4*>(p + 4));
            } else {
                w_lo[u] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
                w_hi[u] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            }
        }
    };

    auto store_w = [&](int stage) {
#pragma unroll
        for (int u = 0; u < kWPerThread; ++u) {
            const int idx    = tid + u * kThreads;
            const int r      = idx >> 2;
            const int c      = idx & 3;
            const int swiz_c = c ^ ((r >> 1) & 3);
            uint2 b0_lo, b1_lo, b2_lo;
            uint2 b0_hi, b1_hi, b2_hi;
            split_f32x4_to_bf16x3(w_lo[u], b0_lo, b1_lo, b2_lo);
            split_f32x4_to_bf16x3(w_hi[u], b0_hi, b1_hi, b2_hi);
            *reinterpret_cast<uint4*>(&sw[stage][0][r][swiz_c << 3]) =
                make_uint4(b0_lo.x, b0_lo.y, b0_hi.x, b0_hi.y);
            *reinterpret_cast<uint4*>(&sw[stage][1][r][swiz_c << 3]) =
                make_uint4(b1_lo.x, b1_lo.y, b1_hi.x, b1_hi.y);
            *reinterpret_cast<uint4*>(&sw[stage][2][r][swiz_c << 3]) =
                make_uint4(b2_lo.x, b2_lo.y, b2_hi.x, b2_hi.y);
        }
    };

    // Prologue: load first tile into stage 0.
    issue_x(0, tile_begin * kBK);
    prefetch_w(tile_begin * kBK);
    store_w(0);
    cp_wait<0>();
    __syncthreads();

    const int num_tiles = tile_end - tile_begin;
    for (int iter = 0; iter < num_tiles; ++iter) {
        const int cur  = iter & 1;
        const int next = cur ^ 1;
        const bool has_next = (iter + 1) < num_tiles;
        if (has_next) {
            const int next_kb = (tile_begin + iter + 1) * kBK;
            issue_x(next, next_kb);
            prefetch_w(next_kb);
        }

#pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            const int c_base = ksub << 1;
            unsigned b_reg[kNTiles2][4];
#pragma unroll
            for (int ni2 = 0; ni2 < kNTiles2; ++ni2) {
                const int br = warp_n + (ni2 << 4) + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (c_base + ((lane >> 3) & 1)) ^ ((br >> 1) & 3);
                ldmatrix_x4(b_reg[ni2][0], b_reg[ni2][1], b_reg[ni2][2], b_reg[ni2][3],
                            smem_addr(&sx[cur][br][bc << 3]));
            }
#pragma unroll
            for (int term = 0; term < 3; ++term) {
#pragma unroll
                for (int mi = 0; mi < kMTiles; ++mi) {
                    const int ar = warp_m + (mi << 4) + (lane & 15);
                    const int ac = (c_base + (lane >> 4)) ^ ((ar >> 1) & 3);
                    unsigned a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, smem_addr(&sw[cur][term][ar][ac << 3]));
#pragma unroll
                    for (int ni2 = 0; ni2 < kNTiles2; ++ni2) {
                        const int n_lo = ni2 << 1;
                        const int n_hi = n_lo + 1;
                        mma_bf16(acc[mi][n_lo][0], acc[mi][n_lo][1], acc[mi][n_lo][2],
                                 acc[mi][n_lo][3], a0, a1, a2, a3, b_reg[ni2][0], b_reg[ni2][1]);
                        mma_bf16(acc[mi][n_hi][0], acc[mi][n_hi][1], acc[mi][n_hi][2],
                                 acc[mi][n_hi][3], a0, a1, a2, a3, b_reg[ni2][2], b_reg[ni2][3]);
                    }
                }
            }
        }

        if (has_next) {
            store_w(next);
            cp_wait<0>();
            __syncthreads();
        }
    }

    const int g  = lane >> 2;
    const int t2 = (lane & 3) << 1;
    const std::size_t split_base =
        kSplitK ? static_cast<std::size_t>(s_idx) * static_cast<std::size_t>(t_count) * n : 0U;

#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        const int r0 = n0 + warp_m + (mi << 4) + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < kNTiles; ++ni) {
            const int c0 = t0 + warp_n + (ni << 3) + t2;
            const int c1 = c0 + 1;
            if (r0 < n) {
                if (c0 < t_count) { out[split_base + static_cast<std::size_t>(c0) * n + r0] = acc[mi][ni][0]; }
                if (c1 < t_count) { out[split_base + static_cast<std::size_t>(c1) * n + r0] = acc[mi][ni][1]; }
            }
            if (r1 < n) {
                if (c0 < t_count) { out[split_base + static_cast<std::size_t>(c0) * n + r1] = acc[mi][ni][2]; }
                if (c1 < t_count) { out[split_base + static_cast<std::size_t>(c1) * n + r1] = acc[mi][ni][3]; }
            }
        }
    }
}

template <int kBM, int kBN, int kWarpsM, int kWarpsN>
void launch_wide_tc(const __nv_bfloat16* xp, const float* wp, float* op, int k, int n, int t,
                    WorkspaceArena* workspace, cudaStream_t stream) {
    const int gm         = (n + kBM - 1) / kBM;
    const int gn         = (t + kBN - 1) / kBN;
    const int base_ctas  = gm * gn;
    const int k_tiles    = (k + 31) / 32;
    int split_k          = 1;
    if (workspace != nullptr && base_ctas < 188 && k_tiles >= 16) {
        const std::size_t avail =
            workspace->capacity() > workspace->used() + 512U
                ? workspace->capacity() - workspace->used() - 512U
                : 0U;
        const std::size_t one_bytes =
            static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * sizeof(float);
        const int max_ws =
            one_bytes > 0 ? static_cast<int>(std::min<std::size_t>(16U, avail / one_bytes)) : 0;
        const int max_sk = std::min({16, k_tiles / 8, max_ws});
        const int target_ctas = base_ctas <= 32 ? 376 : 188;
        const int target      = (target_ctas + base_ctas - 1) / base_ctas;
        split_k               = std::clamp(target, 1, std::max(1, max_sk));
    }
    constexpr int kThreads = kWarpsM * kWarpsN * 32;
    if (split_k > 1) {
        auto scope             = workspace->scope();
        const int total_nt     = n * t;
        const std::size_t need = static_cast<std::size_t>(split_k) * total_nt * sizeof(float);
        float* partials        = static_cast<float*>(workspace->alloc_bytes(need).data);
        const dim3 grid(static_cast<unsigned>(gm), static_cast<unsigned>(gn),
                        static_cast<unsigned>(split_k));
        projection_f32_wide_tc_kernel<kBM, kBN, kWarpsM, kWarpsN, true>
            <<<grid, kThreads, 0, stream>>>(xp, wp, partials, k, n, t, split_k);
        projection_f32_splitk_reduce_kernel<<<(total_nt + 255) / 256, 256, 0, stream>>>(
            partials, op, total_nt, split_k);
    } else {
        const dim3 grid(static_cast<unsigned>(gm), static_cast<unsigned>(gn), 1U);
        projection_f32_wide_tc_kernel<kBM, kBN, kWarpsM, kWarpsN, false>
            <<<grid, kThreads, 0, stream>>>(xp, wp, op, k, n, t, 1);
    }
}

// Wide-T (T > 8) exact FP32 outer-product tiled GEMM fallback for unaligned K % 8 != 0 or pointers.
__global__ __launch_bounds__(256) void projection_f32_wide64_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    int k, int n, int t_count) {
    constexpr int kBM     = 64;
    constexpr int kBN     = 64;
    constexpr int kBK     = 16;
    constexpr int kStride = 66;

    __shared__ float sw[kBK][kStride];
    __shared__ float sx[kBK][kStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx  = tid & 15;
    const int ty  = tid >> 4;
    const int n0  = static_cast<int>(blockIdx.x) * kBM;
    const int t0  = static_cast<int>(blockIdx.y) * kBN;

    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int q = 0; q < 4; ++q) { acc[r][q] = 0.0F; }
    }

    const int load_row = tid >> 2;
    const int load_k4  = (tid & 3) << 2;
    const bool vec4_ok = ((k & 3) == 0) && is_aligned(w, 16) && is_aligned(x, 8);

    for (int kb = 0; kb < k; kb += kBK) {
        const int nn = n0 + load_row;
        const int tt = t0 + load_row;
        const int kk = kb + load_k4;

        if (vec4_ok && kk + 4 <= k) {
            if (nn < n) {
                const float4 wv = *reinterpret_cast<const float4*>(
                    w + static_cast<std::size_t>(nn) * k + kk);
                sw[load_k4 + 0][load_row] = wv.x;
                sw[load_k4 + 1][load_row] = wv.y;
                sw[load_k4 + 2][load_row] = wv.z;
                sw[load_k4 + 3][load_row] = wv.w;
            } else {
                sw[load_k4 + 0][load_row] = 0.0F;
                sw[load_k4 + 1][load_row] = 0.0F;
                sw[load_k4 + 2][load_row] = 0.0F;
                sw[load_k4 + 3][load_row] = 0.0F;
            }
            if (tt < t_count) {
                const uint2 xv = *reinterpret_cast<const uint2*>(
                    x + static_cast<std::size_t>(tt) * k + kk);
                const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                sx[load_k4 + 0][load_row] = lo.x;
                sx[load_k4 + 1][load_row] = lo.y;
                sx[load_k4 + 2][load_row] = hi.x;
                sx[load_k4 + 3][load_row] = hi.y;
            } else {
                sx[load_k4 + 0][load_row] = 0.0F;
                sx[load_k4 + 1][load_row] = 0.0F;
                sx[load_k4 + 2][load_row] = 0.0F;
                sx[load_k4 + 3][load_row] = 0.0F;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k_cur = kk + j;
                sw[load_k4 + j][load_row] =
                    (nn < n && k_cur < k) ? w[static_cast<std::size_t>(nn) * k + k_cur] : 0.0F;
                sx[load_k4 + j][load_row] =
                    (tt < t_count && k_cur < k)
                        ? __bfloat162float(x[static_cast<std::size_t>(tt) * k + k_cur])
                        : 0.0F;
            }
        }
        __syncthreads();

        const int steps = min(kBK, k - kb);
#pragma unroll
        for (int c = 0; c < kBK; ++c) {
            if (c >= steps) { break; }
            const float wr0 = sw[c][ty + 0];
            const float wr1 = sw[c][ty + 16];
            const float wr2 = sw[c][ty + 32];
            const float wr3 = sw[c][ty + 48];
            const float xq0 = sx[c][tx + 0];
            const float xq1 = sx[c][tx + 16];
            const float xq2 = sx[c][tx + 32];
            const float xq3 = sx[c][tx + 48];
            acc[0][0] = fmaf(wr0, xq0, acc[0][0]);
            acc[0][1] = fmaf(wr0, xq1, acc[0][1]);
            acc[0][2] = fmaf(wr0, xq2, acc[0][2]);
            acc[0][3] = fmaf(wr0, xq3, acc[0][3]);
            acc[1][0] = fmaf(wr1, xq0, acc[1][0]);
            acc[1][1] = fmaf(wr1, xq1, acc[1][1]);
            acc[1][2] = fmaf(wr1, xq2, acc[1][2]);
            acc[1][3] = fmaf(wr1, xq3, acc[1][3]);
            acc[2][0] = fmaf(wr2, xq0, acc[2][0]);
            acc[2][1] = fmaf(wr2, xq1, acc[2][1]);
            acc[2][2] = fmaf(wr2, xq2, acc[2][2]);
            acc[2][3] = fmaf(wr2, xq3, acc[2][3]);
            acc[3][0] = fmaf(wr3, xq0, acc[3][0]);
            acc[3][1] = fmaf(wr3, xq1, acc[3][1]);
            acc[3][2] = fmaf(wr3, xq2, acc[3][2]);
            acc[3][3] = fmaf(wr3, xq3, acc[3][3]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int nn = n0 + ty + r * 16;
        if (nn >= n) { continue; }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int tt = t0 + tx + q * 16;
            if (tt < t_count) {
                out[static_cast<std::size_t>(tt) * n + nn] = acc[r][q];
            }
        }
    }
}

// Wide-T small-N (N <= 32, T > 8) exact FP32 tiled GEMM: BM=16, BN=32, BK=32, 128 threads (8x16).
__global__ __launch_bounds__(128) void projection_f32_wide16x32_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    int k, int n, int t_count) {
    constexpr int kBM      = 16;
    constexpr int kBN      = 32;
    constexpr int kBK      = 32;
    constexpr int kWStride = 17;
    constexpr int kXStride = 33;

    __shared__ float sw[kBK][kWStride];
    __shared__ float sx[kBK][kXStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx  = tid & 15;
    const int ty  = tid >> 4;
    const int n0  = static_cast<int>(blockIdx.x) * kBM;
    const int t0  = static_cast<int>(blockIdx.y) * kBN;

    float a00 = 0.0F, a01 = 0.0F, a10 = 0.0F, a11 = 0.0F;
    const bool vec4_ok = ((k & 3) == 0) && is_aligned(w, 16) && is_aligned(x, 8);

    const int w_row = tid >> 3;
    const int w_k4  = (tid & 7) << 2;

    for (int kb = 0; kb < k; kb += kBK) {
        const int nn = n0 + w_row;
        const int kk = kb + w_k4;
        if (vec4_ok && kk + 4 <= k) {
            if (nn < n) {
                const float4 wv = *reinterpret_cast<const float4*>(
                    w + static_cast<std::size_t>(nn) * k + kk);
                sw[w_k4 + 0][w_row] = wv.x;
                sw[w_k4 + 1][w_row] = wv.y;
                sw[w_k4 + 2][w_row] = wv.z;
                sw[w_k4 + 3][w_row] = wv.w;
            } else {
                sw[w_k4 + 0][w_row] = 0.0F;
                sw[w_k4 + 1][w_row] = 0.0F;
                sw[w_k4 + 2][w_row] = 0.0F;
                sw[w_k4 + 3][w_row] = 0.0F;
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int tr = w_row + half * 16;
                const int tt = t0 + tr;
                if (tt < t_count) {
                    const uint2 xv = *reinterpret_cast<const uint2*>(
                        x + static_cast<std::size_t>(tt) * k + kk);
                    const float2 lo =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 hi =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    sx[w_k4 + 0][tr] = lo.x;
                    sx[w_k4 + 1][tr] = lo.y;
                    sx[w_k4 + 2][tr] = hi.x;
                    sx[w_k4 + 3][tr] = hi.y;
                } else {
                    sx[w_k4 + 0][tr] = 0.0F;
                    sx[w_k4 + 1][tr] = 0.0F;
                    sx[w_k4 + 2][tr] = 0.0F;
                    sx[w_k4 + 3][tr] = 0.0F;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k_cur = kk + j;
                sw[w_k4 + j][w_row] =
                    (nn < n && k_cur < k) ? w[static_cast<std::size_t>(nn) * k + k_cur] : 0.0F;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int tr = w_row + half * 16;
                    const int tt = t0 + tr;
                    sx[w_k4 + j][tr] =
                        (tt < t_count && k_cur < k)
                            ? __bfloat162float(x[static_cast<std::size_t>(tt) * k + k_cur])
                            : 0.0F;
                }
            }
        }
        __syncthreads();

        const int steps = min(kBK, k - kb);
#pragma unroll
        for (int c = 0; c < kBK; ++c) {
            if (c >= steps) { break; }
            const float wr0 = sw[c][ty];
            const float wr1 = sw[c][ty + 8];
            const float xq0 = sx[c][tx];
            const float xq1 = sx[c][tx + 16];
            a00             = fmaf(wr0, xq0, a00);
            a01             = fmaf(wr0, xq1, a01);
            a10             = fmaf(wr1, xq0, a10);
            a11             = fmaf(wr1, xq1, a11);
        }
        __syncthreads();
    }

    const int n_lo = n0 + ty;
    const int n_hi = n_lo + 8;
    const int t_lo = t0 + tx;
    const int t_hi = t_lo + 16;
    if (n_lo < n && t_lo < t_count) { out[static_cast<std::size_t>(t_lo) * n + n_lo] = a00; }
    if (n_lo < n && t_hi < t_count) { out[static_cast<std::size_t>(t_hi) * n + n_lo] = a01; }
    if (n_hi < n && t_lo < t_count) { out[static_cast<std::size_t>(t_lo) * n + n_hi] = a10; }
    if (n_hi < n && t_hi < t_count) { out[static_cast<std::size_t>(t_hi) * n + n_hi] = a11; }
}

// Scalar fallback for unaligned K or pointers when T <= 8.
__global__ __launch_bounds__(256) void projection_f32_narrow_scalar_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    int k, int n, int t_count) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float warp_sums[8][8];
    for (int t = 0; t < t_count; ++t) {
        float acc = 0.0F;
        for (int i = tid; i < k; i += 256) {
            acc = fmaf(w[static_cast<std::size_t>(row) * k + i],
                       __bfloat162float(x[static_cast<std::size_t>(t) * k + i]), acc);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFU, acc, off);
        }
        if (lane == 0) { warp_sums[t][warp] = acc; }
    }
    __syncthreads();
    if (warp == 0 && lane < t_count) {
        float total = 0.0F;
#pragma unroll
        for (int w_idx = 0; w_idx < 8; ++w_idx) { total += warp_sums[lane][w_idx]; }
        out[static_cast<std::size_t>(lane) * n + row] = total;
    }
}

} // namespace

void projection_fp32(const Tensor& x, const Tensor& weight, Tensor& out, cudaStream_t stream,
                     WorkspaceArena* workspace) {
    if (x.data == nullptr || x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[2] != 1 ||
        x.ne[3] != 1 || x.ne[0] <= 0 || x.ne[1] <= 0) {
        throw std::invalid_argument("projection_fp32: x must be contiguous BF16 [K, T]");
    }
    if (weight.data == nullptr || weight.dtype != DType::FP32 || !weight.is_contiguous() ||
        weight.ne[2] != 1 || weight.ne[3] != 1 || weight.ne[1] <= 0) {
        throw std::invalid_argument("projection_fp32: weight must be contiguous FP32 [K, N]");
    }
    if (out.data == nullptr || out.dtype != DType::FP32 || !out.is_contiguous() ||
        out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("projection_fp32: out must be contiguous FP32 [N, T]");
    }
    const int k = x.ne[0];
    const int t = x.ne[1];
    const int n = weight.ne[1];
    if (weight.ne[0] != k || out.ne[0] != n || out.ne[1] != t) {
        throw std::invalid_argument("projection_fp32: shape mismatch");
    }
    if (n <= 0 || t <= 0) { return; }

    const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
    const auto* wp = static_cast<const float*>(weight.data);
    auto* op       = static_cast<float*>(out.data);

    if (t <= 8) {
        const bool vec4_ok = ((k & 3) == 0) && is_aligned(wp, 16) && is_aligned(xp, 8);
        if (vec4_ok) {
            const int k4 = k >> 2;
            int split_k  = 1;
            if (workspace != nullptr && n < 188 && k4 >= 512) {
                const int max_sk = std::min(16, k4 / 128);
                const int target = (376 + n - 1) / n;
                split_k          = std::clamp(target, 1, max_sk);
            }
            if (split_k > 1) {
                auto scope             = workspace->scope();
                const int total_nt     = n * t;
                const std::size_t need = static_cast<std::size_t>(split_k) * total_nt * sizeof(float);
                float* partials        = static_cast<float*>(workspace->alloc_bytes(need).data);
                launch_narrow_vec4<256, true>(xp, wp, partials, k, n, t, split_k, stream);
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>((total_nt + 255) / 256)), dim3(256), 0, stream},
                    projection_f32_splitk_reduce_kernel, partials, op, total_nt, split_k));
            } else if (k >= 16384 && n <= 64) {
                launch_narrow_vec4<512, false>(xp, wp, op, k, n, t, 1, stream);
            } else {
                launch_narrow_vec4<256, false>(xp, wp, op, k, n, t, 1, stream);
            }
        } else {
            projection_f32_narrow_scalar_kernel<<<n, 256, 0, stream>>>(xp, wp, op, k, n, t);
        }
    } else if (((k & 7) == 0) && is_aligned(wp, 16) && is_aligned(xp, 16)) {
        if (n <= 32) {
            launch_wide_tc<32, 64, 1, 4>(xp, wp, op, k, n, t, workspace, stream);
        } else if (t >= 64) {
            launch_wide_tc<64, 128, 2, 4>(xp, wp, op, k, n, t, workspace, stream);
        } else {
            launch_wide_tc<64, 64, 2, 2>(xp, wp, op, k, n, t, workspace, stream);
        }
    } else if (n <= 32) {
        const dim3 grid((n + 15) / 16, (t + 31) / 32);
        projection_f32_wide16x32_kernel<<<grid, 128, 0, stream>>>(xp, wp, op, k, n, t);
    } else {
        const dim3 grid((n + 63) / 64, (t + 63) / 64);
        projection_f32_wide64_kernel<<<grid, 256, 0, stream>>>(xp, wp, op, k, n, t);
    }

    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("projection_fp32: ") + cudaGetErrorString(error));
    }
}

} // namespace infernix::ops
