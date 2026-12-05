#include "infernix/ops/recurrent_loop.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads       = 256;
constexpr int kNarrowMaxCols = 32;
constexpr int kGemmTileM     = 16;
constexpr int kGemmTileN     = 16;
constexpr int kGemmTileK     = 32;
constexpr int kBAddTileM     = 64;
constexpr int kBAddTileN     = 32;
constexpr int kBAddTileK     = 16;

std::size_t align256(std::size_t bytes) noexcept { return (bytes + 255U) / 256U * 256U; }

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("recurrent_loop ") + what + ": " +
                                 cudaGetErrorString(error));
    }
}

bool contiguous_1d(const Tensor& t, DType dtype, std::int32_t n) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.ne[0] == n &&
           t.ne[1] == 1 && t.ne[2] == 1 && t.ne[3] == 1;
}

bool contiguous_2d(const Tensor& t, DType dtype, std::int32_t r, std::int32_t c) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.ne[0] == r &&
           t.ne[1] == c && t.ne[2] == 1 && t.ne[3] == 1;
}

bool pitched_2d(const Tensor& t, std::int32_t r, std::int32_t c) {
    if (t.data == nullptr || (t.dtype != DType::BF16 && t.dtype != DType::FP32) || t.ne[0] != r ||
        t.ne[1] != c || t.ne[2] != 1 || t.ne[3] != 1) {
        return false;
    }
    const std::int64_t elem = t.dtype == DType::BF16 ? 2 : 4;
    if (t.nb[0] != elem) { return false; }
    if (c > 1 && (t.nb[1] < static_cast<std::int64_t>(r) * elem || (t.nb[1] % elem) != 0)) {
        return false;
    }
    return true;
}

std::int32_t column_stride_elems(const Tensor& t) noexcept {
    const std::int64_t elem = t.dtype == DType::BF16 ? 2 : 4;
    return t.ne[1] <= 1 ? t.ne[0] : static_cast<std::int32_t>(t.nb[1] / elem);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xFFFFFFFFU, v, off); }
    return __shfl_sync(0xFFFFFFFFU, v, 0);
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_sum(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0F;
        tot       = warp_sum(tot);
        if (threadIdx.x == 0) { smem[0] = tot; }
    }
    __syncthreads();
    return smem[0];
}

// Per-stream FP32 RMSNorm over BF16 input [S*H, T] -> FP32 out [S*H, T].
// Optionally writes rms_out [S, T] = sqrt(mean(x^2) + eps) and, when compute_inv_out_rms is true,
// writes inv_out_rms [S, T] = rsqrt(mean(out^2) + eps) for rms_match(ns, anchor).
// Grid: (S, T), Block: 256.
template <bool ComputeRmsOut, bool ComputeInvOutRms>
__global__ void __launch_bounds__(kThreads)
grouped_rmsnorm_bf16_to_f32_kernel(const bf16* __restrict__ x, const float* __restrict__ w,
                                   float* __restrict__ out, float* __restrict__ rms_out,
                                   float* __restrict__ inv_out_rms, int hidden, int streams,
                                   float eps) {
    __shared__ float smem[8];
    const int s          = static_cast<int>(blockIdx.x);
    const int t          = static_cast<int>(blockIdx.y);
    const int tid        = static_cast<int>(threadIdx.x);
    const std::size_t base =
        (static_cast<std::size_t>(t) * static_cast<std::size_t>(streams) + static_cast<std::size_t>(s)) *
        static_cast<std::size_t>(hidden);
    const bf16* xr  = x + base;
    const float* wr = w + static_cast<std::size_t>(s) * static_cast<std::size_t>(hidden);
    float* yr       = out + base;

    float ss = 0.0F;
    for (int i = tid; i < hidden; i += kThreads) {
        const float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    const float ms  = block_sum_256(ss, smem) / static_cast<float>(hidden) + eps;
    const float inv = rsqrtf(ms);
    if constexpr (ComputeRmsOut) {
        if (tid == 0) { rms_out[static_cast<std::size_t>(t) * streams + s] = sqrtf(ms); }
    }

    float out_ss = 0.0F;
    for (int i = tid; i < hidden; i += kThreads) {
        const float yv = __bfloat162float(xr[i]) * inv * wr[i];
        yr[i]          = yv;
        if constexpr (ComputeInvOutRms) { out_ss += yv * yv; }
    }
    if constexpr (ComputeInvOutRms) {
        const float out_ms = block_sum_256(out_ss, smem) / static_cast<float>(hidden) + eps;
        if (tid == 0) { inv_out_rms[static_cast<std::size_t>(t) * streams + s] = rsqrtf(out_ms); }
    }
}

// Narrow input projection: tmp[r, t] = sum_{k=0..K-1} X[k, t] * A[r * a_stride + k] (+ beta*tmp).
// Grid: (R, T), Block: 256. Deterministic fixed reduction order over k.
template <bool InputBf16, bool Accumulate>
__global__ void __launch_bounds__(kThreads)
proj_a_narrow_kernel(const void* __restrict__ x_raw, int x_ld, const float* __restrict__ a,
                     int a_ld, float* __restrict__ tmp, int K, int R) {
    __shared__ float smem[8];
    const int r     = static_cast<int>(blockIdx.x);
    const int t     = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    const float* ar = a + static_cast<std::size_t>(r) * static_cast<std::size_t>(a_ld);

    float sum = 0.0F;
    if constexpr (InputBf16) {
        const bf16* xr = static_cast<const bf16*>(x_raw) +
                         static_cast<std::size_t>(t) * static_cast<std::size_t>(x_ld);
        if ((K & 3) == 0 && (x_ld & 3) == 0 && (a_ld & 3) == 0) {
            const int k4       = K >> 2;
            const auto* ar4    = reinterpret_cast<const float4*>(ar);
            const auto* xr4    = reinterpret_cast<const uint2*>(xr);
            for (int i = tid; i < k4; i += kThreads) {
                const float4 av = ar4[i];
                const uint2 xv  = xr4[i];
                const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
                const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
                const float2 f01         = __bfloat1622float2(x01);
                const float2 f23         = __bfloat1622float2(x23);
                sum = fmaf(f01.x, av.x, sum);
                sum = fmaf(f01.y, av.y, sum);
                sum = fmaf(f23.x, av.z, sum);
                sum = fmaf(f23.y, av.w, sum);
            }
        } else {
            for (int k = tid; k < K; k += kThreads) { sum = fmaf(__bfloat162float(xr[k]), ar[k], sum); }
        }
    } else {
        const float* xr = static_cast<const float*>(x_raw) +
                          static_cast<std::size_t>(t) * static_cast<std::size_t>(x_ld);
        if ((K & 3) == 0 && (x_ld & 3) == 0 && (a_ld & 3) == 0) {
            const int k4    = K >> 2;
            const auto* ar4 = reinterpret_cast<const float4*>(ar);
            const auto* xr4 = reinterpret_cast<const float4*>(xr);
            for (int i = tid; i < k4; i += kThreads) {
                const float4 av = ar4[i];
                const float4 xv = xr4[i];
                sum = fmaf(xv.x, av.x, sum);
                sum = fmaf(xv.y, av.y, sum);
                sum = fmaf(xv.z, av.z, sum);
                sum = fmaf(xv.w, av.w, sum);
            }
        } else {
            for (int k = tid; k < K; k += kThreads) { sum = fmaf(xr[k], ar[k], sum); }
        }
    }

    const float tot = block_sum_256(sum, smem);
    if (tid == 0) {
        const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(R) + r;
        if constexpr (Accumulate) {
            tmp[idx] += tot;
        } else {
            tmp[idx] = tot;
        }
    }
}

// Low-rank wide input projection (e.g. R=16, T up to 512): each 256-thread CTA computes
// 4 consecutive columns for one rank r, reusing A[r, :] in registers while saturating all SMs.
// Grid: (R, (T + 3) / 4), Block: 256. Deterministic reduction order.
template <bool InputBf16, bool Accumulate>
__global__ void __launch_bounds__(kThreads)
proj_a_multi4_kernel(const void* __restrict__ x_raw, int x_ld, const float* __restrict__ a,
                     int a_ld, float* __restrict__ tmp, int K, int R, int T) {
    __shared__ float smem[4][8];
    const int r     = static_cast<int>(blockIdx.x);
    const int t0    = static_cast<int>(blockIdx.y) * 4;
    const int tid   = static_cast<int>(threadIdx.x);
    const float* ar = a + static_cast<std::size_t>(r) * static_cast<std::size_t>(a_ld);

    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
    const bool v1 = (t0 + 1) < T;
    const bool v2 = (t0 + 2) < T;
    const bool v3 = (t0 + 3) < T;

    if constexpr (InputBf16) {
        const bf16* x0 = static_cast<const bf16*>(x_raw) + static_cast<std::size_t>(t0) * x_ld;
        const bf16* x1 = v1 ? (x0 + x_ld) : x0;
        const bf16* x2 = v2 ? (x0 + 2U * static_cast<std::size_t>(x_ld)) : x0;
        const bf16* x3 = v3 ? (x0 + 3U * static_cast<std::size_t>(x_ld)) : x0;
        if ((K & 3) == 0 && (x_ld & 3) == 0 && (a_ld & 3) == 0) {
            const int k4    = K >> 2;
            const auto* ar4 = reinterpret_cast<const float4*>(ar);
            const auto* q0  = reinterpret_cast<const uint2*>(x0);
            const auto* q1  = reinterpret_cast<const uint2*>(x1);
            const auto* q2  = reinterpret_cast<const uint2*>(x2);
            const auto* q3  = reinterpret_cast<const uint2*>(x3);
            for (int i = tid; i < k4; i += kThreads) {
                const float4 av = ar4[i];
                auto dot4 = [](uint2 xv, float4 av_, float acc) -> float {
                    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    acc = fmaf(f01.x, av_.x, acc);
                    acc = fmaf(f01.y, av_.y, acc);
                    acc = fmaf(f23.x, av_.z, acc);
                    acc = fmaf(f23.y, av_.w, acc);
                    return acc;
                };
                s0 = dot4(q0[i], av, s0);
                if (v1) { s1 = dot4(q1[i], av, s1); }
                if (v2) { s2 = dot4(q2[i], av, s2); }
                if (v3) { s3 = dot4(q3[i], av, s3); }
            }
        } else {
            for (int k = tid; k < K; k += kThreads) {
                const float av = ar[k];
                s0             = fmaf(__bfloat162float(x0[k]), av, s0);
                if (v1) { s1 = fmaf(__bfloat162float(x1[k]), av, s1); }
                if (v2) { s2 = fmaf(__bfloat162float(x2[k]), av, s2); }
                if (v3) { s3 = fmaf(__bfloat162float(x3[k]), av, s3); }
            }
        }
    } else {
        const float* x0 = static_cast<const float*>(x_raw) + static_cast<std::size_t>(t0) * x_ld;
        const float* x1 = v1 ? (x0 + x_ld) : x0;
        const float* x2 = v2 ? (x0 + 2U * static_cast<std::size_t>(x_ld)) : x0;
        const float* x3 = v3 ? (x0 + 3U * static_cast<std::size_t>(x_ld)) : x0;
        for (int k = tid; k < K; k += kThreads) {
            const float av = ar[k];
            s0             = fmaf(x0[k], av, s0);
            if (v1) { s1 = fmaf(x1[k], av, s1); }
            if (v2) { s2 = fmaf(x2[k], av, s2); }
            if (v3) { s3 = fmaf(x3[k], av, s3); }
        }
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    s0             = warp_sum(s0);
    s1             = warp_sum(s1);
    s2             = warp_sum(s2);
    s3             = warp_sum(s3);
    if (lane == 0) {
        smem[0][warp] = s0;
        smem[1][warp] = s1;
        smem[2][warp] = s2;
        smem[3][warp] = s3;
    }
    __syncthreads();
    if (warp < 4) {
        float tot = (lane < 8) ? smem[warp][lane] : 0.0F;
        tot       = warp_sum(tot);
        const int gt = t0 + warp;
        if (lane == 0 && gt < T) {
            const std::size_t idx = static_cast<std::size_t>(gt) * static_cast<std::size_t>(R) + r;
            if constexpr (Accumulate) {
                tmp[idx] += tot;
            } else {
                tmp[idx] = tot;
            }
        }
    }
}

// Wide tiled FP32 GEMM for higher-rank input projection (R >= 32, T > 32):
//   tmp[r, t] = sum_{k=0..K-1} A[r * a_ld + k] * X[t * x_ld + k]  (+ tmp if Accumulate)
// Tile: BM=16 (R), BN=16 (T), BK=32 (K). Block: 256 threads (16x16), 1 output per thread.
// Grid: ((R + 15) / 16, (T + 15) / 16). Deterministic k=0..K-1 accumulation order.
template <bool InputBf16, bool Accumulate>
__global__ void __launch_bounds__(kThreads)
proj_a_tiled_kernel(const void* __restrict__ x_raw, int x_ld, const float* __restrict__ a,
                    int a_ld, float* __restrict__ tmp, int K, int R, int T) {
    __shared__ float sA[kGemmTileM][kGemmTileK + 1];
    __shared__ float sX[kGemmTileN][kGemmTileK + 1];

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int r0  = static_cast<int>(blockIdx.x) * kGemmTileM;
    const int t0  = static_cast<int>(blockIdx.y) * kGemmTileN;

    const int out_r = tid & 15; // 0..15
    const int out_t = tid >> 4; // 0..15
    float acc       = 0.0F;

    for (int k0 = 0; k0 < K; k0 += kGemmTileK) {
        // Load sA[16][32]: 512 elements with 256 threads -> 2 elements/thread, contiguous in k.
        {
            const int row = tid >> 4; // 0..15
            const int col = tid & 15; // 0..15 (loads col and col+16)
            const int gr  = r0 + row;
            const int gk0 = k0 + col;
            const int gk1 = k0 + col + 16;
            const float* ar =
                (gr < R) ? (a + static_cast<std::size_t>(gr) * static_cast<std::size_t>(a_ld))
                         : nullptr;
            sA[row][col]      = (ar != nullptr && gk0 < K) ? ar[gk0] : 0.0F;
            sA[row][col + 16] = (ar != nullptr && gk1 < K) ? ar[gk1] : 0.0F;
        }
        // Load sX[16][32]: 512 elements with 256 threads -> 2 elements/thread, contiguous in k.
        {
            const int row = tid >> 4; // 0..15 -> local t
            const int col = tid & 15; // 0..15 -> local k (col and col+16)
            const int gt  = t0 + row;
            const int gk0 = k0 + col;
            const int gk1 = k0 + col + 16;
            if (gt < T) {
                if constexpr (InputBf16) {
                    const bf16* xr = static_cast<const bf16*>(x_raw) +
                                     static_cast<std::size_t>(gt) * static_cast<std::size_t>(x_ld);
                    sX[row][col]      = (gk0 < K) ? __bfloat162float(xr[gk0]) : 0.0F;
                    sX[row][col + 16] = (gk1 < K) ? __bfloat162float(xr[gk1]) : 0.0F;
                } else {
                    const float* xr = static_cast<const float*>(x_raw) +
                                      static_cast<std::size_t>(gt) * static_cast<std::size_t>(x_ld);
                    sX[row][col]      = (gk0 < K) ? xr[gk0] : 0.0F;
                    sX[row][col + 16] = (gk1 < K) ? xr[gk1] : 0.0F;
                }
            } else {
                sX[row][col]      = 0.0F;
                sX[row][col + 16] = 0.0F;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kGemmTileK; ++kk) {
            acc = fmaf(sA[out_r][kk], sX[out_t][kk], acc);
        }
        __syncthreads();
    }

    const int gr = r0 + out_r;
    const int gt = t0 + out_t;
    if (gr < R && gt < T) {
        const std::size_t idx = static_cast<std::size_t>(gt) * static_cast<std::size_t>(R) + gr;
        if constexpr (Accumulate) { tmp[idx] += acc; } else { tmp[idx] = acc; }
    }
}

// Narrow output projection and accumulate: y[n, t] += sum_r tmp[r, t] * B[r * N + n].
// Coalesced along n. Grid: ((N + 255) / 256, T), Block: 256.
template <bool OutBf16>
__global__ void __launch_bounds__(kThreads)
proj_b_add_narrow_kernel(const float* __restrict__ tmp, const float* __restrict__ b,
                         void* __restrict__ y_raw, int y_ld, int N, int R) {
    const int n = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (n >= N) { return; }

    const float* tr = tmp + static_cast<std::size_t>(t) * static_cast<std::size_t>(R);
    float acc       = 0.0F;
    for (int r = 0; r < R; ++r) {
        acc = fmaf(tr[r], b[static_cast<std::size_t>(r) * static_cast<std::size_t>(N) + n], acc);
    }

    const std::size_t y_idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(y_ld) + n;
    if constexpr (OutBf16) {
        bf16* yr  = static_cast<bf16*>(y_raw);
        yr[y_idx] = __float2bfloat16_rn(__bfloat162float(yr[y_idx]) + acc);
    } else {
        float* yr = static_cast<float*>(y_raw);
        yr[y_idx] += acc;
    }
}

// Wide tiled FP32 GEMM for output projection:
//   If WriteRawF32: out_f32[n, t] = sum_r B[r * N + n] * tmp[t * R + r]
//   Else if OutBf16: y_bf16[n, t] = bf16(float(y_bf16[n, t]) + sum_r ...)
//   Else:            y_f32[n, t] += sum_r ...
// Tile: BM=64 (N), BN=32 (T), BK=16 (R). Block: 256 threads (32x8), each computes (2, 4) outputs.
// Grid: ((N + 63) / 64, (T + 31) / 32). Coalesced on B, tmp, and Y.
template <bool WriteRawF32, bool OutBf16>
__global__ void __launch_bounds__(kThreads)
proj_b_tiled_kernel(const float* __restrict__ tmp, const float* __restrict__ b,
                    void* __restrict__ y_raw, int y_ld, int N, int R, int T) {
    __shared__ float sB[kBAddTileK][kBAddTileM + 1];
    __shared__ float sT[kBAddTileK][kBAddTileN + 1];

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int n0  = static_cast<int>(blockIdx.x) * kBAddTileM;
    const int t0  = static_cast<int>(blockIdx.y) * kBAddTileN;

    const int lane_n = tid & 31;       // 0..31 (computes lane_n and lane_n + 32)
    const int warp_t = (tid >> 5) * 4; // 0, 4, ..., 28

    float acc0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float acc1[4] = {0.0F, 0.0F, 0.0F, 0.0F};

    for (int r0 = 0; r0 < R; r0 += kBAddTileK) {
        // Load sB[16][64]: 1024 floats with 256 threads -> 4 floats/thread, coalesced in n.
        {
            const int ln = tid & 63;       // 0..63
            const int lr = tid >> 6;       // 0..3 (loads lr, lr+4, lr+8, lr+12)
            const int gn = n0 + ln;
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int rr = lr + step * 4;
                const int gr = r0 + rr;
                sB[rr][ln]   = (gr < R && gn < N)
                                   ? b[static_cast<std::size_t>(gr) * static_cast<std::size_t>(N) + gn]
                                   : 0.0F;
            }
        }
        // Load sT[16][32]: 512 floats with 256 threads -> 2 floats/thread, coalesced in r.
        {
            const int lr  = tid & 15; // 0..15
            const int lt0 = tid >> 4; // 0..15 (loads lt0 and lt0 + 16)
            const int gr  = r0 + lr;
            const int gt0 = t0 + lt0;
            const int gt1 = gt0 + 16;
            sT[lr][lt0] =
                (gr < R && gt0 < T)
                    ? tmp[static_cast<std::size_t>(gt0) * static_cast<std::size_t>(R) + gr]
                    : 0.0F;
            sT[lr][lt0 + 16] =
                (gr < R && gt1 < T)
                    ? tmp[static_cast<std::size_t>(gt1) * static_cast<std::size_t>(R) + gr]
                    : 0.0F;
        }
        __syncthreads();

#pragma unroll
        for (int rr = 0; rr < kBAddTileK; ++rr) {
            const float bv0 = sB[rr][lane_n];
            const float bv1 = sB[rr][lane_n + 32];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float tv = sT[rr][warp_t + j];
                acc0[j]        = fmaf(bv0, tv, acc0[j]);
                acc1[j]        = fmaf(bv1, tv, acc1[j]);
            }
        }
        __syncthreads();
    }

    const int gn0 = n0 + lane_n;
    const int gn1 = gn0 + 32;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gt = t0 + warp_t + j;
        if (gt >= T) { continue; }
        const std::size_t col_base = static_cast<std::size_t>(gt) * static_cast<std::size_t>(y_ld);
        if (gn0 < N) {
            if constexpr (WriteRawF32) {
                static_cast<float*>(y_raw)[col_base + gn0] = acc0[j];
            } else if constexpr (OutBf16) {
                bf16* yr            = static_cast<bf16*>(y_raw);
                yr[col_base + gn0] = __float2bfloat16_rn(__bfloat162float(yr[col_base + gn0]) + acc0[j]);
            } else {
                static_cast<float*>(y_raw)[col_base + gn0] += acc0[j];
            }
        }
        if (gn1 < N) {
            if constexpr (WriteRawF32) {
                static_cast<float*>(y_raw)[col_base + gn1] = acc1[j];
            } else if constexpr (OutBf16) {
                bf16* yr            = static_cast<bf16*>(y_raw);
                yr[col_base + gn1] = __float2bfloat16_rn(__bfloat162float(yr[col_base + gn1]) + acc1[j]);
            } else {
                static_cast<float*>(y_raw)[col_base + gn1] += acc1[j];
            }
        }
    }
}

// WorkspaceEntry fused narrow combine (computes delta = B @ tmp on the fly) or wide combine
// (reads precomputed delta [hc_dim, nt]).
//   s_hat = ns * rms_a * (inv_ns_rms ? inv_ns_rms : 1)
//   out   = bf16(anchor + gs_eff * (s_hat - anchor) + gm_eff * delta)
// Grid: ((hc_dim + 255) / 256, nt), Block: 256.
template <bool HasPrecomputedDelta, bool UseInvNsRms>
__global__ void __launch_bounds__(kThreads)
workspace_combine_kernel(const bf16* __restrict__ anchor, const float* __restrict__ ns,
                         const float* __restrict__ rms_a, const float* __restrict__ inv_ns_rms,
                         const float* __restrict__ tmp_or_delta, const float* __restrict__ entry_b,
                         const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                         bf16* __restrict__ out, int hidden, int streams, int hc_dim, int rank) {
    const int j = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (j >= hc_dim) { return; }

    const int s           = j / hidden;
    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(hc_dim) + j;
    const float a         = __bfloat162float(anchor[idx]);
    float scale           = rms_a[static_cast<std::size_t>(t) * streams + s];
    if constexpr (UseInvNsRms) { scale *= inv_ns_rms[static_cast<std::size_t>(t) * streams + s]; }
    const float s_hat = ns[idx] * scale;

    float delta = 0.0F;
    if constexpr (HasPrecomputedDelta) {
        delta = tmp_or_delta[idx];
    } else {
        const float* tr = tmp_or_delta + static_cast<std::size_t>(t) * static_cast<std::size_t>(rank);
        for (int r = 0; r < rank; ++r) {
            delta = fmaf(tr[r],
                         entry_b[static_cast<std::size_t>(r) * static_cast<std::size_t>(hc_dim) + j],
                         delta);
        }
    }

    const float res = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
    out[idx]        = __float2bfloat16_rn(res);
}

// CrossPassMixer combine (narrow fused or wide precomputed delta):
//   out = bf16(x + dk_eff * x + g_eff * delta)
// Grid: ((hc_dim + 255) / 256, nt), Block: 256.
template <bool HasPrecomputedDelta>
__global__ void __launch_bounds__(kThreads)
mixer_combine_kernel(const bf16* x, const float* __restrict__ tmp_or_delta,
                     const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                     const float* __restrict__ dk_eff, bf16* out, int hc_dim,
                     int rank) {
    const int j = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (j >= hc_dim) { return; }

    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(hc_dim) + j;
    const float xv        = __bfloat162float(x[idx]);
    float delta           = 0.0F;
    if constexpr (HasPrecomputedDelta) {
        delta = tmp_or_delta[idx];
    } else {
        const float* tr = tmp_or_delta + static_cast<std::size_t>(t) * static_cast<std::size_t>(rank);
        for (int r = 0; r < rank; ++r) {
            delta = fmaf(tr[r],
                         mix_b[static_cast<std::size_t>(r) * static_cast<std::size_t>(hc_dim) + j],
                         delta);
        }
    }

    const float res = xv + dk_eff[j] * xv + g_eff[j] * delta;
    out[idx]        = __float2bfloat16_rn(res);
}

// Ratio-preserving LoopCD-Hidden kernel.
// Global RMS mode: grid(1, T), seg_len = S*H.
// Per-stream RMS mode: grid(S, T), seg_len = H.
__global__ void __launch_bounds__(kThreads)
loop_cd_hidden_kernel(const bf16* cur, const bf16* __restrict__ ref,
                      bf16* out, float omega, int seg_len, int num_segs, float eps) {
    __shared__ float smem_c[8];
    __shared__ float smem_b[8];
    const int seg = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t base =
        (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_segs) + static_cast<std::size_t>(seg)) *
        static_cast<std::size_t>(seg_len);

    const bf16* cr = cur + base;
    const bf16* rr = ref + base;
    bf16* yr       = out + base;

    float sc = 0.0F;
    float sb = 0.0F;
    for (int i = tid; i < seg_len; i += kThreads) {
        const float cv = __bfloat162float(cr[i]);
        const float bv = cv + omega * (cv - __bfloat162float(rr[i]));
        sc += cv * cv;
        sb += bv * bv;
    }
    const float sum_c = block_sum_256(sc, smem_c);
    const float sum_b = block_sum_256(sb, smem_b);
    const float scale =
        sqrtf(sum_c / static_cast<float>(seg_len) + eps) *
        rsqrtf(sum_b / static_cast<float>(seg_len) + eps);

    for (int i = tid; i < seg_len; i += kThreads) {
        const float cv = __bfloat162float(cr[i]);
        const float bv = cv + omega * (cv - __bfloat162float(rr[i]));
        yr[i]          = __float2bfloat16_rn(bv * scale);
    }
}

void launch_proj_a(const void* x, int x_ld, bool x_is_bf16, const float* a, int a_ld, float* tmp,
                   int K, int R, int nt, bool accumulate, cudaStream_t stream) {
    if (nt <= kNarrowMaxCols) {
        const dim3 grid(static_cast<unsigned>(R), static_cast<unsigned>(nt));
        if (x_is_bf16) {
            if (accumulate) {
                proj_a_narrow_kernel<true, true><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R);
            } else {
                proj_a_narrow_kernel<true, false><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R);
            }
        } else {
            if (accumulate) {
                proj_a_narrow_kernel<false, true><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R);
            } else {
                proj_a_narrow_kernel<false, false><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R);
            }
        }
    } else if (R < 32) {
        const dim3 grid(static_cast<unsigned>(R), static_cast<unsigned>((nt + 3) / 4));
        if (x_is_bf16) {
            if (accumulate) {
                proj_a_multi4_kernel<true, true><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R, nt);
            } else {
                proj_a_multi4_kernel<true, false><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R, nt);
            }
        } else {
            if (accumulate) {
                proj_a_multi4_kernel<false, true><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R, nt);
            } else {
                proj_a_multi4_kernel<false, false><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R, nt);
            }
        }
    } else {
        const dim3 grid(static_cast<unsigned>((R + kGemmTileM - 1) / kGemmTileM),
                        static_cast<unsigned>((nt + kGemmTileN - 1) / kGemmTileN));
        if (x_is_bf16) {
            if (accumulate) {
                proj_a_tiled_kernel<true, true><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R, nt);
            } else {
                proj_a_tiled_kernel<true, false><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R, nt);
            }
        } else {
            if (accumulate) {
                proj_a_tiled_kernel<false, true><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R, nt);
            } else {
                proj_a_tiled_kernel<false, false><<<grid, kThreads, 0, stream>>>(x, x_ld, a, a_ld, tmp, K, R, nt);
            }
        }
    }
    check_launch("proj_a");
}

void launch_proj_b_add(const float* tmp, const float* b, void* y, int y_ld, bool y_is_bf16, int N,
                       int R, int nt, cudaStream_t stream) {
    if (nt <= kNarrowMaxCols || N <= 128) {
        const dim3 grid(static_cast<unsigned>((N + kThreads - 1) / kThreads),
                        static_cast<unsigned>(nt));
        if (y_is_bf16) {
            proj_b_add_narrow_kernel<true><<<grid, kThreads, 0, stream>>>(tmp, b, y, y_ld, N, R);
        } else {
            proj_b_add_narrow_kernel<false><<<grid, kThreads, 0, stream>>>(tmp, b, y, y_ld, N, R);
        }
    } else {
        const dim3 grid(static_cast<unsigned>((N + kBAddTileM - 1) / kBAddTileM),
                        static_cast<unsigned>((nt + kBAddTileN - 1) / kBAddTileN));
        if (y_is_bf16) {
            proj_b_tiled_kernel<false, true><<<grid, kThreads, 0, stream>>>(tmp, b, y, y_ld, N, R, nt);
        } else {
            proj_b_tiled_kernel<false, false><<<grid, kThreads, 0, stream>>>(tmp, b, y, y_ld, N, R, nt);
        }
    }
    check_launch("proj_b_add");
}

} // namespace

std::size_t recurrent_workspace_entry_workspace_bytes(std::int32_t streams, std::int32_t hidden,
                                                      std::int32_t rank, std::int32_t max_tokens) {
    require(streams > 0 && hidden > 0 && rank > 0 && max_tokens > 0,
            "recurrent_workspace_entry_workspace_bytes", "dimensions must be positive");
    const std::size_t nt     = static_cast<std::size_t>(std::min(max_tokens, kRecurrentLoopChunkTokens));
    const std::size_t hc_dim = static_cast<std::size_t>(streams) * static_cast<std::size_t>(hidden);
    // ns [hc_dim, nt], na [hc_dim, nt] (reused as delta on wide calls), rms_a [S, nt],
    // inv_ns_rms [S, nt], tmp [rank, nt].
    return 2U * align256(hc_dim * nt * sizeof(float)) +
           2U * align256(static_cast<std::size_t>(streams) * nt * sizeof(float)) +
           align256(static_cast<std::size_t>(rank) * nt * sizeof(float));
}

std::size_t recurrent_cross_pass_mixer_workspace_bytes(std::int32_t streams, std::int32_t hidden,
                                                       std::int32_t rank, std::int32_t max_tokens) {
    require(streams > 0 && hidden > 0 && rank > 0 && max_tokens > 0,
            "recurrent_cross_pass_mixer_workspace_bytes", "dimensions must be positive");
    const std::size_t nt     = static_cast<std::size_t>(std::min(max_tokens, kRecurrentLoopChunkTokens));
    const std::size_t hc_dim = static_cast<std::size_t>(streams) * static_cast<std::size_t>(hidden);
    // u [hc_dim, nt], delta [hc_dim, nt] (wide path), tmp [rank, nt].
    return 2U * align256(hc_dim * nt * sizeof(float)) +
           align256(static_cast<std::size_t>(rank) * nt * sizeof(float));
}

std::size_t lora_add_workspace_bytes(std::int32_t rank, std::int32_t max_tokens) {
    require(rank > 0 && max_tokens > 0, "lora_add_workspace_bytes", "dimensions must be positive");
    const std::size_t nt = static_cast<std::size_t>(std::min(max_tokens, kRecurrentLoopChunkTokens));
    return align256(static_cast<std::size_t>(rank) * nt * sizeof(float));
}

void recurrent_workspace_entry(const Tensor& anchor, const Tensor& prev_state,
                               const Tensor& norm_s_w, const Tensor& norm_a_w,
                               const Tensor& entry_a, const Tensor& entry_b,
                               const Tensor& gs_eff, const Tensor& gm_eff,
                               std::int32_t streams, std::int32_t hidden, float eps,
                               bool mul_ref_rms, Tensor& out, WorkspaceArena& workspace,
                               cudaStream_t stream) {
    constexpr const char* kOp = "recurrent_workspace_entry";
    require(streams > 0 && hidden > 0 && eps > 0.0F, kOp, "invalid streams, hidden or eps");
    const std::int32_t hc_dim = streams * hidden;
    const std::int32_t T      = anchor.ne[1];
    const std::int32_t R      = entry_a.ne[1];
    require(T > 0 && R > 0, kOp, "empty tokens or rank");
    require(contiguous_2d(anchor, DType::BF16, hc_dim, T), kOp, "invalid anchor");
    require(contiguous_2d(prev_state, DType::BF16, hc_dim, T), kOp, "invalid prev_state");
    require(contiguous_2d(out, DType::BF16, hc_dim, T), kOp, "invalid out");
    require(contiguous_1d(norm_s_w, DType::FP32, hc_dim), kOp, "invalid norm_s_w");
    require(contiguous_1d(norm_a_w, DType::FP32, hc_dim), kOp, "invalid norm_a_w");
    require(contiguous_2d(entry_a, DType::FP32, 2 * hc_dim, R), kOp, "invalid entry_a");
    require(contiguous_2d(entry_b, DType::FP32, hc_dim, R), kOp, "invalid entry_b");
    require(contiguous_1d(gs_eff, DType::FP32, hc_dim), kOp, "invalid gs_eff");
    require(contiguous_1d(gm_eff, DType::FP32, hc_dim), kOp, "invalid gm_eff");

    auto scope              = workspace.scope();
    const std::int32_t chunk = std::min(T, kRecurrentLoopChunkTokens);
    Tensor ns               = workspace.alloc(DType::FP32, {hc_dim, chunk});
    Tensor na               = workspace.alloc(DType::FP32, {hc_dim, chunk});
    Tensor rms_a            = workspace.alloc(DType::FP32, {streams, chunk});
    Tensor inv_ns_rms       = mul_ref_rms ? Tensor{} : workspace.alloc(DType::FP32, {streams, chunk});
    Tensor tmp              = workspace.alloc(DType::FP32, {R, chunk});

    const auto* anchor_base = static_cast<const bf16*>(anchor.data);
    const auto* prev_base   = static_cast<const bf16*>(prev_state.data);
    auto* out_base          = static_cast<bf16*>(out.data);
    const auto* ea_ptr      = static_cast<const float*>(entry_a.data);
    const auto* eb_ptr      = static_cast<const float*>(entry_b.data);

    for (std::int32_t t0 = 0; t0 < T; t0 += chunk) {
        const std::int32_t nt = std::min(chunk, T - t0);
        const std::size_t off = static_cast<std::size_t>(t0) * static_cast<std::size_t>(hc_dim);
        const bf16* a_ptr     = anchor_base + off;
        const bf16* s_ptr     = prev_base + off;
        bf16* o_ptr           = out_base + off;

        const dim3 norm_grid(static_cast<unsigned>(streams), static_cast<unsigned>(nt));
        if (mul_ref_rms) {
            grouped_rmsnorm_bf16_to_f32_kernel<false, false><<<norm_grid, kThreads, 0, stream>>>(
                s_ptr, static_cast<const float*>(norm_s_w.data), static_cast<float*>(ns.data),
                nullptr, nullptr, hidden, streams, eps);
        } else {
            grouped_rmsnorm_bf16_to_f32_kernel<false, true><<<norm_grid, kThreads, 0, stream>>>(
                s_ptr, static_cast<const float*>(norm_s_w.data), static_cast<float*>(ns.data),
                nullptr, static_cast<float*>(inv_ns_rms.data), hidden, streams, eps);
        }
        grouped_rmsnorm_bf16_to_f32_kernel<true, false><<<norm_grid, kThreads, 0, stream>>>(
            a_ptr, static_cast<const float*>(norm_a_w.data), static_cast<float*>(na.data),
            static_cast<float*>(rms_a.data), nullptr, hidden, streams, eps);
        check_launch("workspace_entry_norm");

        // entry_a [2*hc_dim, R]: left half dots ns, right half (+hc_dim) accumulates na.
        launch_proj_a(ns.data, hc_dim, /*x_is_bf16=*/false, ea_ptr, 2 * hc_dim,
                      static_cast<float*>(tmp.data), hc_dim, R, nt, /*accumulate=*/false, stream);
        launch_proj_a(na.data, hc_dim, /*x_is_bf16=*/false, ea_ptr + hc_dim, 2 * hc_dim,
                      static_cast<float*>(tmp.data), hc_dim, R, nt, /*accumulate=*/true, stream);

        const dim3 comb_grid(static_cast<unsigned>((hc_dim + kThreads - 1) / kThreads),
                             static_cast<unsigned>(nt));
        if (nt > kNarrowMaxCols) {
            // Reuse `na` buffer to hold wide GEMM delta = entry_b @ tmp.
            const dim3 b_grid(static_cast<unsigned>((hc_dim + kBAddTileM - 1) / kBAddTileM),
                              static_cast<unsigned>((nt + kBAddTileN - 1) / kBAddTileN));
            proj_b_tiled_kernel<true, false><<<b_grid, kThreads, 0, stream>>>(
                static_cast<const float*>(tmp.data), eb_ptr, na.data, hc_dim, hc_dim, R, nt);
            check_launch("workspace_entry_proj_b");
            if (mul_ref_rms) {
                workspace_combine_kernel<true, false><<<comb_grid, kThreads, 0, stream>>>(
                    a_ptr, static_cast<const float*>(ns.data), static_cast<const float*>(rms_a.data),
                    nullptr, static_cast<const float*>(na.data), eb_ptr,
                    static_cast<const float*>(gs_eff.data), static_cast<const float*>(gm_eff.data),
                    o_ptr, hidden, streams, hc_dim, R);
            } else {
                workspace_combine_kernel<true, true><<<comb_grid, kThreads, 0, stream>>>(
                    a_ptr, static_cast<const float*>(ns.data), static_cast<const float*>(rms_a.data),
                    static_cast<const float*>(inv_ns_rms.data), static_cast<const float*>(na.data),
                    eb_ptr, static_cast<const float*>(gs_eff.data),
                    static_cast<const float*>(gm_eff.data), o_ptr, hidden, streams, hc_dim, R);
            }
        } else {
            if (mul_ref_rms) {
                workspace_combine_kernel<false, false><<<comb_grid, kThreads, 0, stream>>>(
                    a_ptr, static_cast<const float*>(ns.data), static_cast<const float*>(rms_a.data),
                    nullptr, static_cast<const float*>(tmp.data), eb_ptr,
                    static_cast<const float*>(gs_eff.data), static_cast<const float*>(gm_eff.data),
                    o_ptr, hidden, streams, hc_dim, R);
            } else {
                workspace_combine_kernel<false, true><<<comb_grid, kThreads, 0, stream>>>(
                    a_ptr, static_cast<const float*>(ns.data), static_cast<const float*>(rms_a.data),
                    static_cast<const float*>(inv_ns_rms.data), static_cast<const float*>(tmp.data),
                    eb_ptr, static_cast<const float*>(gs_eff.data),
                    static_cast<const float*>(gm_eff.data), o_ptr, hidden, streams, hc_dim, R);
            }
        }
        check_launch("workspace_entry_combine");
    }
}

void recurrent_cross_pass_mixer(const Tensor& x, const Tensor& prev_state,
                                const Tensor& norm_w, const Tensor& mix_a, const Tensor& mix_b,
                                const Tensor& g_eff, const Tensor& dk_eff,
                                std::int32_t streams, std::int32_t hidden, float eps,
                                Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* kOp = "recurrent_cross_pass_mixer";
    require(streams > 0 && hidden > 0 && eps > 0.0F, kOp, "invalid streams, hidden or eps");
    const std::int32_t hc_dim = streams * hidden;
    const std::int32_t T      = x.ne[1];
    const std::int32_t R      = mix_a.ne[1];
    require(T > 0 && R > 0, kOp, "empty tokens or rank");
    require(contiguous_2d(x, DType::BF16, hc_dim, T), kOp, "invalid x");
    require(contiguous_2d(prev_state, DType::BF16, hc_dim, T), kOp, "invalid prev_state");
    require(contiguous_2d(out, DType::BF16, hc_dim, T), kOp, "invalid out");
    require(contiguous_1d(norm_w, DType::FP32, hc_dim), kOp, "invalid norm_w");
    require(contiguous_2d(mix_a, DType::FP32, hc_dim, R), kOp, "invalid mix_a");
    require(contiguous_2d(mix_b, DType::FP32, hc_dim, R), kOp, "invalid mix_b");
    require(contiguous_1d(g_eff, DType::FP32, hc_dim), kOp, "invalid g_eff");
    require(contiguous_1d(dk_eff, DType::FP32, hc_dim), kOp, "invalid dk_eff");

    auto scope               = workspace.scope();
    const std::int32_t chunk = std::min(T, kRecurrentLoopChunkTokens);
    Tensor u                 = workspace.alloc(DType::FP32, {hc_dim, chunk});
    Tensor delta = (T > kNarrowMaxCols) ? workspace.alloc(DType::FP32, {hc_dim, chunk}) : Tensor{};
    Tensor tmp   = workspace.alloc(DType::FP32, {R, chunk});

    const auto* x_base    = static_cast<const bf16*>(x.data);
    const auto* prev_base = static_cast<const bf16*>(prev_state.data);
    auto* out_base        = static_cast<bf16*>(out.data);
    const auto* ma_ptr    = static_cast<const float*>(mix_a.data);
    const auto* mb_ptr    = static_cast<const float*>(mix_b.data);

    for (std::int32_t t0 = 0; t0 < T; t0 += chunk) {
        const std::int32_t nt = std::min(chunk, T - t0);
        const std::size_t off = static_cast<std::size_t>(t0) * static_cast<std::size_t>(hc_dim);
        const bf16* x_ptr     = x_base + off;
        const bf16* mp_ptr    = prev_base + off;
        bf16* o_ptr           = out_base + off;

        const dim3 norm_grid(static_cast<unsigned>(streams), static_cast<unsigned>(nt));
        grouped_rmsnorm_bf16_to_f32_kernel<false, false><<<norm_grid, kThreads, 0, stream>>>(
            mp_ptr, static_cast<const float*>(norm_w.data), static_cast<float*>(u.data), nullptr,
            nullptr, hidden, streams, eps);
        check_launch("cross_pass_mixer_norm");

        launch_proj_a(u.data, hc_dim, /*x_is_bf16=*/false, ma_ptr, hc_dim,
                      static_cast<float*>(tmp.data), hc_dim, R, nt, /*accumulate=*/false, stream);

        const dim3 comb_grid(static_cast<unsigned>((hc_dim + kThreads - 1) / kThreads),
                             static_cast<unsigned>(nt));
        if (nt > kNarrowMaxCols) {
            const dim3 b_grid(static_cast<unsigned>((hc_dim + kBAddTileM - 1) / kBAddTileM),
                              static_cast<unsigned>((nt + kBAddTileN - 1) / kBAddTileN));
            proj_b_tiled_kernel<true, false><<<b_grid, kThreads, 0, stream>>>(
                static_cast<const float*>(tmp.data), mb_ptr, delta.data, hc_dim, hc_dim, R, nt);
            check_launch("cross_pass_mixer_proj_b");
            mixer_combine_kernel<true><<<comb_grid, kThreads, 0, stream>>>(
                x_ptr, static_cast<const float*>(delta.data), mb_ptr,
                static_cast<const float*>(g_eff.data), static_cast<const float*>(dk_eff.data),
                o_ptr, hc_dim, R);
        } else {
            mixer_combine_kernel<false><<<comb_grid, kThreads, 0, stream>>>(
                x_ptr, static_cast<const float*>(tmp.data), mb_ptr,
                static_cast<const float*>(g_eff.data), static_cast<const float*>(dk_eff.data),
                o_ptr, hc_dim, R);
        }
        check_launch("cross_pass_mixer_combine");
    }
}

void lora_add(const Tensor& x, const Tensor& a, const Tensor& b_eff, Tensor& y, Tensor& tmp,
              cudaStream_t stream) {
    constexpr const char* kOp = "lora_add";
    const std::int32_t K      = x.ne[0];
    const std::int32_t T      = x.ne[1];
    const std::int32_t R      = a.ne[1];
    const std::int32_t N      = b_eff.ne[0];
    require(K > 0 && T > 0 && R > 0 && N > 0, kOp, "dimensions must be positive");
    require(contiguous_2d(x, DType::BF16, K, T), kOp, "invalid x");
    require(contiguous_2d(a, DType::FP32, K, R), kOp, "invalid a");
    require(contiguous_2d(b_eff, DType::FP32, N, R), kOp, "invalid b_eff");
    require(pitched_2d(y, N, T), kOp, "invalid y");
    const std::int32_t chunk = std::min(T, kRecurrentLoopChunkTokens);
    require(tmp.data != nullptr && tmp.dtype == DType::FP32 && tmp.is_contiguous() &&
                tmp.ne[0] == R && tmp.ne[1] >= chunk && tmp.ne[2] == 1 && tmp.ne[3] == 1,
            kOp, "invalid tmp scratch");

    const bool y_bf16       = y.dtype == DType::BF16;
    const std::int32_t y_ld = column_stride_elems(y);
    const std::size_t y_eb  = y_bf16 ? 2U : 4U;
    const auto* x_base      = static_cast<const bf16*>(x.data);
    auto* y_base            = static_cast<std::byte*>(y.data);

    for (std::int32_t t0 = 0; t0 < T; t0 += chunk) {
        const std::int32_t nt = std::min(chunk, T - t0);
        const bf16* x_ptr     = x_base + static_cast<std::size_t>(t0) * static_cast<std::size_t>(K);
        void* y_ptr = y_base + static_cast<std::size_t>(t0) * static_cast<std::size_t>(y_ld) * y_eb;
        launch_proj_a(x_ptr, K, /*x_is_bf16=*/true, static_cast<const float*>(a.data), K,
                      static_cast<float*>(tmp.data), K, R, nt, /*accumulate=*/false, stream);
        launch_proj_b_add(static_cast<const float*>(tmp.data),
                          static_cast<const float*>(b_eff.data), y_ptr, y_ld, y_bf16, N, R, nt,
                          stream);
    }
}

void lora_add(const Tensor& x, const Tensor& a, const Tensor& b_eff, Tensor& y,
              WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t chunk = std::min(x.ne[1], kRecurrentLoopChunkTokens);
    require(chunk > 0 && a.ne[1] > 0, "lora_add", "dimensions must be positive");
    auto scope = workspace.scope();
    Tensor tmp = workspace.alloc(DType::FP32, {a.ne[1], chunk});
    lora_add(x, a, b_eff, y, tmp, stream);
}

void lora_add_pair(const Tensor& x, const Tensor& a, const Tensor& b_eff_0, const Tensor& b_eff_1,
                   Tensor& y0, Tensor& y1, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* kOp = "lora_add_pair";
    const std::int32_t K      = x.ne[0];
    const std::int32_t T      = x.ne[1];
    const std::int32_t R      = a.ne[1];
    const std::int32_t N0     = b_eff_0.ne[0];
    const std::int32_t N1     = b_eff_1.ne[0];
    require(K > 0 && T > 0 && R > 0 && N0 > 0 && N1 > 0, kOp, "dimensions must be positive");
    require(contiguous_2d(x, DType::BF16, K, T), kOp, "invalid x");
    require(contiguous_2d(a, DType::FP32, K, R), kOp, "invalid a");
    require(contiguous_2d(b_eff_0, DType::FP32, N0, R), kOp, "invalid b_eff_0");
    require(contiguous_2d(b_eff_1, DType::FP32, N1, R), kOp, "invalid b_eff_1");
    require(pitched_2d(y0, N0, T) && pitched_2d(y1, N1, T), kOp, "invalid y0 or y1");

    const std::int32_t chunk = std::min(T, kRecurrentLoopChunkTokens);
    auto scope               = workspace.scope();
    Tensor tmp               = workspace.alloc(DType::FP32, {R, chunk});

    const bool y0_bf16       = y0.dtype == DType::BF16;
    const bool y1_bf16       = y1.dtype == DType::BF16;
    const std::int32_t y0_ld = column_stride_elems(y0);
    const std::int32_t y1_ld = column_stride_elems(y1);
    const std::size_t y0_eb  = y0_bf16 ? 2U : 4U;
    const std::size_t y1_eb  = y1_bf16 ? 2U : 4U;
    const auto* x_base       = static_cast<const bf16*>(x.data);
    auto* y0_base            = static_cast<std::byte*>(y0.data);
    auto* y1_base            = static_cast<std::byte*>(y1.data);

    for (std::int32_t t0 = 0; t0 < T; t0 += chunk) {
        const std::int32_t nt = std::min(chunk, T - t0);
        const bf16* x_ptr     = x_base + static_cast<std::size_t>(t0) * static_cast<std::size_t>(K);
        void* y0_ptr = y0_base + static_cast<std::size_t>(t0) * static_cast<std::size_t>(y0_ld) * y0_eb;
        void* y1_ptr = y1_base + static_cast<std::size_t>(t0) * static_cast<std::size_t>(y1_ld) * y1_eb;
        launch_proj_a(x_ptr, K, /*x_is_bf16=*/true, static_cast<const float*>(a.data), K,
                      static_cast<float*>(tmp.data), K, R, nt, /*accumulate=*/false, stream);
        launch_proj_b_add(static_cast<const float*>(tmp.data),
                          static_cast<const float*>(b_eff_0.data), y0_ptr, y0_ld, y0_bf16, N0, R, nt,
                          stream);
        launch_proj_b_add(static_cast<const float*>(tmp.data),
                          static_cast<const float*>(b_eff_1.data), y1_ptr, y1_ld, y1_bf16, N1, R, nt,
                          stream);
    }
}

void loop_cd_hidden(const Tensor& cur, const Tensor& ref, float omega, std::int32_t streams,
                    std::int32_t hidden, bool global_rms, float eps, Tensor& out,
                    cudaStream_t stream) {
    constexpr const char* kOp = "loop_cd_hidden";
    require(streams > 0 && hidden > 0 && eps > 0.0F && std::isfinite(omega), kOp,
            "invalid parameters");
    const std::int32_t hc_dim = streams * hidden;
    const std::int32_t T      = cur.ne[1];
    require(T > 0, kOp, "empty tokens");
    require(contiguous_2d(cur, DType::BF16, hc_dim, T), kOp, "invalid cur");
    require(contiguous_2d(ref, DType::BF16, hc_dim, T), kOp, "invalid ref");
    require(contiguous_2d(out, DType::BF16, hc_dim, T), kOp, "invalid out");
    if (omega == 0.0F) {
        if (out.data != cur.data) {
            CUDA_CHECK(cudaMemcpyAsync(out.data, cur.data, cur.bytes(), cudaMemcpyDeviceToDevice,
                                       stream));
        }
        return;
    }
    const int num_segs = global_rms ? 1 : streams;
    const int seg_len  = global_rms ? hc_dim : hidden;
    const dim3 grid(static_cast<unsigned>(num_segs), static_cast<unsigned>(T));
    loop_cd_hidden_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const bf16*>(cur.data), static_cast<const bf16*>(ref.data),
        static_cast<bf16*>(out.data), omega, seg_len, num_segs, eps);
    check_launch("loop_cd_hidden");
}

} // namespace infernix::ops
