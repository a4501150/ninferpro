// The fused route of hyper_connection_mix: two kernels instead of norm, the down projection,
// gates, the up projection and collapse (docs/maintainer/qwen3_8-flash-next-design.md §8.3 K1a/K1b),
// for Q8_G32_FP16 RowSplit weights (Dense8) and BF16 contiguous weights (the
// bit-exact artifact). The weight codec only changes how a lane's 8 weights are read; the order of
// every product and sum is the codec-independent schedule below.
//
// K1a hc_down_partials: one CTA per (stream s, 8 rows of W_down), a row per warp. The CTA stages its
// stream's slice of R for up to 8 columns, reduces each column's sum of squares in a fixed order
// (per-thread sums over its elements in index order, a warp butterfly, warps in order), forms
// Rn = R * inv * (1 + w) in FP32 shared memory and computes the slice's dot products in the
// lane-chunk order (lane l owns weights k = 8l + 256m, fmaf in k order, a warp butterfly). Outputs:
// FP32 partial[s][row][t]; the row-group-0 CTA of each stream writes inv[s][t].
//
// K1b hc_up_collapse: one CTA per 16 features d, a warp per d. Every CTA sums the partials in the
// fixed order s = 0..S-1 into z, forms m = SiLU(z / S) in FP32 shared memory (CTA 0 also writes
// inject = 2 sigmoid(z[rank + s] / S)), computes the S rows (s*H + d) of W_up against m in the same
// lane-chunk order, and writes x[d] = bf16((1/S) * sum_s sigmoid(u_s) * Rn_s) with Rn_s formed in
// FP32 from R, inv and w.
//
// No intermediate is rounded to BF16 (op development §6.1): Rn, z, m and u stay FP32. Each column is
// computed independently in a fixed order, so a column's result does not depend on how many
// columns share the call. Calls of two or more columns run the same arithmetic with Strata v4's read
// scheduling (hc_down_partials_v4 / hc_up_collapse_v4 below).

#include "ops/hyper_connection/hyper_connection_mix_fused.h"

#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams      = 4;
constexpr int kMaxRank      = 512;
constexpr int kK1MaxColumns = 16; // K1a/K1b (one column, or norm weights not 16-byte aligned)
constexpr int kDownRows     = 8; // rows of W_down per CTA (a row per warp)
constexpr int kDownThreads  = kDownRows * 32;
constexpr int kPassColumns  = 8;
constexpr int kUpFeatures   = 16; // features d per CTA (a d per warp)
constexpr int kUpThreads    = kUpFeatures * 32;

template <int kHidden>
constexpr std::size_t kDownSharedBytes = static_cast<std::size_t>(kPassColumns) * kHidden * sizeof(float);

template <int kHidden>
constexpr int kDownTmaCodeStride = kHidden + 64; // +64 B/row avoids bank conflicts on uint2 LDS.64 across quarter-warps

void check_launch(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("hyper_connection_mix ") + what + ": " + cudaGetErrorString(error));
    }
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) { value += __shfl_xor_sync(0xFFFFFFFFU, value, offset); }
    return value;
}

__device__ __forceinline__ float half_bits_to_float(std::uint16_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

// q8_g32_fp16 in row_split_k128_v1: int8 codes [rows, padded_k], FP16 scales per 32 codes.
struct Q8Codec {
    struct Params {
        const std::uint8_t* codes;
        const std::uint8_t* scales;
        int padded_k;
    };
    struct Chunk {
        uint2 code;
        float scale;
    };
    __device__ static Chunk load(const Params& p, std::int64_t row, int k) {
        return {ld_nc_na<uint2>(p.codes + row * p.padded_k + k),
                half_bits_to_float(ld_nc_na<std::uint16_t>(p.scales + row * (p.padded_k / 32) * 2 + (k / 32) * 2))};
    }
    __device__ static void decode(const Chunk& c, float (&w)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = static_cast<float>(static_cast<std::int8_t>((i < 4 ? c.code.x : c.code.y) >> ((i & 3) * 8))) *
                   c.scale;
        }
    }
};

// BF16 contiguous: rows of `stride` elements.
struct Bf16Codec {
    struct Params {
        const bf16* data;
        int stride;
    };
    struct Chunk {
        uint4 bits;
    };
    __device__ static Chunk load(const Params& p, std::int64_t row, int k) {
        return {ld_nc_na<uint4>(p.data + row * p.stride + k)};
    }
    __device__ static void decode(const Chunk& c, float (&w)[8]) {
        const float2 a = bf16x2_bits_to_float2(c.bits.x), b = bf16x2_bits_to_float2(c.bits.y);
        const float2 d = bf16x2_bits_to_float2(c.bits.z), e = bf16x2_bits_to_float2(c.bits.w);
        w[0] = a.x, w[1] = a.y, w[2] = b.x, w[3] = b.y, w[4] = d.x, w[5] = d.y, w[6] = e.x, w[7] = e.y;
    }
};

// R + inject[s] * y for 8 consecutive features (hyper_connection_inject's expression and rounding).
__device__ __forceinline__ uint4 inject8(uint4 r, uint4 y, float a) {
    unsigned words[4] = {r.x, r.y, r.z, r.w};
    const unsigned ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 rv = bf16x2_bits_to_float2(words[i]), yv = bf16x2_bits_to_float2(ys[i]);
        const bf16 lo = __float2bfloat16_rn(rv.x + a * yv.x), hi = __float2bfloat16_rn(rv.y + a * yv.y);
        words[i] = static_cast<unsigned>(__bfloat16_as_ushort(lo)) | (static_cast<unsigned>(__bfloat16_as_ushort(hi)) << 16);
    }
    return {words[0], words[1], words[2], words[3]};
}

// A pending inject (hyper_connection_inject_mix): R gains inject[s] * y before the mix. K1a applies it to
// the slice it reads (every CTA from the unchanged R) and saves the injects; K1b applies it to the
// features it owns and writes R back.
struct PendingInject {
    const bf16* y;        // [H, T], null when none
    const float* inject;  // [S, T] as hyper_connection_inject reads it
    float* saved;         // [S][T]: K1a's copy for K1b (K1b's CTA 0 overwrites `inject`)
};

template <int kHidden, class Codec>
__global__ __launch_bounds__(kDownThreads, 1) void hc_down_partials_kernel(
    const bf16* __restrict__ residual, const bf16* __restrict__ norm_weight, typename Codec::Params down, int rows,
    int columns, float eps, float* __restrict__ partial, float* __restrict__ inv_out, PendingInject pending) {
    constexpr int kChunks = kHidden / 256;
    static_assert(kHidden % 256 == 0);
    extern __shared__ __align__(16) float rn[]; // [kPassColumns][kHidden]
    __shared__ float scratch[kDownThreads / 32][kPassColumns];
    __shared__ float inv[kPassColumns];
    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    const int s    = static_cast<int>(blockIdx.y);
    const int row  = static_cast<int>(blockIdx.x) * kDownRows + warp;
    const bool live = row < rows;
    constexpr int width = kStreams * kHidden;
    constexpr int kOwned = kHidden / kDownThreads; // features d = threadIdx.x + kDownThreads * j a thread scales
    static_assert(kHidden % kDownThreads == 0);

    // 1. Weights first: this warp's row of the stream's K slice and the thread's norm weights (1 + w),
    // before any activation.
    const std::int64_t source = live ? row : 0;
    typename Codec::Chunk chunk[kChunks];
#pragma unroll
    for (int m = 0; m < kChunks; ++m) { chunk[m] = Codec::load(down, source, s * kHidden + m * 256 + lane * 8); }
    const bf16* w = norm_weight + static_cast<std::int64_t>(s) * kHidden;
    float w_bias[kOwned];
#pragma unroll
    for (int j = 0; j < kOwned; ++j) { w_bias[j] = 1.0F + __bfloat162float(w[threadIdx.x + kDownThreads * j]); }
    // Launched as a programmatic dependent: the weights load while the producer finishes. The up
    // collapse may launch beside this grid at once and fetch its own weights meanwhile; it reads the
    // partials only after this grid completes.
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    // Lanes 4-7 of each quarter warp read a chunk's two float4 halves of Rn in the other order, so a
    // quarter warp's eight 16-byte reads cover all 32 banks.
    const int first_half = (lane >> 2) & 1;

#pragma unroll 1
    for (int c0 = 0; c0 < columns; c0 += kPassColumns) {
        const int pass = min(kPassColumns, columns - c0);
        // 2. Stage the slice in FP32 with each column's per-thread sum of squares (its elements in
        // index order), then every column's warp butterfly and its warps' sums in warp order.
        // Every column's loads are issued before any is used (one CTA per SM: registers are free).
        constexpr int kSlices = (kHidden + kDownThreads * 8 - 1) / (kDownThreads * 8);
        uint4 values[kPassColumns][kSlices];
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) {
            const bf16* r = residual + static_cast<std::int64_t>(c0 + c) * width + static_cast<std::int64_t>(s) * kHidden;
#pragma unroll
            for (int h = 0; h < kSlices; ++h) {
                const int i = static_cast<int>(threadIdx.x) * 8 + kDownThreads * 8 * h;
                if (c < pass && i < kHidden) { values[c][h] = load_ldg<uint4>(r + i); }
            }
        }
        if (pending.y != nullptr) {
#pragma unroll
            for (int c = 0; c < kPassColumns; ++c) {
                if (c >= pass) { continue; }
                const float a = pending.inject[static_cast<std::int64_t>(c0 + c) * kStreams + s];
                const bf16* y = pending.y + static_cast<std::int64_t>(c0 + c) * kHidden;
#pragma unroll
                for (int h = 0; h < kSlices; ++h) {
                    const int i = static_cast<int>(threadIdx.x) * 8 + kDownThreads * 8 * h;
                    if (i < kHidden) { values[c][h] = inject8(values[c][h], load_ldg<uint4>(y + i), a); }
                }
            }
            if (blockIdx.x == 0 && static_cast<int>(threadIdx.x) < pass) {
                pending.saved[static_cast<std::int64_t>(s) * columns + c0 + static_cast<int>(threadIdx.x)] =
                    pending.inject[static_cast<std::int64_t>(c0 + static_cast<int>(threadIdx.x)) * kStreams + s];
            }
        }
        float sums[kPassColumns];
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) {
            sums[c] = 0.0F;
#pragma unroll
            for (int h = 0; h < kSlices; ++h) {
                const int i = static_cast<int>(threadIdx.x) * 8 + kDownThreads * 8 * h;
                if (c < pass && i < kHidden) {
                    const uint4 u   = values[c][h];
                    const float2 v0 = bf16x2_bits_to_float2(u.x), v1 = bf16x2_bits_to_float2(u.y);
                    const float2 v2 = bf16x2_bits_to_float2(u.z), v3 = bf16x2_bits_to_float2(u.w);
                    const float v[8] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
                    float4* out = reinterpret_cast<float4*>(rn + c * kHidden + i);
                    out[0] = make_float4(v[0], v[1], v[2], v[3]);
                    out[1] = make_float4(v[4], v[5], v[6], v[7]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) { sums[c] += v[j] * v[j]; }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) {
            if (c < pass) {
                const float total = warp_sum(sums[c]);
                if (lane == 0) { scratch[warp][c] = total; }
            }
        }
        __syncthreads();
        if (static_cast<int>(threadIdx.x) < pass) {
            float total = 0.0F;
#pragma unroll
            for (int wp = 0; wp < kDownThreads / 32; ++wp) { total += scratch[wp][threadIdx.x]; }
            inv[threadIdx.x] = rsqrtf(total / static_cast<float>(kHidden) + eps);
        }
        __syncthreads();
        // Rn = R * inv * (1 + w), FP32.
        for (int c = 0; c < pass; ++c) {
#pragma unroll
            for (int j = 0; j < kOwned; ++j) {
                const int i = c * kHidden + static_cast<int>(threadIdx.x) + kDownThreads * j;
                rn[i]       = rn[i] * inv[c] * w_bias[j];
            }
        }
        if (blockIdx.x == 0 && static_cast<int>(threadIdx.x) < pass) {
            inv_out[static_cast<std::int64_t>(s) * columns + c0 + static_cast<int>(threadIdx.x)] = inv[threadIdx.x];
        }
        __syncthreads();
        // 3. The row's dot products: the lane-chunk order, then a warp butterfly.
        float acc[kPassColumns];
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) { acc[c] = 0.0F; }
#pragma unroll
        for (int m = 0; m < kChunks; ++m) {
            const int kk = m * 256 + lane * 8;
            float wv[8];
            Codec::decode(chunk[m], wv);
#pragma unroll
            for (int c = 0; c < kPassColumns; ++c) {
                if (c < pass) {
                    const float4* half = reinterpret_cast<const float4*>(rn + c * kHidden + kk);
                    const float4 p = half[first_half], q = half[first_half ^ 1];
                    const float4 a = first_half ? q : p, b = first_half ? p : q;
                    acc[c] = fmaf(wv[0], a.x, acc[c]);
                    acc[c] = fmaf(wv[1], a.y, acc[c]);
                    acc[c] = fmaf(wv[2], a.z, acc[c]);
                    acc[c] = fmaf(wv[3], a.w, acc[c]);
                    acc[c] = fmaf(wv[4], b.x, acc[c]);
                    acc[c] = fmaf(wv[5], b.y, acc[c]);
                    acc[c] = fmaf(wv[6], b.z, acc[c]);
                    acc[c] = fmaf(wv[7], b.w, acc[c]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) {
            if (c < pass) {
                const float total = warp_sum(acc[c]);
                if (lane == 0 && live) {
                    partial[(static_cast<std::int64_t>(s) * rows + row) * columns + c0 + c] = total;
                }
            }
        }
        __syncthreads(); // the next pass overwrites rn
    }
}

template <int kHidden, class Codec>
__global__ __launch_bounds__(kUpThreads, 1) void hc_up_collapse_kernel(
    const float* __restrict__ partial, const float* __restrict__ inv_in, bf16* __restrict__ residual,
    const bf16* __restrict__ norm_weight, typename Codec::Params up, int rank, int down_rows, int columns,
    float* __restrict__ inject, bf16* __restrict__ x, PendingInject pending) {
    __shared__ __align__(16) float m[kK1MaxColumns * kMaxRank]; // [T][rank]
    __shared__ float inv[kStreams * kK1MaxColumns];             // [S][T]
    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    const int d    = static_cast<int>(blockIdx.x) * kUpFeatures + warp;
    const bool live = d < kHidden;
    constexpr int width = kStreams * kHidden;
    const int chunks    = rank / 8;

    // 1. Weights first: the S rows (s*H + d) of W_up, chunks lane and lane + 32.
    typename Codec::Chunk chunk[kStreams][2];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const std::int64_t row = static_cast<std::int64_t>(s) * kHidden + (live ? d : 0);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = lane + 32 * h;
            chunk[s][h] = c < chunks ? Codec::load(up, row, c * 8) : typename Codec::Chunk{};
        }
    }
    // The norm weights (1 + w) of the warp's S rows, and the residual R[s*H + d, t] for every (t, s):
    // entry e = t*S + s is held by lane e % 32 in r_held[e / 32], for lane 0's collapse.
    static_assert(kStreams * kK1MaxColumns <= 64);
    const int dl = live ? d : 0;
    float w_bias[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        w_bias[s] = 1.0F + __bfloat162float(norm_weight[static_cast<std::int64_t>(s) * kHidden + dl]);
    }
    // Launched as a programmatic dependent: the weights load while the down partials finish. The next
    // projection may launch beside this grid at once and fetch its weights meanwhile.
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    float r_held[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int e = lane + 32 * h, t = e / kStreams, s = e - t * kStreams;
        if (t >= columns) {
            r_held[h] = 0.0F;
            continue;
        }
        bf16& r = residual[static_cast<std::int64_t>(t) * width + static_cast<std::int64_t>(s) * kHidden + dl];
        if (pending.y != nullptr && live) {
            const float a = pending.saved[static_cast<std::int64_t>(s) * columns + t];
            r = __float2bfloat16_rn(__bfloat162float(r) + a * __bfloat162float(pending.y[static_cast<std::int64_t>(t) * kHidden + d]));
        }
        r_held[h] = __bfloat162float(r);
    }
    // Lanes 4-7 of each quarter warp read a chunk's two float4 halves of m in the other order, so a
    // quarter warp's eight 16-byte reads cover all 32 banks.
    const int first_half = (lane >> 2) & 1;

    // 2. z = sum_s partial[s] in order s = 0..S-1; m = SiLU(z / S); CTA 0 writes the injects.
    const float inv_streams = 1.0F / static_cast<float>(kStreams);
#pragma unroll 4
    for (int i = static_cast<int>(threadIdx.x); i < down_rows * columns; i += kUpThreads) {
        const int k = i / columns, t = i - k * columns;
        float z     = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) { z += partial[(static_cast<std::int64_t>(s) * down_rows + k) * columns + t]; }
        const float v = z * inv_streams;
        if (k < rank) {
            m[t * rank + k] = v * sigmoidf(v);
        } else if (inject != nullptr && blockIdx.x == 0) {
            inject[static_cast<std::int64_t>(t) * kStreams + (k - rank)] = 2.0F * sigmoidf(v);
        }
    }
    for (int i = static_cast<int>(threadIdx.x); i < kStreams * columns; i += kUpThreads) { inv[i] = inv_in[i]; }
    __syncthreads();
    if (!live) { return; }

    // 3. u_s = W_up[s*H + d] . m in the lane-chunk order, then the collapse in lane 0.
#pragma unroll 1
    for (int t = 0; t < columns; ++t) {
        const float* mt = m + t * rank;
        float acc[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) { acc[s] = 0.0F; }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = lane + 32 * h;
            if (c < chunks) {
                const float4* half = reinterpret_cast<const float4*>(mt + c * 8);
                const float4 p = half[first_half], q = half[first_half ^ 1];
                const float4 a = first_half ? q : p, b = first_half ? p : q;
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    float wv[8];
                    Codec::decode(chunk[s][h], wv);
                    acc[s] = fmaf(wv[0], a.x, acc[s]);
                    acc[s] = fmaf(wv[1], a.y, acc[s]);
                    acc[s] = fmaf(wv[2], a.z, acc[s]);
                    acc[s] = fmaf(wv[3], a.w, acc[s]);
                    acc[s] = fmaf(wv[4], b.x, acc[s]);
                    acc[s] = fmaf(wv[5], b.y, acc[s]);
                    acc[s] = fmaf(wv[6], b.z, acc[s]);
                    acc[s] = fmaf(wv[7], b.w, acc[s]);
                }
            }
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) { acc[s] = warp_sum(acc[s]); }
        float r[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int e    = t * kStreams + s;
            const float lo = __shfl_sync(0xFFFFFFFFU, r_held[0], e & 31);
            const float hi = __shfl_sync(0xFFFFFFFFU, r_held[1], e & 31);
            r[s]           = e < 32 ? lo : hi;
        }
        if (lane == 0) {
            float sum = 0.0F;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const float rn = r[s] * inv[s * columns + t] * w_bias[s];
                sum += sigmoidf(acc[s]) * rn;
            }
            x[static_cast<std::int64_t>(t) * kHidden + d] = __float2bfloat16_rn(sum * inv_streams);
        }
    }
}

// Strata v4's hyper-connection read scheduling (strata-nvfp4 src/kernels/cuda/fused_gr.cu,
// gr_down_v4_kernel and gr_up_v4_kernel) for calls of two or more columns. Every product and sum
// below is the one K1a/K1b compute, in the same order, so the outputs are bit-identical; the
// per-width and end-to-end measurements that adopted it are design §8.3. The kernel is latency
// bound, not shared-memory bound, so K1a keeps 8 warps of one row each (the two-rows-per-warp and
// 4-warp variants it rejected are in RESEARCH_NOTES.md, "Hyper-connection mix pair").
//
// K1a/K1b already had v4's weights-first loads (every weight chunk in registers before the PDL
// wait), the residual read through __ldg, its lane-chunk K mapping (k = 8 lane + 256 m) and, in
// K1b, tokens outer with each token's m chunk read once for all of a warp's rows. What these
// kernels add:
//   K1a v4: Rn is staged once, straight from the registers that summed its squares, in two planes
//     (floats 0-3 of every 8 in plane 0, floats 4-7 in plane 1). The 16-byte stores of a quarter
//     warp and the dot product's reads are then conflict-free, and the raw store plus in-place
//     rescale pass of K1a (a two-way conflicted store, then a read and a write) is gone. The CTA
//     keeps 8 warps of one row each, so the norm's per-thread sums and warp order are unchanged.
//   K1b v4: 8 warps of 8 rows (2 features x 4 streams, v4's row map) instead of 16 warps of 4; a
//     warp's 8 row sums of a token reduce by one transposed butterfly of 9 shuffles, so a CTA issues
//     8 x 9 = 72 shuffles per token instead of 16 x (4 warp_sums' 20 + 8 for lane 0's residual
//     gather) = 448, and each m read feeds 8 rows instead of 4; m is staged in two planes; partials,
//     inv and R are read through __ldg. The collapse runs after the token loop, one thread per
//     (token, feature), from the row sums in shared memory, with K1b's own expressions in its order.
//     The token groups are sized to the call (6 columns run 4 + 2, not 4 + 4 with two repeated),
//     which measured faster at every width (design §8.3).
//   The v4 pair forms m once per call: K1a v4's four stream CTAs of a row block are a
//     cluster, and stream 0's CTA sums their row sums from distributed shared memory in K1b's order
//     and writes m and the injects. Every K1b CTA had formed all of m itself (S x down_rows x T
//     partials through L2 and down_rows x T sigmoids per CTA); K1b v4 now copies m. K1b v4 also
//     decodes its weight chunks once, not once per token group (the measured per-width gains are
//     design §8.3).
// Not adopted: v4's deferred RMS scale (Strata multiplies unscaled partials by inv in up, another
// rounding) and its collapse (it rounds each sigmoid(u) Rn product before the stream sum, where
// K1b's chain may fuse each product into the sum).
//
// Why the transposed butterfly is exact. warp_sum adds own + partner at xor offsets 16, 8, 4, 2,
// 1: level j turns lane l's value into v_l + v_(l ^ o_j). IEEE-754 addition is commutative (signed
// zeros included; the GPU returns the canonical NaN for any NaN operand), so lanes l and l ^ o_j
// hold identical bits after every level, and every lane ends with the same tree: the pairs added
// at each level are fixed by the xor offsets alone. warp_sum8_transposed reduces eight values per
// lane at once. At offset 16 lane l keeps the four values of its half (values 4 b4 .. 4 b4 + 3,
// b4 = bit 4 of l) and adds the partner's same four: for each such value r it computes
// v_l[r] + v_(l^16)[r], exactly warp_sum's first level for value r in lane l. At offset 8 the
// partner l ^ 8 has the same bit 4, so it holds the same four values' level-1 sums; lane l keeps
// two (by bit 3) and adds the partner's: warp_sum's second level. Offset 4 does the same for one
// value (by bit 2), and offsets 2 and 1 are ordinary butterfly levels between lanes holding the same
// value. Lane l ends with value l >> 2, every level formed from warp_sum's own pairs: bit-identical
// to warp_sum of that value, in every lane of the group 4 (l >> 2) .. 4 (l >> 2) + 3.

// Eight per-lane values reduced across the warp: lane l returns the warp_sum of v[l >> 2].
__device__ __forceinline__ float warp_sum8_transposed(const float (&v)[8], int lane) {
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
    float h4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float keep = b4 ? v[4 + i] : v[i];
        const float send = b4 ? v[i] : v[4 + i];
        h4[i]            = keep + __shfl_xor_sync(0xFFFFFFFFU, send, 16);
    }
    float h2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = b3 ? h4[2 + i] : h4[i];
        const float send = b3 ? h4[i] : h4[2 + i];
        h2[i]            = keep + __shfl_xor_sync(0xFFFFFFFFU, send, 8);
    }
    const float keep = b2 ? h2[1] : h2[0];
    const float send = b2 ? h2[0] : h2[1];
    float total      = keep + __shfl_xor_sync(0xFFFFFFFFU, send, 4);
    total += __shfl_xor_sync(0xFFFFFFFFU, total, 2);
    total += __shfl_xor_sync(0xFFFFFFFFU, total, 1);
    return total;
}

__device__ __forceinline__ void bf16x8_bits_to_floats(const uint4& bits, float (&v)[8]) {
    const float2 a = bf16x2_bits_to_float2(bits.x), b = bf16x2_bits_to_float2(bits.y);
    const float2 c = bf16x2_bits_to_float2(bits.z), d = bf16x2_bits_to_float2(bits.w);
    v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y, v[4] = c.x, v[5] = c.y, v[6] = d.x, v[7] = d.y;
}

// K1a with v4's staging (see above): one row of W_down per warp, 8 warps per CTA. A pass's 8 column
// sums (the squares, and each row's dot products) reduce by one transposed butterfly each, 9 shuffles
// for 8 x 5, with warp_sum's bits (see warp_sum8_transposed). Shared Rn:
// [pass column][plane][kHidden / 2]. The four stream CTAs of a row block form a cluster: each keeps
// its row sums in shared memory, and stream 0's CTA forms K1b's z = 0 + p0 + p1 + p2 + p3 from them
// and writes m = SiLU(z / S) (in K1b's plane layout, [T][2][rank / 2]) and the injects once for the
// call, where every K1b CTA used to form them for itself.
template <int kHidden, class Codec>
__global__ __cluster_dims__(1, kStreams, 1) __launch_bounds__(kDownThreads, 1) void hc_down_partials_v4_kernel(
    const bf16* __restrict__ residual, const bf16* __restrict__ norm_weight, typename Codec::Params down, int rows,
    int rank, int columns, float eps, float* __restrict__ m_out, float* __restrict__ inject,
    float* __restrict__ inv_out) {
    constexpr int kChunks     = kHidden / 256;
    constexpr int RowsPerWarp = 1;
    extern __shared__ __align__(16) float rn[]; // [kPassColumns][2][kHidden / 2]
    __shared__ float scratch[kDownThreads / 32][kPassColumns];
    __shared__ float inv[kPassColumns];
    __shared__ float row_sums[kDownThreads / 32][kHcMixFusedMaxColumns]; // [row in block][column]
    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    const int s    = static_cast<int>(blockIdx.y);
    const int row0 = (static_cast<int>(blockIdx.x) * (kDownThreads / 32) + warp) * RowsPerWarp;
    constexpr int width   = kStreams * kHidden;
    constexpr int kSlices = (kHidden + kDownThreads * 8 - 1) / (kDownThreads * 8);
    constexpr int kPlane  = kHidden / 8; // float4s per plane of one column
    static_assert(kHidden % 8 == 0);

    // 1. Weights first: the warp's rows of the stream's K slice, and the norm weights of the 8-element
    // groups this thread stages (i = 8 tid + 8 kDownThreads h, the same elements K1a's thread sums).
    typename Codec::Chunk chunk[RowsPerWarp][kChunks];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const std::int64_t source = row0 + r < rows ? row0 + r : 0;
#pragma unroll
        for (int m = 0; m < kChunks; ++m) { chunk[r][m] = Codec::load(down, source, s * kHidden + m * 256 + lane * 8); }
    }
    const bf16* w = norm_weight + static_cast<std::int64_t>(s) * kHidden;
    uint4 w_bits[kSlices];
#pragma unroll
    for (int h = 0; h < kSlices; ++h) {
        const int i = static_cast<int>(threadIdx.x) * 8 + kDownThreads * 8 * h;
        w_bits[h]   = i < kHidden ? load_ldg<uint4>(w + i) : make_uint4(0U, 0U, 0U, 0U);
    }
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();

#pragma unroll 1
    for (int c0 = 0; c0 < columns; c0 += kPassColumns) {
        const int pass = min(kPassColumns, columns - c0);
        // 2. K1a's loads and per-thread sums of squares (its elements in index order), its warp
        // butterflies and its warps' sums in warp order.
        uint4 values[kPassColumns][kSlices];
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) {
            const bf16* r = residual + static_cast<std::int64_t>(c0 + c) * width + static_cast<std::int64_t>(s) * kHidden;
#pragma unroll
            for (int h = 0; h < kSlices; ++h) {
                const int i = static_cast<int>(threadIdx.x) * 8 + kDownThreads * 8 * h;
                if (c < pass && i < kHidden) { values[c][h] = load_ldg<uint4>(r + i); }
            }
        }
        float sums[kPassColumns];
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) {
            sums[c] = 0.0F;
#pragma unroll
            for (int h = 0; h < kSlices; ++h) {
                const int i = static_cast<int>(threadIdx.x) * 8 + kDownThreads * 8 * h;
                if (c < pass && i < kHidden) {
                    float v[8];
                    bf16x8_bits_to_floats(values[c][h], v);
#pragma unroll
                    for (int j = 0; j < 8; ++j) { sums[c] += v[j] * v[j]; }
                }
            }
        }
        // The pass's 8 column sums by one transposed butterfly (9 shuffles for 8 x 5): lane 4c holds column c's
        // warp_sum, bit for bit (see warp_sum8_transposed); a column past the pass sums zeros and is not stored.
        static_assert(kPassColumns == 8, "the transposed butterfly reduces eight values");
        {
            const float total = warp_sum8_transposed(sums, lane);
            if ((lane & 3) == 0 && (lane >> 2) < pass) { scratch[warp][lane >> 2] = total; }
        }
        __syncthreads();
        if (static_cast<int>(threadIdx.x) < pass) {
            float total = 0.0F;
#pragma unroll
            for (int wp = 0; wp < kDownThreads / 32; ++wp) { total += scratch[wp][threadIdx.x]; }
            inv[threadIdx.x] = rsqrtf(total / static_cast<float>(kHidden) + eps);
        }
        __syncthreads();
        // Rn = R * inv * (1 + w), FP32, K1a's expression, stored once from the registers: group g of 8
        // elements goes to float4 g of plane 0 (elements 0-3) and of plane 1 (elements 4-7).
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) {
            if (c < pass) {
                const float ic = inv[c];
                float4* plane  = reinterpret_cast<float4*>(rn) + c * 2 * kPlane;
#pragma unroll
                for (int h = 0; h < kSlices; ++h) {
                    const int i = static_cast<int>(threadIdx.x) * 8 + kDownThreads * 8 * h;
                    if (i < kHidden) {
                        float v[8], b[8];
                        bf16x8_bits_to_floats(values[c][h], v);
                        bf16x8_bits_to_floats(w_bits[h], b);
#pragma unroll
                        for (int j = 0; j < 8; ++j) { b[j] = 1.0F + b[j]; }
                        const int g       = static_cast<int>(threadIdx.x) + kDownThreads * h;
                        plane[g] = make_float4(v[0] * ic * b[0], v[1] * ic * b[1], v[2] * ic * b[2],
                                               v[3] * ic * b[3]);
                        plane[kPlane + g] = make_float4(v[4] * ic * b[4], v[5] * ic * b[5], v[6] * ic * b[6],
                                                        v[7] * ic * b[7]);
                    }
                }
            }
        }
        if (blockIdx.x == 0 && static_cast<int>(threadIdx.x) < pass) {
            inv_out[static_cast<std::int64_t>(s) * columns + c0 + static_cast<int>(threadIdx.x)] = inv[threadIdx.x];
        }
        __syncthreads();
        // 3. Each row's dot products: the lane-chunk order, then a warp butterfly per (row, column).
        float acc[RowsPerWarp][kPassColumns];
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
            for (int c = 0; c < kPassColumns; ++c) { acc[r][c] = 0.0F; }
        }
#pragma unroll
        for (int m = 0; m < kChunks; ++m) {
            const int g = m * 32 + lane;
            float wv[RowsPerWarp][8];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) { Codec::decode(chunk[r][m], wv[r]); }
#pragma unroll
            for (int c = 0; c < kPassColumns; ++c) {
                if (c < pass) {
                    const float4* plane = reinterpret_cast<const float4*>(rn) + c * 2 * kPlane;
                    const float4 a = plane[g], b = plane[kPlane + g];
#pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        acc[r][c] = fmaf(wv[r][0], a.x, acc[r][c]);
                        acc[r][c] = fmaf(wv[r][1], a.y, acc[r][c]);
                        acc[r][c] = fmaf(wv[r][2], a.z, acc[r][c]);
                        acc[r][c] = fmaf(wv[r][3], a.w, acc[r][c]);
                        acc[r][c] = fmaf(wv[r][4], b.x, acc[r][c]);
                        acc[r][c] = fmaf(wv[r][5], b.y, acc[r][c]);
                        acc[r][c] = fmaf(wv[r][6], b.z, acc[r][c]);
                        acc[r][c] = fmaf(wv[r][7], b.w, acc[r][c]);
                    }
                }
            }
        }
        // Each row's 8 column sums by one transposed butterfly: lane 4c stores column c (row_sums is
        // shared and oversized; stream 0's CTA skips the rows past down_rows, so no row bound here).
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float total = warp_sum8_transposed(acc[r], lane);
            const int c       = lane >> 2;
            if ((lane & 3) == 0 && c < pass) { row_sums[warp * RowsPerWarp + r][c0 + c] = total; }
        }
        __syncthreads(); // the next pass overwrites rn
    }

    // 4. Stream 0's CTA: K1b's z, m and injects for the block's rows, in its order and expressions.
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    if (cluster.block_rank() == 0) {
        const float* sums[kStreams];
#pragma unroll
        for (int q = 0; q < kStreams; ++q) { sums[q] = cluster.map_shared_rank(&row_sums[0][0], q); }
        const float inv_streams = 1.0F / static_cast<float>(kStreams);
        const int half          = rank / 2;
        for (int e = static_cast<int>(threadIdx.x); e < (kDownThreads / 32) * columns; e += kDownThreads) {
            const int r = e / columns, t = e - r * columns;
            const int k = static_cast<int>(blockIdx.x) * (kDownThreads / 32) + r;
            if (k >= rows) { continue; }
            float z = 0.0F;
#pragma unroll
            for (int q = 0; q < kStreams; ++q) { z += sums[q][r * kHcMixFusedMaxColumns + t]; }
            const float v = z * inv_streams;
            if (k < rank) {
                m_out[t * rank + ((k >> 2) & 1) * half + (k >> 3) * 4 + (k & 3)] = v * sigmoidf(v);
            } else if (inject != nullptr) {
                inject[static_cast<std::int64_t>(t) * kStreams + (k - rank)] = 2.0F * sigmoidf(v);
            }
        }
    }
    cluster.sync(); // the other CTAs' row sums stay resident until stream 0 has read them
}

// K1b with v4's row map and transposed butterfly (see above).
constexpr int kUpV4Warps   = 8;
constexpr int kUpV4Threads = kUpV4Warps * 32;
constexpr int kUpV4Rows    = 8; // a warp's rows: features warp and warp + 8, 4 streams each
constexpr int kUpTokens    = 4; // tokens per decoded weight chunk

// K1b's dot products for Tokens tokens from t0: the warp's 8 rows in the lane-chunk order (weights
// decoded once per call), one transposed butterfly per token, and lane 4q stores row q's sum. A
// token's products and sums do not depend on the group it shares.
template <int Tokens>
__device__ __forceinline__ void hc_up_v4_tokens(const float (&wq)[kUpV4Rows][2][8], const float* m, float* u, int t0,
                                                int rank, int lane, int warp) {
    const int chunks = rank / 8;
    float acc[Tokens][kUpV4Rows];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
#pragma unroll
        for (int q = 0; q < kUpV4Rows; ++q) { acc[t][q] = 0.0F; }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int c = lane + 32 * h;
        if (c < chunks) {
            float4 a[Tokens], b[Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float4* mt = reinterpret_cast<const float4*>(m + (t0 + t) * rank);
                a[t] = mt[c];
                b[t] = mt[chunks + c];
            }
#pragma unroll
            for (int q = 0; q < kUpV4Rows; ++q) {
                const float (&wv)[8] = wq[q][h];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    acc[t][q] = fmaf(wv[0], a[t].x, acc[t][q]);
                    acc[t][q] = fmaf(wv[1], a[t].y, acc[t][q]);
                    acc[t][q] = fmaf(wv[2], a[t].z, acc[t][q]);
                    acc[t][q] = fmaf(wv[3], a[t].w, acc[t][q]);
                    acc[t][q] = fmaf(wv[4], b[t].x, acc[t][q]);
                    acc[t][q] = fmaf(wv[5], b[t].y, acc[t][q]);
                    acc[t][q] = fmaf(wv[6], b[t].z, acc[t][q]);
                    acc[t][q] = fmaf(wv[7], b[t].w, acc[t][q]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float total = warp_sum8_transposed(acc[t], lane);
        if ((lane & 3) == 0) {
            const int q = lane >> 2;
            u[((t0 + t) * kStreams + (q >> 1)) * kUpFeatures + warp + kUpV4Warps * (q & 1)] = total;
        }
    }
}

template <int kHidden, class Codec>
__global__ __launch_bounds__(kUpV4Threads, 1) void hc_up_collapse_v4_kernel(
    const float* __restrict__ m_in, const float* __restrict__ inv_in, const bf16* __restrict__ residual,
    const bf16* __restrict__ norm_weight, typename Codec::Params up, int rank, int columns, bf16* __restrict__ x) {
    static_assert(kUpFeatures == 2 * kUpV4Warps && kUpV4Rows == 2 * kStreams);
    extern __shared__ __align__(16) float m[];                           // [T][2][rank / 2]
    __shared__ float u[kHcMixFusedMaxColumns * kStreams * kUpFeatures];   // [T][S][feature]
    __shared__ float inv[kStreams * kHcMixFusedMaxColumns];               // [S][T]
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int d0   = static_cast<int>(blockIdx.x) * kUpFeatures;
    constexpr int width = kStreams * kHidden;
    const int chunks    = rank / 8;

    // 1. Weights first: row q of the warp is stream q / 2 of feature d0 + warp + 8 (q % 2), chunks lane
    // and lane + 32.
    typename Codec::Chunk chunk[kUpV4Rows][2];
#pragma unroll
    for (int q = 0; q < kUpV4Rows; ++q) {
        const int d            = d0 + warp + kUpV4Warps * (q & 1);
        const std::int64_t row = static_cast<std::int64_t>(q >> 1) * kHidden + (d < kHidden ? d : 0);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = lane + 32 * h;
            chunk[q][h] = c < chunks ? Codec::load(up, row, c * 8) : typename Codec::Chunk{};
        }
    }
    // Decoded once: a weight is code * scale, exact in FP32, so these are the values every token
    // group used to decode for itself.
    float wq[kUpV4Rows][2][8];
#pragma unroll
    for (int q = 0; q < kUpV4Rows; ++q) {
#pragma unroll
        for (int h = 0; h < 2; ++h) { Codec::decode(chunk[q][h], wq[q][h]); }
    }
    // The collapse thread of (tokens te, te + 16, ..., feature de) and its norm weights (1 + w).
    constexpr int kCollapseTokens = kUpV4Threads / kUpFeatures;
    const int fe = tid % kUpFeatures, te0 = tid / kUpFeatures;
    const int de = d0 + fe;
    const int dl = de < kHidden ? de : 0;
    float w_bias[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        w_bias[s] = 1.0F + __bfloat162float(norm_weight[static_cast<std::int64_t>(s) * kHidden + dl]);
    }
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();

    // 2. m, formed once by the down CTAs (K1b's z and SiLU, its plane layout).
    const float inv_streams = 1.0F / static_cast<float>(kStreams);
    {
        const auto* m4 = reinterpret_cast<const float4*>(m_in);
        auto* ms       = reinterpret_cast<float4*>(m);
        for (int i = tid; i < columns * rank / 4; i += kUpV4Threads) { ms[i] = __ldg(m4 + i); }
    }
    for (int i = tid; i < kStreams * columns; i += kUpV4Threads) { inv[i] = __ldg(inv_in + i); }
    __syncthreads();

    // 3. Groups of up to kUpTokens tokens sized to the call (6 columns run 4 + 2), each group's
    // tokens computed as one.
    int t0 = 0;
#pragma unroll 1
    for (; t0 + kUpTokens <= columns; t0 += kUpTokens) { hc_up_v4_tokens<kUpTokens>(wq, m, u, t0, rank, lane, warp); }
    switch (columns - t0) {
    case 3: hc_up_v4_tokens<3>(wq, m, u, t0, rank, lane, warp); break;
    case 2: hc_up_v4_tokens<2>(wq, m, u, t0, rank, lane, warp); break;
    case 1: hc_up_v4_tokens<1>(wq, m, u, t0, rank, lane, warp); break;
    default: break;
    }
    __syncthreads();

    // 4. The collapse, K1b's expressions in its order.
    if (de >= kHidden) { return; }
    for (int te = te0; te < columns; te += kCollapseTokens) {
        float r[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            r[s] = __bfloat162float(
                __ldg(residual + static_cast<std::int64_t>(te) * width + static_cast<std::int64_t>(s) * kHidden + de));
        }
        float sum = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float rn = r[s] * inv[s * columns + te] * w_bias[s];
            sum += sigmoidf(u[(te * kStreams + s) * kUpFeatures + fe]) * rn;
        }
        x[static_cast<std::int64_t>(te) * kHidden + de] = __float2bfloat16_rn(sum * inv_streams);
    }
}

// ---------------------------------------------------------------------------
// TMA/SMEM-staged Q8 fused pair (T = 1..28, including PendingInject at T = 1).
//
// Both kernels fit in a single wave on SM120 (down: 41 x 4 = 164 CTAs; up: 160 CTAs) with 256
// threads, <= 128 regs/thread (0 spills), and combined SMEM <= 84 KiB (<= 64 KiB for T = 1..6) so
// down and up co-reside 1-to-1 via PDL across all T = 1..28.
//
// - Down (256 threads, 24.8 KiB SMEM for every T): TMA-stages 100% of W_down (+64 B/row bank-free
//   stride for uint2 LDS.64) before pdl::wait_for_dependencies(), computes per-column RMSNorm on 1
//   warp/column, and runs zero-Rn-SMEM uint4 LDG.128 dot products (16 FMAs per load, hoisting
//   wb = w * (1 + norm_weight) once per group-pair and inv[c] after reduction).
// - Up (256 threads, 28..58 KiB SMEM): TMA-stages all 64 rows of W_up before
//   pdl::wait_for_dependencies() and runs a single-pass 2-term TF32 Tensor Core MMA
//   (mma.sync.aligned.m16n8k8.f32.tf32, 21-bit mantissa -> exact FP64 oracle accuracy; int8 codes
//   are exact in TF32 and FP16 group scales apply in FP32 once per 32-element group) across 4
//   streams x 2 K-splits, collapsing directly from the 2 K-split partials in 1 barrier.
// Both kernels execute the identical per-column reduction order across all T = 1..28.

constexpr int kDownReduceChunk   = 6;

__device__ __forceinline__ void hc_bulk_load(void* destination, const void* source, std::uint32_t bytes,
                                             std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :
                 : "r"(smem_addr(destination)), "l"(source), "r"(bytes), "r"(smem_addr(barrier))
                 : "memory");
}

__device__ __forceinline__ float qwarp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

__device__ __forceinline__ std::uint32_t f32_to_tf32(float v) {
    std::uint32_t out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ void split_tf32(float v, std::uint32_t& hi, std::uint32_t& lo) {
    hi = f32_to_tf32(v);
    lo = f32_to_tf32(v - __uint_as_float(hi));
}

__device__ __forceinline__ void mma_m16n8k8_tf32(float (&d)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                                                 std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Down helper: each warp owns kSplitGP scale-group pairs (kHidden/8 elements) x 2 rows per quarter-warp,
// loading full 128-byte cache lines of BF16 R via uint4 LDG.128 (16 FMAs per load, zero Rn SMEM).
template <int kHidden, int Cols, bool WithPending>
__device__ __forceinline__ void hc_down_tma_q8_cols(
    const bf16* __restrict__ residual, const bf16* __restrict__ w_norm, const uint2* rc0_u2, const std::uint16_t* rs0,
    const uint2* rc1_u2, const std::uint16_t* rs1, const float* inv, float (&kpart)[8][kDownRows][kDownReduceChunk],
    float* row_sums, int row_sums_stride, int s, int c0, int tid, int ks, int q, int l, const bf16* y_inj,
    float a_inj) {
    static_assert(kHidden % 512 == 0);
    constexpr int width    = kStreams * kHidden;
    constexpr int kSplitGP = (kHidden / 64) / 8; // group-pairs per warp (5 at H=2560, 4 at H=2048)
    const int gp0          = ks * kSplitGP;
    const int sc_half      = l >> 2;

    float acc0[Cols], acc1[Cols];
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        acc0[c] = 0.0F;
        acc1[c] = 0.0F;
    }
#pragma unroll
    for (int gpi = 0; gpi < kSplitGP; ++gpi) {
        const int gp    = gp0 + gpi;
        const int g     = gp * 2 + sc_half;
        const int k_idx = gp * 64 + l * 8;
        const uint4 wb  = load_ldg<uint4>(w_norm + k_idx);
        float bv[8], w0[8], w1[8];
        bf16x8_bits_to_floats(wb, bv);
        Q8Codec::decode({rc0_u2[gp * 8 + l], half_bits_to_float(rs0[g])}, w0);
        Q8Codec::decode({rc1_u2[gp * 8 + l], half_bits_to_float(rs1[g])}, w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float bp = 1.0F + bv[j];
            w0[j] *= bp;
            w1[j] *= bp;
        }
        int c = 0;
#pragma unroll
        for (; c + 2 <= Cols; c += 2) {
            const bf16* r0_ptr =
                residual + static_cast<std::int64_t>(c0 + c) * width + static_cast<std::int64_t>(s) * kHidden + k_idx;
            const bf16* r1_ptr = r0_ptr + width;
            const uint4 ru0    = load_ldg<uint4>(r0_ptr);
            const uint4 ru1    = load_ldg<uint4>(r1_ptr);
            float rv0[8], rv1[8];
            bf16x8_bits_to_floats(ru0, rv0);
            bf16x8_bits_to_floats(ru1, rv1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc0[c]     = fmaf(w0[j], rv0[j], acc0[c]);
                acc1[c]     = fmaf(w1[j], rv0[j], acc1[c]);
                acc0[c + 1] = fmaf(w0[j], rv1[j], acc0[c + 1]);
                acc1[c + 1] = fmaf(w1[j], rv1[j], acc1[c + 1]);
            }
        }
        if constexpr (Cols % 2 == 1) {
            const bf16* r_ptr =
                residual + static_cast<std::int64_t>(c0 + c) * width + static_cast<std::int64_t>(s) * kHidden + k_idx;
            uint4 ru = load_ldg<uint4>(r_ptr);
            if constexpr (WithPending) {
                if (y_inj != nullptr) { ru = inject8(ru, load_ldg<uint4>(y_inj + k_idx), a_inj); }
            }
            float rv[8];
            bf16x8_bits_to_floats(ru, rv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc0[c] = fmaf(w0[j], rv[j], acc0[c]);
                acc1[c] = fmaf(w1[j], rv[j], acc1[c]);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < Cols; b += kDownReduceChunk) {
        const int n = b + kDownReduceChunk <= Cols ? kDownReduceChunk : (Cols - b);
        if (b > 0) { __syncthreads(); }
#pragma unroll
        for (int j = 0; j < kDownReduceChunk; ++j) {
            if (b + j < Cols) {
                const float s0 = qwarp_sum(acc0[b + j]);
                const float s1 = qwarp_sum(acc1[b + j]);
                if (l == 0) {
                    kpart[ks][q][j]     = s0;
                    kpart[ks][q + 4][j] = s1;
                }
            }
        }
        __syncthreads();
        if (tid < kDownRows * n) {
            const int r = tid / n, j = tid % n;
            const float sum = kpart[0][r][j] + kpart[1][r][j] + kpart[2][r][j] + kpart[3][r][j] + kpart[4][r][j] +
                              kpart[5][r][j] + kpart[6][r][j] + kpart[7][r][j];
            row_sums[r * row_sums_stride + c0 + b + j] = sum * inv[c0 + b + j];
        }
    }
}

// Down (T = 1..28, Q8, 164 CTAs = 41 x 4 clusters, 256 threads, 24.8 KiB SMEM): stages 100% of W_down
// via TMA before pdl::wait_for_dependencies(), computes per-column RMSNorm on 1 warp/column, and
// runs zero-Rn-SMEM uint4 dot products (FixedCols > 0: single pass for T = 1..6, 12, 18; FixedCols == 0:
// 6-column chunks for arbitrary T = 7..28).
template <int kHidden, int FixedCols>
__global__ __cluster_dims__(1, kStreams, 1) __launch_bounds__(kDownThreads, 2) void hc_down_tma_q8_kernel(
    const bf16* __restrict__ residual, const bf16* __restrict__ norm_weight, Q8Codec::Params down, int rows, int rank,
    int dyn_columns, float eps, float* __restrict__ m_out, float* __restrict__ inject, float* __restrict__ inv_out,
    PendingInject pending) {
    static_assert(FixedCols == 0 || (FixedCols >= 1 && FixedCols <= kHcMixFusedMaxColumns));
    constexpr int kChunks     = kHidden / 256;
    constexpr int kCodeStride = kDownTmaCodeStride<kHidden>;
    constexpr int width       = kStreams * kHidden;
    constexpr int kCodeBytes  = kDownRows * kCodeStride;
    constexpr int kScaleCount = kDownRows * (kHidden / 32);
    constexpr int kRowStride  = FixedCols > 0 ? FixedCols : kHcMixFusedMaxColumns;
    const int columns         = FixedCols > 0 ? FixedCols : dyn_columns;

    extern __shared__ __align__(16) std::uint8_t smem_down_tma[];
    auto* w_codes  = smem_down_tma;
    auto* w_scales = reinterpret_cast<std::uint16_t*>(smem_down_tma + kCodeBytes);

    __shared__ __align__(8) std::uint64_t bar;
    __shared__ float inv[kHcMixFusedMaxColumns];
    __shared__ float kpart[8][kDownRows][kDownReduceChunk];
    __shared__ float row_sums[kDownRows * kRowStride];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int s    = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * kDownRows;

    if (tid == 0) { cta_mbarrier_init(&bar, 1); }
    cta_mbarrier_fence_init();
    __syncthreads();
    if (tid == 0) {
        constexpr std::uint32_t kTxBytes = static_cast<std::uint32_t>(kDownRows * kHidden + kScaleCount * 2);
        cta_mbarrier_arrive_expect_tx(&bar, kTxBytes);
        const int scale_row_bytes = (down.padded_k / 32) * 2;
#pragma unroll
        for (int r = 0; r < kDownRows; ++r) {
            const std::int64_t src = row0 + r < rows ? (row0 + r) : 0;
            hc_bulk_load(w_codes + r * kCodeStride,
                         down.codes + src * down.padded_k + static_cast<std::int64_t>(s) * kHidden, kHidden, &bar);
            hc_bulk_load(w_scales + r * (kHidden / 32),
                         down.scales + src * scale_row_bytes + static_cast<std::int64_t>(s) * (kHidden / 32) * 2,
                         (kHidden / 32) * 2, &bar);
        }
    }
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();

    float a_inj       = 0.0F;
    const bf16* y_inj = nullptr;
    if constexpr (FixedCols == 1) {
        if (pending.y != nullptr) {
            a_inj = pending.inject[s];
            y_inj = pending.y;
            if (blockIdx.x == 0 && tid == 0) { pending.saved[s] = a_inj; }
        }
    }
    for (int c = warp; c < columns; c += kDownRows) {
        const bf16* r = residual + static_cast<std::int64_t>(c) * width + static_cast<std::int64_t>(s) * kHidden;
        float ss      = 0.0F;
#pragma unroll
        for (int m = 0; m < kChunks; ++m) {
            const int i = (m * 32 + lane) * 8;
            uint4 u     = load_ldg<uint4>(r + i);
            if constexpr (FixedCols == 1) {
                if (y_inj != nullptr) { u = inject8(u, load_ldg<uint4>(y_inj + i), a_inj); }
            }
            float v[8];
            bf16x8_bits_to_floats(u, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) { ss += v[j] * v[j]; }
        }
        const float total = warp_sum(ss);
        if (lane == 0) {
            const float ic = rsqrtf(total / static_cast<float>(kHidden) + eps);
            inv[c]         = ic;
            if (blockIdx.x == 0) { inv_out[static_cast<std::int64_t>(s) * columns + c] = ic; }
        }
    }
    cta_mbarrier_wait(&bar, 0);
    __syncthreads();

    const bf16* w_norm = norm_weight + static_cast<std::int64_t>(s) * kHidden;
    const int ks       = warp;
    const int q        = lane >> 3;
    const int l        = lane & 7;
    const auto* rc0_u2 = reinterpret_cast<const uint2*>(w_codes + q * kCodeStride);
    const auto* rc1_u2 = reinterpret_cast<const uint2*>(w_codes + (q + 4) * kCodeStride);
    const auto* rs0    = w_scales + q * (kHidden / 32);
    const auto* rs1    = w_scales + (q + 4) * (kHidden / 32);

    if constexpr (FixedCols > 0) {
        hc_down_tma_q8_cols<kHidden, FixedCols, FixedCols == 1>(residual, w_norm, rc0_u2, rs0, rc1_u2, rs1, inv, kpart,
                                                                row_sums, kRowStride, s, 0, tid, ks, q, l, y_inj,
                                                                a_inj);
    } else {
        int c0 = 0;
#pragma unroll 1
        for (; c0 + kDownReduceChunk <= columns; c0 += kDownReduceChunk) {
            if (c0 > 0) { __syncthreads(); }
            hc_down_tma_q8_cols<kHidden, kDownReduceChunk, false>(residual, w_norm, rc0_u2, rs0, rc1_u2, rs1, inv,
                                                                  kpart, row_sums, kRowStride, s, c0, tid, ks, q, l,
                                                                  nullptr, 0.0F);
        }
        if (c0 < columns) {
            if (c0 > 0) { __syncthreads(); }
            switch (columns - c0) {
            case 5:
                hc_down_tma_q8_cols<kHidden, 5, false>(residual, w_norm, rc0_u2, rs0, rc1_u2, rs1, inv, kpart, row_sums,
                                                       kRowStride, s, c0, tid, ks, q, l, nullptr, 0.0F);
                break;
            case 4:
                hc_down_tma_q8_cols<kHidden, 4, false>(residual, w_norm, rc0_u2, rs0, rc1_u2, rs1, inv, kpart, row_sums,
                                                       kRowStride, s, c0, tid, ks, q, l, nullptr, 0.0F);
                break;
            case 3:
                hc_down_tma_q8_cols<kHidden, 3, false>(residual, w_norm, rc0_u2, rs0, rc1_u2, rs1, inv, kpart, row_sums,
                                                       kRowStride, s, c0, tid, ks, q, l, nullptr, 0.0F);
                break;
            case 2:
                hc_down_tma_q8_cols<kHidden, 2, false>(residual, w_norm, rc0_u2, rs0, rc1_u2, rs1, inv, kpart, row_sums,
                                                       kRowStride, s, c0, tid, ks, q, l, nullptr, 0.0F);
                break;
            default:
                hc_down_tma_q8_cols<kHidden, 1, false>(residual, w_norm, rc0_u2, rs0, rc1_u2, rs1, inv, kpart, row_sums,
                                                       kRowStride, s, c0, tid, ks, q, l, nullptr, 0.0F);
                break;
            }
        }
    }

    namespace cg              = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    if (cluster.block_rank() == 0 && tid < kDownRows * columns) {
        const int r = tid / columns, t = tid % columns;
        const int k = row0 + r;
        if (k < rows) {
            float z = 0.0F;
#pragma unroll
            for (int sq = 0; sq < kStreams; ++sq) {
                z += cluster.map_shared_rank(&row_sums[0], sq)[r * kRowStride + t];
            }
            const float v = z * (1.0F / static_cast<float>(kStreams));
            if (k < rank) {
                m_out[t * rank + k] = v * sigmoidf(v);
            } else if (inject != nullptr) {
                if constexpr (FixedCols == 1) {
                    if (pending.y != nullptr) {
                        m_out[rank + (k - rank)] = 2.0F * sigmoidf(v);
                    } else {
                        inject[k - rank] = 2.0F * sigmoidf(v);
                    }
                } else {
                    inject[static_cast<std::int64_t>(t) * kStreams + (k - rank)] = 2.0F * sigmoidf(v);
                }
            }
        }
    }
    cluster.sync();
}

// Up TF32 Tensor Core dot helper (256 threads = 4 streams x 2 K-splits): each warp computes one
// m16 (all 16 features of stream s) x N_tiles*8 output tile over half of the scale groups in a
// single pass over W_up. Int8 codes are exact in TF32; FP16 group scales are applied in FP32 once
// per 32-element group after the 4 k=8 MMAs.
template <int NTiles>
__device__ __forceinline__ void hc_up_tma_q8_mma(
    const std::uint8_t* w_codes, const std::uint16_t* w_scales, const float4* m4, float* kpart, int kpart_half,
    int padded_k, int sc_stride, int groups, int columns, int s, int ks, int lane) {
    const int gid       = lane >> 2; // 0..7: feature row (gid, gid+8) and token within n8 tile
    const int tid4      = lane & 3;  // 0..3: float4 lane within half-group, token pair (2*tid4, +1)
    const int half_g    = groups >> 1;
    const int g0        = ks * half_g;
    const int m_stride4 = groups * 8;

    const std::size_t row_lo = static_cast<std::size_t>(s) * kUpFeatures + gid;
    const std::size_t row_hi = row_lo + 8;
    const auto* wlo_u32      = reinterpret_cast<const std::uint32_t*>(w_codes + row_lo * padded_k);
    const auto* whi_u32      = reinterpret_cast<const std::uint32_t*>(w_codes + row_hi * padded_k);
    const auto* sclo_p       = w_scales + row_lo * sc_stride;
    const auto* schi_p       = w_scales + row_hi * sc_stride;

    float acc[NTiles][4];
#pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        acc[nt][0] = 0.0F;
        acc[nt][1] = 0.0F;
        acc[nt][2] = 0.0F;
        acc[nt][3] = 0.0F;
    }

    auto run_half = [&](auto g_count) {
        constexpr int HG = decltype(g_count)::value;
        const int limit  = HG > 0 ? HG : half_g;
#pragma unroll
        for (int gi = 0; gi < limit; ++gi) {
            const int g       = g0 + gi;
            const float sc_lo = half_bits_to_float(sclo_p[g]);
            const float sc_hi = half_bits_to_float(schi_p[g]);
            const std::uint32_t clo0 = wlo_u32[g * 8 + tid4];
            const std::uint32_t clo1 = wlo_u32[g * 8 + tid4 + 4];
            const std::uint32_t chi0 = whi_u32[g * 8 + tid4];
            const std::uint32_t chi1 = whi_u32[g * 8 + tid4 + 4];
            // Exact TF32 bit patterns of int8 codes for the 4 k=8 steps (bytes 0..3 of clo/chi).
            std::uint32_t a[4][4];
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int sh = step * 8;
                a[step][0]   = __float_as_uint(static_cast<float>(static_cast<std::int8_t>(clo0 >> sh)));
                a[step][1]   = __float_as_uint(static_cast<float>(static_cast<std::int8_t>(chi0 >> sh)));
                a[step][2]   = __float_as_uint(static_cast<float>(static_cast<std::int8_t>(clo1 >> sh)));
                a[step][3]   = __float_as_uint(static_cast<float>(static_cast<std::int8_t>(chi1 >> sh)));
            }
#pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                const int tok = nt * 8 + gid;
                float4 m_lo   = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
                float4 m_hi   = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
                if (tok < columns) {
                    m_lo = m4[tok * m_stride4 + g * 8 + tid4];
                    m_hi = m4[tok * m_stride4 + g * 8 + tid4 + 4];
                }
                float gacc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
                std::uint32_t b0h, b0l, b1h, b1l;
                split_tf32(m_lo.x, b0h, b0l);
                split_tf32(m_hi.x, b1h, b1l);
                mma_m16n8k8_tf32(gacc, a[0][0], a[0][1], a[0][2], a[0][3], b0h, b1h);
                mma_m16n8k8_tf32(gacc, a[0][0], a[0][1], a[0][2], a[0][3], b0l, b1l);
                split_tf32(m_lo.y, b0h, b0l);
                split_tf32(m_hi.y, b1h, b1l);
                mma_m16n8k8_tf32(gacc, a[1][0], a[1][1], a[1][2], a[1][3], b0h, b1h);
                mma_m16n8k8_tf32(gacc, a[1][0], a[1][1], a[1][2], a[1][3], b0l, b1l);
                split_tf32(m_lo.z, b0h, b0l);
                split_tf32(m_hi.z, b1h, b1l);
                mma_m16n8k8_tf32(gacc, a[2][0], a[2][1], a[2][2], a[2][3], b0h, b1h);
                mma_m16n8k8_tf32(gacc, a[2][0], a[2][1], a[2][2], a[2][3], b0l, b1l);
                split_tf32(m_lo.w, b0h, b0l);
                split_tf32(m_hi.w, b1h, b1l);
                mma_m16n8k8_tf32(gacc, a[3][0], a[3][1], a[3][2], a[3][3], b0h, b1h);
                mma_m16n8k8_tf32(gacc, a[3][0], a[3][1], a[3][2], a[3][3], b0l, b1l);
                acc[nt][0] = fmaf(sc_lo, gacc[0], acc[nt][0]);
                acc[nt][1] = fmaf(sc_lo, gacc[1], acc[nt][1]);
                acc[nt][2] = fmaf(sc_hi, gacc[2], acc[nt][2]);
                acc[nt][3] = fmaf(sc_hi, gacc[3], acc[nt][3]);
            }
        }
    };
    if (half_g == 5) {
        run_half(std::integral_constant<int, 5>{});
    } else if (half_g == 4) {
        run_half(std::integral_constant<int, 4>{});
    } else {
        run_half(std::integral_constant<int, 0>{});
    }

    // Write directly to dedicated kpart (avoids an extra __syncthreads() before writing).
#pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        const int t0 = nt * 8 + 2 * tid4;
        const int t1 = t0 + 1;
        if (t0 < columns) {
            kpart[ks * kpart_half + (t0 * kStreams + s) * kUpFeatures + gid]     = acc[nt][0];
            kpart[ks * kpart_half + (t0 * kStreams + s) * kUpFeatures + gid + 8] = acc[nt][2];
        }
        if (t1 < columns) {
            kpart[ks * kpart_half + (t1 * kStreams + s) * kUpFeatures + gid]     = acc[nt][1];
            kpart[ks * kpart_half + (t1 * kStreams + s) * kUpFeatures + gid + 8] = acc[nt][3];
        }
    }
}

// Up (T = 1..28, Q8, 160 CTAs = 1 wave, 256 threads): TMA-stages all 64 rows of W_up before
// pdl::wait_for_dependencies(), runs a single-pass TF32 Tensor Core MMA (4 streams x 2 K-splits,
// exact int8 codes with FP32 per-group scales), overlays kpart on w_codes (0 extra SMEM), and
// collapses all T tokens in one pass.
template <int kHidden, int FixedCols>
// FixedCols == 0 requests up to 98 KB dynamic SMEM (1 CTA/SM max); min-blocks=1 avoids an 8 B spill.
__global__ __launch_bounds__(kUpV4Threads, FixedCols == 0 ? 1 : 2) void hc_up_tma_q8_kernel(
    const float* __restrict__ m_in, const float* __restrict__ inv_in, bf16* __restrict__ residual,
    const bf16* __restrict__ norm_weight, Q8Codec::Params up, int rank, int dyn_columns, float* __restrict__ inject,
    bf16* __restrict__ x, PendingInject pending) {
    static_assert(FixedCols == 0 || (FixedCols >= 1 && FixedCols <= kHcMixFusedMaxColumns));
    constexpr int width           = kStreams * kHidden;
    constexpr int kRows64         = kStreams * kUpFeatures;
    const int columns             = FixedCols > 0 ? FixedCols : dyn_columns;
    const int groups              = rank / 32;
    const int sc_stride           = up.padded_k / 32;
    const std::size_t code_bytes  = static_cast<std::size_t>(kStreams) * kUpFeatures * up.padded_k;
    const std::size_t scale_bytes = static_cast<std::size_t>(kStreams) * kUpFeatures * sc_stride * 2;
    const std::size_t m_bytes     = static_cast<std::size_t>(columns) * rank * sizeof(float);
    const std::size_t inv_bytes   = (static_cast<std::size_t>(kStreams) * columns * sizeof(float) + 15) & ~15ULL;

    extern __shared__ __align__(16) std::uint8_t smem_up_tma[];
    auto* w_codes  = smem_up_tma;
    auto* w_scales = reinterpret_cast<std::uint16_t*>(smem_up_tma + code_bytes);
    auto* m_smem   = reinterpret_cast<float*>(smem_up_tma + code_bytes + scale_bytes);
    auto* inv      = reinterpret_cast<float*>(smem_up_tma + code_bytes + scale_bytes + m_bytes);
    auto* kpart    = reinterpret_cast<float*>(smem_up_tma + code_bytes + scale_bytes + m_bytes + inv_bytes);

    __shared__ __align__(8) std::uint64_t bar_w;
    __shared__ __align__(8) std::uint64_t bar_m;
    __shared__ float w_bias[kStreams][kUpFeatures];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = static_cast<int>(blockIdx.x) * kUpFeatures;

    if (tid == 0) {
        cta_mbarrier_init(&bar_w, 1);
        cta_mbarrier_init(&bar_m, 1);
    }
    cta_mbarrier_fence_init();
    __syncthreads();

    if (tid == 0) {
        cta_mbarrier_arrive_expect_tx(&bar_w, static_cast<std::uint32_t>(code_bytes + scale_bytes));
        const int stream_code_bytes  = kUpFeatures * up.padded_k;
        const int stream_scale_bytes = kUpFeatures * sc_stride * 2;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const std::int64_t row0 = static_cast<std::int64_t>(s) * kHidden + d0;
            hc_bulk_load(w_codes + s * stream_code_bytes, up.codes + row0 * up.padded_k,
                         static_cast<std::uint32_t>(stream_code_bytes), &bar_w);
            hc_bulk_load(w_scales + s * (kUpFeatures * sc_stride), up.scales + row0 * (sc_stride * 2),
                         static_cast<std::uint32_t>(stream_scale_bytes), &bar_w);
        }
    }
    if (tid < kStreams * kUpFeatures) {
        const int s = tid >> 4, f = tid & 15;
        w_bias[s][f] = 1.0F + __bfloat162float(norm_weight[static_cast<std::int64_t>(s) * kHidden + d0 + f]);
    }

    pdl::wait_for_dependencies();
    pdl::trigger_dependents();

    if (tid == 0) {
        cta_mbarrier_arrive_expect_tx(&bar_m, static_cast<std::uint32_t>(m_bytes));
        hc_bulk_load(m_smem, m_in, static_cast<std::uint32_t>(m_bytes), &bar_m);
    }
    for (int i = tid; i < kStreams * columns; i += kUpV4Threads) { inv[i] = __ldg(inv_in + i); }
    if constexpr (FixedCols == 1) {
        if (pending.y != nullptr && inject != nullptr && blockIdx.x == 0 && tid < kStreams) {
            inject[tid] = __ldg(m_in + rank + tid);
        }
    }
    cta_mbarrier_wait(&bar_w, 0);
    cta_mbarrier_wait(&bar_m, 0);
    __syncthreads();

    const int s          = warp & 3;
    const int ks         = warp >> 2;
    const int kpart_half = columns * kRows64;
    const auto* m4       = reinterpret_cast<const float4*>(m_smem);

    if constexpr (FixedCols >= 1 && FixedCols <= 8) {
        hc_up_tma_q8_mma<1>(w_codes, w_scales, m4, kpart, kpart_half, up.padded_k, sc_stride, groups, columns, s, ks,
                            lane);
    } else if constexpr (FixedCols == 12) {
        hc_up_tma_q8_mma<2>(w_codes, w_scales, m4, kpart, kpart_half, up.padded_k, sc_stride, groups, columns, s, ks,
                            lane);
    } else if constexpr (FixedCols == 18) {
        hc_up_tma_q8_mma<3>(w_codes, w_scales, m4, kpart, kpart_half, up.padded_k, sc_stride, groups, columns, s, ks,
                            lane);
    } else {
        if (columns <= 8) {
            hc_up_tma_q8_mma<1>(w_codes, w_scales, m4, kpart, kpart_half, up.padded_k, sc_stride, groups, columns, s,
                                ks, lane);
        } else if (columns <= 16) {
            hc_up_tma_q8_mma<2>(w_codes, w_scales, m4, kpart, kpart_half, up.padded_k, sc_stride, groups, columns, s,
                                ks, lane);
        } else if (columns <= 24) {
            hc_up_tma_q8_mma<3>(w_codes, w_scales, m4, kpart, kpart_half, up.padded_k, sc_stride, groups, columns, s,
                                ks, lane);
        } else {
            hc_up_tma_q8_mma<4>(w_codes, w_scales, m4, kpart, kpart_half, up.padded_k, sc_stride, groups, columns, s,
                                ks, lane);
        }
    }
    __syncthreads();

    const int fe = tid & 15, te0 = tid >> 4;
    const int de = d0 + fe;
    if (de < kHidden) {
        const float inv_streams = 1.0F / static_cast<float>(kStreams);
        for (int te = te0; te < columns; te += kUpV4Threads / kUpFeatures) {
            float r[kStreams];
            if constexpr (FixedCols == 1) {
                if (pending.y != nullptr) {
                    const float yv = __bfloat162float(pending.y[de]);
                    bf16* rps[kStreams];
                    float raw[kStreams];
#pragma unroll
                    for (int sq = 0; sq < kStreams; ++sq) {
                        rps[sq] = residual + static_cast<std::int64_t>(sq) * kHidden + de;
                        raw[sq] = __bfloat162float(*rps[sq]);
                    }
#pragma unroll
                    for (int sq = 0; sq < kStreams; ++sq) {
                        const bf16 updated = __float2bfloat16_rn(raw[sq] + pending.saved[sq] * yv);
                        *rps[sq]           = updated;
                        r[sq]              = __bfloat162float(updated);
                    }
                } else {
#pragma unroll
                    for (int sq = 0; sq < kStreams; ++sq) {
                        r[sq] = __bfloat162float(__ldg(residual + static_cast<std::int64_t>(sq) * kHidden + de));
                    }
                }
            } else {
#pragma unroll
                for (int sq = 0; sq < kStreams; ++sq) {
                    r[sq] = __bfloat162float(__ldg(residual + static_cast<std::int64_t>(te) * width +
                                                   static_cast<std::int64_t>(sq) * kHidden + de));
                }
            }
            float sum = 0.0F;
#pragma unroll
            for (int sq = 0; sq < kStreams; ++sq) {
                const int idx  = (te * kStreams + sq) * kUpFeatures + fe;
                const float uv = kpart[idx] + kpart[kpart_half + idx];
                const float rn = r[sq] * inv[sq * columns + te] * w_bias[sq][fe];
                sum += sigmoidf(uv) * rn;
            }
            x[static_cast<std::int64_t>(te) * kHidden + de] = __float2bfloat16_rn(sum * inv_streams);
        }
    }
}

std::size_t q8_tma_up_smem(int padded_k, int rank, int columns) noexcept {
    const std::size_t code_bytes  = static_cast<std::size_t>(kStreams) * kUpFeatures * padded_k;
    const std::size_t scale_bytes = static_cast<std::size_t>(kStreams) * kUpFeatures * (padded_k / 32) * 2;
    const std::size_t m_bytes     = static_cast<std::size_t>(columns) * rank * sizeof(float);
    const std::size_t inv_bytes   = (static_cast<std::size_t>(kStreams) * columns * sizeof(float) + 15) & ~15ULL;
    const std::size_t kpart_bytes = 2 * static_cast<std::size_t>(columns) * kStreams * kUpFeatures * sizeof(float);
    return code_bytes + scale_bytes + m_bytes + inv_bytes + kpart_bytes;
}

bool q8_tma_eligible(const Q8Codec::Params& down, const Q8Codec::Params& up, const void* residual,
                     const void* norm_weight, const void* partial, int rank, int columns,
                     const PendingInject& pending) noexcept {
    if (columns < 1 || columns > kHcMixFusedMaxColumns) { return false; }
    if (reinterpret_cast<std::uintptr_t>(residual) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(norm_weight) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(partial) % 16 != 0) {
        return false;
    }
    if (pending.y != nullptr && columns != 1) { return false; }
    if (rank % 64 != 0 || rank > kMaxRank || down.padded_k % 256 != 0 || up.padded_k % 128 != 0 ||
        up.padded_k > kMaxRank) {
        return false;
    }
    if (q8_tma_up_smem(up.padded_k, rank, columns) > 98 * 1024) { return false; }
    return reinterpret_cast<std::uintptr_t>(down.codes) % 16 == 0 &&
           reinterpret_cast<std::uintptr_t>(down.scales) % 16 == 0 &&
           reinterpret_cast<std::uintptr_t>(up.codes) % 16 == 0 &&
           reinterpret_cast<std::uintptr_t>(up.scales) % 16 == 0;
}

template <int kHidden>
void launch_tma_q8(const Tensor& residual, const Tensor& norm_weight, Q8Codec::Params down, Q8Codec::Params up,
                   int down_rows, int rank, int streams, float eps, Tensor& x, Tensor* inject, float* partial,
                   float* inv, PendingInject pending, cudaStream_t stream) {
    const int columns         = residual.ne[1];
    const std::size_t up_smem = q8_tma_up_smem(up.padded_k, rank, columns);
    const dim3 up_grid((kHidden + kUpFeatures - 1) / kUpFeatures);
    const dim3 down_grid((down_rows + kDownRows - 1) / kDownRows, streams);
    constexpr std::size_t kDownSmem = static_cast<std::size_t>(kDownRows) * kDownTmaCodeStride<kHidden> +
                                      static_cast<std::size_t>(kDownRows) * (kHidden / 32) * 2;
    static const bool configured = [] {
        auto cfg_up = [](auto kernel, int smem, bool max_shared) {
            check_launch(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem),
                         "tma up smem");
            if (max_shared) {
                check_launch(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                  cudaSharedmemCarveoutMaxShared),
                             "tma up carveout");
            }
        };
        cfg_up(hc_up_tma_q8_kernel<kHidden, 1>, static_cast<int>(q8_tma_up_smem(kMaxRank, kMaxRank, 1)), false);
        cfg_up(hc_up_tma_q8_kernel<kHidden, 2>, static_cast<int>(q8_tma_up_smem(kMaxRank, kMaxRank, 2)), false);
        cfg_up(hc_up_tma_q8_kernel<kHidden, 3>, static_cast<int>(q8_tma_up_smem(kMaxRank, kMaxRank, 3)), false);
        cfg_up(hc_up_tma_q8_kernel<kHidden, 4>, static_cast<int>(q8_tma_up_smem(kMaxRank, kMaxRank, 4)), false);
        cfg_up(hc_up_tma_q8_kernel<kHidden, 5>, static_cast<int>(q8_tma_up_smem(kMaxRank, kMaxRank, 5)), false);
        cfg_up(hc_up_tma_q8_kernel<kHidden, 6>, static_cast<int>(q8_tma_up_smem(kMaxRank, kMaxRank, 6)), false);
        cfg_up(hc_up_tma_q8_kernel<kHidden, 12>, static_cast<int>(q8_tma_up_smem(kMaxRank, kMaxRank, 12)), true);
        cfg_up(hc_up_tma_q8_kernel<kHidden, 18>, static_cast<int>(q8_tma_up_smem(kMaxRank, kMaxRank, 18)), true);
        cfg_up(hc_up_tma_q8_kernel<kHidden, 0>, 98 * 1024, true);
        return true;
    }();
    (void)configured;

    auto launch_down = [&](auto fixed_tag) {
        constexpr int F = decltype(fixed_tag)::value;
        check_launch(pdl::launch_consumer({down_grid, dim3(kDownThreads), kDownSmem, stream},
                                          hc_down_tma_q8_kernel<kHidden, F>,
                                          static_cast<const bf16*>(residual.data),
                                          static_cast<const bf16*>(norm_weight.data), down, down_rows, rank, columns,
                                          eps, partial, inject != nullptr ? static_cast<float*>(inject->data) : nullptr,
                                          inv, F == 1 ? pending : PendingInject{}),
                     "down tma");
    };
    auto launch_up = [&](auto fixed_tag) {
        constexpr int F = decltype(fixed_tag)::value;
        check_launch(pdl::launch_consumer({up_grid, dim3(kUpV4Threads), up_smem, stream},
                                          hc_up_tma_q8_kernel<kHidden, F>,
                                          static_cast<const float*>(partial), static_cast<const float*>(inv),
                                          static_cast<bf16*>(residual.data), static_cast<const bf16*>(norm_weight.data),
                                          up, rank, columns,
                                          F == 1 && inject != nullptr ? static_cast<float*>(inject->data) : nullptr,
                                          static_cast<bf16*>(x.data), F == 1 ? pending : PendingInject{}),
                     "up tma");
    };
    switch (columns) {
    case 1: launch_down(std::integral_constant<int, 1>{}); break;
    case 2: launch_down(std::integral_constant<int, 2>{}); break;
    case 3: launch_down(std::integral_constant<int, 3>{}); break;
    case 4: launch_down(std::integral_constant<int, 4>{}); break;
    case 5: launch_down(std::integral_constant<int, 5>{}); break;
    case 6: launch_down(std::integral_constant<int, 6>{}); break;
    case 12: launch_down(std::integral_constant<int, 12>{}); break;
    case 18: launch_down(std::integral_constant<int, 18>{}); break;
    default: launch_down(std::integral_constant<int, 0>{}); break;
    }
    switch (columns) {
    case 1: launch_up(std::integral_constant<int, 1>{}); break;
    case 2: launch_up(std::integral_constant<int, 2>{}); break;
    case 3: launch_up(std::integral_constant<int, 3>{}); break;
    case 4: launch_up(std::integral_constant<int, 4>{}); break;
    case 5: launch_up(std::integral_constant<int, 5>{}); break;
    case 6: launch_up(std::integral_constant<int, 6>{}); break;
    case 12: launch_up(std::integral_constant<int, 12>{}); break;
    case 18: launch_up(std::integral_constant<int, 18>{}); break;
    default: launch_up(std::integral_constant<int, 0>{}); break;
    }
}

bool q8_rowsplit(const Weight& w) noexcept {
    return w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit && w.qdata != nullptr &&
           w.scales != nullptr && w.padded_shape[1] % 128 == 0 && w.padded_shape[1] >= w.k;
}

int bf16_stride(const Weight& w) noexcept { return w.padded_shape[1] >= w.k ? w.padded_shape[1] : w.k; }

bool bf16_contiguous(const Weight& w) noexcept {
    return w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous && w.qdata != nullptr &&
           reinterpret_cast<std::uintptr_t>(w.qdata) % 16 == 0 && bf16_stride(w) % 8 == 0;
}

Q8Codec::Params q8_params(const Weight& w) {
    return {static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales), w.padded_shape[1]};
}

Bf16Codec::Params bf16_params(const Weight& w) { return {static_cast<const bf16*>(w.qdata), bf16_stride(w)}; }

// Launches hc_down_partials_v4_kernel in K1a's place.
template <int kHidden, class Codec>
void launch_down_v4(const Tensor& residual, const Tensor& norm_weight, typename Codec::Params down, int down_rows,
                    int rank, int streams, float eps, float* m, float* inject, float* inv, std::size_t rn_bytes,
                    cudaStream_t stream) {
    static const bool configured = [] {
        const cudaError_t error = cudaFuncSetAttribute(hc_down_partials_v4_kernel<kHidden, Codec>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       static_cast<int>(kDownSharedBytes<kHidden>));
        if (error != cudaSuccess) {
            throw std::runtime_error(std::string("hyper_connection_mix: shared memory: ") + cudaGetErrorString(error));
        }
        return true;
    }();
    (void)configured;
    check_launch(pdl::launch_consumer({dim3((down_rows + kDownRows - 1) / kDownRows, streams), dim3(kDownThreads),
                                       rn_bytes, stream},
                                      hc_down_partials_v4_kernel<kHidden, Codec>,
                                      static_cast<const bf16*>(residual.data), static_cast<const bf16*>(norm_weight.data),
                                      down, down_rows, rank, residual.ne[1], eps, m, inject, inv),
                 "down partials v4");
}

template <int kHidden, class Codec>
void launch(const Tensor& residual, const Tensor& norm_weight, typename Codec::Params down,
            typename Codec::Params up, int down_rows, int rank, int streams, float eps, Tensor& x, Tensor* inject,
            void* partials, PendingInject pending, cudaStream_t stream) {
    static const bool configured = [] {
        const cudaError_t error = cudaFuncSetAttribute(hc_down_partials_kernel<kHidden, Codec>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       static_cast<int>(kDownSharedBytes<kHidden>));
        if (error != cudaSuccess) {
            throw std::runtime_error(std::string("hyper_connection_mix: shared memory: ") + cudaGetErrorString(error));
        }
        return true;
    }();
    (void)configured;
    const int columns = residual.ne[1];
    auto* partial     = static_cast<float*>(partials);
    const std::size_t partial_bytes =
        (static_cast<std::size_t>(streams) * down_rows * columns * sizeof(float) + 255) / 256 * 256;
    auto* inv = reinterpret_cast<float*>(static_cast<std::byte*>(partials) + partial_bytes);
    const std::size_t inv_bytes = (static_cast<std::size_t>(streams) * columns * sizeof(float) + 255) / 256 * 256;
    if (pending.y != nullptr) { pending.saved = reinterpret_cast<float*>(reinterpret_cast<std::byte*>(inv) + inv_bytes); }
    if constexpr (std::is_same_v<Codec, Q8Codec>) {
        if (q8_tma_eligible(down, up, residual.data, norm_weight.data, partial, rank, columns, pending)) {
            launch_tma_q8<kHidden>(residual, norm_weight, down, up, down_rows, rank, streams, eps, x, inject, partial,
                                   inv, pending, stream);
            return;
        }
    }
    // Both kernels read their weights before pdl::enter(), so as programmatic dependents in a captured
    // graph they fetch them while the kernel before them finishes.
    // Rn for the columns of one pass only, so the up collapse fits beside a down CTA on its SM.
    const std::size_t rn_bytes =
        static_cast<std::size_t>(std::min(columns, kPassColumns)) * kHidden * sizeof(float);
    // Two or more columns take v4's read scheduling (above); the v4 K1a reads the norm weights as
    // 16-byte vectors.
    const bool v4 = columns >= 2 && reinterpret_cast<std::uintptr_t>(norm_weight.data) % 16 == 0;
    if (v4 && pending.y != nullptr) { throw std::logic_error("hyper_connection_mix: a pending inject needs K1a/K1b"); }
    if (v4) {
        // The partial workspace holds m (T x rank floats, fewer than S x down_rows x T).
        launch_down_v4<kHidden, Codec>(residual, norm_weight, down, down_rows, rank, streams, eps, partial,
                                       inject != nullptr ? static_cast<float*>(inject->data) : nullptr, inv, rn_bytes,
                                       stream);
    } else {
        check_launch(pdl::launch_consumer({dim3((down_rows + kDownRows - 1) / kDownRows, streams), dim3(kDownThreads),
                                           rn_bytes, stream},
                                          hc_down_partials_kernel<kHidden, Codec>,
                                          static_cast<const bf16*>(residual.data),
                                          static_cast<const bf16*>(norm_weight.data), down, down_rows, columns, eps,
                                          partial, inv, pending),
                     "down partials");
    }
    if (v4) {
        static const bool up_configured = [] {
            const cudaError_t error = cudaFuncSetAttribute(
                hc_up_collapse_v4_kernel<kHidden, Codec>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(static_cast<std::size_t>(kHcMixFusedMaxColumns) * kMaxRank * sizeof(float)));
            if (error != cudaSuccess) {
                throw std::runtime_error(std::string("hyper_connection_mix: shared memory: ") + cudaGetErrorString(error));
            }
            return true;
        }();
        (void)up_configured;
        const std::size_t m_bytes = static_cast<std::size_t>(columns) * rank * sizeof(float);
        check_launch(pdl::launch_consumer({dim3((kHidden + kUpFeatures - 1) / kUpFeatures), dim3(kUpV4Threads), m_bytes,
                                           stream},
                                          hc_up_collapse_v4_kernel<kHidden, Codec>, static_cast<const float*>(partial),
                                          static_cast<const float*>(inv), static_cast<const bf16*>(residual.data),
                                          static_cast<const bf16*>(norm_weight.data), up, rank, columns,
                                          static_cast<bf16*>(x.data)),
                     "up collapse v4");
        return;
    }
    check_launch(pdl::launch_consumer({dim3((kHidden + kUpFeatures - 1) / kUpFeatures), dim3(kUpThreads), 0, stream},
                                      hc_up_collapse_kernel<kHidden, Codec>, static_cast<const float*>(partial),
                                      static_cast<const float*>(inv), static_cast<bf16*>(residual.data),
                                      static_cast<const bf16*>(norm_weight.data), up, rank, down_rows, columns,
                                      inject != nullptr ? static_cast<float*>(inject->data) : nullptr,
                                      static_cast<bf16*>(x.data), pending),
                 "up collapse");
}

} // namespace

bool hc_mix_fused_supported(const Weight& down, const Weight& up, const void* norm_weight, std::int32_t hidden,
                            std::int32_t streams, std::int32_t rank, std::int32_t columns) noexcept {
    const bool codec = (q8_rowsplit(down) && q8_rowsplit(up)) || (bf16_contiguous(down) && bf16_contiguous(up));
    const bool width = columns >= 1 && (columns <= kK1MaxColumns ||
                                        (columns <= kHcMixFusedMaxColumns &&
                                         reinterpret_cast<std::uintptr_t>(norm_weight) % 16 == 0));
    const bool supported_hidden = hidden == 2560 || hidden == 2048;
    return codec && width && supported_hidden && streams == kStreams &&
           rank > 0 && rank % 8 == 0 && rank <= kMaxRank && down.k == kStreams * hidden &&
           (down.n == rank || down.n == rank + kStreams) && up.n == kStreams * hidden && up.k == rank;
}

std::size_t hc_mix_fused_workspace_bytes(std::int32_t down_rows, std::int32_t streams, std::int32_t columns) noexcept {
    const auto align = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    // Partials, inv and a pending inject's saved injects.
    return align(static_cast<std::size_t>(streams) * down_rows * columns * sizeof(float)) +
           2 * align(static_cast<std::size_t>(streams) * columns * sizeof(float));
}

bool hc_mix_fused_injects(const Tensor& residual, const Tensor& norm_weight) noexcept {
    return residual.ne[1] == 1 || reinterpret_cast<std::uintptr_t>(norm_weight.data) % 16 != 0;
}

void hc_mix_fused(const Tensor& residual, const Tensor& norm_weight, const Weight& down, const Weight& up,
                  std::int32_t streams, std::int32_t rank, float eps, Tensor& x, Tensor* inject, void* partials,
                  cudaStream_t stream, const Tensor* pending_y, const Tensor* pending_inject) {
    if (!hc_mix_fused_supported(down, up, norm_weight.data, x.ne[0], streams, rank, residual.ne[1])) {
        throw std::invalid_argument("hyper_connection_mix: the fused route does not serve this problem");
    }
    if (inject != nullptr && down.n != rank + streams) {
        throw std::invalid_argument("hyper_connection_mix: injects need the down projection's injection rows");
    }
    const PendingInject pending{pending_y != nullptr ? static_cast<const bf16*>(pending_y->data) : nullptr,
                                pending_inject != nullptr ? static_cast<const float*>(pending_inject->data) : nullptr,
                                nullptr};
    auto dispatch_hidden = [&](auto hidden_tag) {
        constexpr int H = decltype(hidden_tag)::value;
        if (down.qtype == QType::Q8_G32_FP16) {
            launch<H, Q8Codec>(residual, norm_weight, q8_params(down), q8_params(up), down.n, rank, streams, eps, x,
                               inject, partials, pending, stream);
        } else {
            launch<H, Bf16Codec>(residual, norm_weight, bf16_params(down), bf16_params(up), down.n, rank, streams, eps,
                                 x, inject, partials, pending, stream);
        }
    };
    if (x.ne[0] == 2560) {
        dispatch_hidden(std::integral_constant<int, 2560>{});
    } else {
        dispatch_hidden(std::integral_constant<int, 2048>{});
    }
}

} // namespace infernix::ops::detail
