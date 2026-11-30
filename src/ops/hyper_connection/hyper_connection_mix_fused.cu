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
constexpr int kHidden       = 2560;
constexpr int kChunks       = kHidden / 256; // a lane's 8-weight chunks per stream slice
constexpr int kMaxRank      = 512;
constexpr int kK1MaxColumns = 16; // K1a/K1b (one column, or norm weights not 16-byte aligned)
constexpr int kDownRows     = 8; // rows of W_down per CTA (a row per warp)
constexpr int kDownThreads  = kDownRows * 32;
constexpr int kPassColumns  = 8;
constexpr int kUpFeatures   = 16; // features d per CTA (a d per warp)
constexpr int kUpThreads    = kUpFeatures * 32;
constexpr std::size_t kDownSharedBytes = static_cast<std::size_t>(kPassColumns) * kHidden * sizeof(float);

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

template <class Codec>
__global__ __launch_bounds__(kDownThreads, 1) void hc_down_partials_kernel(
    const bf16* __restrict__ residual, const bf16* __restrict__ norm_weight, typename Codec::Params down, int rows,
    int columns, float eps, float* __restrict__ partial, float* __restrict__ inv_out, PendingInject pending) {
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

template <class Codec>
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
template <class Codec>
__global__ __cluster_dims__(1, kStreams, 1) __launch_bounds__(kDownThreads, 1) void hc_down_partials_v4_kernel(
    const bf16* __restrict__ residual, const bf16* __restrict__ norm_weight, typename Codec::Params down, int rows,
    int rank, int columns, float eps, float* __restrict__ m_out, float* __restrict__ inject,
    float* __restrict__ inv_out) {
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

template <class Codec>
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
// TMA/SMEM-staged Q8 fused pair (T = 1..6, including PendingInject at T = 1).
//
// Both down and up stay at <= 128 regs/thread x 256 threads (<= 32K regs/CTA, 0 stack spills)
// and fit together inside SM120's SMEM partition (<= 64 KiB for T = 1..3 so L1 keeps 64 KiB;
// <= 96 KiB for T = 4..6 under MaxShared carveout), so down (164 CTAs) and up (160 CTAs)
// co-reside 1-to-1 in a single wave via PDL. Each kernel starts its weight loads before
// pdl::wait_for_dependencies() and triggers its dependent immediately after wait_for_dependencies()
// (overlapping the dependent's weight fetch without cascading across layers). At T >= 7 combined
// SMEM exceeds 101 KiB and v4's 8-column pass stays faster. Every product, reduction and rounding
// matches K1a/K1b bit for bit.

__device__ __forceinline__ void hc_bulk_load(void* destination, const void* source, std::uint32_t bytes,
                                             std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :
                 : "r"(smem_addr(destination)), "l"(source), "r"(bytes), "r"(smem_addr(barrier))
                 : "memory");
}

// Down (T = 1, Q8, 256 threads, <= 64 regs): stages W_down + norm_weight via TMA and raw BF16 R
// directly into SMEM (33 KiB total SMEM, zero Rn staging pass, supports PendingInject).
__global__ __cluster_dims__(1, kStreams, 1) __launch_bounds__(kDownThreads, 2) void hc_down_tma_1col_q8_kernel(
    const bf16* __restrict__ residual, const bf16* __restrict__ norm_weight, Q8Codec::Params down, int rows, int rank,
    float eps, float* __restrict__ m_out, float* __restrict__ inject, float* __restrict__ inv_out,
    PendingInject pending) {
    constexpr int kCodeBytes   = kDownRows * kHidden;
    constexpr int kScaleCount  = kDownRows * (kHidden / 32);
    constexpr int kNormBytes   = kHidden * 2;
    constexpr int kWeightBytes = kCodeBytes + kScaleCount * 2 + kNormBytes;
    constexpr int kSlices      = (kHidden + kDownThreads * 8 - 1) / (kDownThreads * 8);

    extern __shared__ __align__(16) std::uint8_t smem[];
    auto* w_codes  = smem;
    auto* w_scales = reinterpret_cast<std::uint16_t*>(smem + kCodeBytes);
    auto* w_norm   = reinterpret_cast<uint4*>(smem + kCodeBytes + kScaleCount * 2);
    auto* r_smem   = reinterpret_cast<uint4*>(smem + kWeightBytes);

    __shared__ __align__(8) std::uint64_t bar;
    __shared__ float scratch[kDownRows];
    __shared__ float inv_s;
    __shared__ float row_sums[kDownRows];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int s    = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * kDownRows;

    if (tid == 0) { cta_mbarrier_init(&bar, 1); }
    cta_mbarrier_fence_init();
    __syncthreads();
    if (tid == 0) {
        cta_mbarrier_arrive_expect_tx(&bar, static_cast<std::uint32_t>(kWeightBytes));
        const int scale_row_bytes = (down.padded_k / 32) * 2;
#pragma unroll
        for (int r = 0; r < kDownRows; ++r) {
            const std::int64_t src = row0 + r < rows ? (row0 + r) : 0;
            hc_bulk_load(w_codes + r * kHidden,
                         down.codes + src * down.padded_k + static_cast<std::int64_t>(s) * kHidden, kHidden, &bar);
            hc_bulk_load(w_scales + r * (kHidden / 32),
                         down.scales + src * scale_row_bytes + static_cast<std::int64_t>(s) * (kHidden / 32) * 2,
                         (kHidden / 32) * 2, &bar);
        }
        hc_bulk_load(w_norm, norm_weight + static_cast<std::int64_t>(s) * kHidden, kNormBytes, &bar);
    }
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();

    const bf16* r     = residual + static_cast<std::int64_t>(s) * kHidden;
    float a_inj       = 0.0F;
    const bf16* y_inj = nullptr;
    if (pending.y != nullptr) {
        a_inj = pending.inject[s];
        y_inj = pending.y;
        if (blockIdx.x == 0 && tid == 0) { pending.saved[s] = a_inj; }
    }
    float sum = 0.0F;
#pragma unroll
    for (int h = 0; h < kSlices; ++h) {
        const int g = tid + kDownThreads * h;
        const int i = g * 8;
        if (i < kHidden) {
            uint4 u = load_ldg<uint4>(r + i);
            if (y_inj != nullptr) { u = inject8(u, load_ldg<uint4>(y_inj + i), a_inj); }
            r_smem[g] = u;
            float v[8];
            bf16x8_bits_to_floats(u, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) { sum += v[j] * v[j]; }
        }
    }
    const float wt = warp_sum(sum);
    if (lane == 0) { scratch[warp] = wt; }
    cta_mbarrier_wait(&bar, 0);
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
#pragma unroll
        for (int wp = 0; wp < kDownRows; ++wp) { total += scratch[wp]; }
        const float ic = rsqrtf(total / static_cast<float>(kHidden) + eps);
        inv_s          = ic;
        if (blockIdx.x == 0) { inv_out[s] = ic; }
    }
    __syncthreads();

    float acc               = 0.0F;
    const float ic          = inv_s;
    const std::uint8_t* rc  = w_codes + warp * kHidden;
    const std::uint16_t* rs = w_scales + warp * (kHidden / 32);
#pragma unroll
    for (int m = 0; m < kChunks; ++m) {
        const int g       = m * 32 + lane;
        const uint2 code  = *reinterpret_cast<const uint2*>(rc + m * 256 + lane * 8);
        const float scale = half_bits_to_float(rs[m * 8 + (lane >> 2)]);
        float wv[8], rv[8], bv[8];
        Q8Codec::decode({code, scale}, wv);
        bf16x8_bits_to_floats(r_smem[g], rv);
        bf16x8_bits_to_floats(w_norm[g], bv);
#pragma unroll
        for (int j = 0; j < 8; ++j) { acc = fmaf(wv[j], (rv[j] * ic) * (1.0F + bv[j]), acc); }
    }
    const float dot = warp_sum(acc);
    if (lane == 0) { row_sums[warp] = dot; }

    namespace cg              = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    if (cluster.block_rank() == 0 && tid < kDownRows) {
        const int k = row0 + tid;
        if (k < rows) {
            float z = 0.0F;
#pragma unroll
            for (int q = 0; q < kStreams; ++q) { z += cluster.map_shared_rank(&row_sums[0], q)[tid]; }
            const float v = z * (1.0F / static_cast<float>(kStreams));
            if (k < rank) {
                m_out[((k >> 2) & 1) * (rank / 2) + (k >> 3) * 4 + (k & 3)] = v * sigmoidf(v);
            } else if (inject != nullptr) {
                if (pending.y != nullptr) {
                    m_out[rank + (k - rank)] = 2.0F * sigmoidf(v);
                } else {
                    inject[k - rank] = 2.0F * sigmoidf(v);
                }
            }
        }
    }
    cluster.sync();
}

// Two per-lane values reduced across the warp: lane 0 holds warp_sum(v0), lane 16 holds warp_sum(v1).
__device__ __forceinline__ float warp_sum2_transposed(float v0, float v1, int lane) {
    const bool b4    = (lane & 16) != 0;
    const float keep = b4 ? v1 : v0;
    const float send = b4 ? v0 : v1;
    float total      = keep + __shfl_xor_sync(0xFFFFFFFFU, send, 16);
    total += __shfl_xor_sync(0xFFFFFFFFU, total, 8);
    total += __shfl_xor_sync(0xFFFFFFFFU, total, 4);
    total += __shfl_xor_sync(0xFFFFFFFFU, total, 2);
    total += __shfl_xor_sync(0xFFFFFFFFU, total, 1);
    return total;
}

// Four per-lane values reduced across the warp: lane 8*c holds warp_sum(v[c]) in 7 shuffles.
__device__ __forceinline__ float warp_sum4_transposed(const float (&v)[4], int lane) {
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
    float h2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = b4 ? v[2 + i] : v[i];
        const float send = b4 ? v[i] : v[2 + i];
        h2[i]            = keep + __shfl_xor_sync(0xFFFFFFFFU, send, 16);
    }
    const float keep = b3 ? h2[1] : h2[0];
    const float send = b3 ? h2[0] : h2[1];
    float total      = keep + __shfl_xor_sync(0xFFFFFFFFU, send, 8);
    total += __shfl_xor_sync(0xFFFFFFFFU, total, 4);
    total += __shfl_xor_sync(0xFFFFFFFFU, total, 2);
    total += __shfl_xor_sync(0xFFFFFFFFU, total, 1);
    return total;
}

// Down (T = 2..6, Q8, 256 threads, <= 128 regs, 0 spills): stages W_down via TMA (21.25 KiB)
// before pdl::wait_for_dependencies(), issues all FixedCols x 2 residual loads in flight before
// unpacking, stages FP32 Rn (FixedCols * 10 KiB) in one pass with no loop or branch masking, and
// waits on W_down TMA just before the dot loop.
template <int FixedCols>
__global__ __cluster_dims__(1, kStreams, 1) __launch_bounds__(kDownThreads, 2) void hc_down_tma_q8_kernel(
    const bf16* __restrict__ residual, const bf16* __restrict__ norm_weight, Q8Codec::Params down, int rows, int rank,
    float eps, float* __restrict__ m_out, float* __restrict__ inject, float* __restrict__ inv_out) {
    static_assert(FixedCols >= 2 && FixedCols <= 6);
    constexpr int kCodeBytes   = kDownRows * kHidden;        // 20,480 B
    constexpr int kScaleCount  = kDownRows * (kHidden / 32); // 1,280 B
    constexpr int kWeightBytes = kCodeBytes + kScaleCount * 2;
    constexpr int width        = kStreams * kHidden;
    constexpr int kSlices      = (kHidden + kDownThreads * 8 - 1) / (kDownThreads * 8);
    constexpr int kPlane       = kHidden / 8;

    extern __shared__ __align__(16) std::uint8_t smem_down_tma[];
    auto* w_codes  = smem_down_tma;
    auto* w_scales = reinterpret_cast<std::uint16_t*>(smem_down_tma + kCodeBytes);
    auto* rn       = reinterpret_cast<float4*>(smem_down_tma + kWeightBytes);

    __shared__ __align__(8) std::uint64_t bar;
    __shared__ float scratch[kDownRows][FixedCols];
    __shared__ float inv[FixedCols];
    __shared__ float row_sums[kDownRows][FixedCols];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int s    = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * kDownRows;

    if (tid == 0) { cta_mbarrier_init(&bar, 1); }
    cta_mbarrier_fence_init();
    __syncthreads();
    if (tid == 0) {
        cta_mbarrier_arrive_expect_tx(&bar, static_cast<std::uint32_t>(kWeightBytes));
        const int scale_row_bytes = (down.padded_k / 32) * 2;
#pragma unroll
        for (int r = 0; r < kDownRows; ++r) {
            const std::int64_t src = row0 + r < rows ? (row0 + r) : 0;
            hc_bulk_load(w_codes + r * kHidden,
                         down.codes + src * down.padded_k + static_cast<std::int64_t>(s) * kHidden, kHidden, &bar);
            hc_bulk_load(w_scales + r * (kHidden / 32),
                         down.scales + src * scale_row_bytes + static_cast<std::int64_t>(s) * (kHidden / 32) * 2,
                         (kHidden / 32) * 2, &bar);
        }
    }
    const bf16* w = norm_weight + static_cast<std::int64_t>(s) * kHidden;
    uint4 w_bits[kSlices];
#pragma unroll
    for (int h = 0; h < kSlices; ++h) {
        const int i = tid * 8 + kDownThreads * 8 * h;
        w_bits[h]   = i < kHidden ? load_ldg<uint4>(w + i) : make_uint4(0U, 0U, 0U, 0U);
    }
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();

    const std::uint8_t* rc  = w_codes + warp * kHidden;
    const std::uint16_t* rs = w_scales + warp * (kHidden / 32);

    uint4 values[FixedCols][kSlices];
#pragma unroll
    for (int c = 0; c < FixedCols; ++c) {
        const bf16* r = residual + static_cast<std::int64_t>(c) * width + static_cast<std::int64_t>(s) * kHidden;
#pragma unroll
        for (int h = 0; h < kSlices; ++h) {
            const int i = tid * 8 + kDownThreads * 8 * h;
            if (i < kHidden) { values[c][h] = load_ldg<uint4>(r + i); }
        }
    }
    float sums[FixedCols];
#pragma unroll
    for (int c = 0; c < FixedCols; ++c) {
        sums[c] = 0.0F;
#pragma unroll
        for (int h = 0; h < kSlices; ++h) {
            const int i = tid * 8 + kDownThreads * 8 * h;
            if (i < kHidden) {
                float v[8];
                bf16x8_bits_to_floats(values[c][h], v);
#pragma unroll
                for (int j = 0; j < 8; ++j) { sums[c] += v[j] * v[j]; }
            }
        }
    }
    if constexpr (FixedCols == 2) {
        const float total = warp_sum2_transposed(sums[0], sums[1], lane);
        if ((lane & 15) == 0) { scratch[warp][lane >> 4] = total; }
    } else if constexpr (FixedCols <= 4) {
        float s4[4] = {sums[0], sums[1], sums[2], FixedCols == 4 ? sums[3] : 0.0F};
        const float total = warp_sum4_transposed(s4, lane);
        if ((lane & 7) == 0 && (lane >> 3) < FixedCols) { scratch[warp][lane >> 3] = total; }
    } else {
        float s8[8] = {sums[0], sums[1], sums[2], sums[3], sums[4], FixedCols == 6 ? sums[5] : 0.0F, 0.0F, 0.0F};
        const float total = warp_sum8_transposed(s8, lane);
        if ((lane & 3) == 0 && (lane >> 2) < FixedCols) { scratch[warp][lane >> 2] = total; }
    }
    __syncthreads();
    if (tid < FixedCols) {
        float total = 0.0F;
#pragma unroll
        for (int wp = 0; wp < kDownRows; ++wp) { total += scratch[wp][tid]; }
        const float ic = rsqrtf(total / static_cast<float>(kHidden) + eps);
        inv[tid]       = ic;
        if (blockIdx.x == 0) { inv_out[static_cast<std::int64_t>(s) * FixedCols + tid] = ic; }
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < FixedCols; ++c) {
        const float ic = inv[c];
        float4* plane  = rn + c * 2 * kPlane;
#pragma unroll
        for (int h = 0; h < kSlices; ++h) {
            const int i = tid * 8 + kDownThreads * 8 * h;
            if (i < kHidden) {
                float v[8], b[8];
                bf16x8_bits_to_floats(values[c][h], v);
                bf16x8_bits_to_floats(w_bits[h], b);
#pragma unroll
                for (int j = 0; j < 8; ++j) { b[j] = 1.0F + b[j]; }
                const int g       = tid + kDownThreads * h;
                plane[g]          = make_float4(v[0] * ic * b[0], v[1] * ic * b[1], v[2] * ic * b[2], v[3] * ic * b[3]);
                plane[kPlane + g] = make_float4(v[4] * ic * b[4], v[5] * ic * b[5], v[6] * ic * b[6], v[7] * ic * b[7]);
            }
        }
    }
    cta_mbarrier_wait(&bar, 0);
    __syncthreads();

    float acc[FixedCols];
#pragma unroll
    for (int c = 0; c < FixedCols; ++c) { acc[c] = 0.0F; }
#pragma unroll
    for (int m = 0; m < kChunks; ++m) {
        const int g    = m * 32 + lane;
        const uint2 cw = *reinterpret_cast<const uint2*>(rc + m * 256 + lane * 8);
        const float sc = half_bits_to_float(rs[m * 8 + (lane >> 2)]);
        float wv[8];
        Q8Codec::decode({cw, sc}, wv);
#pragma unroll
        for (int c = 0; c < FixedCols; ++c) {
            const float4* plane = rn + c * 2 * kPlane;
            const float4 a = plane[g], b = plane[kPlane + g];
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
    if constexpr (FixedCols == 2) {
        const float total = warp_sum2_transposed(acc[0], acc[1], lane);
        if ((lane & 15) == 0) { row_sums[warp][lane >> 4] = total; }
    } else if constexpr (FixedCols <= 4) {
        float a4[4] = {acc[0], acc[1], acc[2], FixedCols == 4 ? acc[3] : 0.0F};
        const float total = warp_sum4_transposed(a4, lane);
        if ((lane & 7) == 0 && (lane >> 3) < FixedCols) { row_sums[warp][lane >> 3] = total; }
    } else {
        float a8[8] = {acc[0], acc[1], acc[2], acc[3], acc[4], FixedCols == 6 ? acc[5] : 0.0F, 0.0F, 0.0F};
        const float total = warp_sum8_transposed(a8, lane);
        if ((lane & 3) == 0 && (lane >> 2) < FixedCols) { row_sums[warp][lane >> 2] = total; }
    }

    namespace cg              = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    if (cluster.block_rank() == 0 && tid < kDownRows * FixedCols) {
        const int r = tid / FixedCols, t = tid % FixedCols;
        const int k = row0 + r;
        if (k < rows) {
            float z = 0.0F;
#pragma unroll
            for (int q = 0; q < kStreams; ++q) { z += cluster.map_shared_rank(&row_sums[0][0], q)[tid]; }
            const float v = z * (1.0F / static_cast<float>(kStreams));
            if (k < rank) {
                m_out[t * rank + ((k >> 2) & 1) * (rank / 2) + (k >> 3) * 4 + (k & 3)] = v * sigmoidf(v);
            } else if (inject != nullptr) {
                inject[static_cast<std::int64_t>(t) * kStreams + (k - rank)] = 2.0F * sigmoidf(v);
            }
        }
    }
    cluster.sync();
}

// Packed 2-chunk Q8 weight state for up: packs h=0 and h=1 FP16 scales into one uint32 per row
// (40 regs total for all 8 rows x 2 chunks instead of 48) so 160-CTA up stays <= 128 regs with 0 spills.
struct Q8UpRow {
    uint2 code0;
    uint2 code1;
    std::uint32_t scales_pk; // low 16 = h0 scale, high 16 = h1 scale
};

__device__ __forceinline__ Q8UpRow load_q8_up_row(const Q8Codec::Params& up, std::int64_t row, int lane, int chunks) {
    Q8UpRow out{};
    const std::int64_t srow = row * (up.padded_k / 32);
    const auto* sc          = reinterpret_cast<const std::uint16_t*>(up.scales) + srow;
    std::uint16_t s0 = 0, s1 = 0;
    if (lane < chunks) {
        out.code0 = load_ldg<uint2>(up.codes + row * up.padded_k + lane * 8);
        s0        = __ldg(sc + (lane >> 2));
    }
    const int c1 = lane + 32;
    if (c1 < chunks) {
        out.code1 = load_ldg<uint2>(up.codes + row * up.padded_k + c1 * 8);
        s1        = __ldg(sc + (c1 >> 2));
    }
    out.scales_pk = static_cast<std::uint32_t>(s0) | (static_cast<std::uint32_t>(s1) << 16);
    return out;
}

template <int Tokens>
__device__ __forceinline__ void hc_up_tma_q8_tokens(const Q8UpRow (&rows_w)[kUpV4Rows], const float* m, float* u,
                                                    int t0, int rank, int lane, int warp) {
    const int chunks = rank / 8;
    if constexpr (Tokens <= 4) {
        float acc[Tokens][kUpV4Rows];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
#pragma unroll
            for (int q = 0; q < kUpV4Rows; ++q) { acc[t][q] = 0.0F; }
        }
        if (lane < chunks) {
            float4 a[Tokens], b[Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float4* mt = reinterpret_cast<const float4*>(m + (t0 + t) * rank);
                a[t]             = mt[lane];
                b[t]             = mt[chunks + lane];
            }
#pragma unroll
            for (int q = 0; q < kUpV4Rows; ++q) {
                float wv[8];
                Q8Codec::decode({rows_w[q].code0, half_bits_to_float(static_cast<std::uint16_t>(rows_w[q].scales_pk))},
                                wv);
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
        const int c1 = lane + 32;
        if (c1 < chunks) {
            float4 a[Tokens], b[Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float4* mt = reinterpret_cast<const float4*>(m + (t0 + t) * rank);
                a[t]             = mt[c1];
                b[t]             = mt[chunks + c1];
            }
#pragma unroll
            for (int q = 0; q < kUpV4Rows; ++q) {
                float wv[8];
                Q8Codec::decode(
                    {rows_w[q].code1, half_bits_to_float(static_cast<std::uint16_t>(rows_w[q].scales_pk >> 16))}, wv);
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
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float total = warp_sum8_transposed(acc[t], lane);
            if ((lane & 3) == 0) {
                const int q = lane >> 2;
                u[((t0 + t) * kStreams + (q >> 1)) * kUpFeatures + warp + kUpV4Warps * (q & 1)] = total;
            }
        }
    } else {
        // Tokens = 5..6: two 4-row groups keep 1x Q8 decode and preloaded m[Tokens] in <= 128 regs (0 spills).
#pragma unroll
        for (int q0 = 0; q0 < kUpV4Rows; q0 += 4) {
            float acc[Tokens][4];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
#pragma unroll
                for (int r = 0; r < 4; ++r) { acc[t][r] = 0.0F; }
            }
            if (lane < chunks) {
                float4 a[Tokens], b[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const float4* mt = reinterpret_cast<const float4*>(m + (t0 + t) * rank);
                    a[t]             = mt[lane];
                    b[t]             = mt[chunks + lane];
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int q = q0 + r;
                    float wv[8];
                    Q8Codec::decode(
                        {rows_w[q].code0, half_bits_to_float(static_cast<std::uint16_t>(rows_w[q].scales_pk))}, wv);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        acc[t][r] = fmaf(wv[0], a[t].x, acc[t][r]);
                        acc[t][r] = fmaf(wv[1], a[t].y, acc[t][r]);
                        acc[t][r] = fmaf(wv[2], a[t].z, acc[t][r]);
                        acc[t][r] = fmaf(wv[3], a[t].w, acc[t][r]);
                        acc[t][r] = fmaf(wv[4], b[t].x, acc[t][r]);
                        acc[t][r] = fmaf(wv[5], b[t].y, acc[t][r]);
                        acc[t][r] = fmaf(wv[6], b[t].z, acc[t][r]);
                        acc[t][r] = fmaf(wv[7], b[t].w, acc[t][r]);
                    }
                }
            }
            const int c1 = lane + 32;
            if (c1 < chunks) {
                float4 a[Tokens], b[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const float4* mt = reinterpret_cast<const float4*>(m + (t0 + t) * rank);
                    a[t]             = mt[c1];
                    b[t]             = mt[chunks + c1];
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int q = q0 + r;
                    float wv[8];
                    Q8Codec::decode(
                        {rows_w[q].code1, half_bits_to_float(static_cast<std::uint16_t>(rows_w[q].scales_pk >> 16))},
                        wv);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t) {
                        acc[t][r] = fmaf(wv[0], a[t].x, acc[t][r]);
                        acc[t][r] = fmaf(wv[1], a[t].y, acc[t][r]);
                        acc[t][r] = fmaf(wv[2], a[t].z, acc[t][r]);
                        acc[t][r] = fmaf(wv[3], a[t].w, acc[t][r]);
                        acc[t][r] = fmaf(wv[4], b[t].x, acc[t][r]);
                        acc[t][r] = fmaf(wv[5], b[t].y, acc[t][r]);
                        acc[t][r] = fmaf(wv[6], b[t].z, acc[t][r]);
                        acc[t][r] = fmaf(wv[7], b[t].w, acc[t][r]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float total = warp_sum4_transposed(acc[t], lane);
                if ((lane & 7) == 0) {
                    const int q = q0 + (lane >> 3);
                    u[((t0 + t) * kStreams + (q >> 1)) * kUpFeatures + warp + kUpV4Warps * (q & 1)] = total;
                }
            }
        }
    }
}

// Up (T = 1..6, Q8, 160 CTAs = 1 wave beside 164-CTA down, 256 threads, <= 128 regs, 0 spills):
// keeps packed Q8UpRow[8] in registers (40 regs), TMA-loads m in one burst into compact dynamic
// SMEM (<= 10.6 KiB), decodes each W_up row once (8-row group for T <= 4, two 4-row groups for
// T = 5..6), and collapses with hoisted 4-stream residual loads.
template <int FixedCols>
__global__ __launch_bounds__(kUpV4Threads, 2) void hc_up_tma_q8_kernel(
    const float* __restrict__ m_in, const float* __restrict__ inv_in, bf16* __restrict__ residual,
    const bf16* __restrict__ norm_weight, Q8Codec::Params up, int rank, float* __restrict__ inject,
    bf16* __restrict__ x, PendingInject pending) {
    static_assert(FixedCols >= 1 && FixedCols <= 6);
    constexpr int width = kStreams * kHidden;

    extern __shared__ __align__(16) float smem_up_tma[]; // [FixedCols][rank], then u[FixedCols][S][16], then inv[S][FixedCols]
    float* m   = smem_up_tma;
    float* u   = m + static_cast<std::size_t>(FixedCols) * rank;
    float* inv = u + static_cast<std::size_t>(FixedCols) * kStreams * kUpFeatures;

    __shared__ __align__(8) std::uint64_t bar_m;
    __shared__ float w_bias[kStreams][kUpFeatures];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int d0     = static_cast<int>(blockIdx.x) * kUpFeatures;
    const int chunks = rank / 8;

    if (tid == 0) { cta_mbarrier_init(&bar_m, 1); }
    cta_mbarrier_fence_init();

    Q8UpRow rows_w[kUpV4Rows];
#pragma unroll
    for (int q = 0; q < kUpV4Rows; ++q) {
        const int d            = d0 + warp + kUpV4Warps * (q & 1);
        const std::int64_t row = static_cast<std::int64_t>(q >> 1) * kHidden + (d < kHidden ? d : 0);
        rows_w[q]              = load_q8_up_row(up, row, lane, chunks);
    }
    if (tid < kStreams * kUpFeatures) {
        const int s = tid >> 4, f = tid & 15;
        w_bias[s][f] = 1.0F + __bfloat162float(norm_weight[static_cast<std::int64_t>(s) * kHidden + d0 + f]);
    }

    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    __syncthreads();

    if (tid == 0) {
        const std::uint32_t m_bytes = static_cast<std::uint32_t>(FixedCols * rank * sizeof(float));
        cta_mbarrier_arrive_expect_tx(&bar_m, m_bytes);
        hc_bulk_load(m, m_in, m_bytes, &bar_m);
    }
    for (int i = tid; i < kStreams * FixedCols; i += kUpV4Threads) { inv[i] = __ldg(inv_in + i); }
    if constexpr (FixedCols == 1) {
        if (pending.y != nullptr && inject != nullptr && blockIdx.x == 0 && tid < kStreams) {
            inject[tid] = __ldg(m_in + rank + tid);
        }
    }
    cta_mbarrier_wait(&bar_m, 0);
    __syncthreads();

    hc_up_tma_q8_tokens<FixedCols>(rows_w, m, u, 0, rank, lane, warp);
    __syncthreads();

    const int fe = tid & 15, te = tid >> 4;
    const int de = d0 + fe;
    if (te < FixedCols && de < kHidden) {
        const float inv_streams = 1.0F / static_cast<float>(kStreams);
        float r[kStreams];
        if constexpr (FixedCols == 1) {
            if (pending.y != nullptr) {
                const float yv = __bfloat162float(pending.y[de]);
                bf16* rps[kStreams];
                float raw[kStreams];
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    rps[s] = residual + static_cast<std::int64_t>(s) * kHidden + de;
                    raw[s] = __bfloat162float(*rps[s]);
                }
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const bf16 updated = __float2bfloat16_rn(raw[s] + pending.saved[s] * yv);
                    *rps[s]            = updated;
                    r[s]               = __bfloat162float(updated);
                }
            } else {
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    r[s] = __bfloat162float(__ldg(residual + static_cast<std::int64_t>(s) * kHidden + de));
                }
            }
        } else {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                r[s] = __bfloat162float(__ldg(residual + static_cast<std::int64_t>(te) * width +
                                              static_cast<std::int64_t>(s) * kHidden + de));
            }
        }
        float sum = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float rn = r[s] * inv[s * FixedCols + te] * w_bias[s][fe];
            sum += sigmoidf(u[(te * kStreams + s) * kUpFeatures + fe]) * rn;
        }
        x[static_cast<std::int64_t>(te) * kHidden + de] = __float2bfloat16_rn(sum * inv_streams);
    }
}

std::size_t q8_tma_up_smem(int rank, int columns) noexcept {
    return (static_cast<std::size_t>(columns) * (static_cast<std::size_t>(rank) + kStreams * kUpFeatures) +
            static_cast<std::size_t>(kStreams) * columns) *
           sizeof(float);
}

bool q8_tma_eligible(const Q8Codec::Params& down, const void* residual, const void* norm_weight, const void* partial,
                     int rank, int columns, const PendingInject& pending) noexcept {
    if (columns < 1 || columns > 6) { return false; }
    if (reinterpret_cast<std::uintptr_t>(residual) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(norm_weight) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(partial) % 16 != 0) {
        return false;
    }
    if (pending.y != nullptr && columns != 1) { return false; }
    if (rank % 16 != 0 || down.padded_k % 256 != 0) { return false; }
    constexpr std::size_t kWBytes =
        static_cast<std::size_t>(kDownRows) * kHidden + static_cast<std::size_t>(kDownRows) * (kHidden / 32) * 2;
    const std::size_t down_dyn = columns == 1 ? (kWBytes + static_cast<std::size_t>(kHidden) * 4)
                                              : (kWBytes + static_cast<std::size_t>(columns) * kHidden * sizeof(float));
    if (down_dyn + q8_tma_up_smem(rank, columns) > 96 * 1024) { return false; }
    return reinterpret_cast<std::uintptr_t>(down.codes) % 16 == 0 &&
           reinterpret_cast<std::uintptr_t>(down.scales) % 16 == 0;
}

void launch_tma_q8(const Tensor& residual, const Tensor& norm_weight, Q8Codec::Params down, Q8Codec::Params up,
                   int down_rows, int rank, int streams, float eps, Tensor& x, Tensor* inject, float* partial,
                   float* inv, PendingInject pending, cudaStream_t stream) {
    const int columns         = residual.ne[1];
    const std::size_t up_smem = q8_tma_up_smem(rank, columns);
    const dim3 up_grid((kHidden + kUpFeatures - 1) / kUpFeatures);
    constexpr std::size_t kWBytes =
        static_cast<std::size_t>(kDownRows) * kHidden + static_cast<std::size_t>(kDownRows) * (kHidden / 32) * 2;
    static const bool configured = [] {
        check_launch(cudaFuncSetAttribute(hc_down_tma_1col_q8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(kWBytes + kHidden * 4)),
                     "tma down1 smem");
        check_launch(cudaFuncSetAttribute(hc_down_tma_q8_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(kWBytes + 2 * kHidden * sizeof(float))),
                     "tma down2 smem");
        check_launch(cudaFuncSetAttribute(hc_down_tma_q8_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(kWBytes + 3 * kHidden * sizeof(float))),
                     "tma down3 smem");
        check_launch(cudaFuncSetAttribute(hc_down_tma_q8_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(kWBytes + 4 * kHidden * sizeof(float))),
                     "tma down4 smem");
        check_launch(cudaFuncSetAttribute(hc_down_tma_q8_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(kWBytes + 5 * kHidden * sizeof(float))),
                     "tma down5 smem");
        check_launch(cudaFuncSetAttribute(hc_down_tma_q8_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(kWBytes + 6 * kHidden * sizeof(float))),
                     "tma down6 smem");
        // T=1..3 fit inside the default 64 KiB SMEM carveout (retaining 64 KiB L1 cache).
        // T=4..6 exceed 64 KiB combined (down + up = 72..96 KiB), so opt down into 100 KiB SMEM.
        check_launch(cudaFuncSetAttribute(hc_down_tma_q8_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                          cudaSharedmemCarveoutMaxShared),
                     "tma down4 carveout");
        check_launch(cudaFuncSetAttribute(hc_down_tma_q8_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                          cudaSharedmemCarveoutMaxShared),
                     "tma down5 carveout");
        check_launch(cudaFuncSetAttribute(hc_down_tma_q8_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                          cudaSharedmemCarveoutMaxShared),
                     "tma down6 carveout");
        return true;
    }();
    (void)configured;
    if (columns == 1) {
        const std::size_t dsmem = kWBytes + static_cast<std::size_t>(kHidden) * 4;
        check_launch(pdl::launch_consumer({dim3((down_rows + kDownRows - 1) / kDownRows, streams), dim3(kDownThreads),
                                           dsmem, stream},
                                          hc_down_tma_1col_q8_kernel, static_cast<const bf16*>(residual.data),
                                          static_cast<const bf16*>(norm_weight.data), down, down_rows, rank, eps,
                                          partial, inject != nullptr ? static_cast<float*>(inject->data) : nullptr, inv,
                                          pending),
                     "down tma 1col");
        check_launch(pdl::launch_consumer({up_grid, dim3(kUpV4Threads), up_smem, stream}, hc_up_tma_q8_kernel<1>,
                                          static_cast<const float*>(partial), static_cast<const float*>(inv),
                                          static_cast<bf16*>(residual.data), static_cast<const bf16*>(norm_weight.data),
                                          up, rank, inject != nullptr ? static_cast<float*>(inject->data) : nullptr,
                                          static_cast<bf16*>(x.data), pending),
                     "up tma 1col");
        return;
    }
    auto launch_pair = [&](auto tag) {
        constexpr int C         = decltype(tag)::value;
        const std::size_t dsmem = kWBytes + static_cast<std::size_t>(C) * kHidden * sizeof(float);
        check_launch(pdl::launch_consumer({dim3((down_rows + kDownRows - 1) / kDownRows, streams), dim3(kDownThreads),
                                           dsmem, stream},
                                          hc_down_tma_q8_kernel<C>, static_cast<const bf16*>(residual.data),
                                          static_cast<const bf16*>(norm_weight.data), down, down_rows, rank, eps,
                                          partial, inject != nullptr ? static_cast<float*>(inject->data) : nullptr, inv),
                     "down tma");
        check_launch(pdl::launch_consumer({up_grid, dim3(kUpV4Threads), up_smem, stream}, hc_up_tma_q8_kernel<C>,
                                          static_cast<const float*>(partial), static_cast<const float*>(inv),
                                          static_cast<bf16*>(residual.data), static_cast<const bf16*>(norm_weight.data),
                                          up, rank, nullptr, static_cast<bf16*>(x.data), PendingInject{}),
                     "up tma");
    };
    switch (columns) {
    case 2: launch_pair(std::integral_constant<int, 2>{}); break;
    case 3: launch_pair(std::integral_constant<int, 3>{}); break;
    case 4: launch_pair(std::integral_constant<int, 4>{}); break;
    case 5: launch_pair(std::integral_constant<int, 5>{}); break;
    case 6: launch_pair(std::integral_constant<int, 6>{}); break;
    default: break;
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
template <class Codec>
void launch_down_v4(const Tensor& residual, const Tensor& norm_weight, typename Codec::Params down, int down_rows,
                    int rank, int streams, float eps, float* m, float* inject, float* inv, std::size_t rn_bytes,
                    cudaStream_t stream) {
    static const bool configured = [] {
        const cudaError_t error = cudaFuncSetAttribute(hc_down_partials_v4_kernel<Codec>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       static_cast<int>(kDownSharedBytes));
        if (error != cudaSuccess) {
            throw std::runtime_error(std::string("hyper_connection_mix: shared memory: ") + cudaGetErrorString(error));
        }
        return true;
    }();
    (void)configured;
    check_launch(pdl::launch_consumer({dim3((down_rows + kDownRows - 1) / kDownRows, streams), dim3(kDownThreads),
                                       rn_bytes, stream},
                                      hc_down_partials_v4_kernel<Codec>,
                                      static_cast<const bf16*>(residual.data), static_cast<const bf16*>(norm_weight.data),
                                      down, down_rows, rank, residual.ne[1], eps, m, inject, inv),
                 "down partials v4");
}

template <class Codec>
void launch(const Tensor& residual, const Tensor& norm_weight, typename Codec::Params down,
            typename Codec::Params up, int down_rows, int rank, int streams, float eps, Tensor& x, Tensor* inject,
            void* partials, PendingInject pending, cudaStream_t stream) {
    static const bool configured = [] {
        const cudaError_t error = cudaFuncSetAttribute(hc_down_partials_kernel<Codec>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       static_cast<int>(kDownSharedBytes));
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
        if (q8_tma_eligible(down, residual.data, norm_weight.data, partial, rank, columns, pending)) {
            launch_tma_q8(residual, norm_weight, down, up, down_rows, rank, streams, eps, x, inject, partial, inv,
                          pending, stream);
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
        launch_down_v4<Codec>(residual, norm_weight, down, down_rows, rank, streams, eps, partial,
                              inject != nullptr ? static_cast<float*>(inject->data) : nullptr, inv, rn_bytes, stream);
    } else {
        check_launch(pdl::launch_consumer({dim3((down_rows + kDownRows - 1) / kDownRows, streams), dim3(kDownThreads),
                                           rn_bytes, stream},
                                          hc_down_partials_kernel<Codec>, static_cast<const bf16*>(residual.data),
                                          static_cast<const bf16*>(norm_weight.data), down, down_rows, columns, eps,
                                          partial, inv, pending),
                     "down partials");
    }
    if (v4) {
        static const bool up_configured = [] {
            const cudaError_t error = cudaFuncSetAttribute(
                hc_up_collapse_v4_kernel<Codec>, cudaFuncAttributeMaxDynamicSharedMemorySize,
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
                                          hc_up_collapse_v4_kernel<Codec>, static_cast<const float*>(partial),
                                          static_cast<const float*>(inv), static_cast<const bf16*>(residual.data),
                                          static_cast<const bf16*>(norm_weight.data), up, rank, columns,
                                          static_cast<bf16*>(x.data)),
                     "up collapse v4");
        return;
    }
    check_launch(pdl::launch_consumer({dim3((kHidden + kUpFeatures - 1) / kUpFeatures), dim3(kUpThreads), 0, stream},
                                      hc_up_collapse_kernel<Codec>, static_cast<const float*>(partial),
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
    return codec && width && hidden == kHidden && streams == kStreams &&
           rank > 0 && rank % 8 == 0 && rank <= kMaxRank && down.k == kStreams * kHidden &&
           (down.n == rank || down.n == rank + kStreams) && up.n == kStreams * kHidden && up.k == rank;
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
    if (down.qtype == QType::Q8_G32_FP16) {
        launch<Q8Codec>(residual, norm_weight, q8_params(down), q8_params(up), down.n, rank, streams, eps, x, inject,
                        partials, pending, stream);
    } else {
        launch<Bf16Codec>(residual, norm_weight, bf16_params(down), bf16_params(up), down.n, rank, streams, eps, x,
                          inject, partials, pending, stream);
    }
}

} // namespace infernix::ops::detail
