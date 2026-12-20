#pragma once

// Shared limb encoding, tile planning, and h-limb rewriting helpers used by ggml_expert.cu,
// fp8_expert.cu, and moe_layer.cu's fused route_dispatch_plan kernel.

#include "ops/common/canonical_math.h"
#include "ops/ggml/ggml_dp4a.cuh"
#include "ops/ggml/ggml_exact.h"
#include "ops/ggml/ggml_tile.cuh"
#include "ops/offloaded_sparse_moe/cuda/pass_common.cuh"

namespace infernix::ops::offloaded_moe::backend {

inline constexpr int kGgmlThreads     = 128;
inline constexpr int kGgmlWarps       = kGgmlThreads / 32;
inline constexpr int kGgmlGateUpUnits = kGgmlWarps;                 // intermediates per gate/up CTA
inline constexpr int kGgmlDownLanes   = 4;                          // lanes per down row
inline constexpr int kGgmlDownRows    = kGgmlThreads / kGgmlDownLanes; // 32 rows per down CTA
inline constexpr int kGgmlColumns     = 4;                          // columns per pass
inline constexpr int kGgmlXSlices     = kHidden / 32;
inline constexpr int kGgmlHSlices     = kIntermediate / 32;
inline constexpr int kGgmlPlanThreads = 512;
inline constexpr int kGgmlTileColumns = ggml::tile::kTileColumns;
inline constexpr int kGgmlTileThreads = 512;
inline constexpr int kGgmlTileUnits   = ggml::tile::kTileRows / 2;

static_assert(kGgmlXSlices * ggml::fast::kSliceWords * 4 == wide::kA16XRowBytes,
              "a ggml call's x limbs fill the A16 x limb row exactly");
static_assert(kGgmlColumns == kGgmlWarps, "a down CTA encodes one column per warp");
static_assert(kGgmlTileColumns >= wide::kTileColumns,
              "the workspace's tile list bounds the plan's tiles");
static_assert(kGgmlHSlices * ggml::fast::kSliceWords * 4 == wide::kA16HRowBytes,
              "a wide entry's h limbs fill its A16 h row exactly");

template <class G>
struct GgmlDims {
    static constexpr int kHidden       = G::kHidden;
    static constexpr int kIntermediate = G::kIntermediate;
    static constexpr int kXSlices      = kHidden / 32;
    static constexpr int kHSlices      = kIntermediate / 32;
    static constexpr int kXRowBytes    = wide::A16Rows<kHidden, kIntermediate>::kXRowBytes;
    static constexpr int kHRowElements = wide::A16Rows<kHidden, kIntermediate>::kHRowElements;
    static constexpr float kLimit      = geometry_swiglu_limit<kHidden, kIntermediate>();
    static_assert(kXSlices * ggml::fast::kSliceWords * 4 == kXRowBytes,
                  "x limbs fill the A16 x limb row exactly");
    static_assert(kIntermediate % kGgmlGateUpUnits == 0 && kHidden % kGgmlDownRows == 0);
};

using GgmlDefault = Nvfp4Geometry<kHidden, kIntermediate>;

template <QType F>
inline constexpr bool kGgmlSums = ggml::fast::kMin<F> || ggml::fast::kMinHalf<F>;

template <class G, bool kSums, bool kCoalesced = false, bool kFused = false>
__device__ __forceinline__ void ggml_encode_x_body(int t, const bf16* __restrict__ x,
                                                   std::uint8_t* __restrict__ x_limbs,
                                                   std::int32_t* __restrict__ x_emax,
                                                   std::int32_t* __restrict__ x_sums,
                                                   unsigned (&warp_key)[kWarps], int& column_emax) {
    using D = GgmlDims<G>;
    static_assert(!kSums || (D::kHidden / 4) % kThreads == 0,
                  "every warp encodes whole 16-element runs");
    static_assert(!kCoalesced || D::kXSlices == 128,
                  "coalesced layout assumes 16 256-element blocks");
    const auto barrier = [] {
        if constexpr (kFused) {
            asm volatile("bar.sync 1, %0;" ::"n"(kThreads) : "memory");
        } else {
            __syncthreads();
        }
    };
    const int tid = static_cast<int>(threadIdx.x);
    const auto* v =
        reinterpret_cast<const std::uint16_t*>(x) + static_cast<std::size_t>(t) * D::kHidden;
    unsigned key = 0;
    for (int j = tid; j < D::kHidden; j += kThreads) {
        key = max(key, static_cast<unsigned>(v[j] & 0x7FFFU));
    }
    key = __reduce_max_sync(0xFFFFFFFFU, key);
    if (tid % 32 == 0) { warp_key[tid / 32] = key; }
    barrier();
    if (tid == 0) {
        unsigned m = 0;
        for (int w = 0; w < kWarps; ++w) { m = max(m, warp_key[w]); }
        column_emax = m >= 0x7F80U ? canon::kA16NonFinite : max(static_cast<int>(m >> 7), 1);
        x_emax[t]   = column_emax;
    }
    barrier();
    const int e = column_emax;
    auto* column =
        reinterpret_cast<std::int32_t*>(x_limbs + static_cast<std::size_t>(t) * D::kXRowBytes);
    const auto value = [&](int j) { return e == canon::kA16NonFinite ? 0 : canon::a16_value(v[j], e); };
    for (int g = tid; g < D::kHidden / 4; g += kThreads) {
        int sum;
        if constexpr (kCoalesced) {
            sum = ggml::fast::store_group_coalesced(column, g, value(4 * g), value(4 * g + 1),
                                                    value(4 * g + 2), value(4 * g + 3));
        } else {
            sum = ggml::fast::store_group(column, g, value(4 * g), value(4 * g + 1),
                                          value(4 * g + 2), value(4 * g + 3));
        }
        if constexpr (kSums) {
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
            if (g % 4 == 0) {
                if constexpr (kCoalesced) {
                    const int s   = g >> 3;
                    const int blk = s >> 3;
                    const int sb  = s & 7;
                    const int h   = (g & 7) >> 2;
                    x_sums[static_cast<std::size_t>(t) * (D::kHidden / 16) + (sb * 16 + blk) * 2 +
                           h] = sum;
                } else {
                    x_sums[static_cast<std::size_t>(t) * (D::kHidden / 16) + g / 4] = sum;
                }
            }
        }
    }
}

template <class G, bool kSums, bool kCoalesced = false>
__global__ void __launch_bounds__(kThreads)
    ggml_encode_x_kernel(const bf16* __restrict__ x, std::uint8_t* __restrict__ x_limbs,
                         std::int32_t* __restrict__ x_emax, std::int32_t* __restrict__ x_sums) {
    __shared__ unsigned warp_key[kWarps];
    __shared__ int column_emax;
    ggml_encode_x_body<G, kSums, kCoalesced, false>(static_cast<int>(blockIdx.x), x, x_limbs,
                                                    x_emax, x_sums, warp_key, column_emax);
}

__device__ __forceinline__ void ggml_shfl_add(ggml::I128& r, int offset) {
    const auto lo = __shfl_xor_sync(0xFFFFFFFFU, static_cast<unsigned long long>(r.lo), offset);
    const auto hi = __shfl_xor_sync(0xFFFFFFFFU, static_cast<long long>(r.hi), offset);
    ggml::add(r, ggml::I128{static_cast<std::uint64_t>(lo), static_cast<std::int64_t>(hi)});
}

struct GgmlTile {
    int job, column0, first, count;
};

__device__ __forceinline__ GgmlTile ggml_tile_at(const MoeDispatch& dispatch,
                                                 const std::int32_t* tiles, int tile) {
    GgmlTile out;
    out.job          = tiles[2 * tile];
    out.column0      = tiles[2 * tile + 1];
    const int expert = dispatch.jobs[out.job];
    out.first        = dispatch.offsets[expert];
    out.count        = dispatch.offsets[expert + 1] - out.first;
    return out;
}

__device__ __forceinline__ bool ggml_tile_of(const MoeDispatch& dispatch, const std::int32_t* tiles,
                                             const std::int32_t* first_tile, int job_base, int jobs,
                                             GgmlTile& out) {
    const int tile = first_tile[job_base] + static_cast<int>(blockIdx.y);
    if (tile >= first_tile[job_base + jobs]) { return false; }
    out = ggml_tile_at(dispatch, tiles, tile);
    return out.column0 < out.count;
}

inline int ggml_encode_h_ctas() {
    static const int ctas = [] {
        int device = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        return 4 * sms;
    }();
    return ctas;
}

template <class G>
__global__ void __launch_bounds__(kThreads)
    encode_h_ggml(MoeDispatch dispatch, const std::int32_t* __restrict__ tiles,
                  const std::int32_t* __restrict__ first_tile, int job_base, int jobs,
                  std::uint16_t* __restrict__ h_plane, std::int32_t* __restrict__ h_emax) {
    using Dm              = GgmlDims<G>;
    constexpr int kGroups = Dm::kIntermediate / 4 / 32; // per lane
    const int lane        = static_cast<int>(threadIdx.x) % 32;
    const int warp        = static_cast<int>(blockIdx.x) * kWarps + static_cast<int>(threadIdx.x) / 32;
    const int t0          = first_tile[job_base];
    const int tasks       = (first_tile[job_base + jobs] - t0) * kGgmlTileColumns;
    for (int task = warp; task < tasks; task += static_cast<int>(gridDim.x) * kWarps) {
        const int tile   = t0 + task / kGgmlTileColumns;
        const int job    = tiles[2 * tile];
        const int column = tiles[2 * tile + 1] + task % kGgmlTileColumns;
        const int expert = dispatch.jobs[job];
        const int entry  = dispatch.offsets[expert] + column;
        if (entry >= dispatch.offsets[expert + 1]) { continue; } // warp-uniform
        std::uint16_t* h = h_plane + static_cast<std::size_t>(entry) * Dm::kHRowElements;
        std::uint16_t v[kGroups][4];
        unsigned key = 0;
#pragma unroll
        for (int i = 0; i < kGroups; ++i) {
            const uint2 w = *reinterpret_cast<const uint2*>(h + 4 * (lane + 32 * i));
            v[i][0]       = static_cast<std::uint16_t>(w.x & 0xFFFFU);
            v[i][1]       = static_cast<std::uint16_t>(w.x >> 16);
            v[i][2]       = static_cast<std::uint16_t>(w.y & 0xFFFFU);
            v[i][3]       = static_cast<std::uint16_t>(w.y >> 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) { key = max(key, static_cast<unsigned>(v[i][j] & 0x7FFFU)); }
        }
        key         = __reduce_max_sync(0xFFFFFFFFU, key);
        const int e = key >= 0x7F80U ? canon::kA16NonFinite : max(static_cast<int>(key >> 7), 1);
        __syncwarp();
        const auto value   = [&](std::uint16_t b) { return e == canon::kA16NonFinite ? 0 : canon::a16_value(b, e); };
        auto* column_words = reinterpret_cast<std::int32_t*>(h);
#pragma unroll
        for (int i = 0; i < kGroups; ++i) {
            (void)ggml::fast::store_group(column_words, lane + 32 * i, value(v[i][0]), value(v[i][1]),
                                          value(v[i][2]), value(v[i][3]));
        }
        if (lane == 0) { h_emax[entry] = e; }
    }
}

} // namespace infernix::ops::offloaded_moe::backend
