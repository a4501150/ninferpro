#pragma once

// Private workspace layout shared by token sampling and stochastic speculative acceptance.
// The same builder supplies the public sizing query and launcher-side binding.

#include "core/layout.h"
#include "ops/common/math.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

inline constexpr int kSamplerBlock                 = 256;
inline constexpr int kSamplerTileItems             = 256;
inline constexpr int kSamplerGroupBlock            = 256;
inline constexpr int kSamplerFastCandidates        = 20;
inline constexpr int kSamplerCandidateCap          = kSamplerFastCandidates;
inline constexpr int kSamplerMaxTiles              = 64;
inline constexpr int kSamplerMaxColumns            = 16;
inline constexpr int kSpeculativeSamplerMaxColumns = 64;

__host__ __device__ inline int sampler_max_tiles(int vocab) {
    const int blocks = div_up(vocab, kSamplerBlock);
    return blocks < kSamplerMaxTiles ? blocks : kSamplerMaxTiles;
}

// Tile count per column for a given vocabulary and total column count (batch * cols).
// Keeps the grid saturated (~512-1024 CTAs) on small batches while limiting partial-key traffic
// and finalize merge work on wide speculative rounds. Always bounded by sampler_max_tiles(vocab).
__host__ __device__ inline int sampler_tile_count(int vocab, int total_columns) {
    const int max_tiles = sampler_max_tiles(vocab);
    if (total_columns <= 0 || max_tiles <= 1) { return max_tiles > 0 ? max_tiles : 1; }
    constexpr int kTargetGridCtas = 512;
    constexpr int kMinTilesPerCol = 8;
    int tiles                     = div_up(kTargetGridCtas, total_columns);
    if (tiles < kMinTilesPerCol) { tiles = kMinTilesPerCol; }
    if (tiles > max_tiles) { tiles = max_tiles; }
    return tiles;
}

// The multi-block route is deliberately finite. Ordinary sampling retains its 16-column route;
// speculative verification explicitly opts into up to 64 columns.
__host__ __device__ inline bool sampler_multiblock_ok(int vocab, int cols,
                                                      int max_columns = kSamplerMaxColumns) {
    return vocab > kSamplerTileItems && cols > 0 && cols <= max_columns;
}

struct SamplingWorkspace {
    unsigned long long* partial_keys         = nullptr;
    std::int32_t* dist_idx                   = nullptr;
    float* dist_prob                         = nullptr;
    std::int32_t* dist_support               = nullptr;
    std::int32_t* speculative_finalize_count = nullptr;
    std::int32_t partial_stride              = 0;
};

struct SamplingWorkspaceLayout {
    TensorRegion partial_keys;
    TensorRegion dist_idx;
    TensorRegion dist_prob;
    TensorRegion dist_support;
    TensorRegion speculative_finalize_count;
    std::size_t bytes           = 0;
    std::int32_t partial_stride = 0;
    bool multiblock             = false;

    [[nodiscard]] SamplingWorkspace bind(DeviceSpan backing) const {
        if (!multiblock) { return {}; }
        return {
            static_cast<unsigned long long*>(partial_keys.bind(backing).data),
            static_cast<std::int32_t*>(dist_idx.bind(backing).data),
            static_cast<float*>(dist_prob.bind(backing).data),
            static_cast<std::int32_t*>(dist_support.bind(backing).data),
            static_cast<std::int32_t*>(speculative_finalize_count.bind(backing).data),
            partial_stride,
        };
    }
};

inline SamplingWorkspaceLayout
make_sampling_workspace_layout(std::int32_t token_domain, std::int32_t columns,
                               std::int32_t max_columns = kSamplerMaxColumns) {
    SamplingWorkspaceLayout out;
    if (token_domain <= 0 || columns <= 0) { return out; }

    if (!sampler_multiblock_ok(token_domain, columns, max_columns)) { return out; }

    out.multiblock     = true;
    out.partial_stride = sampler_max_tiles(token_domain);

    LayoutBuilder layout;
    out.partial_keys =
        layout.add_tensor(DType::I64, {kSamplerCandidateCap, out.partial_stride, columns}, 256,
                          "sampling partial keys");
    out.dist_idx  = layout.add_tensor(DType::I32, {kSamplerCandidateCap, columns}, 256,
                                      "sampling speculative distribution indices");
    out.dist_prob = layout.add_tensor(DType::FP32, {kSamplerCandidateCap, columns}, 256,
                                      "sampling speculative distribution probabilities");
    out.dist_support =
        layout.add_tensor(DType::I32, {columns}, 256, "sampling speculative support sizes");
    out.speculative_finalize_count =
        layout.add_tensor(DType::I32, {1}, 256, "sampling speculative finalize counter");
    // Speculative acceptance replicates this complete layout once per batch row. Preserve the
    // strongest member alignment in the row stride so every replicated partial-key array remains
    // correctly aligned.
    out.bytes = layout.finish(256, "sampling workspace");
    return out;
}

} // namespace infernix::ops
