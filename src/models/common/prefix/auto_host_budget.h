#pragma once

#include <algorithm>
#include <cstdint>

namespace infernix::models::common::prefix {

// Snapshot headroom per concurrent lane for --host-context-mib auto: holds a shared prefix
// boundary, each lane's latest prompt-end state, and two ladder/branch taps.
inline constexpr std::uint32_t kAutoHostSnapshotsPerLane = 4U;

// Rounding granularity for an automatically computed Host prefix-cache target.
inline constexpr std::uint64_t kAutoHostBudgetGranularity = 64ULL << 20; // 64 MiB

struct AutoHostBudgetInputs {
    std::uint64_t kv_bytes_per_context = 0; // bytes for one full max_context line of KV pages
    std::uint64_t snapshot_bytes       = 0; // bytes for one packed recurrent StateImage
    std::uint32_t max_context          = 0;
    std::uint32_t max_concurrency      = 1;
    // Physical GPU KV pool capacity in tokens; 0 means unbounded/full (max_context * max_concurrency).
    std::uint64_t kv_pool_tokens       = 0;
};

// Computes the desired pinned Host prefix-cache budget in bytes directly from physical KV and
// recurrent snapshot geometry, with no hardcoded GiB floor:
//   desired = align_up(lines * kv_bytes_per_context +
//                      kAutoHostSnapshotsPerLane * max_concurrency * snapshot_bytes,
//                      64 MiB)
// where `lines` scales with GPU KV pool oversubscription:
//   1 when full_need <= pool, 2 when ratio <= 2x, 3 when ratio > 2x.
[[nodiscard]] inline std::uint64_t compute_auto_host_cache_bytes(
    const AutoHostBudgetInputs& in) noexcept {
    const std::uint64_t lanes     = std::max<std::uint32_t>(1U, in.max_concurrency);
    const std::uint64_t full_need = static_cast<std::uint64_t>(in.max_context) * lanes;
    const std::uint64_t pool      = in.kv_pool_tokens != 0 ? in.kv_pool_tokens : full_need;
    std::uint64_t lines           = 1U;
    if (full_need > pool) {
        lines = full_need > 2U * pool ? 3U : 2U;
    }
    const std::uint64_t kv_bytes = lines * in.kv_bytes_per_context;
    const std::uint64_t snap_bytes =
        static_cast<std::uint64_t>(kAutoHostSnapshotsPerLane) * lanes * in.snapshot_bytes;
    const std::uint64_t raw = kv_bytes + snap_bytes;
    if (raw == 0) { return 0; }
    return (raw + kAutoHostBudgetGranularity - 1U) / kAutoHostBudgetGranularity *
           kAutoHostBudgetGranularity;
}

// Structural minimum Host tier bytes required to hold one complete snapshot plus two slabs
// (matches TieredPrefixCache and HybridHostLayout: (image_slabs + 2) * slab_bytes).
[[nodiscard]] inline std::uint64_t min_host_cache_bytes(std::uint64_t slab_bytes,
                                                        std::uint64_t image_bytes) noexcept {
    if (slab_bytes == 0 || image_bytes == 0) { return 0; }
    const std::uint64_t image_slabs = (image_bytes + slab_bytes - 1U) / slab_bytes;
    return (image_slabs + 2U) * slab_bytes;
}

} // namespace infernix::models::common::prefix
