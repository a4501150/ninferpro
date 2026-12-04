#include "models/glm5_next/options.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::glm5_next {

std::uint64_t default_host_cache_bytes(const EngineOptions& options) {
    // 11 MLA layers, 64-token pages rounded to the Host slab pool's 4 KiB alignment
    // (glm5_3-flash-design.md §7.4):
    //   INT8-G64: 64 * 11 * (528 + 64) = 416,768 B -> 417,792 B (408 KiB) per page
    //   BF16:     64 * 11 * (1024 + 64) = 765,952 B (748 KiB) per page
    // Plus 512 MiB of state-snapshot headroom per line (~3-4 chunk taps + prompt-end image).
    constexpr std::uint64_t kPageTokens            = 64ULL;
    constexpr std::uint64_t kInt8SlabBytes         = 417'792ULL;
    constexpr std::uint64_t kBf16SlabBytes         = 765'952ULL;
    constexpr std::uint64_t kSnapshotMarginPerLine = 512ULL << 20;
    constexpr std::uint64_t kGranularity           = 256ULL << 20;

    const std::uint64_t slab_bytes =
        options.kv_cache == KvCacheStorage::Int8Group64 ? kInt8SlabBytes : kBf16SlabBytes;
    const std::uint64_t context_pages =
        (static_cast<std::uint64_t>(options.max_context) + kPageTokens - 1U) / kPageTokens;
    const std::uint64_t line_bytes = context_pages * slab_bytes + kSnapshotMarginPerLine;

    const std::uint64_t full_need_tokens =
        static_cast<std::uint64_t>(options.max_context) * options.max_concurrency;
    const std::uint64_t pool_tokens =
        options.kv_capacity.mode == KvCapacityMode::Explicit
            ? static_cast<std::uint64_t>(options.kv_capacity.explicit_tokens)
            : full_need_tokens;
    std::uint64_t lines = 1U;
    if (full_need_tokens > pool_tokens) {
        lines = full_need_tokens > 2U * pool_tokens ? 3U : 2U;
    }
    const std::uint64_t raw = std::max(kDefaultPrefixHostBytes, lines * line_bytes);
    return (raw + kGranularity - 1U) / kGranularity * kGranularity;
}

void resolve_cache(ContextCacheOptions& cache, const EngineOptions& options,
                   std::uint32_t concurrency, bool host_tier) {
    (void)options;
    (void)concurrency;
    // The Disk tier's default capacity, only when a directory names one (shared normalize refused
    // the family-less path and zeroed the field otherwise).
    if (!cache.hybrid.disk_directory.empty()) {
        if (cache.hybrid.disk_capacity_bytes.is_auto()) {
            cache.hybrid.disk_capacity_bytes.resolve(kDefaultPrefixDiskCacheBytes);
        }
        if (cache.hybrid.disk_capacity_bytes.resolved() == 0U) {
            throw std::invalid_argument("--prefix-cache-disk-gib must be positive");
        }
    }
    // Snapshots are born in the Host tier, or without one written through to the Disk tier.
    if (!host_tier && cache.hybrid.disk_directory.empty()) {
        throw std::invalid_argument(
            "GLM-5.3-Flash's prefix cache keeps its snapshots in the Host or Disk tier: "
            "--host-context-mib must be positive without --prefix-cache-disk");
    }
    // It keeps its prefix cache across restarts in the Disk tier, not a save file.
    if (!cache.hybrid.persistent_file.empty() ||
        cache.hybrid.persistent_save_interval.count() != 0) {
        throw std::invalid_argument(
            "GLM-5.3-Flash keeps its prefix cache across restarts in the Disk tier: use "
            "--prefix-cache-disk DIR and --prefix-cache-disk-gib N instead of --prefix-cache-file "
            "and --prefix-cache-save-mins");
    }
    if (cache.hybrid.device_snapshot_slots.is_explicit() &&
        cache.hybrid.device_snapshot_slots.resolved() != 0U) {
        throw std::invalid_argument("GLM-5.3-Flash's prefix cache has no Device snapshot slots");
    }
    cache.hybrid.device_snapshot_slots.resolve(0U);
    if (cache.hybrid.host_state_precision != HybridHostStatePrecision::Fp32) {
        throw std::invalid_argument(
            "GLM-5.3-Flash's prefix cache keeps snapshot state exact on the Host tier");
    }
    // Its captures publish asynchronously, after the lane that took them may be reused; holding
    // them needs a capture-to-snapshot handover it does not have.
    if (cache.hybrid.tool_call_hold.is_explicit() &&
        cache.hybrid.tool_call_hold.resolved().count() != 0) {
        throw std::invalid_argument("GLM-5.3-Flash's prefix cache has no tool-call holds");
    }
    cache.hybrid.tool_call_hold.resolve(std::chrono::milliseconds{0});
}

const runtime::FamilyOptionRules& option_rules() {
    static const runtime::FamilyOptionRules rules{
        .prefill_chunk               = kPrefillChunk,
        .prefill_chunk_beside_decode = kPrefillChunkBesideDecode,
        .draft_tokens_auto           = kDraftTokensAuto,
        .host_cache_default          = kDefaultPrefixHostBytes,
        .default_host_cache_bytes    = default_host_cache_bytes,
        .resolve_cache               = resolve_cache,
    };
    return rules;
}

} // namespace infernix::models::glm5_next
