#include "models/qwen4_exp/options.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::qwen4_exp {

std::uint64_t default_host_cache_bytes(const EngineOptions& options) {
    // 13 KV layers (12 QSA + 1 MTP), approximate bytes per token per KV storage format
    // (qwen3_8-flash-next-design.md §2), plus 1 GiB snapshot headroom (~9 x 110 MiB snapshots).
    std::uint64_t bytes_per_token = 14'950ULL; // int8 (INT8-G64)
    switch (options.kv_cache) {
    case KvCacheStorage::BFloat16:         bytes_per_token = 28'160ULL; break;
    case KvCacheStorage::Int8Group64:      bytes_per_token = 14'950ULL; break;
    case KvCacheStorage::Fp8E4M3Row256:    bytes_per_token = 14'540ULL; break;
    case KvCacheStorage::Nvfp4Group16:     bytes_per_token = 8'500ULL;  break;
    case KvCacheStorage::Fp8KeyNvfp4Value: bytes_per_token = 11'800ULL; break;
    case KvCacheStorage::Vq2:              bytes_per_token = 4'400ULL;  break;
    case KvCacheStorage::Q4KeyVq2Value:    bytes_per_token = 5'500ULL;  break;
    }
    constexpr std::uint64_t kSnapshotMarginPerLine = 1ULL << 30;
    constexpr std::uint64_t kGranularity           = 256ULL << 20;
    const std::uint64_t line_bytes =
        static_cast<std::uint64_t>(options.max_context) * bytes_per_token + kSnapshotMarginPerLine;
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
    const std::uint64_t raw = std::max<std::uint64_t>(kDefaultHybridHostCacheBytes, lines * line_bytes);
    return (raw + kGranularity - 1U) / kGranularity * kGranularity;
}

void validate_draft_backend(const EngineOptions& options) {
    if (options.speculative.backend != SpeculativeBackend::Mtp &&
        options.speculative.backend != SpeculativeBackend::DFlash2) {
        throw std::invalid_argument(
            "--draft-tokens auto requires --spec mtp (Qwen3.8-Flash-Next: also dflash2)");
    }
}

void validate_draft_min_p(const EngineOptions& options) {
    if (options.speculative.backend != SpeculativeBackend::Mtp &&
        options.speculative.backend != SpeculativeBackend::DFlash2) {
        throw std::invalid_argument(
            "--spec-min-p applies to Qwen3.8-Flash-Next with --spec mtp or dflash2 only");
    }
}

void resolve_cache(ContextCacheOptions& cache, const EngineOptions& options, std::uint32_t concurrency,
                   bool host_tier) {
    (void)options;
    (void)concurrency;
    // The Disk tier's default capacity, only when a directory names one (the shared normalize
    // refused the family-less path and zeroed the field otherwise).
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
            "Qwen3.8-Flash-Next's prefix cache keeps its snapshots in the Host or Disk tier: "
            "--host-context-mib must be positive without --prefix-cache-disk");
    }
    // It keeps its prefix cache across restarts in the Disk tier, not a save file.
    if (!cache.hybrid.persistent_file.empty() || cache.hybrid.persistent_save_interval.count() != 0) {
        throw std::invalid_argument(
            "Qwen3.8-Flash-Next keeps its prefix cache across restarts in the Disk tier: use "
            "--prefix-cache-disk DIR and --prefix-cache-disk-gib N instead of --prefix-cache-file and "
            "--prefix-cache-save-mins");
    }
    if (cache.hybrid.device_snapshot_slots.is_explicit() &&
        cache.hybrid.device_snapshot_slots.resolved() != 0U) {
        throw std::invalid_argument("Qwen3.8-Flash-Next's prefix cache has no Device snapshot slots");
    }
    cache.hybrid.device_snapshot_slots.resolve(0U);
    if (cache.hybrid.host_state_precision != HybridHostStatePrecision::Fp32) {
        throw std::invalid_argument(
            "Qwen3.8-Flash-Next's prefix cache keeps snapshot state exact on the Host tier");
    }
    // Its endpoints publish asynchronously, after the lane that captured them may be reused;
    // holding them needs a capture-to-snapshot handover it does not have.
    if (cache.hybrid.tool_call_hold.is_explicit() &&
        cache.hybrid.tool_call_hold.resolved().count() != 0) {
        throw std::invalid_argument("Qwen3.8-Flash-Next's prefix cache has no tool-call holds");
    }
    cache.hybrid.tool_call_hold.resolve(std::chrono::milliseconds{0});
}

std::uint32_t tap_ladder_chunk(std::uint32_t prefill_chunk) noexcept {
    return prefill_chunk < 4096U ? prefill_chunk : 4096U;
}

const runtime::FamilyOptionRules& option_rules() {
    static constexpr runtime::FamilyOptionRules rules{
        .prefill_chunk               = kPrefillChunk,
        .prefill_chunk_beside_decode = kPrefillChunkBesideDecode,
        .draft_tokens_auto           = kDraftTokensAuto,
        .host_cache_default          = kDefaultHybridHostCacheBytes,
        .default_host_cache_bytes    = default_host_cache_bytes,
        .validate_draft_backend      = validate_draft_backend,
        .validate_draft_min_p        = validate_draft_min_p,
        .resolve_cache               = resolve_cache,
        .tap_ladder_chunk            = tap_ladder_chunk,
    };
    return rules;
}

} // namespace infernix::models::qwen4_exp
