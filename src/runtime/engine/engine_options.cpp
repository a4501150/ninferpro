#include "runtime/engine/engine_options.h"

#include "runtime/engine/cpu_offload_spec.h"
#include "runtime/engine/experts_spec.h"

#include <algorithm>
#include <stdexcept>
#include <system_error>

namespace infernix::runtime {

void validate_engine_options(const EngineOptions& options, const FamilyOptionRules& family) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    // .infernix and .ninfer name the same v3 container (Infernix began as a fork of NInfer).
    if (const auto extension = options.artifact_path.extension();
        extension != ".infernix" && extension != ".ninfer") {
        throw std::invalid_argument("Infernix accepts only .infernix and .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Unset:
        throw std::invalid_argument("Engine kv_capacity policy must not be Unset");
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (family.validate_explicit_kv_capacity != nullptr) {
            family.validate_explicit_kv_capacity(options);
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    if (options.vram_headroom_bytes.is_unset()) {
        throw std::invalid_argument("Engine vram_headroom_bytes policy must not be Unset");
    }
    if (options.prefill_chunk.is_unset()) {
        throw std::invalid_argument("Engine prefill_chunk policy must not be Unset");
    }
    if (options.prefill_chunk.is_explicit() &&
        (options.prefill_chunk.resolved() == 0 || options.prefill_chunk.resolved() % 128 != 0)) {
        throw std::invalid_argument("Engine prefill_chunk must be a positive multiple of 128");
    }
    if (options.prefill_chunk_beside_decode.is_unset()) {
        throw std::invalid_argument("Engine prefill_chunk_beside_decode policy must not be Unset");
    }
    if (options.prefill_chunk_beside_decode.is_explicit() &&
        (options.prefill_chunk_beside_decode.resolved() == 0 ||
         options.prefill_chunk_beside_decode.resolved() % 128 != 0)) {
        throw std::invalid_argument(
            "Engine prefill_chunk_beside_decode must be a positive multiple of 128");
    }
    if (options.expert_ram_bytes.is_unset()) {
        throw std::invalid_argument("Engine expert_ram_bytes policy must not be Unset");
    }
    if (options.expert_pin_bytes.is_unset()) {
        throw std::invalid_argument("Engine expert_pin_bytes policy must not be Unset");
    }
    if (options.experts.is_unset()) {
        throw std::invalid_argument("Engine experts policy must not be Unset");
    }
    if (options.cpu_expert_workers.is_unset()) {
        throw std::invalid_argument("Engine cpu_expert_workers policy must not be Unset");
    }
    if (options.cpu_expert_jobs.is_unset()) {
        throw std::invalid_argument("Engine cpu_expert_jobs policy must not be Unset");
    }
    if (options.cpu_pcie_share.is_unset()) {
        throw std::invalid_argument("Engine cpu_pcie_share policy must not be Unset");
    }
    if (options.ngram_residency == NgramResidency::Unset) {
        throw std::invalid_argument("Engine ngram_residency must not be Unset");
    }
    if (options.enable_vision && options.vision_offload == VisionOffload::Unset) {
        throw std::invalid_argument("Engine vision_offload must not be Unset when Vision is enabled");
    }
    if (options.context_cache.enabled && options.context_cache.host_capacity.is_unset()) {
        throw std::invalid_argument("Engine context_cache.host_capacity policy must not be Unset");
    }
    if (options.speculative.draft_min_p.is_unset()) {
        throw std::invalid_argument("Engine speculative.draft_min_p policy must not be Unset");
    }
    if (const auto interval = options.context_cache.hybrid.persistent_save_interval; interval.count() != 0) {
        if (interval.count() < 0) { throw std::invalid_argument("prefix cache save interval must not be negative"); }
        if (options.context_cache.hybrid.persistent_file.empty()) {
            throw std::invalid_argument("a periodic prefix cache save needs a prefix cache file");
        }
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
    if (options.prefill_split_workspace_mib > kMaximumPrefillSplitWorkspaceMiB) {
        throw std::invalid_argument("Engine prefill_split_workspace_mib must be in [0,16384]");
    }
    if (family.validate_logits_dtype != nullptr) { family.validate_logits_dtype(options); }
    // Every model refuses malformed offload specs, whether or not it has an expert cache.
    if (options.experts.is_explicit()) {
        static_cast<void>(parse_experts_spec(options.experts.resolved()));
    }
    if (options.cpu_expert_workers.is_explicit() &&
        options.cpu_expert_workers.resolved() > kMaxCpuExpertWorkers) {
        throw std::invalid_argument("Engine cpu_expert_workers must be in [0,256]");
    }
    if (options.cpu_expert_jobs.is_explicit() &&
        options.cpu_expert_jobs.resolved() > kMaxCpuExpertJobs) {
        throw std::invalid_argument("Engine cpu_expert_jobs must be in [0,512]");
    }
    if (options.cpu_pcie_share.is_explicit()) {
        static_cast<void>(parse_cpu_pcie_share_spec(options.cpu_pcie_share.resolved()));
    }
}

// The exact artifact, its execution signature, the KV and speculative formats, RoPE scaling, the
// prefill chunk and the product binary's build identity. Any difference makes the saved state
// meaningless, so the file is ignored.
std::string hybrid_cache_fingerprint(const EngineOptions& options, const std::string& signature) {
    std::error_code error;
    const auto size = std::filesystem::file_size(options.artifact_path, error);
    const auto time = std::filesystem::last_write_time(options.artifact_path, error);
    std::string out = "artifact=" + std::filesystem::absolute(options.artifact_path).string();
    out += ";size=" + std::to_string(error ? 0U : size);
    out += ";mtime=" + std::to_string(error ? 0 : time.time_since_epoch().count());
    out += ";signature=" + signature;
    out += ";kv=" + std::to_string(static_cast<int>(options.kv_cache));
    out += ";speculative=" + std::to_string(static_cast<int>(options.speculative.backend));
    out += ";yarn=" + std::to_string(options.rope_yarn_factor);
    // A family's exact-route prefill bits may follow the chunk grid, so a state prefilled at
    // another chunk would not be the one this engine computes.
    out += ";chunk=" + std::to_string(options.prefill_chunk.resolved());
    out += ";host_state=" +
           std::to_string(static_cast<int>(options.context_cache.hybrid.host_state_precision));
    out += ";build=" + options.context_cache.hybrid.persistent_identity;
    return out;
}

EngineOptions normalize_engine_options(EngineOptions options, const FamilyOptionRules& family) {
    switch (options.purpose) {
    case EnginePurpose::Generation:
        break;
    case EnginePurpose::CausalScoring:
        options.max_concurrency      = 1;
        options.max_pending_requests = 1;
        options.kv_capacity         = KvCapacityPolicy::explicit_capacity(options.max_context);
        options.speculative          = {};
        options.enable_vision        = false;
        options.use_cuda_graph       = false;
        options.context_cache        = ContextCacheOptions{.enabled = false};
        break;
    default:
        throw std::invalid_argument("Engine purpose is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }

    ContextCacheOptions& cache = options.context_cache;
    if (options.speculative.ngram_archive_bytes != 0 &&
        options.speculative.ngram_draft_tokens == 0) {
        throw std::invalid_argument(
            "the cross-request ngram archive requires ngram drafting; enable --ngram-draft-tokens");
    }
    if (options.speculative.ngram_archive_bytes != 0 &&
        (options.speculative.ngram_session_bytes < (1ULL << 20) ||
         options.speculative.ngram_session_bytes > options.speculative.ngram_archive_bytes)) {
        throw std::invalid_argument("ngram session capacity must be between 1 MiB and the total "
                                    "archive capacity");
    }
    const std::uint32_t concurrency = options.max_concurrency;

    // The model's automatic prefill chunk (each family's tuning notes live with its constant).
    if (options.prefill_chunk.is_unset()) {
        throw std::invalid_argument("Engine prefill_chunk policy must not be Unset");
    }
    if (options.prefill_chunk.is_auto()) { options.prefill_chunk.resolve(family.prefill_chunk); }
    if (options.prefill_chunk_beside_decode.is_unset()) {
        throw std::invalid_argument("Engine prefill_chunk_beside_decode policy must not be Unset");
    }
    if (options.prefill_chunk_beside_decode.is_auto()) {
        options.prefill_chunk_beside_decode.resolve(family.prefill_chunk_beside_decode != 0
                                                        ? family.prefill_chunk_beside_decode
                                                        : options.prefill_chunk.resolved());
    }
    if (family.validate_expert_tail_skip != nullptr) { family.validate_expert_tail_skip(options); }
    if (options.speculative.draft_tokens_auto) {
        if (family.validate_draft_backend != nullptr) { family.validate_draft_backend(options); }
        if (options.speculative.draft_tokens == 0) {
            options.speculative.draft_tokens = family.draft_tokens_auto;
        }
    }
    // A family without the draft-confidence gate refuses it rather than ignoring a tuning value.
    if (options.speculative.draft_min_p.is_unset()) {
        throw std::invalid_argument("speculative draft_min_p policy must not be Unset");
    }
    if (options.speculative.draft_min_p.is_explicit()) {
        const float p = options.speculative.draft_min_p.resolved();
        if (!(p >= 0.0F && p <= 1.0F)) {
            throw std::invalid_argument("speculative draft_min_p (--spec-min-p) must be in [0,1]");
        }
        if (family.validate_draft_min_p != nullptr) { family.validate_draft_min_p(options); }
    }
    if (cache.enabled) {
        // One pinned Host slab pool serves blocks and snapshots alike; its size is the only
        // capacity a deployment has to choose (docs/maintainer/hybrid-prefix-cache-spec.md §5.4).
        // Explicit "auto" derives the capacity from max_context, KV format, and KV pool capacity.
        if (cache.host_capacity.is_unset()) {
            throw std::invalid_argument("prefix cache host_capacity policy must not be Unset");
        }
        if (cache.host_capacity.is_auto()) {
            const std::uint64_t fallback =
                family.default_host_cache_bytes != nullptr
                    ? family.default_host_cache_bytes(options)
                    : (family.host_cache_default != 0 ? family.host_cache_default
                                                      : kDefaultHybridHostCacheBytes);
            cache.host_capacity.resolve(static_cast<std::size_t>(fallback));
        }
        const bool host_tier             = cache.host_capacity.resolved() != 0;
        HybridPrefixCacheOptions& hybrid = cache.hybrid;
        if (!hybrid.disk_directory.empty()) {
#ifdef _WIN32
            throw std::invalid_argument("the prefix cache Disk tier (--prefix-cache-disk) needs cuFile, which has no "
                                        "Windows build");
#endif
            if (family.validate_disk_tier != nullptr) { family.validate_disk_tier(options); }
        } else if (hybrid.disk_capacity_bytes.is_explicit() &&
                   hybrid.disk_capacity_bytes.resolved() != 0U) {
            throw std::invalid_argument("--prefix-cache-disk-gib needs --prefix-cache-disk");
        } else {
            hybrid.disk_capacity_bytes.resolve(0U);
        }
        // The family's own tier rules and defaults.
        if (family.resolve_cache != nullptr) {
            family.resolve_cache(cache, options, concurrency, host_tier);
        }
        // Taps without a Host or Disk backing tier would evict other conversations' Device slots.
        const bool backing_tier = host_tier || !hybrid.disk_directory.empty();
        if (hybrid.max_new_taps.is_auto()) { hybrid.max_new_taps.resolve(backing_tier ? 8U : 2U); }
        // Ladder taps are realized on prefill chunk boundaries, so the ladder never refines below
        // the chunk: coarser ladders only waste snapshots on taps that share one boundary.
        const std::uint32_t prefill_chunk = options.prefill_chunk.resolved();
        const std::uint32_t chunk         = std::max<std::uint32_t>(
            family.tap_ladder_chunk != nullptr ? family.tap_ladder_chunk(prefill_chunk)
                                               : prefill_chunk,
            64U);
        if (hybrid.tap_ladder_tokens.is_auto()) {
            hybrid.tap_ladder_tokens.resolve(std::max<std::uint32_t>(4096U, 2U * chunk));
        }
        if (hybrid.tap_min_gap_tokens.is_auto()) {
            hybrid.tap_min_gap_tokens.resolve(std::max<std::uint32_t>(1024U, chunk));
        }
        if (hybrid.device_snapshot_slots.resolved() > 64) {
            throw std::invalid_argument("hybrid device snapshot slots must be in [1,64]");
        }
        if (hybrid.tool_call_hold.resolved().count() < 0) {
            throw std::invalid_argument("hybrid tool-call hold must not be negative");
        }
        if (hybrid.max_new_taps.resolved() > 64) {
            throw std::invalid_argument("hybrid taps per request must be at most 64");
        }
        if (hybrid.tap_ladder_tokens.resolved() < 64 || hybrid.tap_min_gap_tokens.resolved() < 64) {
            throw std::invalid_argument(
                "hybrid tap ladder and minimum gap must be at least 64 tokens");
        }
    } else {
        // Without a prefix cache every request starts from the root and nothing is retained:
        // the lanes' StateImages are the only Device state and there is no Host tier.
        if ((cache.host_capacity.is_explicit() && cache.host_capacity.resolved() != 0) ||
            (cache.hybrid.device_snapshot_slots.is_explicit() &&
             cache.hybrid.device_snapshot_slots.resolved() != 0) ||
            !cache.hybrid.disk_directory.empty() ||
            (cache.hybrid.disk_capacity_bytes.is_explicit() &&
             cache.hybrid.disk_capacity_bytes.resolved() != 0)) {
            throw std::invalid_argument(
                "prefix cache capacities require the context cache to be enabled");
        }
        if ((cache.hybrid.tool_call_hold.is_explicit() &&
             cache.hybrid.tool_call_hold.resolved().count() != 0) ||
            cache.hybrid.host_state_precision != HybridHostStatePrecision::Fp32) {
            throw std::invalid_argument("prefix cache policies require the context cache to be enabled");
        }
        cache.host_capacity                = PolicyValue<std::size_t>::explicit_value(0U);
        cache.hybrid.disk_capacity_bytes   = PolicyValue<std::uint64_t>::explicit_value(0U);
        cache.hybrid.device_snapshot_slots = PolicyValue<std::uint32_t>::explicit_value(0U);
        cache.hybrid.tool_call_hold =
            PolicyValue<std::chrono::milliseconds>::explicit_value(std::chrono::milliseconds{0});
    }
    return options;
}

} // namespace infernix::runtime
