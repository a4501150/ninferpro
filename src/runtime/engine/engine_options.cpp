#include "runtime/engine/engine_options.h"

#include "runtime/engine/cpu_offload_spec.h"
#include "runtime/engine/experts_spec.h"

#include <cmath>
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
    if (options.purpose == EnginePurpose::Generation) {
        if (options.kv_capacity == 0) {
            throw std::invalid_argument("Engine kv_capacity must be nonzero");
        }
        if (options.kv_capacity < options.max_context) {
            throw std::invalid_argument("Engine kv_capacity must be at least max_context");
        }
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("Engine prefill_chunk must be a positive multiple of 128");
    }
    if (options.prefill_chunk_beside_decode == 0 ||
        options.prefill_chunk_beside_decode % 128 != 0) {
        throw std::invalid_argument(
            "Engine prefill_chunk_beside_decode must be a positive multiple of 128");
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
    if (options.experts.empty() && options.expert_placement_path.empty() &&
        options.expert_ram_bytes == 0) {
        throw std::invalid_argument(
            "Engine requires explicit expert placement (--experts, --expert-placement, or --expert-ram-mib)");
    }
    if (options.expert_ram_bytes != 0 &&
        (!options.experts.empty() || !options.expert_placement_path.empty())) {
        throw std::invalid_argument(
            "--expert-ram-mib sizes the RAM tier by bytes; --experts and --expert-placement name it by experts");
    }
    if (!options.experts.empty()) {
        static_cast<void>(parse_experts_spec(options.experts));
    }
    if (options.cpu_expert_workers > kMaxCpuExpertWorkers) {
        throw std::invalid_argument("Engine cpu_expert_workers must be in [0,256]");
    }
    if (options.cpu_expert_jobs > kMaxCpuExpertJobs) {
        throw std::invalid_argument("Engine cpu_expert_jobs must be in [0,512]");
    }
    static_cast<void>(parse_cpu_pcie_share_spec(options.cpu_pcie_share));
    if (options.loop_adapter_path.empty() &&
        (options.loop_passes != 0U || options.loop_cd_omega.has_value())) {
        throw std::invalid_argument("--loop-passes and --loop-cd-omega require --loop-adapter");
    }
    if (options.loop_passes != 0U && (options.loop_passes < 2U || options.loop_passes > 8U)) {
        throw std::invalid_argument("--loop-passes must be in [2,8]");
    }
    if (options.loop_cd_omega.has_value() && !std::isfinite(*options.loop_cd_omega)) {
        throw std::invalid_argument("--loop-cd-omega must be finite");
    }
    (void)family;
}

// The exact artifact, its execution signature, the KV and speculative formats, RoPE scaling, the
// prefill chunk and the product binary's build identity. Any difference makes the saved state
// meaningless, so the Disk tier starts empty.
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
    // A family's prefill bits may follow the chunk grid, so a state prefilled at another chunk
    // would not be the one this engine computes.
    out += ";chunk=" + std::to_string(options.prefill_chunk);
    out += ";build=" + options.context_cache.hybrid.persistent_identity;
    return out;
}

EngineOptions normalize_engine_options(EngineOptions options, const FamilyOptionRules& family) {
    switch (options.purpose) {
    case EnginePurpose::Generation:
        break;
    case EnginePurpose::CausalScoring:
        options.max_concurrency             = 1;
        options.max_pending_requests        = 1;
        options.kv_capacity                 = options.max_context;
        options.speculative                 = {};
        options.enable_vision               = false;
        options.use_cuda_graph              = false;
        options.context_cache               = ContextCacheOptions{.enabled = false};
        options.context_cache.host_capacity_bytes = 0;
        options.context_cache.hybrid.disk_capacity_bytes = 0;
        break;
    default:
        throw std::invalid_argument("Engine purpose is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("Engine prefill_chunk must be a positive multiple of 128");
    }
    if (options.prefill_chunk_beside_decode == 0 ||
        options.prefill_chunk_beside_decode % 128 != 0) {
        throw std::invalid_argument(
            "Engine prefill_chunk_beside_decode must be a positive multiple of 128");
    }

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
    if (family.validate_expert_tail_skip != nullptr) { family.validate_expert_tail_skip(options); }
    if (family.validate_loop_adapter != nullptr) { family.validate_loop_adapter(options); }
    if (options.speculative.draft_tokens_auto) {
        if (family.validate_draft_backend != nullptr) { family.validate_draft_backend(options); }
        if (options.speculative.draft_tokens == 0) {
            options.speculative.draft_tokens = family.draft_tokens_auto;
        }
    }
    if (!(options.speculative.draft_min_p >= 0.0F && options.speculative.draft_min_p <= 1.0F)) {
        throw std::invalid_argument("speculative draft_min_p (--spec-min-p) must be in [0,1]");
    }
    if (options.speculative.draft_min_p > 0.0F && family.validate_draft_min_p != nullptr) {
        family.validate_draft_min_p(options);
    }

    ContextCacheOptions& cache = options.context_cache;
    if (cache.enabled) {
        HybridPrefixCacheOptions& hybrid = cache.hybrid;
        if (!hybrid.disk_directory.empty()) {
            if (hybrid.disk_capacity_bytes == 0U) {
                throw std::invalid_argument("--prefix-cache-disk-gib must be positive");
            }
        } else {
            hybrid.disk_capacity_bytes = 0U;
        }
        if (cache.host_capacity_bytes == 0U && hybrid.disk_directory.empty()) {
            throw std::invalid_argument(
                "prefix cache keeps its snapshots in the Host or Disk tier: "
                "--host-context-mib must be positive without --prefix-cache-disk");
        }
        if (hybrid.max_new_taps > 64) {
            throw std::invalid_argument("hybrid taps per request must be at most 64");
        }
        if (hybrid.tap_ladder_tokens < 64 || hybrid.tap_min_gap_tokens < 64) {
            throw std::invalid_argument(
                "hybrid tap ladder and minimum gap must be at least 64 tokens");
        }
    } else {
        if (!cache.hybrid.disk_directory.empty()) {
            throw std::invalid_argument(
                "prefix cache Disk tier requires the context cache to be enabled");
        }
        cache.host_capacity_bytes        = 0U;
        cache.hybrid.disk_capacity_bytes = 0U;
    }
    return options;
}

} // namespace infernix::runtime
