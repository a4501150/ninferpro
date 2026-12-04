#include "models/qwen3_5/options.h"

#include <stdexcept>

namespace infernix::models::qwen3_5 {

void validate_headroom(const EngineOptions& options) {
    if (options.vram_headroom_bytes.is_explicit()) {
        throw std::invalid_argument(
            "Qwen3.5 applies --vram-headroom-mib only with --kv-capacity auto");
    }
}

void validate_expert_tail_skip(const EngineOptions& options) {
    if (options.expert_tail_skip != 0) {
        throw std::invalid_argument(
            "--expert-tail-skip applies to Qwen3.8-Flash-Next (its offloaded experts) only");
    }
}

void validate_draft_backend(const EngineOptions& options) {
    if (options.speculative.backend != SpeculativeBackend::Mtp) {
        throw std::invalid_argument(
            "--draft-tokens auto requires --spec mtp (Qwen3.8-Flash-Next: also dflash2)");
    }
}

void validate_logits_dtype(const EngineOptions& options) {
    // The head runs through ops::linear, whose output is BF16 for every head format, and the
    // round buffers and CUDA Graphs are planned for BF16 logits; no FP32 head route exists (as
    // upstream refuses a head format that cannot produce FP32 logits, the family refuses the
    // dtype).
    if (options.logits_dtype != LogitsDtype::BF16) {
        throw std::invalid_argument(
            "Qwen3.5/3.6/3.8 head logits are BF16; pass --logits-dtype bf16 (FP32 logits are "
            "Qwen3.8-Flash-Next's)");
    }
}

void validate_disk_tier(const EngineOptions& options) {
    (void)options;
    throw std::invalid_argument(
        "the prefix cache Disk tier (--prefix-cache-disk) applies to Qwen3.8-Flash-Next only");
}

void validate_draft_min_p(const EngineOptions& options) {
    (void)options;
    throw std::invalid_argument(
        "--spec-min-p applies to Qwen3.8-Flash-Next with --spec mtp or dflash2 only");
}

void resolve_cache(ContextCacheOptions& cache, const EngineOptions& options, std::uint32_t concurrency,
                   bool host_tier) {
    (void)options;
    if (cache.hybrid.device_snapshot_slots.is_auto()) {
        cache.hybrid.device_snapshot_slots.resolve(concurrency + (host_tier ? 1U : 2U));
    }
    if (cache.hybrid.tool_call_hold.is_auto()) {
        cache.hybrid.tool_call_hold.resolve(kDefaultToolCallHold);
    }
    // The shared range check keeps [1,64]; an explicitly disabled slot count is refused here.
    if (cache.hybrid.device_snapshot_slots.resolved() == 0U) {
        throw std::invalid_argument("hybrid device snapshot slots must be in [1,64]");
    }
}

const runtime::FamilyOptionRules& option_rules() {
    static constexpr runtime::FamilyOptionRules rules{
        .prefill_chunk                 = kPrefillChunk,
        .draft_tokens_auto             = kDraftTokensAuto,
        .validate_explicit_kv_capacity = validate_headroom,
        .validate_logits_dtype         = validate_logits_dtype,
        .validate_expert_tail_skip     = validate_expert_tail_skip,
        .validate_draft_backend        = validate_draft_backend,
        .validate_draft_min_p          = validate_draft_min_p,
        .validate_disk_tier            = validate_disk_tier,
        .resolve_cache                 = resolve_cache,
    };
    return rules;
}

} // namespace infernix::models::qwen3_5
