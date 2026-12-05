#pragma once

// The shared, artifact-free Engine option checks and defaults. Family-specific rules (the
// adaptive draft ceiling and family refusals) arrive via FamilyOptionRules (models/<family>/options.h).

#include "infernix/types.h"

#include <cstdint>
#include <string>

namespace infernix::runtime {

// A model family's option rules. Startup only; a null hook accepts.
struct FamilyOptionRules {
    // --draft-tokens auto ceiling when draft_tokens == 0.
    std::uint32_t draft_tokens_auto = 0;
    void (*validate_expert_tail_skip)(const EngineOptions&) = nullptr;
    // --draft-tokens auto backend support.
    void (*validate_draft_backend)(const EngineOptions&) = nullptr;
    // --spec-min-p backend support.
    void (*validate_draft_min_p)(const EngineOptions&) = nullptr;
    // --loop-adapter family support and option bounds.
    void (*validate_loop_adapter)(const EngineOptions&) = nullptr;
};

// Validates options and resolves runtime-only normalization (CausalScoring overrides and
// --draft-tokens auto ceiling).
EngineOptions normalize_engine_options(EngineOptions options, const FamilyOptionRules& family);

// Artifact-free option checks shared by every family, run before opening the artifact.
void validate_engine_options(const EngineOptions& options, const FamilyOptionRules& family);

// Everything the bytes of a persisted hybrid Disk tier depend on besides its geometry (which the
// file records itself); a different value makes a saved file meaningless.
[[nodiscard]] std::string hybrid_cache_fingerprint(const EngineOptions& options, const std::string& signature);

} // namespace infernix::runtime
