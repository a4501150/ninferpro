#pragma once

// The Qwen4 family's option rules (FamilyOptionRules).

#include "infernix/types.h"
#include "runtime/engine/engine_options.h"

namespace infernix::models::qwen4 {

// Default ceiling for --draft-tokens auto when no explicit ceiling is given.
constexpr std::uint32_t kDraftTokensAuto = 7U;

void validate_draft_backend(const EngineOptions& options);
void validate_draft_min_p(const EngineOptions& options);
void validate_loop_adapter(const EngineOptions& options);

[[nodiscard]] const runtime::FamilyOptionRules& option_rules();

} // namespace infernix::models::qwen4
