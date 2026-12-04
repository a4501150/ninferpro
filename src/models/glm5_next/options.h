#pragma once

// The Glm5Next (GLM-5.3-Flash) family's option rules (FamilyOptionRules).

#include "infernix/types.h"
#include "runtime/engine/engine_options.h"

#include <cstdint>

namespace infernix::models::glm5_next {

// Default ceiling for --draft-tokens auto (glm5_3-flash-design.md §10.2).
constexpr std::uint32_t kDraftTokensAuto = 5U;

[[nodiscard]] const runtime::FamilyOptionRules& option_rules();

} // namespace infernix::models::glm5_next
