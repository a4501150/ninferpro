#pragma once

#include "infernix/types.h"
#include "runtime/engine/engine_options.h"

#include <cstdint>

namespace infernix::models::deepseek_v41 {

// Default ceiling for --draft-tokens auto (DSpark native block_size = 5).
constexpr std::uint32_t kDraftTokensAuto = 5U;

[[nodiscard]] const runtime::FamilyOptionRules& option_rules();

} // namespace infernix::models::deepseek_v41
