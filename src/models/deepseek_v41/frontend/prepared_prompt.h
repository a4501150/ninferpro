#pragma once

#include "models/common/frontend/prompt_types.h"
#include "models/deepseek_v41/frontend/frontend.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::common::frontend {
struct ToolCallOutputContract;
}

namespace infernix::models::deepseek_v41 {

using common::frontend::PreparedTapHints;
using common::frontend::PrepareStats;
using common::frontend::PromptIdentity;

struct PreparedPromptData {
    std::vector<std::uint64_t> block_hashes;
    std::vector<std::uint64_t> block_extras;
    std::vector<TokenId> token_ids;
    PromptIdentity identity;
    PreparedTapHints tap_hints;
    std::shared_ptr<const common::frontend::ToolCallOutputContract> tool_call_output;
    bool starts_in_reasoning = false;
    std::string continuation_content;
    PrepareStats prepare;

    [[nodiscard]] bool has_media() const noexcept { return false; }
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
};

} // namespace infernix::models::deepseek_v41
