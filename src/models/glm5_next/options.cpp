#include "models/glm5_next/options.h"

#include <stdexcept>

namespace infernix::models::glm5_next {

void validate_expert_tail_skip(const EngineOptions& options) {
    if (options.expert_tail_skip != 0) {
        throw std::invalid_argument(
            "GLM-5.3-Flash computes every routed expert: --expert-tail-skip does not apply");
    }
}

const runtime::FamilyOptionRules& option_rules() {
    static constexpr runtime::FamilyOptionRules rules{
        .draft_tokens_auto         = kDraftTokensAuto,
        .validate_expert_tail_skip = validate_expert_tail_skip,
    };
    return rules;
}

} // namespace infernix::models::glm5_next
