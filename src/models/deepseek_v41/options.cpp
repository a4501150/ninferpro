#include "models/deepseek_v41/options.h"

#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {

void validate_expert_tail_skip(const EngineOptions& options) {
    if (options.expert_tail_skip != 0) {
        throw std::invalid_argument(
            "DeepSeek-V4.1 computes every routed expert: --expert-tail-skip does not apply");
    }
}

void validate_draft_backend(const EngineOptions& options) {
    if (options.speculative.backend != SpeculativeBackend::None &&
        options.speculative.backend != SpeculativeBackend::DSpark) {
        throw std::invalid_argument(
            "DeepSeek-V4.1 supports only --spec none or --spec dspark");
    }
}

} // namespace

const runtime::FamilyOptionRules& option_rules() {
    static constexpr runtime::FamilyOptionRules rules{
        .draft_tokens_auto         = kDraftTokensAuto,
        .validate_expert_tail_skip = validate_expert_tail_skip,
        .validate_draft_backend    = validate_draft_backend,
    };
    return rules;
}

} // namespace infernix::models::deepseek_v41
