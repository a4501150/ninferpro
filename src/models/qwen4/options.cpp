#include "models/qwen4/options.h"

#include <stdexcept>

namespace infernix::models::qwen4 {

void validate_draft_backend(const EngineOptions& options) {
    if (options.speculative.backend != SpeculativeBackend::Mtp &&
        options.speculative.backend != SpeculativeBackend::DFlash2) {
        throw std::invalid_argument(
            "--draft-tokens auto requires --spec mtp or dflash2");
    }
}

void validate_draft_min_p(const EngineOptions& options) {
    if (options.speculative.backend != SpeculativeBackend::Mtp &&
        options.speculative.backend != SpeculativeBackend::DFlash2) {
        throw std::invalid_argument(
            "--spec-min-p applies to Qwen4 with --spec mtp or dflash2 only");
    }
}

const runtime::FamilyOptionRules& option_rules() {
    static constexpr runtime::FamilyOptionRules rules{
        .draft_tokens_auto      = kDraftTokensAuto,
        .validate_draft_backend = validate_draft_backend,
        .validate_draft_min_p   = validate_draft_min_p,
    };
    return rules;
}

} // namespace infernix::models::qwen4
