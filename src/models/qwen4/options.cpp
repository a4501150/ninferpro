#include "models/qwen4/options.h"

#include <cmath>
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

void validate_loop_adapter(const EngineOptions& options) {
    if (options.loop_adapter_path.empty()) {
        if (options.loop_passes != 0U || options.loop_cd_omega.has_value()) {
            throw std::invalid_argument("--loop-passes and --loop-cd-omega require --loop-adapter");
        }
        return;
    }
    if (options.loop_passes != 0U && (options.loop_passes < 2U || options.loop_passes > 8U)) {
        throw std::invalid_argument("--loop-passes must be in [2,8]");
    }
    if (options.loop_cd_omega.has_value() && !std::isfinite(*options.loop_cd_omega)) {
        throw std::invalid_argument("--loop-cd-omega must be finite");
    }
}

const runtime::FamilyOptionRules& option_rules() {
    static constexpr runtime::FamilyOptionRules rules{
        .draft_tokens_auto      = kDraftTokensAuto,
        .validate_draft_backend = validate_draft_backend,
        .validate_draft_min_p   = validate_draft_min_p,
        .validate_loop_adapter  = validate_loop_adapter,
    };
    return rules;
}

} // namespace infernix::models::qwen4
