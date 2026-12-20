#pragma once

#include "infernix/types.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::product {

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    if (value == "none") { return SpeculativeBackend::None; }
    if (value == "mtp") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    if (value == "dflash2") { return SpeculativeBackend::DFlash2; }
    if (value == "dspark") { return SpeculativeBackend::DSpark; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::DFlash2:
        return "dflash2";
    case SpeculativeBackend::DSpark:
        return "dspark";
    }
    return "unknown";
}

// Parses --spec-min-p: a draft-head probability in [0, 1].
[[nodiscard]] inline float parse_draft_min_p(std::string_view value) {
    const std::string text(value);
    char* end                = nullptr;
    const double probability = std::strtod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || !(probability >= 0.0) ||
        !(probability <= 1.0)) {
        throw std::invalid_argument("--spec-min-p takes a probability in [0,1]: " + text);
    }
    return static_cast<float>(probability);
}

[[nodiscard]] inline std::string draft_min_p_text(const SpeculativeOptions& options) {
    char text[32];
    std::snprintf(text, sizeof(text), "%g", static_cast<double>(options.draft_min_p));
    return text;
}

// Applies a --draft-tokens value: "auto" selects online adaptive draft length up to the family's
// ceiling (draft_tokens 0 until the Engine resolves it); anything else is a fixed draft count.
inline void apply_draft_tokens(SpeculativeOptions& options, std::string_view value) {
    options.draft_tokens_auto = value == "auto";
    options.draft_tokens      = 0;
    if (options.draft_tokens_auto) { return; }
    if (value.empty() || value.size() > 3 ||
        value.find_first_not_of("0123456789") != std::string_view::npos) {
        throw std::invalid_argument("--draft-tokens takes a count or auto: " + std::string(value));
    }
    options.draft_tokens = static_cast<std::uint32_t>(std::stoul(std::string(value)));
}

[[nodiscard]] inline std::uint32_t
speculative_verify_drafts(const SpeculativeOptions& options) noexcept {
    return options.draft_tokens;
}

inline void validate_speculative_cli_options(const SpeculativeOptions& options) {
    if (options.ngram_archive_bytes != 0 &&
        (options.ngram_draft_tokens == 0 || options.ngram_session_bytes < (1ULL << 20) ||
         options.ngram_session_bytes > options.ngram_archive_bytes)) {
        throw std::invalid_argument("ngram archive requires ngram drafting and session capacity "
                                    "between 1 MiB and total archive capacity");
    }
    if (options.ngram_draft_tokens != 0 &&
        (options.ngram_draft_tokens > 63 || options.ngram_min_match < 4 ||
         options.ngram_min_match > 64)) {
        throw std::invalid_argument("ngram drafts must be 1..63 with a minimum match of 4..64");
    }
    if (options.draft_min_p > 0.0F && options.backend != SpeculativeBackend::Mtp &&
        options.backend != SpeculativeBackend::DFlash2 &&
        options.backend != SpeculativeBackend::DSpark) {
        throw std::invalid_argument("--spec-min-p requires --spec mtp, dflash2, or dspark");
    }
    if (options.draft_tokens_auto && options.backend != SpeculativeBackend::Mtp &&
        options.backend != SpeculativeBackend::DFlash2 &&
        options.backend != SpeculativeBackend::DSpark) {
        throw std::invalid_argument("--draft-tokens auto requires --spec mtp, dflash2, or dspark");
    }
    if (!options.draft_model.empty() && options.backend != SpeculativeBackend::DFlash2 &&
        options.backend != SpeculativeBackend::DSpark) {
        throw std::invalid_argument(
            "--draft-model requires a companion drafter backend (--spec dflash2 or dspark)");
    }
    switch (options.backend) {
    case SpeculativeBackend::None:
        if (options.draft_tokens != 0 || options.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "--draft-tokens and --lm-head-draft require --spec mtp|dflash|dflash2|dspark");
        }
        return;
    case SpeculativeBackend::Mtp:
        if (options.draft_tokens_auto) { return; }
        if (options.draft_tokens == 0 || options.draft_tokens > 7) {
            throw std::invalid_argument("--spec mtp requires --draft-tokens in [1,7] or auto");
        }
        return;
    case SpeculativeBackend::DFlash:
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash requires --draft-tokens in [1,15]");
        }
        return;
    case SpeculativeBackend::DFlash2:
        if (options.draft_tokens_auto) { return; }
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash2 requires --draft-tokens in [1,15] or auto");
        }
        return;
    case SpeculativeBackend::DSpark:
        if (options.draft_tokens_auto) { return; }
        if (options.draft_tokens == 0 || options.draft_tokens > 5) {
            throw std::invalid_argument("--spec dspark requires --draft-tokens in [1,5] or auto");
        }
        return;
    }
    throw std::invalid_argument("invalid speculative backend");
}

} // namespace infernix::product
