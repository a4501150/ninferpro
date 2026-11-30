#pragma once

#include "models/common/frontend/bpe_tokenizer.h"

namespace infernix::models::glm5_next::frontend {

using common::frontend::AddedToken;
using common::frontend::BoundaryEncodedText;
using common::frontend::BpeMergeEntry;
using common::frontend::BpeMergeRule;
using common::frontend::BpeMergeTable;
using common::frontend::DecodedTokenView;
using common::frontend::DecodeOptions;
using common::frontend::EncodeOptions;
using common::frontend::TokenBoundaryResult;
using common::frontend::TokenizerResources;

inline constexpr common::frontend::BpeDialect kGlmTokenizerDialect{
    .label = "GLM",
    .split_regex =
        R"glm((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)glm",
    .normalize_nfc                = false,
    .ignore_merges                = true,
    .letter_with_mark             = false,
    .max_digit_run                = 3,
    .require_added_tokens_decoder = false,
};

class Tokenizer final : public common::frontend::BpeTokenizer {
public:
    explicit Tokenizer(TokenizerResources resources)
        : BpeTokenizer(resources, kGlmTokenizerDialect) {}
};

} // namespace infernix::models::glm5_next::frontend
