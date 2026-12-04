#pragma once

#include "models/common/frontend/bpe_tokenizer.h"

namespace infernix::models::qwen_common::frontend {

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

inline constexpr common::frontend::BpeDialect kQwenTokenizerDialect{
    .label = "Qwen",
    .split_regex =
        R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen",
    .normalize_nfc                = true,
    .allow_null_normalizer        = true,
    .ignore_merges                = false,
    .letter_with_mark             = true,
    .max_digit_run                = 1,
    .require_added_tokens_decoder = true,
};

class Tokenizer final : public common::frontend::BpeTokenizer {
public:
    explicit Tokenizer(TokenizerResources resources)
        : BpeTokenizer(resources, kQwenTokenizerDialect) {}
};

} // namespace infernix::models::qwen_common::frontend
