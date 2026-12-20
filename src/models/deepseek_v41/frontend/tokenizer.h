#pragma once

#include "models/common/frontend/bpe_tokenizer.h"

namespace infernix::models::deepseek_v41::frontend {

inline constexpr common::frontend::BpeDialect kDeepSeekTokenizerDialect{
    .label = "DeepSeek",
    .split_regex = "",
    .segmentation = common::frontend::BpeSegmentation::RegexSplits,
    .normalize_nfc = false,
    .allow_null_normalizer = false,
    .allow_empty_sequence_normalizer = true,
    .ignore_merges = false,
    .letter_with_mark = true,
    .max_digit_run = 3,
    .require_added_tokens_decoder = false,
    .allow_added_tokens_vocab_overlap = true,
    .allow_normalized_added_tokens = true,
};

class Tokenizer final : public common::frontend::BpeTokenizer {
public:
    explicit Tokenizer(common::frontend::TokenizerResources resources)
        : BpeTokenizer(resources, kDeepSeekTokenizerDialect) {}
};

} // namespace infernix::models::deepseek_v41::frontend
