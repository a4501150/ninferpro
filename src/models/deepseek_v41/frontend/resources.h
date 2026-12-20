#pragma once

#include "models/deepseek_v41/frontend/tokenizer.h"

#include <cstdint>
#include <memory>
#include <string_view>

namespace infernix::models::deepseek_v41 {

struct FrontendResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view chat_template_jinja;
    std::string_view generation_config_json;
    // Engram hash metadata and compressed token map written by the converter (empty without Engram).
    std::string_view engram_hash_meta;
    std::shared_ptr<const frontend::Tokenizer> tokenizer;
    std::uint32_t public_token_count = 0;
};

struct FrontendDomain {
    std::uint32_t vocab_size = 0;
};

void parse_resources(FrontendResources& resources, const FrontendDomain& domain);

} // namespace infernix::models::deepseek_v41
