#include "models/deepseek_v41/frontend/resources.h"

#include <stdexcept>

namespace infernix::models::deepseek_v41 {

void parse_resources(FrontendResources& resources, const FrontendDomain& domain) {
    resources.tokenizer = std::make_shared<const frontend::Tokenizer>(
        common::frontend::TokenizerResources{resources.tokenizer_json,
                                             resources.tokenizer_config_json,
                                             resources.generation_config_json});
    const std::size_t count = resources.tokenizer->vocab_size();
    if (count > 0xFFFFFFFFu) {
        throw std::invalid_argument("tokenizer vocabulary exceeds the public token domain");
    }
    resources.public_token_count = static_cast<std::uint32_t>(count);
    if (domain.vocab_size != 0 && resources.public_token_count != domain.vocab_size) {
        throw std::invalid_argument("tokenizer vocabulary differs from the embedding rows");
    }
}

} // namespace infernix::models::deepseek_v41
