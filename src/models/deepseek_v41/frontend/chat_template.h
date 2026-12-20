#pragma once

#include "models/common/frontend/chat_template.h"
#include "models/deepseek_v41/frontend/prompt_layout.h"

namespace infernix::models::deepseek_v41::frontend {

inline constexpr common::frontend::ChatTemplateDialect kChatTemplateDialect{
    .inspect_layout                 = &inspect_prompt_layout,
    .tool_response_close            = "</tool_result>",
    .image_end_tag                  = "",
    .video_end_tag                  = "",
    .stripped_continuation_fallback = false,
};

class CompiledChatTemplate : public common::frontend::ChatTemplate {
public:
    [[nodiscard]] static CompiledChatTemplate
    resolve(std::string_view source, std::string source_name = "chat_template.jinja",
            nlohmann::ordered_json special_tokens = nlohmann::ordered_json::object()) {
        return CompiledChatTemplate(common::frontend::ChatTemplate::resolve(
            source, kChatTemplateDialect, std::move(source_name), std::move(special_tokens)));
    }

private:
    explicit CompiledChatTemplate(common::frontend::ChatTemplate base)
        : common::frontend::ChatTemplate(std::move(base)) {}
};

} // namespace infernix::models::deepseek_v41::frontend
