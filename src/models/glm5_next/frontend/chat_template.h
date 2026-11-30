#pragma once

#include "models/common/frontend/chat_template.h"
#include "models/glm5_next/frontend/prepared_prompt.h"
#include "models/glm5_next/frontend/prompt_layout.h"
#include "models/glm5_next/frontend/tokenizer.h"

namespace infernix::models::glm5_next::frontend {

using common::frontend::ChatMessage;
using common::frontend::ChatPart;
using common::frontend::ChatPartKind;
using common::frontend::ChatRenderOptions;
using common::frontend::check_preparation_control;
using common::frontend::MediaData;
using common::frontend::MediaPlaceholderByteSpec;
using common::frontend::MediaTokenRunByteSpec;
using common::frontend::Modality;
using common::frontend::RenderedChat;
using common::frontend::RewriteCheckpointByteSpec;
using common::frontend::ToolCall;

inline constexpr common::frontend::ChatTemplateDialect kChatTemplateDialect{
    .inspect_layout                 = &inspect_prompt_layout,
    .tool_response_close            = "</tool_response>",
    .image_end_tag                  = "<|end_of_image|>",
    .video_end_tag                  = "<|end_of_video|>",
    .stripped_continuation_fallback = true,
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

} // namespace infernix::models::glm5_next::frontend
