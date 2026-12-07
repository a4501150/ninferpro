#pragma once

// Shared Jinja chat-template driver, message/boundary tracker, and prompt-layout types composed by
// each model family with its ChatTemplateDialect (family layout inspector and closing tags).

#include "models/common/frontend/prompt_types.h"
#include "text/jinja.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::common::frontend {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class ChatPartKind {
    Text,
    Image,
    Video,
};

struct MediaPlaceholderByteSpec {
    text::ByteSpan bytes;
    Modality modality      = Modality::Image;
    std::size_t item_index = 0;
};

struct MediaTokenRunByteSpec {
    text::ByteSpan bytes;
    Modality modality       = Modality::Image;
    std::size_t item_index  = 0;
    std::size_t frame_index = 0;
};

struct MediaData {
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
    ImageResizePolicy image_resize_policy = ImageResizePolicy::Downsize;
};

struct ChatPart {
    ChatPartKind kind = ChatPartKind::Text;
    std::string text;
    MediaData media;

    static ChatPart text_part(std::string value) {
        ChatPart part;
        part.text = std::move(value);
        return part;
    }

    static ChatPart image(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Image;
        part.media = std::move(value);
        return part;
    }

    static ChatPart video(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Video;
        part.media = std::move(value);
        return part;
    }
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<ChatPart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;

    [[nodiscard]] bool has_media() const noexcept;
};

struct ChatRenderOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    // Internal renderer control used by frontend qualification. Product PromptInput always
    // selects either a new assistant turn or continuation of the final assistant.
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::string chat_template_kwargs_json;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
    std::vector<PromptCacheMarker> cache_markers;
};

struct RewriteCheckpointByteSpec {
    RewriteCheckpointKind kind  = RewriteCheckpointKind::TurnClosure;
    std::size_t offset          = 0;
    std::size_t recovery_offset = 0;
};

struct RenderedChat {
    std::string text;
    std::string continuation_content;
    std::vector<text::ByteSpan> literal_spans;
    bool starts_in_reasoning = false;
    std::vector<MediaPlaceholderByteSpec> media_placeholders;
    std::vector<MediaTokenRunByteSpec> media_token_runs;
    std::optional<RewriteCheckpointByteSpec> rewrite_checkpoint;
    std::vector<std::size_t> rewrite_execution_boundaries;
    std::vector<std::optional<std::size_t>> message_boundaries;
    std::vector<std::optional<std::size_t>> cache_boundaries;
};

struct MessageLayout {
    ChatRole role             = ChatRole::User;
    std::size_t begin         = 0;
    std::size_t content_begin = 0;
    std::size_t content_end   = 0;
    std::size_t end           = 0;
    bool closed               = false;
};

struct PromptLayout {
    std::vector<MessageLayout> messages;
    std::vector<MediaPlaceholderByteSpec> media_placeholders;
    std::vector<std::size_t> execution_boundaries;
    bool starts_in_reasoning = false;
};

[[nodiscard]] bool template_bytes(const text::TemplateOutput& output, std::size_t begin,
                                  std::size_t end) noexcept;
[[nodiscard]] std::size_t
find_template_marker(const text::TemplateOutput& output, std::string_view marker,
                     std::size_t begin, std::size_t end = std::string::npos) noexcept;
[[nodiscard]] std::optional<text::ByteSpan>
unique_output_region(const text::TemplateOutput& rendered, std::uint32_t tag);
[[nodiscard]] std::optional<std::size_t> source_boundary(const text::TemplateOutput& rendered,
                                                         std::uint32_t tag, std::size_t offset);

struct ChatTemplateDialect {
    using InspectLayoutFn = PromptLayout (*)(const text::TemplateOutput&,
                                             std::span<const Modality>);

    InspectLayoutFn inspect_layout = nullptr;
    std::string_view tool_response_close;
    std::string_view image_end_tag;
    std::string_view video_end_tag;
    bool stripped_continuation_fallback = false;
};

class ChatTemplate {
public:
    [[nodiscard]] static ChatTemplate
    resolve(std::string_view source, ChatTemplateDialect dialect,
            std::string source_name               = "chat_template.jinja",
            nlohmann::ordered_json special_tokens = nlohmann::ordered_json::object());

    [[nodiscard]] RenderedChat render(const std::vector<ChatMessage>& messages,
                                      ChatRenderOptions options         = {},
                                      const PreparationControl& control = {}) const;

protected:
    ChatTemplate(text::JinjaTemplate compiled, nlohmann::ordered_json special_tokens,
                 ChatTemplateDialect dialect)
        : compiled_(std::move(compiled)), special_tokens_(std::move(special_tokens)),
          dialect_(dialect) {}

private:
    text::JinjaTemplate compiled_;
    nlohmann::ordered_json special_tokens_;
    ChatTemplateDialect dialect_;
    std::uint8_t accepted_efforts_ = 0x3f;
};

} // namespace infernix::models::common::frontend
