#include "models/common/frontend/chat_template.h"

#include "text/json_input.h"
#include "text/unicode.h"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <stdexcept>

namespace infernix::models::common::frontend {
namespace {

using Json = nlohmann::ordered_json;

std::string_view role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
        return "system";
    case ChatRole::Developer:
        return "developer";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("invalid chat role");
}

bool instruction(ChatRole role) { return role == ChatRole::System || role == ChatRole::Developer; }

struct ContentSource {
    std::uint32_t tag = 0;
    std::vector<std::size_t> part_ends;
    std::vector<std::uint32_t> part_tags;
    std::vector<std::optional<std::size_t>> part_media;
    std::uint32_t reasoning_tag = 0;
};

constexpr std::array<std::string_view, 6> kThinkingEfforts = {"minimal", "low",   "medium",
                                                             "high",    "xhigh", "max"};

std::string_view accepted_effort(std::string_view requested, std::uint8_t accepted) {
    const auto found = std::find(kThinkingEfforts.begin(), kThinkingEfforts.end(), requested);
    if (found == kThinkingEfforts.end() || accepted == 0) return requested;
    const auto index = static_cast<std::size_t>(found - kThinkingEfforts.begin());
    const auto has   = [&](std::size_t i) { return ((accepted >> i) & 1U) != 0; };
    if (has(index)) return requested;
    for (std::size_t distance = 1; distance < kThinkingEfforts.size(); ++distance) {
        if (index + distance < kThinkingEfforts.size() && has(index + distance))
            return kThinkingEfforts[index + distance];
        if (index >= distance && has(index - distance)) return kThinkingEfforts[index - distance];
    }
    return requested;
}

std::uint8_t probe_accepted_efforts(const text::JinjaTemplate& compiled,
                                    const Json& special_tokens) {
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens.items()) control_variables.push_back(item.key());
    const text::TemplateRenderOptions execution{.control_variables = control_variables};
    const Json messages = Json::array({Json{{"role", "user"}, {"content", "probe"}}});
    const auto renders  = [&](std::optional<std::string_view> effort) {
        Json context               = Json::object();
        context["enable_thinking"] = true;
        if (effort) context["reasoning_effort"] = *effort;
        context["continue_final_message"] = false;
        context["messages"]               = messages;
        context["add_generation_prompt"]  = true;
        context.update(special_tokens);
        try {
            (void)compiled.render(context, execution);
            return true;
        } catch (const std::exception&) {
            return false;
        }
    };
    constexpr std::uint8_t kAll = (1U << kThinkingEfforts.size()) - 1U;
    if (!renders(std::nullopt)) return kAll;
    std::uint8_t accepted = 0;
    for (std::size_t i = 0; i < kThinkingEfforts.size(); ++i) {
        if (renders(kThinkingEfforts[i])) accepted |= static_cast<std::uint8_t>(1U << i);
    }
    return accepted;
}

void merge_option(Json& context, std::string_view key, const Json& value) {
    const std::string name(key);
    if (context.contains(name) && !context[name].is_null() && context[name] != value) {
        throw std::invalid_argument("conflicting chat template parameter: " + name);
    }
    context[name] = value;
}

Json template_parameters(const ChatRenderOptions& options, const Json& special_tokens,
                         std::uint8_t accepted_efforts) {
    Json context = options.chat_template_kwargs_json.empty()
                       ? Json::object()
                       : Json::parse(options.chat_template_kwargs_json);
    if (!context.is_object()) throw std::invalid_argument("chat_template_kwargs must be an object");
    for (const auto& item : context.items()) {
        const auto& key = item.key();
        if (key == "messages" || key == "tools" || key == "add_generation_prompt" ||
            key == "continue_final_message" || key == "bos_token" || key == "eos_token" ||
            key == "pad_token" || key == "unk_token" || key == "sep_token" || key == "cls_token" ||
            key == "mask_token" || key == "additional_special_tokens" ||
            special_tokens.contains(key)) {
            throw std::invalid_argument("chat_template_kwargs cannot override " + key);
        }
    }
    for (const char* name :
         {"enable_thinking", "preserve_thinking", "reasoning_effort", "add_vision_id"}) {
        if (context.contains(name) && context[name].is_null()) context.erase(name);
    }
    if (options.enable_thinking) merge_option(context, "enable_thinking", *options.enable_thinking);
    if (options.preserve_thinking)
        merge_option(context, "preserve_thinking", *options.preserve_thinking);
    if (options.reasoning_effort) {
        const auto name = reasoning_effort_name(*options.reasoning_effort);
        if (name.empty()) throw std::invalid_argument("invalid reasoning effort");
        merge_option(context, "reasoning_effort", name);
    }
    if (options.add_vision_id) merge_option(context, "add_vision_id", true);
    for (const char* name : {"enable_thinking", "preserve_thinking", "add_vision_id"}) {
        if (context.contains(name) && !context[name].is_boolean()) {
            throw std::invalid_argument(std::string(name) + " must be a boolean");
        }
    }
    if (context.contains("reasoning_effort")) {
        const auto& effort = context["reasoning_effort"];
        if (!effort.is_string() ||
            (effort != "none" && effort != "minimal" && effort != "low" && effort != "medium" &&
             effort != "high" && effort != "xhigh" && effort != "max")) {
            throw std::invalid_argument("invalid reasoning_effort template parameter");
        }
        const bool thinking = effort != "none";
        if (context.contains("enable_thinking") && context["enable_thinking"] != thinking) {
            throw std::invalid_argument("reasoning_effort conflicts with enable_thinking");
        }
        if (!thinking) {
            context["enable_thinking"] = false;
            context.erase("reasoning_effort");
        } else {
            const std::string requested = effort.get<std::string>();
            context["reasoning_effort"] = accepted_effort(requested, accepted_efforts);
        }
    }
    context.update(special_tokens);
    return context;
}

std::optional<std::size_t> containing_message(const PromptLayout& layout, text::ByteSpan region) {
    if (layout.messages.empty()) return std::nullopt;
    const auto it = std::upper_bound(
        layout.messages.begin(), layout.messages.end(), region.begin,
        [](std::size_t pos, const MessageLayout& msg) { return pos < msg.content_begin; });
    if (it == layout.messages.begin()) return std::nullopt;
    const std::size_t idx = static_cast<std::size_t>(std::prev(it) - layout.messages.begin());
    const auto& message   = layout.messages[idx];
    if (region.begin >= message.content_begin && region.end <= message.content_end) return idx;
    return std::nullopt;
}

bool same_prefix(const text::TemplateOutput& lhs, const text::TemplateOutput& rhs,
                 std::size_t size) {
    if (lhs.text.size() < size || rhs.text.size() < size ||
        std::string_view(lhs.text).substr(0, size) != std::string_view(rhs.text).substr(0, size))
        return false;
    for (std::size_t i = 0;; ++i) {
        const bool left  = i < lhs.literal_spans.size() && lhs.literal_spans[i].begin < size;
        const bool right = i < rhs.literal_spans.size() && rhs.literal_spans[i].begin < size;
        if (!left || !right) return left == right;
        const auto a = lhs.literal_spans[i];
        const auto b = rhs.literal_spans[i];
        if (a.begin != b.begin || std::min(a.end, size) != std::min(b.end, size)) return false;
    }
}

bool real_user(const ChatMessage& message) {
    if (message.role != ChatRole::User) return false;
    if (message.has_media()) return true;
    std::string content;
    for (const auto& part : message.parts) content += part.text;
    const auto bytes = text::unicode_internal::trim_utf8(
        content, true, true, text::unicode_internal::is_whitespace, "message content");
    const auto body = std::string_view(content).substr(bytes.begin, bytes.end - bytes.begin);
    return !(body.starts_with("<tool_response>") && body.ends_with("</tool_response>"));
}

} // namespace

bool template_bytes(const text::TemplateOutput& output, std::size_t begin,
                    std::size_t end) noexcept {
    return !text::overlaps(output.literal_spans, begin, end);
}

std::size_t find_template_marker(const text::TemplateOutput& output, std::string_view marker,
                                 std::size_t begin, std::size_t end) noexcept {
    const std::size_t limit = std::min(end, output.text.size());
    if (begin >= limit || marker.size() > limit - begin) return std::string::npos;
    const std::string_view window(output.text.data(), limit);
    for (auto pos = window.find(marker, begin); pos != std::string_view::npos;
         pos      = window.find(marker, pos + marker.size())) {
        if (template_bytes(output, pos, pos + marker.size())) return pos;
    }
    return std::string::npos;
}

std::optional<text::ByteSpan> unique_output_region(const text::TemplateOutput& output,
                                                   std::uint32_t tag) {
    std::optional<text::ByteSpan> result;
    for (const auto& region : output.regions) {
        if (region.tag != tag) continue;
        if (result) return std::nullopt;
        result = text::ByteSpan{region.begin, region.end};
    }
    return result;
}

std::optional<std::size_t> source_boundary(const text::TemplateOutput& output, std::uint32_t tag,
                                           std::size_t offset) {
    std::optional<std::size_t> result;
    for (const auto& region : output.regions) {
        if (region.tag != tag || !region.source_offset) continue;
        const auto begin = *region.source_offset;
        if (offset < begin || offset - begin > region.end - region.begin) continue;
        const auto mapped = region.begin + offset - begin;
        if (result && *result != mapped) return std::nullopt;
        result = mapped;
    }
    for (const auto& mapping : output.boundary_mappings) {
        if (mapping.tag != tag || offset < mapping.source_begin || offset > mapping.source_end)
            continue;
        if (result && *result != mapping.offset) return std::nullopt;
        result = mapping.offset;
    }
    return result;
}

bool ChatMessage::has_media() const noexcept {
    return std::any_of(parts.begin(), parts.end(),
                       [](const ChatPart& part) { return part.kind != ChatPartKind::Text; });
}

ChatTemplate ChatTemplate::resolve(std::string_view source, ChatTemplateDialect dialect,
                                   std::string source_name, Json special_tokens) {
    if (dialect.inspect_layout == nullptr) {
        throw std::invalid_argument("chat template dialect requires a layout inspector");
    }
    ChatTemplate result(text::JinjaTemplate(std::string(source), std::move(source_name)),
                        std::move(special_tokens), dialect);
    result.accepted_efforts_ = probe_accepted_efforts(result.compiled_, result.special_tokens_);
    return result;
}

RenderedChat ChatTemplate::render(const std::vector<ChatMessage>& messages,
                                  ChatRenderOptions options,
                                  const PreparationControl& control) const {
    if (messages.empty()) throw std::invalid_argument("chat requires at least one message");
    check_preparation_control(control, "chat template");
    const bool continuation =
        options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    Json context = template_parameters(options, special_tokens_, accepted_efforts_);
    if (continuation) {
        const auto& final = messages.back();
        if (final.role != ChatRole::Assistant || final.has_media() ||
            context.value("enable_thinking", false)) {
            throw std::invalid_argument("assistant continuation requires a final assistant message "
                                        "without media and with thinking disabled");
        }
    }
    context["continue_final_message"] = continuation;
    context["messages"]               = Json::array();
    context["add_generation_prompt"]  = !continuation && options.add_generation_prompt;
    std::vector<text::TemplateInputRegion> regions;
    std::uint32_t next_tag = 1;
    const auto tag         = [&](std::string pointer) {
        const auto id = next_tag++;
        regions.push_back({std::move(pointer), id});
        return id;
    };
    std::vector<ContentSource> sources(messages.size());
    std::vector<Modality> media;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const auto& message = messages[i];
        if (instruction(message.role) &&
            (message.has_media() || !message.reasoning_content.empty() ||
             !message.tool_calls.empty() || !message.tool_call_id.empty())) {
            throw std::invalid_argument("system and developer messages may contain only text");
        }
        Json value{{"role", role_name(message.role)}};
        const auto pointer = "/messages/" + std::to_string(i);
        auto& origin       = sources[i];
        if (!message.has_media()) {
            std::string content;
            for (const auto& part : message.parts) {
                content += part.text;
                origin.part_ends.push_back(content.size());
            }
            value["content"] = std::move(content);
            origin.tag       = tag(pointer + "/content");
        } else {
            value["content"] = Json::array();
            for (std::size_t j = 0; j < message.parts.size(); ++j) {
                const auto& part = message.parts[j];
                const auto item  = pointer + "/content/" + std::to_string(j);
                if (part.kind == ChatPartKind::Text) {
                    value["content"].push_back({{"type", "text"}, {"text", part.text}});
                    origin.part_tags.push_back(tag(item + "/text"));
                    origin.part_media.push_back(std::nullopt);
                } else {
                    const bool image = part.kind == ChatPartKind::Image;
                    value["content"].push_back({{"type", image ? "image" : "video"}});
                    origin.part_media.push_back(media.size());
                    media.push_back(image ? Modality::Image : Modality::Video);
                    origin.part_tags.push_back(0);
                }
            }
        }
        if (!message.reasoning_content.empty()) {
            value["reasoning_content"] = message.reasoning_content;
            origin.reasoning_tag       = tag(pointer + "/reasoning_content");
        }
        if (!message.tool_calls.empty()) {
            value["tool_calls"] = Json::array();
            for (const auto& call : message.tool_calls) {
                value["tool_calls"].push_back(
                    {{"id", call.id},
                     {"type", "function"},
                     {"function",
                      {{"name", call.name},
                       {"arguments",
                        (call.arguments_json.empty() ? Json::object()
                                                     : text::parse_json_numbers(
                                                           call.arguments_json)
                                                           .value)}}}});
            }
        }
        if (!message.tool_call_id.empty()) value["tool_call_id"] = message.tool_call_id;
        context["messages"].push_back(std::move(value));
    }
    std::vector<std::uint32_t> tool_tags;
    if (!options.tool_jsons.empty()) {
        context["tools"] = Json::array();
        for (std::size_t i = 0; i < options.tool_jsons.size(); ++i) {
            context["tools"].push_back(Json::parse(options.tool_jsons[i]));
            tool_tags.push_back(tag("/tools/" + std::to_string(i)));
        }
    }
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens_.items()) control_variables.push_back(item.key());
    text::TemplateRenderOptions execution{
        .checkpoint        = [&] { check_preparation_control(control, "chat template"); },
        .regions           = regions,
        .control_variables = control_variables};
    const auto prepared_context = compiled_.prepare_context(context, execution);
    auto output                 = compiled_.render(prepared_context, execution);
    auto layout                 = dialect_.inspect_layout(output, media);
    std::string continuation_content;
    if (continuation) {
        auto content = unique_output_region(output, sources.back().tag);
        if (!content && dialect_.stripped_continuation_fallback && !layout.messages.empty()) {
            std::string final_text;
            for (const auto& part : messages.back().parts) final_text += part.text;
            const auto kept = text::unicode_internal::trim_utf8(
                final_text, true, true, text::unicode_internal::is_whitespace,
                "assistant continuation");
            const std::string_view stripped(final_text.data() + kept.begin, kept.end - kept.begin);
            const auto at = stripped.empty() ? std::string::npos : output.text.rfind(stripped);
            if (at != std::string::npos) content = text::ByteSpan{at, at + stripped.size()};
        }
        if (!content || layout.messages.empty())
            throw std::invalid_argument(
                "chat template does not expose the final assistant content for continuation");
        const auto& final = layout.messages.back();
        if (final.role != ChatRole::Assistant || content->begin < final.content_begin ||
            content->end > final.content_end) {
            throw std::invalid_argument(
                "chat template cannot continue the final assistant content unambiguously");
        }
        continuation_content = output.text.substr(content->begin, content->end - content->begin);
        output.text.resize(content->end);
        std::erase_if(output.regions,
                      [&](const auto& region) { return region.begin > output.text.size(); });
        for (auto& region : output.regions) region.end = std::min(region.end, output.text.size());
        std::erase_if(output.literal_spans,
                      [&](auto span) { return span.begin >= output.text.size(); });
        if (!output.literal_spans.empty())
            output.literal_spans.back().end =
                std::min(output.literal_spans.back().end, output.text.size());
        layout = dialect_.inspect_layout(output, media);
    }
    RenderedChat result;
    result.continuation_content         = std::move(continuation_content);
    result.starts_in_reasoning          = layout.starts_in_reasoning;
    result.media_placeholders           = layout.media_placeholders;
    result.rewrite_execution_boundaries = layout.execution_boundaries;
    result.message_boundaries.resize(messages.size() + 1);
    result.cache_boundaries.resize(options.cache_markers.size());

    std::map<std::size_t, std::optional<std::size_t>> prefix_cache;
    auto prefix = [&](std::size_t count) -> std::optional<std::size_t> {
        if (count > messages.size()) return std::nullopt;
        if (const auto it = prefix_cache.find(count); it != prefix_cache.end()) return it->second;
        std::optional<std::size_t> boundary;
        const auto probe = prepared_context.with_array_prefix("messages", count)
                               .with_override("add_generation_prompt", false, false);
        try {
            const auto rendered = compiled_.render(probe, execution);
            if (same_prefix(output, rendered, rendered.text.size()))
                boundary = rendered.text.size();
        } catch (const RequestError&) {
            throw;
        } catch (const std::invalid_argument&) {
        }
        prefix_cache.emplace(count, boundary);
        result.message_boundaries[count] = boundary;
        return boundary;
    };
    std::vector<std::optional<std::size_t>> message_blocks(messages.size());
    std::vector<std::optional<text::ByteSpan>> content_regions(messages.size());
    std::vector<std::size_t> block_users(layout.messages.size());
    constexpr std::uint32_t kNoSource = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> tag_to_source(next_tag, kNoSource);
    for (std::size_t i = 0; i < sources.size(); ++i) {
        const auto& origin = sources[i];
        const auto idx     = static_cast<std::uint32_t>(i);
        if (origin.tag) tag_to_source[origin.tag] = idx;
        if (origin.reasoning_tag) tag_to_source[origin.reasoning_tag] = idx;
        for (const auto part_tag : origin.part_tags) {
            if (part_tag) tag_to_source[part_tag] = idx;
        }
    }
    const auto include_extent = [](std::optional<text::ByteSpan>& extent, text::ByteSpan bytes) {
        if (!extent) {
            extent = bytes;
        } else {
            extent->begin = std::min(extent->begin, bytes.begin);
            extent->end   = std::max(extent->end, bytes.end);
        }
    };
    for (const auto& region : output.regions) {
        if (region.tag < tag_to_source.size()) {
            const auto src_idx = tag_to_source[region.tag];
            if (src_idx != kNoSource) {
                include_extent(content_regions[src_idx], {region.begin, region.end});
            }
        }
    }
    for (std::size_t i = 0; i < sources.size(); ++i) {
        for (const auto index : sources[i].part_media) {
            if (index) include_extent(content_regions[i], layout.media_placeholders[*index].bytes);
        }
        if (content_regions[i]) message_blocks[i] = containing_message(layout, *content_regions[i]);
        if (message_blocks[i]) ++block_users[*message_blocks[i]];
    }
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (!message_blocks[i]) continue;
        const auto& block = layout.messages[*message_blocks[i]];
        if (block.closed && block_users[*message_blocks[i]] == 1)
            result.message_boundaries[i + 1] = block.end;
        if (messages[i].role == ChatRole::Tool && content_regions[i]) {
            const std::string_view close = dialect_.tool_response_close;
            const auto pos               = output.text.find(close, content_regions[i]->end);
            if (pos != std::string::npos && pos + close.size() <= block.content_end) {
                const auto end = pos + close.size();
                const bool sourced =
                    text::overlaps(output.literal_spans, content_regions[i]->end, end);
                if (!sourced)
                    result.message_boundaries[i + 1] =
                        end == block.content_end && block.closed ? block.end : end;
            }
        }
    }
    if (instruction(messages.front().role) && !result.message_boundaries[1]) (void)prefix(1);

    std::optional<std::size_t> generation_begin;
    if (continuation) {
        generation_begin = layout.messages.back().begin;
    } else if (options.add_generation_prompt) {
        if (output.generation_prompt_begin) {
            generation_begin                           = *output.generation_prompt_begin;
            result.message_boundaries[messages.size()] = generation_begin;
            prefix_cache.emplace(messages.size(), generation_begin);
        } else {
            generation_begin = prefix(messages.size());
        }
    }
    if (!options.add_generation_prompt && !continuation)
        result.message_boundaries.back() = output.text.size();
    std::optional<std::size_t> first_tail_assistant;
    if (!continuation) {
        std::optional<std::size_t> query_message;
        for (std::size_t i = messages.size(); i > 0; --i) {
            if (real_user(messages[i - 1])) {
                query_message = i - 1;
                break;
            }
            if (!query_message && messages[i - 1].role == ChatRole::Tool) query_message = i - 1;
        }
        if (query_message && message_blocks[*query_message]) {
            for (std::size_t j = *message_blocks[*query_message] + 1; j < layout.messages.size();
                 ++j) {
                if (layout.messages[j].role == ChatRole::Assistant) {
                    first_tail_assistant = j;
                    break;
                }
            }
        }
    }
    bool retain_open_turn = context.value("preserve_thinking", false);
    if (first_tail_assistant && layout.messages[*first_tail_assistant].closed) {
        const auto probe =
            prepared_context
                .with_array_appended("messages", Json{{"role", "user"}, {"content", ""}}, true)
                .with_override("add_generation_prompt", false, false);
        auto probe_options    = execution;
        probe_options.regions = {};
        try {
            const auto next_turn     = compiled_.render(probe, probe_options);
            const auto history_bytes = generation_begin.value_or(output.text.size());
            retain_open_turn         = same_prefix(next_turn, output, history_bytes);
        } catch (const RequestError&) {
            throw;
        } catch (const std::invalid_argument&) {
            retain_open_turn = false;
        }
    }
    if (generation_begin && *generation_begin > 0) {
        result.rewrite_checkpoint = RewriteCheckpointByteSpec{
            .kind            = continuation || retain_open_turn ? RewriteCheckpointKind::ResponseReplay
                                                                : RewriteCheckpointKind::TurnClosure,
            .offset          = *generation_begin,
            .recovery_offset = *generation_begin};
    }
    if (!continuation && !retain_open_turn && first_tail_assistant) {
        const auto begin = layout.messages[*first_tail_assistant].begin;
        if (begin > 0)
            result.rewrite_checkpoint =
                RewriteCheckpointByteSpec{.kind            = RewriteCheckpointKind::TurnClosure,
                                          .offset          = begin,
                                          .recovery_offset = begin};
    }
    const auto part_boundary = [&](std::size_t message,
                                   std::size_t part) -> std::optional<std::size_t> {
        const auto& origin = sources[message];
        if (part < origin.part_ends.size())
            return source_boundary(output, origin.tag, origin.part_ends[part]);
        if (part < origin.part_tags.size()) {
            if (origin.part_tags[part]) {
                if (const auto region = unique_output_region(output, origin.part_tags[part]))
                    return region->end;
            } else if (origin.part_media[part]) {
                const auto& placeholder = layout.media_placeholders[*origin.part_media[part]];
                const std::string_view close_tag = placeholder.modality == Modality::Image
                                                       ? dialect_.image_end_tag
                                                       : dialect_.video_end_tag;
                return placeholder.bytes.end + close_tag.size();
            }
        }
        return std::nullopt;
    };
    if (result.rewrite_checkpoint) {
        auto& checkpoint = *result.rewrite_checkpoint;
        for (std::size_t i = 0; i < messages.size(); ++i) {
            const auto& message = messages[i];
            if ((message.role != ChatRole::User && !instruction(message.role)) ||
                message.parts.empty() || !message_blocks[i]) {
                continue;
            }
            const auto block_index = *message_blocks[i];
            const auto& block      = layout.messages[block_index];
            if (!block.closed || block_users[block_index] != 1 || block.end != checkpoint.offset) {
                continue;
            }
            const auto content_end = part_boundary(i, message.parts.size() - 1U);
            if (content_end && *content_end > block.content_begin &&
                *content_end == block.content_end &&
                !text::overlaps(output.literal_spans, *content_end, block.end)) {
                checkpoint.recovery_offset = *content_end;
                break;
            }
        }
    }
    for (std::size_t i = 0; i < options.cache_markers.size(); ++i) {
        const auto& marker = options.cache_markers[i];
        switch (marker.location) {
        case PromptCacheMarkerLocation::MessageBoundary:
            if (marker.after_message_count < result.message_boundaries.size()) {
                auto& boundary = result.message_boundaries[marker.after_message_count];
                if (!boundary) boundary = prefix(marker.after_message_count);
                result.cache_boundaries[i] = boundary;
                const bool automatic =
                    has_shared_candidate_evidence(
                        marker.evidence, SharedCandidateEvidence::DefaultAutomatic |
                                             SharedCandidateEvidence::RequestedAutomatic) &&
                    !has_shared_candidate_evidence(marker.evidence,
                                                   SharedCandidateEvidence::ExplicitBoundary);
                if (!boundary && automatic && marker.after_message_count) {
                    const auto message = marker.after_message_count - 1U;
                    if (!messages[message].parts.empty())
                        result.cache_boundaries[i] =
                            part_boundary(message, messages[message].parts.size() - 1U);
                }
            }
            break;
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
            if (instruction(messages.front().role))
                result.cache_boundaries[i] =
                    source_boundary(output, sources.front().tag, marker.leading_instruction_bytes);
            break;
        case PromptCacheMarkerLocation::ToolBoundary:
            if (marker.after_tool_count && marker.after_tool_count <= tool_tags.size()) {
                if (const auto region =
                        unique_output_region(output, tool_tags[marker.after_tool_count - 1]))
                    result.cache_boundaries[i] = region->end;
            }
            break;
        case PromptCacheMarkerLocation::MessagePartBoundary:
            if (marker.after_message_count && marker.after_message_count <= sources.size() &&
                marker.after_message_part_count) {
                result.cache_boundaries[i] = part_boundary(marker.after_message_count - 1U,
                                                           marker.after_message_part_count - 1U);
            }
            break;
        }
    }
    result.text          = std::move(output.text);
    result.literal_spans = std::move(output.literal_spans);
    return result;
}

} // namespace infernix::models::common::frontend
