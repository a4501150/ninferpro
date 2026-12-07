#include "models/glm5_next/frontend/prompt_layout.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace infernix::models::glm5_next::frontend {
namespace {

// GLM frames a turn with a role marker only; a turn runs to the next marker.
struct RoleMarker {
    std::string_view text;
    ChatRole role;
};
constexpr std::array kRoleMarkers{
    RoleMarker{"<|system|>", ChatRole::System},
    RoleMarker{"<|user|>", ChatRole::User},
    RoleMarker{"<|assistant|>", ChatRole::Assistant},
    RoleMarker{"<|observation|>", ChatRole::Tool},
};
constexpr std::string_view kThinkOpen = "<think>";

// The template's media wrappers; the processor expands the middle token.
struct MediaWrapper {
    std::string_view open, token, close;
};

constexpr MediaWrapper kImageWrapper{"<|begin_of_image|>", "<|image|>", "<|end_of_image|>"};
constexpr MediaWrapper kVideoWrapper{"<|begin_of_video|>", "<|video|>", "<|end_of_video|>"};

using common::frontend::find_template_marker;
using common::frontend::template_bytes;

// Advances each role marker only once its cached position is passed so the scan stays linear.
class RoleScanner {
public:
    explicit RoleScanner(const text::TemplateOutput& output) : output_(output) {
        for (std::size_t i = 0; i < kRoleMarkers.size(); ++i) {
            next_[i] = find_template_marker(output_, kRoleMarkers[i].text, 0);
        }
    }

    std::optional<std::pair<std::size_t, const RoleMarker*>> next_at_or_after(std::size_t begin) {
        std::optional<std::pair<std::size_t, const RoleMarker*>> result;
        for (std::size_t i = 0; i < kRoleMarkers.size(); ++i) {
            if (next_[i] != std::string::npos && next_[i] < begin) {
                next_[i] = find_template_marker(output_, kRoleMarkers[i].text, begin);
            }
            if (next_[i] != std::string::npos && (!result || next_[i] < result->first)) {
                result = {next_[i], &kRoleMarkers[i]};
            }
        }
        return result;
    }

private:
    const text::TemplateOutput& output_;
    std::array<std::size_t, kRoleMarkers.size()> next_{};
};

} // namespace

PromptLayout inspect_prompt_layout(const text::TemplateOutput& output,
                                   std::span<const Modality> media) {
    PromptLayout result;
    const std::string_view source = output.text;
    RoleScanner scanner(output);
    for (auto role = scanner.next_at_or_after(0); role;) {
        const auto [pos, marker] = *role;
        const auto content_begin = pos + marker->text.size();
        const auto next          = scanner.next_at_or_after(content_begin);
        const bool closed        = next.has_value();
        const auto end           = closed ? next->first : source.size();
        result.messages.push_back({marker->role, pos, content_begin, end, end, closed});
        if (marker->role == ChatRole::Assistant) {
            result.execution_boundaries.push_back(content_begin);
            const auto body = source.substr(content_begin, end - content_begin);
            const bool opens =
                body.starts_with(kThinkOpen) &&
                template_bytes(output, content_begin, content_begin + kThinkOpen.size());
            auto close = std::string::npos;
            if (opens) {
                result.execution_boundaries.push_back(content_begin + kThinkOpen.size());
                close = find_template_marker(output, kCanonicalReasoningCloseSerialization,
                                             content_begin + kThinkOpen.size(), end);
                if (close != std::string::npos && close < end) {
                    result.execution_boundaries.push_back(
                        close + kCanonicalReasoningCloseSerialization.size());
                }
            }
            // Only the final assistant prefix controls the initial output channel.
            if (!closed) result.starts_in_reasoning = opens && close == std::string::npos;
        }
        role = next;
    }

    // Each media input contributes one complete wrapper in input order. The next token of each
    // kind is searched again only once it is consumed, so the scan stays linear in the prompt.
    std::size_t image = find_template_marker(output, kImageWrapper.token, 0);
    std::size_t video = find_template_marker(output, kVideoWrapper.token, 0);
    for (;;) {
        const auto at = std::min(image, video);
        if (at == std::string::npos) break;
        const auto modality         = at == image ? Modality::Image : Modality::Video;
        const MediaWrapper& wrapper = modality == Modality::Image ? kImageWrapper : kVideoWrapper;
        const auto end              = at + wrapper.token.size();
        if (at < wrapper.open.size() ||
            source.substr(at - wrapper.open.size(), wrapper.open.size()) != wrapper.open ||
            source.substr(end, wrapper.close.size()) != wrapper.close ||
            !template_bytes(output, at - wrapper.open.size(), end + wrapper.close.size())) {
            throw std::invalid_argument("chat template media token requires its complete wrapper");
        }
        const auto index = result.media_placeholders.size();
        if (index >= media.size() || media[index] != modality) {
            throw std::invalid_argument(
                "chat template media placeholders must match input count, type and order");
        }
        result.media_placeholders.push_back({{at, end}, modality, index});
        (modality == Modality::Image ? image : video) =
            find_template_marker(output, wrapper.token, end);
    }
    if (result.media_placeholders.size() != media.size()) {
        throw std::invalid_argument("chat template omitted an input media placeholder");
    }
    return result;
}

} // namespace infernix::models::glm5_next::frontend
