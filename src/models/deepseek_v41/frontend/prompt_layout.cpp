#include "models/deepseek_v41/frontend/prompt_layout.h"

#include <array>
#include <optional>
#include <stdexcept>
#include <utility>

namespace infernix::models::deepseek_v41::frontend {
namespace {

using common::frontend::find_template_marker;
using common::frontend::PromptLayout;
using common::frontend::template_bytes;

struct RoleMarker {
    std::string_view text;
    ChatRole role;
};

constexpr std::array kRoleMarkers{
    RoleMarker{"<\xEF\xBD\x9C" "System" "\xEF\xBD\x9C" ">", ChatRole::System},
    RoleMarker{"<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C" ">", ChatRole::User},
    RoleMarker{"<\xEF\xBD\x9C" "Assistant" "\xEF\xBD\x9C" ">", ChatRole::Assistant},
};
constexpr std::string_view kThinkOpen = "\x3cthink\x3e";
constexpr std::string_view kThinkClose = "\x3c/think\x3e";
constexpr std::string_view kTurnEnd =
    "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence" "\xEF\xBD\x9C" ">";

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
                                   std::span<const common::frontend::Modality> media) {
    if (!media.empty()) {
        throw std::invalid_argument("DeepSeek-V4.1 text serving does not accept media input");
    }
    PromptLayout result;
    const std::string_view source = output.text;
    RoleScanner scanner(output);
    for (auto role = scanner.next_at_or_after(0); role;) {
        const auto [pos, marker] = *role;
        const auto content_begin = pos + marker->text.size();
        const auto next          = scanner.next_at_or_after(content_begin);
        bool closed              = next.has_value();
        auto content_end         = closed ? next->first : source.size();
        auto end                 = content_end;
        if (marker->role == ChatRole::Assistant) {
            result.execution_boundaries.push_back(content_begin);
            const auto body = source.substr(content_begin, content_end - content_begin);
            const bool opens =
                body.starts_with(kThinkOpen) &&
                template_bytes(output, content_begin, content_begin + kThinkOpen.size());
            auto close = std::string::npos;
            if (opens) {
                result.execution_boundaries.push_back(content_begin + kThinkOpen.size());
                close = find_template_marker(output, kThinkClose,
                                             content_begin + kThinkOpen.size(), content_end);
                if (close != std::string::npos && close < content_end) {
                    result.execution_boundaries.push_back(close + kThinkClose.size());
                }
            }
            if (!closed) result.starts_in_reasoning = opens && close == std::string::npos;
            const auto turn_end = find_template_marker(output, kTurnEnd, content_begin);
            if (turn_end != std::string::npos && turn_end < content_end) {
                content_end = turn_end;
                end         = turn_end + kTurnEnd.size();
                closed      = true;
            }
        }
        result.messages.push_back(
            {marker->role, pos, content_begin, content_end, end, closed});
        role = next;
    }
    return result;
}

} // namespace infernix::models::deepseek_v41::frontend
