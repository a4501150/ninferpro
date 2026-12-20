#pragma once

#include "models/common/frontend/tool_call_decoder.h"

namespace infernix::models::deepseek_v41::frontend {

// DeepSeek-V4.1 DSML tool-call framing. The marker token characters below use the fullwidth
// vertical bar U+FF5C around "DSML".
inline constexpr std::string_view kToolOpen =
    "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>";
inline constexpr std::string_view kToolClose =
    "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>";

using common::frontend::MarkdownCodeTracker;
using common::frontend::ParsedToolCallOutput;

[[nodiscard]] const common::frontend::ToolCallSyntax& tool_call_syntax() noexcept;

[[nodiscard]] inline ParsedToolCallOutput
parse_deepseek_tool_call_output(const std::string& text, std::size_t max_tool_name_length,
                                const common::frontend::ToolCallOutputContract& contract,
                                bool tolerant = false, MarkdownCodeTracker code = {}) {
    return common::frontend::parse_tool_call_output(text, max_tool_name_length, contract,
                                                    tool_call_syntax(), tolerant, std::move(code));
}

[[nodiscard]] inline bool contains_unquoted_tool_marker(std::string_view text) {
    return common::frontend::contains_unquoted_tool_marker(text, tool_call_syntax());
}

class ToolCallOutputDecoder : public common::frontend::ToolCallOutputDecoder {
public:
    ToolCallOutputDecoder(std::shared_ptr<const common::frontend::ToolCallOutputContract> contract,
                          std::size_t max_tool_name_length, bool tolerant = false)
        : common::frontend::ToolCallOutputDecoder(std::move(contract), tool_call_syntax(),
                                                  max_tool_name_length, tolerant) {}
};

} // namespace infernix::models::deepseek_v41::frontend
