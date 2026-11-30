#pragma once

#include "models/common/frontend/tool_call_decoder.h"

namespace infernix::models::qwen_common::frontend {

// The framing markers of Qwen's XML-like tool-call format: the answer holds a call between the
// open marker and the close that follows it.
inline constexpr std::string_view kToolOpen  = "<tool_call>";
inline constexpr std::string_view kToolClose = "</tool_call>";

using common::frontend::MarkdownCodeTracker;
using common::frontend::ParsedToolCallOutput;

[[nodiscard]] const common::frontend::ToolCallSyntax& tool_call_syntax() noexcept;

[[nodiscard]] inline ParsedToolCallOutput
parse_qwen_tool_call_output(const std::string& text, std::size_t max_tool_name_length,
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

} // namespace infernix::models::qwen_common::frontend
