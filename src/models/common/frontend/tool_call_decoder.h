#pragma once

// Shared XML tool-call decoding, JSON/schema parameter normalization, Markdown code tracking, and
// streaming output decoder composed by each model family with its ToolCallSyntax.

#include "models/common/frontend/tool_contract.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::common::frontend {

// The deepest array / object nesting a generated argument value keeps as JSON. The server builds
// JSON trees from a call's arguments (Anthropic `input`) and serializes them recursively, so a
// degenerate value nested thousands deep could exhaust a server thread's stack.
inline constexpr int kMaxArgumentNesting = 256;

struct RawParameter {
    std::string_view name;
    std::string_view value;
};

struct RawToolCall {
    std::string_view name;
    std::vector<RawParameter> parameters;
    // Tolerant mode repaired its opener or kept an undeclared name the strict parser rejects.
    bool repaired = false;
};

struct ParsedToolCallOutput {
    bool is_tool_call_response = false;
    std::string content;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics diagnostics;
};

enum class ConstrainedParseStatus : std::uint8_t {
    Complete,
    Incomplete,
    Invalid,
};

struct FreeRegionParseResult {
    ToolCallParseFallbackReason reason          = ToolCallParseFallbackReason::None;
    std::uint32_t duplicate_parameters_repaired = 0;
};

constexpr bool is_format_whitespace(char byte) noexcept {
    return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\n';
}

constexpr bool is_ascii_digit(char byte) noexcept { return byte >= '0' && byte <= '9'; }

constexpr bool is_ascii_alphanumeric(char byte) noexcept {
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || is_ascii_digit(byte);
}

[[nodiscard]] std::string_view trim_format_whitespace(std::string_view text) noexcept;
void skip_format_whitespace(std::string_view text, std::size_t& pos) noexcept;
[[nodiscard]] bool starts_with_at(std::string_view text, std::size_t pos,
                                  std::string_view prefix) noexcept;
[[nodiscard]] bool valid_function_name(std::string_view name, std::size_t max_name_length) noexcept;

[[nodiscard]] const ToolCallOutputContract::Tool*
find_tool_contract(const ToolCallOutputContract& contract, std::string_view tool_name) noexcept;
[[nodiscard]] const ToolCallOutputContract::Parameter*
find_parameter_contract(const ToolCallOutputContract::Tool& tool,
                        std::string_view parameter_name) noexcept;

// Scans a constrained JSON argument value in `input` starting at `position` up to `terminator` at
// bracket depth 0, advancing `position` to the terminator on Complete. Throws std::length_error if
// array/object nesting exceeds kMaxArgumentNesting.
[[nodiscard]] ConstrainedParseStatus scan_constrained_json_value(std::string_view input,
                                                                 std::size_t& position,
                                                                 char terminator);

// Normalizes a completed constrained call's parameters against its declared tool contract. Returns
// std::nullopt when a JSON-encoded parameter is not valid JSON.
[[nodiscard]] std::optional<GeneratedToolCall>
normalize_constrained_tool_call(const RawToolCall& raw, const ToolCallOutputContract::Tool& tool,
                                ToolCallParseDiagnostics& diagnostics);

// The Markdown code state of answer text read so far: an open ``` or ~~~ fence, and the backticks
// of the current paragraph. A tool-call marker inside a fence or inline code is a quoted example
// and stays text, on the constrained route too (its grammar applies the same rule); a marker at a
// line's start (after its leading whitespace) is outside any code span an earlier line opened,
// whose run may never close. Only the text before a marker decides, so streamed and whole outputs
// agree.
class MarkdownCodeTracker {
public:
    void feed(std::string_view text);
    [[nodiscard]] bool in_code() const noexcept;

private:
    void end_line();

    std::string line_;            // the current, unfinished line
    char fence_          = '\0';  // the open fence's character, '\0' when none is open
    std::uint32_t ticks_ = 0;     // backticks of the current paragraph's finished lines
};

struct ToolCallSyntax {
    using FreeRegionParserFn = FreeRegionParseResult (*)(
        std::string_view text, std::size_t max_tool_name_length,
        const ToolCallOutputContract& contract, bool tolerant, std::vector<RawToolCall>& calls);
    using ConstrainedRegionParserFn = ConstrainedParseStatus (*)(
        std::string_view input, const ToolCallOutputContract& contract,
        std::vector<GeneratedToolCall>& calls, ToolCallParseDiagnostics& diagnostics);

    std::string_view canonical_open;
    std::span<const std::string_view> free_open_markers;
    bool strip_framing_newlines                         = false;
    FreeRegionParserFn parse_free_region                = nullptr;
    ConstrainedRegionParserFn parse_constrained_region  = nullptr;
};

// Whether `text` holds a tool-call marker outside Markdown code. The constraint grammar's reasoning
// section refuses such a marker inside thinking, so a thinking control message holding one would
// fail every budget-limited constrained request.
[[nodiscard]] bool contains_unquoted_tool_marker(std::string_view text,
                                                 const ToolCallSyntax& syntax);

[[nodiscard]] ParsedToolCallOutput
parse_tool_call_output(const std::string& text, std::size_t max_tool_name_length,
                       const ToolCallOutputContract& contract, const ToolCallSyntax& syntax,
                       bool tolerant = false, MarkdownCodeTracker code = {});

// Incrementally publishes bytes that are provably outside a possible terminal tool-call suffix. At
// terminal time, constrained output retains completed calls across interruptions; free output
// restores malformed regions verbatim.
class ToolCallOutputDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                          const ToolCallSyntax& syntax, std::size_t max_tool_name_length,
                          bool tolerant = false);

    [[nodiscard]] bool in_tool_region() const noexcept {
        return saw_tool_marker_ || !pending_tag_.empty();
    }
    [[nodiscard]] std::string feed(std::string_view text);
    void initialize_continuation(std::string_view prefix);
    [[nodiscard]] Terminal finish(FinishReason reason = FinishReason::StopToken);

private:
    std::shared_ptr<const ToolCallOutputContract> contract_;
    const ToolCallSyntax* syntax_ = nullptr;
    std::string trailing_whitespace_;
    std::string tool_region_;
    std::string pending_tag_;
    // The last published bytes, enough to see a quoted opener spelling followed by its markup.
    std::string published_tail_;
    // The code state of the text fed before the next byte, and of the text before the tool region.
    MarkdownCodeTracker code_;
    MarkdownCodeTracker region_code_;
    std::size_t max_tool_name_length_        = 0;
    bool tolerant_                           = false;
    bool saw_tool_marker_                    = false;
    bool finished_                           = false;
    std::size_t continuation_withheld_bytes_ = 0;
};

} // namespace infernix::models::common::frontend
