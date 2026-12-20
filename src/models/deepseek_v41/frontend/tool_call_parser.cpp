#include "models/deepseek_v41/frontend/tool_call_parser.h"

#include <algorithm>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41::frontend {
namespace {

using Contract       = common::frontend::ToolCallOutputContract;
using FallbackReason = ToolCallParseFallbackReason;
using common::frontend::ConstrainedParseStatus;
using common::frontend::find_parameter_contract;
using common::frontend::find_tool_contract;
using common::frontend::FreeRegionParseResult;
using common::frontend::normalize_constrained_tool_call;
using common::frontend::RawParameter;
using common::frontend::RawToolCall;
using common::frontend::skip_format_whitespace;
using common::frontend::starts_with_at;
using common::frontend::trim_format_whitespace;
using common::frontend::valid_function_name;

constexpr std::string_view kToolMarkers[] = {kToolOpen};

constexpr std::string_view kInvokeOpenPrefix =
    "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke name=\"";
constexpr std::string_view kInvokeClose    = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke>";

constexpr std::string_view kParameterOpenPrefix =
    "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter name=\"";
constexpr std::string_view kParameterClose =
    "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter>";

// Free output's DSML block. Format whitespace may separate the pieces; parameter values run to
// their first close tag, matching the reference parser.
class DeepSeekToolRegionParser {
public:
    DeepSeekToolRegionParser(std::string_view text, std::size_t max_name_length,
                             const Contract& contract, bool tolerant)
        : text_(text), max_name_length_(max_name_length), contract_(contract),
          tolerant_(tolerant) {}

    [[nodiscard]] std::uint32_t duplicate_parameters_repaired() const noexcept {
        return duplicate_parameters_repaired_;
    }

    FallbackReason parse(std::vector<RawToolCall>& calls) {
        std::size_t pos = 0;
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (pos == text_.size()) {
                return calls.empty() ? FallbackReason::MalformedStructure : FallbackReason::None;
            }
            if (!starts_with_at(text_, pos, kToolOpen)) {
                if (!calls.empty()) {
                    return tolerant_ ? FallbackReason::TruncatedTail
                                     : FallbackReason::TrailingContent;
                }
                return FallbackReason::MalformedStructure;
            }
            pos += kToolOpen.size();
            const FallbackReason failure = parse_block(pos, calls);
            if (failure != FallbackReason::None) { return failure; }
        }
    }

private:
    FallbackReason parse_block(std::size_t& pos, std::vector<RawToolCall>& calls) {
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (starts_with_at(text_, pos, kToolClose)) {
                pos += kToolClose.size();
                return FallbackReason::None;
            }
            if (pos == text_.size()) {
                return tolerant_ ? FallbackReason::TruncatedTail
                                 : FallbackReason::MalformedStructure;
            }
            RawToolCall call;
            const FallbackReason failure = parse_invoke(pos, call);
            if (failure != FallbackReason::None) { return failure; }
            calls.push_back(std::move(call));
        }
    }

    FallbackReason parse_invoke(std::size_t& pos, RawToolCall& call) {
        if (!starts_with_at(text_, pos, kInvokeOpenPrefix)) {
            return FallbackReason::MalformedStructure;
        }
        pos += kInvokeOpenPrefix.size();
        const std::size_t name_end = text_.find('"', pos);
        if (name_end == std::string_view::npos) {
            return tolerant_ ? FallbackReason::TruncatedTail : FallbackReason::MalformedStructure;
        }
        call.name = trim_format_whitespace(text_.substr(pos, name_end - pos));
        if (!valid_function_name(call.name, max_name_length_)) {
            return FallbackReason::InvalidToolName;
        }
        if (find_tool_contract(contract_, call.name) == nullptr) {
            if (!tolerant_ && !contract_.open_names) { return FallbackReason::UndeclaredTool; }
            if (!contract_.open_names) { call.repaired = true; }
        }
        pos = name_end + 1;
        skip_format_whitespace(text_, pos);
        if (!starts_with_at(text_, pos, ">")) {
            return tolerant_ ? FallbackReason::TruncatedTail : FallbackReason::MalformedStructure;
        }
        ++pos;
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (starts_with_at(text_, pos, kInvokeClose)) {
                pos += kInvokeClose.size();
                return FallbackReason::None;
            }
            if (pos == text_.size()) {
                return tolerant_ ? FallbackReason::TruncatedTail
                                 : FallbackReason::MalformedStructure;
            }
            const FallbackReason failure = parse_parameter(pos, call);
            if (failure != FallbackReason::None) { return failure; }
        }
    }

    FallbackReason parse_parameter(std::size_t& pos, RawToolCall& call) {
        if (!starts_with_at(text_, pos, kParameterOpenPrefix)) {
            return FallbackReason::MalformedStructure;
        }
        pos += kParameterOpenPrefix.size();
        const std::size_t name_end = text_.find('"', pos);
        if (name_end == std::string_view::npos) {
            return tolerant_ ? FallbackReason::TruncatedTail : FallbackReason::MalformedStructure;
        }
        const std::string_view name = text_.substr(pos, name_end - pos);
        if (name.empty() || name.find_first_of("<>\r\n") != std::string_view::npos) {
            return FallbackReason::MalformedStructure;
        }
        pos = name_end + 1;
        skip_format_whitespace(text_, pos);
        if (starts_with_at(text_, pos, "string=\"")) {
            pos += 8;
            const std::size_t value_end = text_.find('"', pos);
            if (value_end == std::string_view::npos) {
                return tolerant_ ? FallbackReason::TruncatedTail
                                 : FallbackReason::MalformedStructure;
            }
            const std::string_view flag = text_.substr(pos, value_end - pos);
            if (flag != "true" && flag != "false") {
                return FallbackReason::MalformedStructure;
            }
            pos = value_end + 1;
            skip_format_whitespace(text_, pos);
        }
        if (!starts_with_at(text_, pos, ">")) {
            return tolerant_ ? FallbackReason::TruncatedTail : FallbackReason::MalformedStructure;
        }
        ++pos;
        const std::size_t value_end = text_.find(kParameterClose, pos);
        if (value_end == std::string_view::npos) {
            if (!tolerant_) { return FallbackReason::MalformedStructure; }
            record(call, name, text_.substr(pos));
            pos = text_.size();
            return FallbackReason::TruncatedTail;
        }
        record(call, name, text_.substr(pos, value_end - pos));
        pos = value_end + kParameterClose.size();
        return FallbackReason::None;
    }

    void record(RawToolCall& call, std::string_view name, std::string_view value) {
        const auto existing =
            std::find_if(call.parameters.begin(), call.parameters.end(),
                         [&](const RawParameter& candidate) { return candidate.name == name; });
        if (existing != call.parameters.end()) {
            existing->value = value;
            ++duplicate_parameters_repaired_;
        } else {
            call.parameters.push_back(RawParameter{.name = name, .value = value});
        }
    }

    std::string_view text_;
    std::size_t max_name_length_;
    const Contract& contract_;
    std::uint32_t duplicate_parameters_repaired_ = 0;
    bool tolerant_                               = false;
};

class ConstrainedToolRegionParser {
public:
    ConstrainedToolRegionParser(std::string_view input, const Contract& contract)
        : input_(input), contract_(contract) {}

    ConstrainedParseStatus parse(std::vector<GeneratedToolCall>& calls,
                                 ToolCallParseDiagnostics& diagnostics) {
        if (!take(kToolOpen)) return status_;
        for (;;) {
            skip_format_whitespace(input_, position_);
            if (input_.substr(position_).starts_with(kToolClose)) {
                position_ += kToolClose.size();
                return ConstrainedParseStatus::Complete;
            }
            if (kToolClose.starts_with(input_.substr(position_))) {
                return ConstrainedParseStatus::Incomplete;
            }
            RawToolCall raw;
            if (!take(kInvokeOpenPrefix)) return status_;
            const auto name_end = input_.find('"', position_);
            if (name_end == std::string_view::npos) return ConstrainedParseStatus::Incomplete;
            raw.name = trim_format_whitespace(input_.substr(position_, name_end - position_));
            const auto* tool = find_tool_contract(contract_, raw.name);
            if (!tool) return ConstrainedParseStatus::Invalid;
            position_ = name_end + 1;
            skip_format_whitespace(input_, position_);
            if (!take(">")) return status_;
            for (;;) {
                skip_format_whitespace(input_, position_);
                if (input_.substr(position_).starts_with(kInvokeClose)) {
                    position_ += kInvokeClose.size();
                    break;
                }
                if (kInvokeClose.starts_with(input_.substr(position_))) {
                    return ConstrainedParseStatus::Incomplete;
                }
                if (!take(kParameterOpenPrefix)) return status_;
                const auto pname_end = input_.find('"', position_);
                if (pname_end == std::string_view::npos) return ConstrainedParseStatus::Incomplete;
                const auto name =
                    input_.substr(position_, pname_end - position_);
                if (name.empty() || name.find_first_of("<>\r\n") != std::string_view::npos) {
                    return ConstrainedParseStatus::Invalid;
                }
                position_ = pname_end + 1;
                skip_format_whitespace(input_, position_);
                constexpr std::string_view kStringAttribute = "string=\"";
                const auto remaining = input_.substr(position_);
                if (remaining.starts_with(kStringAttribute)) {
                    position_ += kStringAttribute.size();
                    const auto flag_end = input_.find('"', position_);
                    if (flag_end == std::string_view::npos)
                        return ConstrainedParseStatus::Incomplete;
                    const auto flag = input_.substr(position_, flag_end - position_);
                    if (flag != "true" && flag != "false") {
                        return ConstrainedParseStatus::Invalid;
                    }
                    position_ = flag_end + 1;
                    skip_format_whitespace(input_, position_);
                } else if (kStringAttribute.starts_with(remaining)) {
                    return ConstrainedParseStatus::Incomplete;
                }
                if (!take(">")) return status_;
                const auto value_end = input_.find(kParameterClose, position_);
                if (value_end == std::string_view::npos) {
                    return ConstrainedParseStatus::Incomplete;
                }
                const auto value = input_.substr(position_, value_end - position_);
                position_ = value_end;
                if (!take(kParameterClose)) return status_;
                raw.parameters.push_back(RawParameter{.name = name, .value = value});
            }
            if (!contract_.parallel && !calls.empty()) return ConstrainedParseStatus::Invalid;
            auto normalized = normalize_constrained_tool_call(raw, *tool, diagnostics);
            if (!normalized) return ConstrainedParseStatus::Invalid;
            calls.push_back(std::move(*normalized));
        }
    }

private:
    bool take(std::string_view literal) {
        const auto remaining = input_.substr(position_);
        if (remaining.starts_with(literal)) {
            position_ += literal.size();
            return true;
        }
        status_ = literal.starts_with(remaining) ? ConstrainedParseStatus::Incomplete
                                                 : ConstrainedParseStatus::Invalid;
        return false;
    }

    std::string_view input_;
    const Contract& contract_;
    std::size_t position_          = 0;
    ConstrainedParseStatus status_ = ConstrainedParseStatus::Incomplete;
};

FreeRegionParseResult parse_free_region(std::string_view text, std::size_t max_tool_name_length,
                                        const Contract& contract, bool tolerant,
                                        std::vector<RawToolCall>& calls) {
    DeepSeekToolRegionParser parser(text, max_tool_name_length, contract, tolerant);
    const FallbackReason reason = parser.parse(calls);
    return {.reason = reason, .duplicate_parameters_repaired = parser.duplicate_parameters_repaired()};
}

ConstrainedParseStatus parse_constrained_region(std::string_view input, const Contract& contract,
                                                std::vector<GeneratedToolCall>& calls,
                                                ToolCallParseDiagnostics& diagnostics) {
    return ConstrainedToolRegionParser(input, contract).parse(calls, diagnostics);
}

} // namespace

const common::frontend::ToolCallSyntax& tool_call_syntax() noexcept {
    static constexpr common::frontend::ToolCallSyntax kSyntax{
        .canonical_open           = kToolOpen,
        .free_open_markers        = kToolMarkers,
        .strip_framing_newlines   = true,
        .parse_free_region        = &parse_free_region,
        .parse_constrained_region = &parse_constrained_region,
    };
    return kSyntax;
}

} // namespace infernix::models::deepseek_v41::frontend
