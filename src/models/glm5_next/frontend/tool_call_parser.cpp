#include "models/glm5_next/frontend/tool_call_parser.h"

#include <algorithm>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::glm5_next::frontend {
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
using common::frontend::scan_constrained_json_value;
using common::frontend::skip_format_whitespace;
using common::frontend::starts_with_at;
using common::frontend::trim_format_whitespace;
using common::frontend::valid_function_name;

constexpr std::string_view kToolMarkers[] = {kToolOpen};

constexpr std::string_view kKeyOpen    = "<arg_key>";
constexpr std::string_view kKeyClose   = "</arg_key>";
constexpr std::string_view kValueOpen  = "<arg_value>";
constexpr std::string_view kValueClose = "</arg_value>";

// Free output's calls. Format whitespace may separate the call's pieces; a value runs to its first
// closer, as the grammar's raw string does.
class GlmToolRegionParser {
public:
    GlmToolRegionParser(std::string_view text, std::size_t max_name_length,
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
                if (tolerant_ && !calls.empty()) { return FallbackReason::TruncatedTail; }
                return calls.empty() ? FallbackReason::MalformedStructure
                                     : FallbackReason::TrailingContent;
            }
            RawToolCall call;
            const FallbackReason terminal = finish_call(calls, call, parse_tool_call(pos, call));
            if (terminal != FallbackReason::None) { return terminal; }
        }
    }

private:
    bool consume(std::size_t& pos, std::string_view token) const {
        if (!starts_with_at(text_, pos, token)) { return false; }
        pos += token.size();
        return true;
    }

    FallbackReason finish_call(std::vector<RawToolCall>& calls, RawToolCall& call,
                               FallbackReason failure) {
        if (failure == FallbackReason::None) {
            calls.push_back(std::move(call));
            return FallbackReason::None;
        }
        if (tolerant_ && !calls.empty()) { return FallbackReason::TruncatedTail; }
        if (tolerant_ && failure == FallbackReason::TruncatedTail && calls.empty() &&
            !call.parameters.empty()) {
            calls.push_back(std::move(call));
            return FallbackReason::TruncatedTail;
        }
        return failure;
    }

    FallbackReason cut(std::size_t pos) const {
        std::size_t at = pos;
        skip_format_whitespace(text_, at);
        return tolerant_ && at == text_.size() ? FallbackReason::TruncatedTail
                                               : FallbackReason::MalformedStructure;
    }

    FallbackReason parse_tool_call(std::size_t& pos, RawToolCall& call) {
        if (!consume(pos, kToolOpen)) { return FallbackReason::MalformedStructure; }
        const std::size_t key      = text_.find(kKeyOpen, pos);
        const std::size_t close    = text_.find(kToolClose, pos);
        const std::size_t name_end = std::min(key, close);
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
        pos = name_end;
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (consume(pos, kToolClose)) { return FallbackReason::None; }
            if (pos == text_.size()) { return cut(pos); }
            const FallbackReason failure = parse_argument(pos, call);
            if (failure != FallbackReason::None) { return failure; }
        }
    }

    FallbackReason parse_argument(std::size_t& pos, RawToolCall& call) {
        if (!consume(pos, kKeyOpen)) { return FallbackReason::MalformedStructure; }
        const std::size_t key_end = text_.find(kKeyClose, pos);
        if (key_end == std::string_view::npos) { return cut(text_.size()); }
        const std::string_view name = trim_format_whitespace(text_.substr(pos, key_end - pos));
        if (name.empty() || name.find_first_of("<>\r\n") != std::string_view::npos) {
            return FallbackReason::MalformedStructure;
        }
        pos = key_end + kKeyClose.size();
        skip_format_whitespace(text_, pos);
        if (!consume(pos, kValueOpen)) { return cut(pos); }
        const std::size_t value_end = text_.find(kValueClose, pos);
        if (value_end == std::string_view::npos) {
            if (!tolerant_) { return FallbackReason::MalformedStructure; }
            record(call, name, text_.substr(pos));
            pos = text_.size();
            return FallbackReason::TruncatedTail;
        }
        record(call, name, text_.substr(pos, value_end - pos));
        pos = value_end + kValueClose.size();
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
        while (position_ < input_.size()) {
            RawToolCall raw;
            if (!take(kToolOpen)) return status_;
            const auto rest     = input_.substr(position_);
            const auto name_end = std::min(rest.find(kKeyOpen), rest.find(kToolClose));
            if (name_end == std::string_view::npos) return ConstrainedParseStatus::Incomplete;
            raw.name         = rest.substr(0, name_end);
            const auto* tool = find_tool_contract(contract_, raw.name);
            if (!tool) return ConstrainedParseStatus::Invalid;
            position_ += name_end;
            std::ptrdiff_t previous = -1;
            while (!input_.substr(position_).starts_with(kToolClose)) {
                if (kToolClose.starts_with(input_.substr(position_)))
                    return ConstrainedParseStatus::Incomplete;
                if (!take(kKeyOpen)) return status_;
                const auto name_close = input_.find(kKeyClose, position_);
                if (name_close == std::string_view::npos) return ConstrainedParseStatus::Incomplete;
                const auto name       = input_.substr(position_, name_close - position_);
                const auto* parameter = find_parameter_contract(*tool, name);
                if (name.empty() || name.find_first_of("<>\r\n") != std::string_view::npos)
                    return ConstrainedParseStatus::Invalid;
                if (tool->strict) {
                    if (!parameter) return ConstrainedParseStatus::Invalid;
                    const auto index = parameter - tool->parameters.data();
                    if (index <= previous) return ConstrainedParseStatus::Invalid;
                    previous = index;
                }
                position_ = name_close + kKeyClose.size();
                if (!take(kValueOpen)) return status_;
                const auto value_begin = position_;
                if (parameter && parameter->encoding == Contract::Encoding::Json) {
                    const auto json_status = scan_constrained_json_value(input_, position_, '<');
                    if (json_status != ConstrainedParseStatus::Complete) return json_status;
                } else {
                    const auto close = input_.find(kValueClose, position_);
                    if (close == std::string_view::npos) return ConstrainedParseStatus::Incomplete;
                    position_ = close;
                }
                const auto value = input_.substr(value_begin, position_ - value_begin);
                if (!take(kValueClose)) return status_;
                const auto existing =
                    tool->strict
                        ? raw.parameters.end()
                        : std::find_if(raw.parameters.begin(), raw.parameters.end(),
                                       [&](const auto& item) { return item.name == name; });
                if (existing == raw.parameters.end())
                    raw.parameters.push_back({name, value});
                else
                    existing->value = value;
            }
            if (!take(kToolClose)) return status_;
            if (!contract_.parallel && !calls.empty()) return ConstrainedParseStatus::Invalid;
            auto normalized = normalize_constrained_tool_call(raw, *tool, diagnostics);
            if (!normalized) return ConstrainedParseStatus::Invalid;
            calls.push_back(std::move(*normalized));
        }
        return ConstrainedParseStatus::Complete;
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
    GlmToolRegionParser parser(text, max_tool_name_length, contract, tolerant);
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
        .strip_framing_newlines   = false,
        .parse_free_region        = &parse_free_region,
        .parse_constrained_region = &parse_constrained_region,
    };
    return kSyntax;
}

} // namespace infernix::models::glm5_next::frontend
