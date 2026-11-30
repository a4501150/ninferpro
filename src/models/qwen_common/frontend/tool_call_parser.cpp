#include "models/qwen_common/frontend/tool_call_parser.h"

#include <algorithm>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::qwen_common::frontend {
namespace {

using Contract       = common::frontend::ToolCallOutputContract;
using FallbackReason = ToolCallParseFallbackReason;
using common::frontend::ConstrainedParseStatus;
using common::frontend::find_parameter_contract;
using common::frontend::find_tool_contract;
using common::frontend::FreeRegionParseResult;
using common::frontend::is_ascii_alphanumeric;
using common::frontend::is_format_whitespace;
using common::frontend::normalize_constrained_tool_call;
using common::frontend::RawParameter;
using common::frontend::RawToolCall;
using common::frontend::scan_constrained_json_value;
using common::frontend::skip_format_whitespace;
using common::frontend::starts_with_at;
using common::frontend::trim_format_whitespace;
using common::frontend::valid_function_name;

constexpr std::string_view kToolMarkers[] = {
    "<tool_call>",
    "<function_calls>",
    "<function=",
    "<function ",
    "<function>",
    "<function=\"",
    "<function='",
    "<invoke=",
    "<invoke ",
    "<invoke>",
    "<invoke=\"",
    "<invoke='",
};

std::string_view unquote(std::string_view str) {
    str = trim_format_whitespace(str);
    if (str.size() >= 2) {
        if ((str.front() == '"' && str.back() == '"') ||
            (str.front() == '\'' && str.back() == '\'')) {
            return trim_format_whitespace(str.substr(1, str.size() - 2));
        }
    }
    return str;
}

std::string_view extract_name_from_tag_header(std::string_view header) {
    header = trim_format_whitespace(header);
    if (header.starts_with('=')) { return unquote(header.substr(1)); }
    for (std::size_t i = 0; i < header.size();) {
        if (is_format_whitespace(header[i])) {
            ++i;
            continue;
        }
        const std::size_t attr_begin = i;
        while (i < header.size() && header[i] != '=' && !is_format_whitespace(header[i]) &&
               header[i] != '>') {
            ++i;
        }
        const std::string_view attr_name = header.substr(attr_begin, i - attr_begin);
        skip_format_whitespace(header, i);
        if (i < header.size() && header[i] == '=') {
            ++i;
            skip_format_whitespace(header, i);
            if (i >= header.size()) break;
            std::string_view val;
            if (header[i] == '"' || header[i] == '\'') {
                const char q              = header[i];
                const std::size_t q_start = i + 1;
                const std::size_t q_end   = header.find(q, q_start);
                if (q_end != std::string_view::npos) {
                    val = header.substr(q_start, q_end - q_start);
                    i   = q_end + 1;
                } else {
                    val = header.substr(q_start);
                    i   = header.size();
                }
            } else {
                const std::size_t val_begin = i;
                while (i < header.size() && !is_format_whitespace(header[i]) && header[i] != '/' &&
                       header[i] != '>') {
                    ++i;
                }
                val = header.substr(val_begin, i - val_begin);
            }
            if (attr_name == "name") { return val; }
        }
    }
    return unquote(header);
}

bool is_param_open_at(std::string_view text, std::size_t pos, std::size_t& tag_end) {
    std::size_t header_begin = 0;
    if (starts_with_at(text, pos, "<parameter")) {
        header_begin = pos + 10;
    } else if (starts_with_at(text, pos, "<param")) {
        header_begin = pos + 6;
    } else {
        return false;
    }
    if (header_begin >= text.size()) { return false; }
    if (text[header_begin] != '=' && text[header_begin] != ' ' && text[header_begin] != '\t' &&
        text[header_begin] != '\r' && text[header_begin] != '\n' && text[header_begin] != '>') {
        return false;
    }
    const std::size_t end = text.find('>', header_begin);
    if (end != std::string_view::npos && end != header_begin) {
        tag_end = end;
        return true;
    }
    return false;
}

class QwenToolRegionParser {
public:
    QwenToolRegionParser(std::string_view text, std::size_t max_name_length,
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
            if (starts_with_at(text_, pos, "<tool_call>")) {
                RawToolCall call;
                const FallbackReason terminal = finish_call(calls, call, parse_tool_call(pos, call));
                if (terminal != FallbackReason::None) { return terminal; }
            } else if (starts_with_at(text_, pos, "<function_calls>")) {
                pos += 16;
                bool had_calls = false;
                for (;;) {
                    skip_format_whitespace(text_, pos);
                    if (consume(pos, "</function_calls>")) { break; }
                    if (pos == text_.size()) {
                        if (tolerant_ && had_calls) { return FallbackReason::TruncatedTail; }
                        return FallbackReason::MalformedStructure;
                    }
                    RawToolCall call;
                    const FallbackReason terminal =
                        finish_call(calls, call, parse_function(pos, call));
                    if (terminal != FallbackReason::None) { return terminal; }
                    had_calls = true;
                }
                if (!had_calls) { return FallbackReason::MalformedStructure; }
            } else if (starts_with_at(text_, pos, "<function") ||
                       starts_with_at(text_, pos, "<invoke")) {
                RawToolCall call;
                const FallbackReason terminal = finish_call(calls, call, parse_function(pos, call));
                if (terminal != FallbackReason::None) { return terminal; }
            } else {
                if (tolerant_ && !calls.empty()) { return FallbackReason::TruncatedTail; }
                return calls.empty() ? FallbackReason::MalformedStructure
                                     : FallbackReason::TrailingContent;
            }
        }
    }

private:
    bool consume(std::size_t& pos, std::string_view token) const {
        if (!starts_with_at(text_, pos, token)) { return false; }
        pos += token.size();
        return true;
    }

    bool at_region_end(std::size_t pos) const {
        std::size_t at = pos;
        skip_format_whitespace(text_, at);
        return at == text_.size();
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

    FallbackReason parse_tool_call(std::size_t& pos, RawToolCall& call) {
        if (!consume(pos, "<tool_call>")) { return FallbackReason::MalformedStructure; }
        skip_format_whitespace(text_, pos);
        const FallbackReason failure = parse_function(pos, call);
        if (failure != FallbackReason::None) { return failure; }
        skip_format_whitespace(text_, pos);
        if (consume(pos, "</tool_call>")) { return FallbackReason::None; }
        return tolerant_ ? FallbackReason::TruncatedTail : FallbackReason::MalformedStructure;
    }

    FallbackReason parse_function(std::size_t& pos, RawToolCall& call) {
        std::size_t header_begin  = 0;
        std::string_view fn_close = "</function>";
        bool drifted_opener       = false;
        if (starts_with_at(text_, pos, "<function")) {
            header_begin = pos + 9;
            fn_close     = "</function>";
        } else if (starts_with_at(text_, pos, "<invoke")) {
            header_begin = pos + 7;
            fn_close     = "</invoke>";
        } else if (tolerant_) {
            std::size_t scan = pos;
            while (scan < text_.size() && text_[scan] == '<') { ++scan; }
            if (starts_with_at(text_, scan, "|im_start|>")) { scan += 11; }
            std::size_t kw_len = 0;
            if (starts_with_at(text_, scan, "function")) {
                kw_len = 8;
            } else if (starts_with_at(text_, scan, "invoke")) {
                kw_len = 6;
            } else {
                return FallbackReason::MalformedStructure;
            }
            scan += kw_len;
            if (scan >= text_.size() ||
                (text_[scan] != '=' && !is_format_whitespace(text_[scan]))) {
                return FallbackReason::MalformedStructure;
            }
            if (text_[scan] == '=') { ++scan; }
            header_begin   = scan;
            fn_close       = kw_len == 8 ? "</function>" : "</invoke>";
            call.repaired  = true;
            drifted_opener = true;
        } else {
            return FallbackReason::MalformedStructure;
        }

        std::size_t tag_end = text_.find('>', header_begin);
        bool ws_boundary    = false;
        if (tolerant_) {
            std::size_t scan = header_begin;
            while (scan < text_.size() && text_[scan] == '=') { ++scan; }
            const std::size_t ident_begin = scan;
            while (scan < text_.size() && scan - header_begin < max_name_length_) {
                const char byte = text_[scan];
                if (!is_ascii_alphanumeric(byte) && byte != '_' && byte != '-') { break; }
                ++scan;
            }
            if (scan > ident_begin && scan < text_.size() && is_format_whitespace(text_[scan]) &&
                (tag_end == std::string_view::npos || scan < tag_end)) {
                std::size_t after = scan;
                while (after < text_.size() && is_format_whitespace(text_[after])) { ++after; }
                if (after >= text_.size() || text_[after] == '<') {
                    tag_end       = scan;
                    ws_boundary   = true;
                    call.repaired = true;
                }
            }
        }
        if (tag_end == std::string_view::npos || tag_end == header_begin) {
            return FallbackReason::InvalidToolName;
        }
        const std::string_view header = text_.substr(header_begin, tag_end - header_begin);
        call.name                     = extract_name_from_tag_header(header);
        if (!valid_function_name(call.name, max_name_length_)) {
            return FallbackReason::InvalidToolName;
        }
        current_tool_ = find_tool_contract(contract_, call.name);
        if (current_tool_ == nullptr) {
            if (!tolerant_ && !contract_.open_names) { return FallbackReason::UndeclaredTool; }
            if (contract_.open_names && drifted_opener) {
                return FallbackReason::MalformedStructure;
            }
            if (!contract_.open_names) { call.repaired = true; }
        }
        pos = ws_boundary ? tag_end : tag_end + 1;

        for (;;) {
            skip_format_whitespace(text_, pos);
            if (consume(pos, fn_close)) { return FallbackReason::None; }
            if (tolerant_ && at_region_end(pos)) { return FallbackReason::TruncatedTail; }
            const FallbackReason failure = parse_parameter(pos, call);
            if (failure != FallbackReason::None) { return failure; }
        }
    }

    FallbackReason parse_parameter(std::size_t& pos, RawToolCall& call) {
        std::size_t header_begin     = 0;
        std::string_view param_close = "</parameter>";
        if (starts_with_at(text_, pos, "<parameter")) {
            header_begin = pos + 10;
            param_close  = "</parameter>";
        } else if (starts_with_at(text_, pos, "<param")) {
            header_begin = pos + 6;
            param_close  = "</param>";
        } else if (std::size_t damaged_end = 0; damaged_param_open_at(pos, damaged_end)) {
            header_begin  = pos + 1;
            param_close   = "</parameter>";
            call.repaired = true;
        } else {
            return FallbackReason::MalformedStructure;
        }

        const std::size_t tag_end = text_.find('>', header_begin);
        if (tag_end == std::string_view::npos || tag_end == header_begin) {
            return FallbackReason::MalformedStructure;
        }
        const std::string_view header = text_.substr(header_begin, tag_end - header_begin);
        const std::string_view name   = extract_name_from_tag_header(header);
        if (name.empty()) { return FallbackReason::MalformedStructure; }

        const std::size_t value_begin = tag_end + 1;
        std::size_t value_end         = 0;
        std::size_t close_len         = 0;
        if (!find_parameter_close(value_begin, value_end, close_len, param_close)) {
            if (tolerant_) {
                const std::string_view partial =
                    text_.substr(value_begin, text_.size() - value_begin);
                const auto existing =
                    std::find_if(call.parameters.begin(), call.parameters.end(),
                                 [&](const RawParameter& candidate) { return candidate.name == name; });
                if (existing != call.parameters.end()) {
                    existing->value = partial;
                    ++duplicate_parameters_repaired_;
                } else {
                    call.parameters.push_back(RawParameter{.name = name, .value = partial});
                }
                pos = text_.size();
                return FallbackReason::TruncatedTail;
            }
            return FallbackReason::MalformedStructure;
        }
        const std::string_view value = text_.substr(value_begin, value_end - value_begin);

        const auto existing =
            std::find_if(call.parameters.begin(), call.parameters.end(),
                         [&](const RawParameter& candidate) { return candidate.name == name; });
        if (existing != call.parameters.end()) {
            existing->value = value;
            ++duplicate_parameters_repaired_;
        } else {
            call.parameters.push_back(RawParameter{.name = name, .value = value});
        }
        pos = value_end + close_len;
        return FallbackReason::None;
    }

    bool closes_parameter(std::size_t pos) const {
        skip_format_whitespace(text_, pos);
        std::size_t tag_end = 0;
        return pos >= text_.size() || is_param_open_at(text_, pos, tag_end) ||
               damaged_param_open_at(pos, tag_end) ||
               starts_with_at(text_, pos, "</function>") || starts_with_at(text_, pos, "</invoke>");
    }

    bool damaged_param_open_at(std::size_t pos, std::size_t& tag_end) const {
        if (!tolerant_ || current_tool_ == nullptr || !starts_with_at(text_, pos, "<=")) {
            return false;
        }
        const std::size_t limit = std::min(text_.size(), pos + 2 + max_name_length_ + 1);
        std::size_t end         = pos + 2;
        while (end < limit && text_[end] != '>' && text_[end] != '<' && text_[end] != '\n') {
            ++end;
        }
        if (end >= limit || text_[end] != '>' || end == pos + 2) { return false; }
        const std::string_view name =
            extract_name_from_tag_header(text_.substr(pos + 1, end - pos - 1));
        if (name.empty() || find_parameter_contract(*current_tool_, name) == nullptr) {
            return false;
        }
        tag_end = end;
        return true;
    }

    std::size_t after_call_close(std::size_t pos) const {
        skip_format_whitespace(text_, pos);
        if (!consume(pos, "</function>") && !consume(pos, "</invoke>")) {
            return std::string_view::npos;
        }
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (!consume(pos, kToolClose) && !consume(pos, "</function_calls>")) { return pos; }
        }
    }

    bool call_boundary(std::size_t pos) const {
        skip_format_whitespace(text_, pos);
        return pos >= text_.size() || starts_with_at(text_, pos, kToolOpen) ||
               starts_with_at(text_, pos, "<function") || starts_with_at(text_, pos, "<invoke");
    }

    bool quoted_call_close(std::size_t scan, std::string_view required_close) const {
        const std::size_t after = after_call_close(scan + required_close.size());
        if (after == std::string_view::npos || call_boundary(after)) { return false; }
        const std::size_t next  = text_.find(kToolOpen, after);
        const std::size_t limit = next == std::string_view::npos ? text_.size() : next;
        for (std::size_t later = text_.find(required_close, after); later < limit;
             later             = text_.find(required_close, later + 1)) {
            const std::size_t end = after_call_close(later + required_close.size());
            if (end != std::string_view::npos && call_boundary(end)) { return true; }
        }
        return false;
    }

    bool find_parameter_close(std::size_t value_begin, std::size_t& value_end,
                              std::size_t& close_len, std::string_view required_close) const {
        std::size_t depth = 1;
        std::size_t scan  = value_begin;
        while (scan < text_.size()) {
            if (starts_with_at(text_, scan, required_close)) {
                if (depth != 1 || (closes_parameter(scan + required_close.size()) &&
                                   !quoted_call_close(scan, required_close))) {
                    --depth;
                }
                if (depth == 0) {
                    value_end = scan;
                    close_len = required_close.size();
                    return true;
                }
                scan += required_close.size();
                continue;
            }
            std::size_t open_tag_end = 0;
            if (is_param_open_at(text_, scan, open_tag_end)) {
                ++depth;
                scan = open_tag_end + 1;
                continue;
            }
            ++scan;
        }
        return false;
    }

    std::string_view text_;
    std::size_t max_name_length_;
    const Contract& contract_;
    std::uint32_t duplicate_parameters_repaired_ = 0;
    bool tolerant_                               = false;
    const Contract::Tool* current_tool_          = nullptr;
};

class ConstrainedToolRegionParser {
public:
    ConstrainedToolRegionParser(std::string_view input, const Contract& contract)
        : input_(input), contract_(contract) {}

    ConstrainedParseStatus parse(std::vector<GeneratedToolCall>& calls,
                                 ToolCallParseDiagnostics& diagnostics) {
        while (position_ < input_.size()) {
            if (!calls.empty() && !take("\n")) return status_;
            RawToolCall raw;
            if (!take("<tool_call>\n<function=")) return status_;
            const auto end = input_.find('>', position_);
            if (end == std::string_view::npos) return ConstrainedParseStatus::Incomplete;
            raw.name         = input_.substr(position_, end - position_);
            const auto* tool = find_tool_contract(contract_, raw.name);
            if (!tool) return ConstrainedParseStatus::Invalid;
            position_ = end + 1;
            if (!take("\n")) return status_;
            std::ptrdiff_t previous = -1;
            while (!input_.substr(position_).starts_with("</function>")) {
                if (std::string_view("</function>").starts_with(input_.substr(position_)))
                    return ConstrainedParseStatus::Incomplete;
                if (!take("<parameter=")) return status_;
                const auto name_end = input_.find('>', position_);
                if (name_end == std::string_view::npos) return ConstrainedParseStatus::Incomplete;
                const auto name       = input_.substr(position_, name_end - position_);
                const auto* parameter = find_parameter_contract(*tool, name);
                if (name.empty() || name.find_first_of("<>\r\n") != std::string_view::npos)
                    return ConstrainedParseStatus::Invalid;
                if (tool->strict) {
                    if (!parameter) return ConstrainedParseStatus::Invalid;
                    const auto index = parameter - tool->parameters.data();
                    if (index <= previous) return ConstrainedParseStatus::Invalid;
                    previous = index;
                }
                position_ = name_end + 1;
                if (!take("\n")) return status_;
                const auto value_begin = position_;
                if (parameter && parameter->encoding == Contract::Encoding::Json) {
                    const auto json_status = scan_constrained_json_value(input_, position_, '\n');
                    if (json_status != ConstrainedParseStatus::Complete) return json_status;
                } else {
                    const auto close = raw_string_close(position_);
                    if (close == std::string_view::npos) return ConstrainedParseStatus::Incomplete;
                    position_ = close;
                }
                const auto value = input_.substr(value_begin, position_ - value_begin);
                if (!take("\n</parameter>\n")) return status_;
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
            if (!take("</function>\n</tool_call>")) return status_;
            if (!contract_.parallel && !calls.empty()) return ConstrainedParseStatus::Invalid;
            auto normalized = normalize_constrained_tool_call(raw, *tool, diagnostics);
            if (!normalized) return ConstrainedParseStatus::Invalid;
            calls.push_back(std::move(*normalized));
        }
        return ConstrainedParseStatus::Complete;
    }

private:
    bool call_boundary(std::size_t pos) const {
        if (pos >= input_.size()) { return true; }
        if (!contract_.parallel || input_[pos] != '\n') { return false; }
        const std::string_view after            = input_.substr(pos + 1);
        constexpr std::string_view kFunctionTag = "\n<function=";
        if (after.size() <= kToolOpen.size()) {
            return kToolOpen.substr(0, after.size()) == after;
        }
        if (after.substr(0, kToolOpen.size()) != kToolOpen) { return false; }
        const std::string_view framed = after.substr(kToolOpen.size());
        if (framed.size() >= kFunctionTag.size()) { return framed.starts_with(kFunctionTag); }
        return kFunctionTag.substr(0, framed.size()) == framed;
    }

    std::size_t raw_string_close(std::size_t from) const {
        constexpr std::string_view kValueEnd      = "\n</parameter>";
        constexpr std::string_view kFunctionClose = "\n</function>\n";
        for (std::size_t scan = from;;) {
            const std::size_t candidate = input_.find(kValueEnd, scan);
            if (candidate == std::string_view::npos) { return std::string_view::npos; }
            const std::size_t after      = candidate + kValueEnd.size();
            const std::size_t past_close = after + kFunctionClose.size();
            if (input_.substr(after).starts_with(kFunctionClose) &&
                input_.substr(past_close).starts_with(kToolClose) &&
                !call_boundary(past_close + kToolClose.size())) {
                scan = past_close + kToolClose.size();
                continue;
            }
            return candidate;
        }
    }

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
    QwenToolRegionParser parser(text, max_tool_name_length, contract, tolerant);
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

} // namespace infernix::models::qwen_common::frontend
