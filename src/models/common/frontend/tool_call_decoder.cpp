#include "models/common/frontend/tool_call_decoder.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace infernix::models::common::frontend {
namespace {

using Json                = nlohmann::json;
using Contract            = ToolCallOutputContract;
using FallbackReason      = ToolCallParseFallbackReason;
using NormalizationPolicy = Contract::NormalizationPolicy;
using SchemaType          = Contract::SchemaType;
using TypeSet             = Contract::TypeSet;

enum class JsonValueKind : std::uint8_t {
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Object,
    Array,
};

enum class ParameterNormalization : std::uint8_t {
    Emitted,
    Omitted,
    SchemaMismatch,
};

struct NormalizedParameter {
    ParameterNormalization disposition = ParameterNormalization::Emitted;
    std::string json_value;
};

std::string rtrim_format_whitespace(std::string_view text) {
    std::size_t end = text.size();
    while (end != 0 && is_format_whitespace(text[end - 1])) { --end; }
    return std::string(text.substr(0, end));
}

constexpr std::uint8_t type_bit(SchemaType type) { return static_cast<std::uint8_t>(type); }

constexpr bool admits_type(TypeSet types, SchemaType type) {
    return (types.bits & type_bit(type)) != 0;
}

std::string_view remove_parameter_framing_newlines(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end   = text.size();
    if (text.starts_with("\r\n")) {
        begin = 2;
    } else if (text.starts_with('\n')) {
        begin = 1;
    }
    if (end >= begin + 2 && text.substr(end - 2, 2) == "\r\n") {
        end -= 2;
    } else if (end > begin && text[end - 1] == '\n') {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool ascii_case_equal(std::string_view text, std::string_view lowercase) {
    if (text.size() != lowercase.size()) { return false; }
    for (std::size_t i = 0; i < text.size(); ++i) {
        char byte = text[i];
        if (byte >= 'A' && byte <= 'Z') { byte = static_cast<char>(byte + ('a' - 'A')); }
        if (byte != lowercase[i]) { return false; }
    }
    return true;
}

bool json_number_is_integer(std::string_view number) {
    std::size_t pos = number.starts_with('-') ? 1 : 0;
    if (pos >= number.size()) { return false; }

    const std::size_t integer_begin = pos;
    while (pos < number.size() && is_ascii_digit(number[pos])) { ++pos; }
    const std::size_t integer_end = pos;

    std::size_t fraction_begin = pos;
    std::size_t fraction_end   = pos;
    if (pos < number.size() && number[pos] == '.') {
        fraction_begin = ++pos;
        while (pos < number.size() && is_ascii_digit(number[pos])) { ++pos; }
        fraction_end = pos;
    }

    bool exponent_negative     = false;
    std::size_t exponent_value = 0;
    if (pos < number.size() && (number[pos] == 'e' || number[pos] == 'E')) {
        ++pos;
        if (pos < number.size() && (number[pos] == '+' || number[pos] == '-')) {
            exponent_negative = number[pos] == '-';
            ++pos;
        }
        const std::size_t cap = number.size();
        while (pos < number.size() && is_ascii_digit(number[pos])) {
            const std::size_t digit = static_cast<std::size_t>(number[pos] - '0');
            if (exponent_value != cap) {
                if (exponent_value > cap / 10 || (exponent_value == cap / 10 && digit > cap % 10)) {
                    exponent_value = cap;
                } else {
                    exponent_value = exponent_value * 10 + digit;
                }
            }
            ++pos;
        }
    }
    if (integer_begin == integer_end || pos != number.size()) { return false; }

    bool coefficient_is_zero   = true;
    std::size_t trailing_zeros = 0;
    const auto observe_digit   = [&](char digit) {
        if (digit == '0') {
            ++trailing_zeros;
        } else {
            coefficient_is_zero = false;
            trailing_zeros      = 0;
        }
    };
    for (std::size_t i = integer_begin; i < integer_end; ++i) { observe_digit(number[i]); }
    for (std::size_t i = fraction_begin; i < fraction_end; ++i) { observe_digit(number[i]); }
    if (coefficient_is_zero) { return true; }

    const std::size_t fraction_digits = fraction_end - fraction_begin;
    if (!exponent_negative) {
        if (exponent_value >= fraction_digits) { return true; }
        return fraction_digits - exponent_value <= trailing_zeros;
    }
    if (exponent_value > trailing_zeros) { return false; }
    return fraction_digits <= trailing_zeros - exponent_value;
}

bool classify_json_value(std::string_view value, JsonValueKind& kind) {
    if (value.empty() || !Json::accept(value.begin(), value.end())) { return false; }
    switch (value.front()) {
    case 'n':
        kind = JsonValueKind::Null;
        return true;
    case 't':
    case 'f':
        kind = JsonValueKind::Boolean;
        return true;
    case '"':
        kind = JsonValueKind::String;
        return true;
    case '{':
        kind = JsonValueKind::Object;
        return true;
    case '[':
        kind = JsonValueKind::Array;
        return true;
    default:
        if (value.front() == '-' || is_ascii_digit(value.front())) {
            kind = json_number_is_integer(value) ? JsonValueKind::Integer : JsonValueKind::Number;
            return true;
        }
        return false;
    }
}

bool admits_value(TypeSet types, JsonValueKind kind) {
    switch (kind) {
    case JsonValueKind::Null: return admits_type(types, SchemaType::Null);
    case JsonValueKind::Boolean: return admits_type(types, SchemaType::Boolean);
    case JsonValueKind::Integer:
        return admits_type(types, SchemaType::Integer) || admits_type(types, SchemaType::Number);
    case JsonValueKind::Number: return admits_type(types, SchemaType::Number);
    case JsonValueKind::String: return admits_type(types, SchemaType::String);
    case JsonValueKind::Object: return admits_type(types, SchemaType::Object);
    case JsonValueKind::Array: return admits_type(types, SchemaType::Array);
    }
    return false;
}

// Model bytes need not be valid UTF-8 (a recovered call can end inside a sequence): invalid
// sequences encode as U+FFFD instead of throwing.
std::string encode_json_string(std::string_view value) {
    return Json(std::string(value)).dump(-1, ' ', false, Json::error_handler_t::replace);
}

// A model writing an array or object argument often puts a real line break (or tab) inside one of
// its strings, a multi-line edit for example, which strict JSON refuses. The value with the control
// bytes inside its string literals escaped is the one the model meant; nullopt when there were
// none.
std::optional<std::string> escape_string_controls(std::string_view value) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(value.size() + 16);
    bool in_string = false, escaped = false, changed = false;
    for (const char c : value) {
        const auto byte = static_cast<unsigned char>(c);
        if (!in_string) {
            in_string = c == '"';
        } else if (escaped) {
            escaped = false;
        } else if (c == '\\') {
            escaped = true;
        } else if (c == '"') {
            in_string = false;
        } else if (byte < 0x20) {
            changed = true;
            switch (c) {
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                out += "\\u00";
                out.push_back(kHex[byte >> 4U]);
                out.push_back(kHex[byte & 15U]);
            }
            continue;
        }
        out.push_back(c);
    }
    if (!changed) { return std::nullopt; }
    return out;
}

// Strict JSON first; an array or object refused only for control bytes inside its strings is read
// with them escaped.
std::optional<std::string> parse_json_value(std::string_view value, JsonValueKind& kind) {
    if (classify_json_value(value, kind)) { return std::string(value); }
    if (value.empty() || (value.front() != '[' && value.front() != '{')) { return std::nullopt; }
    auto escaped = escape_string_controls(value);
    if (escaped && classify_json_value(*escaped, kind)) { return escaped; }
    return std::nullopt;
}

int json_nesting(std::string_view text) {
    int depth = 0, deepest = 0;
    bool quoted = false, escaped = false;
    for (const char c : text) {
        if (quoted) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                quoted = false;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == '[' || c == '{') {
            deepest = std::max(deepest, ++depth);
        } else if (c == ']' || c == '}') {
            --depth;
        }
    }
    return deepest;
}

NormalizedParameter normalize_declared_parameter(std::string_view encoded_value, TypeSet types,
                                                 bool strip_framing_newlines) {
    const std::string_view framed =
        strip_framing_newlines ? remove_parameter_framing_newlines(encoded_value) : encoded_value;
    if (admits_type(types, SchemaType::String)) {
        return {.json_value = encode_json_string(framed)};
    }

    const std::string_view value = trim_format_whitespace(framed);
    if (value.empty()) { return {.disposition = ParameterNormalization::Omitted}; }

    JsonValueKind kind;
    if (auto json = parse_json_value(value, kind)) {
        if (json_nesting(*json) > kMaxArgumentNesting) {
            return {.disposition = ParameterNormalization::SchemaMismatch,
                    .json_value  = encode_json_string(framed)};
        }
        return {.disposition = admits_value(types, kind) ? ParameterNormalization::Emitted
                                                         : ParameterNormalization::SchemaMismatch,
                .json_value  = std::move(*json)};
    }

    if (admits_type(types, SchemaType::Boolean)) {
        if (ascii_case_equal(value, "true")) { return {.json_value = "true"}; }
        if (ascii_case_equal(value, "false")) { return {.json_value = "false"}; }
    }
    return {.disposition = ParameterNormalization::SchemaMismatch,
            .json_value  = encode_json_string(framed)};
}

NormalizedParameter normalize_parameter(std::string_view encoded_value,
                                        const Contract::Parameter* parameter,
                                        bool strip_framing_newlines) {
    if (parameter != nullptr && parameter->policy == NormalizationPolicy::DeclaredTypes) {
        return normalize_declared_parameter(encoded_value, parameter->types,
                                            strip_framing_newlines);
    }

    const std::string_view value = trim_format_whitespace(encoded_value);
    const auto json_or_text      = [&](std::string json) -> NormalizedParameter {
        if (json_nesting(json) > kMaxArgumentNesting) {
            return {.disposition = ParameterNormalization::SchemaMismatch,
                    .json_value  = encode_json_string(value)};
        }
        return {.json_value = std::move(json)};
    };
    if (Json::accept(value.begin(), value.end())) { return json_or_text(std::string(value)); }
    JsonValueKind kind;
    if (auto json = parse_json_value(value, kind)) { return json_or_text(std::move(*json)); }
    return {.json_value = encode_json_string(value)};
}

GeneratedToolCall normalize_raw_tool_call(const RawToolCall& raw, const Contract& contract,
                                          bool strip_framing_newlines,
                                          ToolCallParseDiagnostics& diagnostics) {
    const Contract::Tool* tool = find_tool_contract(contract, raw.name);

    std::string arguments = "{";
    bool first            = true;
    for (const RawParameter& raw_parameter : raw.parameters) {
        const Contract::Parameter* parameter =
            tool == nullptr ? nullptr : find_parameter_contract(*tool, raw_parameter.name);
        NormalizedParameter normalized =
            normalize_parameter(raw_parameter.value, parameter, strip_framing_newlines);
        if (tool != nullptr && parameter == nullptr) {
            normalized.disposition = ParameterNormalization::SchemaMismatch;
        }
        if (normalized.disposition == ParameterNormalization::Omitted) {
            ++diagnostics.empty_arguments_omitted;
            continue;
        }
        if (normalized.disposition == ParameterNormalization::SchemaMismatch) {
            ++diagnostics.schema_mismatch_arguments;
        }

        if (!first) { arguments.push_back(','); }
        first = false;
        arguments += encode_json_string(raw_parameter.name);
        arguments.push_back(':');
        arguments += normalized.json_value;
    }
    arguments.push_back('}');

    return GeneratedToolCall{.name = std::string(raw.name), .arguments_json = std::move(arguments)};
}

ParsedToolCallOutput fallback(const std::string& text, ToolCallParseDiagnostics diagnostics = {}) {
    ParsedToolCallOutput out;
    out.content     = text;
    out.diagnostics = diagnostics;
    return out;
}

void publish_structured_calls(ParsedToolCallOutput& out, const std::vector<RawToolCall>& raw_calls,
                              std::uint32_t duplicate_repairs, const Contract& contract,
                              bool strip_framing_newlines) {
    out.tool_calls.reserve(raw_calls.size());
    for (const RawToolCall& raw : raw_calls) {
        out.tool_calls.push_back(
            normalize_raw_tool_call(raw, contract, strip_framing_newlines, out.diagnostics));
    }
    out.diagnostics.duplicate_parameters_repaired = duplicate_repairs;
    out.diagnostics.structured_call_count = static_cast<std::uint32_t>(out.tool_calls.size());
    out.is_tool_call_response             = true;
}

std::size_t find_first_tool_marker(std::string_view text,
                                   std::span<const std::string_view> markers) {
    std::size_t earliest = std::string_view::npos;
    for (const auto marker : markers) {
        const std::size_t idx = text.find(marker);
        if (idx != std::string_view::npos &&
            (earliest == std::string_view::npos || idx < earliest)) {
            earliest = idx;
        }
    }
    return earliest;
}

bool is_prefix_of_any_marker(std::string_view prefix, std::span<const std::string_view> markers) {
    for (const auto marker : markers) {
        if (marker.starts_with(prefix)) { return true; }
    }
    return false;
}

bool matches_any_marker(std::string_view text, std::span<const std::string_view> markers) {
    for (const auto marker : markers) {
        if (text.starts_with(marker)) { return true; }
    }
    return false;
}

bool starts_any_marker(char byte, std::span<const std::string_view> markers) {
    for (const auto marker : markers) {
        if (!marker.empty() && marker.front() == byte) { return true; }
    }
    return false;
}

} // namespace

std::string_view trim_format_whitespace(std::string_view text) noexcept {
    std::size_t begin = 0;
    while (begin < text.size() && is_format_whitespace(text[begin])) { ++begin; }
    std::size_t end = text.size();
    while (end > begin && is_format_whitespace(text[end - 1])) { --end; }
    return text.substr(begin, end - begin);
}

void skip_format_whitespace(std::string_view text, std::size_t& pos) noexcept {
    while (pos < text.size() && is_format_whitespace(text[pos])) { ++pos; }
}

bool starts_with_at(std::string_view text, std::size_t pos, std::string_view prefix) noexcept {
    return pos <= text.size() && text.substr(pos, prefix.size()) == prefix;
}

bool valid_function_name(std::string_view name, std::size_t max_name_length) noexcept {
    if (name.empty() || name.size() > max_name_length) { return false; }
    return std::all_of(name.begin(), name.end(), [](char byte) {
        return is_ascii_alphanumeric(byte) || byte == '_' || byte == '-';
    });
}

const ToolCallOutputContract::Tool* find_tool_contract(const ToolCallOutputContract& contract,
                                                       std::string_view tool_name) noexcept {
    const auto tool =
        std::find_if(contract.tools.begin(), contract.tools.end(),
                     [&](const auto& candidate) { return candidate.name == tool_name; });
    return tool == contract.tools.end() ? nullptr : &*tool;
}

const ToolCallOutputContract::Parameter*
find_parameter_contract(const ToolCallOutputContract::Tool& tool,
                        std::string_view parameter_name) noexcept {
    const auto parameter =
        std::find_if(tool.parameters.begin(), tool.parameters.end(),
                     [&](const auto& candidate) { return candidate.name == parameter_name; });
    return parameter == tool.parameters.end() ? nullptr : &*parameter;
}

ConstrainedParseStatus scan_constrained_json_value(std::string_view input, std::size_t& position,
                                                   char terminator) {
    bool quoted = false, escaped = false;
    int depth = 0;
    for (; position < input.size(); ++position) {
        const char c = input[position];
        if (quoted) {
            if (escaped)
                escaped = false;
            else if (c == '\\')
                escaped = true;
            else if (c == '"')
                quoted = false;
        } else if (c == '"') {
            quoted = true;
        } else if (c == '{' || c == '[') {
            if (++depth > kMaxArgumentNesting) {
                throw std::length_error(
                    "a tool call's argument nests arrays or objects deeper than " +
                    std::to_string(kMaxArgumentNesting) + " levels");
            }
        } else if (c == '}' || c == ']') {
            if (--depth < 0) { return ConstrainedParseStatus::Invalid; }
        } else if (c == terminator && depth == 0) {
            return ConstrainedParseStatus::Complete;
        }
    }
    return ConstrainedParseStatus::Incomplete;
}

std::optional<GeneratedToolCall>
normalize_constrained_tool_call(const RawToolCall& raw, const ToolCallOutputContract::Tool& tool,
                                ToolCallParseDiagnostics& diagnostics) {
    std::string arguments = "{";
    bool first            = true;
    for (const auto& value : raw.parameters) {
        const auto* parameter = find_parameter_contract(tool, value.name);
        NormalizedParameter normalized;
        if (parameter && parameter->encoding == Contract::Encoding::RawString) {
            normalized.json_value = encode_json_string(value.value);
        } else if (parameter && parameter->encoding == Contract::Encoding::Json) {
            if (!Json::accept(value.value)) return std::nullopt;
            normalized.json_value = value.value;
        } else {
            normalized = normalize_parameter(value.value, parameter, false);
        }
        if (normalized.disposition == ParameterNormalization::Omitted) {
            ++diagnostics.empty_arguments_omitted;
            continue;
        }
        if (normalized.disposition == ParameterNormalization::SchemaMismatch)
            ++diagnostics.schema_mismatch_arguments;
        if (!first) arguments += ',';
        first = false;
        arguments += encode_json_string(value.name) + ":" + normalized.json_value;
    }
    arguments += '}';
    return GeneratedToolCall{.name = std::string(raw.name), .arguments_json = std::move(arguments)};
}

void MarkdownCodeTracker::feed(std::string_view text) {
    for (const char byte : text) {
        if (byte == '\n') {
            end_line();
        } else {
            line_.push_back(byte);
        }
    }
}

void MarkdownCodeTracker::end_line() {
    std::string_view line(line_);
    const std::size_t first = line.find_first_not_of(" \t\r\f\v");
    line = first == std::string_view::npos ? std::string_view{} : line.substr(first);
    const auto run_of_three = [](std::string_view text, char fence) {
        return text.size() >= 3 && text[0] == fence && text[1] == fence && text[2] == fence;
    };
    if (fence_ != '\0') {
        if (run_of_three(line, fence_)) { fence_ = '\0'; }
    } else if (!line.empty() && (line[0] == '`' || line[0] == '~') && run_of_three(line, line[0]) &&
               line.substr(3).find(std::string(3, line[0])) == std::string_view::npos) {
        fence_ = line[0];
    } else if (line.empty()) {
        ticks_ = 0;
    } else {
        ticks_ += static_cast<std::uint32_t>(std::count(line_.begin(), line_.end(), '`'));
    }
    line_.clear();
}

bool MarkdownCodeTracker::in_code() const noexcept {
    if (fence_ != '\0') { return true; }
    if (line_.find('`') == std::string::npos &&
        line_.find_first_not_of(" \t\r\f\v") == std::string::npos) {
        return false;
    }
    return (ticks_ + static_cast<std::uint32_t>(std::count(line_.begin(), line_.end(), '`'))) % 2 ==
           1;
}

bool contains_unquoted_tool_marker(std::string_view text, const ToolCallSyntax& syntax) {
    MarkdownCodeTracker code;
    std::size_t tracked = 0;
    const auto quoted   = [&](std::size_t at) {
        code.feed(text.substr(tracked, at - tracked));
        tracked = at;
        return code.in_code();
    };
    std::size_t candidate = find_first_tool_marker(text, syntax.free_open_markers);
    while (candidate != std::string_view::npos && quoted(candidate)) {
        const std::size_t next =
            find_first_tool_marker(text.substr(candidate + 1), syntax.free_open_markers);
        candidate = next == std::string_view::npos ? next : candidate + 1 + next;
    }
    return candidate != std::string_view::npos;
}

ParsedToolCallOutput parse_tool_call_output(const std::string& text,
                                            std::size_t max_tool_name_length,
                                            const ToolCallOutputContract& contract,
                                            const ToolCallSyntax& syntax, bool tolerant,
                                            MarkdownCodeTracker code) {
    const std::string_view source(text);
    const std::string_view open = syntax.canonical_open;
    std::size_t tracked         = 0;
    const auto quoted           = [&](std::size_t at) {
        code.feed(source.substr(tracked, at - tracked));
        tracked = at;
        return code.in_code();
    };
    const auto next_marker = [&](std::size_t from) {
        const std::size_t found =
            find_first_tool_marker(source.substr(from), syntax.free_open_markers);
        return found == std::string_view::npos ? std::string::npos : from + found;
    };
    std::size_t quoted_opener = std::string::npos;
    const auto skipped        = [&](std::size_t at) {
        if (quoted(at)) {
            if (source.substr(at, open.size()) == open) { quoted_opener = at; }
            return true;
        }
        if (quoted_opener == std::string::npos) { return false; }
        const std::size_t between = at - quoted_opener - open.size();
        return source.substr(quoted_opener + open.size(), between)
                   .find_first_not_of(" \t\r\n\f\v") == std::string_view::npos;
    };
    std::size_t candidate = find_first_tool_marker(source, syntax.free_open_markers);
    while (candidate != std::string::npos && skipped(candidate)) {
        candidate = next_marker(candidate + 1);
    }
    if (candidate == std::string::npos) { return fallback(text); }

    ParsedToolCallOutput out;
    out.diagnostics.marker_seen = true;

    std::vector<RawToolCall> raw_calls;
    std::size_t accepted             = std::string::npos;
    FallbackReason accepted_reason   = FallbackReason::None;
    std::uint32_t duplicate_repairs  = 0;
    FallbackReason first_failure     = FallbackReason::MalformedStructure;
    bool first_failure_recorded      = false;
    while (candidate != std::string::npos) {
        std::vector<RawToolCall> calls;
        const FreeRegionParseResult parsed = syntax.parse_free_region(
            source.substr(candidate), max_tool_name_length, contract, tolerant, calls);
        const FallbackReason failure = parsed.reason;
        if (failure == FallbackReason::None ||
            (failure == FallbackReason::TruncatedTail && !calls.empty())) {
            accepted          = candidate;
            accepted_reason   = failure;
            duplicate_repairs = parsed.duplicate_parameters_repaired;
            raw_calls         = std::move(calls);
            break;
        }
        if (!first_failure_recorded) {
            first_failure          = failure;
            first_failure_recorded = true;
        }
        candidate = text.find(open, candidate + 1);
        while (candidate != std::string::npos && quoted(candidate)) {
            candidate = text.find(open, candidate + 1);
        }
    }
    if (accepted == std::string::npos) {
        out.diagnostics.fallback_reason = first_failure;
        return fallback(text, out.diagnostics);
    }
    out.diagnostics.fallback_reason = accepted_reason;
    out.diagnostics.tolerant_recovered =
        accepted_reason == FallbackReason::TruncatedTail ||
        std::any_of(raw_calls.begin(), raw_calls.end(),
                    [](const RawToolCall& call) { return call.repaired; });

    out.content = rtrim_format_whitespace(source.substr(0, accepted));
    publish_structured_calls(out, raw_calls, duplicate_repairs, contract,
                             syntax.strip_framing_newlines);
    return out;
}

ToolCallOutputDecoder::ToolCallOutputDecoder(
    std::shared_ptr<const ToolCallOutputContract> contract, const ToolCallSyntax& syntax,
    std::size_t max_tool_name_length, bool tolerant)
    : contract_(std::move(contract)), syntax_(&syntax),
      max_tool_name_length_(max_tool_name_length), tolerant_(tolerant) {
    if (syntax.parse_free_region == nullptr || syntax.parse_constrained_region == nullptr) {
        throw std::invalid_argument("tool-call syntax requires free and constrained parsers");
    }
}

std::string ToolCallOutputDecoder::feed(std::string_view text) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    if (text.empty()) { return {}; }
    if (!contract_) { return std::string(text); }
    if (saw_tool_marker_) {
        tool_region_.append(text);
        return {};
    }

    const std::string_view canonical_open = syntax_->canonical_open;
    const std::string_view constrained_markers[1] = {canonical_open};
    const std::span<const std::string_view> markers =
        contract_->constrained ? std::span<const std::string_view>(constrained_markers, 1)
                               : syntax_->free_open_markers;

    std::string visible;
    const auto publish = [&](std::string_view bytes) {
        visible.append(bytes);
        code_.feed(bytes);
        published_tail_.append(bytes);
        if (published_tail_.size() > canonical_open.size()) {
            published_tail_.erase(0, published_tail_.size() - canonical_open.size());
        }
    };
    for (std::size_t index = 0; index < text.size(); ++index) {
        const char byte = text[index];
        if (!pending_tag_.empty()) {
            pending_tag_.push_back(byte);
            if (matches_any_marker(pending_tag_, markers)) {
                MarkdownCodeTracker before_marker = code_;
                before_marker.feed(trailing_whitespace_);
                if (before_marker.in_code() || published_tail_ == canonical_open) {
                    publish(trailing_whitespace_);
                    trailing_whitespace_.clear();
                    publish(pending_tag_);
                    pending_tag_.clear();
                    continue;
                }
                region_code_ = code_;
                tool_region_ = std::move(trailing_whitespace_);
                trailing_whitespace_.clear();
                tool_region_.append(pending_tag_);
                pending_tag_.clear();
                tool_region_.append(text.substr(index + 1));
                saw_tool_marker_ = true;
                break;
            }
            if (is_prefix_of_any_marker(pending_tag_, markers)) { continue; }
            pending_tag_.pop_back();
            publish(trailing_whitespace_);
            trailing_whitespace_.clear();
            publish(pending_tag_);
            pending_tag_.clear();
        }

        if (starts_any_marker(byte, markers)) {
            pending_tag_.push_back(byte);
        } else if (is_format_whitespace(byte)) {
            trailing_whitespace_.push_back(byte);
        } else {
            publish(trailing_whitespace_);
            trailing_whitespace_.clear();
            publish(std::string_view(&byte, 1));
        }
    }
    const auto suppressed = std::min(continuation_withheld_bytes_, visible.size());
    visible.erase(0, suppressed);
    continuation_withheld_bytes_ -= suppressed;
    return visible;
}

void ToolCallOutputDecoder::initialize_continuation(std::string_view prefix) {
    (void)feed(prefix);
    if (contract_ && contract_->constrained && saw_tool_marker_) {
        std::vector<GeneratedToolCall> calls;
        ToolCallParseDiagnostics diagnostics;
        auto region = std::string_view(tool_region_);
        region.remove_prefix(region.find(syntax_->canonical_open));
        const auto status =
            syntax_->parse_constrained_region(region, *contract_, calls, diagnostics);
        if (!calls.empty() || status == ConstrainedParseStatus::Invalid)
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "tool continuation must contain no completed or malformed calls");
    } else if (saw_tool_marker_) {
        std::vector<RawToolCall> calls;
        (void)syntax_->parse_free_region(tool_region_, max_tool_name_length_, *contract_, tolerant_,
                                         calls);
        if (!calls.empty())
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "tool continuation must contain no completed calls");
    }
    continuation_withheld_bytes_ =
        trailing_whitespace_.size() + pending_tag_.size() + tool_region_.size();
}

ToolCallOutputDecoder::Terminal ToolCallOutputDecoder::finish(FinishReason reason) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    finished_ = true;
    if (!contract_) { return {}; }

    if (contract_->constrained && saw_tool_marker_) {
        Terminal result;
        result.diagnostics.marker_seen = true;
        auto region                    = std::string_view(tool_region_);
        region.remove_prefix(region.find(syntax_->canonical_open));
        const auto status = syntax_->parse_constrained_region(
            region, *contract_, result.tool_calls, result.diagnostics);
        const bool interrupted = reason == FinishReason::OutputLimit ||
                                 reason == FinishReason::ContextCapacity ||
                                 reason == FinishReason::Cancelled;
        if (status == ConstrainedParseStatus::Invalid ||
            (!interrupted && status != ConstrainedParseStatus::Complete))
            throw std::logic_error("committed tool grammar and parameter decoder disagree");
        result.diagnostics.structured_call_count =
            static_cast<std::uint32_t>(result.tool_calls.size());
        return result;
    }
    if (contract_->constrained && contract_->required && reason == FinishReason::StopToken)
        throw std::logic_error("required tool grammar ended without a call");
    if (contract_->constrained && contract_->required) return {};

    ParsedToolCallOutput parsed = parse_tool_call_output(
        tool_region_, max_tool_name_length_, *contract_, *syntax_, tolerant_, region_code_);
    if (saw_tool_marker_ && parsed.is_tool_call_response) {
        std::string content = std::move(parsed.content);
        trailing_whitespace_.clear();
        tool_region_.clear();
        pending_tag_.clear();
        return Terminal{.content     = std::move(content),
                        .tool_calls  = std::move(parsed.tool_calls),
                        .diagnostics = parsed.diagnostics};
    }

    std::string tail = std::move(trailing_whitespace_);
    tail.append(pending_tag_);
    pending_tag_.clear();
    tail += tool_region_;
    tail.erase(0, std::min(continuation_withheld_bytes_, tail.size()));
    continuation_withheld_bytes_ = 0;
    tool_region_.clear();
    return Terminal{
        .content = std::move(tail), .tool_calls = {}, .diagnostics = parsed.diagnostics};
}

} // namespace infernix::models::common::frontend
