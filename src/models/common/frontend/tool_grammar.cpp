#include "models/common/frontend/tool_grammar.h"
#include "text/json_schema.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::common::frontend {
namespace {

using Json     = nlohmann::ordered_json;
using Contract = ToolCallOutputContract;

std::uint8_t close_advance(std::string_view close, std::uint8_t matched, unsigned char byte) {
    std::string candidate(close.substr(0, matched));
    candidate += static_cast<char>(byte);
    std::size_t best = std::min(candidate.size(), close.size());
    while (best && !candidate.ends_with(close.substr(0, best))) { --best; }
    return static_cast<std::uint8_t>(best);
}

enum class Section : std::uint8_t { Answer, Reasoning };

// MarkdownCodeTracker as a finite automaton over section bytes, with a matcher of the call opener
// that runs only outside code and, in the reasoning section, a matcher of the reasoning close that
// runs everywhere.
struct TextState {
    enum Phase : std::uint8_t { Lead, Run1, Run2, Opener, Plain, Closer };
    char fence           = '\0'; // the open fence's character
    bool paragraph       = false; // odd backticks in the paragraph's finished lines
    bool line            = false; // odd backticks in the current line
    Phase phase          = Lead;
    char run_char        = '\0'; // the ` or ~ that starts the line (Run1, Run2, Opener)
    std::uint8_t rest    = 0;    // the current run of run_char after an opener's first three
    std::uint8_t matched = 0;    // bytes of call_open matched outside code
    std::uint8_t closed  = 0;    // bytes of the reasoning close matched (reasoning section)
    std::uint8_t indent  = 0;    // columns of leading whitespace consumed in Lead

    [[nodiscard]] bool in_code() const noexcept {
        return fence != '\0' || (phase != Lead && paragraph != line);
    }
    auto key() const noexcept {
        return std::tuple(fence, paragraph, line, phase, run_char, rest, matched, closed, indent);
    }
    bool operator<(const TextState& other) const noexcept { return key() < other.key(); }

    template <Section S>
    TextState step(unsigned char byte, std::string_view call_open, std::string_view close,
                   bool& opened, bool& exited, bool& refused) const {
        TextState next = *this;
        opened         = false;
        exited         = false;
        refused        = false;
        const bool continues =
            matched != 0 && byte == static_cast<unsigned char>(call_open[matched]);
        if (byte == '\n') {
            if (fence != '\0') {
                if (phase == Closer) next.fence = '\0';
            } else if (phase == Lead) {
                next.paragraph = false;
            } else if (phase == Opener) {
                next.fence = run_char;
            } else {
                next.paragraph = paragraph != line;
            }
            next.line     = false;
            next.phase    = Lead;
            next.run_char = '\0';
            next.rest     = 0;
            next.indent   = 0;
        } else {
            if (fence == '\0' && byte == '`') next.line = !line;
            const bool blank = byte == ' ' || byte == '\t' || byte == '\r' || byte == '\f' ||
                               byte == '\v';
            const char fence_char = fence != '\0' ? fence : static_cast<char>(byte);
            switch (phase) {
            case Lead:
                if (blank) {
                    next.indent = indent < 255 ? static_cast<std::uint8_t>(indent + 1) : indent;
                    break;
                }
                if ((byte == '`' || byte == '~') && fence_char == static_cast<char>(byte)) {
                    next.phase    = Run1;
                    next.run_char = static_cast<char>(byte);
                } else {
                    next.phase = Plain;
                }
                break;
            case Run1:
                next.phase = byte == static_cast<unsigned char>(run_char) ? Run2 : Plain;
                break;
            case Run2:
                if (byte != static_cast<unsigned char>(run_char))
                    next.phase = Plain;
                else
                    next.phase = fence != '\0' ? Closer : Opener;
                break;
            case Opener:
                if (byte != static_cast<unsigned char>(run_char))
                    next.rest = 0;
                else if (++next.rest == 3)
                    next.phase = Plain;
                break;
            case Plain:
            case Closer: break;
            }
            if (next.phase == Plain || next.phase == Closer) {
                next.run_char = '\0';
                next.rest     = 0;
            }
        }
        next.matched = 0;
        if (!in_code() || continues) {
            if (continues) {
                next.matched = static_cast<std::uint8_t>(matched + 1);
            } else if (!call_open.empty() && byte == static_cast<unsigned char>(call_open[0])) {
                next.matched = 1;
            }
            if (!call_open.empty() && next.matched == call_open.size()) {
                if constexpr (S == Section::Answer) {
                    opened = true;
                } else {
                    refused = true;
                }
                next.matched = 0;
            }
        }
        if constexpr (S == Section::Reasoning) {
            next.closed = close_advance(close, closed, byte);
            if (next.closed == close.size()) {
                exited      = true;
                next.closed = 0;
            }
        }
        return next;
    }
};

template <Section S>
std::int32_t text_section(xgrammar::GrammarBuilder& builder, std::int32_t target_rule,
                          std::string_view call_open, std::string_view close) {
    std::string distinct = "\n \t\r\f\v`~";
    for (char c : call_open)
        if (distinct.find(c) == std::string::npos) distinct.push_back(c);
    if constexpr (S == Section::Reasoning)
        for (char c : close)
            if (distinct.find(c) == std::string::npos) distinct.push_back(c);
    std::string columns = distinct + 'x';
    constexpr int kExit = -1, kRefused = -2;

    std::map<TextState, int> index;
    std::vector<TextState> states;
    std::vector<std::vector<int>> moves;
    const auto visit = [&](const TextState& state) {
        auto [found, inserted] = index.try_emplace(state, static_cast<int>(states.size()));
        if (inserted) states.push_back(state);
        return found->second;
    };
    visit(TextState{});
    for (std::size_t at = 0; at < states.size(); ++at) {
        std::vector<int> row;
        for (char c : columns) {
            bool opened = false, exited = false, refused = false;
            const auto next = states[at].step<S>(static_cast<unsigned char>(c), call_open, close,
                                                 opened, exited, refused);
            if constexpr (S == Section::Answer)
                row.push_back(opened ? kExit : visit(next));
            else
                row.push_back(exited ? kExit : refused ? kRefused : visit(next));
        }
        moves.push_back(std::move(row));
    }

    std::vector<int> block(states.size(), 0);
    for (std::size_t count = 1;;) {
        std::map<std::vector<int>, int> signatures;
        std::vector<int> refined(states.size());
        for (std::size_t s = 0; s < states.size(); ++s) {
            std::vector<int> signature{block[s]};
            for (int next : moves[s]) signature.push_back(next >= 0 ? block[next] : next);
            refined[s] = signatures.try_emplace(signature, static_cast<int>(signatures.size()))
                             .first->second;
        }
        block = std::move(refined);
        if (signatures.size() == count) break;
        count = signatures.size();
    }
    const int blocks = 1 + *std::max_element(block.begin(), block.end());
    std::vector<int> representative(blocks, -1);
    for (std::size_t s = 0; s < states.size(); ++s)
        if (representative[block[s]] < 0) representative[block[s]] = static_cast<int>(s);
    std::vector<std::int32_t> rules(blocks);
    for (auto& rule : rules)
        rule = builder.AddEmptyRuleWithHint(S == Section::Answer ? "answer" : "reasoning");

    using Elements = std::vector<xgrammar::GrammarBuilder::CharacterClassElement>;
    Elements named;
    for (char c : distinct)
        named.push_back({static_cast<unsigned char>(c), static_cast<unsigned char>(c)});
    for (int b = 0; b < blocks; ++b) {
        const auto& row        = moves[representative[b]];
        const auto destination = [&](std::size_t column) {
            return row[column] >= 0 ? block[row[column]] : row[column];
        };
        const bool other_stays = destination(distinct.size()) == b;
        std::map<int, Elements> targets;
        Elements stay, moving;
        for (std::size_t column = 0; column < distinct.size(); ++column) {
            const std::int32_t c  = static_cast<unsigned char>(distinct[column]);
            const std::int32_t to = destination(column);
            if (to == kRefused) {
                moving.push_back({c, c});
                continue;
            }
            if (to == b) {
                stay.push_back({c, c});
            } else {
                targets[to].push_back({c, c});
                moving.push_back({c, c});
            }
        }
        std::vector<std::int32_t> tail;
        if constexpr (S == Section::Answer) tail.push_back(builder.AddEmptyStr());
        for (const auto& [to, elements] : targets)
            tail.push_back(builder.AddSequence(
                {builder.AddCharacterClass(elements),
                 builder.AddRuleRef(to == kExit ? target_rule : rules[to])}));
        if (!other_stays) {
            const int to = destination(distinct.size());
            tail.push_back(builder.AddSequence(
                {builder.AddCharacterClass(named, true),
                 builder.AddRuleRef(to == kExit ? target_rule : rules[to])}));
        }
        const auto move = builder.AddRuleWithHint("section_move", builder.AddChoices(tail));
        std::vector<std::int32_t> body;
        if (other_stays)
            body.push_back(builder.AddCharacterClassStar(moving, true));
        else if (!stay.empty())
            body.push_back(builder.AddCharacterClassStar(stay));
        body.push_back(builder.AddRuleRef(move));
        builder.UpdateRuleBody(rules[b], builder.AddSequence(body));
    }
    return rules[block[0]];
}

xgrammar::Grammar reasoning_section(std::string_view call_open, std::string_view close) {
    xgrammar::GrammarBuilder builder;
    const auto exit = builder.AddRuleWithHint("reasoning_close", builder.AddEmptyStr());
    const auto root = text_section<Section::Reasoning>(builder, exit, call_open, close);
    return xgrammar::GrammarNormalizer::Apply(builder.Get(root));
}

xgrammar::Grammar arguments(const Contract::Tool& tool, int xml_json_format) {
    try {
        std::string source;
        if (tool.strict)
            source = text::prepare_json_schema(tool.schema_json);
        else
            source = R"({"type":"object","additionalProperties":{"type":"string"}})";
        return xgrammar::JSONSchemaToGrammar(
            source, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
            std::nullopt, false, static_cast<xgrammar::JSONFormat>(xml_json_format), {});
    } catch (const RequestError& error) {
        throw RequestError(error.kind(), "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters" +
                               error.pointer(),
                           RequestErrorSource::Tools);
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        const auto kind = error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema
                              ? RequestErrorKind::UnsupportedJsonSchema
                          : error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? RequestErrorKind::UnsatisfiableJsonSchema
                              : RequestErrorKind::InvalidJsonSchema;
        throw RequestError(kind, "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters" +
                               error.pointer,
                           RequestErrorSource::Tools);
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                           "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters",
                           RequestErrorSource::Tools);
    }
}

xgrammar::Grammar build(const Contract& contract, const ToolGrammarDialect& dialect,
                        const std::optional<OutputConstraint>& body, std::string_view close) {
    std::optional<xgrammar::Grammar> json;
    if (body) json = text::build_json_grammar(*body);
    if (json && contract.tools.empty())
        return close.empty()
                   ? *json
                   : xgrammar::Grammar::Concat({reasoning_section(dialect.call_open, close), *json});
    xgrammar::GrammarBuilder builder;
    if (contract.tools.empty()) {
        const auto dispatch = builder.Get(builder.AddRuleWithHint(
            "root", builder.AddTagDispatch({{}, false, {std::string(dialect.call_open)}})));
        return close.empty() ? dispatch
                             : xgrammar::Grammar::Concat(
                                   {reasoning_section(dialect.call_open, close), dispatch});
    }
    std::vector<int32_t> choices;
    std::optional<int32_t> basic_arguments;
    for (const auto& tool : contract.tools) {
        const auto args_rule =
            !tool.strict && basic_arguments
                ? *basic_arguments
                : xgrammar::SubGrammarAdder::Apply(&builder,
                                                   arguments(tool, dialect.xml_json_format));
        if (!tool.strict) basic_arguments = args_rule;
        std::string head;
        head.reserve(dialect.tool_prefix.size() + tool.name.size() +
                     dialect.tool_name_suffix.size());
        head.append(dialect.tool_prefix);
        head.append(tool.name);
        head.append(dialect.tool_name_suffix);
        choices.push_back(
            builder.AddSequence({builder.AddByteString(head), builder.AddRuleRef(args_rule),
                                 builder.AddByteString(std::string(dialect.tool_close))}));
    }
    const auto call_body = builder.AddRuleWithHint("call_body", builder.AddChoices(choices));
    const auto next_call = builder.AddSequence(
        {builder.AddByteString(std::string(dialect.next_call_prefix)),
         builder.AddRuleRef(call_body)});
    const auto tail  = contract.parallel ? builder.AddRepeatFromExpr("calls", next_call, 0, -1)
                                         : builder.AddEmptyStr();
    int32_t first = builder.AddRuleWithHint(
        "calls", builder.AddSequence({builder.AddRuleRef(call_body), tail}));
    if (!dialect.calls_close.empty()) {
        first = builder.AddRuleWithHint(
            "calls_close", builder.AddSequence({builder.AddRuleRef(first),
                                                builder.AddByteString(std::string(dialect.calls_close))}));
    }
    const auto root =
        (contract.required || body)
            ? builder.AddSequence({builder.AddByteString(std::string(dialect.call_open)),
                                   builder.AddRuleRef(first)})
            : builder.AddRuleRef(text_section<Section::Answer>(builder, first, dialect.call_open, {}));
    auto calls =
        xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", root)));
    const xgrammar::Grammar answer =
        json && !contract.required ? xgrammar::Grammar::Union({*json, calls}) : calls;
    return close.empty()
               ? answer
               : xgrammar::Grammar::Concat({reasoning_section(dialect.call_open, close), answer});
}

} // namespace

std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                     const ToolGrammarDialect& dialect, std::string_view reasoning_close,
                     std::string_view continuation, const std::optional<OutputConstraint>& body) {
    const std::string key(dialect.cache_key);
    Json identity{{key, Json::array()},
                  {"required", contract.required},
                  {"parallel", contract.parallel},
                  {"reasoning_close", std::string(reasoning_close)}};
    if (body && !body->choices.empty())
        throw RequestError(RequestErrorKind::InvalidJsonSchema,
                           "JSON constraints do not accept literal alternatives");
    if (body) identity["body"] = {{"kind", static_cast<int>(body->kind)}, {"source", body->source}};
    for (const auto& tool : contract.tools) {
        Json entry{{"name", tool.name}, {"strict", tool.strict}};
        if (tool.strict) {
            entry["schema"]       = Json::parse(tool.schema_json);
            entry["source_index"] = tool.declaration_index;
        }
        identity[key].push_back(std::move(entry));
    }
    return compiler.compile_model(
        identity.dump(), [&] { return build(contract, dialect, body, reasoning_close); },
        continuation);
}

} // namespace infernix::models::common::frontend
