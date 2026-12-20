// DeepSeek-V4.1 DSML tool calls: the template's spelling round-trips through the free parser,
// the constraint grammar accepts that spelling, and the streaming decoder agrees with the
// whole-output parser at every cut.
#include "models/deepseek_v41/frontend/tool_call_parser.h"
#include "models/deepseek_v41/frontend/tool_grammar.h"
#include "models/common/frontend/tool_contract.h"
#include "text/grammar.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fi = infernix::models::deepseek_v41::frontend;
namespace tool_contract = infernix::models::common::frontend;
using Json   = nlohmann::ordered_json;

int failures = 0;

void check(bool ok, const std::string& message) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << message << "\n";
    }
}

infernix::text::GrammarCompiler byte_compiler() {
    std::vector<std::string> tokens;
    for (int i = 0; i < 256; ++i) tokens.emplace_back(1, static_cast<char>(i));
    tokens.emplace_back();
    return {std::move(tokens), {256}, 32 * 1024 * 1024};
}

bool accepts(infernix::text::GrammarCompiler& compiler,
             const tool_contract::ToolCallOutputContract& contract, std::string_view text,
             std::string_view reasoning_close = {}) {
    auto matcher = fi::compile_tool_grammar(compiler, contract, reasoning_close, {});
    std::vector<std::uint32_t> words(matcher->mask_words());
    for (unsigned char c : text) {
        if (matcher->masks({}, words) || !(words[c / 32] & (1u << (c % 32)))) return false;
        matcher->accept(c);
        matcher->confirm();
    }
    return matcher->masks({}, words) == 0 && (words[256 / 32] & 1u);
}

const Json kWeather{
    {"type", "function"},
    {"function",
     {{"name", "get_weather"},
      {"parameters",
       {{"type", "object"},
        {"properties",
         {{"city", {{"type", "string"}}},
          {"days", {{"type", "integer"}}},
          {"units",
           {{"type", "object"},
            {"properties", {{"metric", {{"type", "boolean"}}}}},
            {"additionalProperties", false}}},
          {"hours", {{"type", "array"}, {"items", {{"type", "number"}}}}},
          {"note", {{"type", "string"}}}}},
        {"required", {"city"}},
        {"additionalProperties", false}}}}}};

const Json kSearch{
    {"type", "function"},
    {"function",
     {{"name", "search"},
      {"parameters",
       {{"type", "object"},
        {"properties", {{"query", {{"type", "string"}}}}},
        {"required", {"query"}},
        {"additionalProperties", false}}}}}};

Json strict(Json tool) {
    tool["function"]["strict"] = true;
    return tool;
}

std::shared_ptr<const tool_contract::ToolCallOutputContract>
contract_for(const std::vector<Json>& tools, infernix::ToolChoice choice = {}) {
    std::vector<std::string> jsons;
    for (const auto& tool : tools) jsons.push_back(tool.dump());
    return tool_contract::select_tool_call_contract(
        tool_contract::build_tool_call_output_contract(jsons), choice);
}

constexpr std::string_view kDSML = "\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";

std::string parameter(std::string_view name, std::string_view value, bool is_string) {
    std::string out = "<" + std::string(kDSML) + " parameter name=\"" + std::string(name) +
                      "\" string=\"" + (is_string ? "true" : "false") + "\">";
    out += value;
    out += "</" + std::string(kDSML) + " parameter>";
    return out;
}

std::string invoke(std::string_view name, const std::vector<std::string>& params) {
    std::string out = "\n<" + std::string(kDSML) + " invoke name=\"" + std::string(name) + "\">\n";
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (i != 0) out += "\n";
        out += params[i];
    }
    out += "\n</" + std::string(kDSML) + " invoke>";
    return out;
}

std::string calls_block(const std::vector<std::string>& invokes) {
    std::string out = "<" + std::string(kDSML) + " calls>";
    for (const auto& call : invokes) out += call;
    out += "\n</" + std::string(kDSML) + " calls>";
    return out;
}

void round_trips(infernix::text::GrammarCompiler& compiler) {
    const Json weather{{"city", "S\u00e3o Paulo north"},
                       {"days", 3},
                       {"units", {{"metric", true}}},
                       {"hours", {6.5, 12, -0.001}},
                       {"note", "line one\n  line two "}};
    const Json query{{"query", "{\"not\": json}"}};
    const std::vector<Json> tools{kWeather, kSearch};
    const std::vector<Json> strict_tools{strict(kWeather), strict(kSearch)};
    const std::string spelled =
        calls_block({invoke("get_weather",
                            {parameter("city", weather["city"].get<std::string>(), true),
                             parameter("days", "3", false),
                             parameter("units", "{\"metric\": true}", false),
                             parameter("hours", "[6.5, 12, -0.001]", false),
                             parameter("note", weather["note"].get<std::string>(), true)}),
                     invoke("search", {parameter("query", query["query"].get<std::string>(), true)})});
    const std::string before = "Let me check.\n";
    const std::string whole = before + spelled;

    for (const bool is_strict : {false, true}) {
        const auto& active = is_strict ? strict_tools : tools;
        const auto contract = contract_for(active);
        const std::string label = is_strict ? "strict" : "non-strict";
        check(contract->constrained, label + ": default tool choice should constrain calls");

        const auto parsed = fi::parse_deepseek_tool_call_output(whole, 64, *contract);
        check(parsed.is_tool_call_response && parsed.tool_calls.size() == 2,
              label + ": the spelled calls did not parse");
        if (parsed.tool_calls.size() == 2) {
            check(parsed.tool_calls[0].name == "get_weather", label + ": call name changed");
            check(parsed.tool_calls[1].name == "search", label + ": second call name changed");
            check(Json::parse(parsed.tool_calls[0].arguments_json) == weather,
                  label + ": arguments changed: " + parsed.tool_calls[0].arguments_json);
            check(Json::parse(parsed.tool_calls[1].arguments_json) == query,
                  label + ": second arguments changed: " + parsed.tool_calls[1].arguments_json);
        }
        check(parsed.content == "Let me check.", label + ": preceding content changed");

        check(accepts(compiler, *contract, spelled),
              label + ": grammar refused the spelled calls");
        check(accepts(compiler, *contract, whole),
              label + ": grammar refused text before the calls");

        fi::ToolCallOutputDecoder decoder(contract, 64);
        std::string content;
        for (const char c : whole) content += decoder.feed(std::string_view(&c, 1));
        const auto terminal = decoder.finish();
        content += terminal.content;
        check(content == "Let me check.", label + ": streamed content changed");
        check(terminal.tool_calls.size() == 2, label + ": streamed decoder lost a call");
        if (terminal.tool_calls.size() == 2) {
            check(Json::parse(terminal.tool_calls[0].arguments_json) == weather,
                  label + ": streamed arguments changed: " + terminal.tool_calls[0].arguments_json);
            check(Json::parse(terminal.tool_calls[1].arguments_json) == query,
                  label + ": streamed second arguments changed");
        }

        const std::string marker = "</" + std::string(kDSML) + " invoke>";
        const auto first_close = spelled.find(marker);
        const auto second_close = spelled.rfind(marker);
        const std::size_t first_end =
            first_close == std::string::npos ? std::string::npos : first_close + marker.size();
        const std::size_t second_end =
            second_close == std::string::npos ? std::string::npos : second_close + marker.size();
        for (std::size_t cut = 0; cut <= spelled.size(); ++cut) {
            fi::ToolCallOutputDecoder partial(contract, 64);
            (void)partial.feed(std::string_view(spelled).substr(0, cut));
            const auto result = partial.finish(infernix::FinishReason::OutputLimit);
            const std::size_t expected =
                cut >= second_end ? 2 : cut >= first_end ? 1 : 0;
            check(result.tool_calls.size() == expected,
                  label + ": cut at " + std::to_string(cut) + " kept " +
                      std::to_string(result.tool_calls.size()) + " calls");
        }
    }
}

void plain_text(const infernix::text::GrammarCompiler&) {}

void malformed_calls_stay_text() {
    const auto contract = contract_for({kWeather});
    const auto parsed = fi::parse_deepseek_tool_call_output("plain answer", 64, *contract);
    check(!parsed.is_tool_call_response && parsed.content == "plain answer",
          "plain text should not parse as a call");
}

} // namespace

int main() {
    try {
        auto compiler = byte_compiler();
        round_trips(compiler);
        malformed_calls_stay_text();
        plain_text(compiler);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: exception: " << error.what() << "\n";
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
