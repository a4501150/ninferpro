#include "models/deepseek_v41/frontend/tool_grammar.h"

#include "models/common/frontend/tool_grammar.h"
#include "models/deepseek_v41/frontend/tool_call_parser.h"
#include "json_schema_converter.h"

namespace infernix::models::deepseek_v41::frontend {
namespace {

constexpr common::frontend::ToolGrammarDialect kDeepSeekToolGrammarDialect{
    .cache_key        = "deepseek_v41_tools",
    .call_open        = kToolOpen,
    .tool_prefix      = "\n<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke name=\"",
    .tool_name_suffix = "\">\n",
    .tool_close       = "\n</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke>",
    .next_call_prefix = "",
    .calls_close      = "\n</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>",
    .xml_json_format  = static_cast<int>(xgrammar::JSONFormat::kDeepSeekV41XML),
};

} // namespace

std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler,
                     const common::frontend::ToolCallOutputContract& contract,
                     std::string_view reasoning_close, std::string_view continuation,
                     const std::optional<OutputConstraint>& body) {
    return common::frontend::compile_tool_grammar(compiler, contract,
                                                  kDeepSeekToolGrammarDialect, reasoning_close,
                                                  continuation, body);
}

} // namespace infernix::models::deepseek_v41::frontend
