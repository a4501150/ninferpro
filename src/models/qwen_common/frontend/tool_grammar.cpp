#include "models/qwen_common/frontend/tool_grammar.h"

#include "models/common/frontend/tool_grammar.h"
#include "json_schema_converter.h"

namespace infernix::models::qwen_common::frontend {
namespace {

constexpr common::frontend::ToolGrammarDialect kQwenToolGrammarDialect{
    .cache_key        = "qwen_tools",
    .call_open        = "<tool_call>",
    .tool_prefix      = "\n<function=",
    .tool_name_suffix = ">\n",
    .tool_close       = "</function>\n</tool_call>",
    .next_call_prefix = "\n<tool_call>",
    .xml_json_format  = static_cast<int>(xgrammar::JSONFormat::kQwenXML),
};

} // namespace

std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler,
                     const common::frontend::ToolCallOutputContract& contract,
                     std::string_view reasoning_close, std::string_view continuation,
                     const std::optional<OutputConstraint>& body) {
    return common::frontend::compile_tool_grammar(compiler, contract, kQwenToolGrammarDialect,
                                                  reasoning_close, continuation, body);
}

} // namespace infernix::models::qwen_common::frontend
