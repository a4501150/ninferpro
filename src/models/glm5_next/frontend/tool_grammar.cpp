#include "models/glm5_next/frontend/tool_grammar.h"

#include "models/common/frontend/tool_grammar.h"
#include "json_schema_converter.h"

namespace infernix::models::glm5_next::frontend {
namespace {

constexpr common::frontend::ToolGrammarDialect kGlmToolGrammarDialect{
    .cache_key        = "glm_tools",
    .call_open        = "<tool_call>",
    .tool_prefix      = "",
    .tool_name_suffix = "",
    .tool_close       = "</tool_call>",
    .next_call_prefix = "<tool_call>",
    .xml_json_format  = static_cast<int>(xgrammar::JSONFormat::kGlmXML),
};

} // namespace

std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler,
                     const common::frontend::ToolCallOutputContract& contract,
                     std::string_view reasoning_close, std::string_view continuation,
                     const std::optional<OutputConstraint>& body) {
    return common::frontend::compile_tool_grammar(compiler, contract, kGlmToolGrammarDialect,
                                                  reasoning_close, continuation, body);
}

} // namespace infernix::models::glm5_next::frontend
