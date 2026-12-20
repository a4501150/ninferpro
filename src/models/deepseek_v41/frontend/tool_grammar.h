#pragma once

#include "models/common/frontend/tool_contract.h"
#include "text/grammar.h"

namespace infernix::models::deepseek_v41::frontend {
[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler,
                     const common::frontend::ToolCallOutputContract& contract,
                     std::string_view reasoning_close, std::string_view continuation,
                     const std::optional<OutputConstraint>& body = {});
} // namespace infernix::models::deepseek_v41::frontend
