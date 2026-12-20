#pragma once

// Shared XML tool-call grammar compiler composed by model families with their ToolGrammarDialect.

#include "models/common/frontend/tool_contract.h"
#include "text/grammar.h"

#include <memory>
#include <optional>
#include <string_view>

namespace infernix::models::common::frontend {

struct ToolGrammarDialect {
    std::string_view cache_key;
    std::string_view call_open;
    std::string_view tool_prefix;
    std::string_view tool_name_suffix;
    std::string_view tool_close;
    std::string_view next_call_prefix;
    // Optional closer emitted after the last call of a block (empty: each call closes itself).
    std::string_view calls_close;
    // Underlying xgrammar::JSONFormat enum value for the family's XML argument schema codec.
    int xml_json_format = 0;
};

[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                     const ToolGrammarDialect& dialect, std::string_view reasoning_close,
                     std::string_view continuation,
                     const std::optional<OutputConstraint>& body = {});

} // namespace infernix::models::common::frontend
