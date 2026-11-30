#pragma once

#include "models/common/frontend/chat_template.h"

namespace infernix::models::qwen_common::frontend {

inline constexpr std::string_view kCanonicalReasoningCloseSerialization = "\n</think>\n\n";

using common::frontend::MessageLayout;
using common::frontend::Modality;
using common::frontend::PromptLayout;
using common::frontend::source_boundary;
using common::frontend::unique_output_region;

[[nodiscard]] PromptLayout inspect_prompt_layout(const text::TemplateOutput& rendered,
                                                 std::span<const Modality> media);

} // namespace infernix::models::qwen_common::frontend
