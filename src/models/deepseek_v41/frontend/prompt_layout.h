#pragma once

#include "models/common/frontend/chat_template.h"

#include <span>
#include <string_view>

namespace infernix::models::deepseek_v41::frontend {

inline constexpr std::string_view kCanonicalReasoningCloseSerialization = "\x3c/think\x3e";

[[nodiscard]] common::frontend::PromptLayout
inspect_prompt_layout(const text::TemplateOutput& output,
                      std::span<const common::frontend::Modality> media);

} // namespace infernix::models::deepseek_v41::frontend
