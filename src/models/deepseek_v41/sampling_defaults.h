#pragma once

#include "infernix/types.h"

namespace infernix::models::deepseek_v41 {

// DeepSeek-V4.1's reference sampling: temperature 1.0, no nucleus/top-k filter.
[[nodiscard]] inline ModelSamplingDefaults default_sampling() {
    const SamplingPreset preset{.temperature       = 1.0F,
                                .top_k             = 0,
                                .top_p             = 1.0F,
                                .min_p             = 0.0F,
                                .presence_penalty  = 0.0F,
                                .frequency_penalty = 0.0F};
    return {.thinking = preset, .non_thinking = preset};
}

} // namespace infernix::models::deepseek_v41
