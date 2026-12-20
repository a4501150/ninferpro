#include "models/registry.h"

#include "artifact/reader.h"
#include "artifact/schema.h"
#include "models/glm5_next/load.h"
#include "models/glm5_next/options.h"
#include "models/deepseek_v41/load.h"
#include "models/deepseek_v41/options.h"
#include "models/qwen4/load.h"
#include "models/qwen4/options.h"

#include <stdexcept>
#include <string>

namespace infernix::models {

Architecture detect_artifact_architecture(const std::filesystem::path& artifact) {
    const artifact::Reader reader(artifact);
    if (models::qwen4::is_qwen4(reader)) { return Architecture::Qwen4; }
    if (models::glm5_next::is_glm5_next(reader)) { return Architecture::Glm5Next; }
    if (models::deepseek_v41::is_deepseek_v41(reader)) { return Architecture::DeepSeekV41; }
    throw artifact::ArtifactError("unsupported model architecture in " + artifact.string());
}

Architecture resolve_architecture(std::string_view architecture, std::string_view model_type) {
    if ((architecture == "Qwen4ForCausalLM" && model_type == "qwen4_text") ||
        (architecture == "Qwen4ExpForCausalLM" && model_type == "qwen4_exp_text") ||
        (architecture == "Qwen4MoeForCausalLM" && model_type == "qwen4_moe_text")) {
        return Architecture::Qwen4;
    }
    if (architecture == "Glm5NextForCausalLM" && model_type == "glm5_next_text") {
        return Architecture::Glm5Next;
    }
    if (architecture == "DeepseekV41ForCausalLM" && model_type == "deepseek_v41_text") {
        return Architecture::DeepSeekV41;
    }
    throw std::invalid_argument("unsupported architecture/config pair " +
                                std::string(architecture) + "/" + std::string(model_type));
}

const runtime::FamilyOptionRules& family_option_rules(Architecture architecture) {
    switch (architecture) {
    case Architecture::Qwen4:
        return qwen4::option_rules();
    case Architecture::Glm5Next:
        return glm5_next::option_rules();
    case Architecture::DeepSeekV41:
        return deepseek_v41::option_rules();
    }
    throw std::invalid_argument("unknown model architecture");
}

std::string_view architecture_name(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen4:
        return "Qwen4ForCausalLM";
    case Architecture::Glm5Next:
        return "Glm5NextForCausalLM";
    case Architecture::DeepSeekV41:
        return "DeepseekV41ForCausalLM";
    }
    return {};
}

} // namespace infernix::models
