#include "models/glm5_next/instance.h"
#include "models/deepseek_v41/instance.h"
#include "models/qwen4/instance.h"
#include "models/registry.h"

#include <stdexcept>

namespace infernix::models {

runtime::ConstructedBackend
construct_engine_backend(Architecture architecture, EngineOptions& options, DeviceContext& device) {
    switch (architecture) {
    case Architecture::Qwen4:
        return runtime::construct_qwen4_backend(options, device);
    case Architecture::Glm5Next:
        return runtime::construct_glm5_next_backend(options, device);
    case Architecture::DeepSeekV41:
        return runtime::construct_deepseek_v41_backend(options, device);
    }
    throw std::invalid_argument("unknown model architecture");
}

} // namespace infernix::models
