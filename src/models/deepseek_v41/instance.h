#pragma once

// The DeepSeek-V4.1 model instance behind the public Engine: its resident model, native
// parameters, frontend and Program. The Engine drives it with the common EngineCore over the
// HybridResourceManager surface.

#include "infernix/types.h"
#include "models/deepseek_v41/execution/parameters.h"
#include "models/deepseek_v41/model.h"
#include "models/deepseek_v41/program/program.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/engine_backend.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace infernix {
struct DeviceContext;
}

namespace infernix::runtime {

struct DeepSeekV41Instance {
    using ModelContract = models::deepseek_v41::RuntimeTypes;

    std::unique_ptr<models::deepseek_v41::Model> model;
    const models::deepseek_v41::execution::Parameters parameters;
    models::deepseek_v41::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::deepseek_v41::Program> program;

    DeepSeekV41Instance(std::unique_ptr<models::deepseek_v41::Model> model,
                        const EngineOptions& options);
    ~DeepSeekV41Instance();
    DeepSeekV41Instance(const DeepSeekV41Instance&)            = delete;
    DeepSeekV41Instance& operator=(const DeepSeekV41Instance&) = delete;

    [[nodiscard]] ExpertPlacementReport expert_placement_status() const;
    [[nodiscard]] bool request_expert_placement(const ExpertPlacementSwitch& request,
                                                std::string* error = nullptr);
    [[nodiscard]] bool export_expert_placement_csv(std::string* csv, std::string* error = nullptr);
    [[nodiscard]] ExpertPlacementPreview
    preview_expert_placement(const std::string& experts_spec,
                             const ExpertPlacementReport& now) const;

    [[nodiscard]] std::string prefix_cache_save_notice(const EngineOptions& options) const;
    [[nodiscard]] std::optional<PrefixCacheSave> prefix_cache_shutdown_save() const;
};

[[nodiscard]] ConstructedBackend construct_deepseek_v41_backend(EngineOptions& options,
                                                                DeviceContext& device);

[[nodiscard]] std::unique_ptr<DeepSeekV41Instance>
construct_deepseek_v41_instance(const EngineOptions& options, DeviceContext& device);

} // namespace infernix::runtime
