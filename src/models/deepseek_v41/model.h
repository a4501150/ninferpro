#pragma once

#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "core/weight_view.h"
#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/frontend/resources.h"
#include "models/deepseek_v41/weights.h"
#include "models/offload/expert_store.h"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct InstanceInfo {
    std::string name;
    std::string metadata_json;
    std::string provenance_json;
    artifact::ArtifactId artifact_id{};
    std::optional<artifact::ArtifactId> draft_artifact_id;
};

struct ExpertBank {
    ExpertBankPlanes planes;
};

class LoadPlan;

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&)                 = delete;
    Model& operator=(Model&&)      = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const LoadOptions& options() const noexcept { return options_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }
    [[nodiscard]] std::span<const ExpertBank> expert_banks() const noexcept { return banks_; }
    [[nodiscard]] std::span<const ExpertBank> dspark_expert_banks() const noexcept {
        return dspark_banks_;
    }
    [[nodiscard]] const std::optional<offload::ExpertStore>& expert_store() const noexcept { return expert_store_; }
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

private:
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
    Model(Config config, LoadOptions options, TextWeights weights, std::vector<BoundWeight> bound,
          std::vector<ExpertBank> banks, std::vector<ExpertBank> dspark_banks,
          FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing,
          std::optional<offload::ExpertStore> expert_store,
          std::optional<artifact::MaterializedArtifact> draft_backing);

    artifact::MaterializedArtifact backing_;
    std::optional<artifact::MaterializedArtifact> draft_backing_;
    std::optional<offload::ExpertStore> expert_store_;
    Config config_;
    LoadOptions options_;
    TextWeights weights_;
    std::vector<BoundWeight> bound_;
    std::vector<ExpertBank> banks_;
    std::vector<ExpertBank> dspark_banks_;
    FrontendResources resources_;
    InstanceInfo info_;
};

} // namespace infernix::models::deepseek_v41
