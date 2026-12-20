#pragma once

#include "models/deepseek_v41/model.h"

#include <filesystem>
#include <memory>

namespace infernix::artifact {
class Reader;
}

namespace infernix::models::deepseek_v41 {

class LoadPlan {
public:
    ~LoadPlan();
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const artifact::MaterializationPlan& materialization() const;
    [[nodiscard]] std::uint64_t pinned_expert_bytes() const;
    [[nodiscard]] std::uint64_t device_bytes() const;
    [[nodiscard]] std::uint32_t public_token_count() const;
    void set_host_reserve(std::uint64_t reserve_bytes, std::uint64_t later_pinned_bytes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions);
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
};

[[nodiscard]] bool is_deepseek_v41(const artifact::Reader& reader);

[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {});
[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);
[[nodiscard]] std::unique_ptr<Model> load_model(const std::filesystem::path& path,
                                                LoadOptions options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace infernix::models::deepseek_v41
