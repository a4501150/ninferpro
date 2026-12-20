#pragma once

#include <filesystem>
#include <string_view>

namespace infernix {
struct DeviceContext;
struct EngineOptions;
} // namespace infernix

namespace infernix::runtime {
struct FamilyOptionRules;
struct ConstructedBackend;
} // namespace infernix::runtime

// The only shared entry points that name the model families: the artifact probe, each family's
// option rules, and its Engine backend. Startup only.
namespace infernix::models {

enum class Architecture { Qwen4, Glm5Next, DeepSeekV41 };

inline constexpr Architecture kDefaultArchitecture = Architecture::Glm5Next;

[[nodiscard]] Architecture resolve_architecture(std::string_view architecture,
                                                std::string_view model_type);
[[nodiscard]] std::string_view architecture_name(Architecture architecture) noexcept;

// Probes the artifact's text component and returns its model family; throws on unreadable or
// unsupported artifacts.
[[nodiscard]] Architecture detect_artifact_architecture(const std::filesystem::path& artifact);

[[nodiscard]] const runtime::FamilyOptionRules& family_option_rules(Architecture architecture);

// Loads the artifact and builds the family's Engine backend for the options' purpose; the family
// may resolve further options (they are updated in place).
[[nodiscard]] runtime::ConstructedBackend
construct_engine_backend(Architecture architecture, EngineOptions& options, DeviceContext& device);

} // namespace infernix::models
