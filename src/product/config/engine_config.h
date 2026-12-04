#pragma once

// Shared engine configuration core for `infernix` (CLI) and `infernix-serve` (HTTP server).
//
// Both binaries parse CLI flags and `--config FILE` TOML files through the exact same option
// table, parsers, strict fail-fast required-parameter validation, and EngineOptions builder.
// Core execution, memory, and offload parameters never fall back to hidden magic defaults:
// callers must pass an explicit value or an explicit `"auto"` where an automatic policy exists.

#include "infernix/types.h"
#include "product/config/config_file.h"
#include "product/logging/logging.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::product {

// Non-nullable expert-state persistence mode (`--expert-state FILE|off`).
enum class ExpertStateMode : std::uint8_t {
    Default,  // <artifact>.expert-state
    Off,      // cold start, no file read or written
    Explicit, // caller-supplied path
};

// Shared engine options accepted by both `infernix` and `infernix-serve` (CLI and TOML).
struct EngineConfig {
    std::string artifact_path;
    std::filesystem::path chat_template_path;
    std::filesystem::path ngram_volume_path;
    NgramResidency ngram_residency = NgramResidency::Unset;

    ExpertStateMode expert_state_mode = ExpertStateMode::Default;
    std::filesystem::path expert_state_path;
    std::filesystem::path expert_stripe_path;

    float rope_yarn_factor       = 1.0F;
    std::uint32_t max_context    = 8192;
    KvCapacityPolicy kv_capacity = KvCapacityPolicy::unset();
    PolicyValue<std::size_t> vram_headroom_bytes = PolicyValue<std::size_t>::automatic();
    bool vram_past_budget                        = false;
    std::uint32_t expert_tail_skip               = 0;
    bool expert_swap                             = true;
    bool prefill_expert_stream                   = true;
    PolicyValue<std::uint32_t> prefill_chunk     = PolicyValue<std::uint32_t>::unset();
    std::uint32_t prefill_split_workspace_mib    = kDefaultPrefillSplitWorkspaceMiB;
    int device                                   = 0;

    std::uint64_t ram_headroom_bytes           = kDefaultRamHeadroomBytes;
    PolicyValue<std::uint64_t> expert_ram_bytes = PolicyValue<std::uint64_t>::automatic();
    PolicyValue<std::uint64_t> expert_pin_bytes = PolicyValue<std::uint64_t>::automatic();
    PolicyValue<std::string> experts            = PolicyValue<std::string>::unset();
    std::filesystem::path expert_placement;
    PolicyValue<std::uint32_t> cpu_expert_workers = PolicyValue<std::uint32_t>::unset();
    PolicyValue<std::uint32_t> cpu_expert_jobs    = PolicyValue<std::uint32_t>::unset();
    PolicyValue<std::string> cpu_pcie_share       = PolicyValue<std::string>::unset();

    KvCacheStorage kv_cache  = KvCacheStorage::Int8Group64;
    LogitsDtype logits_dtype = LogitsDtype::FP32;
    SpeculativeOptions speculative;
    bool enable_vision                     = false;
    VisionOffload vision_offload           = VisionOffload::Unset;
    std::uint32_t vision_max_merged_tokens = 32768;
    bool use_cuda_graph                    = true;

    std::optional<bool> enable_thinking;
    ReasoningLoopAction reasoning_loop = ReasoningLoopAction::Off;
    SamplingOverrides sampling_overrides;
    bool greedy            = false;
    LogLevel log_level     = LogLevel::Info;

    // Tracks explicit caller presence for required scalar parameters (fail-fast validation).
    struct RequiredPresence {
        bool kv_dtype     = false;
        bool max_context  = false;
        bool spec         = false;
        bool draft_tokens = false;
        bool vision       = false;
    } required;
};

// Shared parsing utilities reused by serve-only and cli-only parsers.
[[nodiscard]] int parse_nonnegative_int(const char* text, const char* label);
[[nodiscard]] std::uint64_t parse_u64(const char* text, const char* label);
[[nodiscard]] std::uint32_t parse_u32(const char* text, const char* label, bool allow_zero = false);
[[nodiscard]] float parse_float_in(const char* text, const char* label, float minimum, float maximum);
[[nodiscard]] KvCacheStorage parse_kv_dtype(std::string_view text);
[[nodiscard]] KvCapacityPolicy parse_kv_capacity(const char* text);
[[nodiscard]] PolicyValue<std::size_t> parse_vram_headroom(const char* text);
[[nodiscard]] PolicyValue<std::uint32_t> parse_prefill_chunk_policy(const char* text, const char* flag);
[[nodiscard]] PolicyValue<std::size_t> parse_host_context_mib_policy(const char* text);

// Lookup in the shared engine option table (returns nullptr for binary-specific flags).
[[nodiscard]] const ConfigOption* find_engine_config_option(std::string_view name) noexcept;

// Attempts to parse `arg` into `config`. Returns true when `arg` is a shared engine option.
// `require_value` returns the option's value argument or throws if missing.
[[nodiscard]] bool parse_engine_config_option(
    EngineConfig& config, std::string_view arg,
    const std::function<const char*(const char*)>& require_value);

// Checks all shared required core parameters and appends any missing CLI flag names to `missing`.
// Also validates cross-option constraints on shared engine fields.
void collect_missing_engine_config(const EngineConfig& config, std::vector<std::string>& missing);
void validate_engine_config_constraints(EngineConfig& config);

// Throws std::invalid_argument naming every missing required flag when `missing` is non-empty.
void throw_if_missing_required(const std::vector<std::string>& missing);

// Copies every shared field from `config` into `out` (the single builder shared by CLI and Serve).
void apply_engine_config(EngineOptions& out, const EngineConfig& config);

} // namespace infernix::product
