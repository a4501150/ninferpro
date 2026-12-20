#pragma once

// Hardware probing and static TOML profile sizing (libinfernix_probe.so).
//
// Shared by `infernix probe` and `infernix-monitor probe`. Performs triggered real-CUDA hardware
// measurements (GPU VRAM, display state, host RAM, CPU threads, pinned H2D PCIe bandwidth) and
// dry-run artifact planning using the engine's own load/device planners to emit a ready-to-use
// static TOML profile.

#include "core/vram_budget.h"
#include "infernix/types.h"

#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::probe {

struct ActiveGpuProcess {
    std::uint32_t pid             = 0;
    std::string name;
    std::uint64_t used_vram_bytes = 0; // 0 when unavailable
    bool vram_known               = false;
    bool has_graphics             = false; // true when process also holds a graphics context (C+G)
};

class DeviceBusyError : public std::runtime_error {
public:
    DeviceBusyError(int device, std::vector<ActiveGpuProcess> processes, std::string message)
        : std::runtime_error(std::move(message)), device_(device),
          processes_(std::move(processes)) {}

    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] const std::vector<ActiveGpuProcess>& processes() const noexcept {
        return processes_;
    }

private:
    int device_ = 0;
    std::vector<ActiveGpuProcess> processes_;
};

struct HardwareProbe {
    int device_index            = 0;
    std::string gpu_name;
    int compute_major           = 0;
    int compute_minor           = 0;
    int sm_count                = 0;
    std::uint64_t vram_total    = 0;
    std::uint64_t vram_free     = 0;
    std::uint64_t vram_used     = 0;
    DisplayState display        = DisplayState::Unknown;

    std::uint64_t ram_total     = 0;
    std::uint64_t ram_available = 0;
    std::uint64_t ram_commit    = 0;
    std::uint32_t cpu_threads   = 0;

    // Measured pinned Host -> Device PCIe transfer rate (bytes/sec); 0 when skipped.
    double h2d_bytes_per_second = 0.0;
    bool pcie_measured          = false;
};

struct ProbeRequest {
    std::filesystem::path artifact_path;     // empty: hardware-only probe
    std::filesystem::path draft_model_path;  // optional DFlash2 companion artifact
    std::filesystem::path ngram_volume_path; // optional n-gram volume path
    int device = 0;

    std::optional<KvCacheStorage> kv_dtype; // default: Int8Group64
    std::optional<std::uint32_t> max_context;
    std::optional<std::uint32_t> kv_capacity;
    std::optional<std::uint32_t> max_concurrency;
    std::optional<std::uint32_t> prefill_chunk;
    std::optional<std::uint32_t> prefill_chunk_beside_decode;
    std::optional<std::uint64_t> host_context_mib;
    std::optional<std::uint64_t> vram_headroom_mib;
    std::optional<std::uint64_t> ram_headroom_mib;
    std::optional<bool> vision;
    std::optional<bool> vision_offload;
    std::optional<std::string> spec;            // "auto" | "none" | "mtp" | "dflash2" | "dspark"
    std::optional<std::string> ngram_residency; // "volume" | "ram"

    double reserve_vram_gib = 0.0; // extra VRAM GiB left free for other programs
    double reserve_ram_gib  = 0.0; // extra host RAM GiB left free for other programs

    std::string host = "0.0.0.0";
    int port         = 8000;
    std::string served_model_name;

    bool measure_pcie = true;
    bool allow_busy   = false; // allow probing when another compute workload holds the GPU
};

struct ArtifactSummary {
    std::string family;
    std::string model_name;
    std::uint32_t native_context       = 0;
    std::uint32_t moe_layers           = 0;
    std::uint32_t experts_per_layer    = 0;
    std::uint32_t total_experts        = 0;
    std::uint64_t expert_frame_bytes   = 0;
    std::uint64_t expert_record_stride = 0;
    bool has_vision                    = false;
    bool has_mtp                       = false;
    bool has_proposal_head             = false;
    bool has_ngram_table               = false;
    bool ggml_experts                  = false;
};

struct MemoryLedger {
    // Device (VRAM) ledger
    std::uint64_t dense_weights_bytes     = 0;
    std::uint64_t kv_pool_bytes           = 0;
    std::uint64_t kv_pool_max_bytes       = 0;
    std::uint64_t program_fixed_other     = 0;
    std::uint64_t graph_reserve_bytes     = 0;
    std::uint32_t graph_bound             = 0;
    std::uint64_t vram_headroom_bytes     = 0;
    std::uint64_t vram_user_reserve_bytes = 0;
    std::uint64_t vram_cap_bytes          = 0;
    std::uint64_t expert_vram_bytes       = 0;
    std::uint32_t vram_experts            = 0;
    std::uint32_t vram_percent            = 0;
    std::uint64_t projected_vram_bytes    = 0;

    // Host (RAM) ledger
    std::uint64_t pinned_other_bytes      = 0;
    std::uint64_t later_pinned_bytes      = 0;
    std::uint64_t host_prefix_bytes       = 0;
    std::uint64_t pageable_bytes          = 0;
    std::uint64_t ram_headroom_bytes      = 0;
    std::uint64_t ram_user_reserve_bytes  = 0;
    std::uint64_t expert_ram_bytes        = 0;
    std::uint32_t ram_experts             = 0;
    std::uint32_t ram_percent             = 0;
    std::uint32_t ssd_experts             = 0;
    std::uint32_t ssd_percent             = 0;
    std::uint64_t projected_ram_bytes     = 0;

    // Prefix cache unit metrics
    std::uint64_t prefix_slab_bytes          = 0;
    std::uint64_t prefix_image_bytes         = 0;
    std::uint64_t kv_bytes_per_context       = 0;
    bool elastic_kv                          = false;

    // Sizing caps and uncapped targets (empty reason when uncapped or user-specified)
    std::string vram_cap_reason;
    std::uint32_t kv_capacity_uncapped       = 0;
    std::string kv_capacity_cap_reason;
    std::uint64_t host_prefix_uncapped_bytes = 0;
    std::uint32_t host_prefix_lines          = 0;
    std::string host_prefix_cap_reason;
};

struct RecommendedProfile {
    int device                                = 0;
    std::string model;
    std::string ngram_volume;
    std::string ngram_residency;
    std::string kv_dtype;
    std::uint32_t max_context                 = 0;
    std::uint32_t kv_capacity                 = 0;
    std::uint64_t vram_headroom_mib           = 0;
    std::uint64_t ram_headroom_mib            = 0;
    std::string experts;
    std::uint32_t prefill_chunk               = 0;
    std::uint32_t cpu_expert_workers          = 0;
    std::uint32_t cpu_expert_jobs             = 0;
    std::string cpu_pcie_share;
    std::string spec;
    std::string draft_model;
    std::string draft_tokens;
    bool lm_head_draft                        = false;
    bool vision                               = false;
    std::string vision_offload;

    // [serve] section
    std::string served_model_name;
    std::uint32_t max_concurrency             = 0;
    std::uint32_t prefill_chunk_beside_decode = 0;
    std::uint64_t host_context_mib            = 0;
    bool tolerant_tool_calls                  = true;
    std::string host                          = "0.0.0.0";
    int port                                  = 8000;
};

struct ProbeResult {
    HardwareProbe hardware;
    bool has_artifact = false;
    ArtifactSummary artifact;
    MemoryLedger memory;
    RecommendedProfile profile;
    std::string toml;
    bool fits = true;
    std::vector<std::string> warnings;
    std::vector<std::string> notes;
};

// Queries NVML for active blocking compute processes on `device` without creating a CUDA context
// (excludes lightweight < 1 GiB C+G desktop GUI apps such as browsers and terminals).
[[nodiscard]] std::vector<ActiveGpuProcess> query_active_compute_processes(int device = 0);

// Keeps pure compute (C) processes and heavy C+G processes (>= 1 GiB VRAM).
[[nodiscard]] std::vector<ActiveGpuProcess> filter_blocking_compute_processes(
    const std::vector<ActiveGpuProcess>& processes);

// Formats the user-facing busy-GPU error listing active compute processes and unload guidance.
[[nodiscard]] std::string format_device_busy_message(
    int device, const std::vector<ActiveGpuProcess>& processes);

// Queries live GPU (CUDA + NVML), host RAM, CPU threads, and optionally measures pinned H2D PCIe
// bandwidth (allocates 64 MiB pinned host + 64 MiB device temporarily and frees before returning).
// Throws DeviceBusyError before initializing CUDA if another compute workload is active on
// `device` unless `allow_busy` is true.
[[nodiscard]] HardwareProbe probe_hardware(int device = 0, bool measure_pcie = true,
                                           bool allow_busy = false);

// Runs hardware probe + (when artifact_path is non-empty) exact dry-run artifact planning and
// static profile recommendation.
[[nodiscard]] ProbeResult run_probe(const ProbeRequest& request);

// Formats a ProbeResult as a human-readable report, clean TOML profile, or structured JSON.
[[nodiscard]] std::string format_human_report(const ProbeResult& result);
[[nodiscard]] std::string format_toml(const ProbeResult& result);
[[nodiscard]] nlohmann::json to_json(const ProbeResult& result);

// Shared CLI entry point invoked by both `infernix probe ...` and `infernix-monitor probe ...`.
[[nodiscard]] int run_probe_cli(int argc, char** argv, std::string_view program_name);

} // namespace infernix::probe
