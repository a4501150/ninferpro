#pragma once

// Centralized CPU expert offload policy for offloaded MoE families
// (docs/maintainer/moe-offload-design.md §5.5-§5.6).
//
// Model-independent: families pass their plain-data defaults (CpuOffloadProfile), bank format
// class, measured host-to-device PCIe link speed and any manual overrides from EngineOptions
// (CpuOffloadConfig). Resolution runs once at startup with zero hot-path overhead.

#include "infernix/types.h"

#include <cstdint>
#include <string>

namespace infernix::models::offload {

// Host-to-device PCIe link threshold separating fast x16 links (e.g. PCIe 5.0 x16 at ~58 GB/s)
// from narrower links (e.g. PCIe 5.0 x8 / Gen4 x16 at ~27 GB/s).
inline constexpr double kFastLinkBytesPerSecond = 40.0e9;

enum class CpuExpertFormat : std::uint8_t {
    Nvfp4W4A16,
    Nvfp4W4A4,
    Ggml,
    Fp8Block,
};

// User/TOML/CLI overrides forwarded from EngineOptions (Automatic selects link-tier + format policy).
struct CpuOffloadConfig {
    PolicyValue<std::uint32_t> workers = PolicyValue<std::uint32_t>::automatic();
    PolicyValue<std::uint32_t> jobs    = PolicyValue<std::uint32_t>::automatic();
    PolicyValue<std::string> pcie_share = PolicyValue<std::string>::automatic();
};

// Family-supplied automatic defaults (zero-cost plain data).
struct CpuOffloadProfile {
    std::uint32_t default_workers      = 14;
    std::uint32_t default_ggml_workers = 14;
    std::uint32_t default_jobs         = 16;
    std::int32_t default_wide_from     = 4;
    // Fast-link (>= 40 GB/s) auto PCIe link shares in 256ths (narrow, wide).
    std::int32_t fast_nvfp4_narrow = 128;
    std::int32_t fast_nvfp4_wide   = 120;
    std::int32_t fast_ggml_narrow  = 128;
    std::int32_t fast_ggml_wide    = 104;
    // Narrow-link (< 40 GB/s) auto PCIe link shares in 256ths (narrow, wide).
    std::int32_t slow_nvfp4_narrow = 128;
    std::int32_t slow_nvfp4_wide   = 64;
    std::int32_t slow_ggml_narrow  = 128;
    std::int32_t slow_ggml_wide    = 64;
};

struct ResolvedCpuOffload {
    std::uint32_t workers        = 0; // 0 disables the CPU miss service
    std::uint32_t jobs           = 0; // 0 disables the CPU miss service
    std::int32_t pcie_share      = 0; // 0..256 (256ths of host-memory misses kept on PCIe)
    std::int32_t wide_share      = 0; // 0..256 when wide_share_from > 0
    std::int32_t wide_share_from = 0; // 0: pcie_share applies at every width
    bool manual_workers          = false;
    bool manual_jobs             = false;
    bool manual_share            = false;
    bool fast_link               = false;
    double link_bytes_per_second = 0.0;

    [[nodiscard]] bool enabled() const noexcept { return workers > 0 && jobs > 0; }
    [[nodiscard]] std::string describe() const;
};

// Resolves worker count, per-layer CPU job cap and narrow/wide PCIe link shares from `config`
// (manual overrides) and `profile` (automatic defaults for `format` and `link_bytes_per_second`).
// `hardware_threads == 0` queries std::thread::hardware_concurrency().
[[nodiscard]] ResolvedCpuOffload resolve_cpu_offload(const CpuOffloadConfig& config,
                                                     const CpuOffloadProfile& profile,
                                                     CpuExpertFormat format,
                                                     double link_bytes_per_second,
                                                     std::uint32_t hardware_threads = 0);

} // namespace infernix::models::offload
