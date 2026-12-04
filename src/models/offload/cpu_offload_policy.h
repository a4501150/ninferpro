#pragma once

// Explicit CPU expert offload resolution for offloaded MoE families
// (docs/maintainer/moe-offload-design.md §5.5-§5.6).

#include <cstdint>
#include <string>

namespace infernix::models::offload {

inline constexpr std::int32_t kDefaultCpuWideShareFrom = 4;

// Explicit CPU offload settings forwarded from EngineOptions.
struct CpuOffloadConfig {
    std::uint32_t workers  = 14;
    std::uint32_t jobs     = 16;
    std::string pcie_share = "128";
};

struct ResolvedCpuOffload {
    std::uint32_t workers        = 0; // 0 disables the CPU miss service
    std::uint32_t jobs           = 0; // 0 disables the CPU miss service
    std::int32_t pcie_share      = 0; // 0..256 (256ths of host-memory misses kept on PCIe)
    std::int32_t wide_share      = 0; // 0..256 when wide_share_from > 0
    std::int32_t wide_share_from = 0; // 0: pcie_share applies at every width

    [[nodiscard]] bool enabled() const noexcept { return workers > 0 && jobs > 0; }
    [[nodiscard]] std::string describe() const;
};

// Resolves explicit worker count (clamped to host hardware threads), per-layer CPU job cap,
// and narrow/wide PCIe link share spec. `hardware_threads == 0` queries std::thread::hardware_concurrency().
[[nodiscard]] ResolvedCpuOffload resolve_cpu_offload(const CpuOffloadConfig& config,
                                                     std::uint32_t hardware_threads = 0);

} // namespace infernix::models::offload
