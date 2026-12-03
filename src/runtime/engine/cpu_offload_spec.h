#pragma once

// The --cpu-pcie-share grammar and CPU offload option bounds, independent of any model: serve,
// the CLI and the Engine refuse malformed CPU offload settings before an artifact is opened, and
// src/models/offload/cpu_offload_policy.h resolves them into runtime worker, job and share values.

#include <cstdint>
#include <optional>
#include <string>

namespace infernix::runtime {

inline constexpr std::uint32_t kMaxCpuExpertWorkers = 256;
inline constexpr std::uint32_t kMaxCpuExpertJobs    = 512;
inline constexpr std::int32_t kCpuPcieShareScale    = 256;
inline constexpr std::int32_t kMinCpuWideShareFrom  = 2;
inline constexpr std::int32_t kMaxCpuWideShareFrom  = 64;

// The --cpu-pcie-share spec: the share of a decode/verify call's host-memory misses kept on PCIe
// staging (the rest go to the CPU expert team, up to --cpu-expert-jobs):
//
//     --cpu-pcie-share auto            centralized link-tier and format-aware default
//     --cpu-pcie-share 104             104/256 (~40.6 %) on PCIe at every decode width
//     --cpu-pcie-share 41%             41 % (rounded to nearest 256th) at every decode width
//     --cpu-pcie-share 128,104         128/256 narrow, 104/256 wide (family default threshold)
//     --cpu-pcie-share 128,104@4       128/256 for T < 4 columns, 104/256 for T >= 4 columns
//     --cpu-pcie-share 50%,40.6%@4     percentage form of the same narrow/wide split
//     --cpu-pcie-share 0  /  0%        0 on PCIe (all misses to CPU up to --cpu-expert-jobs)
//     --cpu-pcie-share 256 / 100%      all misses kept on PCIe (none to CPU)
//
// Throws std::invalid_argument with the reason on malformed inputs.
struct CpuPcieShareSpec {
    bool is_auto                   = true;
    std::int32_t narrow_share      = 0; // 0..256 (256ths of misses kept on PCIe)
    std::optional<std::int32_t> wide_share;      // 0..256 when narrow,wide[@from] is given
    std::optional<std::int32_t> wide_share_from; // [2, 64] when @from is given
};

[[nodiscard]] CpuPcieShareSpec parse_cpu_pcie_share_spec(const std::string& text);

} // namespace infernix::runtime
