#include "models/offload/cpu_offload_policy.h"

#include "runtime/engine/cpu_offload_spec.h"

#include <algorithm>
#include <cstdio>
#include <thread>

namespace infernix::models::offload {

std::string ResolvedCpuOffload::describe() const {
    if (!enabled()) { return "CPU expert offload: disabled"; }
    char share_buf[128];
    if (wide_share_from > 0 && wide_share != pcie_share) {
        std::snprintf(share_buf, sizeof(share_buf), "%d/256 narrow, %d/256 from %d cols",
                      pcie_share, wide_share, wide_share_from);
    } else {
        std::snprintf(share_buf, sizeof(share_buf), "%d/256", pcie_share);
    }
    char line[256];
    std::snprintf(line, sizeof(line),
                  "CPU expert offload: %u workers, %u jobs/layer, PCIe share %s",
                  workers, jobs, share_buf);
    return line;
}

ResolvedCpuOffload resolve_cpu_offload(const CpuOffloadConfig& config,
                                       std::uint32_t hardware_threads) {
    ResolvedCpuOffload out;
    const std::uint32_t hw =
        hardware_threads > 0 ? hardware_threads : std::max(1U, std::thread::hardware_concurrency());
    out.workers = config.workers == 0 ? 0U : std::min(config.workers, hw);
    out.jobs    = config.jobs == 0 ? 0U : std::min(config.jobs, runtime::kMaxCpuExpertJobs);

    const runtime::CpuPcieShareSpec spec = runtime::parse_cpu_pcie_share_spec(config.pcie_share);
    out.pcie_share                       = spec.narrow_share;
    if (spec.wide_share.has_value()) {
        out.wide_share      = *spec.wide_share;
        out.wide_share_from = spec.wide_share_from.value_or(kDefaultCpuWideShareFrom);
        if (out.wide_share == out.pcie_share) {
            out.wide_share      = 0;
            out.wide_share_from = 0;
        }
    }
    return out;
}

} // namespace infernix::models::offload
