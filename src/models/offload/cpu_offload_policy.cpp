#include "models/offload/cpu_offload_policy.h"

#include "runtime/engine/cpu_offload_spec.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <thread>

namespace infernix::models::offload {

std::string ResolvedCpuOffload::describe() const {
    if (!enabled()) {
        return std::string("CPU expert offload: disabled (") +
               (manual_workers || manual_jobs ? "manual" : "auto") + ")";
    }
    char share_buf[128];
    if (wide_share_from > 0 && wide_share != pcie_share) {
        std::snprintf(share_buf, sizeof(share_buf), "%d/256 narrow, %d/256 from %d cols",
                      pcie_share, wide_share, wide_share_from);
    } else {
        std::snprintf(share_buf, sizeof(share_buf), "%d/256", pcie_share);
    }
    char link_buf[64] = "";
    if (!manual_share && link_bytes_per_second > 0.0) {
        std::snprintf(link_buf, sizeof(link_buf), ", %s link %.1f GB/s",
                      fast_link ? "fast" : "narrow", link_bytes_per_second / 1e9);
    }
    char line[320];
    std::snprintf(line, sizeof(line),
                  "CPU expert offload: %u workers (%s), %u jobs/layer (%s), PCIe share %s (%s%s)",
                  workers, manual_workers ? "manual" : "auto", jobs, manual_jobs ? "manual" : "auto",
                  share_buf, manual_share ? "manual" : "auto", link_buf);
    return line;
}

ResolvedCpuOffload resolve_cpu_offload(const CpuOffloadConfig& config,
                                       const CpuOffloadProfile& profile,
                                       CpuExpertFormat format,
                                       double link_bytes_per_second,
                                       std::uint32_t hardware_threads) {
    ResolvedCpuOffload out;
    out.link_bytes_per_second = link_bytes_per_second;
    out.fast_link             = link_bytes_per_second >= kFastLinkBytesPerSecond;

    if (config.workers.is_unset()) {
        throw std::invalid_argument("CPU offload workers policy must not be Unset");
    }
    if (config.jobs.is_unset()) {
        throw std::invalid_argument("CPU offload jobs policy must not be Unset");
    }
    if (config.pcie_share.is_unset()) {
        throw std::invalid_argument("CPU offload pcie_share policy must not be Unset");
    }

    const std::uint32_t hw =
        hardware_threads > 0 ? hardware_threads : std::max(1U, std::thread::hardware_concurrency());
    const bool ggml_like = format == CpuExpertFormat::Ggml || format == CpuExpertFormat::Fp8Block;

    out.manual_workers = config.workers.is_explicit();
    const std::uint32_t requested_workers =
        config.workers.value_or(ggml_like ? profile.default_ggml_workers : profile.default_workers);
    out.workers = requested_workers == 0 ? 0U : std::min(requested_workers, hw);

    out.manual_jobs = config.jobs.is_explicit();
    const std::uint32_t requested_jobs = config.jobs.value_or(profile.default_jobs);
    out.jobs = requested_jobs == 0 ? 0U : std::min(requested_jobs, runtime::kMaxCpuExpertJobs);

    if (config.pcie_share.is_explicit()) {
        const runtime::CpuPcieShareSpec spec = runtime::parse_cpu_pcie_share_spec(config.pcie_share.resolved());
        if (!spec.is_auto) {
            out.manual_share = true;
            out.pcie_share   = spec.narrow_share;
            if (spec.wide_share.has_value()) {
                out.wide_share      = *spec.wide_share;
                out.wide_share_from = spec.wide_share_from.value_or(profile.default_wide_from);
                if (out.wide_share == out.pcie_share) {
                    out.wide_share      = 0;
                    out.wide_share_from = 0;
                }
            }
            return out;
        }
    }

    out.manual_share = false;
    const std::int32_t narrow =
        out.fast_link ? (ggml_like ? profile.fast_ggml_narrow : profile.fast_nvfp4_narrow)
                      : (ggml_like ? profile.slow_ggml_narrow : profile.slow_nvfp4_narrow);
    const std::int32_t wide =
        out.fast_link ? (ggml_like ? profile.fast_ggml_wide : profile.fast_nvfp4_wide)
                      : (ggml_like ? profile.slow_ggml_wide : profile.slow_nvfp4_wide);
    out.pcie_share = std::clamp(narrow, 0, runtime::kCpuPcieShareScale);
    if (wide != narrow && profile.default_wide_from > 0) {
        out.wide_share      = std::clamp(wide, 0, runtime::kCpuPcieShareScale);
        out.wide_share_from = profile.default_wide_from;
    }
    return out;
}

} // namespace infernix::models::offload
