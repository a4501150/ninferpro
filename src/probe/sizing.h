#pragma once

// Internal sizing contract separating artifact inspection from pure recommendation math so unit
// tests can exercise every hardware / reserve / offload scenario deterministically without a GPU
// or model files.

#include "probe/probe.h"

#include <cstdint>
#include <functional>
#include <string>

namespace infernix::probe {

struct DevicePlanMetrics {
    std::uint64_t kv_bytes             = 0;
    std::uint64_t kv_max_bytes         = 0;
    std::uint64_t workspace_bytes      = 0;
    std::uint64_t staging_bytes        = 0;
    std::uint64_t state_bytes          = 0;
    std::uint64_t io_bytes             = 0;
    std::uint64_t draft_bytes          = 0;
    std::uint64_t prefix_bytes         = 0;
    std::uint64_t residency_bytes      = 0;
    std::uint64_t expert_record_stride = 0;
    std::uint64_t expert_frame_bytes   = 0;
    std::uint64_t prefix_slab_bytes    = 0;
    std::uint64_t prefix_image_bytes   = 0;
    std::uint32_t max_frames           = 0;
    std::uint32_t graph_bound          = 0;
    bool elastic_kv                    = false;

    [[nodiscard]] std::uint64_t fixed_other_bytes() const noexcept {
        return workspace_bytes + staging_bytes + state_bytes + io_bytes + draft_bytes +
               prefix_bytes + residency_bytes;
    }

    [[nodiscard]] std::uint64_t fixed_full_kv_bytes() const noexcept {
        return kv_max_bytes + fixed_other_bytes();
    }

    [[nodiscard]] std::uint64_t fixed_startup_bytes() const noexcept {
        return kv_bytes + fixed_other_bytes();
    }
};

struct CandidatePlan {
    std::uint32_t max_context                 = 0;
    std::uint32_t kv_capacity                 = 0;
    std::uint32_t max_concurrency             = 1;
    std::uint32_t prefill_chunk               = 4096;
    std::uint32_t prefill_chunk_beside_decode = 1024;
    KvCacheStorage kv_dtype                   = KvCacheStorage::Int8Group64;
    bool resident_experts                     = false;
    bool prefix_cache                         = true;
    std::uint64_t host_context_bytes          = 0;
};

struct ArtifactSizingInfo {
    ArtifactSummary summary;
    std::string model_path_display;
    std::uint64_t dense_weights_bytes    = 0;
    std::uint64_t expert_banks_bytes     = 0;
    std::uint64_t pinned_other_bytes     = 0;
    std::uint64_t ngram_cache_bytes      = 0;
    std::uint64_t ngram_resident_bytes   = 0;
    std::string resolved_ngram_volume;
    bool ngram_volume_found              = false;
    std::string spec_resolved;
    std::string draft_model_resolved;
    bool lm_head_draft                   = false;
    bool vision_enabled                  = false;
    bool vision_offload                  = false;
    bool supports_elastic_kv             = false;

    std::uint32_t default_max_context_hi  = 262144;
    std::uint32_t default_max_context_mid = 131072;
    std::uint32_t default_max_context_lo  = 65536;
    std::uint32_t default_prefill_hi      = 4096;
    std::uint32_t default_prefill_mid     = 4096;
    std::uint32_t default_prefill_lo      = 2048;

    std::uint32_t default_cpu_workers = 14;
    std::uint32_t default_cpu_jobs    = 16;
    std::string pcie_share_wide       = "128";
    std::string pcie_share_narrow     = "128";
};

using DevicePlanCallback = std::function<DevicePlanMetrics(const CandidatePlan&)>;

// Pure recommendation engine operating on measured/synthetic hardware and artifact sizing info.
[[nodiscard]] ProbeResult recommend_from_sizing(const HardwareProbe& hardware,
                                                const ProbeRequest& request,
                                                const ArtifactSizingInfo& info,
                                                const DevicePlanCallback& plan_device);

// Opens `request.artifact_path`, runs the exact family `plan_load` + `Program::plan_device`, and
// delegates recommendation to `recommend_from_sizing`.
[[nodiscard]] ProbeResult probe_artifact_and_recommend(const HardwareProbe& hardware,
                                                       const ProbeRequest& request);

} // namespace infernix::probe
