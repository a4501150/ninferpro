#include "probe/sizing.h"

#include "artifact/reader.h"
#include "artifact/schema.h"
#include "core/host_memory.h"
#include "models/glm5_next/load.h"
#include "models/glm5_next/program/program.h"
#include "models/load_options.h"
#include "models/offload/memory_plan.h"
#include "models/qwen4/load.h"
#include "models/qwen4/program/ngram_volume.h"
#include "models/qwen4/program/program.h"
#include "product/config/config_file.h"
#include "runtime/engine/experts_spec.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::probe {
namespace {

constexpr std::uint64_t kMiB                     = 1ULL << 20;
constexpr std::uint64_t kGiB                     = 1ULL << 30;
constexpr std::uint64_t kProgramPinnedAllowance  = 256ULL << 20;
constexpr std::uint64_t kLoadStagingBytes        = 4ULL * (64ULL << 20) + (8ULL << 20);
constexpr std::uint64_t kTierListAllowance       = 1536;
constexpr std::uint32_t kFewFrames               = 2048;
constexpr double kVramCapFraction                = 0.95;
constexpr double kWidePcieThresholdBytesPerSec   = 40.0e9;

std::uint64_t sat_sub(std::uint64_t a, std::uint64_t b) noexcept { return a > b ? a - b : 0; }

std::uint64_t align_up(std::uint64_t value, std::uint64_t align) noexcept {
    if (align == 0) { return value; }
    return ((value + align - 1) / align) * align;
}

std::uint64_t align_down(std::uint64_t value, std::uint64_t align) noexcept {
    if (align == 0) { return value; }
    return (value / align) * align;
}

std::uint64_t with_lock_overhead(std::uint64_t bytes, double fraction) noexcept {
    return bytes + static_cast<std::uint64_t>(std::ceil(static_cast<double>(bytes) * fraction));
}

std::uint64_t gib_to_bytes(double gib) {
    if (!std::isfinite(gib) || gib < 0.0) {
        throw std::invalid_argument("reserve GiB must be a finite non-negative number");
    }
    return static_cast<std::uint64_t>(std::llround(gib * static_cast<double>(kGiB)));
}

std::string kv_dtype_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return "bf16";
    case KvCacheStorage::Int8Group64:
        return "int8";
    case KvCacheStorage::Fp8E4M3Row256:
        return "fp8";
    case KvCacheStorage::Nvfp4Group16:
        return "nvfp4";
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return "k8v4";
    case KvCacheStorage::Vq2:
        return "vq2";
    case KvCacheStorage::Q4KeyVq2Value:
        return "k4v2";
    }
    return "int8";
}

std::string format_gib(std::uint64_t bytes) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / static_cast<double>(kGiB));
    return buf;
}

std::string format_experts_string(std::uint32_t vram_pct, std::uint32_t ram_pct, std::uint32_t ssd_pct) {
    if (vram_pct >= 100) { return "vram=100%"; }
    if (ssd_pct == 0) {
        return "vram=" + std::to_string(vram_pct) + "%,ram=" + std::to_string(ram_pct) + "%";
    }
    return "vram=" + std::to_string(vram_pct) + "%,ram=" + std::to_string(ram_pct) + "%,ssd=" +
           std::to_string(ssd_pct) + "%";
}

std::pair<std::uint64_t, std::string> effective_vram_cap_info(const HardwareProbe& hw,
                                                              std::uint64_t user_reserve_vram,
                                                              std::uint64_t headroom) {
    const std::uint64_t by_free = sat_sub(hw.vram_free, user_reserve_vram + headroom);
    if (hw.vram_total == 0) {
        return {by_free,
                user_reserve_vram > 0 ? "free VRAM - reserve - headroom" : "free VRAM - headroom"};
    }
    const auto cap_95 =
        static_cast<std::uint64_t>(std::floor(static_cast<double>(hw.vram_total) * kVramCapFraction));
    const std::uint64_t by_95 = sat_sub(cap_95, hw.vram_used + user_reserve_vram);
    if (by_95 <= by_free) {
        return {by_95, user_reserve_vram > 0 ? "95% card cap - reserve" : "95% card cap"};
    }
    return {by_free,
            user_reserve_vram > 0 ? "free VRAM - reserve - headroom" : "free VRAM - headroom"};
}

std::uint64_t effective_vram_cap(const HardwareProbe& hw, std::uint64_t user_reserve_vram,
                                 std::uint64_t headroom) {
    return effective_vram_cap_info(hw, user_reserve_vram, headroom).first;
}

std::string resolve_spec_choice(const ProbeRequest& request, bool has_mtp, bool allow_mtp) {
    const std::string requested = request.spec.value_or("auto");
    if (requested == "none") {
        if (!request.draft_model_path.empty()) {
            throw std::invalid_argument("--spec none cannot be combined with --draft-model");
        }
        return "none";
    }
    if (requested == "dflash2") {
        if (request.draft_model_path.empty()) {
            throw std::invalid_argument("--spec dflash2 requires --draft-model FILE");
        }
        return "dflash2";
    }
    if (requested == "dspark") {
        if (request.draft_model_path.empty()) {
            throw std::invalid_argument("--spec dspark requires --draft-model FILE");
        }
        return "dspark";
    }
    if (requested == "mtp") {
        if (!allow_mtp || !has_mtp) {
            throw std::invalid_argument("--spec mtp is not supported by this artifact");
        }
        if (!request.draft_model_path.empty()) {
            throw std::invalid_argument("--spec mtp cannot be combined with --draft-model");
        }
        return "mtp";
    }
    if (requested != "auto") {
        throw std::invalid_argument("invalid --spec '" + requested +
                                    "' (expected auto, none, mtp, dflash2, or dspark)");
    }
    if (!request.draft_model_path.empty()) { return "dflash2"; }
    if (allow_mtp && has_mtp) { return "mtp"; }
    return "none";
}

SpeculativeBackend parse_spec_backend(std::string_view spec) {
    if (spec == "mtp") { return SpeculativeBackend::Mtp; }
    if (spec == "dflash2") { return SpeculativeBackend::DFlash2; }
    if (spec == "dspark") { return SpeculativeBackend::DSpark; }
    return SpeculativeBackend::None;
}

} // namespace

ProbeResult recommend_from_sizing(const HardwareProbe& hardware, const ProbeRequest& request,
                                  const ArtifactSizingInfo& info,
                                  const DevicePlanCallback& plan_device) {
    ProbeResult result;
    result.hardware     = hardware;
    result.has_artifact = true;
    result.artifact     = info.summary;
    result.fits         = true;

    const KvCacheStorage kv_dtype          = request.kv_dtype.value_or(KvCacheStorage::Int8Group64);
    const std::uint64_t user_reserve_vram  = gib_to_bytes(request.reserve_vram_gib);
    const std::uint64_t user_reserve_ram   = gib_to_bytes(request.reserve_ram_gib);
    const std::uint64_t avail_vram         = sat_sub(hardware.vram_free, user_reserve_vram);

    if (hardware.vram_used > (4ULL * kGiB)) {
        result.warnings.push_back("GPU currently has " + format_gib(hardware.vram_used) +
                                  " VRAM in use by other processes; unload running workloads for a "
                                  "full-card sizing.");
    }
    if (info.summary.has_ngram_table && !info.ngram_volume_found) {
        result.warnings.push_back(
            "No n-gram volume found beside the artifact (pass --ngram-volume FILE); using the "
            "artifact's embedded table geometry for sizing.");
    }

    // 1. Concurrency, prefill chunk, and max context defaults scaled to available VRAM.
    std::uint32_t max_concurrency = 0;
    if (request.max_concurrency) {
        if (*request.max_concurrency == 0 || *request.max_concurrency > kMaximumConcurrency) {
            throw std::invalid_argument("--max-concurrency must be in [1,8]");
        }
        max_concurrency = *request.max_concurrency;
    } else if (avail_vram >= 64ULL * kGiB) {
        max_concurrency = 6;
    } else if (avail_vram >= 40ULL * kGiB) {
        max_concurrency = 4;
    } else {
        max_concurrency = 2;
    }

    std::uint32_t max_context = 0;
    if (request.max_context) {
        if (*request.max_context == 0 || *request.max_context > info.summary.native_context) {
            throw std::invalid_argument("--max-context must be in [1," +
                                        std::to_string(info.summary.native_context) + "]");
        }
        max_context = *request.max_context;
    } else {
        const std::uint32_t target = avail_vram >= 48ULL * kGiB
                                         ? info.default_max_context_hi
                                         : (avail_vram >= 28ULL * kGiB ? info.default_max_context_mid
                                                                       : info.default_max_context_lo);
        max_context                = std::min(target, info.summary.native_context);
    }

    std::uint32_t prefill_chunk = 0;
    if (request.prefill_chunk) {
        if (*request.prefill_chunk == 0 || (*request.prefill_chunk % 128U) != 0) {
            throw std::invalid_argument("--prefill-chunk must be a positive multiple of 128");
        }
        prefill_chunk = *request.prefill_chunk;
    } else {
        prefill_chunk = avail_vram >= 48ULL * kGiB
                            ? info.default_prefill_hi
                            : (avail_vram >= 30ULL * kGiB ? info.default_prefill_mid
                                                          : info.default_prefill_lo);
        if (prefill_chunk > max_context) {
            prefill_chunk = std::max<std::uint32_t>(128U, (max_context / 128U) * 128U);
        }
    }

    std::uint32_t prefill_beside = 0;
    if (request.prefill_chunk_beside_decode) {
        if (*request.prefill_chunk_beside_decode == 0 ||
            (*request.prefill_chunk_beside_decode % 128U) != 0) {
            throw std::invalid_argument(
                "--prefill-chunk-beside-decode must be a positive multiple of 128");
        }
        prefill_beside = *request.prefill_chunk_beside_decode;
    } else {
        prefill_beside = std::min<std::uint32_t>(1024U, prefill_chunk);
    }

    const auto default_headroom = [&](bool elastic_kv) -> std::uint64_t {
        if (request.vram_headroom_mib) { return *request.vram_headroom_mib * kMiB; }
        if (hardware.display == DisplayState::Headless) { return 256ULL * kMiB; }
        return elastic_kv ? (512ULL * kMiB) : (1024ULL * kMiB);
    };

    const auto eval_plan = [&](std::uint32_t kv_cap, bool resident,
                               std::uint64_t host_bytes = 0) -> DevicePlanMetrics {
        return plan_device(CandidatePlan{
            .max_context                 = max_context,
            .kv_capacity                 = kv_cap,
            .max_concurrency             = max_concurrency,
            .prefill_chunk               = prefill_chunk,
            .prefill_chunk_beside_decode = prefill_beside,
            .kv_dtype                    = kv_dtype,
            .resident_experts            = resident,
            .prefix_cache                = true,
            .host_context_bytes          = host_bytes,
        });
    };

    // Baseline 1-context plan for unit KV and expert frame metrics.
    const DevicePlanMetrics plan_1x = eval_plan(max_context, true);
    const std::uint64_t total_experts =
        plan_1x.max_frames != 0 ? plan_1x.max_frames : info.summary.total_experts;
    const std::uint64_t frame_bytes =
        plan_1x.expert_frame_bytes != 0 ? plan_1x.expert_frame_bytes : info.summary.expert_frame_bytes;
    const std::uint64_t full_expert_bytes = total_experts * frame_bytes;

    result.artifact.total_experts      = static_cast<std::uint32_t>(total_experts);
    result.artifact.expert_frame_bytes = frame_bytes;
    if (plan_1x.expert_record_stride != 0) {
        result.artifact.expert_record_stride = plan_1x.expert_record_stride;
    }

    const VramSnapshot effective_vram_snapshot{
        .device_free  = sat_sub(hardware.vram_free, user_reserve_vram),
        .device_total = hardware.vram_total,
        .display      = hardware.display,
    };

    const auto resident_fits_kv = [&](std::uint32_t kv_cap) -> bool {
        const DevicePlanMetrics p = eval_plan(kv_cap, true);
        const std::uint64_t hr    = default_headroom(false);
        const std::uint64_t res =
            models::offload::internal_reserve(p.graph_bound, models::offload::kGraphExecutableBytes, false);
        const std::uint64_t need = info.dense_weights_bytes + p.fixed_full_kv_bytes() + res + full_expert_bytes;
        const std::uint64_t cap  = effective_vram_cap(hardware, user_reserve_vram, hr);
        models::offload::VramDemand d;
        d.headroom    = hr;
        d.elastic     = false;
        d.graphs      = p.graph_bound;
        d.fixed       = info.dense_weights_bytes + p.fixed_full_kv_bytes();
        d.frame_bytes = frame_bytes;
        d.max_frames  = static_cast<std::uint32_t>(total_experts);
        const auto sizing = models::offload::size_expert_frames(effective_vram_snapshot, d);
        return need <= cap && sizing.frame_bytes >= 0 && sizing.frames >= total_experts;
    };

    // 2. Choose kv_capacity: prefer uncontested full-resident when all experts + all lanes fit;
    //    otherwise prefer 2x unified shared KV pool (incremental reservation + pause/Replay).
    std::uint32_t kv_capacity = 0;
    if (request.kv_capacity) {
        if (*request.kv_capacity < max_context) {
            throw std::invalid_argument("--kv-capacity must be at least --max-context");
        }
        kv_capacity = *request.kv_capacity;
    } else {
        const std::uint32_t two_x =
            max_concurrency >= 2 ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                       2ULL * max_context, std::numeric_limits<std::uint32_t>::max()))
                                 : max_context;

        // When all experts fit in VRAM, pick the largest integer context multiple k in
        // [1, max_concurrency] that keeps 100% of experts resident within the VRAM ceiling.
        std::uint32_t best_resident_kv = 0;
        for (std::uint32_t k = max_concurrency; k >= 1; --k) {
            const std::uint64_t cand64 =
                static_cast<std::uint64_t>(k) * static_cast<std::uint64_t>(max_context);
            const auto cand = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(cand64, std::numeric_limits<std::uint32_t>::max()));
            if (resident_fits_kv(cand)) {
                best_resident_kv = cand;
                break;
            }
        }
        if (best_resident_kv != 0) {
            kv_capacity = best_resident_kv;
        } else if (two_x > max_context) {
            const DevicePlanMetrics p2 = eval_plan(two_x, false);
            const std::uint64_t hr2    = default_headroom(p2.elastic_kv);
            const std::uint64_t res2 =
                models::offload::internal_reserve(p2.graph_bound, models::offload::kGraphExecutableBytes,
                                                  p2.elastic_kv);
            const std::uint64_t cap2   = effective_vram_cap(hardware, user_reserve_vram, hr2);
            const std::uint64_t fixed2 = info.dense_weights_bytes + p2.fixed_full_kv_bytes() + res2;
            const std::uint64_t kv_limit = std::max<std::uint64_t>(2ULL * kGiB, avail_vram / 6ULL);
            const std::uint64_t min_frames_want = std::min<std::uint64_t>(total_experts, kFewFrames);
            const bool leaves_frames =
                cap2 > fixed2 && frame_bytes > 0 && ((cap2 - fixed2) / frame_bytes) >= min_frames_want;
            kv_capacity = (p2.kv_max_bytes <= kv_limit && leaves_frames) ? two_x : max_context;
        } else {
            kv_capacity = max_context;
        }
    }

    // 3. Final device plan and VRAM expert sizing.
    const bool all_resident = resident_fits_kv(kv_capacity);
    const DevicePlanMetrics final_plan = eval_plan(kv_capacity, all_resident);
    const bool elastic_kv              = !all_resident && final_plan.elastic_kv;
    const std::uint64_t vram_headroom  = default_headroom(elastic_kv);
    const std::uint64_t graph_reserve  = models::offload::internal_reserve(
        final_plan.graph_bound, models::offload::kGraphExecutableBytes, elastic_kv);
    const auto [vram_cap, vram_cap_reason] =
        effective_vram_cap_info(hardware, user_reserve_vram, vram_headroom);

    std::uint32_t kv_capacity_uncapped = kv_capacity;
    std::string kv_capacity_cap_reason;
    if (!request.kv_capacity && all_resident) {
        const std::uint64_t uncontested64 =
            static_cast<std::uint64_t>(max_concurrency) * static_cast<std::uint64_t>(max_context);
        const auto uncontested = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(uncontested64, std::numeric_limits<std::uint32_t>::max()));
        if (kv_capacity < uncontested) {
            kv_capacity_uncapped   = uncontested;
            kv_capacity_cap_reason = "keep 100% of experts resident within " + vram_cap_reason;
            const std::uint32_t k_chosen = max_context > 0 ? (kv_capacity / max_context) : 1U;
            result.notes.push_back("kv-capacity stepped down from " + std::to_string(uncontested) +
                                   " (" + std::to_string(max_concurrency) + "x ctx) to " +
                                   std::to_string(kv_capacity) + " (" + std::to_string(k_chosen) +
                                   "x ctx) to " + kv_capacity_cap_reason + ".");
        }
    }

    // Peak fixed device need accounts for the full KV extent so elastic pools stay within budget.
    const std::uint64_t fixed_peak_bytes = info.dense_weights_bytes + final_plan.fixed_full_kv_bytes();

    // Check startup's own exact size_expert_frames() law too.
    models::offload::VramDemand startup_vram_demand;
    startup_vram_demand.headroom    = vram_headroom;
    startup_vram_demand.elastic     = elastic_kv;
    startup_vram_demand.graphs      = final_plan.graph_bound;
    startup_vram_demand.fixed       = info.dense_weights_bytes + final_plan.fixed_startup_bytes();
    startup_vram_demand.frame_bytes = frame_bytes;
    startup_vram_demand.max_frames  = static_cast<std::uint32_t>(total_experts);
    const models::offload::VramSizing startup_vram_sizing =
        models::offload::size_expert_frames(effective_vram_snapshot, startup_vram_demand);

    std::uint32_t vram_experts = 0;
    std::uint32_t vram_percent = 0;
    if (all_resident) {
        vram_experts = static_cast<std::uint32_t>(total_experts);
        vram_percent = 100;
    } else {
        const std::uint64_t need_without_experts = fixed_peak_bytes + graph_reserve;
        const std::uint64_t cap_for_experts      = sat_sub(vram_cap, need_without_experts);
        std::uint64_t fit_frames =
            frame_bytes > 0 ? std::min<std::uint64_t>(cap_for_experts / frame_bytes, total_experts) : 0;
        if (startup_vram_sizing.frame_bytes < 0) {
            fit_frames = 0;
        } else {
            fit_frames = std::min<std::uint64_t>(fit_frames, startup_vram_sizing.frames);
        }

        if (fit_frames == 0 || need_without_experts >= vram_cap || total_experts == 0) {
            result.fits  = false;
            vram_experts = 0;
            vram_percent = 0;
            const std::uint64_t short_bytes =
                need_without_experts >= vram_cap ? (need_without_experts - vram_cap + frame_bytes)
                                                 : frame_bytes;
            result.warnings.push_back(
                "Model fixed allocations do not leave VRAM for routed experts (short by ~" +
                format_gib(short_bytes) +
                "). Lower --max-context, --kv-capacity, --max-concurrency, --prefill-chunk, or "
                "--reserve-vram-gb.");
        } else {
            vram_percent = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(99ULL, (fit_frames * 100ULL) / total_experts));
            if (vram_percent == 0) {
                // Fewer than 1% of experts fit; keep 1% as minimum valid share only if it fits,
                // otherwise mark fits=false.
                const auto [c1, unused_r1] = runtime::experts_spec_counts(
                    runtime::parse_experts_spec("vram=1%,ram=99%"), total_experts);
                (void)unused_r1;
                if (c1 <= fit_frames) {
                    vram_percent = 1;
                    vram_experts = static_cast<std::uint32_t>(c1);
                } else {
                    result.fits  = false;
                    vram_experts = static_cast<std::uint32_t>(fit_frames);
                    vram_percent = 0;
                    result.warnings.push_back(
                        "Fewer than 1% of experts fit in VRAM (" + std::to_string(fit_frames) +
                        " of " + std::to_string(total_experts) +
                        "). Lower --max-context, --kv-capacity, --max-concurrency, or "
                        "--reserve-vram-gb.");
                }
            } else {
                while (vram_percent > 1) {
                    const std::string probe_spec =
                        "vram=" + std::to_string(vram_percent) + "%,ram=" +
                        std::to_string(100U - vram_percent) + "%";
                    const auto [vc, unused_rc] =
                        runtime::experts_spec_counts(runtime::parse_experts_spec(probe_spec), total_experts);
                    (void)unused_rc;
                    if (vc <= fit_frames) {
                        vram_experts = static_cast<std::uint32_t>(vc);
                        break;
                    }
                    --vram_percent;
                }
                if (vram_experts == 0) {
                    const auto [vc, unused_rc] = runtime::experts_spec_counts(
                        runtime::parse_experts_spec("vram=1%,ram=99%"), total_experts);
                    (void)unused_rc;
                    vram_experts = static_cast<std::uint32_t>(vc);
                }
            }

            if (result.fits && vram_experts < kFewFrames && vram_experts < total_experts) {
                result.warnings.push_back(
                    "Only " + std::to_string(vram_experts) +
                    " expert frames fit in VRAM (< " + std::to_string(kFewFrames) +
                    " recommended); decode will be bandwidth-bound.");
            }
        }
    }

    // 4. Host RAM ledger: RAM-tier experts + Host prefix cache (--host-context-mib).
    const std::uint64_t ram_headroom_bytes =
        request.ram_headroom_mib ? (*request.ram_headroom_mib * kMiB) : kDefaultRamHeadroomBytes;
    const std::string ngram_residency =
        info.summary.has_ngram_table ? request.ngram_residency.value_or("volume") : std::string{};
    const bool ngram_in_ram = info.summary.has_ngram_table && ngram_residency == "ram";

    models::offload::HostMemoryDemand host_demand;
    host_demand.reserve      = ram_headroom_bytes + user_reserve_ram;
    host_demand.expert_banks = info.expert_banks_bytes;
    host_demand.other_pinned = info.pinned_other_bytes;
    host_demand.later_pinned = kProgramPinnedAllowance + (ngram_in_ram ? info.ngram_resident_bytes : 0);
    host_demand.pageable     = ngram_in_ram ? 0 : info.ngram_cache_bytes;
    host_demand.load_staging = kLoadStagingBytes;

    const HostMemorySnapshot host_snapshot{
        .total_physical     = hardware.ram_total,
        .available_physical = hardware.ram_available,
        .available_commit   = hardware.ram_commit != 0 ? hardware.ram_commit : hardware.ram_available,
        .process_private    = 0,
    };

    const auto base_host_ledger = models::offload::plan_host_memory(host_snapshot, host_demand);
    const std::uint64_t effective_avail_ram =
        std::min(host_snapshot.available_physical, host_snapshot.available_commit);
    const std::uint64_t room_total =
        sat_sub(effective_avail_ram, host_demand.reserve + base_host_ledger.planned);

    const std::uint64_t kv_one_context = plan_1x.kv_max_bytes;
    const std::uint64_t snapshot_bytes = final_plan.prefix_image_bytes;
    const bool kv_oversubscribed =
        static_cast<std::uint64_t>(kv_capacity) <
        static_cast<std::uint64_t>(max_concurrency) * static_cast<std::uint64_t>(max_context);
    const std::uint64_t prefix_lines = kv_oversubscribed ? 3ULL : 1ULL;
    const std::uint64_t raw_desired_prefix =
        prefix_lines * kv_one_context + 4ULL * static_cast<std::uint64_t>(max_concurrency) * snapshot_bytes;
    const std::uint64_t desired_prefix_bytes =
        std::max<std::uint64_t>(256ULL * kMiB, align_up(raw_desired_prefix, 64ULL * kMiB));

    std::uint64_t host_context_bytes = 0;
    std::string host_prefix_cap_reason;
    std::uint32_t ram_percent        = 0;
    std::uint32_t ssd_percent        = 0;
    std::uint32_t ram_experts        = 0;
    std::uint32_t ssd_experts        = 0;

    if (vram_percent >= 100) {
        if (request.host_context_mib) {
            host_context_bytes = *request.host_context_mib * kMiB;
            if (with_lock_overhead(host_context_bytes, host_demand.lock_overhead) > room_total) {
                result.fits = false;
                result.warnings.push_back(
                    "Requested --host-context-mib " + std::to_string(*request.host_context_mib) +
                    " exceeds available host RAM headroom (" + format_gib(room_total) + ").");
            }
        } else {
            const std::uint64_t half_spare = align_down(room_total / 2ULL, 64ULL * kMiB);
            host_context_bytes             = std::min(desired_prefix_bytes, half_spare);
            if (host_context_bytes == 0 && room_total >= 128ULL * kMiB) {
                host_context_bytes = 64ULL * kMiB;
            }
            if (host_context_bytes < desired_prefix_bytes) {
                host_prefix_cap_reason = "<= 50% of " + format_gib(room_total) + " spare host RAM";
            }
        }
    } else {
        const std::uint32_t effective_vram_pct = vram_percent > 0 ? vram_percent : 1U;
        const std::uint64_t rem_experts =
            total_experts > vram_experts ? total_experts - vram_experts : 0;
        const std::uint64_t all_ram_bytes_with_lock =
            with_lock_overhead((rem_experts + kTierListAllowance) * frame_bytes,
                               host_demand.lock_overhead);

        if (request.host_context_mib) {
            host_context_bytes = *request.host_context_mib * kMiB;
            if (with_lock_overhead(host_context_bytes, host_demand.lock_overhead) > room_total) {
                result.fits = false;
                result.warnings.push_back(
                    "Requested --host-context-mib " + std::to_string(*request.host_context_mib) +
                    " exceeds available host RAM headroom (" + format_gib(room_total) + ").");
            }
        } else {
            const std::uint64_t desired_with_lock =
                with_lock_overhead(desired_prefix_bytes, host_demand.lock_overhead);
            if (room_total >= all_ram_bytes_with_lock + desired_with_lock &&
                desired_prefix_bytes <= (room_total - all_ram_bytes_with_lock) / 2ULL) {
                host_context_bytes = desired_prefix_bytes;
            } else if (room_total > all_ram_bytes_with_lock + (1024ULL * kMiB)) {
                const std::uint64_t spare_after_ram = room_total - all_ram_bytes_with_lock;
                host_context_bytes =
                    std::min(desired_prefix_bytes, align_down(spare_after_ram / 2ULL, 64ULL * kMiB));
                host_context_bytes = std::max<std::uint64_t>(host_context_bytes, 512ULL * kMiB);
                if (host_context_bytes < desired_prefix_bytes) {
                    host_prefix_cap_reason = "<= 50% of " + format_gib(spare_after_ram) +
                                             " spare host RAM after RAM experts";
                }
            } else if (room_total >= 2ULL * kGiB) {
                const std::uint64_t lean =
                    align_down(std::max<std::uint64_t>(512ULL * kMiB, room_total / 10ULL), 64ULL * kMiB);
                host_context_bytes = std::min(desired_prefix_bytes, lean);
                if (host_context_bytes < desired_prefix_bytes) {
                    host_prefix_cap_reason = "lean 10% budget (RAM experts spill to SSD)";
                }
            } else {
                host_context_bytes = align_down(room_total / 4ULL, 64ULL * kMiB);
                if (host_context_bytes < desired_prefix_bytes) {
                    host_prefix_cap_reason = "tight host RAM (" + format_gib(room_total) + " room)";
                }
            }
        }

        const std::uint64_t prefix_with_lock =
            with_lock_overhead(host_context_bytes, host_demand.lock_overhead);
        const std::uint64_t room_for_experts = sat_sub(room_total, prefix_with_lock);

        if (room_for_experts >= all_ram_bytes_with_lock) {
            ram_percent = 100U - effective_vram_pct;
            ssd_percent = 0;
        } else {
            const std::uint64_t net_expert_bytes = static_cast<std::uint64_t>(
                std::floor(static_cast<double>(room_for_experts) / (1.0 + host_demand.lock_overhead)));
            const std::uint64_t list_bytes = kTierListAllowance * frame_bytes;
            const std::uint64_t fit_ram_experts =
                (net_expert_bytes > list_bytes && frame_bytes > 0)
                    ? std::min<std::uint64_t>(rem_experts, (net_expert_bytes - list_bytes) / frame_bytes)
                    : 0;
            ram_percent = total_experts > 0
                              ? static_cast<std::uint32_t>(
                                    std::min<std::uint64_t>(100U - effective_vram_pct,
                                                            (fit_ram_experts * 100ULL) / total_experts))
                              : 0U;
            // Ensure rounding in experts_spec_counts stays within fit_ram_experts.
            while (ram_percent > 0) {
                const std::uint32_t sp = 100U - effective_vram_pct - ram_percent;
                const std::string s    = format_experts_string(effective_vram_pct, ram_percent, sp);
                const auto [vc, rc] =
                    runtime::experts_spec_counts(runtime::parse_experts_spec(s), total_experts);
                (void)vc;
                if (rc <= fit_ram_experts) { break; }
                --ram_percent;
            }
            ssd_percent = 100U - effective_vram_pct - ram_percent;
        }

        if (total_experts > 0) {
            const std::string spec_str =
                format_experts_string(effective_vram_pct, ram_percent, ssd_percent);
            const auto [vc, rc] =
                runtime::experts_spec_counts(runtime::parse_experts_spec(spec_str), total_experts);
            if (result.fits) { vram_experts = static_cast<std::uint32_t>(vc); }
            ram_experts = static_cast<std::uint32_t>(rc);
            ssd_experts = total_experts > (vram_experts + ram_experts)
                              ? static_cast<std::uint32_t>(total_experts - vram_experts - ram_experts)
                              : 0U;
        }
        if (ssd_percent > 0) {
            result.notes.push_back("Host RAM holds " + std::to_string(ram_percent) +
                                   "% of routed experts (" + std::to_string(ram_experts) +
                                   "); remaining " + std::to_string(ssd_percent) + "% (" +
                                   std::to_string(ssd_experts) +
                                   ") stream from the artifact on SSD.");
        }
    }

    if (ngram_in_ram && room_total == 0) {
        result.fits = false;
        result.warnings.push_back(
            "--ngram-residency ram (" + format_gib(info.ngram_resident_bytes) +
            ") does not fit in available host RAM; switch to --ngram-residency volume.");
    }

    if (!host_prefix_cap_reason.empty()) {
        result.notes.push_back(
            "host-context-mib capped from " + std::to_string(desired_prefix_bytes / kMiB) +
            " MiB (uncapped: " + std::to_string(prefix_lines) + "x ctx KV + " +
            std::to_string(4U * max_concurrency) + " snapshots) to " +
            std::to_string(host_context_bytes / kMiB) + " MiB (" + host_prefix_cap_reason + ").");
    }

    // Final host demand with resolved prefix cache.
    host_demand.prefix_cache = host_context_bytes;
    const auto final_host_ledger = models::offload::plan_host_memory(host_snapshot, host_demand);

    // 5. CPU offload settings from measured PCIe H2D link speed and CPU thread count.
    const std::uint32_t cpu_workers =
        hardware.cpu_threads > 0 ? std::min(info.default_cpu_workers, hardware.cpu_threads)
                                 : info.default_cpu_workers;
    const std::uint32_t cpu_jobs = info.default_cpu_jobs;
    const bool wide_link =
        (!hardware.pcie_measured || hardware.h2d_bytes_per_second <= 0.0)
            ? true
            : (hardware.h2d_bytes_per_second >= kWidePcieThresholdBytesPerSec);
    const std::string cpu_pcie_share = wide_link ? info.pcie_share_wide : info.pcie_share_narrow;

    if (!hardware.pcie_measured) {
        result.notes.push_back(
            "PCIe H2D bandwidth measurement skipped; assuming >= 40 GB/s (x16) for cpu-pcie-share.");
    } else if (!wide_link) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "Measured H2D PCIe bandwidth is %.1f GB/s (< 40 GB/s); selected narrow-link "
                      "cpu-pcie-share = \"%s\".",
                      hardware.h2d_bytes_per_second / 1.0e9, cpu_pcie_share.c_str());
        result.notes.push_back(buf);
    }

    // 6. Populate memory ledger.
    auto& mem                    = result.memory;
    mem.dense_weights_bytes      = info.dense_weights_bytes;
    mem.kv_pool_bytes            = final_plan.kv_bytes;
    mem.kv_pool_max_bytes        = final_plan.kv_max_bytes;
    mem.program_fixed_other      = final_plan.fixed_other_bytes();
    mem.graph_reserve_bytes      = graph_reserve;
    mem.graph_bound              = final_plan.graph_bound;
    mem.vram_headroom_bytes      = vram_headroom;
    mem.vram_user_reserve_bytes  = user_reserve_vram;
    mem.vram_cap_bytes           = vram_cap;
    mem.expert_vram_bytes        = static_cast<std::uint64_t>(vram_experts) * frame_bytes;
    mem.vram_experts             = vram_experts;
    mem.vram_percent             = vram_percent;
    mem.projected_vram_bytes =
        mem.dense_weights_bytes + mem.kv_pool_max_bytes + mem.program_fixed_other +
        mem.graph_reserve_bytes + mem.expert_vram_bytes;

    mem.pinned_other_bytes       = info.pinned_other_bytes;
    mem.later_pinned_bytes       = host_demand.later_pinned;
    mem.host_prefix_bytes        = host_context_bytes;
    mem.pageable_bytes           = host_demand.pageable;
    mem.ram_headroom_bytes       = ram_headroom_bytes;
    mem.ram_user_reserve_bytes   = user_reserve_ram;
    mem.expert_ram_bytes =
        ram_experts > 0 ? (static_cast<std::uint64_t>(ram_experts) + kTierListAllowance) * frame_bytes : 0;
    mem.ram_experts              = ram_experts;
    mem.ram_percent              = ram_percent;
    mem.ssd_experts              = ssd_experts;
    mem.ssd_percent              = ssd_percent;
    mem.projected_ram_bytes =
        final_host_ledger.planned +
        with_lock_overhead(mem.expert_ram_bytes, host_demand.lock_overhead);

    mem.prefix_slab_bytes          = final_plan.prefix_slab_bytes;
    mem.prefix_image_bytes         = final_plan.prefix_image_bytes;
    mem.kv_bytes_per_context       = kv_one_context;
    mem.elastic_kv                 = elastic_kv;
    mem.vram_cap_reason            = vram_cap_reason;
    mem.kv_capacity_uncapped       = kv_capacity_uncapped;
    mem.kv_capacity_cap_reason     = kv_capacity_cap_reason;
    mem.host_prefix_uncapped_bytes = request.host_context_mib ? host_context_bytes : desired_prefix_bytes;
    mem.host_prefix_lines          = static_cast<std::uint32_t>(prefix_lines);
    mem.host_prefix_cap_reason     = host_prefix_cap_reason;

    // 7. Populate recommended profile.
    auto& prof                       = result.profile;
    prof.device                      = hardware.device_index;
    prof.model                       = info.model_path_display;
    prof.ngram_volume                = info.resolved_ngram_volume;
    prof.ngram_residency             = ngram_residency;
    prof.kv_dtype                    = kv_dtype_name(kv_dtype);
    prof.max_context                 = max_context;
    prof.kv_capacity                 = kv_capacity;
    prof.vram_headroom_mib           = vram_headroom / kMiB;
    prof.ram_headroom_mib            = ram_headroom_bytes / kMiB;
    const std::uint32_t out_vram_pct = vram_percent > 0 ? vram_percent : 1U;
    prof.experts                     = format_experts_string(out_vram_pct, ram_percent, ssd_percent);
    prof.prefill_chunk               = prefill_chunk;
    prof.cpu_expert_workers          = cpu_workers;
    prof.cpu_expert_jobs             = cpu_jobs;
    prof.cpu_pcie_share              = cpu_pcie_share;
    prof.spec                        = info.spec_resolved;
    prof.draft_model                 = info.draft_model_resolved;
    prof.draft_tokens                = prof.spec != "none" ? "auto" : "";
    prof.lm_head_draft               = info.lm_head_draft;
    prof.vision                      = info.vision_enabled;
    prof.vision_offload              = info.vision_enabled ? (info.vision_offload ? "on" : "off") : "";
    prof.served_model_name           = request.served_model_name;
    prof.max_concurrency             = max_concurrency;
    prof.prefill_chunk_beside_decode = prefill_beside;
    prof.host_context_mib            = host_context_bytes / kMiB;
    prof.tolerant_tool_calls         = true;
    prof.host                        = request.host;
    prof.port                        = request.port;

    result.toml = format_toml(result);
    return result;
}

ProbeResult probe_artifact_and_recommend(const HardwareProbe& hardware, const ProbeRequest& request) {
    const std::filesystem::path expanded_model =
        product::expand_user_path(request.artifact_path.string());
    const artifact::Reader reader(expanded_model);
    const artifact::Directory& dir = reader.directory();

    const bool is_q4  = models::qwen4::is_qwen4(reader);
    const bool is_glm = !is_q4 && models::glm5_next::is_glm5_next(reader);
    if (!is_q4 && !is_glm) {
        throw std::invalid_argument("unsupported model artifact: " + expanded_model.string());
    }

    const bool has_vision = dir.components.contains("vision");
    const bool has_mtp    = dir.components.contains("mtp");
    const bool has_proposal =
        dir.component("text").proposal.has_value() && dir.component("text").proposal->indexed &&
        dir.component("text").proposal->rows > 0;

    const bool vision_enabled = request.vision.has_value() ? *request.vision : has_vision;
    if (vision_enabled && !has_vision) {
        throw std::invalid_argument("--vision requested, but artifact has no vision component");
    }
    const bool vision_offload =
        vision_enabled ? request.vision_offload.value_or(true) : false;

    const std::string spec_str = resolve_spec_choice(request, has_mtp, is_q4);
    const SpeculativeBackend spec_backend = parse_spec_backend(spec_str);
    const std::filesystem::path expanded_draft =
        !request.draft_model_path.empty()
            ? std::filesystem::path(product::expand_user_path(request.draft_model_path.string()))
            : std::filesystem::path{};

    const bool lm_head_draft = is_q4 && spec_backend != SpeculativeBackend::None && has_proposal;

    models::LoadOptions load_opts;
    load_opts.purpose        = EnginePurpose::Generation;
    load_opts.vision         = vision_enabled;
    load_opts.vision_offload = vision_offload;
    load_opts.speculative    = spec_backend;
    load_opts.proposal_head  = lm_head_draft ? ProposalHead::Optimized : ProposalHead::Full;
    load_opts.draft_model    = expanded_draft;

    ArtifactSizingInfo info;
    info.model_path_display      = request.artifact_path.string();
    info.spec_resolved           = spec_str;
    info.draft_model_resolved    = request.draft_model_path.string();
    info.lm_head_draft           = lm_head_draft;
    info.vision_enabled          = vision_enabled;
    info.vision_offload          = vision_offload;
    info.summary.has_vision      = has_vision;
    info.summary.has_mtp         = has_mtp;
    info.summary.has_proposal_head = has_proposal;
    info.summary.model_name =
        dir.metadata.is_object() && dir.metadata.contains("name") && dir.metadata.at("name").is_string()
            ? dir.metadata.at("name").get<std::string>()
            : expanded_model.stem().string();

    if (is_q4) {
        const auto plan   = models::qwen4::plan_load(reader, load_opts);
        const auto& cfg   = plan.config();
        const auto& text  = cfg.text;
        const std::uint32_t public_tokens = plan.public_token_count();

        // Resolve n-gram table (explicit path, deterministic default <artifact>.ngram, or embedded).
        std::filesystem::path ngram_path;
        std::string ngram_display;
        std::error_code ec;
        if (!request.ngram_volume_path.empty()) {
            ngram_path    = product::expand_user_path(request.ngram_volume_path.string());
            ngram_display = request.ngram_volume_path.string();
        } else {
            const auto def_path = models::qwen4::default_ngram_volume(expanded_model);
            if (std::filesystem::is_regular_file(def_path, ec) && !ec) {
                ngram_path    = def_path;
                ngram_display = models::qwen4::default_ngram_volume(request.artifact_path).string();
            }
        }
        models::qwen4::NgramTableConfig ngram_table = text.ple.table;
        if (!ngram_path.empty()) {
            ngram_table               = models::qwen4::resolve_ngram_volume(ngram_path, text.ple);
            info.resolved_ngram_volume = ngram_display;
            info.ngram_volume_found    = true;
        }

        info.summary.family             = "qwen4";
        info.summary.native_context     = text.context_ceiling();
        info.summary.moe_layers         = text.num_hidden_layers;
        info.summary.experts_per_layer  = text.moe.experts;
        info.summary.total_experts      = text.num_hidden_layers * text.moe.experts;
        info.summary.has_ngram_table    = true;
        info.summary.ggml_experts       = text.ggml_experts;
        info.dense_weights_bytes        = plan.device_bytes();
        info.expert_banks_bytes         = plan.pinned_expert_bytes();
        info.pinned_other_bytes         = plan.pinned_other_bytes();
        info.ngram_cache_bytes          = models::qwen4::NgramVolume::cache_bytes(ngram_table);
        info.ngram_resident_bytes       = models::qwen4::NgramVolume::resident_bytes(ngram_table);
        info.supports_elastic_kv        = true;
        info.default_max_context_hi     = 262144;
        info.default_max_context_mid    = 131072;
        info.default_max_context_lo     = 65536;
        info.default_prefill_hi         = 16384;
        info.default_prefill_mid        = 8192;
        info.default_prefill_lo         = 4096;
        info.default_cpu_workers        = text.ggml_experts ? 16U : 14U;
        info.default_cpu_jobs           = 16U;
        info.pcie_share_wide            = text.ggml_experts ? "104,85@8" : "104";
        info.pcie_share_narrow          = text.ggml_experts ? "85,64@8" : "85,51@8";

        const auto plan_cb = [&](const CandidatePlan& cand) -> DevicePlanMetrics {
            models::qwen4::ProgramOptions po;
            po.max_context                 = cand.max_context;
            po.max_concurrency             = cand.max_concurrency;
            po.prefill_chunk               = cand.prefill_chunk;
            po.prefill_chunk_beside_decode = cand.prefill_chunk_beside_decode;
            po.kv_capacity_tokens          = cand.kv_capacity;
            po.kv_cache                    = cand.kv_dtype;
            po.resident_experts            = cand.resident_experts;
            po.ngram_table                 = ngram_table;
            po.prefix_cache                = cand.prefix_cache;
            po.prefix_host_bytes           = cand.host_context_bytes;
            if (spec_backend == SpeculativeBackend::Mtp) {
                po.mtp_draft_tokens  = 7;
                po.auto_draft_length = true;
            } else if (spec_backend == SpeculativeBackend::DFlash2) {
                po.dflash2_draft_tokens = 7;
                po.auto_draft_length    = true;
            }
            const auto dp = models::qwen4::Program::plan_device(po, cfg, public_tokens);
            return DevicePlanMetrics{
                .kv_bytes             = dp.kv,
                .kv_max_bytes         = dp.kv_max,
                .workspace_bytes      = dp.workspace,
                .staging_bytes        = dp.staging,
                .state_bytes          = dp.state,
                .io_bytes             = dp.io,
                .draft_bytes          = 0,
                .prefix_bytes         = 0,
                .residency_bytes      = dp.residency,
                .expert_record_stride = dp.expert_record_stride,
                .expert_frame_bytes   = dp.expert_frame_bytes,
                .prefix_slab_bytes    = dp.prefix_slab_bytes,
                .prefix_image_bytes   = dp.prefix_image_bytes,
                .max_frames           = dp.max_frames,
                .graph_bound          = dp.graph_bound,
                .elastic_kv           = dp.kv_max > dp.kv,
            };
        };

        return recommend_from_sizing(hardware, request, info, plan_cb);
    }

    // GLM-5.3-Flash (`glm5_next`)
    const KvCacheStorage req_kv = request.kv_dtype.value_or(KvCacheStorage::Int8Group64);
    if (req_kv != KvCacheStorage::BFloat16 && req_kv != KvCacheStorage::Int8Group64) {
        throw std::invalid_argument("GLM-5.3-Flash supports --kv-dtype int8 or bf16");
    }

    const auto plan                  = models::glm5_next::plan_load(reader, load_opts);
    const auto& cfg                  = plan.config();
    const auto& text                 = cfg.text;
    const std::uint32_t public_tokens = plan.public_token_count();

    info.summary.family             = "glm5_next";
    info.summary.native_context     = text.context_ceiling();
    info.summary.moe_layers         = text.moe_layers();
    info.summary.experts_per_layer  = text.moe.experts;
    info.summary.total_experts      = text.moe_layers() * text.moe.experts;
    info.summary.has_ngram_table    = false;
    info.summary.ggml_experts       = text.ggml_experts;
    info.dense_weights_bytes        = plan.device_bytes();
    info.expert_banks_bytes         = plan.pinned_expert_bytes();
    info.pinned_other_bytes         = plan.pinned_other_bytes();
    info.supports_elastic_kv        = false;
    info.default_max_context_hi     = 524288;
    info.default_max_context_mid    = 262144;
    info.default_max_context_lo     = 131072;
    info.default_prefill_hi         = 4096;
    info.default_prefill_mid        = 4096;
    info.default_prefill_lo         = 2048;
    info.default_cpu_workers        = 14U;
    info.default_cpu_jobs           = 16U;
    info.pcie_share_wide            = text.ggml_experts ? "128,104@4" : "128,120@4";
    info.pcie_share_narrow          = "128,64@4";

    const auto plan_cb = [&](const CandidatePlan& cand) -> DevicePlanMetrics {
        models::glm5_next::ProgramOptions po;
        po.max_context                 = cand.max_context;
        po.max_concurrency             = cand.max_concurrency;
        po.prefill_chunk               = cand.prefill_chunk;
        po.prefill_chunk_beside_decode = cand.prefill_chunk_beside_decode;
        po.kv_capacity_tokens          = cand.kv_capacity;
        po.kv_cache                    = cand.kv_dtype;
        po.decode_graphs               = true;
        po.prefix_cache                = cand.prefix_cache;
        po.prefix_host_bytes           = cand.host_context_bytes;
        if (spec_backend == SpeculativeBackend::DFlash2) {
            po.draft_tokens      = 7;
            po.auto_draft_length = true;
        }
        const auto dp = models::glm5_next::Program::plan_device(po, cfg, public_tokens);
        return DevicePlanMetrics{
            .kv_bytes             = dp.kv,
            .kv_max_bytes         = dp.kv,
            .workspace_bytes      = dp.workspace,
            .staging_bytes        = dp.staging,
            .state_bytes          = dp.state,
            .io_bytes             = dp.io,
            .draft_bytes          = dp.draft,
            .prefix_bytes         = dp.prefix,
            .residency_bytes      = dp.residency,
            .expert_record_stride = dp.expert_record_stride,
            .expert_frame_bytes   = dp.expert_frame_bytes,
            .prefix_slab_bytes    = dp.prefix_slab_bytes,
            .prefix_image_bytes   = dp.prefix_image_bytes,
            .max_frames           = dp.max_frames,
            .graph_bound          = dp.graph_bound,
            .elastic_kv           = false,
        };
    };

    return recommend_from_sizing(hardware, request, info, plan_cb);
}

} // namespace infernix::probe
