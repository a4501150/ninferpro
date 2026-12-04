// Startup expert-placement resolution for offloaded-MoE families (docs/maintainer/moe-offload-design.md §4.8):
// resolves explicit --experts SPEC, --expert-placement FILE, or --expert-ram-mib N into the
// frame-pool target/ceiling, pinned keys, tier fill order, and RAM expert cap.

#include "models/offload/expert_placement_startup.h"

#include "runtime/engine/experts_spec.h"

#include <stdexcept>
#include <utility>

namespace infernix::models::offload {

namespace {
// The RAM tier's fixed lists beside its resident slots (ring, prefetch, demotion, bounce).
constexpr std::uint64_t kTierListAllowance = 1536;
// The resident probe's staging is sized as if tierless, so it underestimates the frames; this
// much slack covers it.
constexpr std::uint32_t kFitMarginFrames = 512;
} // namespace

StartupPlacement resolve_startup_placement(const StartupPlacementInputs& inputs) {
    StartupPlacement out;
    const std::uint64_t keys = static_cast<std::uint64_t>(inputs.layers) * inputs.experts;
    const bool has_spec      = !inputs.experts_spec.empty();
    const bool has_file      = !inputs.expert_placement.empty();
    const bool has_ram_bytes = inputs.expert_ram_bytes != 0;

    if (has_ram_bytes && (has_spec || has_file)) {
        throw std::runtime_error("--expert-ram-mib sizes the RAM tier by bytes; --experts and "
                                 "--expert-placement name it by experts. Choose one");
    }
    if (!has_spec && !has_file && !has_ram_bytes) {
        throw std::invalid_argument(
            "explicit expert placement is required (--experts SPEC, --expert-placement FILE, or --expert-ram-mib N)");
    }

    if (has_file) {
        out.spec   = parse_expert_placement_file(inputs.expert_placement, inputs.layers, inputs.experts);
        out.placed = true;
        out.origin = inputs.expert_placement.string();
    } else if (has_spec) {
        const runtime::ExpertsSpec experts = runtime::parse_experts_spec(inputs.experts_spec);
        const auto [vram_count, ram_count] = runtime::experts_spec_counts(experts, keys);
        if (vram_count >= keys) {
            out.all_in_vram = true;
            out.origin      = inputs.experts_spec;
        } else {
            std::vector<std::uint32_t> counts, ranked;
            const bool calibrated = inputs.load_ranking(counts, ranked);
            out.spec = placement_from_counts(
                static_cast<std::uint32_t>(vram_count), static_cast<std::uint32_t>(ram_count), inputs.layers,
                inputs.experts, counts, ranked);
            out.placed = true;
            out.origin = inputs.experts_spec + " by " + (calibrated ? "the calibrated order" : "the ranking");
        }
    }

    const auto set_tier_cap = [&](std::uint64_t resident_slots) {
        const std::uint64_t slots = resident_slots + kTierListAllowance;
        const std::uint64_t cap   = slots * inputs.stride +
                                    static_cast<std::uint64_t>(static_cast<double>(slots * inputs.stride) *
                                                               inputs.lock_overhead);
        out.tier_expert_cap = cap;
    };

    if (out.placed) {
        out.frame_target = static_cast<std::uint32_t>(out.spec.vram.size());
        if (has_file) { out.pinned_keys = out.spec.vram; }
        out.tier_order    = out.spec.order;
        out.frame_ceiling = static_cast<std::uint32_t>(out.spec.vram.size());
        out.ram_target    = static_cast<std::uint32_t>(out.spec.ram.size());
        set_tier_cap(out.spec.ram.size());
        if (inputs.report) {
            inputs.report(DiagnosticLevel::Info,
                          "expert placement: " + out.origin + " -- " + std::to_string(out.spec.vram.size()) +
                              " experts in VRAM, " + std::to_string(out.spec.ram.size()) +
                              " in RAM, the rest from the artifact");
        }
        if (inputs.stride > 0) {
            const StartupPlacementInputs::Fit fit = inputs.probe(false);
            if (fit.frame_bytes < 0 ||
                static_cast<std::uint64_t>(fit.frames) + kFitMarginFrames < out.spec.vram.size() ||
                out.spec.vram.size() > keys) {
                throw std::runtime_error(
                    "the expert placement pins " + std::to_string(out.spec.vram.size()) +
                    " experts in VRAM, but only " + std::to_string(fit.frames) +
                    " frames fit beside the fixed allocations; lower the spec's vram share (or the file's vram "
                    "rows), or --max-context/--max-concurrency");
            }
        }
    } else if (out.all_in_vram) {
        const StartupPlacementInputs::Fit fit = inputs.probe(true);
        const bool fits = fit.frames + kFitMarginFrames >= keys && fit.frame_bytes >= 0;
        if (!fits) {
            throw std::runtime_error("--experts vram=all: every routed expert does not fit in VRAM beside "
                                     "the fully-mapped KV pool and the fixed allocations; lower the spec's "
                                     "vram share, or --max-context/--max-concurrency");
        }
        out.resident     = true;
        out.frame_target = fit.max_frames;
        const std::uint64_t floor_slots = kTierListAllowance;
        out.tier_expert_cap = floor_slots * inputs.stride +
                              static_cast<std::uint64_t>(static_cast<double>(floor_slots * inputs.stride) *
                                                         inputs.lock_overhead);
        const std::uint64_t kv_gib = fit.fixed_bytes >> 30;
        if (inputs.report) {
            inputs.report(DiagnosticLevel::Info,
                          "every expert fits in VRAM beside the fully-mapped KV pool (" + std::to_string(kv_gib) +
                              " GiB fixed): holding all " + std::to_string(keys) +
                              " resident -- nothing is lent or evicted; the fill's ~" +
                              std::to_string((floor_slots * inputs.stride) >> 20) +
                              " MiB RAM reader releases once the experts are loaded, leaving 0 host expert bytes");
        }
    } else {
        // Explicit --expert-ram-mib byte cap mode: keep existing byte-capped RAM tier + elastic frames.
        out.tier_expert_cap = inputs.expert_ram_bytes;
    }

    return out;
}

} // namespace infernix::models::offload
