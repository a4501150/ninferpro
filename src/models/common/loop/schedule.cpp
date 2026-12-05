#include "models/common/loop/schedule.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace infernix::models::common::loop {

LoopSchedule build_loop_schedule(std::uint32_t num_layers,
                                 std::span<const std::uint8_t> layer_kind_tags,
                                 LoopBounds bounds) {
    if (layer_kind_tags.size() != num_layers) {
        throw std::invalid_argument("loop schedule: layer_kind_tags size does not match num_layers");
    }
    if (bounds.num_passes == 0) {
        throw std::invalid_argument("loop schedule: num_passes must be >= 1");
    }
    if (bounds.num_passes >= 2 &&
        (bounds.core_start >= bounds.core_end || bounds.core_end > num_layers)) {
        throw std::invalid_argument("loop schedule: invalid core range [" +
                                    std::to_string(bounds.core_start) + ", " +
                                    std::to_string(bounds.core_end) + ") for " +
                                    std::to_string(num_layers) + " layers");
    }

    std::uint8_t max_kind = 0;
    for (const std::uint8_t k : layer_kind_tags) { max_kind = std::max(max_kind, k); }

    LoopSchedule out;
    out.bounds          = bounds;
    out.physical_layers = num_layers;
    out.state_counts_by_kind.assign(static_cast<std::size_t>(max_kind) + 1U, 0U);

    const std::uint32_t core_len = bounds.num_passes >= 2 ? (bounds.core_end - bounds.core_start) : 0U;
    const std::uint32_t total_v  = num_layers + (bounds.num_passes - 1U) * core_len;
    out.steps.reserve(total_v);
    out.state_layer_kinds.reserve(total_v);

    auto push = [&](std::uint32_t phys, std::uint32_t pass, std::int32_t core_step) {
        const std::uint8_t kind = layer_kind_tags[phys];
        LoopStep step;
        step.virtual_layer  = static_cast<std::uint32_t>(out.steps.size());
        step.physical_layer = phys;
        step.pass           = pass;
        step.core_step      = core_step;
        step.kind           = kind;
        step.state_slot     = out.state_counts_by_kind[kind]++;
        if (bounds.num_passes >= 2) {
            const bool in_core = phys >= bounds.core_start && phys < bounds.core_end;
            step.save_anchor_after   = (pass == 0 && bounds.core_start > 0 && phys == bounds.core_start - 1U);
            step.run_workspace_entry = (pass >= 1 && core_step == 0);
            step.save_mprev_after    = (phys == bounds.core_end - 1U);
            step.is_final_core_pass  = (in_core && pass == bounds.num_passes - 1U);
            step.is_final_pass_for_layer = in_core ? (pass == bounds.num_passes - 1U) : (pass == 0);
        } else {
            step.is_final_pass_for_layer = true;
        }
        out.steps.push_back(step);
        out.state_layer_kinds.push_back(kind);
    };

    if (bounds.num_passes == 1) {
        for (std::uint32_t l = 0; l < num_layers; ++l) { push(l, 0U, -1); }
        return out;
    }

    // Prelude [0, core_start) + Core pass 0 [core_start, core_end).
    for (std::uint32_t l = 0; l < bounds.core_end; ++l) { push(l, 0U, -1); }
    // Extra core passes p = 1 .. num_passes - 1 over [core_start, core_end).
    for (std::uint32_t p = 1; p < bounds.num_passes; ++p) {
        for (std::uint32_t i = 0; i < core_len; ++i) {
            push(bounds.core_start + i, p, static_cast<std::int32_t>(i));
        }
    }
    // Coda [core_end, num_layers).
    for (std::uint32_t l = bounds.core_end; l < num_layers; ++l) { push(l, 0U, -1); }

    return out;
}

} // namespace infernix::models::common::loop
