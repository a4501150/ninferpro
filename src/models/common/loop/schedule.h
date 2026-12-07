#pragma once

// Model-agnostic virtual execution schedule for native looped-core transformers.
//
// A looped model executes prelude layers [0, core_start) once, core layers [core_start, core_end)
// `num_passes` times (sharing physical layer weights while isolating per-pass recurrent/KV/conv
// state), and coda layers [core_end, num_layers) once. Every virtual step receives a sequential
// per-kind state slot in execution order so state pools, KV pools, replay records, and
// prefix-cache state images align 1:1 with the execution sequence without remapping.

#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::common::loop {

struct LoopBounds {
    std::uint32_t core_start = 0;
    std::uint32_t core_end   = 0;
    std::uint32_t num_passes = 1; // 1 = unlooped identity schedule
};

struct LoopStep {
    std::uint32_t virtual_layer  = 0;  // 0 .. V-1 (execution order, prefix-cache group & waits)
    std::uint32_t physical_layer = 0;  // 0 .. L-1 (physical weights & routed experts)
    std::uint32_t pass           = 0;  // 0 for prelude / core pass 0 / coda; 1..T-1 for extra passes
    std::int32_t core_step       = -1; // 0 .. (core_end - core_start - 1) inside core when looped, else -1
    std::uint8_t kind            = 0;  // family-defined per-layer kind tag (e.g. sliding vs full attention)
    std::uint32_t state_slot     = 0;  // sequential index among virtual steps with this `kind`
    bool saves_pre_loop_state    = false; // true after physical layer core_start - 1 on pass 0
    bool starts_extra_pass       = false; // true before core_step == 0 on pass >= 1
    bool ends_core_pass          = false; // true after physical layer core_end - 1 on every core pass
    bool is_final_core_pass      = false; // true on pass == num_passes - 1 inside core (when T >= 2)
    bool is_final_pass_for_layer = true;  // true on pass 0 outside core, pass == T - 1 inside core

    [[nodiscard]] bool in_core() const noexcept { return core_step >= 0; }
};

struct LoopSchedule {
    LoopBounds bounds;
    std::uint32_t physical_layers = 0;
    std::vector<LoopStep> steps;
    std::vector<std::uint8_t> state_layer_kinds;     // length V: kind tag of each virtual step
    std::vector<std::uint32_t> state_counts_by_kind; // count of virtual layers per kind tag

    [[nodiscard]] bool looped() const noexcept { return bounds.num_passes >= 2; }
    [[nodiscard]] std::uint32_t virtual_layers() const noexcept {
        return static_cast<std::uint32_t>(steps.size());
    }
    [[nodiscard]] std::uint32_t state_count(std::uint8_t kind) const noexcept {
        return kind < state_counts_by_kind.size() ? state_counts_by_kind[kind] : 0U;
    }
};

/// Build the execution-order virtual schedule for `num_layers` physical layers.
/// `layer_kind_tags` must have size `num_layers`. When `bounds.num_passes <= 1`, produces the
/// exact identity schedule of length `num_layers`.
[[nodiscard]] LoopSchedule build_loop_schedule(std::uint32_t num_layers,
                                               std::span<const std::uint8_t> layer_kind_tags,
                                               LoopBounds bounds);

} // namespace infernix::models::common::loop
