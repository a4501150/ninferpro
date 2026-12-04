#pragma once

// Physical facts about one CUDA device's video memory: device-wide free/total memory and whether
// the device drives a display (NVML when present, else CUDA alone). No policy: sizing decisions
// live with their owners.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace infernix {

enum class DisplayState : std::uint8_t {
    Headless, // driver reports no active display
    Attached, // driver reports an active display
    Unknown,  // NVML unavailable or could not tell; callers treat it as Attached
};

struct VramSnapshot {
    std::size_t device_free  = 0; // cudaMemGetInfo
    std::size_t device_total = 0;
    DisplayState display     = DisplayState::Unknown;
};

// One device's source. query() may be called from any thread on which the device is current.
class VramBudgetSource {
public:
    virtual ~VramBudgetSource()                = default;
    [[nodiscard]] virtual VramSnapshot query() = 0;
};

// The source for `device`: NVML where present (loaded lazily; its absence never fails, it only
// leaves `display` unknown), else CUDA alone.
[[nodiscard]] std::unique_ptr<VramBudgetSource> open_vram_budget_source(int device);

namespace testing {
// Replaces every source opened afterwards with `fake` (tests of sizing and monitoring); an empty
// function restores the real sources.
void set_vram_budget_source(std::function<VramSnapshot()> fake);
} // namespace testing

} // namespace infernix
