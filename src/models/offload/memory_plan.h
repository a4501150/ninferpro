#pragma once

// The startup memory plans of an offloaded-MoE family (docs/maintainer/qwen3_8-flash-next-design.md
// §9.7, §9.8 define them for the first family; every offloaded family plans by the same law).
// Host RAM: what the experts may take once a reserve stays free for the system and every
// other allocation the engine will make is planned; one reserve covers every pinned allocation.
// Device memory: what the expert frames may take once the fixed allocations, a reserve for
// Infernix's own later allocations and the explicit VRAM headroom are left.
// The CUDA-graph executable bound (graph_bound) is family-specific and stays with the families.

#include "core/host_memory.h"
#include "core/vram_budget.h"
#include "infernix/types.h"

#include <cstdint>
#include <optional>
#include <string>

namespace infernix::models::offload {

inline constexpr std::uint64_t kLedgerGiB = 1ULL << 30;

struct HostMemoryDemand {
    // Physical memory left free for the OS and other programs (--ram-headroom-mib).
    std::uint64_t reserve = kDefaultRamHeadroomBytes;
    // Pinned expert banks (all layers).
    std::uint64_t expert_banks = 0;
    // The model's other pinned weights (the token embedding).
    std::uint64_t other_pinned = 0;
    // Pinned and mapped allocations made after the model loads (the Program's buffers).
    std::uint64_t later_pinned = 0;
    // The prefix cache's pinned Host tier (--host-context-mib), pinned when the Program starts.
    std::uint64_t prefix_cache = 0;
    // Large pageable allocations made after planning (the n-gram row cache).
    std::uint64_t pageable = 0;
    // Transient load staging (bounce and upload slots), freed when the load ends.
    std::uint64_t load_staging = 0;
    // The process's pageable growth after planning.
    std::uint64_t process_growth = kLedgerGiB;
    // Page-frame and lock bookkeeping, as a fraction of every pinned byte.
    double lock_overhead = 0.0025;
    // Full mode needs this much beyond the banks, so the system is not run at the reserve's edge.
    std::uint64_t full_margin = kLedgerGiB;
    // Explicit Host RAM byte cap for the experts (from --expert-ram-mib or a named RAM expert tier).
    std::optional<std::uint64_t> expert_cap;
};

enum class ExpertPlacement : std::uint8_t {
    Full, // every expert bank pinned in RAM
    Tier, // the SSD tier: RAM holds part of the experts; the rest is read from the artifact
};

struct HostMemoryLedger {
    HostMemorySnapshot snapshot;
    HostMemoryDemand demand;
    // Everything but the experts: other and later pins with their lock overhead, pageable caches,
    // staging and growth.
    std::uint64_t planned = 0;
    // What the experts may take (including their lock overhead), never more than full mode needs.
    std::uint64_t expert_ram = 0;
    // Full mode's need: the banks with their lock overhead plus the margin.
    std::uint64_t full_need = 0;
    // The commit limit, not physical memory, bounded expert_ram.
    bool commit_limited = false;
    // expert_cap bounded expert_ram; the cap asked for more than the ledger leaves (an error).
    bool capped               = false;
    bool cap_too_large        = false;
    ExpertPlacement placement = ExpertPlacement::Tier;

    // One log line: the inputs and the outcome.
    [[nodiscard]] std::string describe() const;
    // One plain line for the console: free RAM and where the experts go (describe() has every term).
    [[nodiscard]] std::string summary() const;
};

[[nodiscard]] HostMemoryLedger plan_host_memory(const HostMemorySnapshot& snapshot, const HostMemoryDemand& demand);

// ---------------------------------------------------------------- device memory

inline constexpr std::uint64_t kLedgerMiB = 1ULL << 20;
// Device memory one CUDA graph executable may take once instantiated (graphs are captured lazily,
// after sizing).
inline constexpr std::uint64_t kGraphExecutableBytes = 4 * kLedgerMiB;

struct VramDemand {
    // Explicit headroom left free for the display and other programs (--vram-headroom-mib).
    std::uint64_t headroom = kDefaultVramHeadroomBytes;
    // The frame pool shrinks at runtime when the display or another program needs memory.
    bool elastic = false;
    // CUDA graph executables the Program may instantiate after sizing, and what each may take.
    std::uint32_t graphs      = 0;
    std::uint64_t graph_bytes = kGraphExecutableBytes;
    // Device allocations still to be made besides the frames (taken from free memory).
    std::uint64_t fixed = 0;
    // One expert frame, and the most frames the residency uses.
    std::uint64_t frame_bytes = 0;
    std::uint32_t max_frames  = 0;
};

struct VramSizing {
    VramSnapshot snapshot;
    VramDemand demand;
    std::uint64_t headroom = 0; // left free for the display and other programs
    std::uint64_t reserve  = 0; // for Infernix's own allocations after sizing (graph executables)
    // What the frames may take; negative when the fixed allocations alone do not fit.
    std::int64_t frame_bytes = 0;
    std::uint32_t frames     = 0;

    // One log line: the inputs and the outcome.
    [[nodiscard]] std::string describe() const;
};

// The reserve for graph executables instantiated after sizing: max(256 MiB, 128 MiB + one
// allowance per graph), the graph count capped at 32 for an elastic pool, which absorbs the rest.
[[nodiscard]] std::uint64_t internal_reserve(std::uint32_t graphs, std::uint64_t graph_bytes, bool elastic);
// frame_bytes = F - fixed - headroom - reserve; frames = clamp(frame_bytes / frame size, 0, max_frames).
[[nodiscard]] VramSizing size_expert_frames(const VramSnapshot& snapshot, const VramDemand& demand);

// The frame count the free memory beside the pool supports now, in whole chunks.
[[nodiscard]] std::uint32_t frame_target(const VramDemand& demand, std::uint64_t chunk_bytes,
                                         const VramSnapshot& snapshot, std::uint64_t pool_bytes);

} // namespace infernix::models::offload
