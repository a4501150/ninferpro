#pragma once

// Transient GPU scratch backed by lent expert-cache frames when available, with a DeviceBuffer
// fallback when the residency cannot lend (either because resident_experts holds every expert and
// disables lending, or because an offloaded cache shrank under VRAM pressure).
//
// In resident mode with caching enabled, the fallback buffer allocates without warning, reuses the
// same device memory across back-to-back acquire/release cycles with no stream sync or realloc
// churn, and frees only on trim() (idle grace period, VRAM pressure, or placement switch) or
// destruction. In non-resident mode a fallback is temporary: it optionally logs a Warning and
// synchronizes and frees on release() so VRAM returns under pressure and later calls can lend
// again.

#include "core/arena.h"
#include "core/device.h"
#include "infernix/types.h"
#include "models/offload/expert_residency.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace infernix::models::offload {

class FrameScratch {
public:
    using Clock = std::chrono::steady_clock;

    struct Config {
        std::string label;                     // diagnostic name, e.g. "prefill workspace"
        std::string oom_hint;                  // optional suffix on RecoverableExecutionError
        bool warn_on_pressure    = true;       // emit Warning when !resident() and lending failed
        bool cache_when_resident = false;      // keep fallback across release() while resident() is true
        std::chrono::seconds idle_release{60}; // grace period before idle_due() becomes true
    };

    using DiagnosticFn = std::function<void(const std::string&, DiagnosticLevel)>;

    // Operations table: the production constructor binds to ExpertResidency + DeviceBuffer; tests
    // may inject host-only fakes for deterministic state-machine and OOM coverage.
    struct Ops {
        struct Allocation {
            void* ptr         = nullptr;
            std::size_t bytes = 0;
            std::function<void()> destroy;
        };

        std::function<bool()> resident;
        std::function<bool(std::size_t)> can_lend;
        std::function<ExpertResidency::FrameLease(std::size_t, cudaStream_t, std::span<const cudaStream_t>)> lend;
        std::function<ExpertResidency::FrameLease(ExpertResidency::FrameLease&, std::size_t)> split;
        std::function<void(ExpertResidency::FrameLease&, cudaStream_t)> give_back;
        std::function<Allocation(std::size_t)> allocate;
        std::function<void(cudaStream_t)> synchronize;
        std::function<Clock::time_point()> now;
    };

    FrameScratch(ExpertResidency& residency, DeviceContext& device, Config config, DiagnosticFn diagnostic = {});
    FrameScratch(Ops ops, cudaStream_t default_stream, Config config, DiagnosticFn diagnostic = {});
    ~FrameScratch() noexcept;

    FrameScratch(const FrameScratch&)            = delete;
    FrameScratch& operator=(const FrameScratch&) = delete;

    // Acquires at least `bytes` of device scratch. Idempotent while active for <= active bytes.
    // Throws runtime::RecoverableExecutionError if neither lending nor allocation succeeds.
    DeviceSpan acquire(std::size_t bytes, cudaStream_t compute, std::span<const cudaStream_t> writers = {});

    // Shrinks an active lent lease to its first `keep_bytes`, returning the tail frames on
    // `compute`. No-op for a fallback allocation.
    void release_tail(std::size_t keep_bytes, cudaStream_t compute);

    // Ends the current use. Returns lent frames immediately on `compute`. A fallback buffer stays
    // cached without syncing when `cache_when_resident` and `resident()` hold; otherwise it
    // synchronizes `compute` and frees immediately.
    void release(cudaStream_t compute);

    // Synchronizes `compute` and frees an idle cached fallback buffer. No-op while active or when
    // nothing is cached. Returns true if a cached buffer was freed.
    bool trim(cudaStream_t compute);

    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] bool lent() const noexcept { return lease_.valid(); }
    [[nodiscard]] std::uint32_t lent_frames() const noexcept { return lease_.valid() ? lease_.count : 0U; }
    [[nodiscard]] DeviceSpan span() const noexcept { return active_ ? active_span_ : DeviceSpan{}; }
    [[nodiscard]] std::size_t fallback_bytes() const noexcept { return fallback_.bytes; }

    // Lock-free checks safe from the VRAM monitor thread.
    [[nodiscard]] bool has_cached() const noexcept { return cached_idle_.load(std::memory_order_acquire); }
    [[nodiscard]] bool idle_due() const noexcept;

private:
    void free_fallback(cudaStream_t compute);
    void emit(const std::string& message, DiagnosticLevel level) const noexcept;
    [[nodiscard]] Clock::time_point current_time() const noexcept;

    Ops ops_;
    cudaStream_t default_stream_ = nullptr;
    Config config_;
    DiagnosticFn diagnostic_;

    ExpertResidency::FrameLease lease_;
    Ops::Allocation fallback_;
    DeviceSpan active_span_{};
    bool active_ = false;

    std::atomic<bool> cached_idle_{false};
    std::atomic<std::int64_t> released_at_ns_{0};
};

} // namespace infernix::models::offload
