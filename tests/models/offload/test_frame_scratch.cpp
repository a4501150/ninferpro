// Shared FrameScratch lifecycle tests (models/offload/frame_scratch.h): offload frame lending,
// lease tail splitting, non-resident pressure fallback with warning, silent resident fallback
// caching and reuse without sync/alloc churn, idle/pressure trimming, OOM recovery, destructor
// cleanup, and a minimal CUDA production-constructor check.

#include "models/offload/frame_scratch.h"

#include "core/device.h"
#include "runtime/contract/execution.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::models::offload;

namespace {

constexpr std::size_t kMiB = 1ULL << 20;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct FakeResidency {
    bool resident               = false;
    bool can_lend               = true;
    std::size_t pitch           = kMiB;
    std::uint32_t next_frame    = 1;
    std::uint32_t lent_frames   = 0;
    std::uint32_t lends         = 0;
    std::uint32_t splits        = 0;
    std::uint32_t give_backs    = 0;
    std::uint32_t allocs        = 0;
    std::uint32_t frees         = 0;
    std::uint32_t live_allocs   = 0;
    std::uint32_t syncs         = 0;
    bool fail_allocate          = false;
    std::uintptr_t next_addr    = 0x10000000ULL;
    FrameScratch::Clock::time_point clock{std::chrono::seconds{1000}};

    struct DiagnosticRecord {
        DiagnosticLevel level;
        std::string message;
    };
    std::vector<DiagnosticRecord> diagnostics;

    FrameScratch::Ops ops() {
        FrameScratch::Ops o;
        o.resident = [this] { return resident; };
        o.can_lend = [this](std::size_t) { return !resident && can_lend; };
        o.lend     = [this](std::size_t bytes, cudaStream_t, std::span<const cudaStream_t>) {
            ++lends;
            const auto frames = static_cast<std::uint32_t>((bytes + pitch - 1) / pitch);
            ExpertResidency::FrameLease lease;
            lease.pool   = 0;
            lease.first  = next_frame;
            lease.count  = frames;
            lease.memory = {reinterpret_cast<void*>(0x20000000ULL + static_cast<std::uintptr_t>(next_frame) * pitch),
                            static_cast<std::size_t>(frames) * pitch};
            next_frame += frames;
            lent_frames += frames;
            return lease;
        };
        o.split = [this](ExpertResidency::FrameLease& lease, std::size_t keep_bytes) {
            ++splits;
            const auto keep = static_cast<std::uint32_t>((keep_bytes + pitch - 1) / pitch);
            if (!lease.valid() || keep >= lease.count) { return ExpertResidency::FrameLease{}; }
            ExpertResidency::FrameLease tail;
            tail.pool   = lease.pool;
            tail.first  = lease.first + keep;
            tail.count  = lease.count - keep;
            tail.memory = {static_cast<std::byte*>(lease.memory.data) + static_cast<std::size_t>(keep) * pitch,
                           static_cast<std::size_t>(tail.count) * pitch};
            lease.count        = keep;
            lease.memory.bytes = static_cast<std::size_t>(keep) * pitch;
            return tail;
        };
        o.give_back = [this](ExpertResidency::FrameLease& lease, cudaStream_t) {
            if (!lease.valid()) { return; }
            ++give_backs;
            require(lent_frames >= lease.count, "give_back returned more frames than lent");
            lent_frames -= lease.count;
            lease = {};
        };
        o.allocate = [this](std::size_t bytes) -> FrameScratch::Ops::Allocation {
            if (fail_allocate) { throw std::runtime_error("out of memory"); }
            ++allocs;
            ++live_allocs;
            void* ptr = reinterpret_cast<void*>(next_addr);
            next_addr += bytes + kMiB;
            return {.ptr     = ptr,
                    .bytes   = bytes,
                    .destroy = [this] {
                        ++frees;
                        require(live_allocs > 0, "double free detected");
                        --live_allocs;
                    }};
        };
        o.synchronize = [this](cudaStream_t) { ++syncs; };
        o.now         = [this] { return clock; };
        return o;
    }

    FrameScratch::DiagnosticFn diag() {
        return [this](const std::string& msg, DiagnosticLevel level) { diagnostics.push_back({level, msg}); };
    }

    std::size_t warning_count() const {
        std::size_t n = 0;
        for (const auto& d : diagnostics) {
            if (d.level == DiagnosticLevel::Warning) { ++n; }
        }
        return n;
    }
};

void test_offload_lend_and_release() {
    FakeResidency f;
    FrameScratch scratch(f.ops(), nullptr,
                         {.label = "prefill workspace", .warn_on_pressure = true, .cache_when_resident = true},
                         f.diag());
    const DeviceSpan first = scratch.acquire(8 * kMiB, nullptr);
    require(first.data != nullptr && first.bytes == 8 * kMiB, "offload acquire returns requested span");
    require(scratch.active() && scratch.lent() && scratch.lent_frames() == 8, "offload acquire lends 8 frames");
    require(f.lends == 1 && f.allocs == 0 && f.syncs == 0, "offload acquire avoids fallback alloc and sync");
    require(f.diagnostics.empty(), "offload lending emits no diagnostic");

    // Idempotent acquire while active for <= active bytes.
    const DeviceSpan same = scratch.acquire(4 * kMiB, nullptr);
    require(same.data == first.data && same.bytes == 4 * kMiB, "active re-acquire returns same base");
    require(f.lends == 1, "active re-acquire does not lend again");

    // Growing while active is a contract error.
    bool threw_grow = false;
    try {
        (void)scratch.acquire(16 * kMiB, nullptr);
    } catch (const std::logic_error&) { threw_grow = true; }
    require(threw_grow, "growing an active scratch throws logic_error");

    scratch.release(nullptr);
    require(!scratch.active() && !scratch.lent() && scratch.lent_frames() == 0, "release returns lent frames");
    require(f.give_backs == 1 && f.lent_frames == 0 && f.syncs == 0, "offload release is stream-ordered");
    require(!scratch.has_cached() && !scratch.idle_due(), "offload lease leaves nothing cached");
}

void test_offload_release_tail_split() {
    FakeResidency f;
    FrameScratch scratch(f.ops(), nullptr,
                         {.label = "Vision window", .warn_on_pressure = false, .cache_when_resident = false}, f.diag());
    const DeviceSpan span = scratch.acquire(12 * kMiB, nullptr);
    require(span.bytes == 12 * kMiB && scratch.lent_frames() == 12, "vision window lends 12 frames");

    scratch.release_tail(4 * kMiB, nullptr);
    require(f.splits == 1 && f.give_backs == 1 && f.lent_frames == 4, "release_tail returns 8 tail frames");
    require(scratch.lent_frames() == 4 && scratch.span().bytes == 4 * kMiB, "lease shrinks to handoff size");

    scratch.release(nullptr);
    require(f.give_backs == 2 && f.lent_frames == 0 && f.syncs == 0, "final release returns handoff frames");
}

void test_non_resident_pressure_fallback_warns_and_releases() {
    FakeResidency f;
    f.resident = false;
    f.can_lend = false;
    FrameScratch scratch(f.ops(), nullptr,
                         {.label = "prefill workspace", .warn_on_pressure = true, .cache_when_resident = true},
                         f.diag());

    const DeviceSpan span = scratch.acquire(16 * kMiB, nullptr);
    require(span.data != nullptr && span.bytes == 16 * kMiB, "pressure fallback allocates requested bytes");
    require(!scratch.lent() && scratch.lent_frames() == 0 && scratch.fallback_bytes() == 16 * kMiB,
            "pressure fallback tracks fallback bytes without frames");
    require(f.allocs == 1 && f.live_allocs == 1, "one fallback allocation");
    require(f.warning_count() == 1 &&
                f.diagnostics.front().message.find("could not be lent from the expert cache") != std::string::npos,
            "non-resident pressure fallback emits Warning");

    // In non-resident mode release must free immediately rather than cache.
    scratch.release(nullptr);
    require(!scratch.active() && !scratch.has_cached() && scratch.fallback_bytes() == 0,
            "non-resident fallback is not cached after release");
    require(f.syncs == 1 && f.frees == 1 && f.live_allocs == 0, "non-resident release syncs and frees");

    // Once cache grows back, the next prompt lends again.
    f.can_lend             = true;
    const DeviceSpan again = scratch.acquire(16 * kMiB, nullptr);
    require(again.data != nullptr && scratch.lent() && f.lends == 1 && f.allocs == 1,
            "later acquire resumes frame lending once cache can lend");
    scratch.release(nullptr);
    require(f.lent_frames == 0, "frames returned");
}

void test_resident_caches_reuses_and_trims() {
    FakeResidency f;
    f.resident = true;
    f.can_lend = false;
    FrameScratch scratch(f.ops(), nullptr,
                         {.label               = "prefill workspace",
                          .warn_on_pressure    = true,
                          .cache_when_resident = true,
                          .idle_release        = std::chrono::seconds{60}},
                         f.diag());

    const DeviceSpan first = scratch.acquire(32 * kMiB, nullptr);
    require(first.data != nullptr && first.bytes == 32 * kMiB, "resident fallback allocates");
    require(f.allocs == 1 && f.lends == 0 && f.syncs == 0 && f.frees == 0, "resident allocates once with no sync");
    require(f.warning_count() == 0, "resident placement emits zero warnings");

    // Prompt end: keeps buffer cached with zero sync and zero free.
    scratch.release(nullptr);
    require(!scratch.active() && scratch.has_cached() && !scratch.idle_due(), "cached idle before grace period");
    require(f.syncs == 0 && f.frees == 0 && f.live_allocs == 1, "resident release avoids sync and free");

    // Single-agent turn gap (30s < 60s): still not idle-due, next prompt reuses exact pointer.
    f.clock += std::chrono::seconds{30};
    require(!scratch.idle_due(), "not idle-due at 30s");
    const DeviceSpan second = scratch.acquire(32 * kMiB, nullptr);
    require(second.data == first.data && second.bytes == 32 * kMiB, "resident acquire reuses cached buffer");
    require(f.allocs == 1 && f.syncs == 0 && f.frees == 0 && f.warning_count() == 0,
            "resident reuse has zero alloc/sync/free/warning");
    require(!scratch.has_cached() && !scratch.idle_due(), "active scratch is not idle-cached");

    // trim() while active must be a no-op.
    require(!scratch.trim(nullptr) && f.frees == 0 && scratch.active(), "trim while active does nothing");

    // Smaller request also reuses the cached buffer.
    scratch.release(nullptr);
    const DeviceSpan smaller = scratch.acquire(16 * kMiB, nullptr);
    require(smaller.data == first.data && smaller.bytes == 16 * kMiB && f.allocs == 1,
            "smaller resident acquire reuses cached buffer");
    scratch.release(nullptr);

    // Grace period elapses: idle_due flips true and trim() synchronizes and frees.
    f.clock += std::chrono::seconds{59};
    require(!scratch.idle_due(), "not idle-due at 59s");
    f.clock += std::chrono::seconds{1};
    require(scratch.idle_due(), "idle-due at 60s");
    require(scratch.trim(nullptr), "trim frees cached buffer");
    require(!scratch.has_cached() && !scratch.idle_due() && scratch.fallback_bytes() == 0, "buffer trimmed");
    require(f.syncs == 1 && f.frees == 1 && f.live_allocs == 0, "trim syncs and frees once");
    require(!scratch.trim(nullptr) && f.syncs == 1, "second trim is a no-op");
}

void test_resident_grow_and_uncached_vision() {
    FakeResidency f;
    f.resident = true;
    f.can_lend = false;

    // Cached scratch growing beyond cached size replaces the old buffer cleanly.
    FrameScratch reusable(f.ops(), nullptr,
                          {.label = "prefill workspace", .warn_on_pressure = true, .cache_when_resident = true},
                          f.diag());
    const DeviceSpan small = reusable.acquire(8 * kMiB, nullptr);
    reusable.release(nullptr);
    const DeviceSpan bigger = reusable.acquire(16 * kMiB, nullptr);
    require(bigger.data != small.data && bigger.bytes == 16 * kMiB, "larger acquire replaces cached buffer");
    require(f.allocs == 2 && f.syncs == 1 && f.frees == 1 && f.live_allocs == 1 && f.warning_count() == 0,
            "replacement syncs old buffer, allocates new without warning");
    reusable.release(nullptr);
    require(reusable.trim(nullptr) && f.live_allocs == 0, "trimmed cleanly");

    // Vision-style scratch (cache_when_resident = false) frees on release without warning.
    FakeResidency fv;
    fv.resident = true;
    fv.can_lend = false;
    FrameScratch vision(fv.ops(), nullptr,
                        {.label = "vision encode", .warn_on_pressure = false, .cache_when_resident = false}, fv.diag());
    const DeviceSpan vspan = vision.acquire(10 * kMiB, nullptr);
    require(vspan.bytes == 10 * kMiB && !vision.lent() && fv.warning_count() == 0, "vision fallback silent");
    vision.release_tail(2 * kMiB, nullptr); // no-op on fallback
    require(fv.splits == 0 && fv.give_backs == 0, "release_tail is a no-op on fallback");
    vision.release(nullptr);
    require(!vision.has_cached() && fv.syncs == 1 && fv.frees == 1 && fv.live_allocs == 0,
            "uncached vision frees immediately on release");
}

void test_oom_throws_recoverable_and_leaves_clean_state() {
    FakeResidency f;
    f.resident      = true;
    f.can_lend      = false;
    f.fail_allocate = true;
    FrameScratch scratch(f.ops(), nullptr,
                         {.label               = "prefill workspace",
                          .oom_hint            = "; a smaller --prefill-chunk needs less",
                          .warn_on_pressure    = true,
                          .cache_when_resident = true},
                         f.diag());

    bool caught = false;
    try {
        (void)scratch.acquire(64 * kMiB, nullptr);
    } catch (const runtime::RecoverableExecutionError& error) {
        const std::string what = error.what();
        caught = what.find("prefill workspace") != std::string::npos &&
                 what.find("64 MiB") != std::string::npos &&
                 what.find("out of memory") != std::string::npos &&
                 what.find("--prefill-chunk") != std::string::npos;
    }
    require(caught, "OOM throws RecoverableExecutionError with label, size, cause, and hint");
    require(!scratch.active() && !scratch.has_cached() && f.live_allocs == 0, "OOM leaves scratch inactive");

    // Subsequent acquire succeeds once memory is available again.
    f.fail_allocate      = false;
    const DeviceSpan ok  = scratch.acquire(64 * kMiB, nullptr);
    require(ok.data != nullptr && ok.bytes == 64 * kMiB && scratch.active(), "scratch recovers after OOM");
    scratch.release(nullptr);
    require(scratch.trim(nullptr) && f.live_allocs == 0, "recovered scratch cleans up");
}

void test_destructor_and_edge_cases() {
    // Active lease destroyed -> give_back called.
    FakeResidency fl;
    {
        FrameScratch scratch(fl.ops(), nullptr, {.label = "vision encode"}, fl.diag());
        (void)scratch.acquire(4 * kMiB, nullptr);
        require(fl.lent_frames == 4, "4 frames lent");
    }
    require(fl.lent_frames == 0 && fl.give_backs == 1, "destructor returns active lease");

    // Cached resident fallback destroyed -> synchronized and freed.
    FakeResidency fr;
    fr.resident = true;
    fr.can_lend = false;
    {
        FrameScratch scratch(fr.ops(), nullptr, {.label = "prefill workspace", .cache_when_resident = true}, fr.diag());
        require(scratch.acquire(0, nullptr).data == nullptr && !scratch.active(), "zero-byte acquire is a no-op");
        (void)scratch.acquire(8 * kMiB, nullptr);
        scratch.release(nullptr);
        require(fr.live_allocs == 1 && fr.syncs == 0, "cached before destruction");
    }
    require(fr.live_allocs == 0 && fr.frees == 1 && fr.syncs == 1, "destructor syncs and frees cached fallback");

    // Resident -> non-resident transition releases cached fallback and resumes lending.
    FakeResidency ft;
    ft.resident = true;
    ft.can_lend = false;
    {
        FrameScratch scratch(ft.ops(), nullptr, {.label = "prefill workspace", .cache_when_resident = true}, ft.diag());
        (void)scratch.acquire(8 * kMiB, nullptr);
        scratch.release(nullptr);
        require(scratch.has_cached() && ft.live_allocs == 1, "cached in resident mode");

        ft.resident = false;
        ft.can_lend = true;
        const DeviceSpan lent = scratch.acquire(8 * kMiB, nullptr);
        require(lent.data != nullptr && scratch.lent() && ft.live_allocs == 0 && ft.frees == 1 && ft.syncs == 1,
                "leaving resident mode frees cached fallback and lends frames");
        scratch.release(nullptr);
    }
    require(ft.lent_frames == 0, "all frames returned");
}

void test_production_cuda_resident_and_pressure() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (count_err == cudaErrorNoDevice || count_err == cudaErrorInsufficientDriver || count == 0) {
        std::printf("test_frame_scratch: skipping CUDA production check (no usable device)\n");
        return;
    }
    CUDA_CHECK(count_err);

    DeviceContext device(0);
    const ExpertBankGeometry geom{.banks = 1, .experts_per_bank = 8, .top_k = 2};
    std::vector<const std::uint8_t*> banks(1, nullptr);
    ExpertResidency residency(geom, std::move(banks), 4096, 4, device.device);

    std::vector<DiagnosticLevel> levels;
    auto diag = [&](const std::string&, DiagnosticLevel level) { levels.push_back(level); };

    // Non-resident with 0 frames: real DeviceBuffer fallback emits Warning and frees on release.
    {
        FrameScratch scratch(residency, device,
                             {.label = "prefill workspace", .warn_on_pressure = true, .cache_when_resident = true},
                             diag);
        const DeviceSpan span = scratch.acquire(kMiB, device.stream);
        require(span.data != nullptr && span.bytes == kMiB && !scratch.lent(),
                "production non-resident fallback allocates on GPU");
        CUDA_CHECK(cudaMemsetAsync(span.data, 0x5A, span.bytes, device.stream));
        require(levels.size() == 1 && levels.front() == DiagnosticLevel::Warning,
                "production non-resident fallback emits Warning");
        scratch.release(device.stream);
        require(!scratch.has_cached() && scratch.fallback_bytes() == 0,
                "production non-resident fallback frees on release");
    }

    // Resident placement: real DeviceBuffer fallback emits no Warning, reuses exact GPU pointer,
    // and frees cleanly on trim().
    levels.clear();
    residency.mark_resident();
    {
        FrameScratch scratch(residency, device,
                             {.label               = "prefill workspace",
                              .warn_on_pressure    = true,
                              .cache_when_resident = true,
                              .idle_release        = std::chrono::seconds{0}},
                             diag);
        const DeviceSpan first = scratch.acquire(kMiB, device.stream);
        require(first.data != nullptr && first.bytes == kMiB && !scratch.lent(),
                "production resident fallback allocates on GPU");
        CUDA_CHECK(cudaMemsetAsync(first.data, 0x3C, first.bytes, device.stream));
        for (DiagnosticLevel level : levels) {
            require(level != DiagnosticLevel::Warning, "production resident allocation must not emit Warning");
        }
        scratch.release(device.stream);
        require(scratch.has_cached() && scratch.fallback_bytes() == kMiB, "production resident caches fallback");

        const DeviceSpan second = scratch.acquire(kMiB, device.stream);
        require(second.data == first.data && second.bytes == kMiB,
                "production resident reuses identical GPU address");
        CUDA_CHECK(cudaMemsetAsync(second.data, 0x7E, second.bytes, device.stream));
        scratch.release(device.stream);
        require(scratch.idle_due(), "zero-grace idle_due is true immediately");
        require(scratch.trim(device.stream), "production trim frees cached GPU buffer");
        require(!scratch.has_cached() && scratch.fallback_bytes() == 0, "production buffer cleared after trim");
    }
}

} // namespace

int main() {
    test_offload_lend_and_release();
    test_offload_release_tail_split();
    test_non_resident_pressure_fallback_warns_and_releases();
    test_resident_caches_reuses_and_trims();
    test_resident_grow_and_uncached_vision();
    test_oom_throws_recoverable_and_leaves_clean_state();
    test_destructor_and_edge_cases();
    test_production_cuda_resident_and_pressure();
    std::printf("test_frame_scratch: all passed\n");
    return 0;
}
