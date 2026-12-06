#include "models/offload/frame_scratch.h"

#include "runtime/contract/execution.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <utility>

namespace infernix::models::offload {

namespace {

FrameScratch::Ops make_production_ops(ExpertResidency& residency) {
    FrameScratch::Ops ops;
    ops.resident  = [&residency] { return residency.resident(); };
    ops.can_lend  = [&residency](std::size_t bytes) { return residency.can_lend(bytes); };
    ops.lend      = [&residency](std::size_t bytes, cudaStream_t compute, std::span<const cudaStream_t> writers) {
        return residency.lend(bytes, compute, writers);
    };
    ops.split     = [&residency](ExpertResidency::FrameLease& lease, std::size_t keep_bytes) {
        return residency.split(lease, keep_bytes);
    };
    ops.give_back = [&residency](ExpertResidency::FrameLease& lease, cudaStream_t compute) {
        residency.give_back(lease, compute);
    };
    ops.allocate  = [](std::size_t bytes) -> FrameScratch::Ops::Allocation {
        auto buffer = std::make_shared<DeviceBuffer>(bytes);
        void* ptr   = buffer->p;
        return {.ptr = ptr, .bytes = bytes, .destroy = [b = std::move(buffer)]() mutable { b.reset(); }};
    };
    ops.synchronize = [](cudaStream_t stream) { CUDA_CHECK(cudaStreamSynchronize(stream)); };
    ops.now         = [] { return FrameScratch::Clock::now(); };
    return ops;
}

} // namespace

FrameScratch::FrameScratch(ExpertResidency& residency, DeviceContext& device, Config config, DiagnosticFn diagnostic)
    : FrameScratch(make_production_ops(residency), device.stream, std::move(config), std::move(diagnostic)) {}

FrameScratch::FrameScratch(Ops ops, cudaStream_t default_stream, Config config, DiagnosticFn diagnostic)
    : ops_(std::move(ops)), default_stream_(default_stream), config_(std::move(config)),
      diagnostic_(std::move(diagnostic)) {}

FrameScratch::~FrameScratch() noexcept {
    try {
        active_      = false;
        active_span_ = {};
        if (lease_.valid() && ops_.give_back) {
            ops_.give_back(lease_, default_stream_);
            lease_ = {};
        }
        if (fallback_.ptr != nullptr) { free_fallback(default_stream_); }
    } catch (...) {}
}

DeviceSpan FrameScratch::acquire(std::size_t bytes, cudaStream_t compute, std::span<const cudaStream_t> writers) {
    if (bytes == 0) { return {}; }
    if (active_) {
        if (bytes > active_span_.bytes) {
            throw std::logic_error("FrameScratch: cannot grow active allocation (" + config_.label + ")");
        }
        return {active_span_.data, bytes};
    }

    const bool resident = ops_.resident && ops_.resident();
    if (fallback_.ptr != nullptr) {
        if (resident && config_.cache_when_resident && fallback_.bytes >= bytes) {
            cached_idle_.store(false, std::memory_order_release);
            active_span_ = {fallback_.ptr, bytes};
            active_      = true;
            return active_span_;
        }
        free_fallback(compute);
    }

    if (!resident && ops_.can_lend && ops_.can_lend(bytes)) {
        lease_ = ops_.lend(bytes, compute, writers);
        if (lease_.valid()) {
            active_span_ = {lease_.memory.data, bytes};
            active_      = true;
            return active_span_;
        }
    }

    try {
        Ops::Allocation next = ops_.allocate ? ops_.allocate(bytes) : Ops::Allocation{};
        if (next.ptr == nullptr || next.bytes < bytes) {
            throw std::runtime_error("allocator returned an empty device buffer");
        }
        fallback_ = std::move(next);
    } catch (const std::exception& error) {
        throw runtime::RecoverableExecutionError(
            "the " + config_.label + " (" + std::to_string(bytes >> 20) +
            " MiB) could neither be lent from the expert cache nor allocated (" + error.what() + ")" +
            config_.oom_hint);
    }

    char where[64];
    std::snprintf(where, sizeof(where), " at %p", fallback_.ptr);
    if (resident) {
        emit("the " + config_.label + " allocated " + std::to_string(bytes >> 20) + " MiB in free VRAM" + where +
                 " (resident expert placement)",
             DiagnosticLevel::Debug);
    } else if (config_.warn_on_pressure) {
        emit("the " + config_.label + " could not be lent from the expert cache; " +
                 std::to_string(bytes >> 20) + " MiB are allocated for the prompt" + where,
             DiagnosticLevel::Warning);
    }
    active_span_ = {fallback_.ptr, bytes};
    active_      = true;
    return active_span_;
}

void FrameScratch::release_tail(std::size_t keep_bytes, cudaStream_t compute) {
    if (!active_ || !lease_.valid() || !ops_.split) { return; }
    ExpertResidency::FrameLease tail = ops_.split(lease_, keep_bytes);
    if (tail.valid() && ops_.give_back) { ops_.give_back(tail, compute); }
    active_span_.bytes = std::min(active_span_.bytes, lease_.memory.bytes);
}

void FrameScratch::release(cudaStream_t compute) {
    if (!active_) { return; }
    active_      = false;
    active_span_ = {};
    if (lease_.valid()) {
        if (ops_.give_back) { ops_.give_back(lease_, compute); }
        lease_ = {};
        return;
    }
    if (fallback_.ptr != nullptr) {
        if (config_.cache_when_resident && ops_.resident && ops_.resident()) {
            const auto now_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(current_time().time_since_epoch()).count();
            released_at_ns_.store(now_ns, std::memory_order_relaxed);
            cached_idle_.store(true, std::memory_order_release);
            return;
        }
        free_fallback(compute);
    }
}

bool FrameScratch::trim(cudaStream_t compute) {
    if (active_ || fallback_.ptr == nullptr) { return false; }
    const std::size_t bytes = fallback_.bytes;
    free_fallback(compute);
    emit("the " + config_.label + " released its cached " + std::to_string(bytes >> 20) + " MiB fallback buffer",
         DiagnosticLevel::Debug);
    return true;
}

bool FrameScratch::idle_due() const noexcept {
    if (!cached_idle_.load(std::memory_order_acquire)) { return false; }
    const auto now_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(current_time().time_since_epoch()).count();
    const auto grace_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(config_.idle_release).count();
    return now_ns - released_at_ns_.load(std::memory_order_relaxed) >= grace_ns;
}

void FrameScratch::free_fallback(cudaStream_t compute) {
    if (fallback_.ptr == nullptr) { return; }
    cached_idle_.store(false, std::memory_order_release);
    if (ops_.synchronize) { ops_.synchronize(compute); }
    Ops::Allocation dying = std::move(fallback_);
    fallback_             = {};
    if (dying.destroy) { dying.destroy(); }
}

void FrameScratch::emit(const std::string& message, DiagnosticLevel level) const noexcept {
    if (!diagnostic_) { return; }
    try {
        diagnostic_(message, level);
    } catch (...) {}
}

FrameScratch::Clock::time_point FrameScratch::current_time() const noexcept {
    if (ops_.now) {
        try {
            return ops_.now();
        } catch (...) {}
    }
    return Clock::now();
}

} // namespace infernix::models::offload
