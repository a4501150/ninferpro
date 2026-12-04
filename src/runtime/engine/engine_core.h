#pragma once

// Small fixed-capacity request execution for every backend.

#include "core/device.h"
#include "core/nvtx.h"
#include "infernix/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/request_record.h"
#include "runtime/engine/context_cache/hybrid_resource_manager.h"
#include "runtime/diagnostics.h"
#include "runtime/engine/scheduler.h"
#include "runtime/engine/generation_budget.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <functional>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace infernix::runtime {

// Requests reuse context through the Program's prefix cache, driven by HybridResourceManager
// (docs/maintainer/hybrid-prefix-cache-spec.md).
template <class Instance>
class EngineCore {

public:
    using ModelContract      = typename Instance::ModelContract;
    using ExecutionUnit      = typename ModelContract::ExecutionUnit;
    using UnitKind           = typename ModelContract::ExecutionUnitKind;
    using SequenceHandle     = typename ModelContract::SequenceHandle;
    using SourceCandidate    = typename ModelContract::SourceCandidate;
    using PendingBatch       = typename ModelContract::PendingBatch;
    using PreparedPrompt     = typename ModelContract::PreparedPrompt;
    using NgramArchive       = typename NgramArchiveOf<ModelContract>::type;
    using PublishedOutput    = typename ModelContract::PublishedOutput;
    using Request            = RequestRecord<ModelContract>;
    using Scheduling         = Scheduler<Request>;
    using RoundMembership    = typename Scheduling::RoundMembership;
    using ControlMembership  = typename Scheduling::ControlMembership;
    using ResourceManagement = HybridResourceManager<ModelContract>;
    using Clock              = std::chrono::steady_clock;

    class RoundMasks final : public TokenMaskProvider {
    public:
        std::array<decltype(&std::declval<Request&>().output), kMaximumConcurrency> outputs{};

        bool constrained(std::size_t row) const noexcept override {
            return outputs[row] && outputs[row]->constrained();
        }

        ReasoningBan reasoning_ban(std::size_t row) const noexcept override {
            return outputs[row] ? outputs[row]->reasoning_ban() : ReasoningBan{};
        }

        // Whether the round needs this provider: a row with a grammar, or one whose thinking is
        // open.
        bool needed(std::size_t row) const noexcept {
            return outputs[row] &&
                   (outputs[row]->constrained() || outputs[row]->reasoning_ban().active());
        }

        std::uint64_t fill(std::size_t row, std::span<const TokenId> drafts,
                           std::span<std::uint32_t> words) override {
            return outputs[row]->grammar_masks(drafts, words);
        }

        void uploaded(std::size_t row, std::size_t bytes) noexcept override {
            outputs[row]->constraint_uploaded(bytes);
        }
    };

    EngineCore(Instance& instance, DeviceContext& device, const EngineOptions& options);
    ~EngineCore() noexcept;

    // A Program with cache-tier work that advances outside requests (Qwen4Exp's prefix-cache Disk
    // tier, hybrid-prefix-cache-spec §17.1 rule 6): polled at the start of every worker step and,
    // while it reports work, every kBackgroundTick from the idle wait.
    static constexpr bool kProgramPollsBackground =
        requires(typename Instance::ModelContract::Program& program) {
            program.background_poll();
            { program.background_pending() } -> std::convertible_to<bool>;
        };
    static constexpr auto kBackgroundTick = std::chrono::milliseconds(2);

    // Under the execution lock, on the worker.
    void poll_background_locked() {
        if constexpr (kProgramPollsBackground) {
            instance_.program->background_poll();
            background_pending_ = instance_.program->background_pending();
        }
    }

    // A Program that resizes resources outside rounds (Qwen4Exp's expert cache, design §9.1)
    // asks for maintain() through a waker; the idle worker runs it under the execution lock.
    static constexpr bool kProgramMaintains =
        requires(typename Instance::ModelContract::Program& program) {
            program.maintain();
            program.set_maintenance_waker(std::function<void()>{});
        };

    void request_maintenance() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            maintenance_requested_ = true;
        }
        queue_cv_.notify_all();
    }

    // Refuses new submissions. At its next unit boundary the worker ends every queued and active
    // request with an Unavailable error and runs the Program's orderly Shutdown cleanup.
    void stop() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
    }

    EngineCore(const EngineCore&)            = delete;
    EngineCore& operator=(const EngineCore&) = delete;

    class Submission {
    public:
        Submission() noexcept = default;

        ~Submission() { reset(); }

        Submission(Submission&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)) {}

        Submission& operator=(Submission&& other) noexcept {
            if (this != &other) {
                reset();
                owner_   = std::exchange(other.owner_, nullptr);
                request_ = std::move(other.request_);
            }
            return *this;
        }

        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            const bool streaming = request_->consumer_mode == OutputConsumerMode::Streaming;
            if (streaming != (sink != nullptr)) {
                throw std::invalid_argument(
                    "GenerationHandle wait sink does not match its submitted consumer mode");
            }
            EngineCore* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

    private:
        Submission(EngineCore& owner, std::shared_ptr<Request> request) noexcept
            : owner_(&owner), request_(std::move(request)) {}

        void reset() noexcept {
            if (owner_ != nullptr && request_ != nullptr) {
                owner_->abandon_request(std::move(request_));
            }
            owner_ = nullptr;
        }

        EngineCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;

        friend class EngineCore;
    };

    Submission submit(PreparedPrompt prompt, PromptSummary prompt_summary, double prepare_seconds,
                      ResolvedRequestOptions options, OutputConsumerMode consumer_mode,
                      GenerationObservationOptions observation,
                      Clock::time_point pending_deadline = {});

    // execution_mutex_ for a caller outside the worker (status, export, placement requests).
    // std::mutex is not fair and the worker relocks it at the start of every step, so without the
    // waiter count such a call would wait until the Engine went idle; with it, it waits at most
    // one step.
    [[nodiscard]] std::unique_lock<std::mutex> lock_between_steps() const {
        external_waiters_.fetch_add(1, std::memory_order_acq_rel);
        struct Leave {
            std::atomic<unsigned>& waiters;
            ~Leave() { waiters.fetch_sub(1, std::memory_order_release); }
        } leave{external_waiters_};
        return std::unique_lock(execution_mutex_);
    }

    [[nodiscard]] MemorySummary memory_summary() const;

    [[nodiscard]] RuntimeStats runtime_stats() const {
        std::lock_guard lock(stats_mutex_);
        return published_stats_;
    }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_ && !failed_;
    }

    void reset_memory_peaks() noexcept {
        try {
            const auto lock = lock_between_steps();
            instance_.program->reset_memory_peaks();
        } catch (...) {}
    }

    // /admin/expert-placement (Qwen3.8-Flash-Next; see types.h). The lock serializes with round
    // execution, so the tables the status and export read are not mid-round. A model without an
    // expert cache reports unsupported and refuses switches.
    [[nodiscard]] ExpertPlacementReport expert_placement_status() const;
    [[nodiscard]] bool request_expert_placement(const ExpertPlacementSwitch& request,
                                                std::string* error = nullptr);
    [[nodiscard]] bool export_expert_placement_csv(std::string* csv,
                                                   std::string* error = nullptr);

private:
    enum class HostWorkClass : std::uint8_t {
        Decode,
        Prefill,
        Control,
    };

    using EngineHostPhase = RequestEngineHostPhase;

    [[nodiscard]] static nvtx::Name phase_range_name(EngineHostPhase phase) noexcept;

    struct ActiveExposure {
        std::shared_ptr<Request> request;
        std::uint32_t lane = 0;
    };

    struct ActiveExposureSet {
        std::array<ActiveExposure, kMaximumConcurrency> entries{};
        std::size_t size = 0;
    };

    struct HostPhaseMeasurement {
        Clock::time_point started;
        std::uint64_t accounted_before = 0;
        ActiveExposureSet exposed;
    };

    [[nodiscard]] static std::uint64_t elapsed_ns(Clock::time_point started,
                                                  Clock::time_point finished) noexcept;

    [[nodiscard]] ActiveExposureSet active_exposure_set() const;
    [[nodiscard]] HostPhaseMeasurement begin_host_phase() const;
    void set_host_work_class(HostWorkClass work_class,
                             std::span<const std::uint32_t> decode_lanes = {}) noexcept;
    [[nodiscard]] bool current_decode_contains(std::uint32_t lane) const noexcept;
    void add_class_host_time(std::uint64_t host_ns, std::uint64_t device_wait_ns) noexcept;
    void expose_engine_phase(const ActiveExposureSet& exposed, EngineHostPhase phase,
                             std::uint64_t elapsed) noexcept;
    void finish_engine_phase(const HostPhaseMeasurement& measurement,
                             EngineHostPhase phase) noexcept;
    void record_program_timing(runtime::ExecutionTiming timing,
                               const ActiveExposureSet& exposed) noexcept;
    void finish_program_call(const HostPhaseMeasurement& measurement,
                             runtime::ExecutionTiming timing) noexcept;
    void record_detail(std::uint64_t RuntimeHostWorkStats::*elapsed_member,
                       std::uint64_t RuntimeHostWorkStats::*invocation_member,
                       Clock::time_point started) noexcept;

    class EnginePhaseScope {
    public:
        EnginePhaseScope(EngineCore& owner, EngineHostPhase phase)
            : owner_(owner), phase_(phase), measurement_(owner.begin_host_phase()) {
            range_.emplace(phase_range_name(phase), nvtx::Category::Runtime);
        }

        ~EnginePhaseScope() { finish(); }

        EnginePhaseScope(const EnginePhaseScope&)            = delete;
        EnginePhaseScope& operator=(const EnginePhaseScope&) = delete;

        void pause_range() noexcept { range_.reset(); }

        void resume_range() noexcept {
            if (active_ && !range_) {
                range_.emplace(phase_range_name(phase_), nvtx::Category::Runtime);
            }
        }

        void checkpoint() noexcept {
            if (!active_) { return; }
            owner_.finish_engine_phase(measurement_, phase_);
            measurement_ = owner_.begin_host_phase();
        }

        void finish() noexcept {
            if (!active_) { return; }
            range_.reset();
            owner_.finish_engine_phase(measurement_, phase_);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        EngineHostPhase phase_;
        HostPhaseMeasurement measurement_;
        std::optional<nvtx::ScopedRange> range_;
        bool active_ = true;
    };

    class ProgramCallScope {
    public:
        explicit ProgramCallScope(EngineCore& owner)
            : owner_(owner), measurement_(owner.begin_host_phase()) {}

        ~ProgramCallScope() noexcept { finish(failed_timing_); }

        ProgramCallScope(const ProgramCallScope&)            = delete;
        ProgramCallScope& operator=(const ProgramCallScope&) = delete;

        [[nodiscard]] runtime::ExecutionTiming& failed_timing() noexcept { return failed_timing_; }

        void finish(runtime::ExecutionTiming timing) noexcept {
            if (!active_) { return; }
            owner_.finish_program_call(measurement_, timing);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        HostPhaseMeasurement measurement_;
        runtime::ExecutionTiming failed_timing_;
        bool active_ = true;
    };

    void publish_runtime_stats();

    // Coalesces admission-visible queue/resource changes. Ordinary prefill/decode progress does not
    // re-arm a temporarily blocked inspection.
    void request_admission_check() noexcept {
        admission_check_pending_.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool consume_admission_check() noexcept {
        return admission_check_pending_.exchange(false, std::memory_order_acq_rel);
    }

    struct MaterializingRequest {
        std::shared_ptr<Request> request;
        LaneId destination;
        BeginSummary summary;
        bool resumed = false;
    };

    struct AdmissionDecision {
        std::shared_ptr<Request> request;
        bool restoring = false;
        std::vector<SourceCandidate> sources;
        std::size_t current = 0;
    };

    enum class ReservationScope { Round, Prefill };

    // Request lifecycle, output publication, completion, cancellation, and expiry
    // (engine_core_requests.inl).
    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation);
    [[nodiscard]] std::optional<GenerationTimingObservation>
    record_committed_output(const std::shared_ptr<Request>& request, std::uint32_t accepted_tokens);
    void record_first_output(const std::shared_ptr<Request>& request);
    static void record_execution_work(GenerationWorkTiming& work, ExecutionTiming timing) noexcept;
    void append_output(const std::shared_ptr<Request>& request, PublishedOutput output,
                       std::optional<GenerationTimingObservation> timing = std::nullopt,
                       EnginePhaseScope* phase                           = nullptr);
    void publish_prompt_progress(const std::shared_ptr<Request>& request);
    void publish_generation_start(const std::shared_ptr<Request>& request, BeginSummary begin);

    void release_reserved_capacity() noexcept {
        std::lock_guard lock(queue_mutex_);
        if (outstanding_ != 0) { --outstanding_; }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            request->consumer_released = true;
            if (request->response_done && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_reserved_capacity(); }
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        request_admission_check();
        queue_cv_.notify_one();
        release_consumer(request);
    }

    bool mark_completed(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        return release;
    }

    void release_planning_state(const std::shared_ptr<Request>& request) noexcept {
        if (admission_decision_ && admission_decision_->request == request) {
            admission_decision_.reset();
        }
        if (!request->admitted_at) { finish_source_wait(request, Clock::now()); }
        request->suspended.reset();
        request->base_plan.reset();
    }

    void complete_error(const std::shared_ptr<Request>& request, std::exception_ptr error);
    // Ends the consumer's wait with `error` while the worker still owns the request. The worker
    // completes the request later with complete_error, which keeps this answer.
    void answer_error(const std::shared_ptr<Request>& request,
                      const std::exception_ptr& error) noexcept;
    void complete_success(const std::shared_ptr<Request>& request, FinishReason reason);
    void complete_cancelled(const std::shared_ptr<Request>& request);
    void complete_detached_cancelled(const std::shared_ptr<Request>& request);

    void remove_completed_slot(std::uint32_t lane) {
        slots_[lane].reset();
        request_admission_check();
        scheduler_.capacity_released();
    }

    // Publishes a resident request's committed preview. An output decoder that cannot publish it
    // (a tool call the parameter decoder refuses, a value past its nesting bound) fails this
    // request only: its lane is released unless the Program already released it, and the Engine
    // keeps serving. Returns nothing once the request has been failed.
    std::optional<PublishedOutput> commit_output(std::uint32_t lane,
                                                 const std::shared_ptr<Request>& request,
                                                 bool released);

    [[nodiscard]] std::array<bool, kMaximumConcurrency> snapshot_cancellations() const noexcept {
        std::array<bool, kMaximumConcurrency> cancelled{};
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                cancelled[lane] = slots_[lane]->cancelled.load(std::memory_order_acquire);
            }
        }
        return cancelled;
    }

    bool settle_terminal_requests(HostPhaseMeasurement& boundary);
    void cancel_active_requests(const std::array<bool, kMaximumConcurrency>& cancelled_at_boundary,
                                HostPhaseMeasurement& boundary);
    [[nodiscard]] bool expire_pending_requests();

    // Batch commit, prefill, decode, mixed rounds, and control batches
    // (engine_core_execution.inl).
    void commit_pending(PendingBatch&& pending, std::span<const std::uint32_t> lane_indices,
                        bool decode_round,
                        const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start);
    void resolve_prefill_progress(
        const std::shared_ptr<Request>& request,
        typename ModelContract::PrefillProgress&& progress,
        const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start);
    void run_prefill_step(std::uint32_t lane,
                          const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start);
    void run_decode_round(const RoundMembership& membership,
                          const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start);
    // The prefill turn this cycle would run, when its next call can ride in the decode round
    // (a Program with mixed rounds, Qwen3.8-Flash-Next): no context transaction is open, and the
    // lane holds its unit, is not cancelled and prefills (a replay keeps its own calls).
    std::optional<std::uint32_t> mixable_prefill();
    // A decode round whose Forward also runs `lane`'s next prompt call: the round commits as
    // run_decode_round's, then the call's progress resolves as run_prefill_step's (never its
    // prompt's last call, so it holds no pending token).
    void run_mixed_round(const RoundMembership& membership, std::uint32_t lane,
                         const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start);
    void run_control_batch(const ControlMembership& membership);

    // Admission, context transactions, reclamation, pausing, and unit reservation
    // (engine_core_admission.inl).
    void ensure_base_plan(const std::shared_ptr<Request>& request);

    [[nodiscard]] std::uint32_t free_lane_mask() const noexcept {
        std::uint32_t mask = 0;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (!slots_[lane] && (!materializing_ || materializing_->destination.value != lane)) {
                mask |= (1U << lane);
            }
        }
        return mask;
    }

    [[nodiscard]] std::optional<std::uint32_t> free_lane() const noexcept {
        const std::uint32_t mask = free_lane_mask();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if ((mask & (1U << lane)) != 0U) { return lane; }
        }
        return std::nullopt;
    }

    [[nodiscard]] std::uint32_t choose_free_lane(std::uint32_t free_mask,
                                                 const SourceCandidate& source) const noexcept {
        if constexpr (requires(const typename ModelContract::Program& program) {
                          {
                              program.hybrid_choose_lane(free_mask, source)
                          } -> std::convertible_to<std::uint32_t>;
                      }) {
            const std::uint32_t picked =
                instance_.program->hybrid_choose_lane(free_mask, source);
            if (picked < max_concurrency_ && (free_mask & (1U << picked)) != 0U) { return picked; }
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if ((free_mask & (1U << lane)) != 0U) { return lane; }
        }
        return 0U;
    }

    [[nodiscard]] bool resident_empty() const noexcept {
        return !materializing_ &&
               std::all_of(slots_.begin(), slots_.end(), [](const auto& p) { return !p; });
    }

    [[nodiscard]] bool has_older_resident(std::uint64_t ticket) const noexcept {
        return std::any_of(slots_.begin(), slots_.end(), [ticket](const auto& request) {
            return request && request->id < ticket;
        });
    }

    void record_context_work(const typename ModelContract::ContextProgress& progress);
    bool progress_context_transaction(HostPhaseMeasurement& boundary);
    // Evicts cached prefix blocks to cover `shortage`; when the cache cannot and `allow_pause`,
    // pauses the youngest resident (one older than `priority_ticket` is protected).
    bool reclaim(ContextResourceUsage shortage, bool allow_pause,
                 std::optional<std::uint64_t> priority_ticket = std::nullopt);
    bool pause_reclaim_victim(std::optional<std::uint64_t> priority_ticket);
    // A paused request keeps its ledger; its resume binding restores from the deepest cached
    // state and replays the rest.
    bool pause_resident(std::uint32_t lane);
    void finish_source_wait(const std::shared_ptr<Request>& request,
                            Clock::time_point now) noexcept;
    // --debug scheduler: an admission deferral, once per reason until the request binds.
    void trace_deferral(const std::shared_ptr<Request>& request, bool restoring,
                        std::uint8_t reason, const char* why, const SourceCandidate& source,
                        const ContextResourceUsage* shortage = nullptr);
    // A fresh request waiting with a useful source accrues source-wait time until it binds.
    void note_source_wait(const std::shared_ptr<Request>& request, const SourceCandidate& source,
                          bool restoring);
    // Hybrid prefix cache: copies the waiting FIFO head's Host-only blocks into spare Device cache
    // (hybrid-prefix-cache-spec §6.6).
    void prefetch_blocked_head();
    // Hybrid prefix cache: the sources of the requests waiting for admission are evicted last, the
    // request furthest back first (hybrid-prefix-cache-spec §9.6). Paused requests restore before
    // fresh ones, so they come first. A request no admission pass has planned yet is skipped.
    void hold_queued_sources();
    bool try_admit_one(bool restoring);
    void observe_scheduling(const std::shared_ptr<Request>& request,
                            GenerationSchedulingTransition transition, Clock::time_point now = {});
    void update_recovery(const std::shared_ptr<Request>& request, bool released = false);
    void reserve_resident_units(ReservationScope scope = ReservationScope::Round);

    // Worker loop, recovery, failure/shutdown cleanup, and step watchdog
    // (engine_core_worker.inl).
    // A RecoverableExecutionError (an expert record that could not be read, or a resident that
    // cannot obtain its legal unit): the requests holding lanes and the paused requests fail with
    // it, the Program discards their state, and queued requests keep waiting. False when this state
    // is not one it handles (a binding or materialization in flight) or the Program's cleanup
    // failed; the caller then fails everything, as for any other worker error.
    bool recover_locked(const std::exception_ptr& error) noexcept;
    // The worker holds execution_mutex_ across the failing operation and this cleanup, so no
    // Program introspection can observe a partially cleared physical state.
    void fail_all_locked(std::exception_ptr error, bool shutdown = false) noexcept;

    // One worker step holds every request, so a step whose work outside its prefill call takes
    // kLongStep, or that takes kLongPrefillStep in all, stalls all of them: it is reported at any
    // log level, at most once per kLongStepQuiet. A prefill call alone runs one chunk, which takes
    // over a second at production chunk sizes by design.
    static constexpr auto kLongStep        = std::chrono::seconds(1);
    static constexpr auto kLongPrefillStep = std::chrono::seconds(10);
    static constexpr auto kLongStepQuiet   = std::chrono::seconds(10);
    void warn_long_step(Clock::time_point started, Clock::time_point admitted,
                        Clock::time_point rounds) noexcept;
    void worker_loop() noexcept;

    Instance& instance_;
    DeviceContext& device_;
    const std::uint32_t max_context_;
    const std::uint32_t max_concurrency_;
    const std::size_t max_outstanding_;
    const std::chrono::milliseconds pending_timeout_;
    const bool queue_holds_;
    // Time-balanced decode-beside-prefill pacing state (worker thread only).
    static constexpr std::uint64_t kMaxPrefillDebtNs = 200'000'000ULL; // 200 ms cap
    static constexpr std::uint32_t kMaxPrefillSkips  = 4U;
    std::uint64_t decode_catchup_ns_                 = 0;
    std::uint32_t prefill_skips_                     = 0;
    ResourceManagement resources_;
    std::unique_ptr<NgramArchive> ngram_archive_;
    DiagnosticObserver diagnostics_;

    mutable std::mutex execution_mutex_;
    mutable std::atomic<unsigned> external_waiters_{0}; // see lock_between_steps
    mutable std::mutex queue_mutex_;
    mutable std::mutex stats_mutex_;
    std::condition_variable queue_cv_;
    Clock::time_point next_long_step_report_{};
    std::uint64_t long_steps_unreported_ = 0;
    std::deque<std::shared_ptr<Request>> pending_;
    std::size_t outstanding_              = 0;
    std::uint64_t next_request_id_        = 1;
    std::uint64_t next_publication_order_ = 1;
    std::array<std::shared_ptr<Request>, kMaximumConcurrency> slots_{};
    std::optional<MaterializingRequest> materializing_;
    std::optional<AdmissionDecision> admission_decision_;
    std::uint64_t admission_generation_ = 1;
    std::shared_ptr<Request> context_owner_;
    std::vector<std::shared_ptr<Request>> paused_;
    Scheduling scheduler_;
    std::array<bool, kMaximumConcurrency> runnable_units_{};
    std::atomic<bool> admission_check_pending_{false};
    std::uint64_t worker_accounted_elapsed_ns_ = 0;
    HostWorkClass current_host_work_class_     = HostWorkClass::Control;
    std::array<std::uint32_t, kMaximumConcurrency> current_decode_lanes_{};
    std::size_t current_decode_lane_count_ = 0;
    RuntimeStats cumulative_stats_;
    RuntimeStats published_stats_;
    bool stopping_              = false;
    bool maintenance_requested_ = false; // guarded by queue_mutex_
    bool background_pending_    = false; // the worker's own: set by poll_background_locked
    bool failed_                = false;
    std::thread worker_;
};

} // namespace infernix::runtime

#include "runtime/engine/engine_metrics.inl"
#include "runtime/engine/engine_core_requests.inl"
#include "runtime/engine/engine_core_admission.inl"
#include "runtime/engine/engine_core_execution.inl"
#include "runtime/engine/engine_core_worker.inl"
