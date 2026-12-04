#pragma once

namespace infernix::runtime {

template <class Instance>
EngineCore<Instance>::EngineCore(Instance& instance, DeviceContext& device,
                                 const EngineOptions& options)
    : instance_(instance), device_(device), max_context_(options.max_context),
      max_concurrency_(options.max_concurrency),
      max_outstanding_(static_cast<std::size_t>(options.max_concurrency) +
                       options.max_pending_requests),
      pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)),
      queue_holds_(options.context_cache.enabled && options.context_cache.hybrid.queue_holds) {
    if (max_concurrency_ == 0 || max_concurrency_ > kMaximumConcurrency ||
        options.max_pending_requests == 0 || pending_timeout_.count() <= 0) {
        throw std::invalid_argument("Engine core bounds are invalid");
    }
    paused_.reserve(max_outstanding_);
    if constexpr (kHasNgramArchive<ModelContract>) {
        if (options.speculative.ngram_archive_bytes != 0) {
            ngram_archive_ = std::make_unique<NgramArchive>(typename NgramArchive::Limits{
                .session_bytes = options.speculative.ngram_session_bytes,
                .total_bytes   = options.speculative.ngram_archive_bytes});
        }
    }
    diagnostics_ = options.diagnostic_observer;
    std::promise<void> startup;
    std::future<void> started = startup.get_future();
    worker_                   = std::thread([this, startup = std::move(startup)]() mutable {
        try {
            device_.bind_to_current_thread();
            startup.set_value();
        } catch (...) {
            startup.set_exception(std::current_exception());
            return;
        }
        worker_loop();
    });
    try {
        started.get();
    } catch (...) {
        if (worker_.joinable()) { worker_.join(); }
        throw;
    }
    if constexpr (kProgramMaintains) {
        instance_.program->set_maintenance_waker([this] { request_maintenance(); });
    }
}

template <class Instance>
EngineCore<Instance>::~EngineCore() noexcept {
    // The Program's monitor thread must not wake an engine that is going away.
    if constexpr (kProgramMaintains) {
        try { instance_.program->set_maintenance_waker({}); } catch (...) {}
    }
    stop();
    if (worker_.joinable()) { worker_.join(); }
}

template <class Instance>
typename EngineCore<Instance>::Submission
EngineCore<Instance>::submit(PreparedPrompt prompt, PromptSummary prompt_summary,
                             double prepare_seconds, ResolvedRequestOptions options,
                             OutputConsumerMode consumer_mode,
                             GenerationObservationOptions observation,
                             Clock::time_point pending_deadline) {
    const Clock::time_point submitted = Clock::now();
    if (pending_deadline == Clock::time_point{}) {
        pending_deadline = submitted + pending_timeout_;
    }
    if (submitted >= pending_deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired before submission");
    }

    std::uint64_t request_id        = 0;
    std::uint64_t publication_order = 0;
    {
        std::lock_guard lock(queue_mutex_);
        if (stopping_ || failed_) {
            throw RequestError(RequestErrorKind::Unavailable,
                               "inference engine is unavailable");
        }
        if (outstanding_ >= max_outstanding_) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        if (next_request_id_ == 0 || next_publication_order_ == 0) {
            throw std::overflow_error("request identity space exhausted");
        }
        ++outstanding_;
        request_id        = next_request_id_++;
        publication_order = next_publication_order_++;
    }

    std::shared_ptr<Request> request;
    try {
        if (ngram_archive_ && !options.ngram_session.key.empty()) {
            std::random_device entropy;
            options.execution.sampling.seed ^=
                (static_cast<std::uint64_t>(entropy()) << 32) ^ entropy();
        }
        const auto constraint_started = observation.phase_timings ? Clock::now() : submitted;
        auto output                   = instance_.frontend.make_output_session(
            prompt, options.stop, options.output, options.execution.thinking,
            options.constraint, options.tool_choice);
        if (Clock::now() >= pending_deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "inference request expired during grammar preparation");
        }
        const std::uint32_t capacity_output =
            max_context_ - prompt_summary.prompt_tokens + static_cast<std::uint32_t>(1);
        try {
            output.validate_generation_capacity(
                std::min(options.execution.requested_output_tokens, capacity_output));
        } catch (const std::invalid_argument& error) {
            throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                               error.what());
        }
        const auto ready = Clock::now();
        output.observe_constraint(
            observation.phase_timings,
            std::chrono::duration<double>(ready - constraint_started).count());
        prepare_seconds += std::chrono::duration<double>(ready - submitted).count();
        request = std::make_shared<Request>(request_id, publication_order, std::move(prompt),
                                            std::move(output), prompt_summary, prepare_seconds,
                                            std::move(options), consumer_mode,
                                            std::move(observation), pending_deadline, ready);
    } catch (...) {
        release_reserved_capacity();
        throw;
    }

    {
        std::lock_guard lock(queue_mutex_);
        if (stopping_ || failed_) {
            --outstanding_;
            throw RequestError(RequestErrorKind::Unavailable,
                               "inference engine is unavailable");
        }
        pending_.push_back(request);
    }
    request_admission_check();
    queue_cv_.notify_one();
    return Submission(*this, std::move(request));
}

template <class Instance>
MemorySummary EngineCore<Instance>::memory_summary() const {
    const auto lock                        = lock_between_steps();
    MemorySummary out                      = instance_.program->memory_summary();
    const KvCapacityResolution& resolution = instance_.kv_capacity_resolution;
    out.kv_capacity_mode                   = resolution.mode;
    out.kv_capacity_page_groups            = resolution.main_page_groups;
    out.kv_capacity_max_page_groups        = resolution.maximum_main_page_groups;
    out.minimum_runtime_reservation_bytes  = resolution.minimum_runtime_reservation_bytes;
    out.kv_capacity_increment_bytes        = resolution.bytes_per_additional_main_page_group;
    out.runtime_reservation_bytes          = resolution.runtime_reservation_bytes;
    out.available_after_weights_bytes      = resolution.available_after_weights_bytes;
    out.available_after_startup_bytes      = resolution.available_after_startup_bytes;
    out.vram_headroom_bytes                = resolution.automatic_headroom_bytes;
    out.planned_slack_bytes                = resolution.planned_slack_bytes;
    return out;
}

template <class Instance>
ExpertPlacementReport EngineCore<Instance>::expert_placement_status() const {
    if constexpr (requires { instance_.expert_placement_status(); }) {
        try {
            const auto lock = lock_between_steps();
            return instance_.expert_placement_status();
        } catch (...) {
            return {};
        }
    } else {
        return {};
    }
}

template <class Instance>
bool EngineCore<Instance>::request_expert_placement(const ExpertPlacementSwitch& request,
                                                    std::string* error) {
    if constexpr (requires { instance_.request_expert_placement(request, error); }) {
        try {
            const auto lock = lock_between_steps();
            return instance_.request_expert_placement(request, error);
        } catch (const std::exception& failure) {
            if (error != nullptr) { *error = failure.what(); }
            return false;
        }
    } else {
        if (error != nullptr) { *error = "this model has no expert placement"; }
        return false;
    }
}

template <class Instance>
bool EngineCore<Instance>::export_expert_placement_csv(std::string* csv, std::string* error) {
    if constexpr (requires { instance_.export_expert_placement_csv(csv, error); }) {
        try {
            const auto lock = lock_between_steps();
            return instance_.export_expert_placement_csv(csv, error);
        } catch (const std::exception& failure) {
            if (error != nullptr) { *error = failure.what(); }
            return false;
        }
    } else {
        if (error != nullptr) { *error = "this model has no expert placement"; }
        return false;
    }
}

template <class Instance>
GenerationResult EngineCore<Instance>::wait_for_request(std::shared_ptr<Request> request,
                                                        OutputSink* sink,
                                                        const CancellationView& cancellation) {
    struct ConsumerGuard {
        EngineCore* owner;
        std::shared_ptr<Request> request;

        ~ConsumerGuard() { owner->release_consumer(request); }
    } guard{this, request};

    std::exception_ptr caller_error;
    bool scheduling_failed   = false;
    const auto fail_consumer = [&] {
        if (caller_error == nullptr) { caller_error = std::current_exception(); }
        request->cancelled.store(true, std::memory_order_release);
        request_admission_check();
        queue_cv_.notify_one();
    };
    std::optional<GenerationStart> start;
    std::optional<PromptProgress> progress;
    std::vector<typename Request::StreamEvent> events;
    for (;;) {
        start.reset();
        progress.reset();
        events.clear();
        bool done = false;
        {
            std::unique_lock lock(request->mutex);
            request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                return request->response_done || request->stream_start.has_value() ||
                       request->stream_progress.has_value() || !request->events.empty();
            });
            start = std::move(request->stream_start);
            request->stream_start.reset();
            progress = std::move(request->stream_progress);
            request->stream_progress.reset();
            events.swap(request->events);
            done = request->response_done;
        }

        if (caller_error == nullptr && sink != nullptr) {
            try {
                if (start) { sink->start(std::move(*start)); }
                if (progress) { sink->progress(std::move(*progress)); }
            } catch (...) { fail_consumer(); }
        }
        for (auto& event : events) {
            if (const auto* scheduling =
                    std::get_if<std::unique_ptr<GenerationSchedulingObservation>>(&event)) {
                if (scheduling_failed) { continue; }
                try {
                    request->observation.scheduling(**scheduling);
                } catch (...) {
                    scheduling_failed = true;
                    fail_consumer();
                }
            } else if (const auto* first_token =
                           std::get_if<GenerationFirstTokenObservation>(&event)) {
                if (caller_error == nullptr) {
                    try {
                        request->observation.first_token(*first_token);
                    } catch (...) { fail_consumer(); }
                }
            } else if (caller_error == nullptr && sink != nullptr) {
                try {
                    if (auto* timing = std::get_if<GenerationTimingObservation>(&event)) {
                        sink->timing(std::move(*timing));
                    } else {
                        sink->publish(std::move(std::get<OutputDelta>(event)));
                    }
                } catch (...) { fail_consumer(); }
            }
        }

        if (caller_error == nullptr) {
            try {
                if (cancellation.requested()) {
                    request->cancelled.store(true, std::memory_order_release);
                    request_admission_check();
                    queue_cv_.notify_one();
                }
            } catch (...) { fail_consumer(); }
        }
        if (!done) { continue; }

        if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
        std::lock_guard lock(request->mutex);
        if (request->error != nullptr) { std::rethrow_exception(request->error); }
        return std::move(request->result);
    }
}

template <class Instance>
std::optional<GenerationTimingObservation>
EngineCore<Instance>::record_committed_output(const std::shared_ptr<Request>& request,
                                              std::uint32_t accepted_tokens) {
    if (accepted_tokens == 0) { return std::nullopt; }
    cumulative_stats_.generated_tokens += accepted_tokens;
    const bool observe_wall =
        request->observation.phase_timings || request->observation.live_timings;
    const bool need_now         = !request->first_token || observe_wall;
    const Clock::time_point now = need_now ? Clock::now() : Clock::time_point{};
    if (!request->first_token) {
        request->first_token = now;
        if (request->observation.first_token) {
            GenerationFirstTokenObservation observation{
                .prepare_seconds = request->prepare_seconds,
                .elapsed_since_submit_seconds =
                    std::chrono::duration<double>(now - request->submitted).count(),
                .queue_wait_seconds = request->admitted_at
                                          ? std::chrono::duration<double>(
                                                *request->admitted_at - request->submitted)
                                                .count()
                                          : 0.0,
            };
            {
                std::lock_guard lock(request->mutex);
                request->events.emplace_back(observation);
            }
            request->cv.notify_one();
        }
    }
    if (!observe_wall) { return std::nullopt; }
    if (!request->admitted_at || !request->first_token) {
        throw std::logic_error("committed output has no observed admission boundary");
    }
    request->last_token = now;
    if (!request->observation.live_timings) { return std::nullopt; }
    if (request->generated.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("generated token count exceeds observation domain");
    }
    return GenerationTimingObservation{
        .generated_tokens      = static_cast<std::uint32_t>(request->generated.size()),
        .prompt_elapsed_ns     = elapsed_ns(*request->admitted_at, *request->first_token),
        .generation_elapsed_ns = elapsed_ns(*request->first_token, *request->last_token),
    };
}

template <class Instance>
void EngineCore<Instance>::append_output(const std::shared_ptr<Request>& request,
                                         PublishedOutput output,
                                         std::optional<GenerationTimingObservation> timing,
                                         EnginePhaseScope* phase) {
    if (output.empty() && !timing) { return; }
    if (!request->first_output_timing &&
        std::any_of(output.begin(), output.end(),
                    [](const auto& delta) { return !delta.text.empty(); })) {
        if (phase) { phase->checkpoint(); }
        record_first_output(request);
    }
    const bool streaming = request->consumer_mode == OutputConsumerMode::Streaming;
    {
        std::lock_guard lock(request->mutex);
        if (streaming && timing) { request->events.emplace_back(std::move(*timing)); }
        for (OutputDelta& delta : output) {
            std::string& full = delta.channel == OutputChannel::Reasoning ? request->reasoning
                                                                          : request->content;
            full += delta.text;
            if (streaming) { request->events.emplace_back(std::move(delta)); }
        }
    }
    if (streaming) { request->cv.notify_one(); }
}

template <class Instance>
void EngineCore<Instance>::publish_prompt_progress(const std::shared_ptr<Request>& request) {
    if (!request->observation.prompt_progress) { return; }
    if (!request->admitted_begin || !request->admitted_at) {
        throw std::logic_error("prompt progress has no admitted request boundary");
    }
    const BeginSummary& begin = *request->admitted_begin;
    if (begin.reused_prompt_tokens > begin.prompt_tokens ||
        request->computed_prompt_tokens > begin.prompt_tokens - begin.reused_prompt_tokens) {
        throw std::logic_error("prompt progress exceeds the admitted prompt frontier");
    }
    const PromptProgress progress{
        .total_prompt_tokens     = begin.prompt_tokens,
        .reused_prompt_tokens    = begin.reused_prompt_tokens,
        .processed_prompt_tokens = begin.reused_prompt_tokens + request->computed_prompt_tokens,
        .elapsed_ns              = elapsed_ns(*request->admitted_at, Clock::now()),
    };
    {
        std::lock_guard lock(request->mutex);
        if (request->response_done) { return; }
        request->stream_progress = progress;
    }
    request->cv.notify_one();
}

template <class Instance>
void EngineCore<Instance>::publish_generation_start(const std::shared_ptr<Request>& request,
                                                    BeginSummary begin) {
    if (request->admitted_begin) {
        throw std::logic_error("request admission published generation start twice");
    }
    request->admitted_begin = begin;
    if (request->observation.phase_timings || request->observation.live_timings ||
        request->observation.prompt_progress) {
        if (!request->admitted_at) {
            throw std::logic_error("generation start has no binding timestamp");
        }
    }
    if (request->consumer_mode != OutputConsumerMode::Streaming) { return; }
    {
        std::lock_guard lock(request->mutex);
        if (request->stream_start || request->response_done) {
            throw std::logic_error("streaming request has an invalid generation-start state");
        }
        request->stream_start = GenerationStart{
            .prompt               = request->prompt_summary,
            .reused_prompt_tokens = begin.reused_prompt_tokens,
        };
    }
    request->cv.notify_one();
}

template <class Instance>
void EngineCore<Instance>::complete_error(const std::shared_ptr<Request>& request,
                                          std::exception_ptr error) {
    if (request->preemption_count) {
        observe_scheduling(request, GenerationSchedulingTransition::Terminal);
    }
    release_planning_state(request);
    request->ngram_archive.reset();
    request->prompt      = {};
    request->model_state = EngineRequestState::ModelFinished;
    request->sequence.reset();
    request->lane.reset();
    request->budget.reset();
    request->terminal_reason.reset();
    bool answered = false;
    {
        std::lock_guard lock(request->mutex);
        if (!request->response_done) {
            request->error         = std::move(error);
            request->response_done = true;
            answered               = true;
        }
    }
    // A request answered early (an orderly stop) still returns its capacity here.
    if (mark_completed(request)) { release_reserved_capacity(); }
    if (answered) { request->cv.notify_one(); }
}

template <class Instance>
void EngineCore<Instance>::answer_error(const std::shared_ptr<Request>& request,
                                        const std::exception_ptr& error) noexcept {
    try {
        std::lock_guard lock(request->mutex);
        if (!request->response_done) {
            request->error         = error;
            request->response_done = true;
        }
    } catch (...) {}
    try {
        request->cv.notify_one();
    } catch (...) {}
}

template <class Instance>
void EngineCore<Instance>::complete_success(const std::shared_ptr<Request>& request,
                                            FinishReason reason) {
    HostPhaseMeasurement completion = begin_host_phase();
    if (request->preemption_count) {
        observe_scheduling(request, GenerationSchedulingTransition::Terminal);
    }
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    if (request->observation.phase_timings && request->first_token) {
        if (!request->admitted_at || !request->last_token) {
            throw std::logic_error("observed request completed without stable timing bounds");
        }
        prompt_wall_seconds =
            std::chrono::duration<double>(*request->first_token - *request->admitted_at)
                .count();
        generation_wall_seconds =
            std::chrono::duration<double>(*request->last_token - *request->first_token).count();
    }
    release_planning_state(request);
    request->prompt      = {};
    request->model_state = EngineRequestState::ModelFinished;
    if (!request->queue_wait_recorded) {
        request->host_timing.queue_wait_ns = elapsed_ns(request->submitted, Clock::now());
        request->queue_wait_recorded       = true;
    }
    GenerationResult result;
    result.engine_request_id            = request->id;
    result.admission                    = request->admission;
    result.computed_prefill_tokens      = request->computed_prompt_tokens;
    result.scheduling.preemptions       = request->preemption_count;
    result.scheduling.replay_restores   = request->replay_restores;
    result.scheduling.snapshot_restores = request->snapshot_restores;
    result.scheduling.replayed_tokens   = request->replayed_tokens;
    if (request->paused_at) {
        request->paused_ns += elapsed_ns(*request->paused_at, Clock::now());
        request->paused_at.reset();
    }
    result.scheduling.paused_ns            = request->paused_ns;
    result.prompt                          = request->prompt_summary;
    result.generated_token_ids             = std::move(request->generated);
    result.content                         = std::move(request->content);
    result.reasoning                       = std::move(request->reasoning);
    result.constraint                      = request->output.constraint_observation();
    result.tool_calls                      = request->output.take_tool_calls();
    result.tool_call_parse                 = request->output.tool_call_parse_diagnostics();
    result.reasoning_tokens                = request->output.reasoning_tokens();
    result.finish_reason                   = reason;
    result.matched_stop_string             = request->output.matched_stop_string();
    if (request->begin) {
        result.reused_prompt_tokens = request->begin->reused_prompt_tokens;
        result.prefix_reuse_path    = request->begin->prefix_reuse_path;
        result.prefix_from_disk     = request->begin->prefix_from_disk;
    }
    result.timings                 = request->generation_timings;
    result.timings.prepare_seconds = request->prepare_seconds;
    result.speculative             = std::move(request->speculative_stats);
    result.expert_cache            = request->expert_cache;
    result.thinking                = request->output.thinking_stats();
    result.readout                 = std::move(request->readout);
    result.constrained_draws       = std::move(request->constrained_draws);
    if constexpr (kHasNgramArchive<ModelContract>) {
        if (request->ngram_archive) {
            result.ngram_archive.bound = true;
            if (reason != FinishReason::Cancelled &&
                !request->cancelled.load(std::memory_order_acquire)) {
                result.ngram_archive.published = ngram_archive_->publish(
                    std::move(request->ngram_archive), result.generated_token_ids,
                    result.reasoning_tokens);
            } else {
                request->ngram_archive.reset();
            }
        }
        if (ngram_archive_) {
            auto stats      = ngram_archive_->stats(request->options.ngram_session.key);
            stats.bound     = result.ngram_archive.bound;
            stats.published = result.ngram_archive.published;
            if (!request->options.ngram_session.key.empty()) {
                stats.sampling_seed = request->options.execution.sampling.seed;
            }
            result.ngram_archive = stats;
        }
    }
    if (request->first_token) {
        result.timings.first_token_seconds =
            request->prepare_seconds +
            std::chrono::duration<double>(*request->first_token - request->submitted).count();
    }
    result.timings.prompt_wall_seconds     = prompt_wall_seconds;
    result.timings.generation_wall_seconds = generation_wall_seconds;
    result.timings.total_seconds =
        request->prepare_seconds +
        std::chrono::duration<double>(Clock::now() - request->submitted).count();
    request->sequence.reset();
    request->lane.reset();
    request->budget.reset();
    request->terminal_reason.reset();
    finish_engine_phase(completion, EngineHostPhase::CommitOutput);
    result.engine_timing       = request->host_timing.public_snapshot();
    result.first_output_timing = request->first_output_timing;
    {
        std::lock_guard lock(request->mutex);
        if (request->response_done) { return; }
        request->result        = std::move(result);
        request->response_done = true;
    }
    if (mark_completed(request)) { release_reserved_capacity(); }
    request->cv.notify_one();
}

template <class Instance>
void EngineCore<Instance>::complete_cancelled(const std::shared_ptr<Request>& request) {
    (void)request->output.preview_terminal(FinishReason::Cancelled);
    append_output(request, request->output.commit_preview());
    complete_success(request, FinishReason::Cancelled);
}

template <class Instance>
void EngineCore<Instance>::complete_detached_cancelled(const std::shared_ptr<Request>& request) {
    try {
        complete_cancelled(request);
    } catch (const std::exception& error) {
        publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                           "%s: failed 1 request; the Engine keeps serving", error.what());
        complete_error(request, std::current_exception());
    } catch (...) {
        publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                           "unknown error: failed 1 request; the Engine keeps serving");
        complete_error(request, std::current_exception());
    }
}

template <class Instance>
std::optional<typename EngineCore<Instance>::PublishedOutput>
EngineCore<Instance>::commit_output(std::uint32_t lane, const std::shared_ptr<Request>& request,
                                    bool released) {
    try {
        return request->output.commit_preview();
    } catch (const std::exception& error) {
        publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                           "%s: failed 1 request; the Engine keeps serving", error.what());
        const std::exception_ptr failure = std::current_exception();
        if (!released) {
            auto aborted = instance_.program->abort(*request->sequence);
            if (aborted.status != ConsumeStatus::Consumed) {
                throw std::logic_error("a request whose output failed could not be released");
            }
            request->generation_timings = aborted.timings;
            request->speculative_stats  = std::move(aborted.speculative);
        }
        complete_error(request, failure);
        remove_completed_slot(lane);
        return std::nullopt;
    }
}

template <class Instance>
bool EngineCore<Instance>::settle_terminal_requests(HostPhaseMeasurement& boundary) {
    if (instance_.program->has_context_transaction()) { return false; }

    bool changed = false;
    for (;;) {
        std::optional<std::uint32_t> selected;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr || !request->terminal_reason) { continue; }
            if (!selected ||
                request->publication_order < slots_[*selected]->publication_order) {
                selected = lane;
            }
        }
        if (!selected) { break; }

        const std::uint32_t lane = *selected;
        const auto request       = slots_[lane];
        if (!request->is_model_finished() || !request->sequence || !request->lane ||
            request->lane->value != lane) {
            throw std::logic_error("terminal-pending request has invalid ownership");
        }
        const FinishReason reason = *request->terminal_reason;
        auto finished             = instance_.program->finish(*request->sequence);
        if (finished.status != ConsumeStatus::Consumed) {
            throw std::logic_error("terminal native sequence could not finish");
        }
        request->generation_timings = finished.timings;
        request->speculative_stats  = std::move(finished.speculative);
        request->constrained_draws  = std::move(finished.constrained_draws);
        if constexpr (requires { finished.expert_cache; }) {
            request->expert_cache = finished.expert_cache;
        }
        request->terminal_reason.reset();

        finish_engine_phase(boundary, EngineHostPhase::Boundary);
        complete_success(request, reason);
        remove_completed_slot(lane);
        boundary = begin_host_phase();
        changed  = true;
    }
    if (changed) { publish_runtime_stats(); }
    return changed;
}

template <class Instance>
void EngineCore<Instance>::cancel_active_requests(
    const std::array<bool, kMaximumConcurrency>& cancelled_at_boundary,
    HostPhaseMeasurement& boundary) {
    if (instance_.program->has_context_transaction()) { return; }
    bool changed = false;
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        const auto& request = slots_[lane];
        if (request == nullptr || !cancelled_at_boundary[lane]) { continue; }
        if (!request->sequence || !request->lane || request->lane->value != lane) {
            throw std::logic_error("active cancellation has no sequence binding");
        }
        (void)request->output.preview_terminal(FinishReason::Cancelled);
        auto aborted                = instance_.program->abort(*request->sequence);
        request->generation_timings = aborted.timings;
        request->speculative_stats  = std::move(aborted.speculative);
        finish_engine_phase(boundary, EngineHostPhase::Boundary);
        if (auto published = commit_output(lane, request, true)) {
            append_output(request, std::move(*published));
            complete_success(request, FinishReason::Cancelled);
            remove_completed_slot(lane);
        }
        boundary = begin_host_phase();
        changed  = true;
    }
    if (changed) { publish_runtime_stats(); }
}

template <class Instance>
bool EngineCore<Instance>::expire_pending_requests() {
    std::vector<std::shared_ptr<Request>> cancelled;
    std::vector<std::shared_ptr<Request>> expired;
    bool have_pending = false;
    {
        std::lock_guard lock(queue_mutex_);
        const auto now = Clock::now();
        for (auto it = pending_.begin(); it != pending_.end();) {
            if ((*it)->cancelled.load(std::memory_order_acquire)) {
                cancelled.push_back(*it);
                it = pending_.erase(it);
            } else if (now >= (*it)->deadline) {
                expired.push_back(*it);
                it = pending_.erase(it);
            } else {
                ++it;
            }
        }
        have_pending = !pending_.empty();
    }
    try {
        for (const auto& request : cancelled) { complete_detached_cancelled(request); }
        for (const auto& request : expired) {
            complete_error(request,
                           std::make_exception_ptr(RequestError(
                               RequestErrorKind::QueueTimeout,
                               "inference request expired while waiting for admission")));
        }
    } catch (...) {
        const std::exception_ptr error = std::current_exception();
        for (const auto& request : cancelled) { complete_error(request, error); }
        for (const auto& request : expired) { complete_error(request, error); }
        throw;
    }
    if (!cancelled.empty() || !expired.empty()) {
        request_admission_check();
        publish_runtime_stats();
    }
    return have_pending;
}

} // namespace infernix::runtime
