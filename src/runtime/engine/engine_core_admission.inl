#pragma once

namespace infernix::runtime {

template <class Instance>
void EngineCore<Instance>::ensure_base_plan(const std::shared_ptr<Request>& request) {
    if (!request->base_plan) {
        // The proposal-only ngram view binds once, before the prompt moves into its plan;
        // replay after a pause reuses the same snapshot.
        if constexpr (kHasNgramArchive<ModelContract>) {
            if (ngram_archive_) {
                request->ngram_archive =
                    request->prompt.bind_ngram(*ngram_archive_, request->options.ngram_session);
            }
        }
        request->base_plan.emplace(instance_.program->plan_request(std::move(request->prompt),
                                                                   request->options.execution));
        const auto& summary = request->base_plan->summary();
        request->budget.emplace(summary.effective_output_tokens,
                                summary.effective_limit_reason);
        request->generated.reserve(summary.effective_output_tokens);
    }
}

template <class Instance>
bool EngineCore<Instance>::progress_context_transaction(HostPhaseMeasurement& boundary) {
    if (!instance_.program->has_context_transaction()) { return false; }
    const auto owner = materializing_ ? materializing_->request : context_owner_;
    const auto cancellation =
        owner ? CancellationFlagView{&owner->cancelled} : CancellationFlagView{};
    auto progress = instance_.program->poll_context(cancellation);
    if (!progress.complete) { return progress.advanced; }
    record_context_work(progress);
    if (owner && progress.request_timings) {
        owner->generation_timings = *progress.request_timings;
        owner->speculative_stats  = std::move(progress.request_speculative);
    }
    if (materializing_) {
        const auto control  = std::move(*materializing_);
        const auto& request = control.request;
        if (!progress.published) {
            complete_detached_cancelled(request);
            materializing_.reset();
            scheduler_.capacity_released();
            request_admission_check();
            return true;
        }
        request->lane     = control.destination;
        request->sequence = progress.sequence;
        if (!request->sequence) {
            throw std::logic_error("binding completed without a native sequence");
        }
        request->model_state = progress.replaying ? EngineRequestState::Replay
                               : control.resumed  ? request->resume_phase
                                                  : EngineRequestState::Prefill;
        if (control.resumed) {
            // The prefix cache may hold a snapshot at the paused frontier itself: the request
            // then resumes from it without replay.
            if (!progress.replaying) {
                ++cumulative_stats_.snapshot_restores;
                ++request->snapshot_restores;
            }
            request->suspended.reset();
            request->recovery_pending = instance_.program->recovery_pending(*request->sequence);
            if (request->paused_at) {
                request->paused_ns += elapsed_ns(*request->paused_at, Clock::now());
            }
            request->paused_at.reset();
            observe_scheduling(request, GenerationSchedulingTransition::Restored);
        } else {
            request->initial_binding_ns = elapsed_ns(*request->admitted_at, Clock::now());
            if (control.summary.reused_prompt_tokens) {
                ++cumulative_stats_.prefix_selections;
            } else {
                ++cumulative_stats_.root_selections;
            }
            cumulative_stats_.reused_prompt_tokens += control.summary.reused_prompt_tokens;
            cumulative_stats_.prompt_tokens += control.summary.prompt_tokens;
            cumulative_stats_.last_selected_frontier_tokens =
                control.summary.reused_prompt_tokens;
            // Generation start was published when the first binding obtained its resources.
        }
        finish_engine_phase(boundary, EngineHostPhase::Boundary);
        slots_[control.destination.value] = request;
        materializing_.reset();
        boundary = begin_host_phase();
    } else if (context_owner_) {
        // The only other transaction is a pause.
        const auto request = context_owner_;
        if (request->model_state != EngineRequestState::Pausing) {
            throw std::logic_error("a context transaction completed without a pausing owner");
        }
        const auto lane = request->lane->value;
        if (!progress.published) {
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            slots_[lane].reset();
            request->lane.reset();
            request->sequence.reset();
            context_owner_.reset();
            complete_detached_cancelled(request);
            scheduler_.capacity_released();
            request_admission_check();
            boundary = begin_host_phase();
            return true;
        }
        request->suspended      = std::move(progress.paused);
        request->model_state    = EngineRequestState::Paused;
        request->recovery_route = GenerationRecoveryRoute::Replay;
        observe_scheduling(request, GenerationSchedulingTransition::Paused);
        paused_.push_back(request);
        std::sort(paused_.begin(), paused_.end(),
                  [](const auto& a, const auto& b) { return a->id < b->id; });
        // Yielding a borrower may unblock an older suspended request. The newly
        // paused request itself waits for a later event, avoiding immediate churn.
        if (paused_.front() != request) { scheduler_.capacity_released(); }
        finish_engine_phase(boundary, EngineHostPhase::Boundary);
        slots_[lane].reset();
        request->lane.reset();
        request->sequence.reset();
        request_admission_check();
        boundary = begin_host_phase();
        context_owner_.reset();
    }
    request_admission_check();
    return true;
}

template <class Instance>
bool EngineCore<Instance>::reclaim(ContextResourceUsage shortage, bool allow_pause,
                                   std::optional<std::uint64_t> priority_ticket) {
    if (!shortage.state_slots && !shortage.main_kv_pages && !shortage.backend_kv_pages) {
        return false;
    }
    const auto progress = resources_.reclaim(*instance_.program, shortage);
    if (progress != ReclaimProgress::Blocked) {
        if (progress == ReclaimProgress::Changed) {
            scheduler_.capacity_released();
            request_admission_check();
        }
        return true;
    }
    return allow_pause && pause_reclaim_victim(priority_ticket);
}

template <class Instance>
bool EngineCore<Instance>::pause_reclaim_victim(std::optional<std::uint64_t> priority_ticket) {
    const auto victim = scheduler_.youngest_victim(slots_, max_concurrency_, priority_ticket);
    if (!victim) { return false; }
    return pause_resident(*victim);
}

template <class Instance>
bool EngineCore<Instance>::pause_resident(std::uint32_t lane) {
    if (instance_.program->has_context_transaction()) { return false; }
    auto request = slots_[lane];
    ProgramCallScope call(*this);
    const auto pause_started = Clock::now();
    if (!instance_.program->start_pause(*request->sequence, &call.failed_timing())) {
        return false;
    }
    call.finish(call.failed_timing());
    if (!request->is_replaying()) { request->resume_phase = request->model_state; }
    request->model_state = EngineRequestState::Pausing;
    request->paused_at   = pause_started;
    ++request->preemption_count;
    ++cumulative_stats_.preemptions;
    request->recovery_route = GenerationRecoveryRoute::None;
    observe_scheduling(request, GenerationSchedulingTransition::PauseStarted, pause_started);
    publish_trace(diagnostics_, DebugCategory::Scheduler,
                  "req#%llu paused on lane %u for capacity (pause %llu)",
                  static_cast<unsigned long long>(request->id), lane,
                  static_cast<unsigned long long>(request->preemption_count));
    context_owner_ = request;
    scheduler_.preempted();
    return true;
}

template <class Instance>
void EngineCore<Instance>::finish_source_wait(const std::shared_ptr<Request>& request,
                                              Clock::time_point now) noexcept {
    if (!request->source_wait_started) { return; }
    request->admission.source_wait_seconds +=
        static_cast<double>(elapsed_ns(*request->source_wait_started, now)) * 1.0e-9;
    request->source_wait_started.reset();
}

template <class Instance>
void EngineCore<Instance>::trace_deferral(const std::shared_ptr<Request>& request, bool restoring,
                                          std::uint8_t reason, const char* why,
                                          const SourceCandidate& source,
                                          const ContextResourceUsage* shortage) {
    if (!diagnostics_.tracing(DebugCategory::Scheduler) || request->traced_deferral == reason) {
        return;
    }
    request->traced_deferral = reason;
    publish_trace(diagnostics_, DebugCategory::Scheduler,
                  "req#%llu %s waits: %s (source reuses %u tokens; short main_kv=%u state=%u backend_kv=%u)",
                  static_cast<unsigned long long>(request->id), restoring ? "restore" : "admission",
                  why, static_cast<unsigned>(source.reused_tokens),
                  shortage ? shortage->main_kv_pages : 0U, shortage ? shortage->state_slots : 0U,
                  shortage ? shortage->backend_kv_pages : 0U);
}

template <class Instance>
void EngineCore<Instance>::note_source_wait(const std::shared_ptr<Request>& request,
                                            const SourceCandidate& source, bool restoring) {
    if (restoring) { return; }
    if (source.reused_tokens && !request->source_wait_started) {
        request->source_wait_started = Clock::now();
    } else if (!source.reused_tokens) {
        finish_source_wait(request, Clock::now());
    }
}

template <class Instance>
void EngineCore<Instance>::prefetch_blocked_head() {
    std::shared_ptr<Request> head;
    {
        std::lock_guard lock(queue_mutex_);
        if (!pending_.empty()) { head = pending_.front(); }
    }
    if (!head || !head->base_plan) { return; }
    resources_.prefetch_blocked_head(*instance_.program, *head->base_plan,
                                     head->publication_order);
}

template <class Instance>
void EngineCore<Instance>::hold_queued_sources() {
    if (!queue_holds_) { return; }
    std::vector<std::shared_ptr<Request>> queue(paused_.begin(), paused_.end());
    {
        std::lock_guard lock(queue_mutex_);
        queue.insert(queue.end(), pending_.begin(), pending_.end());
    }
    std::vector<std::uint64_t> ids;
    std::vector<const typename ModelContract::RequestBasePlan*> bases;
    for (const auto& request : queue) {
        if (!request->base_plan || request->cancelled.load(std::memory_order_acquire)) {
            continue;
        }
        ids.push_back(request->id);
        bases.push_back(&*request->base_plan);
    }
    resources_.hold_queue(*instance_.program, ids, bases);
}

template <class Instance>
bool EngineCore<Instance>::try_admit_one(bool restoring) {
    if (instance_.program->has_context_transaction()) { return false; }
    const std::uint32_t free_mask = free_lane_mask();
    const bool has_free_lane      = free_mask != 0U;
    if (!has_free_lane && !restoring) { prefetch_blocked_head(); }
    if (!has_free_lane && restoring) {
        if (!paused_.empty() && !has_older_resident(paused_.front()->id)) {
            if (const auto victim =
                    scheduler_.youngest_victim(slots_, max_concurrency_, paused_.front()->id)) {
                return pause_resident(*victim);
            }
        }
        return false;
    }
    if (admission_decision_ &&
        (admission_decision_->restoring != restoring ||
         (restoring && (paused_.empty() || paused_.front() != admission_decision_->request)))) {
        admission_decision_.reset();
    }
    std::vector<std::shared_ptr<Request>> candidates;
    if (admission_decision_) {
        candidates.push_back(admission_decision_->request);
    } else if (restoring) {
        if (!paused_.empty()) { candidates.push_back(paused_.front()); }
    } else {
        std::lock_guard lock(queue_mutex_);
        candidates = scheduler_.fresh_candidates(pending_, max_concurrency_);
    }
    for (const auto& request : candidates) {
        if (!admission_decision_) {
            if (!restoring) {
                scheduler_.admission_candidate_checked(request->id);
                if (request->admission_generation == admission_generation_) { continue; }
                request->admission_generation = admission_generation_;
            }
            ensure_base_plan(request);
            std::vector<SourceCandidate> sources = resources_.candidates(
                *instance_.program, *request->base_plan,
                restoring ? request->suspended->frontier() : UINT32_MAX);
            if (!restoring && !sources.empty() && !request->admission_observed) {
                request->admission.preferred_reused_tokens = sources.front().reused_tokens;
                request->admission_observed                = true;
            }
            admission_decision_.emplace(
                AdmissionDecision{request, restoring, std::move(sources), 0});
        }
        auto& decision = *admission_decision_;
        ContextResourceUsage shortage;
        bool deferred = false;
        // No source at all: the Program defers the request (a Disk fetch, a sibling's tap) and
        // asks to be asked again; a restore then retries at the next step, not the next event.
        const bool asked_again = decision.sources.empty();
        while (decision.current < decision.sources.size()) {
            const SourceCandidate& source = decision.sources[decision.current];
            if (!has_free_lane) {
                note_source_wait(request, source, restoring);
                trace_deferral(request, restoring, 1, "no free lane", source);
                deferred = true;
                break;
            }
            const std::uint32_t chosen_lane = choose_free_lane(free_mask, source);
            const auto binding_started      = Clock::now();
            auto reservation                = instance_.program->start_binding(
                *request->base_plan, LaneId{chosen_lane}, source,
                restoring ? &*request->suspended : nullptr,
                request->resume_phase == EngineRequestState::Prefill ? UnitKind::Prefill
                : request->resume_phase == EngineRequestState::ControlReady ? UnitKind::Control
                                                                            : UnitKind::Decode,
                request->resume_phase == EngineRequestState::Prefill ? 0U
                : request->resume_phase == EngineRequestState::ControlReady
                    ? static_cast<std::uint32_t>(
                          request->output.pending_control_tokens().size())
                    : 1U);
            if (!reservation && !reservation.source_valid) {
                if (!restoring) {
                    request->admission.fallback_reason = AdmissionFallbackReason::SourceInvalid;
                }
                ++decision.current;
                continue;
            }
            if (!reservation) {
                shortage = reservation.shortage;
                note_source_wait(request, source, restoring);
                if (reclaim(shortage, restoring && !has_older_resident(request->id),
                            restoring ? std::optional(request->id) : std::nullopt)) {
                    if (instance_.program->has_context_transaction()) { return true; }
                    continue;
                }
                // Resident progress can release/unlock capacity. A root chunk's smaller
                // initial allocation is not a reason to discard this source.
                if (reservation.capacity_possible &&
                    (!resident_empty() || (!restoring && !paused_.empty()))) {
                    trace_deferral(request, restoring, 2,
                                   "short of capacity until a resident request frees it", source,
                                   &shortage);
                    deferred = true;
                    break;
                }
                if (!restoring) {
                    request->admission.fallback_reason =
                        reservation.capacity_possible ? AdmissionFallbackReason::IsolatedCapacity
                                                      : AdmissionFallbackReason::CapacityLimit;
                }
                ++decision.current;
                continue;
            }
            BeginSummary begin{
                .prompt_tokens        = request->base_plan->summary().prompt_tokens,
                .reused_prompt_tokens = source.reused_tokens,
                .prefix_reuse_path =
                    source.reused_tokens ? source.reuse_path : PrefixReusePath::Root};
            if constexpr (requires { source.from_disk; }) {
                begin.prefix_from_disk = source.reused_tokens != 0 && source.from_disk;
            }
            if (restoring) {
                std::erase(paused_, request);
            } else {
                std::lock_guard lock(queue_mutex_);
                scheduler_.admitted(pending_, *request, max_concurrency_);
                std::erase(pending_, request);
            }
            request->model_state = EngineRequestState::Materializing;
            materializing_.emplace(
                MaterializingRequest{request, LaneId{chosen_lane}, begin, restoring});
            // Observed once materializing_ owns the request: an observation that throws then fails it
            // with the others instead of leaving it in no list, unanswered.
            if (restoring) {
                observe_scheduling(request, GenerationSchedulingTransition::RestoreStarted,
                                   binding_started);
            }
            admission_decision_.reset();
            request->traced_deferral = 0;
            publish_trace(diagnostics_, DebugCategory::Scheduler,
                          "req#%llu %s on lane %u: %u of %u prompt tokens reused%s",
                          static_cast<unsigned long long>(request->id),
                          restoring ? "restores" : "admitted", chosen_lane,
                          begin.reused_prompt_tokens, begin.prompt_tokens,
                          begin.prefix_from_disk ? " (from disk)" : "");
            if (!restoring) {
                finish_source_wait(request, binding_started);
                request->admitted_at = binding_started;
                request->host_timing.queue_wait_ns =
                    elapsed_ns(request->submitted, *request->admitted_at);
                request->queue_wait_recorded = true;
                publish_generation_start(request, begin);
            }
            return true;
        }
        admission_decision_.reset();
        if (deferred) {
            if (restoring) {
                scheduler_.restoration_blocked();
                return false;
            }
            continue;
        }
        if (admission_check_pending_.load(std::memory_order_acquire)) { return true; }
        if (resident_empty()) {
            // Nothing running can free resources for this request, so it would wait forever.
            // Fail it alone: as a worker error it would fail the whole Engine. It is a
            // capacity condition, so the client sees it as unavailable, not as an internal
            // server error.
            if (restoring) {
                std::erase(paused_, request);
            } else {
                std::lock_guard lock(queue_mutex_);
                std::erase(pending_, request);
            }
            complete_error(
                request,
                std::make_exception_ptr(RequestError(
                    RequestErrorKind::Unavailable,
                    "the Engine cannot admit this request: its first unit needs state=" +
                        std::to_string(shortage.state_slots) +
                        ", main_kv=" + std::to_string(shortage.main_kv_pages) +
                        ", backend_kv=" + std::to_string(shortage.backend_kv_pages) +
                        " more than an idle Engine has")));
            request_admission_check();
            publish_runtime_stats();
            return true;
        }
        if (restoring) {
            if (!asked_again) { scheduler_.restoration_blocked(); }
            return false;
        }
    }
    if (!restoring) { prefetch_blocked_head(); }
    return false;
}

template <class Instance>
void EngineCore<Instance>::observe_scheduling(const std::shared_ptr<Request>& request,
                                              GenerationSchedulingTransition transition,
                                              Clock::time_point now) {
    if (!request->observation.scheduling) { return; }
    if (now == Clock::time_point{}) { now = Clock::now(); }
    const GenerationSchedulingObservation observation{
        .transition              = transition,
        .route                   = request->recovery_route,
        .engine_request_id       = request->id,
        .steady_ns               = elapsed_ns(Clock::time_point{}, now),
        .elapsed_ns              = elapsed_ns(request->submitted, now),
        .preemption_index        = request->preemption_count,
        .global_prefill_tokens   = cumulative_stats_.computed_prefill_tokens,
        .global_decode_tokens    = cumulative_stats_.committed_decode_tokens,
        .global_replayed_tokens  = cumulative_stats_.replayed_tokens,
        .request_prefill_tokens  = request->computed_prompt_tokens,
        .request_decode_tokens   = request->committed_decode_tokens,
        .request_replayed_tokens = request->replayed_tokens,
    };
    {
        std::lock_guard lock(request->mutex);
        request->events.emplace_back(
            std::make_unique<GenerationSchedulingObservation>(observation));
    }
    request->cv.notify_one();
}

template <class Instance>
void EngineCore<Instance>::update_recovery(const std::shared_ptr<Request>& request, bool released) {
    if (!request->recovery_pending) { return; }
    request->recovery_pending = !released && request->sequence &&
                                instance_.program->recovery_pending(*request->sequence);
    if (!request->recovery_pending) {
        if (!released) {
            observe_scheduling(request, GenerationSchedulingTransition::RecoveryComplete);
        }
        scheduler_.capacity_released();
        request_admission_check();
    }
}

template <class Instance>
void EngineCore<Instance>::reserve_resident_units(ReservationScope scope) {
    runnable_units_.fill(false);
    std::optional<std::uint32_t> recovering;
    std::optional<std::uint32_t> oldest;
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        const auto& request = slots_[lane];
        if (!request || !request->sequence || request->is_model_finished()) { continue; }
        if (!oldest || request->id < slots_[*oldest]->id) { oldest = lane; }
        if (request->recovery_pending) {
            if (recovering) { throw std::logic_error("multiple protected recoveries"); }
            recovering = lane;
        }
    }
    // A lane whose context the Program blocks cannot take this cycle's prefill turn: offering
    // it would idle the turn while the lane it waits for never runs.
    auto prefill_view = slots_;
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        if (prefill_view[lane] && prefill_view[lane]->sequence &&
            instance_.program->context_blocks(*prefill_view[lane]->sequence)) {
            prefill_view[lane].reset();
        }
    }
    const auto prefill = recovering && (slots_[*recovering]->is_prefilling() ||
                                        slots_[*recovering]->is_replaying())
                             ? recovering
                             : scheduler_.next_prefill(prefill_view, max_concurrency_);
    std::vector<std::uint32_t> candidates;
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        const auto& request = slots_[lane];
        if (!request || !request->sequence ||
            request->cancelled.load(std::memory_order_acquire) ||
            instance_.program->context_blocks(*request->sequence)) {
            continue;
        }
        if (prefill == lane || (scope == ReservationScope::Round &&
                                (request->is_control_ready() || request->is_decode_ready()))) {
            candidates.push_back(lane);
        }
    }
    std::sort(candidates.begin(), candidates.end(), [&](auto a, auto b) {
        if (a == b) { return false; }
        if (recovering == a || recovering == b) { return recovering == a; }
        return slots_[a]->id < slots_[b]->id;
    });
    std::optional<std::uint32_t> blocked;
    for (const auto lane : candidates) {
        const auto request = slots_[lane];
        // Reclaiming for an earlier row may already have paused this candidate.
        if (!request || !request->sequence ||
            request->cancelled.load(std::memory_order_acquire) ||
            instance_.program->context_blocks(*request->sequence) ||
            !(request->is_control_ready() || request->is_decode_ready() ||
              request->is_prefilling() || request->is_replaying())) {
            continue;
        }
        const ExecutionUnit unit{
            *request->sequence,
            request->is_control_ready()  ? UnitKind::Control
            : request->is_decode_ready() ? UnitKind::Decode
            : request->is_replaying()    ? UnitKind::Replay
                                         : UnitKind::Prefill,
            request->is_control_ready()
                ? static_cast<std::uint32_t>(request->output.pending_control_tokens().size())
            : request->is_decode_ready()
                ? (request->recovery_pending ? 1U
                                             : request->output.model_token_budget_remaining(
                                                   request->budget->remaining()))
                : 0U};
        for (;;) {
            const auto result = instance_.program->reserve_units({&unit, 1});
            if (result) {
                runnable_units_[lane] = true;
                break;
            }
            if (instance_.program->has_context_transaction()) { break; }
            if (reclaim(result.shortage, false)) {
                if (!instance_.program->has_context_transaction()) { continue; }
                break;
            }
            if (recovering == lane) {
                throw std::logic_error("protected recovery exceeded its Native reservation");
            }
            if (!recovering && oldest == lane) {
                // Only the oldest required unit can displace younger residents. Other
                // failed rows wait or yield their own lane; they cannot block ready rows.
                // The same shortage has already exhausted the cache.
                if (pause_reclaim_victim(request->id)) { break; }
                // The capacity contract error (resource-scheduling §3): nothing of the unit
                // ran, so only the residents and paused requests fail and the Engine keeps
                // serving (recover_locked).
                const char* kind = unit.kind == UnitKind::Control  ? "control"
                                   : unit.kind == UnitKind::Decode ? "decode"
                                   : unit.kind == UnitKind::Replay ? "replay"
                                                                   : "prefill";
                throw RecoverableExecutionError(
                    "oldest resident cannot obtain its legal unit (request " +
                    std::to_string(request->id) + ", " + kind + " unit, " +
                    std::to_string(result.shortage.main_kv_pages) +
                    " KV page(s) short after reclaim)");
            }
            if (oldest != lane && (!blocked || request->id > slots_[*blocked]->id)) {
                blocked = lane;
            }
            break;
        }
    }
    if (blocked && !instance_.program->has_context_transaction()) {
        (void)pause_resident(*blocked);
    }
    // A pause may have selected an already licensed younger row. Its permit belongs
    // to Native cleanup, and it must not enter this cycle's compact execution batch.
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        if (!slots_[lane] || slots_[lane]->model_state == EngineRequestState::Pausing ||
            (slots_[lane]->sequence &&
             instance_.program->context_blocks(*slots_[lane]->sequence))) {
            runnable_units_[lane] = false;
        }
    }
}

} // namespace infernix::runtime
