#pragma once

namespace infernix::runtime {

template <class Instance>
bool EngineCore<Instance>::recover_locked(const std::exception_ptr& error) noexcept {
    if constexpr (!requires { instance_.program->recover_after_failure(); }) {
        return false;
    } else {
        try {
            if (materializing_ || context_owner_) { return false; }
            // A paused request releases its suspended state as a cancelled one does, while the
            // Program still owns it.
            std::uint32_t failed = 0;
            for (auto& request : paused_) {
                request->suspended.reset();
                complete_error(request, error);
                scheduler_.capacity_released();
                ++failed;
            }
            paused_.clear();
            if (!instance_.program->recover_after_failure()) { return false; }
            admission_decision_.reset();
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] == nullptr) { continue; }
                complete_error(slots_[lane], error);
                remove_completed_slot(lane);
                ++failed;
            }
            std::string what = "unknown error";
            try {
                std::rethrow_exception(error);
            } catch (const std::exception& e) { what = e.what(); } catch (...) {}
            publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                               "%s: failed %u running request(s); the Engine keeps serving",
                               what.c_str(), failed);
            request_admission_check();
            publish_runtime_stats();
            return true;
        } catch (...) {
            return false;
        }
    }
}

template <class Instance>
void EngineCore<Instance>::fail_all_locked(std::exception_ptr error, bool shutdown) noexcept {
    std::deque<std::shared_ptr<Request>> pending;
    {
        std::lock_guard lock(queue_mutex_);
        failed_ = true;
        pending.swap(pending_);
    }
    scheduler_ = Scheduling{};
    const std::shared_ptr<Request> materializing_request =
        materializing_ ? materializing_->request : nullptr;
    // An orderly stop saves the prefix cache during the Program cleanup, which takes seconds
    // for a large Host tier: answer every request first rather than after the save.
    if (shutdown) {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) { answer_error(slots_[lane], error); }
        }
        if (materializing_request != nullptr) { answer_error(materializing_request, error); }
        for (const auto& request : pending) { complete_error(request, error); }
        pending.clear();
    }
    // An orderly stop also saves an attached prefix cache file.
    if (shutdown) {
        instance_.program->shutdown_cleanup();
    } else {
        instance_.program->fail_all_cleanup();
    }
    materializing_.reset();
    admission_decision_.reset();
    context_owner_.reset();
    for (auto& request : paused_) {
        request->suspended.reset();
        complete_error(request, error);
    }
    paused_.clear();
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        if (slots_[lane] != nullptr) {
            complete_error(slots_[lane], error);
            slots_[lane].reset();
        }
    }
    if (materializing_request != nullptr) { complete_error(materializing_request, error); }
    for (const auto& request : pending) { complete_error(request, error); }
    publish_runtime_stats();
}

template <class Instance>
void EngineCore<Instance>::warn_long_step(Clock::time_point started, Clock::time_point admitted,
                                          Clock::time_point rounds) noexcept {
    const Clock::time_point ended = Clock::now();
    if (ended - started < kLongStep) [[likely]] { return; }
    if (rounds < admitted) { rounds = admitted; } // a step that threw before its rounds
    if (rounds - started < kLongStep && ended - started < kLongPrefillStep) { return; }
    ++long_steps_unreported_;
    if (ended < next_long_step_report_) { return; }
    next_long_step_report_ = ended + kLongStepQuiet;
    const auto seconds     = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                       "an engine step took %.2f s, holding every request (admission and cache work %.2f s, "
                       "rounds %.2f s, prefill %.2f s); %llu such steps since the last report",
                       seconds(started, ended), seconds(started, std::max(admitted, started)),
                       seconds(std::max(admitted, started), rounds), seconds(rounds, ended),
                       static_cast<unsigned long long>(long_steps_unreported_));
    long_steps_unreported_ = 0;
}

template <class Instance>
void EngineCore<Instance>::worker_loop() noexcept {
    for (;;) {
        {
            std::unique_lock lock(queue_mutex_);
            if (!stopping_ && pending_.empty() && resident_empty() && paused_.empty() &&
                !instance_.program->has_context_transaction()) {
                const auto woken = [&] {
                    return stopping_ || !pending_.empty() || maintenance_requested_;
                };
                if (background_pending_) {
                    if (!queue_cv_.wait_for(lock, kBackgroundTick, woken)) {
                        lock.unlock();
                        std::scoped_lock execution_lock(execution_mutex_);
                        try {
                            poll_background_locked();
                        } catch (...) {
                            fail_all_locked(std::current_exception());
                            return;
                        }
                        continue;
                    }
                } else {
                    queue_cv_.wait(lock, woken);
                }
                if (!stopping_ && pending_.empty() && maintenance_requested_) {
                    maintenance_requested_ = false;
                    lock.unlock();
                    if constexpr (kProgramMaintains) {
                        std::scoped_lock execution_lock(execution_mutex_);
                        try {
                            instance_.program->maintain();
                        } catch (const std::exception& error) {
                            publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                                               "VRAM resize outside rounds failed: %s",
                                               error.what());
                        }
                    }
                    continue;
                }
            }
            if (maintenance_requested_) {
                maintenance_requested_ = false; // rounds resize at their own boundaries
            }
            if (stopping_) {
                lock.unlock();
                std::scoped_lock execution_lock(execution_mutex_);
                fail_all_locked(
                    std::make_exception_ptr(RequestError(RequestErrorKind::Unavailable,
                                                         "inference engine is shutting down")),
                    true);
                return;
            }
        }
        // A status or admin call waiting for the lock goes first (lock_between_steps).
        while (external_waiters_.load(std::memory_order_acquire) != 0) {
            std::this_thread::yield();
        }
        std::unique_lock execution_lock(execution_mutex_);
        bool executed = false;
        // The step's phase boundaries, for the long-step warning.
        const Clock::time_point step_started = Clock::now();
        Clock::time_point admitted = step_started, rounds = step_started;
        try {
            poll_background_locked();
            set_host_work_class(HostWorkClass::Control);
            auto boundary = begin_host_phase();
            (void)expire_pending_requests();
            executed = progress_context_transaction(boundary);
            (void)settle_terminal_requests(boundary);
            cancel_active_requests(snapshot_cancellations(), boundary);
            for (auto it = paused_.begin();
                 !instance_.program->has_context_transaction() && it != paused_.end();) {
                const auto request = *it;
                if (!request->cancelled.load(std::memory_order_acquire)) {
                    ++it;
                    continue;
                }
                request->suspended.reset();
                it = paused_.erase(it);
                complete_detached_cancelled(request);
                scheduler_.capacity_released();
            }
            const bool recovering =
                std::any_of(slots_.begin(), slots_.end(),
                            [](const auto& r) { return r && r->recovery_pending; }) ||
                (materializing_ && materializing_->resumed);
            if (paused_.empty() && !context_owner_ && !recovering) {
                scheduler_.paused_queue_empty();
            }
            if (!recovering &&
                ((admission_decision_ && admission_decision_->restoring) ||
                 scheduler_.should_restore(!paused_.empty(), resident_empty()))) {
                (void)try_admit_one(true);
                executed |= progress_context_transaction(boundary);
            }
            reserve_resident_units();
            // A failed restore leaves spare resources available to fresh requests.
            // An in-flight restoration/reclaim keeps its own candidate until settled.
            if (!admission_decision_ || !admission_decision_->restoring) {
                if (!admission_decision_ && consume_admission_check()) {
                    ++admission_generation_;
                    scheduler_.begin_admission_scan();
                }
                if (admission_decision_ || scheduler_.admission_scan_pending()) {
                    (void)try_admit_one(false);
                }
            }
            hold_queued_sources();
            if (instance_.program->has_context_transaction()) {
                executed |= progress_context_transaction(boundary);
                if (!instance_.program->has_context_transaction()) { reserve_resident_units(); }
            }
            admitted             = Clock::now();
            const auto cancelled = snapshot_cancellations();
            auto controls        = scheduler_.build_control_membership(slots_, max_concurrency_);
            ControlMembership selected_control;
            selected_control.row_stride = controls.row_stride;
            for (std::size_t row = 0; row < controls.size; ++row) {
                if (!runnable_units_[controls.lanes[row]] ||
                    slots_[controls.lanes[row]]->cancelled.load(std::memory_order_acquire)) {
                    continue;
                }
                selected_control.lanes[selected_control.size]       = controls.lanes[row];
                selected_control.sequences[selected_control.size++] = controls.sequences[row];
                const auto begin = controls.tokens.begin() + row * controls.row_stride;
                selected_control.tokens.insert(selected_control.tokens.end(), begin,
                                               begin + controls.row_stride);
            }
            controls = std::move(selected_control);
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            if (!controls.empty()) {
                set_host_work_class(HostWorkClass::Control);
                run_control_batch(controls);
                executed = true;
            }
            // Control rows become decode-ready next cycle, after reserving their new unit.
            auto decode = scheduler_.build_round_membership(slots_, max_concurrency_);
            {
                RoundMembership selected;
                for (std::size_t row = 0; row < decode.size; ++row) {
                    if (!runnable_units_[decode.lanes[row]] ||
                        slots_[decode.lanes[row]]->cancelled.load(std::memory_order_acquire)) {
                        continue;
                    }
                    if (std::find(controls.lane_span().begin(), controls.lane_span().end(),
                                  decode.lanes[row]) != controls.lane_span().end()) {
                        continue;
                    }
                    selected.lanes[selected.size]     = decode.lanes[row];
                    selected.sequences[selected.size] = decode.sequences[row];
                    selected.budgets[selected.size++] = decode.budgets[row];
                }
                decode = selected;
            }
            // With a Program that mixes, the prefill turn's call can ride in the decode round:
            // one Forward runs both, and the turn is taken.
            std::optional<std::uint32_t> mixed_lane;
            std::uint64_t decode_round_ns = 0;
            if (!decode.empty()) {
                const auto decode_start = Clock::now();
                set_host_work_class(HostWorkClass::Decode, decode.lane_span());
                mixed_lane = mixable_prefill();
                if (mixed_lane) {
                    const auto request = slots_[*mixed_lane];
                    run_mixed_round(decode, *mixed_lane, cancelled);
                    scheduler_.prefill_executed(*mixed_lane, max_concurrency_);
                    update_recovery(request);
                    decode_catchup_ns_ = 0;
                    prefill_skips_     = 0;
                } else {
                    run_decode_round(decode, cancelled);
                    decode_round_ns    = elapsed_ns(decode_start, Clock::now());
                    decode_catchup_ns_ = decode_catchup_ns_ > decode_round_ns
                                             ? decode_catchup_ns_ - decode_round_ns
                                             : 0U;
                }
                executed = true;
            }
            if (instance_.program->has_context_transaction()) {
                set_host_work_class(HostWorkClass::Control);
                auto progress_boundary = begin_host_phase();
                executed |= progress_context_transaction(progress_boundary);
                if (!instance_.program->has_context_transaction()) {
                    // Control/Decode permits were consumed. Only the still-unexecuted
                    // Prefill/Replay turn can receive a new permit in this round.
                    reserve_resident_units(ReservationScope::Prefill);
                }
                finish_engine_phase(progress_boundary, EngineHostPhase::Boundary);
            }
            rounds             = Clock::now();
            auto prefill_slots = slots_;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (!runnable_units_[lane] ||
                    (prefill_slots[lane] &&
                     prefill_slots[lane]->cancelled.load(std::memory_order_acquire))) {
                    prefill_slots[lane].reset();
                }
            }
            const auto prefill_lane =
                mixed_lane ? std::nullopt : scheduler_.next_prefill(prefill_slots, max_concurrency_);
            const bool decode_still_active =
                !decode.empty() &&
                std::any_of(slots_.begin(), slots_.begin() + max_concurrency_, [](const auto& req) {
                    return req && req->model_state == EngineRequestState::DecodeReady &&
                           !req->cancelled.load(std::memory_order_acquire);
                });
            // Time-balanced decode-beside-prefill pacing: after a heavy non-mixed prefill step
            // runs beside active decode, give decode additional rounds (bounded by
            // kMaxPrefillSkips and kMaxPrefillDebtNs) so decode stays interactive without
            // starving prefill.
            const bool pace_skip_prefill =
                prefill_lane.has_value() && decode_still_active && decode_catchup_ns_ > 0 &&
                prefill_skips_ < kMaxPrefillSkips;
            if (pace_skip_prefill) {
                ++prefill_skips_;
            } else if (const auto lane = prefill_lane) {
                const auto prefill_start = Clock::now();
                const auto request       = slots_[*lane];
                set_host_work_class(HostWorkClass::Prefill);
                if (request->is_replaying()) {
                    ProgramCallScope call(*this);
                    auto progress = instance_.program->advance_replay(*request->sequence,
                                                                      &call.failed_timing());
                    call.finish(progress.timing);
                    if (!request->first_output_timing) {
                        record_execution_work(request->replay_work, progress.timing);
                    }
                    request->replayed_tokens += progress.processed_tokens;
                    cumulative_stats_.replayed_tokens += progress.processed_tokens;
                    if (progress.complete) {
                        ++cumulative_stats_.replay_restores;
                        ++request->replay_restores;
                        request->model_state = request->resume_phase;
                        observe_scheduling(request,
                                           GenerationSchedulingTransition::ReplayComplete);
                    }
                } else {
                    run_prefill_step(*lane, snapshot_cancellations());
                }
                scheduler_.prefill_executed(*lane, max_concurrency_);
                update_recovery(request);
                const std::uint64_t prefill_ns = elapsed_ns(prefill_start, Clock::now());
                if (decode_still_active) {
                    decode_catchup_ns_ = std::min(prefill_ns, kMaxPrefillDebtNs);
                } else {
                    decode_catchup_ns_ = 0;
                }
                prefill_skips_ = 0;
                executed       = true;
            } else {
                decode_catchup_ns_ = 0;
                prefill_skips_     = 0;
            }
            publish_runtime_stats();
        } catch (const RecoverableExecutionError&) {
            auto error = std::current_exception();
            if (!recover_locked(error)) {
                fail_all_locked(error);
                return;
            }
            executed = true;
        } catch (...) {
            auto error = std::current_exception();
            fail_all_locked(error);
            return;
        }
        if constexpr (kProgramPollsBackground) {
            background_pending_ = instance_.program->background_pending();
        }
        execution_lock.unlock();
        warn_long_step(step_started, admitted, rounds);
        if (!executed) {
            std::unique_lock lock(queue_mutex_);
            queue_cv_.wait_for(lock, std::chrono::milliseconds(1));
        }
    }
}

} // namespace infernix::runtime
