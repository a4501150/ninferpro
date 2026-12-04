#pragma once

namespace infernix::runtime {

template <class Instance>
void EngineCore<Instance>::commit_pending(
    PendingBatch&& pending, std::span<const std::uint32_t> lane_indices, bool decode_round,
    const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
    EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
    const std::size_t row_count = lane_indices.size();
    if (row_count == 0 || row_count != pending.row_count() || pending.row_stride() == 0 ||
        (!pending.row_counts().empty() && pending.row_counts().size() != row_count) ||
        pending.tokens().size() < static_cast<std::size_t>(pending.row_stride()) * row_count) {
        (void)instance_.program->abort_pending(std::move(pending));
        throw std::logic_error("pending batch returned an invalid ragged layout");
    }

    std::array<CommitDecision, kMaximumConcurrency> decisions{};
    std::array<FinishReason, kMaximumConcurrency> finish_reasons{};
    std::array<ContinuationAction, kMaximumConcurrency> continuations{};
    std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
    std::array<bool, kMaximumConcurrency> cancelled{};
    std::array<bool, kMaximumConcurrency> failed{};
    std::array<PendingRowFailure, kMaximumConcurrency> failures{};
    // A row whose output refused its tokens: released like a cancelled row, failed alone.
    std::array<std::exception_ptr, kMaximumConcurrency> refused{};
    bool generated_staged = false;
    std::array<std::shared_ptr<Request>, kMaximumConcurrency> terminal_requests{};
    std::array<std::uint32_t, kMaximumConcurrency> terminal_lanes{};
    std::array<FinishReason, kMaximumConcurrency> terminal_reasons{};
    std::size_t terminal_count    = 0;
    const auto rollback_generated = [&]() {
        for (std::size_t row = 0; row < row_count; ++row) {
            const auto& request = slots_[lane_indices[row]];
            if (request != nullptr) { request->output.discard_preview(); }
            if (generated_staged && request != nullptr &&
                request->generated.size() >= generated_sizes[row]) {
                request->generated.resize(generated_sizes[row]);
            }
        }
        generated_staged = false;
    };
    try {
        for (std::size_t row = 0; row < row_count; ++row) {
            const std::uint32_t lane = lane_indices[row];
            const auto& request      = slots_[lane];
            if (request == nullptr || !request->sequence || !request->lane ||
                request->lane->value != lane || !request->budget) {
                throw std::logic_error("pending row has no active Engine request");
            }
            if (decode_round) { ++request->host_timing.decode_rounds; }
            cancelled[row] = cancelled_at_unit_start[lane];
            failures[row]  = cancelled[row] ? PendingRowFailure::None : pending.row_failure(row);
            failed[row]    = failures[row] != PendingRowFailure::None;
            const std::int32_t raw_count =
                pending.row_counts().empty() ? 1 : pending.row_counts()[row];
            if (raw_count <= 0 || raw_count > static_cast<std::int32_t>(pending.row_stride())) {
                throw std::logic_error("pending row has an invalid licensed extent");
            }
            const std::uint32_t count = static_cast<std::uint32_t>(raw_count);
            const auto row_tokens     = pending.tokens().subspan(row * pending.row_stride(),
                                                                 static_cast<std::size_t>(count));
            generated_sizes[row]      = request->generated.size();
            if (failed[row]) {
                decisions[row] = CommitDecision{.terminal = true, .failed = true};
                continue;
            }
            if (cancelled[row]) {
                (void)request->output.preview_terminal(FinishReason::Cancelled);
                decisions[row] = CommitDecision{
                    .accepted_tokens = 0,
                    .terminal        = true,
                    .cancelled       = true,
                };
                finish_reasons[row] = FinishReason::Cancelled;
                continue;
            }
            OutputDecision decision;
            try {
                decision = request->output.preview_model(
                    row_tokens, request->budget->remaining(), request->budget->limit_reason());
            } catch (const RequestOutputError&) {
                refused[row]   = std::current_exception();
                cancelled[row] = true;
                request->output.discard_preview();
                decisions[row] = CommitDecision{
                    .accepted_tokens = 0,
                    .terminal        = true,
                    .cancelled       = true,
                };
                continue;
            }
            if (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                (!decision.finished() && decision.accepted_tokens != count) ||
                (decision.finished() && decision.continuation != ContinuationAction::Decode) ||
                (decision.prefix_execution_split_after &&
                 (*decision.prefix_execution_split_after == 0 ||
                  *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                throw std::logic_error("output policy returned an invalid licensed prefix");
            }
            decisions[row] = CommitDecision{
                .accepted_tokens               = decision.accepted_tokens,
                .terminal                      = decision.finished(),
                .cancelled                     = false,
                .prefix_execution_split_after  = decision.prefix_execution_split_after,
            };
            finish_reasons[row] = decision.finish_reason;
            continuations[row]  = decision.continuation;
        }
        generated_staged = true;
        for (std::size_t row = 0; row < row_count; ++row) {
            const std::uint32_t accepted = decisions[row].accepted_tokens;
            if (accepted == 0) { continue; }
            const auto& request = slots_[lane_indices[row]];
            if (request->generated.size() > request->generated.capacity() ||
                accepted > request->generated.capacity() - request->generated.size()) {
                throw std::logic_error("admission did not reserve generated-token capacity");
            }
            const auto first = pending.tokens().begin() +
                               static_cast<std::ptrdiff_t>(row * pending.row_stride());
            request->generated.insert(request->generated.end(), first,
                                      first + static_cast<std::ptrdiff_t>(accepted));
        }
    } catch (...) {
        const std::exception_ptr error = std::current_exception();
        rollback_generated();
        const auto discarded = instance_.program->abort_pending(std::move(pending));
        if (discarded.status != ConsumeStatus::Consumed) {
            throw std::logic_error("failed pending batch could not be discarded");
        }
        std::rethrow_exception(error);
    }

    std::optional<typename ModelContract::CommitResult> committed_storage;
    try {
        phase.pause_range();
        ProgramCallScope program_call(*this);
        auto committed = instance_.program->commit(
            std::move(pending), std::span<const CommitDecision>(decisions.data(), row_count),
            CommitObservation::ReleasedRowsOnly, &program_call.failed_timing());
        program_call.finish(committed.timing);
        committed_storage.emplace(std::move(committed));
        phase.resume_range();
    } catch (...) {
        rollback_generated();
        throw;
    }
    generated_staged = false;
    auto& committed  = *committed_storage;
    if (committed.row_count != row_count) {
        throw std::logic_error("Runtime commit result is not row aligned");
    }
    for (std::size_t row = 0; row < row_count; ++row) {
        const CommitDisposition expected =
            failed[row]               ? CommitDisposition::FailedReleased
            : cancelled[row]          ? CommitDisposition::CancelledReleased
            : decisions[row].terminal ? CommitDisposition::Finishable
                                      : CommitDisposition::Active;
        if (committed.rows[row].disposition != expected) {
            throw std::logic_error("Runtime commit row disposition is invalid");
        }
    }

    for (std::size_t row = 0; row < row_count; ++row) {
        const auto& request  = slots_[lane_indices[row]];
        auto& observed       = request->speculative_stats;
        const auto& counters = committed.rows[row].speculative_counters;
        cumulative_stats_.speculative_rounds += counters.rounds - observed.rounds;
        cumulative_stats_.speculative_draft_tokens +=
            counters.drafted_tokens - observed.drafted_tokens;
        cumulative_stats_.speculative_accepted_tokens +=
            counters.accepted_tokens - observed.accepted_tokens;
        cumulative_stats_.speculative_fallback_steps +=
            counters.fallback_steps - observed.fallback_steps;
        observed.rounds          = counters.rounds;
        observed.drafted_tokens  = counters.drafted_tokens;
        observed.accepted_tokens = counters.accepted_tokens;
        observed.fallback_steps  = counters.fallback_steps;
        if (cancelled[row] || failed[row]) {
            request->generation_timings = committed.rows[row].timings;
            request->speculative_stats  = std::move(committed.rows[row].speculative);
        }
    }

    if (decode_round) {
        ++cumulative_stats_.decode_rounds;
        cumulative_stats_.decode_row_rounds += row_count;
        for (std::size_t row = 0; row < row_count; ++row) {
            if (!cancelled[row]) {
                cumulative_stats_.committed_decode_tokens += decisions[row].accepted_tokens;
                slots_[lane_indices[row]]->committed_decode_tokens +=
                    decisions[row].accepted_tokens;
            }
        }
    }

    try {
        for (std::size_t row = 0; row < row_count; ++row) {
            const std::uint32_t lane     = lane_indices[row];
            const auto& request          = slots_[lane];
            const std::uint32_t accepted = decisions[row].accepted_tokens;
            if (failures[row] == PendingRowFailure::ConstraintDeadEnd) {
                complete_error(request, std::make_exception_ptr(
                                            RequestError(RequestErrorKind::ConstraintDeadEnd,
                                                         "grammar has no valid next token")));
                remove_completed_slot(lane);
                continue;
            }
            if (failures[row] == PendingRowFailure::NonFiniteLogits) {
                // A numerical failure of this request's execution, not of its input.
                publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                   "the model produced non-finite logits: failed 1 request; "
                                   "the Engine keeps serving");
                complete_error(request, std::make_exception_ptr(std::runtime_error(
                                            "the model produced non-finite logits (NaN or "
                                            "infinity); the request was not completed")));
                remove_completed_slot(lane);
                continue;
            }
            if (refused[row]) {
                std::string what = "unknown error";
                try {
                    std::rethrow_exception(refused[row]);
                } catch (const std::exception& e) { what = e.what(); } catch (...) {}
                publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                   "%s: failed 1 request; the Engine keeps serving",
                                   what.c_str());
                complete_error(request, refused[row]);
                remove_completed_slot(lane);
                continue;
            }
            if (!cancelled[row]) { request->budget->commit(accepted); }
            update_recovery(request, cancelled[row]);
            auto published = commit_output(lane, request, cancelled[row]);
            if (!published) { continue; }
            auto timing = record_committed_output(request, accepted);
            append_output(request, std::move(*published), std::move(timing), &phase);
            if (decisions[row].terminal) {
                if (cancelled[row]) {
                    terminal_requests[terminal_count] = request;
                    terminal_lanes[terminal_count]    = lane;
                    terminal_reasons[terminal_count]  = finish_reasons[row];
                    ++terminal_count;
                } else {
                    request->model_state     = EngineRequestState::ModelFinished;
                    request->terminal_reason = finish_reasons[row];
                }
            } else {
                request->model_state =
                    continuations[row] == ContinuationAction::ApplyTargetControl
                        ? EngineRequestState::ControlReady
                        : EngineRequestState::DecodeReady;
            }
        }
    } catch (...) {
        phase.finish();
        for (std::size_t index = 0; index < terminal_count; ++index) {
            complete_success(terminal_requests[index], terminal_reasons[index]);
            remove_completed_slot(terminal_lanes[index]);
        }
        throw;
    }
    phase.finish();
    for (std::size_t index = 0; index < terminal_count; ++index) {
        complete_success(terminal_requests[index], terminal_reasons[index]);
        remove_completed_slot(terminal_lanes[index]);
    }
}

template <class Instance>
void EngineCore<Instance>::resolve_prefill_progress(
    const std::shared_ptr<Request>& request, typename ModelContract::PrefillProgress&& progress,
    const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
    EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
    ++cumulative_stats_.host_work.prefill_units;
    ++request->host_timing.prefill_units;
    cumulative_stats_.computed_prefill_tokens += progress.processed_prompt_tokens;
    if (!request->admitted_begin) {
        throw std::logic_error("prefill progress has no committed admission summary");
    }
    const BeginSummary& begin = *request->admitted_begin;
    if (begin.reused_prompt_tokens > begin.prompt_tokens) {
        throw std::logic_error("admitted prefix exceeds its prompt");
    }
    const std::uint32_t suffix_tokens = begin.prompt_tokens - begin.reused_prompt_tokens;
    if (request->computed_prompt_tokens > suffix_tokens ||
        progress.processed_prompt_tokens > suffix_tokens - request->computed_prompt_tokens) {
        throw std::logic_error("prefill unit exceeded the admitted prompt suffix");
    }
    request->computed_prompt_tokens += progress.processed_prompt_tokens;
    if (progress.complete && request->computed_prompt_tokens != suffix_tokens) {
        throw std::logic_error("completed prefill did not reach the admitted prompt frontier");
    }
    if (progress.processed_prompt_tokens != 0) { publish_prompt_progress(request); }
    // Between a long prompt's calls (Qwen4Exp: after each layer-walk span) the frames it borrows
    // can be returned, so a request waiting for KV growth need not wait for the whole prompt
    // (GitHub #24: admitted after the first 65,536-token span instead of expiring in the queue).
    if (progress.capacity_released) { request_admission_check(); }
    if (!progress.complete) { return; }
    if (!request->lane || !progress.pending) {
        throw std::logic_error("completed prefill has no lane or pending token");
    }
    if (!request->admitted_begin || progress.summary != *request->admitted_begin) {
        throw std::logic_error("runtime Begin summary differs from committed admission");
    }
    const std::uint32_t lane = request->lane->value;
    request->begin           = progress.summary;
    request->readout         = std::move(progress.readout);
    const std::array<std::uint32_t, 1> lanes{lane};
    phase.finish();
    commit_pending(std::move(*progress.pending), lanes, false, cancelled_at_unit_start);
    progress.pending.reset();
    // A completed prompt returns what its prefill held (Qwen4Exp lends expert frames to a long
    // prompt), which a request waiting for KV growth may need.
    request_admission_check();
}

template <class Instance>
void EngineCore<Instance>::run_prefill_step(
    std::uint32_t lane, const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
    nvtx::ScopedRange prefill_range(nvtx::Name::Prefill, nvtx::Category::Prefill);
    EnginePhaseScope setup(*this, EngineHostPhase::CommitOutput);
    const auto request = slots_[lane];
    if (request == nullptr || !request->is_prefilling()) {
        throw std::logic_error("staged prefill lane has invalid request state");
    }
    if (!request->sequence) {
        throw std::logic_error("prefill request has no sequence handle");
    }
    setup.finish();
    RoundMasks masks;
    masks.outputs[0] = &request->output;
    auto* provider   = masks.needed(0) ? &masks : nullptr;
    ProgramCallScope program_call(*this);
    auto progress = instance_.program->advance_prefill(*request->sequence,
                                                       &program_call.failed_timing(), provider);
    program_call.finish(progress.timing);
    if (!request->first_output_timing) {
        record_execution_work(request->prefill_work, progress.timing);
    }
    resolve_prefill_progress(request, std::move(progress), cancelled_at_unit_start);
    publish_runtime_stats();
}

template <class Instance>
void EngineCore<Instance>::run_decode_round(
    const RoundMembership& membership,
    const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
    nvtx::ScopedRange decode_range(nvtx::Name::Decode, nvtx::Category::Decode,
                                   static_cast<std::uint64_t>(membership.size));
    ProgramCallScope program_call(*this);
    RoundMasks masks;
    bool masked = false;
    for (std::size_t row = 0; row < membership.size; ++row) {
        masks.outputs[row] = &slots_[membership.lane_span()[row]]->output;
        masked |= masks.needed(row);
    }
    auto pending = instance_.program->decode(
        membership.sequence_span(), membership.budget_span(), &program_call.failed_timing(),
        masked ? &masks : nullptr);
    program_call.finish(pending.execution_timing());
    commit_pending(std::move(pending), membership.lane_span(), true, cancelled_at_unit_start);
    publish_runtime_stats();
}

template <class Instance>
std::optional<std::uint32_t> EngineCore<Instance>::mixable_prefill() {
    if constexpr (requires { instance_.program->can_mix(std::declval<const SequenceHandle&>()); }) {
        if (instance_.program->has_context_transaction()) { return std::nullopt; }
        auto prefill_slots = slots_;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (!runnable_units_[lane] ||
                (prefill_slots[lane] &&
                 prefill_slots[lane]->cancelled.load(std::memory_order_acquire))) {
                prefill_slots[lane].reset();
            }
        }
        const auto lane = scheduler_.next_prefill(prefill_slots, max_concurrency_);
        if (!lane) { return std::nullopt; }
        const auto& request = slots_[*lane];
        if (!request->is_prefilling() || !request->sequence ||
            !instance_.program->can_mix(*request->sequence)) {
            return std::nullopt;
        }
        return lane;
    } else {
        return std::nullopt;
    }
}

template <class Instance>
void EngineCore<Instance>::run_mixed_round(
    const RoundMembership& membership, std::uint32_t lane,
    const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
    if constexpr (requires { instance_.program->can_mix(std::declval<const SequenceHandle&>()); }) {
        nvtx::ScopedRange decode_range(nvtx::Name::Decode, nvtx::Category::Decode,
                                       static_cast<std::uint64_t>(membership.size));
        const auto request = slots_[lane];
        ProgramCallScope program_call(*this);
        RoundMasks masks;
        bool masked = false;
        for (std::size_t row = 0; row < membership.size; ++row) {
            masks.outputs[row] = &slots_[membership.lane_span()[row]]->output;
            masked |= masks.needed(row);
        }
        auto progress = instance_.program->mixed(*request->sequence, membership.sequence_span(),
                                                 membership.budget_span(),
                                                 masked ? &masks : nullptr);
        program_call.finish(progress.pending.execution_timing());
        ++cumulative_stats_.mixed_rounds;
        if (!request->first_output_timing) {
            record_execution_work(request->prefill_work, progress.prefill.timing);
        }
        commit_pending(std::move(progress.pending), membership.lane_span(), true,
                       cancelled_at_unit_start);
        resolve_prefill_progress(request, std::move(progress.prefill), cancelled_at_unit_start);
        publish_runtime_stats();
    } else {
        (void)membership;
        (void)lane;
        (void)cancelled_at_unit_start;
        throw std::logic_error("the Program has no mixed rounds");
    }
}

template <class Instance>
void EngineCore<Instance>::run_control_batch(const ControlMembership& membership) {
    nvtx::ScopedRange control_range(nvtx::Name::ControlBatch, nvtx::Category::Control,
                                    static_cast<std::uint64_t>(membership.size));
    EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
    if (membership.empty() || membership.row_stride == 0 ||
        membership.tokens.size() !=
            static_cast<std::size_t>(membership.row_stride) * membership.size) {
        throw std::logic_error("thinking control membership is invalid");
    }

    std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
    std::array<std::optional<std::uint32_t>, kMaximumConcurrency> prefix_execution_splits{};
    bool generated_staged         = false;
    const auto rollback_generated = [&]() {
        if (!generated_staged) { return; }
        for (std::size_t row = 0; row < membership.size; ++row) {
            const auto& request = slots_[membership.lanes[row]];
            if (request != nullptr) { request->output.discard_preview(); }
            if (request != nullptr && request->generated.size() >= generated_sizes[row]) {
                request->generated.resize(generated_sizes[row]);
            }
        }
        generated_staged = false;
    };

    for (std::size_t row = 0; row < membership.size; ++row) {
        const auto& request = slots_[membership.lanes[row]];
        if (request == nullptr) {
            throw std::logic_error("thinking control membership lost its request");
        }
        generated_sizes[row] = request->generated.size();
    }
    generated_staged = true;
    try {
        for (std::size_t row = 0; row < membership.size; ++row) {
            const std::uint32_t lane = membership.lanes[row];
            const auto& request      = slots_[lane];
            if (request == nullptr || !request->is_control_ready() || !request->budget ||
                !request->sequence || !request->lane || request->lane->value != lane) {
                throw std::logic_error("thinking control row lost its active request");
            }
            const std::span<const TokenId> tokens =
                std::span<const TokenId>(membership.tokens)
                    .subspan(row * membership.row_stride, membership.row_stride);
            const OutputDecision decision =
                request->output.preview_control(tokens, request->budget->remaining());
            if (decision.accepted_tokens != membership.row_stride || decision.finished() ||
                decision.continuation != ContinuationAction::Decode ||
                (decision.prefix_execution_split_after &&
                 (*decision.prefix_execution_split_after == 0 ||
                  *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                throw std::logic_error("target control preview returned an invalid decision");
            }
            prefix_execution_splits[row] = decision.prefix_execution_split_after;
            if (request->generated.size() > request->generated.capacity() ||
                tokens.size() > request->generated.capacity() - request->generated.size()) {
                throw std::logic_error(
                    "admission did not reserve thinking-control token capacity");
            }
            request->generated.insert(request->generated.end(), tokens.begin(), tokens.end());
        }
        phase.pause_range();
        ProgramCallScope program_call(*this);
        const runtime::ExecutionTiming timing = instance_.program->append_forced_tokens(
            membership.sequence_span(), membership.tokens, membership.row_stride,
            std::span<const std::optional<std::uint32_t>>(prefix_execution_splits.data(),
                                                          membership.size),
            &program_call.failed_timing());
        program_call.finish(timing);
        phase.resume_range();
    } catch (...) {
        rollback_generated();
        throw;
    }
    generated_staged = false;

    ++cumulative_stats_.host_work.control_units;
    for (const std::uint32_t lane : membership.lane_span()) {
        ++slots_[lane]->host_timing.control_units;
        slots_[lane]->committed_decode_tokens += membership.row_stride;
    }
    cumulative_stats_.committed_decode_tokens += membership.size * membership.row_stride;

    for (std::size_t row = 0; row < membership.size; ++row) {
        const std::uint32_t lane = membership.lanes[row];
        const auto& request      = slots_[lane];
        request->budget->commit(membership.row_stride);
        if (auto published = commit_output(lane, request, false)) {
            auto timing = record_committed_output(request, membership.row_stride);
            append_output(request, std::move(*published), std::move(timing), &phase);
            update_recovery(request);
            request->model_state = EngineRequestState::DecodeReady;
        }
    }
    publish_runtime_stats();
}

} // namespace infernix::runtime
