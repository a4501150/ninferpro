// Request admission, incremental KV page reservation, and pause/replay recovery: a binding
// reserves its prompt (or paused ledger) plus one round of KV pages and grows on demand in
// reserve_units(), allowing a fixed unified KV pool to serve oversubscribed concurrency.

#include "models/glm5_next/program/program_impl.h"

#include "models/common/prefix/block_keys.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::glm5_next::detail {

namespace {

ops::SamplingConfig translate(const ResolvedSamplingParameters& s) {
    if (!(s.temperature >= 0.0F) || !(s.top_p > 0.0F && s.top_p <= 1.0F) || s.min_p < 0.0F || s.min_p > 1.0F) {
        throw std::invalid_argument("Glm5Next: sampling parameters are out of range");
    }
    ops::SamplingConfig out;
    out.temperature       = s.temperature;
    out.top_k             = s.top_k;
    out.top_p             = s.top_p;
    out.min_p             = s.min_p;
    out.presence_penalty  = s.presence_penalty;
    out.frequency_penalty = s.frequency_penalty;
    out.seed              = s.seed;
    return out;
}

} // namespace

RequestBasePlan ProgramImpl::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    const auto& data = PreparedPromptAccess::view(prompt);
    if (data.has_media() && !parameters_.vision) {
        throw std::invalid_argument(
            "Glm5Next: images and video need an engine started with --vision");
    }
    const auto n = static_cast<std::uint32_t>(data.token_ids.size());
    if (n == 0 || n > options_.max_context) {
        throw std::invalid_argument("Glm5Next: the prompt is empty or exceeds max_context");
    }
    for (const TokenId id : options.readout_tokens) {
        if (id < 0 || id >= token_domain_) {
            throw std::invalid_argument("readout token is outside the public token domain");
        }
    }
    auto base                             = std::make_unique<BasePlanImpl>();
    base->readout_tokens                  = options.readout_tokens;
    base->constraint                      = compile_constraint(options.constraint);
    base->summary.prompt_tokens           = n;
    base->summary.requested_output_tokens = options.requested_output_tokens;
    const std::uint32_t capacity_output   = options_.max_context - n + 1U;
    base->summary.effective_output_tokens = std::min(options.requested_output_tokens, capacity_output);
    base->summary.effective_limit_reason  = options.requested_output_tokens <= capacity_output
                                                ? FinishReason::OutputLimit
                                                : FinishReason::ContextCapacity;
    base->reuse = prefix_ != nullptr && options.allow_prefix_reuse && data.identity.reusable;
    base->summary.publish_continuation = base->reuse;
    base->sampling                     = translate(options.sampling);
    base->positions = std::min(options_.max_context, n + base->summary.effective_output_tokens);
    base->pages     = (base->positions + kPagedKVPageSize - 1) / kPagedKVPageSize;
    base->prompt    = std::make_shared<const PreparedPrompt>(std::move(prompt));
    return RequestBasePlan(std::move(base));
}

bool ProgramImpl::feasible(const RequestBasePlan& base) const noexcept {
    return base.impl_ != nullptr && base.impl_->pages <= pool_->capacity_pages() &&
           base.impl_->pages <= static_cast<std::uint32_t>(plan_.pages_per_row);
}

std::uint32_t ProgramImpl::binding_pages(const BasePlanImpl& base, std::uint32_t end) const noexcept {
    const std::uint32_t positions = std::min(base.positions, end + round_positions());
    return (positions + kPagedKVPageSize - 1) / kPagedKVPageSize;
}

std::vector<SourceCandidate> ProgramImpl::hybrid_sources(const RequestBasePlan& base,
                                                         std::uint32_t maximum_frontier) {
    const BasePlanImpl& b = *base.impl_;
    const auto& data      = PreparedPromptAccess::view(*b.prompt);
    std::vector<SourceCandidate> out;
    const auto make_source = [&](std::optional<PrefixSelection> selection) {
        auto impl   = std::make_shared<QuoteImpl>();
        impl->pages = binding_pages(b, b.summary.prompt_tokens);
        SourceCandidate out;
        if (selection) {
            if (selection->snapshot) {
                out.reused_tokens = selection->frontier;
                out.reuse_path    = PrefixReusePath::HybridSnapshot;
                out.from_disk     = prefix_->fetch_holds(*selection->snapshot);
            }
            impl->prefix = std::move(selection);
        }
        out.hybrid = std::move(impl);
        return out;
    };
    if (prefix_) {
        if (b.reuse && prefix_->disk_attached() && prefix_disk_fetch(data, maximum_frontier)) {
            return {};
        }
        std::optional<PrefixSelection> chosen = prefix_select(data, b, kNoLane, maximum_frontier);
        if (chosen && chosen->snapshot && chosen->frontier > 0 &&
            chosen->frontier <= maximum_frontier) {
            out.push_back(make_source(std::move(chosen)));
        }
        out.push_back(make_source(prefix_root(data, b)));
    } else {
        out.push_back(make_source(std::nullopt));
    }
    return out;
}

std::uint32_t ProgramImpl::hybrid_choose_lane(std::uint32_t free_mask,
                                              const SourceCandidate& source) const noexcept {
    if (!prefix_) {
        for (std::uint32_t l = 0; l < options_.max_concurrency; ++l) {
            if ((free_mask & (1U << l)) != 0U) { return l; }
        }
        return 0U;
    }
    std::optional<runtime::prefix_cache::SnapshotRef> wanted;
    if (source.hybrid && source.hybrid->prefix && source.hybrid->prefix->snapshot) {
        wanted = *source.hybrid->prefix->snapshot;
    }
    return prefix_->choose_free_lane(free_mask, wanted);
}

std::vector<std::uint32_t> ProgramImpl::plan_calls(std::uint32_t begin, std::uint32_t end) const {
    std::vector<std::uint32_t> ends;
    for (std::uint32_t at = begin; at < end;) {
        at = std::min(end, at + static_cast<std::uint32_t>(chunk_));
        ends.push_back(at);
    }
    return ends;
}

void ProgramImpl::reset_slot(std::uint32_t slot) {
    const cudaStream_t s = device_.stream;
    for (std::uint32_t l = 0; l < c_.kda_layers; ++l) {
        Tensor conv      = kda_->conv_slot(l, static_cast<std::int32_t>(slot));
        Tensor recurrent = kda_->recurrent_slot(l, static_cast<std::int32_t>(slot));
        CUDA_CHECK(cudaMemsetAsync(conv.data, 0, conv.bytes(), s));
        CUDA_CHECK(cudaMemsetAsync(recurrent.data, 0, recurrent.bytes(), s));
    }
    CUDA_CHECK(cudaMemsetAsync(static_cast<std::int32_t*>(token_counts_.p) + slot * static_cast<std::size_t>(token_domain_),
                               0, 4ULL * token_domain_, s));
}

runtime::ResourceReservation ProgramImpl::start_binding(const RequestBasePlan& base, runtime::LaneId destination,
                                                        const SourceCandidate& source, ResumeState* resume) {
    if (source.hybrid == nullptr) { throw std::logic_error("Glm5Next: a binding source carries no quote"); }
    if (resume != nullptr && resume->impl_ == nullptr) {
        throw std::logic_error("Glm5Next: a resume carries no state");
    }
    const std::uint32_t index = destination.value;
    if (index >= options_.max_concurrency || lanes_[index].phase != Phase::Free || in_transaction()) {
        throw std::logic_error("Glm5Next: the binding destination is not free");
    }
    // A request paused after its first committed output token replays its ledger; one paused
    // inside its prompt re-binds the prompt from the deepest cached snapshot.
    if (resume != nullptr && resume->impl_->generated) {
        return bind_replay(*base.impl_, index, *resume->impl_);
    }
    const BasePlanImpl& b = *base.impl_;
    const QuoteImpl& q    = *source.hybrid;
    Lane& lane            = lanes_[index];
    const auto& data      = PreparedPromptAccess::view(*b.prompt);
    // The binding re-selects for the actual lane (a lane-resident snapshot needs no image restore);
    // a changed choice is no shortage: the Engine falls back to the root source.
    std::optional<PrefixSelection> selection;
    if (prefix_) {
        if (q.prefix && q.prefix->snapshot) {
            selection = prefix_select(data, b, index);
            if (!selection || !selection->snapshot || selection->frontier != source.reused_tokens) {
                runtime::ResourceReservation out;
                return out;
            }
        } else {
            selection = prefix_root(data, b);
        }
        prefix_pin(*selection);
    }
    const auto shortage_of = [&](std::uint32_t need) {
        runtime::ResourceReservation out;
        out.shortage.main_kv_pages = need - std::min(need, pool_->available_pages());
        return out;
    };
    lane.history.assign(data.token_ids.begin(), data.token_ids.end());
    lane.history.reserve(lane.history.size() + b.summary.effective_output_tokens + 1);
    lane.prompt_tokens = static_cast<std::uint32_t>(lane.history.size());
    lane.prefill_end   = lane.prompt_tokens;
    lane.replay        = false;
    // Reset before activation: a resume's activation sets the lane's frontier and state.
    lane.state_tokens  = 0;
    lane.extent        = b.positions;
    lane.row           = tables_->acquire(static_cast<std::int32_t>(index));
    lane.speculative   = {};
    if (selection) {
        lane.prefix.reuse          = b.summary.publish_continuation;
        lane.prefix.hashes         = data.block_hashes;
        lane.prefix.extras         = data.block_extras;
        // The key every block after the prompt carries: the prompt's every media item.
        lane.prefix.trailing_extra = common::prefix::all_vision_key(data.vision_items);
        lane.prefix.hints          = data.tap_hints.hints;
        // Make room from cached blocks before reserving; drain pending Host writes before failing.
        pc_make_room(selection->need);
        if (pool_->available_pages() < selection->need && prefix_->transfers_pending()) {
            prefix_->drain();
            pc_make_room(selection->need);
        }
        auto reservation = pool_->reserve(selection->need);
        if (!reservation) {
            const auto out = shortage_of(selection->need);
            prefix_unpin(*selection);
            lane.row = KVExecutionRowLease{};
            return out;
        }
        const std::uint64_t restored = prefix_->counters().host_restore_bytes;
        prefix_activate(lane, index, *selection, *reservation, q.pages);
        lane.prefix.cached_tokens  = selection->cached_tokens;
        lane.prefix.restored_bytes = prefix_->counters().host_restore_bytes - restored;
        lane.reservation           = std::move(*reservation);
        lane.prefix.reused         = selection->frontier;
        lane.calls                 = selection->plan.ends;
    } else {
        auto reservation = pool_->reserve(q.pages);
        if (!reservation) {
            const auto out = shortage_of(q.pages);
            lane.row       = KVExecutionRowLease{};
            return out;
        }
        lane.pages.clear();
        lane.pages.reserve(q.pages);
        pool_->materialize(*reservation, q.pages, lane.pages);
        lane.reservation = std::move(*reservation);
        tables_->publish(lane.row.handle(), 0, std::span<const DeviceKVPageLease>(lane.pages),
                         device_.stream);
        reset_slot(index);
        lane.calls = plan_calls(0, lane.prompt_tokens);
    }
    vision_plan(lane, data, selection ? selection->frontier : 0U);
    lane.next_call = 0;
    std::fill(lane.prompt_uses.begin(), lane.prompt_uses.end(), 0U);
    lane.prompt_counted = 0;
    lane.sampling       = b.sampling;
    lane.sampling.token_counts =
        static_cast<std::int32_t*>(token_counts_.p) + static_cast<std::size_t>(index) * token_domain_;
    *nonfinite_flag(index)  = 0; // the lane's earlier rounds have completed
    lane.sampling.nonfinite = nonfinite_flag(index);
    lane.readout            = b.readout_tokens;
    lane.prompt             = b.prompt;
    lane.constraint         = b.constraint;
    lane.constraint_round.clear();
    lane.constraint_trace.clear();
    lane.epoch           = ++next_epoch_;
    lane.phase           = Phase::Prefill;
    lane.prefill_ns      = 0;
    lane.decode_ns       = 0;
    lane.decode_share_ns = 0;
    if (drafter_) {
        lane.speculative.enabled      = true;
        lane.speculative.backend      = SpeculativeBackend::DFlash2;
        lane.speculative.draft_window = static_cast<std::uint32_t>(plan_.draft);
        lane.speculative.accepted_per_position.assign(static_cast<std::size_t>(plan_.draft), 0);
        lane.calibration.reset();
        lane.policy_rounds = 0;
    }
    lane.cache_at_admission = residency_->stats();
    lane.begin              = runtime::BeginSummary{
        .prompt_tokens        = lane.prompt_tokens,
        .reused_prompt_tokens = source.reused_tokens,
        .prefix_reuse_path = source.reused_tokens != 0 ? source.reuse_path : PrefixReusePath::Root,
        .prefix_from_disk  = source.reused_tokens != 0 && source.from_disk};
    if (resume != nullptr) { restore_request(lane, *resume->impl_); }
    transaction_lane_ = index;
    replaying_        = false;
    runtime::ResourceReservation out;
    out.reserved = true;
    return out;
}

void ProgramImpl::save_request(const Lane& lane, ResumeStateImpl& r) const {
    r.begin              = lane.begin;
    r.prefill_ns         = lane.prefill_ns;
    r.decode_ns          = lane.decode_ns;
    r.decode_share_ns    = lane.decode_share_ns;
    r.speculative        = lane.speculative;
    r.calibration        = lane.calibration;
    r.policy_rounds      = lane.policy_rounds;
    r.constraint_trace   = lane.constraint_trace;
    r.cache_at_admission = lane.cache_at_admission;
}

void ProgramImpl::restore_request(Lane& lane, const ResumeStateImpl& r) {
    lane.begin              = r.begin;
    lane.prefill_ns         = r.prefill_ns;
    lane.decode_ns          = r.decode_ns;
    lane.decode_share_ns    = r.decode_share_ns;
    lane.speculative        = r.speculative;
    lane.calibration        = r.calibration;
    lane.policy_rounds      = r.policy_rounds;
    lane.constraint_trace   = r.constraint_trace;
    lane.cache_at_admission = r.cache_at_admission;
}

void ProgramImpl::rebuild_token_counts(const Lane& lane) {
    const cudaStream_t s = device_.stream;
    auto* counts         = lane.sampling.token_counts;
    if (lane.sampling.presence_penalty == 0.0F && lane.sampling.frequency_penalty == 0.0F) {
        CUDA_CHECK(cudaMemsetAsync(counts, 0, 4ULL * token_domain_, s));
        return;
    }
    std::vector<std::int32_t> host(static_cast<std::size_t>(token_domain_), 0);
    for (std::size_t i = lane.prompt_tokens; i < lane.history.size(); ++i) {
        const std::int32_t token = lane.history[i];
        if (token >= 0 && token < token_domain_) { ++host[static_cast<std::size_t>(token)]; }
    }
    CUDA_CHECK(cudaMemcpyAsync(counts, host.data(), 4ULL * token_domain_, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
}

runtime::ResourceReservation ProgramImpl::bind_replay(const BasePlanImpl& b, std::uint32_t index,
                                                      ResumeStateImpl& r) {
    Lane& lane               = lanes_[index];
    const auto& prompt       = PreparedPromptAccess::view(*b.prompt);
    const PreparedPromptData ledger = ledger_prompt(prompt, r);
    const std::uint32_t pages       = binding_pages(b, r.target + 1U);
    std::optional<PrefixSelection> selection;
    if (prefix_) {
        // The pause's write-through lands first so Replay can reuse the prompt's snapshots.
        prefix_->drain();
        if (b.reuse && prefix_->disk_attached()) {
            (void)prefix_disk_fetch(ledger, r.target, /*allow_off_grid=*/true);
        }
        selection = b.reuse ? prefix_select(ledger, b, index, r.target, /*allow_off_grid=*/true)
                            : prefix_root(ledger, b);
        if (!selection) {
            runtime::ResourceReservation out;
            out.shortage.main_kv_pages =
                pages > pool_->available_pages() ? pages - pool_->available_pages() : 1U;
            return out;
        }
        selection->plan = selection->frontier < r.target
                              ? runtime::prefix_cache::plan_calls(selection->frontier, r.target,
                                                                  static_cast<std::uint32_t>(chunk_), {},
                                                                  call_cost())
                              : runtime::prefix_cache::CallPlan{};
        prefix_pin(*selection);
    }
    lane.history       = r.history;
    lane.history.reserve(b.positions + 1U);
    lane.prompt_tokens = r.prompt_tokens;
    lane.prefill_end   = r.target;
    lane.state_tokens  = 0;
    lane.extent        = b.positions;
    lane.row           = tables_->acquire(static_cast<std::int32_t>(index));
    lane.speculative   = {};
    if (selection) {
        // The prompt was already published before pause; replay does not publish off-grid blocks
        // or decode tokens back into the prefix cache.
        lane.prefix.reuse          = false;
        lane.prefix.hashes         = ledger.block_hashes;
        lane.prefix.extras         = ledger.block_extras;
        lane.prefix.trailing_extra = common::prefix::all_vision_key(prompt.vision_items);
        lane.prefix.hints.clear();
        pc_make_room(selection->need);
        if (pool_->available_pages() < selection->need && prefix_->transfers_pending()) {
            prefix_->drain();
            pc_make_room(selection->need);
        }
        auto reservation = pool_->reserve(selection->need);
        if (!reservation) {
            runtime::ResourceReservation out;
            out.shortage.main_kv_pages =
                selection->need - std::min(selection->need, pool_->available_pages());
            prefix_unpin(*selection);
            lane.row = KVExecutionRowLease{};
            return out;
        }
        const std::uint64_t restored = prefix_->counters().host_restore_bytes;
        prefix_activate(lane, index, *selection, *reservation, pages);
        lane.prefix.head_resume    = false;
        lane.prefix.taps.clear();
        lane.prefix.cached_tokens  = selection->cached_tokens;
        lane.prefix.restored_bytes = prefix_->counters().host_restore_bytes - restored;
        lane.reservation           = std::move(*reservation);
        lane.prefix.reused         = selection->frontier;
        lane.calls                 = selection->plan.ends;
    } else {
        auto reservation = pool_->reserve(pages);
        if (!reservation) {
            runtime::ResourceReservation out;
            out.shortage.main_kv_pages = pages - std::min(pages, pool_->available_pages());
            lane.row                   = KVExecutionRowLease{};
            return out;
        }
        lane.pages.clear();
        lane.pages.reserve(pages);
        pool_->materialize(*reservation, pages, lane.pages);
        lane.reservation = std::move(*reservation);
        tables_->publish(lane.row.handle(), 0, std::span<const DeviceKVPageLease>(lane.pages),
                         device_.stream);
        reset_slot(index);
        lane.calls = plan_calls(0, r.target);
    }
    vision_plan(lane, ledger, selection ? selection->frontier : 0U);
    lane.next_call = 0;
    std::fill(lane.prompt_uses.begin(), lane.prompt_uses.end(), 0U);
    lane.prompt_counted = 0;
    lane.sampling       = b.sampling;
    lane.sampling.token_counts =
        static_cast<std::int32_t*>(token_counts_.p) + static_cast<std::size_t>(index) * token_domain_;
    *nonfinite_flag(index)  = 0;
    lane.sampling.nonfinite = nonfinite_flag(index);
    rebuild_token_counts(lane);
    lane.readout.clear(); // prompt readout was delivered before the pause
    lane.prompt     = b.prompt;
    lane.constraint = b.constraint;
    lane.constraint_round.clear();
    lane.epoch = ++next_epoch_;
    restore_request(lane, r);
    lane.replay = lane.state_tokens < r.target;
    lane.phase  = lane.replay ? Phase::Prefill : Phase::Decode;
    if (!lane.replay) {
        if (lane.prefix.restore) { prefix_->order_after_restore(*lane.prefix.restore, device_.stream); }
        vision_release(lane);
    }
    transaction_lane_ = index;
    replaying_        = lane.replay;
    runtime::ResourceReservation out;
    out.reserved = true;
    return out;
}

ContextProgress ProgramImpl::poll_context(runtime::CancellationFlagView cancellation) {
    if (pause_) {
        ContextProgress out{.kind = ContextOperationKind::Pause};
        out.advanced  = true;
        out.complete  = true;
        out.published = true;
        out.paused.emplace(std::move(*pause_));
        pause_.reset();
        return out;
    }
    if (!transaction_lane_) { throw std::logic_error("Glm5Next: there is no context operation"); }
    ContextProgress out{.kind = ContextOperationKind::Bind};
    if (cancellation.requested()) {
        release(*transaction_lane_);
        transaction_lane_.reset();
        replaying_   = false;
        out.complete = true;
        return out;
    }
    out.advanced  = true;
    out.complete  = true;
    out.published = true;
    out.replaying = replaying_;
    out.sequence  = handle(*transaction_lane_);
    transaction_lane_.reset();
    replaying_ = false;
    return out;
}

bool ProgramImpl::context_blocks(SequenceHandle sequence) const noexcept {
    const std::uint32_t index = ContractAccess::lane(sequence);
    if (transaction_lane_ && *transaction_lane_ == index) { return true; }
    // Another prefilling lane waits while a layer walk's span runs.
    return walk_.active && walk_.lane != index && index < lanes_.size() &&
           lanes_[index].phase == Phase::Prefill;
}

bool ProgramImpl::hybrid_reclaim(runtime::ContextResourceUsage shortage) {
    if (shortage.main_kv_pages == 0 || !prefix_) { return false; }
    const std::uint32_t before = pool_->available_pages();
    const std::uint32_t target = before + shortage.main_kv_pages;
    pc_make_room(target);
    if (pool_->available_pages() == before && prefix_->transfers_pending()) {
        prefix_->drain();
        pc_make_room(target);
    }
    return pool_->available_pages() > before;
}

runtime::ResourceReservation ProgramImpl::reserve_units(std::span<const ExecutionUnit> units) {
    runtime::ResourceReservation out;
    for (const ExecutionUnit& unit : units) {
        const std::uint32_t index = lane_of(unit.sequence);
        Lane& lane                = lanes_[index];
        std::uint32_t end         = lane.state_tokens + round_positions();
        if (unit.kind == ExecutionUnitKind::Control) { end += unit.tokens; }
        if (unit.kind == ExecutionUnitKind::Prefill || unit.kind == ExecutionUnitKind::Replay) {
            end = lane.prefill_end + round_positions();
        }
        const std::uint32_t needed =
            (std::min(end, lane.extent) + kPagedKVPageSize - 1) / kPagedKVPageSize;
        const std::uint32_t have =
            lane.prefix.page_base + static_cast<std::uint32_t>(lane.pages.size());
        if (needed <= have) { continue; }
        const std::uint32_t missing = needed - have;
        if (prefix_) {
            pc_make_room(missing);
            if (pool_->available_pages() < missing && prefix_->transfers_pending()) {
                prefix_->drain();
                pc_make_room(missing);
            }
        }
        auto reservation = pool_->reserve(missing);
        if (!reservation) {
            out.shortage.main_kv_pages +=
                std::max(1U, missing - std::min(missing, pool_->available_pages()));
            return out;
        }
        std::vector<DeviceKVPageLease> grown;
        grown.reserve(missing);
        pool_->materialize(*reservation, missing, grown);
        tables_->publish(lane.row.handle(), static_cast<std::int32_t>(have),
                         std::span<const DeviceKVPageLease>(grown), device_.stream);
        for (DeviceKVPageLease& page : grown) { lane.pages.push_back(std::move(page)); }
    }
    out.reserved = true;
    return out;
}

bool ProgramImpl::start_pause(SequenceHandle sequence) {
    if (in_transaction() || pending_transaction_ != 0) {
        diagnostic(std::string("Glm5Next: pause refused: ") +
                       (in_transaction() ? "a context transaction is open" : "a round awaits its commit"),
                   DiagnosticLevel::Warning);
        return false;
    }
    const std::uint32_t index = lane_of(sequence);
    Lane& lane                = lanes_[index];
    if (lane.phase != Phase::Prefill && lane.phase != Phase::Decode) {
        diagnostic("Glm5Next: pause refused: lane " + std::to_string(index) + " is in phase " +
                       std::to_string(static_cast<int>(lane.phase)),
                   DiagnosticLevel::Warning);
        return false;
    }
    const bool walking = walk_.active && walk_.lane == index;
    device_.synchronize();
    auto saved           = std::make_unique<ResumeStateImpl>();
    saved->generated     = lane.replay || lane.phase == Phase::Decode;
    saved->target        = lane.replay ? lane.prefill_end : lane.state_tokens;
    saved->history       = lane.history;
    saved->prompt_tokens = lane.prompt_tokens;
    save_request(lane, *saved);
    if (!walking) {
        prefix_finish(lane, index);
    } else if (prefix_ && lane.prefix.reuse && !lane.prefix.path.empty()) {
        // Inside a layer walk, layers are at different positions: write only blocks already
        // published before the walk started, then release() abandons the walk.
        prefix_->write_blocks(lane.prefix.path, device_.stream);
    }
    release(index);
    pause_.emplace(ResumeState(std::move(saved)));
    return true;
}

ReplayProgress ProgramImpl::advance_replay(SequenceHandle sequence) {
    const std::uint32_t index = lane_of(sequence);
    if (!lanes_[index].replay || lanes_[index].phase != Phase::Prefill) {
        throw std::logic_error("Glm5Next: replay on a lane that is not replaying");
    }
    const PrefillProgress progress = advance_prefill(sequence, nullptr);
    ReplayProgress out;
    out.processed_tokens = progress.processed_prompt_tokens;
    out.complete         = progress.complete;
    out.timing           = progress.timing;
    return out;
}

} // namespace infernix::models::glm5_next::detail
