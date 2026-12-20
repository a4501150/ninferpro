// DeepSeek-V4.1 execution: prefill chunks, batched CUDA-Graphed decode rounds (1-8 lanes),
// forced tokens, pre-call Engram staging, sampling, commit/discard/finish/abort/recovery, and
// usage/memory reporting.

#include "models/deepseek_v41/program/program_impl.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace infernix::models::deepseek_v41::detail {
namespace {

constexpr double kPromptSeedCredit        = 64.0;
constexpr std::int32_t kServedCallColumns = 8;

} // namespace

std::uint32_t ProgramImpl::lane_of(const SequenceHandle& sequence) const {
    const auto lane = ContractAccess::lane(sequence);
    if (ContractAccess::owner(sequence) != this || lane >= options_.max_concurrency ||
        lanes_[lane].phase == Phase::Free || lanes_[lane].epoch != ContractAccess::epoch(sequence)) {
        throw std::logic_error("DeepSeek-V4.1: stale or foreign sequence handle");
    }
    return lane;
}

GenerationTimings ProgramImpl::timings(const Lane& lane) const {
    GenerationTimings out;
    out.prefill_seconds      = static_cast<double>(lane.prefill_ns) * 1e-9;
    out.decode_seconds       = static_cast<double>(lane.decode_ns) * 1e-9;
    out.decode_share_seconds = static_cast<double>(lane.decode_share_ns) * 1e-9;
    return out;
}

void ProgramImpl::release(std::uint32_t index) noexcept {
    Lane& lane = lanes_[index];
    if (walk_.active && walk_.lane == index) { walk_abandon(); }
    if (stream_lease_.valid() && !prefilling_besides(index)) {
        try {
            return_stream_lease();
        } catch (...) {}
    }
    prefix_release(lane, index);
    lane.pages.clear();
    lane.reservation.reset();
    lane.row = KVExecutionRowLease{};
    lane.history.clear();
    lane.history.shrink_to_fit();
    lane.calls.clear();
    lane.next_call = 0;
    lane.readout.clear();
    lane.constraint.reset();
    lane.prompt.reset();
    lane.constraint_round.clear();
    lane.constraint_trace.clear();
    lane.phase        = Phase::Free;
    lane.prefill_end  = 0;
    lane.state_tokens = 0;
    lane.extent       = 0;
    lane.replay       = false;
}

void ProgramImpl::split_beside_decode(Lane& lane, std::uint32_t index) {
    const std::uint32_t cap =
        std::min<std::uint32_t>(beside_decode_chunk_, static_cast<std::uint32_t>(chunk_));
    if (cap == 0 || lane.calls[lane.next_call] - lane.state_tokens <= cap) { return; }
    // A publishing lane keeps its chunk grid (phase-aligned chunking exactness).
    if (lane.prefix.reuse) { return; }
    bool decoding = false;
    for (std::uint32_t other = 0; other < options_.max_concurrency; ++other) {
        decoding = decoding || (other != index && lanes_[other].phase == Phase::Decode);
    }
    if (!decoding) { return; }
    lane.calls.insert(lane.calls.begin() + static_cast<std::ptrdiff_t>(lane.next_call),
                      lane.state_tokens + cap);
}

void ProgramImpl::stage_sequence(std::uint32_t lane, std::int32_t begin, std::int32_t width) {
    auto* ids           = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.ids);
    auto* positions     = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.positions);
    auto* columns       = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.columns);
    const auto& history = lanes_[lane].history;
    for (std::int32_t i = 0; i < width; ++i) {
        ids[i]       = history[static_cast<std::size_t>(begin + i)];
        positions[i] = begin + i;
    }
    columns[0]                                                    = width - 1;
    reinterpret_cast<std::int32_t*>(host_io() + plan_.io.rows)[0] = static_cast<std::int32_t>(lane);
    host_lanes_[0]                                                = static_cast<std::int32_t>(lane);
    stage_engram_sequence(lane, begin, width);
}

void ProgramImpl::stage_decode(std::span<const std::uint32_t> lanes,
                               std::span<const std::int32_t> positions) {
    auto* ids     = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.ids);
    auto* pos     = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.positions);
    auto* columns = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.columns);
    auto* rows    = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.rows);
    for (std::size_t b = 0; b < lanes.size(); ++b) {
        const Lane& lane = lanes_[lanes[b]];
        ids[b]           = lane.history[static_cast<std::size_t>(positions[b])];
        pos[b]           = positions[b];
        columns[b]       = static_cast<std::int32_t>(b);
        rows[b]          = static_cast<std::int32_t>(lanes[b]);
        host_lanes_[b]   = static_cast<std::int32_t>(lanes[b]);
    }
    stage_engram_decode(lanes, positions);
}

void ProgramImpl::stage_engram_sequence(std::uint32_t lane, std::int32_t begin,
                                        std::int32_t width) {
    if (!engram_) { return; }
    const auto& meta          = parameters_.engram_meta;
    const std::size_t n_hash  = meta.n_hash_cols;
    const auto& history       = lanes_[lane].history;
    auto* host_base           = static_cast<std::uint8_t*>(engram_host_.data());
    engram_ids_.resize(static_cast<std::size_t>(width) * n_hash);
    for (std::uint32_t e = 0; e < plan_.engram_layers; ++e) {
        for (std::int32_t t = 0; t < width; ++t) {
            compute_engram_hashes_from_tokens(
                meta, e, history, begin + t,
                engram_ids_.data() + static_cast<std::size_t>(t) * n_hash);
        }
        engram_->read_raw_rows(
            e, engram_ids_,
            std::span<std::uint8_t>(host_base + e * plan_.engram_layer_stride,
                                    static_cast<std::size_t>(width) * plan_.engram_col_bytes));
    }
}

void ProgramImpl::stage_engram_decode(std::span<const std::uint32_t> lanes,
                                      std::span<const std::int32_t> positions) {
    if (!engram_) { return; }
    const auto& meta         = parameters_.engram_meta;
    const std::size_t n_hash = meta.n_hash_cols;
    const std::size_t batch  = lanes.size();
    auto* host_base          = static_cast<std::uint8_t*>(engram_host_.data());
    engram_ids_.resize(batch * n_hash);
    for (std::uint32_t e = 0; e < plan_.engram_layers; ++e) {
        for (std::size_t b = 0; b < batch; ++b) {
            compute_engram_hashes_from_tokens(meta, e, lanes_[lanes[b]].history, positions[b],
                                              engram_ids_.data() + b * n_hash);
        }
        engram_->read_raw_rows(
            e, engram_ids_,
            std::span<std::uint8_t>(host_base + e * plan_.engram_layer_stride,
                                    batch * plan_.engram_col_bytes));
    }
}

void ProgramImpl::upload_engram(std::int32_t columns) {
    if (!engram_ || columns <= 0) { return; }
    const cudaStream_t s = device_.stream;
    const auto* src      = static_cast<const std::byte*>(engram_host_.data());
    auto* dst            = static_cast<std::byte*>(engram_device_.p);
    const std::size_t bytes = static_cast<std::size_t>(columns) * plan_.engram_col_bytes;
    for (std::uint32_t e = 0; e < plan_.engram_layers; ++e) {
        const std::size_t off = e * plan_.engram_layer_stride;
        CUDA_CHECK(cudaMemcpyAsync(dst + off, src + off, bytes, cudaMemcpyHostToDevice, s));
    }
}

execution::ForwardBatch ProgramImpl::io_batch(std::int32_t batch, std::int32_t width,
                                              std::int32_t logit_columns) const {
    auto* base              = static_cast<std::byte*>(io_device_.p);
    const std::int32_t cols = batch * width;
    execution::ForwardBatch fb;
    fb.ids        = Tensor(base + plan_.io.ids, DType::I32, {cols});
    fb.positions  = Tensor(base + plan_.io.positions, DType::I32, {cols});
    fb.table_rows = Tensor(base + plan_.io.rows, DType::I32, {batch});
    if (logit_columns > 0) {
        fb.logit_columns = Tensor(base + plan_.io.columns, DType::I32, {logit_columns});
    }
    fb.batch = batch;
    fb.width = width;
    if (engram_) {
        auto* ebase = static_cast<std::byte*>(engram_device_.p);
        for (std::uint32_t e = 0; e < plan_.engram_layers; ++e) {
            fb.engram_raw[e] = Tensor(ebase + e * plan_.engram_layer_stride, DType::U8,
                                      {static_cast<std::int32_t>(plan_.engram_col_bytes), cols});
        }
    }
    return fb;
}

void ProgramImpl::forward_call(std::int32_t batch, std::int32_t width, std::int32_t logit_columns,
                               bool verify) {
    set_expert_route();
    execution::ForwardBatch fb = io_batch(batch, width, logit_columns);
    std::optional<execution::ForwardVerifyRecords> vr;
    if (verify) {
        vr         = verify_records(batch * width);
        fb.verify  = &*vr;
        fb.feature_out = feature_columns(batch * width);
        fb.feature_offset = 0;
    } else if (width > 1 && batch == 1) {
        const auto* pos = reinterpret_cast<const std::int32_t*>(host_io() + plan_.io.positions);
        fb.max_position = pos[width - 1];
    }
    if (!verify && dspark_ && !scoring_) {
        if (width == 1) {
            fb.feature_out    = feature_columns(batch);
            fb.feature_offset = 0;
        } else if (batch == 1) {
            const std::int32_t m = std::min(width, dim(config_.dspark->window_size));
            fb.feature_out       = feature_columns(m);
            fb.feature_offset    = width - m;
        }
    }
    if (scoring_) { fb.hidden_out = score_hidden_slice(score_column_, batch * width); }
    if (head_saved_lane_ >= 0) {
        fb.head_hidden_out =
            Tensor(static_cast<std::byte*>(head_saved_.p) +
                       static_cast<std::size_t>(head_saved_lane_) * plan_.head_saved,
                   DType::BF16, {hidden_, 1});
        head_saved_lane_ = -1;
    }
    if (logit_columns > 0) {
        Tensor logits(logits_.p, DType::BF16, {vocab_, logit_columns});
        forward_->run(fb, &logits);
    } else {
        forward_->run(fb, nullptr);
    }
    if (!verify && dspark_ && !scoring_) {
        if (width == 1) {
            round_context(batch);
        } else if (batch == 1) {
            call_context(width);
        }
    }
}

bool ProgramImpl::stream_chunk(std::int32_t width, std::size_t reserve_bytes) {
    if (!expert_stream_ || width < kStreamMinColumns || residency_->frames() == 0) { return false; }
    if (!stream_lease_.valid()) {
        const std::int32_t* table = residency_->host_table();
        const std::uint32_t E     = c_.experts;
        const std::uint32_t L     = c_.num_hidden_layers;
        const std::uint64_t slot  = residency_->lend_pitch();
        const std::uint64_t tables_bytes =
            (static_cast<std::size_t>(L) * E * sizeof(std::int32_t) + 255U) / 256U * 256U;
        std::uint64_t max_absent_bytes = 0;
        for (std::uint32_t l = 0; l < L; ++l) {
            std::uint32_t absent = 0;
            for (std::uint32_t e = 0; e < E; ++e) {
                absent += table[static_cast<std::size_t>(l) * E + e] < 0 ? 1U : 0U;
            }
            max_absent_bytes =
                std::max(max_absent_bytes, static_cast<std::uint64_t>(absent) * expert_stream_->pitch(l));
        }
        if (max_absent_bytes < static_cast<std::uint64_t>(kStreamHalfMin) * slot) { return false; }
        // Lending the ring and walk area evicts the pool's lowest (score, key) experts, which can
        // concentrate on a few cold layers (e.g. score-0 ties at startup) and drive those layers to
        // E absent experts. Size each ring half to E experts when the pool has room so every layer
        // stays complete in ExpertStream and never falls back to per-chunk SM staging.
        std::uint64_t half_bytes = max_absent_bytes;
        for (std::uint32_t l = 0; l < L; ++l) {
            if (expert_stream_->pitch(l) == slot) {
                half_bytes = std::max(half_bytes, static_cast<std::uint64_t>(E) * slot);
            }
        }
        const std::uint64_t aligned_half = (half_bytes + 255ULL) & ~std::uint64_t{255};
        const std::uint64_t lendable     = residency_->lendable_bytes();
        const std::uint64_t cap_bytes    = lendable > reserve_bytes ? lendable - reserve_bytes : 0;
        const std::uint64_t want_bytes   = std::min<std::uint64_t>(
            cap_bytes, ((2ULL * aligned_half + tables_bytes + slot - 1U) / slot) * slot);
        if (want_bytes <= tables_bytes ||
            (want_bytes - tables_bytes) / (2ULL * slot) < kStreamHalfMin ||
            expert_stream_->slots_in(want_bytes) < 2U) {
            return false;
        }
        const cudaStream_t writers[] = {expert_stream_->stream()};
        stream_lease_                = residency_->lend(want_bytes, device_.stream, writers);
        stream_ring_bytes_           = stream_lease_.memory.bytes;
        stream_at_lease_             = expert_stream_->stats();
    }
    return true;
}

void ProgramImpl::return_stream_lease() {
    if (!stream_lease_.valid()) { return; }
    const auto frames = stream_lease_.count;
    residency_->give_back(stream_lease_, device_.stream);
    stream_lease_       = {};
    stream_ring_bytes_  = 0;
    const auto& now     = expert_stream_->stats();
    const auto streamed = now.streamed - stream_at_lease_.streamed;
    const auto copies   = now.copies - stream_at_lease_.copies;
    char line[256];
    std::snprintf(
        line, sizeof(line),
        "prefill expert stream: %llu experts (%.2f GiB) in %llu copies through %u lent frames",
        static_cast<unsigned long long>(streamed),
        static_cast<double>(now.bytes - stream_at_lease_.bytes) / (1ULL << 30),
        static_cast<unsigned long long>(copies), frames);
    diagnostic(line, DiagnosticLevel::Debug);
}

bool ProgramImpl::prefilling_besides(std::uint32_t index) const noexcept {
    for (std::uint32_t other = 0; other < options_.max_concurrency; ++other) {
        if (other != index && lanes_[other].phase == Phase::Prefill) { return true; }
    }
    return false;
}

void ProgramImpl::replay(DecodeGraph& graph, const std::function<void()>& body) {
    const cudaStream_t s = device_.stream;
    if (graph.executable.ready() && graph.resident != expert_route()) {
        graph.executable.reset();
        graph.definition.reset();
    }
    if (graph.executable.ready()) {
        graph.executable.launch(s);
    } else if (!graph.warmed || !options_.decode_graphs) {
        body();
        graph.warmed = true;
    } else {
        graph.resident = expert_route();
        graph.definition.capture(s, body);
        graph.executable.instantiate(graph.definition);
        graph.executable.launch(s);
    }
}

void ProgramImpl::run(std::int32_t batch, std::int32_t width, std::int32_t logit_columns,
                      bool decode_round) {
    const cudaStream_t s = device_.stream;
    CUDA_CHECK(
        cudaMemcpyAsync(io_device_.p, io_host_.data(), plan_.io.bytes, cudaMemcpyHostToDevice, s));
    upload_engram(batch * width);
    before_call(decode_round);
    const bool streamed = !decode_round && !walk_.active && stream_chunk(width);
    if (streamed) { expert_stream_->begin(ring_span(), residency_->host_table(), s); }
    try {
        if (decode_round) {
            replay(graphs_[static_cast<std::size_t>(batch - 1)],
                   [&] { forward_call(batch, 1, batch); });
        } else {
            forward_call(batch, width, logit_columns);
        }
    } catch (...) {
        if (streamed) { expert_stream_->end(); }
        throw;
    }
    if (streamed) { expert_stream_->end(); }
    enqueue_routes(batch * width);
}

void ProgramImpl::sample(std::span<const std::uint32_t> lanes,
                         std::span<const std::int32_t> positions) {
    const cudaStream_t s = device_.stream;
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    Tensor logits(logits_.p, DType::BF16, {vocab_, batch});
    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    auto* logical = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.positions);
    for (std::int32_t b = 0; b < batch; ++b) {
        configs[b]      = lanes_[lanes[b]].sampling;
        configs[b].mask = grammar_mask(static_cast<std::size_t>(b));
        common::apply_reasoning_ban(grammar_, static_cast<std::size_t>(b), configs[b]);
        logical[b] = positions[b];
    }
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * batch, s);
    upload_pinned(sample_pos_.p, logical, 4ULL * static_cast<std::size_t>(batch), s);
    const bool constrained = stage_constraints(lanes);
    if (constrained) { constrain(logits); }
    Tensor out(sampled_.p, DType::I32, {batch});
    const Tensor logical_positions(sample_pos_.p, DType::I32, {batch});
    {
        auto scope = work_->scope();
        ops::sample(logits, out, token_domain_,
                    static_cast<const ops::SamplingConfig*>(configs_.p), logical_positions,
                    ops::kSamplePurposeDecode, *work_, s);
    }
    CUDA_CHECK(cudaMemcpyAsync(host_sampled_.data(), sampled_.p,
                               4ULL * static_cast<std::size_t>(batch), cudaMemcpyDeviceToHost, s));
    device_.synchronize();
    check_device_error();
    const auto* tokens = static_cast<const std::int32_t*>(host_sampled_.data());
    for (std::int32_t b = 0; b < batch; ++b) {
        pending_tokens_[static_cast<std::size_t>(b)] = tokens[b];
    }
    if (constrained) {
        for (std::int32_t b = 0; b < batch; ++b) {
            take_constraint_draws(lanes_[lanes[b]], static_cast<std::size_t>(b),
                                  pending_tokens_[static_cast<std::size_t>(b)]);
        }
    }
}

void ProgramImpl::note_prompt_routes(Lane& lane, std::int32_t width) {
    if (width <= 0) { return; }
    const std::uint32_t L = c_.num_hidden_layers, E = c_.experts, K = c_.top_k;
    if (lane.prompt_uses.size() != static_cast<std::size_t>(L) * E) {
        lane.prompt_uses.assign(static_cast<std::size_t>(L) * E, 0);
        lane.prompt_counted = 0;
    }
    const std::int32_t* routes = residency_->route_host();
    const std::size_t stride   = residency_->route_stride();
    for (std::uint32_t l = 0; l < L; ++l) {
        const std::int32_t* ids = routes + static_cast<std::size_t>(l) * stride;
        std::uint32_t* uses     = lane.prompt_uses.data() + static_cast<std::size_t>(l) * E;
        for (std::size_t i = 0; i < static_cast<std::size_t>(width) * K; ++i) {
            const std::int32_t expert = ids[i];
            if (expert >= 0 && static_cast<std::uint32_t>(expert) < E) { ++uses[expert]; }
        }
    }
    lane.prompt_counted += static_cast<std::uint32_t>(width);
}

void ProgramImpl::seed_prompt_experts(Lane& lane) {
    if (lane.prompt_counted == 0) { return; }
    residency_->seed_prompt(lane.prompt_uses, kPromptSeedCredit / lane.prompt_counted);
    std::fill(lane.prompt_uses.begin(), lane.prompt_uses.end(), 0U);
    lane.prompt_counted = 0;
}

void ProgramImpl::after_call(std::int32_t columns, std::size_t promotions,
                             offload::RouteTraceKind kind, std::int32_t rows, std::int32_t width,
                             std::uint32_t tokens, std::uint32_t position,
                             std::span<const std::uint8_t> live) {
    const std::size_t budget = walk_.active ? 0 : promotions;
    if (trace_) {
        trace_->append(
            {.kind     = kind,
             .rows     = static_cast<std::uint32_t>(rows),
             .width    = static_cast<std::uint32_t>(width),
             .tokens   = tokens,
             .budget   = static_cast<std::uint32_t>(std::min<std::size_t>(budget, 0xFFFFFFFFU)),
             .position = position,
             .frames   = residency_->frames()},
            std::span<const std::int32_t>(host_lanes_.data(), static_cast<std::size_t>(rows)), live,
            residency_->route_host(), residency_->route_stride());
    }
    residency_->after_round(device_.stream, columns, budget, live);
    if (!walk_.active) { (void)placement_->apply_placement(false); }
}

PrefillProgress ProgramImpl::advance_prefill(SequenceHandle sequence,
                                             runtime::TokenMaskProvider* masks) {
    const GrammarScope grammar(*this, masks);
    const auto start = Clock::now();
    const auto index = lane_of(sequence);
    Lane& lane       = lanes_[index];
    if (lane.phase != Phase::Prefill) {
        throw std::logic_error("DeepSeek-V4.1: prefill on a lane that is not prefilling");
    }
    if (walk_.active) {
        if (walk_.lane != index) {
            throw std::logic_error("DeepSeek-V4.1: another lane's prefill holds the layer walk");
        }
        return walk_step(lane, index, start);
    }
    // Zero-token prompt-end resume: regenerate the first token from the restored collapsed hidden.
    if (lane.prefix.head_resume) {
        lane.prefix.head_resume   = false;
        const auto restore_events = prefix_restore_wait(lane);
        if (!restore_events.empty()) {
            CUDA_CHECK(cudaStreamWaitEvent(device_.stream, restore_events.back(), 0));
        }
        Tensor logits(logits_.p, DType::BF16, {vocab_, 1});
        const Tensor hidden(static_cast<std::byte*>(head_saved_.p) +
                                static_cast<std::size_t>(index) * plan_.head_saved,
                            DType::BF16, {hidden_, 1});
        forward_->head_logits(hidden, logits);
        const std::uint32_t lanes[]    = {index};
        const std::int32_t positions[] = {static_cast<std::int32_t>(lane.state_tokens - 1U)};
        PrefillProgress out;
        out.summary                 = lane.begin;
        out.processed_prompt_tokens = 0;
        out.complete                = true;
        if (!lane.readout.empty()) { out.readout = read_prompt_frontier(lane); }
        sample(lanes, positions);
        const SequenceHandle rows[] = {handle(index)};
        out.timing.submit_host_ns   = elapsed_ns(start);
        lane.prefill_ns += out.timing.submit_host_ns;
        pending_transaction_ = ++next_transaction_;
        out.pending.emplace(ContractAccess::make_pending(
            this, pending_transaction_, rows, {pending_tokens_.data(), 1}, out.timing));
        mark_row_failures(*out.pending);
        return out;
    }
    if (lane.next_call >= lane.calls.size() || lane.calls[lane.next_call] <= lane.state_tokens) {
        throw std::logic_error("DeepSeek-V4.1: the lane's prefill plan does not continue its state");
    }
    if (const std::size_t end = walk_span_end(lane, index); end > lane.next_call) {
        walk_begin(lane, index, end);
        return walk_step(lane, index, start);
    }
    split_beside_decode(lane, index);
    const auto begin = static_cast<std::int32_t>(lane.state_tokens);
    const auto width = static_cast<std::int32_t>(lane.calls[lane.next_call++] - lane.state_tokens);
    const bool last  = lane.state_tokens + static_cast<std::uint32_t>(width) == lane.prefill_end;
    const std::size_t promotions =
        width <= kServedCallColumns ? decode_budget(static_cast<std::uint32_t>(width)) : 0;

    const auto restore_events = prefix_restore_wait(lane);
    if (!restore_events.empty()) {
        CUDA_CHECK(cudaStreamWaitEvent(device_.stream, restore_events.back(), 0));
    }
    const auto capture_events = prefix_capture_wait(lane);
    if (!capture_events.empty()) {
        CUDA_CHECK(cudaStreamWaitEvent(device_.stream, capture_events.back(), 0));
    }
    stage_sequence(index, begin, width);
    score_column_ = begin;
    if (last && !lane.replay && plan_.head_saved != 0) {
        head_saved_lane_ = static_cast<std::int32_t>(index);
    }
    run(1, width, (!lane.replay && last) ? 1 : 0, false);
    if (last && !prefilling_besides(index)) { return_stream_lease(); }
    lane.state_tokens += static_cast<std::uint32_t>(width);
    if (!lane.replay) { prefix_after_prefill_call(lane, index, last); }
    return after_prefill(lane, index, begin, width, static_cast<std::uint32_t>(width), last,
                         promotions, start);
}

PrefillProgress ProgramImpl::after_prefill(Lane& lane, std::uint32_t index, std::int32_t begin,
                                           std::int32_t width, std::uint32_t tokens, bool last,
                                           std::size_t promotions, Clock::time_point start) {
    PrefillProgress out;
    out.summary                 = lane.begin;
    out.processed_prompt_tokens = tokens;
    out.complete                = last;
    if (last && lane.replay) {
        device_.synchronize();
        check_device_error();
        note_prompt_routes(lane, width);
        host_lanes_[0] = static_cast<std::int32_t>(index);
        after_call(width, promotions, offload::RouteTraceKind::PrefillChunk, 1, width, tokens,
                   static_cast<std::uint32_t>(begin));
        seed_prompt_experts(lane);
        lane.replay = false;
        lane.phase  = Phase::Decode;
        out.timing.submit_host_ns = elapsed_ns(start);
        lane.prefill_ns += out.timing.submit_host_ns;
        return out;
    }
    if (last) {
        const std::uint32_t lanes[]    = {index};
        const std::int32_t positions[] = {begin + width - 1};
        if (!lane.readout.empty()) { out.readout = read_prompt_frontier(lane); }
        sample(lanes, positions);
        note_prompt_routes(lane, width);
        host_lanes_[0] = static_cast<std::int32_t>(index);
        after_call(width, promotions, offload::RouteTraceKind::PrefillChunk, 1, width, tokens,
                   static_cast<std::uint32_t>(begin));
        seed_prompt_experts(lane);
        const SequenceHandle rows[] = {handle(index)};
        out.timing.submit_host_ns   = elapsed_ns(start);
        lane.prefill_ns += out.timing.submit_host_ns;
        pending_transaction_ = ++next_transaction_;
        out.pending.emplace(ContractAccess::make_pending(
            this, pending_transaction_, rows, {pending_tokens_.data(), 1}, out.timing));
        mark_row_failures(*out.pending);
    } else {
        device_.synchronize();
        check_device_error();
        note_prompt_routes(lane, width);
        host_lanes_[0] = static_cast<std::int32_t>(index);
        after_call(width, promotions, offload::RouteTraceKind::PrefillChunk, 1, width, tokens,
                   static_cast<std::uint32_t>(begin));
        out.timing.submit_host_ns = elapsed_ns(start);
        lane.prefill_ns += out.timing.submit_host_ns;
    }
    return out;
}

PendingBatch ProgramImpl::decode(std::span<const SequenceHandle> sequences,
                                 std::span<const runtime::RoundBudget> budgets,
                                 runtime::TokenMaskProvider* masks) {
    const GrammarScope grammar(*this, masks);
    const auto start = Clock::now();
    const auto batch = static_cast<std::int32_t>(sequences.size());
    if (batch <= 0 || batch > static_cast<std::int32_t>(options_.max_concurrency)) {
        throw std::logic_error("DeepSeek-V4.1: decode batch is empty or too large");
    }
    if (pending_transaction_ != 0) {
        throw std::logic_error("DeepSeek-V4.1: a round awaits its commit");
    }
    std::array<std::uint32_t, kMaximumConcurrency> lanes{};
    std::array<std::int32_t, kMaximumConcurrency> positions{};
    for (std::int32_t b = 0; b < batch; ++b) {
        lanes[static_cast<std::size_t>(b)] = lane_of(sequences[static_cast<std::size_t>(b)]);
        const Lane& lane                   = lanes_[lanes[static_cast<std::size_t>(b)]];
        if (lane.phase != Phase::Decode || lane.history.size() != lane.state_tokens + 1ULL) {
            throw std::logic_error("DeepSeek-V4.1: decode row is not at a committed frontier");
        }
        if (lane.state_tokens >= lane.extent) {
            throw std::logic_error("DeepSeek-V4.1: decode past the request's extent");
        }
        const std::uint32_t needed_pages =
            (lane.state_tokens + 1U + kPagedKVPageSize - 1U) / kPagedKVPageSize;
        const std::uint32_t have_pages =
            lane.prefix.page_base + static_cast<std::uint32_t>(lane.pages.size());
        if (needed_pages > have_pages) {
            throw std::logic_error("DeepSeek-V4.1: decode past reserved KV pages");
        }
        positions[static_cast<std::size_t>(b)] = static_cast<std::int32_t>(lane.state_tokens);
    }
    const std::span<const std::uint32_t> round_lanes(lanes.data(), static_cast<std::size_t>(batch));
    const std::span<const std::int32_t> round_positions(positions.data(),
                                                        static_cast<std::size_t>(batch));
    auto step_start    = start;
    bool observe_plain = false;
    if (dspark_) {
        const std::int32_t cap = max_spec_drafts(batch, plan_.draft);
        std::int32_t room      = cap;
        bool plain             = cap == 0 || budgets.size() != sequences.size() ||
                     (batch > 1 && !options_.auto_draft_length);
        for (std::int32_t b = 0; b < batch && !plain; ++b) {
            const Lane& lane = lanes_[lanes[static_cast<std::size_t>(b)]];
            plain            = lane.constraint != nullptr;
            room = std::min(room, draft_room(lane, budgets[static_cast<std::size_t>(b)]));
        }
        bool skip_propose = false;
        if (!plain && room > 0 && batch > 1) {
            const auto bidx       = static_cast<std::size_t>(batch);
            const std::uint64_t r = ++batch_policy_rounds_[bidx];
            const bool need_plain_seed =
                round_cost_[bidx].plain_n < common::RoundCostModel::kMinPlain && (r % 8 == 1);
            skip_propose = need_plain_seed ||
                           (batch_skip_propose_[bidx] && (r % kBatchProbeInterval != 0));
        }
        if (!plain && room > 0 && !skip_propose) {
            const bool prop_steady =
                !options_.decode_graphs ||
                propose_graphs_[static_cast<std::size_t>(batch - 1)].executable.ready();
            propose(round_lanes);
            step_start = Clock::now();
            if (prop_steady) {
                round_cost_[static_cast<std::size_t>(batch)].observe_proposal(
                    std::chrono::duration<double>(step_start - start).count());
            }
            const std::int32_t k = verify_length(round_lanes, room);
            if (k > 0) {
                return speculate(sequences, round_lanes, round_positions, k + 1, start, step_start);
            }
        }
        observe_plain = cap > 0 && !plain;
        for (std::int32_t b = 0; b < batch; ++b) {
            ++lanes_[lanes[static_cast<std::size_t>(b)]].speculative.fallback_steps;
        }
    }
    const bool plain_steady =
        !options_.decode_graphs || graphs_[static_cast<std::size_t>(batch - 1)].executable.ready();
    stage_decode(round_lanes, round_positions);
    run(batch, 1, batch, true);
    for (std::int32_t b = 0; b < batch; ++b) { ++lanes_[lanes[static_cast<std::size_t>(b)]].state_tokens; }
    sample(round_lanes, round_positions);
    for (std::int32_t b = 0; b < batch; ++b) {
        host_lanes_[static_cast<std::size_t>(b)] =
            static_cast<std::int32_t>(lanes[static_cast<std::size_t>(b)]);
    }
    after_call(batch, decode_budget(1), offload::RouteTraceKind::Decode, batch, 1, 1);
    const auto done = Clock::now();
    if (observe_plain && plain_steady) {
        round_cost_[static_cast<std::size_t>(batch)].observe_step(
            0, std::chrono::duration<double>(done - step_start).count());
    }
    runtime::ExecutionTiming timing;
    timing.submit_host_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(done - start).count());
    for (std::int32_t b = 0; b < batch; ++b) {
        Lane& lane = lanes_[lanes[static_cast<std::size_t>(b)]];
        lane.decode_ns += timing.submit_host_ns;
        lane.decode_share_ns += timing.submit_host_ns / static_cast<std::uint64_t>(batch);
    }
    pending_transaction_ = ++next_transaction_;
    auto pending         = ContractAccess::make_pending(
        this, pending_transaction_, sequences,
        {pending_tokens_.data(), static_cast<std::size_t>(batch)}, timing);
    mark_row_failures(pending);
    return pending;
}

runtime::ExecutionTiming ProgramImpl::append_forced(std::span<const SequenceHandle> sequences,
                                                    std::span<const TokenId> tokens,
                                                    std::uint32_t stride) {
    const auto start = Clock::now();
    if (stride == 0 || tokens.size() != static_cast<std::size_t>(stride) * sequences.size()) {
        throw std::invalid_argument("DeepSeek-V4.1: forced tokens do not match their rows");
    }
    for (std::size_t row = 0; row < sequences.size(); ++row) {
        const auto index = lane_of(sequences[row]);
        Lane& lane       = lanes_[index];
        if (lane.phase != Phase::Decode || lane.history.size() != lane.state_tokens + 1ULL) {
            throw std::logic_error(
                "DeepSeek-V4.1: forced tokens on a lane that is not at a committed frontier");
        }
        if (lane.state_tokens + stride > lane.extent) {
            throw std::logic_error("DeepSeek-V4.1: forced tokens run past the request's extent");
        }
        const std::uint32_t needed_pages =
            (lane.state_tokens + stride + kPagedKVPageSize - 1U) / kPagedKVPageSize;
        const std::uint32_t have_pages =
            lane.prefix.page_base + static_cast<std::uint32_t>(lane.pages.size());
        if (needed_pages > have_pages) {
            throw std::logic_error("DeepSeek-V4.1: forced tokens run past reserved KV pages");
        }
        const auto forced = tokens.subspan(row * stride, stride);
        lane.history.insert(lane.history.end(), forced.begin(), forced.end());
        const auto begin = static_cast<std::int32_t>(lane.state_tokens);
        stage_sequence(index, begin, static_cast<std::int32_t>(stride));
        run(1, static_cast<std::int32_t>(stride), 0, false);
        if (stream_lease_.valid() && !prefilling_besides(index)) { return_stream_lease(); }
        device_.synchronize();
        check_device_error();
        host_lanes_[0] = static_cast<std::int32_t>(index);
        after_call(static_cast<std::int32_t>(stride), decode_budget(stride),
                   offload::RouteTraceKind::ForcedTokens, 1, static_cast<std::int32_t>(stride),
                   stride, static_cast<std::uint32_t>(begin));
        lane.state_tokens += stride;
    }
    runtime::ExecutionTiming timing;
    timing.submit_host_ns = elapsed_ns(start);
    return timing;
}

CommitResult ProgramImpl::commit(PendingBatch&& pending,
                                 std::span<const runtime::CommitDecision> decisions) {
    if (ContractAccess::owner(pending) != this ||
        ContractAccess::transaction(pending) != pending_transaction_ || pending_transaction_ == 0) {
        throw std::logic_error("DeepSeek-V4.1: commit of a foreign or stale pending batch");
    }
    const auto rows = ContractAccess::rows(pending);
    if (decisions.size() != rows.size()) {
        throw std::logic_error("DeepSeek-V4.1: commit decisions are not row aligned");
    }
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto& d = decisions[row];
        if ((d.cancelled && d.failed) ||
            (!d.cancelled &&
             d.failed != (pending.row_failure(row) != runtime::PendingRowFailure::None)) ||
            (d.failed && (d.accepted_tokens != 0 || !d.terminal))) {
            throw std::logic_error("DeepSeek-V4.1: a commit decision is invalid");
        }
    }
    if (round_width_ > 1) { return commit_verified(std::move(pending), decisions); }
    CommitResult out;
    out.row_count = rows.size();
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto index                    = ContractAccess::lane(rows[row]);
        Lane& lane                          = lanes_[index];
        const auto& d                       = decisions[row];
        out.rows[row].speculative_counters  = speculative_counters(lane.speculative);
        if (d.cancelled || d.failed) {
            lane.constraint_round.clear();
            out.rows[row].speculative = lane.speculative;
            out.rows[row].timings     = timings(lane);
            out.rows[row].disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                                 : runtime::CommitDisposition::CancelledReleased;
            continue;
        }
        if (d.accepted_tokens != 1) {
            throw std::logic_error("DeepSeek-V4.1: a row commits exactly one token");
        }
        commit_constraint_draws(lane);
        lane.history.push_back(pending_tokens_[row]);
        if (lane.phase == Phase::Prefill) { lane.phase = Phase::Decode; }
        out.rows[row].speculative = lane.speculative;
        out.rows[row].timings     = timings(lane);
        if (d.terminal) {
            lane.phase                = Phase::Finishable;
            out.rows[row].disposition = runtime::CommitDisposition::Finishable;
        } else {
            out.rows[row].disposition = runtime::CommitDisposition::Active;
        }
    }
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (decisions[row].cancelled || decisions[row].failed) {
            release(ContractAccess::lane(rows[row]));
        }
    }
    ContractAccess::consume(pending);
    pending_transaction_ = 0;
    return out;
}

DiscardResult ProgramImpl::discard(PendingBatch&& pending) noexcept {
    DiscardResult out;
    if (ContractAccess::owner(pending) != this ||
        ContractAccess::transaction(pending) != pending_transaction_) {
        return out;
    }
    const auto rows = ContractAccess::rows(pending);
    for (const auto& row : rows) {
        const auto index = ContractAccess::lane(row);
        if (index < options_.max_concurrency && lanes_[index].phase != Phase::Free) {
            release(index);
        }
    }
    out.status    = runtime::ConsumeStatus::Consumed;
    out.row_count = rows.size();
    ContractAccess::consume(pending);
    pending_transaction_ = 0;
    round_width_         = 1;
    return out;
}

FinishResult ProgramImpl::finish(SequenceHandle sequence) noexcept {
    FinishResult out;
    try {
        const auto index = lane_of(sequence);
        if (lanes_[index].phase != Phase::Finishable) {
            diagnostic("DeepSeek-V4.1: finish of a lane that is not finishable",
                       DiagnosticLevel::Error);
            return out;
        }
        out.timings           = timings(lanes_[index]);
        out.speculative       = lanes_[index].speculative;
        out.constrained_draws = std::move(lanes_[index].constraint_trace);
        out.expert_cache      = expert_cache_stats(lanes_[index]);
        prefix_finish(lanes_[index], index);
        release(index);
        if (placement_->placement_drifted()) { placement_->wake_maintenance(); }
        out.status = runtime::ConsumeStatus::Consumed;
    } catch (const std::exception& error) {
        diagnostic(std::string("DeepSeek-V4.1: finish failed: ") + error.what(),
                   DiagnosticLevel::Error);
    } catch (...) {
        diagnostic("DeepSeek-V4.1: finish failed", DiagnosticLevel::Error);
    }
    return out;
}

AbortResult ProgramImpl::abort(SequenceHandle sequence) noexcept {
    AbortResult out;
    try {
        const auto index = lane_of(sequence);
        out.timings      = timings(lanes_[index]);
        out.speculative  = lanes_[index].speculative;
        prefix_finish(lanes_[index], index);
        release(index);
        if (placement_->placement_drifted()) { placement_->wake_maintenance(); }
        out.status = runtime::ConsumeStatus::Consumed;
    } catch (...) {}
    return out;
}

bool ProgramImpl::recover_after_failure() noexcept {
    try {
        release_all();
        return true;
    } catch (...) {
        return false;
    }
}

void ProgramImpl::release_all() noexcept {
    for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
        if (lanes_[i].phase != Phase::Free) { release(i); }
    }
    transaction_lane_.reset();
    pause_.reset();
    replaying_           = false;
    pending_transaction_ = 0;
    round_width_         = 1;
    try {
        device_.synchronize();
    } catch (...) {}
}

PhysicalUsageSnapshot ProgramImpl::usage() const noexcept {
    PhysicalUsageSnapshot out;
    for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
        if (lanes_[i].phase != Phase::Free) { ++out.occupied.state_slots; }
    }
    out.capacity.state_slots   = options_.max_concurrency;
    out.occupied.main_kv_pages = pool_->allocated_pages();
    out.capacity.main_kv_pages = pool_->capacity_pages();
    return out;
}

MemorySummary ProgramImpl::memory() const noexcept {
    MemorySummary out;
    out.device                       = device_.device;
    out.max_context                  = options_.max_context;
    out.kv_capacity                  = plan_.kv_pages * static_cast<std::uint32_t>(kPagedKVPageSize);
    out.kv_capacity_page_groups      = plan_.kv_pages;
    out.kv_capacity_max_page_groups  = plan_.kv_pages;
    out.kv_cache                     = KvCacheStorage::Int8Group64;
    out.kv_payload_bytes             = kv_backing_.bytes;
    out.workspace_logical_peak_bytes = plan_.work;
    return out;
}

} // namespace infernix::models::deepseek_v41::detail
