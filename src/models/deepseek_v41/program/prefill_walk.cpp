// Layer-major prefill walk for DeepSeek-V4.1: runs a span of consecutive streamed prefill chunks
// layer-by-layer so each layer's non-resident EXL3 experts cross PCIe once per span instead of
// once per chunk, while preserving chunk-grid exactness, in-place prefix taps, and 1-chunk walk
// yielding beside active decode lanes.

#include "models/deepseek_v41/program/program_impl.h"

#include "models/common/prefix/program_helpers.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace infernix::models::deepseek_v41::detail {
namespace {

constexpr std::size_t kWalkAlign = 256;
constexpr std::size_t kMetaWords = 4; // {table_row, logit_column, pad, pad}

std::size_t walk_align(std::size_t bytes) noexcept {
    return (bytes + kWalkAlign - 1U) / kWalkAlign * kWalkAlign;
}

} // namespace

bool ProgramImpl::tap_due(const Lane& lane, std::uint32_t B,
                          std::size_t next_call) const noexcept {
    if (!prefix_ || !lane.prefix.reuse) { return false; }
    const bool final_next = next_call + 1U == lane.calls.size();
    return std::any_of(lane.prefix.taps.begin(), lane.prefix.taps.end(),
                       [&](const runtime::prefix_cache::PlannedTap& tap) {
                           return tap.position <= B ||
                                  (final_next &&
                                   tap.placement == runtime::prefix_cache::TapPlacement::Flexible);
                       });
}

ProgramImpl::LayerWalk ProgramImpl::walk_layout(const Lane& lane, std::size_t end) const {
    LayerWalk w;
    w.first_call       = lane.next_call;
    w.end_call         = end;
    std::int32_t begin = static_cast<std::int32_t>(lane.state_tokens);
    const std::int32_t cand_ratio =
        c_.has_candidate_source
            ? static_cast<std::int32_t>(c_.compress_ratios[c_.candidate_source_layer])
            : 1;
    std::size_t cand_total    = 0;
    std::size_t feature_total = 0;
    for (std::size_t c = lane.next_call; c < end; ++c) {
        const auto width = static_cast<std::int32_t>(lane.calls[c]) - begin;
        w.begins.push_back(begin);
        w.widths.push_back(width);
        w.offsets.push_back(w.columns);
        if (c_.has_candidate_source) {
            const std::int32_t ctx_limit =
                std::min(static_cast<std::int32_t>(options_.max_context), begin + width);
            const std::int32_t sw =
                (execution::Forward::score_width_for(ctx_limit, cand_ratio) + 7) / 8;
            w.cand_widths.push_back(sw);
            w.cand_offsets.push_back(cand_total);
            cand_total += walk_align(static_cast<std::size_t>(sw) * static_cast<std::size_t>(width));
        }
        if (dspark_) {
            const std::int32_t m = std::min(width, dim(config_.dspark->window_size));
            w.feature_counts.push_back(m);
            w.feature_offsets.push_back(feature_total);
            feature_total += walk_align(2U * static_cast<std::size_t>(config_.dspark->feature_width()) *
                                        static_cast<std::size_t>(m));
        }
        begin += width;
        w.columns += width;
    }
    const std::size_t n = w.widths.size(), N = static_cast<std::size_t>(w.columns);
    const std::size_t H = c_.hidden_size, S = c_.hc_streams;
    std::size_t at  = 0;
    const auto take = [&](std::size_t bytes) {
        const std::size_t offset = at;
        at += walk_align(bytes);
        return offset;
    };
    w.residual     = take(2U * S * H * N);
    w.prev_pre     = take(4U * S * N);
    w.topk_indices = take(4U * static_cast<std::size_t>(c_.index_topk) * N);
    w.topk_counts  = take(4U * N);
    w.cand_mask    = cand_total > 0 ? take(cand_total) : at;
    w.features     = feature_total > 0 ? take(feature_total) : at;
    w.ids          = take(4U * N);
    w.positions    = take(4U * N);
    w.meta         = take(4U * kMetaWords * n);
    w.bytes        = at;
    return w;
}

std::size_t ProgramImpl::walk_span_end(Lane& lane, std::uint32_t index) {
    const std::size_t first = lane.next_call;
    if (!options_.prefill_walk || !expert_stream_ || residency_->frames() == 0 || walk_.active ||
        scoring_) {
        return first;
    }
    std::size_t end    = first;
    std::uint32_t from = lane.state_tokens, total = 0;
    while (end < lane.calls.size()) {
        const std::uint32_t width = lane.calls[end] - from;
        if (width < static_cast<std::uint32_t>(kStreamMinColumns) ||
            total + width > kWalkMaxTokens) {
            break;
        }
        total += width;
        from = lane.calls[end];
        ++end;
        if (end < lane.calls.size() && from % runtime::prefix_cache::kBlockTokens != 0 &&
            tap_due(lane, from, end)) {
            break;
        }
    }
    bool decoding = false;
    for (std::uint32_t other = 0; other < options_.max_concurrency; ++other) {
        decoding = decoding || (other != index && lanes_[other].phase == Phase::Decode);
    }
    const bool single_beside_decode =
        decoding && beside_decode_chunk_ > 0 && end - first == 1 &&
        lane.calls[first] - lane.state_tokens > beside_decode_chunk_;
    const std::size_t min_chunks = single_beside_decode ? 1U : 2U;
    if (end - first < min_chunks) { return first; }
    const std::size_t min_walk_reserve =
        walk_layout(lane, first + min_chunks).bytes + residency_->lend_pitch();
    if (!stream_chunk(static_cast<std::int32_t>(lane.calls[first] - lane.state_tokens),
                      min_walk_reserve)) {
        return first;
    }
    while (end - first >= min_chunks && !residency_->can_lend(walk_layout(lane, end).bytes)) {
        --end;
    }
    return end - first >= min_chunks ? end : first;
}

void ProgramImpl::walk_begin(Lane& lane, std::uint32_t index, std::size_t end) {
    const cudaStream_t s = device_.stream;
    walk_                = walk_layout(lane, end);
    walk_lease_          = residency_->lend(walk_.bytes, s, {});
    if (!walk_lease_.valid() || walk_lease_.memory.bytes < walk_.bytes) {
        if (walk_lease_.valid()) { residency_->give_back(walk_lease_, s); }
        walk_lease_ = {};
        walk_       = LayerWalk{};
        throw std::runtime_error("DeepSeek-V4.1: the layer walk's area could not be lent");
    }
    walk_.lane   = index;
    walk_.active = true;
    try {
        walk_plan_taps(lane);
        walk_stage(lane, index);
    } catch (...) {
        walk_abandon();
        throw;
    }
    diagnostic("prefill layer walk: " + std::to_string(walk_.widths.size()) + " calls, " +
                   std::to_string(walk_.columns) + " tokens from position " +
                   std::to_string(walk_.begins[0]),
               DiagnosticLevel::Debug);
}

void ProgramImpl::walk_stage(Lane& lane, std::uint32_t index) {
    const cudaStream_t s = device_.stream;
    const std::size_t n  = walk_.widths.size();
    const std::size_t host_bytes = walk_.meta + 4U * kMetaWords * n - walk_.ids;
    if (walk_host_.size() < host_bytes) { walk_host_ = PinnedHostBuffer(host_bytes); }
    auto* base      = static_cast<std::byte*>(walk_host_.data());
    auto* ids       = reinterpret_cast<std::int32_t*>(base);
    auto* positions = reinterpret_cast<std::int32_t*>(base + (walk_.positions - walk_.ids));
    auto* meta      = reinterpret_cast<std::int32_t*>(base + (walk_.meta - walk_.ids));
    for (std::int32_t i = 0; i < walk_.columns; ++i) {
        const std::int32_t p = walk_.begins[0] + i;
        ids[i]               = lane.history[static_cast<std::size_t>(p)];
        positions[i]         = p;
    }
    for (std::size_t c = 0; c < n; ++c) {
        meta[kMetaWords * c + 0] = static_cast<std::int32_t>(index);
        meta[kMetaWords * c + 1] = walk_.widths[c] - 1;
        meta[kMetaWords * c + 2] = dspark_ ? walk_.feature_counts[c] : 0;
        meta[kMetaWords * c + 3] = 0;
    }
    CUDA_CHECK(cudaMemcpyAsync(walk_area() + walk_.ids, base, host_bytes, cudaMemcpyHostToDevice, s));

    // Ensure pinned host staging for the walk's Engram rows; walk_step reads each Engram layer
    // asynchronously on a background thread while preceding layers execute on GPU.
    if (engram_) {
        const std::size_t span_layer_bytes =
            static_cast<std::size_t>(walk_.columns) * plan_.engram_col_bytes;
        const std::size_t total_engram = plan_.engram_layers * span_layer_bytes;
        if (walk_engram_host_.size() < total_engram) {
            walk_engram_host_ = PinnedHostBuffer(total_engram);
        }
    }

    const auto restore_events = prefix_restore_wait(lane);
    if (!restore_events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(s, restore_events.back(), 0)); }
    const auto capture_events = prefix_capture_wait(lane);
    if (!capture_events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(s, capture_events.back(), 0)); }

    residency_->before_round(s, /*landing=*/false, /*walking=*/false, kStreamReadSlots);
    if (fetch_channel_ && tier_ && !tier_->round_open()) {
        throw std::logic_error("DeepSeek-V4.1: a layer walk began outside the tier's round");
    }
    expert_stream_->begin(ring_span(), residency_->host_table(), s, {.gated = false, .ssd = true});
    set_expert_route();
}

void ProgramImpl::walk_plan_taps(Lane& lane) {
    const std::size_t n = walk_.widths.size();
    walk_.taps.assign(n, {});
    if (!prefix_ || !lane.prefix.reuse) { return; }
    constexpr std::uint32_t kBlock = runtime::prefix_cache::kBlockTokens;
    std::uint32_t deepest          = lane.prefix.deepest;
    for (std::size_t c = 0; c + 1 < n; ++c) {
        const std::uint32_t B = lane.calls[walk_.first_call + c];
        bool boundary         = false;
        if (!prefix_take_taps(lane, B, walk_.first_call + c + 1, boundary) ||
            B < deepest + kBlock) {
            continue;
        }
        const auto staged = prefix_->open_staged_capture(
            walk_.lane, /*tail=*/false, prefix_->index().estimate_priority(deepest, B, false));
        if (!staged) { continue; }
        walk_.taps[c] = {.frontier = B,
                         .kind     = boundary ? runtime::prefix_cache::SnapshotKind::Boundary
                                              : runtime::prefix_cache::SnapshotKind::Tap,
                         .staged   = *staged};
        deepest       = B;
    }
}

void ProgramImpl::walk_commit_taps(Lane& lane) {
    for (LayerWalk::Tap& tap : walk_.taps) {
        if (tap.staged == 0) { continue; }
        const std::uint64_t staged = std::exchange(tap.staged, 0);
        prefix_publish(lane, tap.frontier);
        if (lane.prefix.path.size() < tap.frontier / runtime::prefix_cache::kBlockTokens) {
            prefix_->abandon_staged_capture(staged);
            continue;
        }
        common::prefix::TieredPrefixCache::Capture capture =
            prefix_capture_at(lane, tap.frontier, tap.kind, false);
        const std::uint64_t id = capture.id;
        prefix_->commit_staged_capture(staged, std::move(capture));
        prefix_captured(lane, id, tap.frontier);
    }
}

execution::ForwardBatch ProgramImpl::walk_batch(std::size_t c) const {
    std::byte* area      = walk_area();
    const std::int32_t w = walk_.widths[c];
    const auto offset    = static_cast<std::size_t>(walk_.offsets[c]);
    std::byte* meta      = area + walk_.meta + 4U * kMetaWords * c;
    execution::ForwardBatch fb;
    fb.ids           = Tensor(area + walk_.ids + 4U * offset, DType::I32, {w});
    fb.positions     = Tensor(area + walk_.positions + 4U * offset, DType::I32, {w});
    fb.table_rows    = Tensor(meta, DType::I32, {1});
    fb.logit_columns = Tensor(meta + 4, DType::I32, {1});
    fb.batch         = 1;
    fb.width         = w;
    fb.max_position  = static_cast<std::int32_t>(lanes_[walk_.lane].calls[walk_.first_call + c]) - 1;
    if (engram_) {
        auto* ebase = static_cast<std::byte*>(engram_device_.p);
        for (std::uint32_t e = 0; e < plan_.engram_layers; ++e) {
            fb.engram_raw[e] = Tensor(ebase + e * plan_.engram_layer_stride, DType::U8,
                                      {static_cast<std::int32_t>(plan_.engram_col_bytes), w});
        }
    }
    if (scoring_) { fb.hidden_out = score_hidden_slice(walk_.begins[c], w); }
    if (dspark_ && !scoring_) {
        const std::int32_t m = walk_.feature_counts[c];
        fb.feature_out       = Tensor(area + walk_.features + walk_.feature_offsets[c], DType::BF16,
                                      {dim(config_.dspark->feature_width()), m});
        fb.feature_offset    = w - m;
    }
    if (!lanes_[walk_.lane].replay && c + 1 == walk_.widths.size() &&
        walk_.end_call == lanes_[walk_.lane].calls.size() && plan_.head_saved != 0) {
        fb.head_hidden_out = Tensor(static_cast<std::byte*>(head_saved_.p) +
                                        static_cast<std::size_t>(walk_.lane) * plan_.head_saved,
                                    DType::BF16, {hidden_, 1});
    }
    return fb;
}

execution::Forward::CallColumns ProgramImpl::walk_columns(std::size_t c) const {
    std::byte* area      = walk_area();
    const std::int32_t w = walk_.widths[c];
    const auto offset    = static_cast<std::size_t>(walk_.offsets[c]);
    const std::size_t H = c_.hidden_size, S = c_.hc_streams;
    execution::Forward::CallColumns out{
        .residual     = Tensor(area + walk_.residual + 2U * S * H * offset, DType::BF16,
                               {dim(S * H), w}),
        .prev_pre     = Tensor(area + walk_.prev_pre + 4U * S * offset, DType::FP32, {dim(S), w}),
        .topk_indices = Tensor(area + walk_.topk_indices +
                                   4U * static_cast<std::size_t>(c_.index_topk) * offset,
                               DType::I32, {dim(c_.index_topk), w}),
        .topk_counts  = Tensor(area + walk_.topk_counts + 4U * offset, DType::I32, {w}),
    };
    if (c_.has_candidate_source) {
        out.candidate_mask = Tensor(area + walk_.cand_mask + walk_.cand_offsets[c], DType::U8,
                                    {walk_.cand_widths[c], w});
    }
    return out;
}

PrefillProgress ProgramImpl::walk_step(Lane& lane, std::uint32_t index, Clock::time_point start) {
    const cudaStream_t s  = device_.stream;
    const std::uint32_t L = c_.num_hidden_layers;
    const std::size_t n   = walk_.widths.size();
    if (walk_.steps > 0) {
        device_.synchronize();
        residency_->tier_step(s);
    }
    bool decoding = false;
    for (std::uint32_t other = 0; other < options_.max_concurrency; ++other) {
        decoding = decoding || (other != index && lanes_[other].phase == Phase::Decode);
    }
    const std::uint32_t per_step = common::prefix::walk_layers_per_step(
        L, static_cast<std::uint32_t>(walk_.columns), static_cast<std::uint32_t>(chunk_),
        beside_decode_chunk_, decoding);
    const std::uint32_t to = std::min(L, walk_.next_layer + per_step);
    const bool last        = walk_.end_call == lane.calls.size();

    // Overlap Engram O_DIRECT NVMe reads for this step's Engram layers behind preceding GPU layers,
    // signaling in ~2048-token slices so early chunks of an Engram layer launch without waiting for
    // the full span's NVMe reads.
    struct EngramSlice {
        std::uint32_t layer = 0;
        std::size_t first_chunk = 0;
        std::int32_t token_offset = 0;
        std::int32_t token_count  = 0;
    };
    constexpr std::int32_t kEngramSliceTokens = 2048;
    std::vector<EngramSlice> engram_slices;
    std::vector<std::int32_t> chunk_wait_slice; // [plan_.engram_layers * n], -1 if already ready
    std::vector<std::promise<void>> engram_promises;
    std::vector<std::future<void>> engram_futures;
    std::thread engram_thread;
    struct JoinGuard {
        std::thread& t;
        ~JoinGuard() {
            if (t.joinable()) { t.join(); }
        }
    } engram_guard{engram_thread};

    if (engram_) {
        chunk_wait_slice.assign(static_cast<std::size_t>(plan_.engram_layers) * n, -1);
        for (std::uint32_t e = 0; e < plan_.engram_layers; ++e) {
            const std::uint32_t layer_id = c_.engram_layer_ids[e];
            if (layer_id < walk_.next_layer || layer_id >= to) { continue; }
            std::size_t c0 = 0;
            while (c0 < n) {
                std::size_t c1         = c0;
                std::int32_t slice_tok = 0;
                while (c1 < n && (slice_tok == 0 || slice_tok < kEngramSliceTokens)) {
                    slice_tok += walk_.widths[c1++];
                }
                const auto slice_idx = static_cast<std::int32_t>(engram_slices.size());
                engram_slices.push_back({e, c0, walk_.offsets[c0], slice_tok});
                chunk_wait_slice[static_cast<std::size_t>(e) * n + c0] = slice_idx;
                c0                                                      = c1;
            }
        }
        if (!engram_slices.empty()) {
            engram_promises.resize(engram_slices.size());
            engram_futures.resize(engram_slices.size());
            for (std::size_t si = 0; si < engram_slices.size(); ++si) {
                engram_futures[si] = engram_promises[si].get_future();
            }
            const std::size_t span_layer_bytes =
                static_cast<std::size_t>(walk_.columns) * plan_.engram_col_bytes;
            const auto& meta_e       = parameters_.engram_meta;
            const std::size_t n_hash = meta_e.n_hash_cols;
            auto* dst_base           = static_cast<std::uint8_t*>(walk_engram_host_.data());
            engram_thread            = std::thread([this, &lane, &engram_slices, &engram_promises,
                                                    &meta_e, n_hash, span_layer_bytes, dst_base] {
                for (std::size_t si = 0; si < engram_slices.size(); ++si) {
                    const EngramSlice& sl = engram_slices[si];
                    try {
                        engram_ids_.resize(static_cast<std::size_t>(sl.token_count) * n_hash);
                        for (std::int32_t i = 0; i < sl.token_count; ++i) {
                            compute_engram_hashes_from_tokens(
                                meta_e, sl.layer, lane.history,
                                walk_.begins[0] + sl.token_offset + i,
                                engram_ids_.data() + static_cast<std::size_t>(i) * n_hash);
                        }
                        const std::size_t dst_off =
                            sl.layer * span_layer_bytes +
                            static_cast<std::size_t>(sl.token_offset) * plan_.engram_col_bytes;
                        const std::size_t dst_bytes =
                            static_cast<std::size_t>(sl.token_count) * plan_.engram_col_bytes;
                        engram_->read_raw_rows(sl.layer, engram_ids_,
                                               std::span<std::uint8_t>(dst_base + dst_off, dst_bytes));
                        engram_promises[si].set_value();
                    } catch (...) {
                        engram_promises[si].set_exception(std::current_exception());
                    }
                }
            });
        }
    }

    try {
        for (std::uint32_t l = walk_.next_layer; l < to; ++l) {
            const auto engram_idx = c_.engram_index(l);
            for (std::size_t c = 0; c < n; ++c) {
                if (engram_idx && engram_) {
                    const std::int32_t wait_si =
                        chunk_wait_slice[static_cast<std::size_t>(*engram_idx) * n + c];
                    if (wait_si >= 0) { engram_futures[static_cast<std::size_t>(wait_si)].get(); }
                }
                const execution::ForwardBatch fb        = walk_batch(c);
                execution::Forward::CallColumns columns = walk_columns(c);
                forward_->begin_call(fb);
                if (l == 0) { forward_->embed(fb, columns); }
                if (engram_idx && engram_) {
                    const std::size_t span_layer_bytes =
                        static_cast<std::size_t>(walk_.columns) * plan_.engram_col_bytes;
                    const auto* src = static_cast<const std::byte*>(walk_engram_host_.data()) +
                                      (*engram_idx) * span_layer_bytes +
                                      static_cast<std::size_t>(walk_.offsets[c]) *
                                          plan_.engram_col_bytes;
                    auto* dst = static_cast<std::byte*>(engram_device_.p) +
                                (*engram_idx) * plan_.engram_layer_stride;
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst, src, static_cast<std::size_t>(walk_.widths[c]) * plan_.engram_col_bytes,
                        cudaMemcpyHostToDevice, s));
                }
                if (c > 0 && walk_.taps[c - 1].staged != 0) {
                    CUDA_CHECK(cudaStreamWaitEvent(
                        s, prefix_->staged_events(walk_.taps[c - 1].staged)[l], 0));
                }
                forward_->step(l, fb, columns, {.first = c == 0, .last = c + 1 == n});
                if (walk_.taps[c].staged != 0) {
                    prefix_->capture_group(walk_.taps[c].staged, l, index, std::nullopt, s);
                }
                if (l + 1 < L) { continue; }
                const bool logits_here = !lane.replay && last && c + 1 == n;
                Tensor logits(logits_.p, DType::BF16, {vocab_, 1});
                forward_->finish(fb, columns, logits_here ? &logits : nullptr);
                if (dspark_ && !scoring_) { walk_context(c); }
                if (walk_.taps[c].staged != 0) {
                    prefix_->capture_group(walk_.taps[c].staged, L, index, std::nullopt, s);
                }
            }
        }
    } catch (...) {
        walk_abandon();
        throw;
    }
    walk_.next_layer = to;
    ++walk_.steps;
    if (to < L) {
        device_.synchronize();
        check_device_error();
        PrefillProgress out;
        out.summary                 = lane.begin;
        out.processed_prompt_tokens = 0;
        out.complete                = false;
        out.timing.submit_host_ns   = elapsed_ns(start);
        lane.prefill_ns += out.timing.submit_host_ns;
        return out;
    }
    const std::int32_t begin = walk_.begins.back(), width = walk_.widths.back();
    const auto tokens = static_cast<std::uint32_t>(walk_.columns);
    enqueue_routes(width);
    expert_stream_->end();
    residency_->give_back(walk_lease_, s);
    walk_lease_       = {};
    lane.state_tokens = lane.calls[walk_.end_call - 1];
    lane.next_call    = walk_.end_call;
    walk_commit_taps(lane);
    walk_ = LayerWalk{};
    if (last && !prefilling_besides(index)) { return_stream_lease(); }
    if (!lane.replay) { prefix_after_prefill_call(lane, index, last); }
    return after_prefill(lane, index, begin, width, tokens, last, 0, start);
}

void ProgramImpl::walk_abandon() noexcept {
    if (!walk_.active) { return; }
    try {
        device_.synchronize();
    } catch (...) {}
    expert_stream_->end();
    for (const LayerWalk::Tap& tap : walk_.taps) {
        if (tap.staged != 0) { prefix_->abandon_staged_capture(tap.staged); }
    }
    if (walk_lease_.valid()) {
        try {
            residency_->give_back(walk_lease_, device_.stream);
        } catch (...) {}
    }
    walk_lease_ = {};
    walk_       = LayerWalk{};
}

} // namespace infernix::models::deepseek_v41::detail
