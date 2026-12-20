// DSpark speculative decoding in DeepSeek-V4.1's Program:
//   - 3-layer VRAM-resident semi-autoregressive drafter with per-lane 128-slot sliding-window ring
//   - One CUDA-Graphed proposal per batch size (block_size = 5) producing drafts, top-16 candidate
//     laws, and FP32 confidence probabilities
//   - Online per-batch draft-length selection (--draft-tokens auto) via models/common/draft_length.h
//   - CUDA-Graphed multi-column target verification (saving window_kv & ratio>1 compressor inputs
//     without mutating target state) + greedy or sparse rejection acceptance on device
//   - CUDA-Graphed atomic commit folding accepted prefixes into both target rings/compressor states
//     and DSpark's 3-layer context ring.

#include "models/deepseek_v41/program/program_impl.h"

#include "infernix/ops/argmax.h"
#include "infernix/ops/speculative_round.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41::detail {

void ProgramImpl::allocate_dspark(std::uint64_t& allocated) {
    const auto& dc        = *config_.dspark;
    const auto lanes      = static_cast<std::size_t>(plan_.lanes);
    const std::size_t R   = static_cast<std::size_t>(plan_.spec_columns);
    const cudaStream_t s  = device_.stream;

    allocate(dspark_rings_, plan_.dspark_ring_bytes, allocated);
    dspark_rings_.fill(0);
    {
        auto* base                  = static_cast<std::byte*>(dspark_rings_.p);
        const std::size_t per_layer = align(2ULL * c_.head_dim * dc.window_size * lanes);
        dspark_ring_ptrs_.reserve(dc.num_hidden_layers);
        for (std::uint32_t l = 0; l < dc.num_hidden_layers; ++l) {
            dspark_ring_ptrs_.push_back(base + l * per_layer);
        }
    }

    allocate(dspark_identity_, plan_.dspark_identity_bytes, allocated);
    {
        std::vector<std::int32_t> identity(dc.experts);
        std::iota(identity.begin(), identity.end(), 0);
        CUDA_CHECK(cudaMemcpyAsync(dspark_identity_.p, identity.data(),
                                   identity.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                   s));
    }

    allocate(features_, plan_.features, allocated);

    allocate(verify_records_backing_, plan_.verify_records, allocated);
    {
        auto* at                        = static_cast<std::byte*>(verify_records_backing_.p);
        const std::size_t win_kv_stride = align(2ULL * c_.head_dim * R);
        const std::size_t comp_stride   = align(4ULL * c_.head_dim * R);
        verify_window_kv_ptrs_.reserve(c_.num_hidden_layers);
        for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
            verify_window_kv_ptrs_.push_back(at);
            at += win_kv_stride;
        }
        const std::size_t cs_count = parameters_.compressor_state_count();
        verify_comp_kv_ptrs_.reserve(cs_count);
        verify_comp_score_ptrs_.reserve(cs_count);
        for (std::size_t i = 0; i < cs_count; ++i) {
            verify_comp_kv_ptrs_.push_back(at);
            at += comp_stride;
            verify_comp_score_ptrs_.push_back(at);
            at += comp_stride;
        }
    }

    const std::size_t io_bytes = align(4ULL * plan_.dspark_io.words);
    allocate(dspark_device_, io_bytes, allocated);
    dspark_device_.fill(0);
    dspark_host_ = PinnedHostBuffer(io_bytes);
    std::fill_n(dspark_host(plan_.dspark_io.ones), plan_.lanes, 1);
    upload_pinned(dspark_device(plan_.dspark_io.ones), dspark_host(plan_.dspark_io.ones),
                  4ULL * lanes, s);

    const auto graphs =
        static_cast<std::size_t>(plan_.lanes) * static_cast<std::size_t>(plan_.draft);
    verify_graphs_.resize(graphs);
    context_graphs_.resize(graphs);
}

execution::ForwardVerifyRecords ProgramImpl::verify_records(std::int32_t columns) const {
    const std::int32_t D = dim(c_.head_dim);
    execution::ForwardVerifyRecords out;
    out.window_kv.reserve(verify_window_kv_ptrs_.size());
    for (std::byte* ptr : verify_window_kv_ptrs_) {
        out.window_kv.push_back(Tensor(ptr, DType::BF16, {D, columns}));
    }
    out.comp_kv.reserve(verify_comp_kv_ptrs_.size());
    out.comp_score.reserve(verify_comp_score_ptrs_.size());
    for (std::size_t i = 0; i < verify_comp_kv_ptrs_.size(); ++i) {
        out.comp_kv.push_back(Tensor(verify_comp_kv_ptrs_[i], DType::FP32, {D, columns}));
        out.comp_score.push_back(Tensor(verify_comp_score_ptrs_[i], DType::FP32, {D, columns}));
    }
    return out;
}

Tensor ProgramImpl::feature_columns(std::int32_t n) const {
    const std::int32_t rows = dim(config_.dspark->feature_width());
    return Tensor(features_.p, DType::BF16, {rows, n});
}

std::int32_t ProgramImpl::draft_room(const Lane& lane,
                                     const runtime::RoundBudget& budget) const noexcept {
    const std::uint32_t have_pages =
        lane.prefix.page_base + static_cast<std::uint32_t>(lane.pages.size());
    const std::int64_t have_tokens =
        static_cast<std::int64_t>(have_pages) * static_cast<std::int64_t>(kPagedKVPageSize);
    const std::int64_t room = std::min<std::int64_t>(
        {plan_.draft, static_cast<std::int64_t>(budget.generated_tokens_remaining) - 1,
         static_cast<std::int64_t>(lane.extent) - static_cast<std::int64_t>(lane.state_tokens) - 1,
         have_tokens - static_cast<std::int64_t>(lane.state_tokens) - 1});
    return static_cast<std::int32_t>(std::max<std::int64_t>(room, 0));
}

void ProgramImpl::call_context(std::int32_t width) {
    const std::int32_t window = dim(config_.dspark->window_size);
    const std::int32_t m      = std::min(width, window);
    const std::int32_t off    = width - m;
    const auto& io            = plan_.dspark_io;
    *dspark_host(io.context_count) = m;
    upload_pinned(dspark_device(io.context_count), dspark_host(io.context_count), 4ULL,
                  device_.stream);
    auto* io_base = static_cast<std::byte*>(io_device_.p);
    dspark_->materialize(execution::DSparkContextCall{
        .features   = feature_columns(m),
        .positions  = Tensor(io_base + plan_.io.positions + 4ULL * static_cast<std::size_t>(off),
                             DType::I32, {m}),
        .table_rows = Tensor(io_base + plan_.io.rows, DType::I32, {1}),
        .counts     = Tensor(dspark_device(io.context_count), DType::I32, {1}),
        .batch      = 1,
        .width      = m,
    });
}

void ProgramImpl::round_context(std::int32_t batch) {
    auto* io_base = static_cast<std::byte*>(io_device_.p);
    dspark_->materialize(execution::DSparkContextCall{
        .features   = feature_columns(batch),
        .positions  = Tensor(io_base + plan_.io.positions, DType::I32, {batch}),
        .table_rows = Tensor(io_base + plan_.io.rows, DType::I32, {batch}),
        .counts     = Tensor(dspark_device(plan_.dspark_io.ones), DType::I32, {batch}),
        .batch      = batch,
        .width      = 1,
    });
}

void ProgramImpl::walk_context(std::size_t c) {
    std::byte* area       = walk_area();
    const std::int32_t w  = walk_.widths[c];
    const std::int32_t m  = walk_.feature_counts[c];
    const auto pos_offset = static_cast<std::size_t>(walk_.offsets[c] + (w - m));
    std::byte* meta       = area + walk_.meta + 4U * 4U * c;
    dspark_->materialize(execution::DSparkContextCall{
        .features   = Tensor(area + walk_.features + walk_.feature_offsets[c], DType::BF16,
                             {dim(config_.dspark->feature_width()), m}),
        .positions  = Tensor(area + walk_.positions + 4U * pos_offset, DType::I32, {m}),
        .table_rows = Tensor(meta, DType::I32, {1}),
        .counts     = Tensor(meta + 8, DType::I32, {1}),
        .batch      = 1,
        .width      = m,
    });
}

void ProgramImpl::propose(std::span<const std::uint32_t> lanes) {
    const cudaStream_t s     = device_.stream;
    const auto& io           = plan_.dspark_io;
    const auto batch         = static_cast<std::int32_t>(lanes.size());
    const std::int32_t blk   = plan_.dspark_block; // native block_size = 5
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;

    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    for (std::int32_t b = 0; b < batch; ++b) {
        const Lane& lane                = lanes_[lanes[static_cast<std::size_t>(b)]];
        dspark_host(io.anchors)[b]      = lane.history.back();
        dspark_host(io.frontiers)[b]    = static_cast<std::int32_t>(lane.state_tokens);
        dspark_host(io.valid)[b]        = blk;
        dspark_host(io.table_rows)[b]   = static_cast<std::int32_t>(lanes[static_cast<std::size_t>(b)]);
        configs[b]                      = lane.sampling;
        configs[b].mask                 = {};
        configs[b].nonfinite            = nullptr;
    }
    upload_pinned(dspark_device(io.anchors), dspark_host(io.anchors),
                  4ULL * (io.ids - io.anchors), s);
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * static_cast<std::size_t>(batch),
                  s);

    const execution::DSparkProposalCall call{
        .anchors       = Tensor(dspark_device(io.anchors), DType::I32, {batch}),
        .frontiers     = Tensor(dspark_device(io.frontiers), DType::I32, {batch}),
        .valid_columns = Tensor(dspark_device(io.valid), DType::I32, {batch}),
        .table_rows    = Tensor(dspark_device(io.table_rows), DType::I32, {batch}),
        .configs       = static_cast<const ops::SamplingConfig*>(configs_.p),
        .batch         = batch,
        .width         = blk,
        .ids           = Tensor(dspark_device(io.ids), DType::I32, {blk, batch}),
        .positions     = Tensor(dspark_device(io.positions), DType::I32, {blk, batch}),
        .drafts        = Tensor(dspark_device(io.drafts), DType::I32, {blk, batch}),
        .candidates    = Tensor(dspark_device(io.candidates), DType::I32, {C, blk, batch}),
        .proposal_q    = Tensor(dspark_device(io.q), DType::FP32, {C, blk, batch}),
        .confidence    = Tensor(dspark_device(io.confidence), DType::FP32, {blk, batch}),
    };
    replay(propose_graphs_[static_cast<std::size_t>(batch - 1)], [&] { dspark_->propose(call); });

    // drafts and confidence are adjacent -> one D2H copy.
    CUDA_CHECK(cudaMemcpyAsync(
        dspark_host(io.drafts), dspark_device(io.drafts),
        4ULL * (io.confidence - io.drafts + static_cast<std::size_t>(blk * batch)),
        cudaMemcpyDeviceToHost, s));
    device_.synchronize();
    check_device_error();

    proposed_k_            = blk;
    const auto* confidence = reinterpret_cast<const float*>(dspark_host(io.confidence));
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t j = 0; j < blk; ++j) {
            drafts_[static_cast<std::size_t>(b)][static_cast<std::size_t>(j)] =
                dspark_host(io.drafts)[b * blk + j];
            confidence_[static_cast<std::size_t>(b)][static_cast<std::size_t>(j)] =
                confidence[b * blk + j];
        }
    }
}

std::int32_t ProgramImpl::verify_length(std::span<const std::uint32_t> lanes, std::int32_t room) {
    const auto batch = static_cast<std::int32_t>(lanes.size());
    std::int32_t k   = std::min(room, proposed_k_);
    for (std::int32_t b = 0; b < batch; ++b) {
        std::int32_t row_k = 0;
        while (row_k < k &&
               static_cast<double>(confidence_[static_cast<std::size_t>(b)]
                                              [static_cast<std::size_t>(row_k)]) >=
                   options_.draft_min_p) {
            ++row_k;
        }
        k = row_k;
    }
    if (!options_.auto_draft_length || k == 0) { return k; }
    auto& cost        = round_cost_[static_cast<std::size_t>(batch)];
    std::int32_t best = 0;
    if (batch == 1) {
        Lane& lane = lanes_[lanes[0]];
        best       = common::calibrated_draft_length(
            lane.calibration, cost,
            std::span<const float>(confidence_[0].data(), static_cast<std::size_t>(k)), k);
        if (++lane.policy_rounds % kProbeInterval == 0) { best = std::min(best + 1, k); }
    } else {
        std::array<std::array<double, 16>, kMaximumConcurrency> accept_storage{};
        std::array<std::span<const double>, kMaximumConcurrency> rows{};
        for (std::int32_t b = 0; b < batch; ++b) {
            const Lane& lane = lanes_[lanes[static_cast<std::size_t>(b)]];
            for (std::int32_t j = 0; j < k; ++j) {
                accept_storage[static_cast<std::size_t>(b)][static_cast<std::size_t>(j)] =
                    lane.calibration.accept[SelectorCalibration::bin(
                        confidence_[static_cast<std::size_t>(b)][static_cast<std::size_t>(j)])];
            }
            rows[static_cast<std::size_t>(b)] = std::span<const double>(
                accept_storage[static_cast<std::size_t>(b)].data(), static_cast<std::size_t>(k));
        }
        best = common::shared_draft_length(
            std::span<const std::span<const double>>(rows.data(), static_cast<std::size_t>(batch)),
            /*plain_rows=*/0, k, cost);
        if (batch_policy_rounds_[static_cast<std::size_t>(batch)] % kProbeInterval == 0) {
            best = std::min(best + 1, k);
        }
        double a = 0.0, b_slope = 0.0, prop = 0.0, v1 = 0.0;
        const bool settled = cost.fit_step(a, b_slope) || cost.normalized_one(prop, v1);
        batch_skip_propose_[static_cast<std::size_t>(batch)] = settled && best == 0;
    }
    if ((round_cost_logs_++ & 127U) == 127U) {
        double a = 0.0, b = 0.0, proposal = 0.0, fixed = 0.0, slope = 0.0;
        if (cost.fit_step(a, b) && cost.normalized(proposal, fixed, slope)) {
            char line[256];
            std::snprintf(
                line, sizeof(line),
                "DSpark round cost fit (batch=%d): n=%.0f plain_n=%.0f a_v=%.1f ms b=%.2f ms/draft "
                "-> proposal %.2f + fixed %.2f + slope %.2f plain rounds",
                batch, cost.n, cost.plain_n, a * 1e3, b * 1e3, proposal, fixed, slope);
            diagnostic(line, DiagnosticLevel::Debug);
        }
    }
    return best;
}

void ProgramImpl::stage_engram_verify(std::span<const std::uint32_t> lanes,
                                      std::span<const std::int32_t> positions,
                                      std::int32_t width) {
    if (!engram_) { return; }
    const auto& meta         = parameters_.engram_meta;
    const std::size_t n_hash = meta.n_hash_cols;
    const std::size_t batch  = lanes.size();
    const std::size_t cols   = batch * static_cast<std::size_t>(width);
    const std::int32_t K     = width - 1;
    auto* host_base          = static_cast<std::uint8_t*>(engram_host_.data());
    engram_ids_.resize(cols * n_hash);

    std::array<std::int32_t, 32> tail{};
    const std::int32_t ctx_max = static_cast<std::int32_t>(meta.max_ngram_size) - 1;
    for (std::uint32_t e = 0; e < plan_.engram_layers; ++e) {
        for (std::size_t b = 0; b < batch; ++b) {
            const auto& hist     = lanes_[lanes[b]].history;
            const std::int32_t p = positions[b];
            const std::int32_t ctx = std::min(p, ctx_max);
            for (std::int32_t i = 0; i < ctx; ++i) {
                tail[static_cast<std::size_t>(i)] = hist[static_cast<std::size_t>(p - ctx + i)];
            }
            tail[static_cast<std::size_t>(ctx)] = hist[static_cast<std::size_t>(p)];
            for (std::int32_t j = 0; j < K; ++j) {
                tail[static_cast<std::size_t>(ctx + 1 + j)] =
                    drafts_[b][static_cast<std::size_t>(j)];
            }
            const std::span<const std::int32_t> window(
                tail.data(), static_cast<std::size_t>(ctx + width));
            for (std::int32_t j = 0; j < width; ++j) {
                const std::size_t col = b * static_cast<std::size_t>(width) +
                                        static_cast<std::size_t>(j);
                compute_engram_hashes_from_tokens(meta, e, window, ctx + j,
                                                  engram_ids_.data() + col * n_hash);
            }
        }
        engram_->read_raw_rows(
            e, engram_ids_,
            std::span<std::uint8_t>(host_base + e * plan_.engram_layer_stride,
                                    cols * plan_.engram_col_bytes));
    }
}

PendingBatch ProgramImpl::speculate(std::span<const SequenceHandle> sequences,
                                    std::span<const std::uint32_t> lanes,
                                    std::span<const std::int32_t> positions, std::int32_t width,
                                    Clock::time_point start, Clock::time_point step_start) {
    const cudaStream_t s = device_.stream;
    const auto& io       = plan_.dspark_io;
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    const std::int32_t W = width, K = width - 1;
    if (batch < 1 || batch * W > plan_.spec_columns || K > proposed_k_) {
        throw std::logic_error("DeepSeek-V4.1: speculative round geometry exceeds planned capacity");
    }

    auto* ids     = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.ids);
    auto* pos     = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.positions);
    auto* columns = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.columns);
    auto* rows    = reinterpret_cast<std::int32_t*>(host_io() + plan_.io.rows);
    for (std::int32_t b = 0; b < batch; ++b) {
        const Lane& lane     = lanes_[lanes[static_cast<std::size_t>(b)]];
        const std::int32_t p = positions[static_cast<std::size_t>(b)];
        for (std::int32_t j = 0; j < W; ++j) {
            ids[b * W + j] =
                j == 0 ? lane.history.back()
                       : drafts_[static_cast<std::size_t>(b)][static_cast<std::size_t>(j - 1)];
            pos[b * W + j]     = p + j;
            columns[b * W + j] = b * W + j;
        }
        rows[b]                          = static_cast<std::int32_t>(lanes[static_cast<std::size_t>(b)]);
        host_lanes_[static_cast<std::size_t>(b)] = rows[b];
        dspark_host(io.extents)[b]       = K;
        dspark_host(io.lengths)[b]       = p;
        dspark_host(io.round_anchors)[b] = lane.history.back();
    }
    stage_engram_verify(lanes, positions, W);
    upload_pinned(io_device_.p, io_host_.data(), plan_.io.bytes, s);
    upload_engram(batch * W);
    upload_pinned(dspark_device(io.extents), dspark_host(io.extents),
                  4ULL * (io.licensed - io.extents), s);

    const bool verify_steady =
        !options_.decode_graphs || spec_graph(verify_graphs_, batch, W).executable.ready();
    before_call(/*decode_round=*/true);
    replay(spec_graph(verify_graphs_, batch, W),
           [&] { forward_call(batch, W, batch * W, /*verify=*/true); });
    enqueue_routes(batch * W);

    Tensor logits(logits_.p, DType::BF16, {vocab_, batch * W});
    Tensor flat_target(dspark_device(io.target), DType::I32, {batch * W});
    ops::argmax(logits, flat_target, token_domain_, s);
    const Tensor target = flat_target.view({W, batch});

    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    bool sampled  = false;
    for (std::int32_t b = 0; b < batch; ++b) {
        configs[b]      = lanes_[lanes[static_cast<std::size_t>(b)]].sampling;
        configs[b].mask = grammar_mask(
            static_cast<std::size_t>(b),
            std::span<const TokenId>(drafts_[static_cast<std::size_t>(b)].data(),
                                     static_cast<std::size_t>(K)));
        common::apply_reasoning_ban(grammar_, static_cast<std::size_t>(b), configs[b]);
        sampled = sampled || configs[b].temperature > 0.0F;
    }
    upload_pinned(configs_.p, configs,
                  sizeof(ops::SamplingConfig) * static_cast<std::size_t>(batch), s);
    const auto* device_configs = static_cast<const ops::SamplingConfig*>(configs_.p);

    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    const bool repack        = batch > 1 && K < proposed_k_;
    if (repack) {
        for (std::int32_t b = 0; b < batch; ++b) {
            const std::size_t src =
                static_cast<std::size_t>(b) * static_cast<std::size_t>(proposed_k_);
            const std::size_t dst = static_cast<std::size_t>(b) * static_cast<std::size_t>(K);
            CUDA_CHECK(cudaMemcpyAsync(dspark_device(io.verify_drafts + dst),
                                       dspark_device(io.drafts + src),
                                       4ULL * static_cast<std::size_t>(K),
                                       cudaMemcpyDeviceToDevice, s));
            if (sampled) {
                CUDA_CHECK(cudaMemcpyAsync(dspark_device(io.verify_candidates + dst * C),
                                           dspark_device(io.candidates + src * C),
                                           4ULL * static_cast<std::size_t>(K) * C,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(dspark_device(io.verify_q + dst * C),
                                           dspark_device(io.q + src * C),
                                           4ULL * static_cast<std::size_t>(K) * C,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
    }

    Tensor drafts(dspark_device(repack ? io.verify_drafts : io.drafts), DType::I32, {K, batch});
    Tensor extents(dspark_device(io.extents), DType::I32, {batch});
    Tensor lengths(dspark_device(io.lengths), DType::I32, {batch});
    Tensor anchors(dspark_device(io.round_anchors), DType::I32, {batch});
    Tensor licensed(dspark_device(io.licensed), DType::I32, {W, batch});
    Tensor counts(dspark_device(io.counts), DType::I32, {batch});
    Tensor accepted(dspark_device(io.accepted), DType::I32, {batch});
    {
        auto scope        = work_->scope();
        const Tensor view = logits.view({vocab_, W, batch});
        if (sampled) {
            Tensor candidates(dspark_device(repack ? io.verify_candidates : io.candidates),
                              DType::I32, {C, K, batch});
            Tensor q(dspark_device(repack ? io.verify_q : io.q), DType::FP32, {C, K, batch});
            ops::speculative_accept_sparse_drafts(
                target, view, drafts, candidates, q, extents, lengths, anchors, licensed, counts,
                accepted, token_domain_, device_configs, ops::SpeculativeAcceptExecutionEnvelope{},
                *work_, s);
            ops::increment_licensed_token_counts(licensed, counts, device_configs, s);
        } else {
            ops::speculative_accept_greedy_drafts(target, view, drafts, extents, lengths, anchors,
                                                  licensed, counts, accepted, token_domain_,
                                                  device_configs, *work_, s);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(dspark_host(io.licensed), licensed.data,
                               4ULL * (io.accepted + static_cast<std::size_t>(plan_.lanes) -
                                       io.licensed),
                               cudaMemcpyDeviceToHost, s));
    device_.synchronize();
    check_device_error();

    const std::int32_t* licensed_host = dspark_host(io.licensed);
    std::int32_t advanced             = 1;
    for (std::int32_t b = 0; b < batch; ++b) {
        Lane& lane           = lanes_[lanes[static_cast<std::size_t>(b)]];
        const std::int32_t L = dspark_host(io.counts)[b];
        const std::int32_t A = dspark_host(io.accepted)[b];
        if (L < 1 || L > W || A != L - 1) {
            throw std::logic_error("DeepSeek-V4.1: speculative acceptance returned invalid extent");
        }
        for (std::int32_t j = 0; j < W; ++j) {
            pending_tokens_[static_cast<std::size_t>(b * W + j)] =
                j < L ? licensed_host[b * W + j] : 0;
        }
        pending_counts_[static_cast<std::size_t>(b)] = L;
        advanced                                     = std::max(advanced, L);
        auto& stats                                  = lane.speculative;
        ++stats.rounds;
        stats.drafted_tokens += static_cast<std::uint64_t>(K);
        stats.accepted_tokens += static_cast<std::uint64_t>(A);
        for (std::int32_t j = 0; j < A; ++j) {
            ++stats.accepted_per_position[static_cast<std::size_t>(j)];
        }
        lane.calibration.observe(
            std::span<const float>(confidence_[static_cast<std::size_t>(b)].data(),
                                   static_cast<std::size_t>(K)),
            static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(A), kCalibrationWeight);
    }

    verify_live_.assign(static_cast<std::size_t>(batch * W), 0);
    for (std::int32_t b = 0; b < batch; ++b) {
        const std::int32_t L = pending_counts_[static_cast<std::size_t>(b)];
        for (std::int32_t j = 0; j < L && j < W; ++j) {
            verify_live_[static_cast<std::size_t>(b * W + j)] = 1;
        }
    }
    after_call(batch * W, decode_budget(static_cast<std::uint32_t>(advanced)),
               offload::RouteTraceKind::Verify, batch, W, static_cast<std::uint32_t>(advanced),
               offload::RouteTrace::kUnknownPosition, verify_live_);

    const auto done = Clock::now();
    if (verify_steady) {
        round_cost_[static_cast<std::size_t>(batch)].observe_step(
            K, std::chrono::duration<double>(done - step_start).count());
    }
    round_width_ = W;

    runtime::ExecutionTiming timing;
    timing.submit_host_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(done - start).count());
    for (std::int32_t b = 0; b < batch; ++b) {
        Lane& lane = lanes_[lanes[static_cast<std::size_t>(b)]];
        lane.decode_ns += timing.submit_host_ns;
        lane.decode_share_ns += timing.submit_host_ns / static_cast<std::uint64_t>(batch);
    }
    pending_transaction_ = ++next_transaction_;
    const std::span<const std::int32_t> row_counts(pending_counts_.data(),
                                                   static_cast<std::size_t>(batch));
    auto pending = ContractAccess::make_pending(
        this, pending_transaction_, sequences,
        {pending_tokens_.data(), static_cast<std::size_t>(batch * W)}, timing, row_counts,
        static_cast<std::uint32_t>(W));
    mark_row_failures(pending, row_counts);
    return pending;
}

CommitResult ProgramImpl::commit_verified(PendingBatch&& pending,
                                          std::span<const runtime::CommitDecision> decisions) {
    const cudaStream_t s = device_.stream;
    const auto& io       = plan_.dspark_io;
    const auto rows      = ContractAccess::rows(pending);
    const auto batch     = static_cast<std::int32_t>(rows.size());
    const std::int32_t W = round_width_;
    CommitResult out;
    out.row_count        = rows.size();
    std::int32_t* commit = dspark_host(io.commit);
    for (std::int32_t row = 0; row < batch; ++row) {
        const auto index            = ContractAccess::lane(rows[static_cast<std::size_t>(row)]);
        Lane& lane                  = lanes_.at(index);
        const auto& d               = decisions[static_cast<std::size_t>(row)];
        commit[row]                 = 0;
        auto& result                = out.rows[static_cast<std::size_t>(row)];
        result.speculative_counters = speculative_counters(lane.speculative);
        if (d.cancelled || d.failed) {
            result.timings     = timings(lane);
            result.speculative = lane.speculative;
            result.disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                          : runtime::CommitDisposition::CancelledReleased;
            continue;
        }
        const auto k = static_cast<std::int32_t>(d.accepted_tokens);
        if (k < 1 || k > pending_counts_[static_cast<std::size_t>(row)]) {
            throw std::logic_error("DeepSeek-V4.1: commit exceeds the licensed tokens");
        }
        for (std::int32_t j = 0; j < k; ++j) {
            lane.history.push_back(pending_tokens_[static_cast<std::size_t>(row * W + j)]);
        }
        commit[row] = k;
        lane.state_tokens += static_cast<std::uint32_t>(k);
        result.timings     = timings(lane);
        result.speculative = lane.speculative;
        if (d.terminal) {
            lane.phase         = Phase::Finishable;
            result.disposition = runtime::CommitDisposition::Finishable;
        } else {
            result.disposition = runtime::CommitDisposition::Active;
        }
    }

    upload_pinned(dspark_device(io.commit), commit, 4ULL * static_cast<std::size_t>(batch), s);
    auto* io_base     = static_cast<std::byte*>(io_device_.p);
    const Tensor pos  = Tensor(io_base + plan_.io.positions, DType::I32, {batch * W});
    const Tensor rws  = Tensor(io_base + plan_.io.rows, DType::I32, {batch});
    const Tensor cnts = Tensor(dspark_device(io.commit), DType::I32, {batch});
    const auto vr     = verify_records(batch * W);
    const execution::DSparkContextCall ctx_call{
        .features   = feature_columns(batch * W),
        .positions  = pos,
        .table_rows = rws,
        .counts     = cnts,
        .batch      = batch,
        .width      = W,
    };
    replay(spec_graph(context_graphs_, batch, W), [&] {
        forward_->commit_verified(vr, pos, rws, cnts, batch, W);
        dspark_->materialize(ctx_call);
    });

    for (std::int32_t row = 0; row < batch; ++row) {
        const auto& d = decisions[static_cast<std::size_t>(row)];
        if (d.cancelled || d.failed) {
            release(ContractAccess::lane(rows[static_cast<std::size_t>(row)]));
        }
    }
    ContractAccess::consume(pending);
    pending_transaction_ = 0;
    round_width_         = 1;
    return out;
}

CommitRowResult::SpeculativeCounters
ProgramImpl::speculative_counters(const SpeculativeStats& stats) const noexcept {
    if (!dspark_) { return {}; }
    return {.rounds          = stats.rounds,
            .drafted_tokens  = stats.drafted_tokens,
            .accepted_tokens = stats.accepted_tokens,
            .fallback_steps  = stats.fallback_steps};
}

} // namespace infernix::models::deepseek_v41::detail
