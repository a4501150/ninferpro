#pragma once

// DeepSeek-V4.1 Program internals: device layouts, lanes, request plans, prefix cache state,
// layer-major prefill walk, and ProgramImpl. Topic files:
//   construct.cpp             - plan_device and fixed device allocations
//   binding.cpp               - request planning, admission, incremental KV reservation, pause/replay
//   execution.cpp             - prefill, batched graphed decode, forced tokens, commit, release
//   prefill_walk.cpp          - layer-major prefill walk over ExpertStream
//   experts.cpp               - ExpertPlacementRuntime, ExpertStream, CpuMissService, PCIe probe
//   prefix/prefix_program.cpp - centralized 3-tier prefix cache integration
//   constraint.cpp            - /v1/decide constraints, grammar masks, prompt readouts
//   score.cpp                 - teacher-forced causal scoring

#include "models/deepseek_v41/program/program.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "core/vram_budget.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/token_constraint.h"
#include "models/common/constraint_table.h"
#include "models/common/draft_length.h"
#include "models/common/prefix/tiered_cache.h"
#include "models/deepseek_v41/execution/dspark.h"
#include "models/deepseek_v41/execution/engram.h"
#include "models/deepseek_v41/execution/forward.h"
#include "models/deepseek_v41/execution/parameters.h"
#include "models/deepseek_v41/program/prefix/state_image.h"
#include "models/offload/expert_residency.h"
#include "models/offload/expert_stream.h"
#include "models/offload/host_expert_tier.h"
#include "models/offload/route_trace.h"
#include "ops/offloaded_sparse_moe/cpu/fetch_channel.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "runtime/diagnostics.h"
#include "runtime/prefix_cache/call_plan.h"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41::detail {

using common::ConstraintPlan;
using common::RoundCostModel;
using common::SelectorCalibration;
using Clock = std::chrono::steady_clock;

[[nodiscard]] inline std::uint64_t elapsed_ns(Clock::time_point start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}
[[nodiscard]] inline std::int32_t dim(std::uint64_t v) noexcept {
    return static_cast<std::int32_t>(v);
}
[[nodiscard]] inline std::size_t align(std::size_t v) noexcept { return (v + 255U) / 256U * 256U; }

[[nodiscard]] inline offload::ExpertBankGeometry bank_geometry(const TextConfig& c) noexcept {
    return {.banks = c.num_hidden_layers, .experts_per_bank = c.experts, .top_k = c.top_k};
}

inline constexpr std::size_t kDecodePromotionsPerLayer  = 1;
inline constexpr std::uint64_t kDecodePromotionInterval = 32;

// Warm-up priors for one-row and multi-row DSpark round times in plain rounds, proposal included;
// the online RoundCostModel replaces them once enough verify rounds settle (reset on placement
// switches).
inline constexpr std::array<double, RoundCostModel::kPriorSize> kRoundCost = {
    1.15, 1.38, 1.56, 1.74, 1.92, 2.10, 2.28, 2.46};
inline constexpr std::array<double, RoundCostModel::kPriorSize> kMultiRowRoundCost = {
    1.15, 1.50, 1.85, 2.20, 2.55, 2.90, 3.25, 3.60};

// Maximum columns served by the MoE fork route (staging beside resident experts, landing misses in
// reserved frames, narrow split-K EXL3 kernels). Multi-row DSpark speculation stays within this
// bound so verification never drops to unlanded wide prefill tiles.
inline constexpr std::int32_t kForkColumns = 8;

[[nodiscard]] inline constexpr std::int32_t max_spec_drafts(std::int32_t batch,
                                                            std::int32_t draft) noexcept {
    if (draft <= 0 || batch <= 0) { return 0; }
    if (batch == 1) { return draft; }
    const std::int32_t max_width = kForkColumns / batch;
    return max_width >= 2 ? std::min(draft, max_width - 1) : 0;
}

inline constexpr std::int32_t kScoreTileColumns = 64;
inline constexpr std::size_t kScoreIoWords =
    static_cast<std::size_t>(kScoreTileColumns) * (2 + 4 * kMaximumScoreTopTokens);

struct BasePlanImpl {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    std::vector<TokenId> readout_tokens;
    std::shared_ptr<const ConstraintPlan> constraint;
    bool reuse              = false;
    std::uint32_t pages     = 0;
    std::uint32_t positions = 0;
    std::shared_ptr<const PreparedPrompt> prompt;
};

struct PrefixSelection {
    std::optional<runtime::prefix_cache::SnapshotRef> snapshot;
    std::uint32_t frontier = 0;
    std::vector<runtime::prefix_cache::NodeRef> path;
    std::uint32_t shared = 0;
    bool cow_tail        = false;
    std::uint32_t need   = 0;
    bool image_restore   = false;
    std::vector<std::uint32_t> existing;
    std::uint32_t cached_tokens = 0;
    runtime::prefix_cache::CallPlan plan;
};

struct QuoteImpl {
    std::uint32_t pages = 0;
    std::optional<PrefixSelection> prefix;
};

struct LanePrefix {
    bool reuse = false;
    std::vector<runtime::prefix_cache::NodeRef> path;
    std::uint32_t page_base = 0;
    std::uint32_t deepest   = 0;
    std::uint32_t reused    = 0;
    bool head_resume        = false;
    std::optional<runtime::prefix_cache::SnapshotRef> resume;
    std::optional<common::prefix::RestoreTicket> restore;
    std::uint64_t capture          = 0;
    bool captured                  = false;
    std::uint64_t resident_capture = 0;
    std::vector<runtime::prefix_cache::PlannedTap> taps;
    std::vector<runtime::prefix_cache::TapHint> hints;
    std::vector<std::uint64_t> hashes;
    std::vector<std::uint64_t> extras;
    std::uint32_t cached_tokens  = 0;
    std::uint64_t restored_bytes = 0;
};

struct ResumeStateImpl {
    bool generated              = false;
    std::uint32_t target        = 0;
    std::uint32_t prompt_tokens = 0;
    std::vector<std::int32_t> history;
    runtime::BeginSummary begin;
    std::uint64_t prefill_ns      = 0;
    std::uint64_t decode_ns       = 0;
    std::uint64_t decode_share_ns = 0;
    SpeculativeStats speculative;
    SelectorCalibration calibration;
    std::uint64_t policy_rounds = 0;
    std::vector<ConstrainedDraw> constraint_trace;
    offload::ExpertResidency::Stats cache_at_admission;
};

struct ContractAccess {
    static SequenceHandle make_sequence(const void* owner, std::uint32_t lane,
                                        std::uint64_t epoch) noexcept {
        SequenceHandle out;
        out.owner_ = owner;
        out.lane_  = lane;
        out.epoch_ = epoch;
        return out;
    }
    static const void* owner(const SequenceHandle& h) noexcept { return h.owner_; }
    static std::uint32_t lane(const SequenceHandle& h) noexcept { return h.lane_; }
    static std::uint64_t epoch(const SequenceHandle& h) noexcept { return h.epoch_; }

    static PendingBatch make_pending(const void* owner, std::uint64_t transaction,
                                     std::span<const SequenceHandle> rows,
                                     std::span<const TokenId> tokens,
                                     runtime::ExecutionTiming timing) {
        PendingBatch out;
        out.owner_       = owner;
        out.transaction_ = transaction;
        out.row_count_   = rows.size();
        for (std::size_t i = 0; i < rows.size(); ++i) { out.rows_[i] = rows[i]; }
        out.tokens_ = tokens;
        out.timing_ = timing;
        return out;
    }
    static PendingBatch make_pending(const void* owner, std::uint64_t transaction,
                                     std::span<const SequenceHandle> rows,
                                     std::span<const TokenId> tokens,
                                     runtime::ExecutionTiming timing,
                                     std::span<const std::int32_t> counts, std::uint32_t stride) {
        PendingBatch out = make_pending(owner, transaction, rows, tokens, timing);
        out.row_counts_  = counts;
        out.row_stride_  = stride;
        return out;
    }
    static void set_row_failure(PendingBatch& p, std::size_t row,
                                runtime::PendingRowFailure failure) noexcept {
        p.row_failures_[row] = failure;
    }
    static const void* owner(const PendingBatch& p) noexcept { return p.owner_; }
    static std::uint64_t transaction(const PendingBatch& p) noexcept { return p.transaction_; }
    static std::span<const SequenceHandle> rows(const PendingBatch& p) noexcept {
        return {p.rows_.data(), p.row_count_};
    }
    static void consume(PendingBatch& p) noexcept {
        p.owner_       = nullptr;
        p.transaction_ = 0;
        p.row_count_   = 0;
        p.tokens_      = {};
        p.row_counts_  = {};
        p.row_stride_  = 1;
    }
};

// Per-call inputs staged in pinned memory and uploaded in one copy: ids, positions, table rows,
// and logit column indices.
struct IoLayout {
    std::size_t ids = 0, positions = 0, rows = 0, columns = 0, bytes = 0;
};

// DSpark per-round 32-bit device/pinned IO words (offsets in 4-byte words).
struct DSparkIo {
    std::size_t anchors = 0, frontiers = 0, valid = 0, table_rows = 0, ids = 0, positions = 0,
                drafts = 0, confidence = 0, candidates = 0, q = 0, verify_drafts = 0,
                verify_candidates = 0, verify_q = 0, context_count = 0, ones = 0, target = 0,
                extents = 0, lengths = 0, round_anchors = 0, licensed = 0, counts = 0, accepted = 0,
                commit = 0, words = 0;
};

struct DeviceLayout {
    std::int32_t lanes = 0, token_domain = 0, chunk = 0, columns = 0, pages_per_row = 0;
    std::int32_t draft = 0, width = 1, spec_columns = 0, round_columns = 1, dspark_block = 0;
    std::uint32_t kv_pages = 0;
    // Per-lane non-paged state: window rings + compressor pooling states.
    std::size_t window_ring_bytes      = 0;
    std::size_t compressor_state_bytes = 0;
    // Unified native-FP4 paged KV pool and block tables.
    prefix::KvPageGeometry kv_geometry;
    DeviceKVPagePoolLayout pool;
    KVExecutionTableLayout tables;
    std::size_t kv = 0;
    // Per-call io & pre-staged Engram raw rows.
    IoLayout io;
    std::uint32_t engram_layers     = 0;
    std::size_t engram_col_bytes    = 0; // n_hash_cols * row_bytes (6336 B)
    std::size_t engram_layer_stride = 0; // align(engram_col_bytes * columns)
    std::size_t engram_io           = 0;
    std::size_t logits = 0, token_counts = 0, constraint = 0, grammar = 0, work = 0;
    // DSpark speculative drafter buffers (0 when disabled).
    std::size_t dspark_ring_bytes     = 0;
    std::size_t dspark_identity_bytes = 0;
    std::size_t features              = 0;
    std::size_t verify_records        = 0;
    DSparkIo dspark_io;
    std::int32_t staging_slots = 0;
    std::size_t staging        = 0;
    std::size_t score_hidden = 0, score_logits = 0, score_io = 0;
    std::size_t prefix_staging = 0, prefix_disk_staging = 0, head_saved = 0;
    std::uint64_t record_stride = 0, frame_bytes = 0;
    std::uint32_t max_frames = 0;
    ProgramDevicePlan bytes;
};

class ProgramImpl {
public:
    enum class Phase : std::uint8_t { Free, Prefill, Decode, Finishable };

    struct Lane {
        Phase phase         = Phase::Free;
        std::uint64_t epoch = 0;
        runtime::BeginSummary begin;
        std::vector<std::int32_t> history;
        std::uint32_t prompt_tokens = 0;
        std::uint32_t prefill_end   = 0;
        std::uint32_t state_tokens  = 0;
        std::uint32_t extent        = 0;
        bool replay                 = false;
        std::vector<std::uint32_t> calls;
        std::size_t next_call = 0;
        ops::SamplingConfig sampling;
        std::vector<TokenId> readout;
        std::shared_ptr<const ConstraintPlan> constraint;
        std::shared_ptr<const PreparedPrompt> prompt;
        std::vector<ConstrainedDraw> constraint_round, constraint_trace;
        std::optional<DeviceKVPageReservation> reservation;
        std::vector<DeviceKVPageLease> pages;
        KVExecutionRowLease row;
        LanePrefix prefix;
        std::uint64_t prefill_ns      = 0;
        std::uint64_t decode_ns       = 0;
        std::uint64_t decode_share_ns = 0;
        offload::ExpertResidency::Stats cache_at_admission;
        std::vector<std::uint32_t> prompt_uses;
        std::uint32_t prompt_counted = 0;
        SpeculativeStats speculative;
        SelectorCalibration calibration;
        std::uint64_t policy_rounds = 0;
    };

    struct DecodeGraph {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        bool warmed   = false;
        bool resident = false;
    };

    // ---- construction (construct.cpp)
    [[nodiscard]] static DeviceLayout plan_device(const ProgramOptions& o, const Config& config,
                                                  std::int32_t public_tokens);
    ProgramImpl(const execution::Parameters& parameters, DeviceContext& device,
                ProgramOptions options);
    ~ProgramImpl();
    ProgramImpl(const ProgramImpl&)            = delete;
    ProgramImpl& operator=(const ProgramImpl&) = delete;
    [[nodiscard]] const DeviceLayout& device_layout() const noexcept { return plan_; }

    // ---- admission & KV reservation (binding.cpp)
    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&& prompt,
                                               const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] bool feasible(const RequestBasePlan& base) const noexcept;
    [[nodiscard]] std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan& base,
                                                              std::uint32_t maximum_frontier);
    [[nodiscard]] std::uint32_t hybrid_choose_lane(std::uint32_t free_mask,
                                                   const SourceCandidate& source) const noexcept;
    [[nodiscard]] runtime::ResourceReservation start_binding(const RequestBasePlan& base,
                                                             runtime::LaneId lane,
                                                             const SourceCandidate& source,
                                                             ResumeState* resume);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView cancellation);
    [[nodiscard]] bool in_transaction() const noexcept {
        return transaction_lane_.has_value() || pause_.has_value();
    }
    [[nodiscard]] bool context_blocks(SequenceHandle sequence) const noexcept;
    [[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage shortage);
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units);
    [[nodiscard]] bool start_pause(SequenceHandle sequence);
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle sequence);

    // ---- prefix cache (prefix/prefix_program.cpp)
    [[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan& base);
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept;
    void hybrid_hold_queue(std::span<const RequestBasePlan* const> queue);
    [[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept;
    [[nodiscard]] HybridPrefixCacheStats prefix_stats() const noexcept;
    [[nodiscard]] PrefixCacheDiskOpen attach_prefix_cache_disk(const std::filesystem::path& directory,
                                                               std::string_view fingerprint);
    [[nodiscard]] std::optional<PrefixCacheDiskSpill> prefix_shutdown_spill() const noexcept {
        return prefix_shutdown_spill_;
    }
    void spill_prefix_cache_for_shutdown() noexcept;
    void background_poll();
    [[nodiscard]] bool background_pending() const noexcept;

    // ---- execution (execution.cpp)
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence,
                                                  runtime::TokenMaskProvider* masks);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::TokenMaskProvider* masks);
    [[nodiscard]] runtime::ExecutionTiming append_forced(std::span<const SequenceHandle> sequences,
                                                         std::span<const TokenId> tokens,
                                                         std::uint32_t stride);
    [[nodiscard]] CommitResult commit(PendingBatch&& pending,
                                      std::span<const runtime::CommitDecision> decisions);
    [[nodiscard]] DiscardResult discard(PendingBatch&& pending) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;
    [[nodiscard]] bool recover_after_failure() noexcept;
    void release_all() noexcept;
    [[nodiscard]] PhysicalUsageSnapshot usage() const noexcept;
    [[nodiscard]] MemorySummary memory() const noexcept;

    // ---- causal scoring (score.cpp)
    [[nodiscard]] ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first_target,
                                           const ScoreOptions& options);

    // ---- experts (experts.cpp)
    void set_maintenance_waker(std::function<void()> waker) {
        placement_->set_maintenance_waker(std::move(waker));
    }
    void maintain();
    void shutdown_experts() noexcept {
        if (placement_) { placement_->save_expert_state(); }
    }
    [[nodiscard]] const offload::VramSizing& vram_sizing() const noexcept { return sizing_; }
    [[nodiscard]] offload::ExpertPlacementStatus placement_status() const {
        return placement_->placement_status();
    }
    [[nodiscard]] bool request_placement(const offload::ExpertPlacementRequest& request,
                                         std::string* error) {
        return placement_->request_placement(request, error);
    }
    [[nodiscard]] bool request_count_placement(std::uint32_t vram, std::uint32_t ram,
                                               std::string* error) {
        return placement_->request_count_placement(vram, ram, error);
    }
    [[nodiscard]] bool export_placement_csv(std::string* csv, std::string* error) {
        return placement_->export_placement_csv(csv, error);
    }
    void set_fork_experts(bool enable) noexcept {
        if (forward_) { forward_->set_fork_experts(enable); }
    }

private:
    // ---- construction helpers (construct.cpp)
    void allocate(DeviceBuffer& buffer, std::size_t bytes, std::uint64_t& tally);

    // ---- admission helpers (binding.cpp)
    [[nodiscard]] std::uint32_t binding_pages(const BasePlanImpl& base,
                                              std::uint32_t end) const noexcept;
    [[nodiscard]] std::vector<std::uint32_t> plan_calls(std::uint32_t begin,
                                                        std::uint32_t end) const;
    void reset_slot(std::uint32_t slot);
    void save_request(const Lane& lane, ResumeStateImpl& r) const;
    void restore_request(Lane& lane, const ResumeStateImpl& r);
    [[nodiscard]] runtime::ResourceReservation bind_replay(const BasePlanImpl& base,
                                                           std::uint32_t index, ResumeStateImpl& r);
    void rebuild_token_counts(const Lane& lane);

    // ---- execution helpers (execution.cpp)
    [[nodiscard]] std::uint32_t lane_of(const SequenceHandle& sequence) const;
    [[nodiscard]] SequenceHandle handle(std::uint32_t lane) const noexcept {
        return ContractAccess::make_sequence(this, lane, lanes_[lane].epoch);
    }
    [[nodiscard]] GenerationTimings timings(const Lane& lane) const;
    void release(std::uint32_t index) noexcept;
    void split_beside_decode(Lane& lane, std::uint32_t index);
    void stage_sequence(std::uint32_t lane, std::int32_t begin, std::int32_t width);
    void stage_decode(std::span<const std::uint32_t> lanes,
                      std::span<const std::int32_t> positions);
    void stage_engram_sequence(std::uint32_t lane, std::int32_t begin, std::int32_t width);
    void stage_engram_decode(std::span<const std::uint32_t> lanes,
                             std::span<const std::int32_t> positions);
    void stage_engram_verify(std::span<const std::uint32_t> lanes,
                             std::span<const std::int32_t> positions, std::int32_t width);
    void upload_engram(std::int32_t columns);
    void run(std::int32_t batch, std::int32_t width, std::int32_t logit_columns, bool decode_round);
    void forward_call(std::int32_t batch, std::int32_t width, std::int32_t logit_columns,
                      bool verify = false);
    void replay(DecodeGraph& graph, const std::function<void()>& body);
    bool stream_chunk(std::int32_t width, std::size_t reserve_bytes = 0);

    // ---- DSpark speculative decoding (dspark.cpp)
    static constexpr double kCalibrationWeight         = 0.08;
    static constexpr std::uint64_t kProbeInterval      = 16;
    static constexpr std::uint64_t kBatchProbeInterval = 32;
    void allocate_dspark(std::uint64_t& allocated);
    [[nodiscard]] execution::ForwardVerifyRecords verify_records(std::int32_t columns) const;
    [[nodiscard]] Tensor feature_columns(std::int32_t n) const;
    [[nodiscard]] std::uint32_t round_positions() const noexcept {
        return 1U + static_cast<std::uint32_t>(plan_.draft);
    }
    [[nodiscard]] std::int32_t draft_room(const Lane& lane,
                                          const runtime::RoundBudget& budget) const noexcept;
    void call_context(std::int32_t width);
    void round_context(std::int32_t batch);
    void walk_context(std::size_t c);
    void propose(std::span<const std::uint32_t> lanes);
    [[nodiscard]] std::int32_t verify_length(std::span<const std::uint32_t> lanes,
                                             std::int32_t room);
    [[nodiscard]] PendingBatch speculate(std::span<const SequenceHandle> sequences,
                                         std::span<const std::uint32_t> lanes,
                                         std::span<const std::int32_t> positions,
                                         std::int32_t width, Clock::time_point start,
                                         Clock::time_point step_start);
    [[nodiscard]] CommitResult commit_verified(PendingBatch&& pending,
                                               std::span<const runtime::CommitDecision> decisions);
    [[nodiscard]] CommitRowResult::SpeculativeCounters
    speculative_counters(const SpeculativeStats& stats) const noexcept;
    [[nodiscard]] std::int32_t* dspark_device(std::size_t word) const noexcept {
        return static_cast<std::int32_t*>(dspark_device_.p) + word;
    }
    [[nodiscard]] std::int32_t* dspark_host(std::size_t word) const noexcept {
        return static_cast<std::int32_t*>(dspark_host_.data()) + word;
    }
    [[nodiscard]] DecodeGraph& spec_graph(std::vector<DecodeGraph>& table, std::int32_t batch,
                                          std::int32_t width) noexcept {
        return table[static_cast<std::size_t>(batch - 1) * static_cast<std::size_t>(plan_.draft) +
                     static_cast<std::size_t>(width - 2)];
    }

    // ---- prefill layer walk (prefill_walk.cpp)
    struct LayerWalk {
        bool active            = false;
        std::uint32_t lane     = 0;
        std::size_t first_call = 0, end_call = 0;
        std::vector<std::int32_t> begins, widths, offsets;
        std::vector<std::int32_t> cand_widths;
        std::vector<std::size_t> cand_offsets;
        std::vector<std::int32_t> feature_counts;
        std::vector<std::size_t> feature_offsets;
        std::int32_t columns = 0;
        std::size_t residual = 0, prev_pre = 0, topk_indices = 0, topk_counts = 0,
                    cand_mask = 0, features = 0, ids = 0, positions = 0, meta = 0, bytes = 0;
        std::uint32_t next_layer = 0, steps = 0;

        struct Tap {
            std::uint32_t frontier = 0;
            runtime::prefix_cache::SnapshotKind kind{};
            std::uint64_t staged = 0;
        };
        std::vector<Tap> taps;
    };

    static constexpr std::uint32_t kWalkMaxTokens = 16384;
    [[nodiscard]] LayerWalk walk_layout(const Lane& lane, std::size_t end) const;
    [[nodiscard]] std::size_t walk_span_end(Lane& lane, std::uint32_t index);
    [[nodiscard]] bool tap_due(const Lane& lane, std::uint32_t B,
                               std::size_t next_call) const noexcept;
    void walk_begin(Lane& lane, std::uint32_t index, std::size_t end);
    void walk_stage(Lane& lane, std::uint32_t index);
    [[nodiscard]] PrefillProgress walk_step(Lane& lane, std::uint32_t index,
                                            Clock::time_point start);
    [[nodiscard]] execution::ForwardBatch walk_batch(std::size_t c) const;
    [[nodiscard]] execution::Forward::CallColumns walk_columns(std::size_t c) const;
    void walk_abandon() noexcept;
    void walk_plan_taps(Lane& lane);
    void walk_commit_taps(Lane& lane);

    [[nodiscard]] std::byte* walk_area() const noexcept {
        return static_cast<std::byte*>(walk_lease_.memory.data);
    }

    [[nodiscard]] PrefillProgress after_prefill(Lane& lane, std::uint32_t index, std::int32_t begin,
                                                std::int32_t width, std::uint32_t tokens, bool last,
                                                std::size_t promotions, Clock::time_point start);

    [[nodiscard]] DeviceSpan ring_span() const noexcept {
        return DeviceSpan{stream_lease_.memory.data, stream_ring_bytes_};
    }
    void return_stream_lease();
    [[nodiscard]] bool prefilling_besides(std::uint32_t index) const noexcept;
    [[nodiscard]] execution::ForwardBatch io_batch(std::int32_t batch, std::int32_t width,
                                                   std::int32_t logit_columns) const;
    void sample(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions);
    void note_prompt_routes(Lane& lane, std::int32_t width);
    void seed_prompt_experts(Lane& lane);
    void after_call(std::int32_t columns, std::size_t promotions,
                    offload::RouteTraceKind kind = offload::RouteTraceKind::Decode,
                    std::int32_t rows = 1, std::int32_t width = 1, std::uint32_t tokens = 1,
                    std::uint32_t position = offload::RouteTrace::kUnknownPosition,
                    std::span<const std::uint8_t> live = {});

    [[nodiscard]] std::size_t decode_budget(std::uint32_t tokens) noexcept {
        budget_tokens_ += tokens;
        const std::uint64_t due = budget_tokens_ / promotion_interval_;
        budget_tokens_ %= promotion_interval_;
        return static_cast<std::size_t>(due) * kDecodePromotionsPerLayer;
    }

    std::uint64_t budget_tokens_      = 0;
    std::uint64_t promotion_interval_ = kDecodePromotionInterval;

    // ---- constraints (constraint.cpp)
    [[nodiscard]] std::shared_ptr<const ConstraintPlan> compile_constraint(
        const TokenConstraint& constraint);
    [[nodiscard]] bool stage_constraints(std::span<const std::uint32_t> lanes);
    void constrain(Tensor& logits);
    void take_constraint_draws(Lane& lane, std::size_t column, TokenId token);
    void commit_constraint_draws(Lane& lane);
    [[nodiscard]] PromptReadout read_prompt_frontier(const Lane& lane);
    [[nodiscard]] ops::SamplingMask grammar_mask(std::size_t row,
                                                 std::span<const TokenId> drafts = {});
    void mark_row_failures(PendingBatch& pending,
                           std::span<const std::int32_t> counts = {}) noexcept;
    struct GrammarScope {
        ProgramImpl& impl;
        GrammarScope(ProgramImpl& owner, runtime::TokenMaskProvider* masks) : impl(owner) {
            impl.grammar_ = masks;
        }
        ~GrammarScope() { impl.grammar_ = nullptr; }
        GrammarScope(const GrammarScope&)            = delete;
        GrammarScope& operator=(const GrammarScope&) = delete;
    };

    // ---- scoring (score.cpp)
    [[nodiscard]] Tensor score_hidden_slice(std::int32_t begin, std::int32_t columns) const;

    // ---- prefix cache (prefix/prefix_program.cpp)
    void create_prefix_cache(std::uint64_t& allocated);
    void pc_make_room(std::uint32_t pages);
    std::optional<PrefixSelection> prefix_select(const PreparedPromptData& prompt,
                                                 const BasePlanImpl& base, std::uint32_t lane,
                                                 std::uint32_t max_frontier = UINT32_MAX,
                                                 bool allow_off_grid        = false);
    [[nodiscard]] PreparedPromptData ledger_prompt(const PreparedPromptData& prompt,
                                                   const ResumeStateImpl& r) const;
    PrefixSelection prefix_root(const PreparedPromptData& prompt, const BasePlanImpl& base);
    [[nodiscard]] runtime::prefix_cache::CallPlan plan_prefill(
        const PreparedPromptData& prompt, std::uint32_t frontier,
        std::span<const std::uint32_t> existing, bool taps, std::uint32_t branch = 0) const;
    [[nodiscard]] runtime::prefix_cache::CallCost call_cost() const;
    void prefix_pin(const PrefixSelection& selection);
    void prefix_unpin(const PrefixSelection& selection) noexcept;
    void prefix_activate(Lane& lane, std::uint32_t index, const PrefixSelection& selection,
                         DeviceKVPageReservation& reservation, std::uint32_t pages);
    void prefix_after_prefill_call(Lane& lane, std::uint32_t index, bool last);
    void prefix_publish(Lane& lane, std::uint32_t frontier);
    void prefix_capture(Lane& lane, std::uint32_t index, runtime::prefix_cache::SnapshotKind kind);
    [[nodiscard]] common::prefix::TieredPrefixCache::Capture prefix_capture_at(
        Lane& lane, std::uint32_t F, runtime::prefix_cache::SnapshotKind kind, bool hand_over_tail,
        DeviceKVPageLease* fresh_tail = nullptr, bool head_residual = false);
    void prefix_captured(Lane& lane, std::uint64_t id, std::uint32_t F);
    bool prefix_take_taps(Lane& lane, std::uint32_t B, std::size_t next_call, bool& boundary);
    void prefix_prompt_end_capture(Lane& lane, std::uint32_t index);
    void prefix_finish(Lane& lane, std::uint32_t index);
    void prefix_release(Lane& lane, std::uint32_t index) noexcept;
    [[nodiscard]] std::span<const cudaEvent_t> prefix_capture_wait(const Lane& lane) const noexcept;
    [[nodiscard]] std::span<const cudaEvent_t> prefix_restore_wait(const Lane& lane) const noexcept;
    void prefix_credit(std::vector<runtime::prefix_cache::MatchCandidate>& candidates) const;
    bool prefix_disk_fetch(const PreparedPromptData& prompt, std::uint32_t maximum_frontier,
                           bool allow_off_grid = false);
    bool prefix_disk_pending(const PreparedPromptData& prompt, std::uint32_t maximum_frontier,
                             bool allow_off_grid = false);

    static constexpr std::uint32_t kNoLane = UINT32_MAX;

    // ---- experts (experts.cpp)
    void create_experts(execution::ForwardExperts& experts, std::uint64_t& allocated);
    void measure_link();
    void update_prefix_cost();

    struct StreamBindings {
        offload::ExpertStream::RecordOf record_of;
        offload::ExpertStream::Hold hold;
        offload::ExpertStream::SsdReads ssd;
        bool one_allocation = true;
    };

    [[nodiscard]] StreamBindings stream_bindings() const;
    void before_call(bool decode_round);
    void enqueue_routes(std::int32_t columns);
    [[nodiscard]] bool expert_route() const noexcept;
    void set_expert_route();
    void check_device_error();
    [[nodiscard]] std::optional<ExpertCacheStats> expert_cache_stats(const Lane& lane) const;

    void diagnostic(const std::string& text, DiagnosticLevel level = DiagnosticLevel::Info) const;

    const execution::Parameters& parameters_;
    const Config& config_;
    const TextConfig& c_;
    DeviceContext& device_;
    ProgramOptions options_;
    DeviceLayout plan_;
    std::int32_t token_domain_ = 0, vocab_ = 0, hidden_ = 0, chunk_ = 0, columns_ = 0;
    std::uint32_t beside_decode_chunk_ = 0;
    double link_bytes_per_second_      = 57.5e9;

    std::vector<Lane> lanes_;
    std::uint64_t next_epoch_          = 0;
    std::uint64_t next_transaction_    = 0;
    std::uint64_t pending_transaction_ = 0;
    std::optional<std::uint32_t> transaction_lane_;
    std::optional<ResumeState> pause_;
    bool replaying_ = false;
    std::array<TokenId, kMaximumConcurrency * 16> pending_tokens_{};
    std::array<std::int32_t, kMaximumConcurrency> host_lanes_{};
    std::unique_ptr<offload::RouteTrace> trace_;

    // Device & pinned host buffers.
    DeviceBuffer window_rings_, compressor_states_, kv_backing_, io_device_, engram_device_;
    DeviceBuffer logits_, sampled_, sample_pos_, configs_, token_counts_, constraint_,
        grammar_masks_, staging_, score_hidden_, score_logits_, score_io_;
    PinnedHostBuffer io_host_{1}, engram_host_{1}, host_sampled_{1}, host_configs_{1},
        grammar_host_{1}, score_host_{1};
    PinnedHostBuffer nonfinite_flags_{sizeof(std::int32_t) * kMaximumConcurrency};
    PinnedHostBuffer device_error_{64};

    // Per-layer window ring and compressor state views for prefix capture and reset_slot.
    std::vector<std::byte*> window_ring_ptrs_;
    std::vector<std::byte*> compressor_kv_ptrs_;
    std::vector<std::byte*> compressor_score_ptrs_;
    std::vector<std::size_t> compressor_lane_bytes_;

    [[nodiscard]] std::int32_t* nonfinite_flag(std::uint32_t lane) const noexcept {
        return static_cast<std::int32_t*>(nonfinite_flags_.data()) + lane;
    }
    [[nodiscard]] std::byte* host_io() const noexcept { return static_cast<std::byte*>(io_host_.data()); }

    std::unique_ptr<EngramVolume> engram_;
    std::vector<std::uint32_t> engram_ids_;
    PinnedHostBuffer walk_engram_host_{1};

    std::unique_ptr<DeviceKVPagePool> pool_;
    std::unique_ptr<KVExecutionTablePool> tables_;
    std::unique_ptr<WorkspaceArena> work_;
    std::unique_ptr<execution::Forward> forward_;
    std::array<DecodeGraph, kMaximumConcurrency> graphs_;

    // DSpark speculative drafter state, graphs, and online auto-length cost model.
    DeviceBuffer dspark_rings_, dspark_identity_, features_, verify_records_backing_,
        dspark_device_;
    PinnedHostBuffer dspark_host_{1};
    std::vector<std::byte*> dspark_ring_ptrs_;
    std::vector<std::byte*> verify_window_kv_ptrs_;
    std::vector<std::byte*> verify_comp_kv_ptrs_;
    std::vector<std::byte*> verify_comp_score_ptrs_;
    std::unique_ptr<execution::DSpark> dspark_;
    std::array<DecodeGraph, kMaximumConcurrency> propose_graphs_;
    std::vector<DecodeGraph> verify_graphs_, context_graphs_;
    std::int32_t round_width_ = 1;
    std::int32_t proposed_k_  = 0;
    std::array<std::int32_t, kMaximumConcurrency> pending_counts_{};
    std::array<std::array<TokenId, 16>, kMaximumConcurrency> drafts_{};
    std::array<std::array<float, 16>, kMaximumConcurrency> confidence_{};
    std::vector<std::uint8_t> verify_live_;
    std::array<RoundCostModel, kMaximumConcurrency + 1> round_cost_{
        RoundCostModel{kRoundCost},         RoundCostModel{kRoundCost},
        RoundCostModel{kMultiRowRoundCost}, RoundCostModel{kMultiRowRoundCost},
        RoundCostModel{kMultiRowRoundCost}, RoundCostModel{kMultiRowRoundCost},
        RoundCostModel{kMultiRowRoundCost}, RoundCostModel{kMultiRowRoundCost},
        RoundCostModel{kMultiRowRoundCost}};
    std::array<std::uint64_t, kMaximumConcurrency + 1> batch_policy_rounds_{};
    std::array<bool, kMaximumConcurrency + 1> batch_skip_propose_{};
    std::uint64_t round_cost_logs_ = 0;

    // Centralized 3-tier prefix cache.
    std::unique_ptr<prefix::StateImageLayout> image_layout_;
    std::unique_ptr<prefix::LaneStateImage> lane_image_;
    std::unique_ptr<prefix::DeepSeekStateImageAdapter> image_adapter_;
    std::unique_ptr<common::prefix::TieredPrefixCache> prefix_;
    std::optional<common::prefix::RestoreTicket> prefetch_ticket_;
    std::optional<PrefixCacheDiskSpill> prefix_shutdown_spill_;
    std::uint64_t next_capture_ = 0;
    std::vector<DeviceBuffer> prompt_end_staging_;
    DeviceBuffer head_saved_;
    bool scoring_              = false;
    std::int32_t score_column_ = 0;
    std::int32_t head_saved_lane_ = -1;

    // Constraints & grammar masks.
    runtime::TokenMaskProvider* grammar_ = nullptr;
    std::array<std::uint64_t, kMaximumConcurrency> grammar_dead_{};
    common::ConstraintTable constraint_table_;
    std::uint64_t next_constraint_serial_ = 1;

    // Routed experts: ExpertPlacementRuntime, ExpertStream, LayerWalk, CpuMissService.
    cudaStream_t overlap_stream_ = nullptr;
    std::array<cudaEvent_t, 5> overlap_events_{};
    static constexpr std::int32_t kStreamMinColumns = 256;
    static constexpr std::uint32_t kStreamHalfMin   = 16;
    static constexpr std::uint32_t kStreamReadSlots = 1280;
    std::unique_ptr<offload::ExpertStream> expert_stream_;
    offload::ExpertResidency::FrameLease stream_lease_;
    std::size_t stream_ring_bytes_ = 0;
    offload::ExpertStream::Stats stream_at_lease_;
    LayerWalk walk_;
    offload::ExpertResidency::FrameLease walk_lease_;
    PinnedHostBuffer walk_host_{1};
    std::unique_ptr<VramBudgetSource> vram_;
    std::unique_ptr<offload::ExpertPlacementRuntime> placement_;
    offload::ExpertResidency* residency_             = nullptr;
    offload::HostExpertTier* tier_                   = nullptr;
    ops::offloaded_moe::FetchChannel* fetch_channel_ = nullptr;
    offload::VramSizing sizing_;
    std::unique_ptr<ops::offloaded_moe::CpuMissService> cpu_service_;
};

} // namespace infernix::models::deepseek_v41::detail
