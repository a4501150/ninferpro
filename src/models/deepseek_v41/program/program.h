#pragma once

// DeepSeek-V4.1-Flash Program: the Engine-facing execution contract of EngineCore over the
// HybridResourceManager surface. It owns the unified native-FP4 paged KV pool (890 B/tok),
// per-lane sliding-window rings and compressor states, CUDA Graphs for batched decode (1-8 lanes),
// centralized 3-tier prefix cache (GPU idle lanes + pinned Host RAM + optional cuFile Disk),
// incremental KV page reservation with pause/Replay, pre-call parallel O_DIRECT Engram staging,
// and the shared expert placement runtime (VRAM frames + Host RAM/SSD tier + CPU miss engine +
// prefill ExpertStream + layer-major walk).

#include "infernix/types.h"
#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/frontend/frontend.h"
#include "models/deepseek_v41/frontend/prepared_prompt.h"
#include "models/offload/cpu_offload_policy.h"
#include "models/offload/expert_placement.h"
#include "models/offload/expert_placement_runtime.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/request.h"
#include "runtime/contract/resources.h"
#include "runtime/contract/timing.h"
#include "runtime/prefix_cache/cost.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix {
struct DeviceContext;
}

namespace infernix::models::deepseek_v41 {

namespace execution {
class Parameters;
}

namespace detail {
class ProgramImpl;
struct BasePlanImpl;
struct QuoteImpl;
struct ResumeStateImpl;
struct ContractAccess;
} // namespace detail

struct PhysicalUsageSnapshot {
    runtime::ContextResourceUsage occupied;
    runtime::ContextResourceUsage capacity;
};

struct HybridPrefixCacheStats {
    std::uint32_t nodes                   = 0;
    std::uint32_t snapshots               = 0;
    std::uint32_t device_resident_blocks  = 0;
    std::uint32_t device_evictable_blocks = 0;
    std::uint32_t host_slabs              = 0;
    std::uint32_t host_free_slabs         = 0;
    std::uint64_t host_slab_bytes         = 0;
    std::uint64_t snapshot_hits           = 0;
    std::uint64_t reused_tokens           = 0;
    std::uint64_t blocks_inserted         = 0;
    std::uint64_t blocks_reattached       = 0;
    std::uint64_t blocks_duplicate        = 0;
    std::uint64_t taps_created            = 0;
    std::uint64_t taps_skipped            = 0;
    std::uint64_t prompt_end_captures     = 0;
    std::uint64_t prompt_end_gated        = 0;
    std::uint64_t prompt_end_failed       = 0;
    std::uint64_t endpoints_created       = 0;
    std::uint64_t host_image_writes       = 0;
    std::uint64_t host_block_writes       = 0;
    std::uint64_t host_image_restores     = 0;
    std::uint64_t host_block_restores     = 0;
    std::uint64_t prefetched_blocks       = 0;
    std::uint64_t host_write_bytes        = 0;
    std::uint64_t host_restore_bytes      = 0;
    std::uint64_t evicted_blocks          = 0;
    std::uint64_t host_snapshot_evictions = 0;
    std::uint64_t host_backed_evictions   = 0;
    std::uint64_t host_dead_reclaims      = 0;
    std::uint64_t unbacked_node_losses    = 0;
    std::uint32_t held_snapshots          = 0;
    std::uint64_t held_device_evictions   = 0;
    std::uint64_t held_snapshot_losses    = 0;
    std::uint64_t held_host_refusals      = 0;
    std::uint32_t disk_slots              = 0;
    std::uint32_t disk_free_slots         = 0;
    std::uint64_t disk_image_writes       = 0;
    std::uint64_t disk_block_writes       = 0;
    std::uint64_t disk_write_bytes        = 0;
    std::uint64_t disk_fetches            = 0;
    std::uint64_t disk_image_reads        = 0;
    std::uint64_t disk_block_reads        = 0;
    std::uint64_t disk_read_bytes         = 0;
    std::uint64_t disk_failures           = 0;
    std::uint64_t disk_capture_skips      = 0;
    std::uint64_t disk_spill_skips        = 0;
    std::uint64_t disk_snapshot_evictions = 0;
    std::uint64_t disk_dead_reclaims      = 0;
};

class SequenceHandle {
public:
    SequenceHandle() noexcept                                       = default;
    SequenceHandle(const SequenceHandle&) noexcept                  = default;
    SequenceHandle& operator=(const SequenceHandle&) noexcept       = default;
    friend bool operator==(SequenceHandle, SequenceHandle) noexcept = default;

private:
    const void* owner_   = nullptr;
    std::uint32_t lane_  = 0;
    std::uint64_t epoch_ = 0;

    friend struct detail::ContractAccess;
};

struct SourceCandidate {
    std::uint32_t reused_tokens = 0;
    std::shared_ptr<const detail::QuoteImpl> hybrid;
    PrefixReusePath reuse_path = PrefixReusePath::Root;
    bool from_disk             = false;
};

struct BindingReservation {
    bool reserved          = false;
    bool source_valid      = true;
    bool capacity_possible = true;
    runtime::ContextResourceUsage shortage;

    explicit operator bool() const noexcept { return reserved; }
};

class ResumeState {
public:
    ResumeState(ResumeState&&) noexcept;
    ResumeState& operator=(ResumeState&&) noexcept;
    ~ResumeState();
    ResumeState(const ResumeState&)            = delete;
    ResumeState& operator=(const ResumeState&) = delete;
    [[nodiscard]] std::uint32_t frontier() const noexcept;

private:
    explicit ResumeState(std::unique_ptr<detail::ResumeStateImpl>) noexcept;
    std::unique_ptr<detail::ResumeStateImpl> impl_;

    friend class detail::ProgramImpl;
};

enum class ExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control, Normalize };

struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;
    std::uint32_t tokens   = 0;
};

class PendingBatch {
public:
    PendingBatch() noexcept = default;

    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          transaction_(std::exchange(other.transaction_, 0)), rows_(other.rows_),
          row_count_(std::exchange(other.row_count_, 0)), tokens_(std::exchange(other.tokens_, {})),
          row_counts_(std::exchange(other.row_counts_, {})),
          row_stride_(std::exchange(other.row_stride_, 1)),
          timing_(std::exchange(other.timing_, {})), row_failures_(other.row_failures_) {}
    PendingBatch& operator=(PendingBatch&&)      = delete;
    PendingBatch(const PendingBatch&)            = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;

    [[nodiscard]] std::size_t row_count() const noexcept { return row_count_; }
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return row_counts_; }
    [[nodiscard]] std::uint32_t row_stride() const noexcept { return row_stride_; }
    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }
    [[nodiscard]] runtime::PendingRowFailure row_failure(std::size_t row) const {
        return row_failures_.at(row);
    }

private:
    const void* owner_         = nullptr;
    std::uint64_t transaction_ = 0;
    std::array<SequenceHandle, kMaximumConcurrency> rows_{};
    std::size_t row_count_ = 0;
    std::span<const TokenId> tokens_;
    std::span<const std::int32_t> row_counts_;
    std::uint32_t row_stride_ = 1;
    runtime::ExecutionTiming timing_;
    std::array<runtime::PendingRowFailure, kMaximumConcurrency> row_failures_{};

    friend struct detail::ContractAccess;
};

class RequestBasePlan {
public:
    explicit RequestBasePlan(std::unique_ptr<detail::BasePlanImpl> impl) noexcept;
    RequestBasePlan(RequestBasePlan&&) noexcept;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
    ~RequestBasePlan();
    RequestBasePlan(const RequestBasePlan&)            = delete;
    RequestBasePlan& operator=(const RequestBasePlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;

private:
    std::unique_ptr<detail::BasePlanImpl> impl_;

    friend class detail::ProgramImpl;
};

struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    bool capacity_released                = false;
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    std::optional<PromptReadout> readout;
};

struct CommitRowResult {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;

    struct SpeculativeCounters {
        std::uint64_t rounds          = 0;
        std::uint64_t drafted_tokens  = 0;
        std::uint64_t accepted_tokens = 0;
        std::uint64_t fallback_steps  = 0;
    } speculative_counters;
};

struct CommitResult {
    std::array<CommitRowResult, kMaximumConcurrency> rows{};
    std::size_t row_count = 0;
    runtime::ExecutionTiming timing;
};

struct DiscardResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    std::size_t row_count         = 0;
};

struct FinishResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::vector<ConstrainedDraw> constrained_draws;
    std::optional<ExpertCacheStats> expert_cache;
};

struct AbortResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct ReplayProgress {
    std::uint32_t processed_tokens = 0;
    bool complete                  = false;
    runtime::ExecutionTiming timing;
};

enum class ContextOperationKind : std::uint8_t { Bind, Pause };

struct ContextProgress {
    ContextOperationKind kind = ContextOperationKind::Bind;
    bool advanced             = false;
    bool complete             = false;
    bool published            = false;
    std::optional<SequenceHandle> sequence;
    std::optional<ResumeState> paused;
    bool replaying = false;
    runtime::ContextOperationCounts operations;
    std::optional<GenerationTimings> request_timings;
    SpeculativeStats request_speculative;
};

struct ProgramDevicePlan {
    std::uint64_t kv        = 0; // unified native-FP4 paged KV pool and block tables
    std::uint64_t workspace = 0; // forward and sampling arena
    std::uint64_t staging   = 0; // expert miss staging slots
    std::uint64_t state     = 0; // per-lane window rings and compressor pooling states
    std::uint64_t io        = 0; // per-call io, Engram staging, logits, sampling, constraints, scoring
    std::uint64_t draft     = 0;
    std::uint64_t prefix    = 0; // prefix cache staging slots, disk staging, saved head hiddens
    std::uint64_t residency = 0; // expert frame tables and route log
    std::uint64_t expert_record_stride = 0;
    std::uint64_t expert_frame_bytes   = 0;
    std::uint64_t prefix_slab_bytes    = 0;
    std::uint64_t prefix_image_bytes   = 0;
    std::uint32_t max_frames           = 0;
    std::uint32_t graph_bound          = 0;

    [[nodiscard]] std::uint64_t fixed_bytes() const noexcept {
        return kv + workspace + staging + state + io + draft + prefix + residency;
    }
};

struct PrefixCacheDiskOpen {
    std::string mode;
    std::string reset_reason;
    bool damaged                    = false;
    std::uint64_t blocks            = 0;
    std::uint64_t snapshots         = 0;
    std::uint64_t dropped_blocks    = 0;
    std::uint64_t dropped_snapshots = 0;
    std::uint64_t bytes             = 0;
    std::uint64_t staging_bytes     = 0;
    double seconds                  = 0.0;
};

struct PrefixCacheDiskSpill {
    bool ok = false;
    std::string message;
    std::uint64_t blocks    = 0;
    std::uint64_t snapshots = 0;
    std::uint64_t bytes     = 0;
    double seconds          = 0.0;
};

struct ProgramOptions {
    std::uint32_t max_context                 = 0;
    std::uint32_t max_concurrency             = 1;
    std::uint32_t kv_capacity_tokens          = 0;
    bool causal_scoring                       = false;
    std::uint32_t prefill_chunk               = 1024;
    std::uint32_t prefill_chunk_beside_decode = 0;
    bool prefill_stream                       = true;
    bool prefill_walk                         = true;
    bool decode_graphs                        = true;
    // DSpark speculative drafting: draft_tokens in [1, 5] enables it (0 disables).
    std::uint32_t draft_tokens                = 0;
    bool auto_draft_length                    = false;
    float draft_min_p                         = 0.0F;
    offload::CpuOffloadConfig cpu_offload;
    offload::ExpertPlacementRuntime::Options placement;
    bool prefix_cache               = false;
    std::uint64_t prefix_host_bytes = 0;
    std::uint64_t prefix_disk_bytes = 0;
    PrefixCacheSaveControl prefix_save;
    runtime::prefix_cache::TapPlannerConfig prefix_taps;
    runtime::prefix_cache::CacheCostModel prefix_cost;
    double prefix_span_seconds   = 0.0;
    double link_bytes_per_second = 0.0;
    std::filesystem::path engram_volume;
    std::filesystem::path route_trace;
    DiagnosticObserver diagnostics;
};

class Program {
public:
    Program(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options);
    ~Program() noexcept;
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    [[nodiscard]] static ProgramDevicePlan plan_device(const ProgramOptions& options,
                                                       const Config& config,
                                                       std::uint32_t public_tokens);
    [[nodiscard]] const ProgramDevicePlan& device_plan() const noexcept;

    void set_maintenance_waker(std::function<void()> waker);
    void maintain();

    [[nodiscard]] PrefixCacheDiskOpen attach_prefix_cache_disk(const std::filesystem::path& directory,
                                                               std::string_view fingerprint);
    [[nodiscard]] std::optional<PrefixCacheDiskSpill> prefix_shutdown_spill() const noexcept;
    void background_poll();
    [[nodiscard]] bool background_pending() const noexcept;

    [[nodiscard]] const offload::VramSizing& vram_sizing() const noexcept;
    using ExpertPlacementStatus = offload::ExpertPlacementStatus;
    [[nodiscard]] ExpertPlacementStatus expert_placement_status() const;
    [[nodiscard]] bool request_expert_placement(const offload::ExpertPlacementRequest& request,
                                                std::string* error = nullptr);
    [[nodiscard]] bool request_expert_count(std::uint32_t vram_experts, std::uint32_t ram_experts,
                                            std::string* error = nullptr);
    [[nodiscard]] bool export_expert_placement_csv(std::string* csv, std::string* error = nullptr);

    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&& prompt,
                                               const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] bool isolated_request_feasible(const RequestBasePlan& base) const noexcept;

    [[nodiscard]] std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan& base,
                                                              std::uint32_t maximum_frontier);
    [[nodiscard]] std::uint32_t hybrid_choose_lane(std::uint32_t free_mask,
                                                   const SourceCandidate& source) const noexcept;
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan& base,
                                                   runtime::LaneId lane,
                                                   const SourceCandidate& source,
                                                   ResumeState* resume           = nullptr,
                                                   ExecutionUnitKind resume_kind = ExecutionUnitKind::Decode,
                                                   std::uint32_t resume_tokens   = 1);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView cancellation);
    [[nodiscard]] bool has_context_transaction() const noexcept;
    [[nodiscard]] bool context_blocks(SequenceHandle sequence) const noexcept;
    [[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage shortage);
    [[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan& base);
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept;
    void hybrid_hold_queue(std::span<const RequestBasePlan* const> queue);
    [[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept;
    [[nodiscard]] HybridPrefixCacheStats hybrid_stats() const noexcept;

    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units);
    void release_units(std::span<const SequenceHandle>) noexcept {}
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept { return false; }

    [[nodiscard]] bool start_pause(SequenceHandle sequence,
                                   runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle sequence,
                                                runtime::ExecutionTiming* = nullptr);

    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence,
                                                  runtime::ExecutionTiming* failed_timing = nullptr,
                                                  runtime::TokenMaskProvider* masks       = nullptr);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed_timing = nullptr,
                                      runtime::TokenMaskProvider* masks       = nullptr);
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] CommitResult commit(PendingBatch&& pending,
                                      std::span<const runtime::CommitDecision> decisions,
                                      runtime::CommitObservation observation = runtime::CommitObservation::AllRows,
                                      runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;

    void fail_all_cleanup() noexcept;
    [[nodiscard]] bool recover_after_failure() noexcept;
    void shutdown_cleanup() noexcept;

    [[nodiscard]] ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first_target,
                                           const ScoreOptions& options);

    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept {}
    void set_fork_experts(bool enable) noexcept;

private:
    std::unique_ptr<detail::ProgramImpl> impl_;
};

struct RuntimeTypes {
    using Frontend          = deepseek_v41::Frontend;
    using PreparedPrompt    = deepseek_v41::PreparedPrompt;
    using OutputSession     = deepseek_v41::OutputSession;
    using PublishedOutput   = deepseek_v41::PublishedOutput;
    using RequestBasePlan   = deepseek_v41::RequestBasePlan;
    using SequenceHandle    = deepseek_v41::SequenceHandle;
    using SourceCandidate   = deepseek_v41::SourceCandidate;
    using ResumeState       = deepseek_v41::ResumeState;
    using ExecutionUnit     = deepseek_v41::ExecutionUnit;
    using ExecutionUnitKind = deepseek_v41::ExecutionUnitKind;
    using ContextProgress   = deepseek_v41::ContextProgress;
    using PendingBatch      = deepseek_v41::PendingBatch;
    using PrefillProgress   = deepseek_v41::PrefillProgress;
    using ReplayProgress    = deepseek_v41::ReplayProgress;
    using CommitResult      = deepseek_v41::CommitResult;
    using DiscardResult     = deepseek_v41::DiscardResult;
    using FinishResult      = deepseek_v41::FinishResult;
    using AbortResult       = deepseek_v41::AbortResult;
    using Program           = deepseek_v41::Program;
};

} // namespace infernix::models::deepseek_v41
