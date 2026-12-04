#pragma once

// Compile-time structural contract for every model family behind EngineCore / CausalScoreCore.
//
// Zero runtime overhead: all checks are C++20 concepts evaluated at compile time when a family's
// Engine backend is constructed (src/models/<family>/instance.cpp) and when EngineCore,
// CausalScoreCore, or EngineBackendFor is instantiated.

#include "infernix/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/request.h"
#include "runtime/contract/resources.h"
#include "runtime/contract/timing.h"

#include <concepts>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace infernix::runtime {

// Every ModelContract (models::<family>::RuntimeTypes) must expose these associated types.
template <class Contract>
concept ModelContractTypes = requires {
    typename Contract::Frontend;
    typename Contract::PreparedPrompt;
    typename Contract::OutputSession;
    typename Contract::PublishedOutput;
    typename Contract::RequestBasePlan;
    typename Contract::SequenceHandle;
    typename Contract::SourceCandidate;
    typename Contract::ResumeState;
    typename Contract::ExecutionUnit;
    typename Contract::ExecutionUnitKind;
    typename Contract::ContextProgress;
    typename Contract::PendingBatch;
    typename Contract::PrefillProgress;
    typename Contract::ReplayProgress;
    typename Contract::CommitResult;
    typename Contract::DiscardResult;
    typename Contract::FinishResult;
    typename Contract::AbortResult;
    typename Contract::Program;
};

// Required family Frontend surface consumed by EngineBackendFor and EngineCore.
template <class Frontend, class PreparedPrompt, class OutputSession>
concept ModelFrontendContract =
    requires(const Frontend& frontend, PromptInput input, const PreparationControl& control,
             std::vector<TokenId> token_ids, std::string_view text, const PreparedPrompt& prompt,
             const StopPolicy& stop, const OutputOptions& output,
             const ThinkingControlOptions& thinking,
             const std::optional<OutputConstraint>& constraint, const ToolChoice& tool_choice) {
        { frontend.prepare(std::move(input), control) } -> std::same_as<PreparedPrompt>;
        { frontend.prepare_tokens(std::move(token_ids), true) } -> std::same_as<PreparedPrompt>;
        { frontend.tokenize_text(text) } -> std::same_as<std::vector<TokenId>>;
        { frontend.count_tokens(std::move(input), control) } -> std::same_as<std::uint32_t>;
        { frontend.media_cache_summary() } -> std::same_as<MediaCacheSummary>;
        { frontend.sampling_defaults() } -> std::convertible_to<ModelSamplingDefaults>;
        {
            frontend.make_output_session(prompt, stop, output, thinking, constraint, tool_choice)
        } -> std::same_as<OutputSession>;
    };

// Required family Program surface consumed by EngineCore, CausalScoreCore, and
// HybridResourceManager.
template <class Contract>
concept ModelProgramContract =
    ModelContractTypes<Contract> &&
    requires(typename Contract::Program& program, const typename Contract::Program& const_program,
             typename Contract::PreparedPrompt&& prompt, const ResolvedExecutionOptions& exec_opts,
             const typename Contract::RequestBasePlan& base,
             const typename Contract::SourceCandidate& source,
             typename Contract::ResumeState* resume, typename Contract::ExecutionUnitKind unit_kind,
             typename Contract::SequenceHandle seq, std::span<const typename Contract::SequenceHandle> seqs,
             std::span<const typename Contract::ExecutionUnit> units,
             std::span<const RoundBudget> budgets, std::span<const TokenId> tokens,
             std::span<const std::optional<std::uint32_t>> splits,
             std::span<const CommitDecision> decisions,
             std::span<const typename Contract::RequestBasePlan* const> hold_queue,
             typename Contract::PendingBatch&& pending, ContextResourceUsage shortage,
             CancellationFlagView cancel, ExecutionTiming* failed_timing, TokenMaskProvider* masks,
             const ScoreOptions& score_opts) {
        // Planning and prefix cache.
        { program.plan_request(std::move(prompt), exec_opts) } -> std::same_as<typename Contract::RequestBasePlan>;
        { program.hybrid_sources(base, std::uint32_t{0}) } -> std::same_as<std::vector<typename Contract::SourceCandidate>>;
        { program.start_binding(base, LaneId{0}, source, resume, unit_kind, std::uint32_t{1}) };
        { program.poll_context(cancel) } -> std::same_as<typename Contract::ContextProgress>;
        { const_program.has_context_transaction() } -> std::convertible_to<bool>;
        { const_program.context_blocks(seq) } -> std::convertible_to<bool>;
        { program.hybrid_reclaim(shortage) } -> std::convertible_to<bool>;
        { program.hybrid_prefetch(base) } -> std::same_as<std::optional<std::uint32_t>>;
        { const_program.hybrid_prefetch_room() } -> std::convertible_to<std::uint32_t>;
        program.hybrid_hold_queue(hold_queue);
        { const_program.hybrid_cache_epoch() } -> std::convertible_to<std::uint64_t>;
        program.hybrid_stats();

        // Reservation, pause, and replay.
        { program.reserve_units(units) } -> std::same_as<ResourceReservation>;
        { const_program.recovery_pending(seq) } -> std::convertible_to<bool>;
        { program.start_pause(seq, failed_timing) } -> std::convertible_to<bool>;
        { program.advance_replay(seq, failed_timing) } -> std::same_as<typename Contract::ReplayProgress>;

        // Prefill, decode, control, commit, settlement, and offline scoring.
        { program.advance_prefill(seq, failed_timing, masks) } -> std::same_as<typename Contract::PrefillProgress>;
        { program.decode(seqs, budgets, failed_timing, masks) } -> std::same_as<typename Contract::PendingBatch>;
        {
            program.append_forced_tokens(seqs, tokens, std::uint32_t{1}, splits, failed_timing)
        } -> std::same_as<ExecutionTiming>;
        {
            program.commit(std::move(pending), decisions, CommitObservation::ReleasedRowsOnly, failed_timing)
        } -> std::same_as<typename Contract::CommitResult>;
        { program.abort_pending(std::move(pending)) } -> std::same_as<typename Contract::DiscardResult>;
        { program.finish(seq) } -> std::same_as<typename Contract::FinishResult>;
        { program.abort(seq) } -> std::same_as<typename Contract::AbortResult>;
        { program.causal_score(std::move(prompt), std::uint32_t{0}, score_opts) } -> std::same_as<ScoreResult>;

        // Cleanup and introspection.
        { program.fail_all_cleanup() } noexcept;
        { program.shutdown_cleanup() } noexcept;
        const_program.physical_usage();
        { const_program.memory_summary() } -> std::same_as<MemorySummary>;
        { program.reset_memory_peaks() } noexcept;
    };

// Mandatory family Instance contract behind EngineBackendFor / EngineCore / CausalScoreCore.
template <class Instance>
concept ModelInstanceContract =
    requires { typename Instance::ModelContract; } &&
    ModelProgramContract<typename Instance::ModelContract> &&
    ModelFrontendContract<typename Instance::ModelContract::Frontend,
                          typename Instance::ModelContract::PreparedPrompt,
                          typename Instance::ModelContract::OutputSession> &&
    requires(Instance& instance, const Instance& const_instance) {
        { instance.frontend } -> std::same_as<typename Instance::ModelContract::Frontend&>;
        { const_instance.kv_capacity_resolution } -> std::same_as<const KvCapacityResolution&>;
        { const_instance.capacity } -> std::convertible_to<std::uint32_t>;
        { *instance.program } -> std::same_as<typename Instance::ModelContract::Program&>;
    };

// ---- Explicit opt-in capabilities (zero runtime cost via if constexpr) ----

template <class Instance>
concept ExpertPlacementInstance =
    requires(Instance& instance, const Instance& const_instance,
             const ExpertPlacementSwitch& sw, const ExpertPlacementReport& report,
             const std::string& spec, std::string* str) {
        { const_instance.expert_placement_status() } -> std::same_as<ExpertPlacementReport>;
        { instance.request_expert_placement(sw, str) } -> std::convertible_to<bool>;
        { instance.export_expert_placement_csv(str, str) } -> std::convertible_to<bool>;
        { const_instance.preview_expert_placement(spec, report) } -> std::same_as<ExpertPlacementPreview>;
    };

template <class Instance>
concept PrefixDiskPersistenceInstance =
    requires(const Instance& const_instance, const EngineOptions& options) {
        { const_instance.prefix_cache_save_notice(options) } -> std::same_as<std::string>;
        { const_instance.prefix_cache_shutdown_save() } -> std::same_as<std::optional<PrefixCacheSave>>;
    };

template <class Program>
concept BackgroundPollingProgram = requires(Program& program, const Program& const_program) {
    program.background_poll();
    { const_program.background_pending() } -> std::convertible_to<bool>;
};

template <class Program>
concept MaintainableProgram = requires(Program& program) {
    program.maintain();
    program.set_maintenance_waker(std::function<void()>{});
};

template <class Program, class SequenceHandle>
concept MixedRoundProgram =
    requires(Program& program, SequenceHandle prefill, std::span<const SequenceHandle> seqs,
             std::span<const RoundBudget> budgets, TokenMaskProvider* masks) {
        { program.can_mix(prefill) } -> std::convertible_to<bool>;
        program.mixed(prefill, seqs, budgets, masks);
    };

template <class Program>
concept RecoverableProgram = requires(Program& program) {
    { program.recover_after_failure() } -> std::convertible_to<bool>;
};

template <class Program>
concept GraphStatsProgram = requires(const Program& program) {
    program.graph_execution_stats();
};

template <class Program, class SourceCandidate>
concept LaneChoosingProgram =
    requires(const Program& program, std::uint32_t free_mask, const SourceCandidate& source) {
        { program.hybrid_choose_lane(free_mask, source) } -> std::convertible_to<std::uint32_t>;
    };

} // namespace infernix::runtime
