#include "models/deepseek_v41/instance.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/paged_kv_cache.h"
#include "core/startup.h"
#include "core/vram_budget.h"
#include "models/deepseek_v41/load.h"
#include "models/deepseek_v41/options.h"
#include "models/deepseek_v41/sampling_defaults.h"
#include "models/load_options.h"
#include "models/offload/expert_placement.h"
#include "models/offload/expert_placement_report.h"
#include "models/offload/expert_placement_startup.h"
#include "models/offload/expert_state.h"
#include "models/offload/memory_plan.h"
#include "models/registry.h"
#include "runtime/diagnostics.h"
#include "runtime/engine/engine_backend_for.h"
#include "runtime/engine/engine_options.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::runtime {
namespace {

namespace ds      = models::deepseek_v41;
namespace offload = models::offload;

constexpr std::uint64_t kProgramPinnedAllowance = 512ULL << 20;
constexpr std::uint64_t kLoadStagingBytes       = 4ULL * (64ULL << 20) + (8ULL << 20);
constexpr std::uint32_t kFewFrames              = 1024;

unsigned long long mib(std::uint64_t bytes) { return static_cast<unsigned long long>(bytes >> 20); }

void report(const EngineOptions& options, DiagnosticLevel level, const std::string& text) {
    runtime::publish_diagnostic(options.diagnostic_observer, level, "%s", text.c_str());
}

std::string device_contributors(std::uint64_t dense, const ds::ProgramDevicePlan& plan) {
    char text[360];
    std::snprintf(text, sizeof(text),
                  "dense weights %llu MiB, KV %llu, workspace %llu, expert staging %llu, state and "
                  "io %llu, draft %llu, prefix %llu, expert tables %llu",
                  mib(dense), mib(plan.kv), mib(plan.workspace), mib(plan.staging),
                  mib(plan.state + plan.io), mib(plan.draft), mib(plan.prefix),
                  mib(plan.residency));
    return text;
}

void validate(const EngineOptions& options) {
    if (options.purpose != EnginePurpose::Generation &&
        options.purpose != EnginePurpose::CausalScoring) {
        throw std::invalid_argument("DeepSeek-V4.1 serves generation and causal scoring");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }
    if (options.enable_vision) {
        throw std::invalid_argument("DeepSeek-V4.1 text-only serving does not load the vision tower");
    }
    const SpeculativeOptions& spec = options.speculative;
    if ((spec.backend != SpeculativeBackend::None && spec.backend != SpeculativeBackend::DSpark) ||
        spec.proposal_head != ProposalHead::Full || spec.ngram_draft_tokens != 0 ||
        spec.ngram_archive_bytes != 0) {
        throw std::invalid_argument(
            "DeepSeek-V4.1 serves generation with --spec none or --spec dspark (full head, no ngram)");
    }
    if (spec.backend == SpeculativeBackend::DSpark) {
        if (spec.draft_model.empty()) {
            throw std::invalid_argument("DeepSeek-V4.1 --spec dspark requires --draft-model FILE");
        }
        if (spec.draft_tokens == 0 || spec.draft_tokens > ds::kDraftTokensAuto) {
            throw std::invalid_argument(
                "DeepSeek-V4.1 --spec dspark requires --draft-tokens in [1,5] or auto");
        }
    }
    if (options.expert_tail_skip != 0) {
        throw std::invalid_argument(
            "DeepSeek-V4.1 computes every routed expert: --expert-tail-skip does not apply");
    }
}

offload::HostMemoryDemand host_demand(const EngineOptions& options, const ds::LoadPlan& plan) {
    offload::HostMemoryDemand demand;
    demand.reserve      = options.ram_headroom_bytes;
    demand.expert_banks = plan.pinned_expert_bytes();
    demand.later_pinned = kProgramPinnedAllowance;
    demand.load_staging = kLoadStagingBytes;
    demand.expert_cap =
        options.expert_ram_bytes != 0 ? std::optional(options.expert_ram_bytes) : std::nullopt;
    if (options.context_cache.enabled) {
        demand.prefix_cache = options.context_cache.host_capacity_bytes;
    }
    return demand;
}

struct ConstructedDeepSeekV41 {
    std::unique_ptr<DeepSeekV41Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

ConstructedDeepSeekV41 construct_deepseek_v41(EngineOptions& options, DeviceContext& device) {
    validate(options);
    const auto start = std::chrono::steady_clock::now();
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path);
    if (!ds::is_deepseek_v41(reader)) {
        throw std::invalid_argument("artifact is not DeepseekV41ForCausalLM");
    }
    inspect.complete();
    models::LoadOptions load         = models::load_options(options);
    auto plan                        = ds::plan_load(reader, load);
    auto vram                        = open_vram_budget_source(device.device);
    offload::HostMemoryDemand demand = host_demand(options, plan);

    ds::ProgramOptions program_options;
    program_options.max_context                 = options.max_context;
    program_options.max_concurrency             = options.max_concurrency;
    program_options.kv_capacity_tokens          = options.kv_capacity;
    program_options.causal_scoring              = options.purpose == EnginePurpose::CausalScoring;
    program_options.prefill_chunk               = options.prefill_chunk;
    program_options.prefill_chunk_beside_decode = options.prefill_chunk_beside_decode;
    program_options.prefill_stream              = options.prefill_expert_stream;
    program_options.decode_graphs               = options.use_cuda_graph;
    program_options.draft_tokens =
        options.speculative.backend == SpeculativeBackend::DSpark ? options.speculative.draft_tokens
                                                                  : 0U;
    program_options.auto_draft_length           = options.speculative.draft_tokens_auto;
    program_options.draft_min_p                 = options.speculative.draft_min_p;
    program_options.route_trace                 = options.route_trace_path;
    program_options.cpu_offload.workers         = options.cpu_expert_workers;
    program_options.cpu_offload.jobs            = options.cpu_expert_jobs;
    program_options.cpu_offload.pcie_share      = options.cpu_pcie_share;
    program_options.diagnostics                 = options.diagnostic_observer;
    program_options.engram_volume               = options.ngram_volume_path;
    if (plan.config().engram.present && program_options.engram_volume.empty()) {
        program_options.engram_volume = options.artifact_path;
        program_options.engram_volume += ".engram";
    }
    if (options.context_cache.enabled) {
        const ContextCacheOptions& cache           = options.context_cache;
        program_options.prefix_cache               = true;
        program_options.prefix_host_bytes          = cache.host_capacity_bytes;
        program_options.prefix_disk_bytes          = cache.hybrid.disk_capacity_bytes;
        program_options.prefix_save                = cache.hybrid.persistent_save;
        program_options.prefix_taps.max_new_taps   = cache.hybrid.max_new_taps;
        program_options.prefix_taps.ladder_tokens  = cache.hybrid.tap_ladder_tokens;
        program_options.prefix_taps.min_gap_tokens = cache.hybrid.tap_min_gap_tokens;
        program_options.prefix_cost.chunk_tokens   = options.prefill_chunk;
        program_options.prefix_cost.call_route_fraction =
            static_cast<double>(plan.config().text.top_k) /
            static_cast<double>(plan.config().text.experts);
        program_options.prefix_cost.token_seconds          = 5.2e-4; // measured 1.92k tok/s walk prefill
        program_options.prefix_cost.attention_pair_seconds = 1.2e-10;
        program_options.prefix_cost.h2d_bytes_per_second   = 57.5e9;
        program_options.prefix_cost.transfer_batch_seconds = 20.0e-6;
    }

    offload::ExpertPlacementRuntime::Options& experts_options = program_options.placement;
    const std::uint64_t vram_headroom                         = options.vram_headroom_bytes;
    experts_options.vram_headroom      = vram_headroom;
    experts_options.ram_headroom_bytes = options.ram_headroom_bytes;
    experts_options.expert_swap        = options.expert_swap;
    if (!options.expert_state_path.empty()) {
        experts_options.expert_state          = options.expert_state_path;
        experts_options.expert_state_identity = offload::expert_cache::artifact_identity(options.artifact_path);
    }

    const ds::ProgramDevicePlan device_plan =
        ds::Program::plan_device(program_options, plan.config(), plan.public_token_count());
    const std::uint64_t dense = plan.device_bytes();
    const auto frame_fit      = [&](const VramSnapshot& snapshot) {
        offload::VramDemand demand0;
        demand0.headroom    = vram_headroom;
        demand0.graphs      = device_plan.graph_bound;
        demand0.fixed       = dense + device_plan.fixed_bytes();
        demand0.frame_bytes = device_plan.expert_frame_bytes;
        demand0.max_frames  = device_plan.max_frames;
        return offload::size_expert_frames(snapshot, demand0);
    };

    const ds::TextConfig& text      = plan.config().text;
    const std::uint32_t layers      = text.num_hidden_layers;
    const std::uint32_t experts     = text.experts;
    const std::uint64_t keys        = static_cast<std::uint64_t>(layers) * experts;
    const offload::VramSizing probe = frame_fit(vram->query());
    const offload::StartupPlacement placement = offload::resolve_startup_placement({
        .layers           = layers,
        .experts          = experts,
        .stride           = device_plan.expert_frame_bytes,
        .expert_banks     = demand.expert_banks,
        .experts_spec     = options.experts,
        .expert_placement = options.expert_placement_path,
        .expert_ram_bytes = options.expert_ram_bytes,
        .lock_overhead    = demand.lock_overhead,
        .load_ranking = [&](std::vector<std::uint32_t>& counts, std::vector<std::uint32_t>& ranked) {
            if (!experts_options.expert_state.empty()) {
                const auto saved = offload::expert_cache::load_expert_state(
                    experts_options.expert_state, experts_options.expert_state_identity,
                    static_cast<std::uint32_t>(keys));
                if (saved.state) {
                    counts = saved.state->counts;
                    ranked = saved.state->ranked;
                }
            }
            return false;
        },
        .probe = [&](bool) -> offload::StartupPlacementInputs::Fit {
            return {.frame_bytes = probe.frame_bytes,
                    .frames      = probe.frames,
                    .max_frames  = device_plan.max_frames,
                    .fixed_bytes = device_plan.fixed_bytes()};
        },
        .report = [&](DiagnosticLevel level, const std::string& line) { report(options, level, line); },
    });
    experts_options.resident_experts     = placement.resident;
    experts_options.expert_frame_target  = placement.frame_target;
    experts_options.expert_frame_ceiling = placement.frame_ceiling;
    experts_options.expert_ram_target    = placement.ram_target;
    experts_options.expert_pinned_keys   = placement.pinned_keys;
    experts_options.expert_tier_order    = placement.tier_order;
    if (placement.tier_expert_cap) { demand.expert_cap = *placement.tier_expert_cap; }

    const auto host_snapshot = host_memory_snapshot();
    const auto ledger        = offload::plan_host_memory(host_snapshot, demand);
    report(options, DiagnosticLevel::Info, ledger.summary());
    report(options, DiagnosticLevel::Debug, ledger.describe());
    if (ledger.cap_too_large) {
        throw std::runtime_error("--expert-ram-mib asks for more Host RAM than is free or pinnable now");
    }
    const bool tier = ledger.placement == offload::ExpertPlacement::Tier;
    if (tier) {
        load.stream_experts = true;
        plan                = ds::plan_load(reader, load);
        experts_options.expert_ram_bytes =
            static_cast<std::uint64_t>(static_cast<double>(ledger.expert_ram) /
                                       (1.0 + demand.lock_overhead));
        experts_options.expert_stripe = options.expert_stripe_path;
    } else if (!options.expert_stripe_path.empty()) {
        report(options, DiagnosticLevel::Info,
               "--expert-stripe is not used: every expert fits in RAM, so none is read from disk");
    }
    plan.set_host_reserve(options.ram_headroom_bytes, demand.later_pinned);

    const VramSnapshot before = vram->query();
    const auto check          = frame_fit(before);
    if (check.frame_bytes < 0) {
        throw std::runtime_error("DeepSeek-V4.1 does not fit in device memory: " +
                                 std::to_string(mib(before.device_free)) + " MiB free; " +
                                 device_contributors(dense, device_plan) + "; reserve " +
                                 std::to_string(mib(check.reserve)) + "; headroom " +
                                 std::to_string(mib(check.headroom)));
    }
    if (check.frames < kFewFrames) {
        report(options, DiagnosticLevel::Warning,
               "decode will be slow: only " + std::to_string(check.frames) +
                   " expert frames fit in VRAM (" + std::to_string(kFewFrames) +
                   " or more recommended)");
    }

    auto model = ds::materialize_model(std::move(plan), device, &options.startup_observer);
    device.synchronize();
    const std::uint64_t after_weights = vram->query().device_free;

    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<DeepSeekV41Instance>(std::move(model), options);
    frontend_phase.complete();

    StartupPhaseScope program_phase(options.startup_observer, StartupPhase::ProgramInitialize);
    instance->program =
        std::make_unique<ds::Program>(instance->parameters, device, std::move(program_options));
    const offload::VramSizing& sizing = instance->program->vram_sizing();
    const std::uint64_t frames_bytes =
        static_cast<std::uint64_t>(sizing.frames) * device_plan.expert_frame_bytes;
    const std::uint64_t after_startup = vram->query().device_free;
    {
        const double gib = static_cast<double>(1ULL << 30);
        char summary[256];
        std::snprintf(summary, sizeof(summary),
                      "VRAM: model %.2f GiB, KV cache %.2f GiB, expert cache %u experts (%.1f GiB)",
                      static_cast<double>(dense) / gib, static_cast<double>(device_plan.kv) / gib,
                      sizing.frames, static_cast<double>(frames_bytes) / gib);
        report(options, DiagnosticLevel::Info, summary);
        char line[512];
        std::snprintf(line, sizeof(line),
                      "VRAM ledger: %llu MiB card, %llu in use before loading; %s; reserve %llu (%u "
                      "graphs); headroom %llu; expert frames %u; %llu free after startup",
                      mib(before.device_total), mib(before.device_total - before.device_free),
                      device_contributors(dense, device_plan).c_str(), mib(sizing.reserve),
                      device_plan.graph_bound, mib(sizing.headroom), sizing.frames,
                      mib(after_startup));
        report(options, DiagnosticLevel::Debug, line);
    }
    const MemorySummary memory               = instance->program->memory_summary();
    auto& resolution                         = instance->kv_capacity_resolution;
    resolution.main_page_groups              = memory.kv_capacity_page_groups;
    resolution.maximum_main_page_groups      = memory.kv_capacity_max_page_groups;
    resolution.resolved_tokens               = memory.kv_capacity;
    resolution.runtime_reservation_bytes     = device_plan.fixed_bytes() + frames_bytes;
    resolution.available_after_weights_bytes = after_weights;
    resolution.available_after_startup_bytes = after_startup;
    resolution.vram_headroom_bytes           = sizing.headroom;
    resolution.planned_slack_bytes =
        after_weights > resolution.runtime_reservation_bytes
            ? after_weights - resolution.runtime_reservation_bytes
            : 0;

    LoadSummary::PrefixCacheDisk disk;
    if (const std::filesystem::path& directory = options.context_cache.hybrid.disk_directory;
        options.context_cache.enabled && !directory.empty()) {
        const std::string expert_format = std::string(artifact::format_name(
            instance->model->expert_banks().front().planes.gate_up_format));
        const std::string signature =
            "deepseek_v41;experts=" + expert_format + ";kv=fp4_native";
        const ds::PrefixCacheDiskOpen opened = instance->program->attach_prefix_cache_disk(
            directory, hybrid_cache_fingerprint(options, signature));
        disk = LoadSummary::PrefixCacheDisk{
            .attached          = true,
            .mode              = opened.mode,
            .reset_reason      = opened.reset_reason,
            .damaged           = opened.damaged,
            .capacity_bytes    = options.context_cache.hybrid.disk_capacity_bytes,
            .blocks            = opened.blocks,
            .snapshots         = opened.snapshots,
            .dropped_blocks    = opened.dropped_blocks,
            .dropped_snapshots = opened.dropped_snapshots,
            .bytes             = opened.bytes,
            .staging_bytes     = opened.staging_bytes,
            .seconds           = opened.seconds,
        };
    }
    program_phase.complete();

    const auto& stats  = instance->model->storage_stats();
    const auto& config = instance->model->config().text;
    LoadSummary summary;
    summary.architecture =
        std::string(models::architecture_name(models::Architecture::DeepSeekV41));
    summary.model_name           = instance->model->info().name;
    summary.load_seconds         = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.read_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.device_object_count  = stats.device_object_count;
    summary.host_object_count    = stats.host_object_count;
    const std::string expert_format = std::string(artifact::format_name(
        instance->model->expert_banks().front().planes.gate_up_format));
    summary.weight_formats = {"bf16", "fp32", expert_format};
    summary.prefix_disk    = std::move(disk);

    ModelMetadata metadata;
    metadata.model_id       = instance->model->info().name;
    metadata.vocab_size     = config.vocab_size;
    metadata.embedding_size = config.hidden_size;
    metadata.native_context = config.max_position_embeddings;
    metadata.weights_id     = expert_format;
    metadata.weight_bytes   = stats.device_capacity_bytes + stats.pinned_bytes;
    return {std::move(instance), std::move(summary), std::move(metadata)};
}

} // namespace

DeepSeekV41Instance::DeepSeekV41Instance(std::unique_ptr<ds::Model> source,
                                         const EngineOptions& options)
    : model(std::move(source)), parameters(*model),
      frontend(ds::make_frontend(model->resources(),
                                 {.chat_template_path = options.chat_template_path,
                                  .sampling           = ds::default_sampling(),
                                  .max_context        = options.max_context})),
      capacity(options.max_context) {}

DeepSeekV41Instance::~DeepSeekV41Instance() = default;

ExpertPlacementReport DeepSeekV41Instance::expert_placement_status() const {
    if (!program) { return {}; }
    return offload::to_expert_placement_report(program->expert_placement_status());
}

bool DeepSeekV41Instance::request_expert_placement(const ExpertPlacementSwitch& request,
                                                   std::string* error) {
    if (!request.placement_file.empty()) {
        offload::ExpertPlacementRequest model_request;
        try {
            const auto& text = model->config().text;
            model_request    = offload::expert_placement_request_from_file(
                request.placement_file, text.num_hidden_layers, text.experts);
        } catch (const std::exception& parse) {
            if (error != nullptr) { *error = parse.what(); }
            return false;
        }
        return program->request_expert_placement(model_request, error);
    }
    if (request.vram_experts == 0) {
        if (error != nullptr) {
            *error = "the switch needs {\"vram\": N, \"ram\": M} or {\"file\": PATH}";
        }
        return false;
    }
    return program->request_expert_count(request.vram_experts, request.ram_experts, error);
}

bool DeepSeekV41Instance::export_expert_placement_csv(std::string* csv, std::string* error) {
    return program->export_expert_placement_csv(csv, error);
}

ExpertPlacementPreview
DeepSeekV41Instance::preview_expert_placement(const std::string& experts_spec,
                                              const ExpertPlacementReport& now) const {
    if (!now.supported || now.total_experts == 0) {
        throw std::invalid_argument("this model runs without the expert cache");
    }
    return offload::preview_expert_placement(experts_spec, now);
}

std::string DeepSeekV41Instance::prefix_cache_save_notice(const EngineOptions& options) const {
    const HybridPrefixCacheOptions& hybrid = options.context_cache.hybrid;
    if (!options.context_cache.enabled || hybrid.disk_directory.empty()) { return {}; }
    return (options.context_cache.host_capacity_bytes == 0
                ? "finishing the prefix cache's writes to its Disk tier in "
                : "spilling the prefix cache to its Disk tier in ") +
           hybrid.disk_directory.string();
}

std::optional<PrefixCacheSave> DeepSeekV41Instance::prefix_cache_shutdown_save() const {
    const std::optional<ds::PrefixCacheDiskSpill> spill = program->prefix_shutdown_spill();
    if (!spill) { return std::nullopt; }
    return PrefixCacheSave{.ok        = spill->ok,
                           .message   = spill->message,
                           .blocks    = spill->blocks,
                           .snapshots = spill->snapshots,
                           .bytes     = spill->bytes,
                           .seconds   = spill->seconds};
}

static_assert(ModelInstanceContract<DeepSeekV41Instance>);
static_assert(ExpertPlacementInstance<DeepSeekV41Instance>);
static_assert(PrefixDiskPersistenceInstance<DeepSeekV41Instance>);
static_assert(BackgroundPollingProgram<models::deepseek_v41::Program>);
static_assert(RecoverableProgram<models::deepseek_v41::Program>);
static_assert(LaneChoosingProgram<models::deepseek_v41::Program,
                                  models::deepseek_v41::SourceCandidate>);

ConstructedBackend construct_deepseek_v41_backend(EngineOptions& options, DeviceContext& device) {
    ConstructedDeepSeekV41 constructed = construct_deepseek_v41(options, device);
    StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
    ConstructedBackend out{.load           = std::move(constructed.load),
                           .model_metadata = std::move(constructed.model_metadata)};
    out.backend = make_engine_backend(std::move(constructed.instance), device, options);
    finalize_phase.complete();
    return out;
}

std::unique_ptr<DeepSeekV41Instance> construct_deepseek_v41_instance(const EngineOptions& options,
                                                                     DeviceContext& device) {
    EngineOptions resolved = options;
    return construct_deepseek_v41(resolved, device).instance;
}

} // namespace infernix::runtime
