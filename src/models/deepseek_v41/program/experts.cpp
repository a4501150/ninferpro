// Routed EXL3 expert placement runtime, staging, prefill ExpertStream, AVX-512 CPU miss engine,
// PCIe bandwidth probe, and device fault reporting for DeepSeek-V4.1.

#include "models/deepseek_v41/program/program_impl.h"

#include "core/link_probe.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <system_error>

namespace infernix::models::deepseek_v41::detail {
namespace {

constexpr std::uint32_t kMinTierSlots = 64;

} // namespace

void ProgramImpl::create_experts(execution::ForwardExperts& experts, std::uint64_t& allocated) {
    const auto& banks = parameters_.model.expert_banks();
    std::vector<const std::uint8_t*> records;
    std::vector<std::uint64_t> host_strides;
    std::uint64_t record_stride = 0;
    for (const auto& bank : banks) {
        records.push_back(reinterpret_cast<const std::uint8_t*>(bank.planes.device_records));
        host_strides.push_back(bank.planes.record_stride);
        record_stride = std::max(record_stride, bank.planes.record_stride);
    }
    if (record_stride != plan_.bytes.expert_record_stride) {
        throw std::logic_error(
            "DeepSeek-V4.1: the expert banks' largest record stride differs from the device plan");
    }

    const offload::ResolvedCpuOffload cpu_sizing = offload::resolve_cpu_offload(options_.cpu_offload);

    offload::ExpertPlacementRuntime::Options placement = options_.placement;
    placement.label              = "DeepSeek-V4.1";
    placement.geometry           = bank_geometry(c_);
    placement.stripe_artifact_id = parameters_.model.info().artifact_id;
    placement.staging_slots      = static_cast<std::uint32_t>(plan_.staging_slots);
    placement.cpu_workers        = cpu_sizing.workers;
    placement.cpu_jobs           = cpu_sizing.jobs;
    placement.chunk_columns      = static_cast<std::uint32_t>(chunk_);
    placement.min_tier_slots     = kMinTierSlots;
    placement.prefill_stream     = options_.prefill_stream;
    placement.stream_read_slots  = kStreamReadSlots;

    offload::ExpertPlacementRuntime::Hooks hooks;
    hooks.diagnostic = [this](const std::string& text, DiagnosticLevel level) {
        diagnostic(text, level);
    };
    hooks.on_tier_changed = [this](offload::HostExpertTier* tier, bool rebuilt) {
        tier_ = tier;
        if (cpu_service_ != nullptr) { cpu_service_->set_record_provider(tier); }
        if (rebuilt && expert_stream_ != nullptr) {
            StreamBindings bindings = stream_bindings();
            expert_stream_->retarget(std::move(bindings.record_of), bindings.one_allocation,
                                     std::move(bindings.hold), std::move(bindings.ssd));
        }
    };
    hooks.on_switch_settled = [this](const char* reason) {
        for (auto& rc : round_cost_) { rc.reset(); }
        batch_skip_propose_.fill(false);
        update_prefix_cost();
        if (dspark_) { diagnostic(std::string("DSpark round cost fit reset: ") + reason); }
    };
    hooks.all_lanes_idle    = [this] {
        return std::all_of(lanes_.begin(), lanes_.end(),
                           [](const Lane& l) { return l.phase == Phase::Free; });
    };
    hooks.kv_bytes = [this] { return static_cast<std::uint64_t>(plan_.kv); };

    vram_      = open_vram_budget_source(device_.device);
    placement_ = std::make_unique<offload::ExpertPlacementRuntime>(
        device_, *vram_, std::move(placement), std::move(hooks));

    allocate(staging_, plan_.staging, allocated);
    experts.staging_base  = static_cast<std::uint8_t*>(staging_.p);
    experts.staging_slots = plan_.staging_slots;
    residency_ = &placement_->create_residency(std::move(records), record_stride, columns_,
                                               std::move(host_strides));
    allocated += plan_.bytes.residency;

    CUDA_CHECK(cudaStreamCreateWithFlags(&overlap_stream_, cudaStreamNonBlocking));
    for (auto& event : overlap_events_) {
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
    experts.overlap_stream = overlap_stream_;
    experts.overlap_events = overlap_events_;

    if (const auto& store = parameters_.model.expert_store(); store.has_value()) {
        placement_->create_tier(*store);
        tier_          = placement_->tier();
        fetch_channel_ = placement_->fetch_channel();
    }

    if (options_.prefill_stream) {
        std::vector<std::uint64_t> stream_strides;
        stream_strides.reserve(banks.size());
        for (const auto& bank : banks) { stream_strides.push_back(bank.planes.record_stride); }
        StreamBindings bindings = stream_bindings();
        expert_stream_          = std::make_unique<offload::ExpertStream>(
            c_.num_hidden_layers, c_.experts, std::move(stream_strides),
            std::move(bindings.record_of), bindings.one_allocation, std::move(bindings.hold),
            std::move(bindings.ssd));
        experts.stream = expert_stream_.get();
    }

    offload::VramDemand demand;
    demand.headroom    = options_.placement.vram_headroom;
    demand.graphs      = plan_.bytes.graph_bound;
    demand.fixed       = plan_.bytes.fixed_bytes() > allocated ? plan_.bytes.fixed_bytes() - allocated : 0;
    demand.frame_bytes = residency_->frame_bytes();
    demand.max_frames  = residency_->frame_limit();
    sizing_            = placement_->start_expert_frames(demand).sizing;
    diagnostic("expert cache: " + std::to_string(sizing_.frames) + " of " +
               std::to_string(residency_->frame_limit()) + " experts in VRAM frames (" +
               std::to_string((static_cast<std::uint64_t>(sizing_.frames) * residency_->frame_bytes()) >>
                              20) +
               " MiB)");
    diagnostic("device address map: " + residency_->address_map(), DiagnosticLevel::Debug);

    measure_link();

    const offload::ResolvedCpuOffload cpu = offload::resolve_cpu_offload(options_.cpu_offload);
    diagnostic(cpu.describe());
    if (cpu.enabled()) {
        std::vector<ops::offloaded_moe::CpuMissService::Layer> layers;
        layers.reserve(banks.size());
        for (const auto& bank : banks) {
            layers.push_back({
                .records       = reinterpret_cast<const std::uint8_t*>(bank.planes.records),
                .record_stride = bank.planes.record_stride,
                .scales        = nullptr,
                .format        = {.gate_up = bank.planes.gate_up_format,
                                  .down    = bank.planes.down_format},
            });
        }
        const int decode_columns =
            std::max(ops::offloaded_moe::kMaxCpuColumns, static_cast<int>(plan_.lanes));
        cpu_service_ = std::make_unique<ops::offloaded_moe::CpuMissService>(
            std::move(layers),
            ops::offloaded_moe::CpuMissService::Options{
                .workers         = static_cast<int>(cpu.workers),
                .max_jobs        = static_cast<int>(std::min<std::uint32_t>(
                    cpu.jobs, ops::offloaded_moe::kMaxCpuJobs)),
                .max_columns     = decode_columns,
                .pcie_divisor    = 0,
                .pcie_share      = cpu.pcie_share,
                .wide_share      = cpu.wide_share,
                .wide_share_from = cpu.wide_share_from,
                .activation      = ops::offloaded_moe::ExpertActivation::kA16,
                .geometry        = {.hidden       = static_cast<int>(c_.hidden_size),
                                    .intermediate = static_cast<int>(c_.moe_intermediate),
                                    .swiglu_limit = c_.swiglu_limit},
                .records         = tier_,
            });
    }

    const offload::ExpertBankGeometry geometry = bank_geometry(c_);
    for (std::uint32_t l = 0; l < geometry.banks; ++l) {
        if (cpu_service_) { experts.cpu.push_back(cpu_service_->channel(static_cast<int>(l))); }
        experts.frame_bases.push_back(residency_->frame_base(l));
        experts.frame_pitches.push_back(residency_->frame_pitch(l));
        experts.frames.push_back(residency_->table(l));
        if (tier_) {
            experts.host_tables.push_back(residency_->record_table(l));
            experts.fetch.push_back(fetch_channel_->channel(static_cast<int>(l)));
        }
    }
    experts.route_log     = residency_->route_log();
    experts.route_stride  = residency_->route_stride();
    experts.landing       = residency_->landing_table();
    experts.landed        = residency_->landed_log();
    experts.landing_slots = static_cast<std::int32_t>(offload::ExpertResidency::kLandingSlots);
    experts.error         = static_cast<std::uint32_t*>(device_error_.data());
    experts.resident      = residency_->resident();

    placement_->warm_start_experts();
}

void ProgramImpl::measure_link() {
    double rate = options_.link_bytes_per_second;
    if (rate <= 0.0 && staging_.p != nullptr && plan_.staging > 0) {
        const void* source       = nullptr;
        std::size_t source_bytes = 0;
        if (tier_ != nullptr && tier_->pinned_slots() > 0) {
            source       = tier_->slot_bytes(0);
            source_bytes = tier_->first_chunk_bytes();
        } else {
            const auto& banks = parameters_.model.expert_banks();
            if (!banks.empty() && banks.front().planes.records != nullptr) {
                source       = banks.front().planes.records;
                source_bytes = static_cast<std::size_t>(c_.experts) * banks.front().planes.record_stride;
            }
        }
        const std::size_t probe_bytes =
            std::min({plan_.staging, source_bytes, std::size_t{128} << 20});
        if (source != nullptr && probe_bytes >= (std::size_t{1} << 20)) {
            rate = measure_h2d_bytes_per_second(source, staging_.p, probe_bytes, 3);
        }
    }
    if (rate > 0.0) {
        link_bytes_per_second_ = rate;
        char text[160];
        std::snprintf(text, sizeof(text), "PCIe link to the GPU: %.1f GB/s%s", rate / 1e9,
                      options_.link_bytes_per_second > 0.0 ? " (fixed)" : " measured");
        diagnostic(text);
    }
    update_prefix_cost();
}

void ProgramImpl::update_prefix_cost() {
    if (!options_.prefix_cache || residency_ == nullptr) { return; }
    const std::uint64_t total_keys   = residency_->frame_limit();
    const std::uint64_t resident     = std::min<std::uint64_t>(total_keys, residency_->frames());
    const std::uint64_t absent       = total_keys - resident;
    std::uint64_t total_expert_bytes = 0;
    for (const auto& bank : parameters_.model.expert_banks()) {
        total_expert_bytes += static_cast<std::uint64_t>(c_.experts) * bank.planes.record_stride;
    }
    const double non_resident_bytes =
        total_keys > 0 ? static_cast<double>(total_expert_bytes) *
                             (static_cast<double>(absent) / static_cast<double>(total_keys))
                       : 0.0;
    const double rate          = std::max(link_bytes_per_second_, 1.0e9);
    const double pass_seconds  = non_resident_bytes / rate;
    const double chunk_compute = static_cast<double>(chunk_) * options_.prefix_cost.token_seconds;
    const double excess_dma    = std::max(0.0, pass_seconds - chunk_compute);
    options_.prefix_cost.h2d_bytes_per_second = rate;
    options_.prefix_cost.chunk_seconds        = 0.04 + 0.25 * excess_dma;
    options_.prefix_span_seconds              = std::max(0.04, excess_dma);
    if (prefix_) { prefix_->index().set_cost(options_.prefix_cost); }
}

void ProgramImpl::before_call(bool decode_round) {
    residency_->before_round(device_.stream,
                             /*landing=*/decode_round && !residency_->resident() && !walk_.active,
                             /*walking=*/walk_.active);
    if (cpu_service_ && decode_round) { cpu_service_->wake(); }
    if (fetch_channel_ && tier_ && !tier_->round_open()) {
        throw std::logic_error(
            "DeepSeek-V4.1: a call reading SSD-only experts was enqueued outside the tier's round");
    }
}

void ProgramImpl::enqueue_routes(std::int32_t columns) {
    residency_->enqueue_route_download(device_.stream, columns);
}

bool ProgramImpl::expert_route() const noexcept { return residency_->every_key_ready(); }

void ProgramImpl::set_expert_route() { forward_->set_experts_resident(expert_route()); }

void ProgramImpl::check_device_error() {
    auto* word                = static_cast<volatile std::uint32_t*>(device_error_.data());
    const std::uint32_t value = *word;
    if (value == 0) { return; }
    *word = 0;
    if (cpu_service_) {
        if (const std::string why = cpu_service_->failure(); !why.empty()) {
            throw std::runtime_error("DeepSeek-V4.1: the CPU expert service stopped (" + why + ")");
        }
    }
    if (const std::string why = placement_->tier_failure(); !why.empty()) {
        throw std::runtime_error("DeepSeek-V4.1: the SSD expert tier's read agent stopped (" +
                                 why + ")");
    }
    const std::uint32_t code = value & 0xFFFFU;
    if (code == execution::kErrorTokenId) {
        throw runtime::RecoverableExecutionError(
            "DeepSeek-V4.1: a token id outside the vocabulary reached the token embedding");
    }
    const std::string what =
        code == ops::offloaded_moe::kErrorUnservedRecord
            ? "an SSD-only expert had no path to it"
            : code == ops::offloaded_moe::kErrorHostSilent
                  ? "the CPU expert service stopped answering"
                  : code == ops::offloaded_moe::kErrorFetchSilent
                        ? "the SSD expert tier's read agent stopped answering"
                        : code == ops::offloaded_moe::kErrorRowsWaitTimeout
                              ? std::string("the routed experts' down pass was not released in time")
                              : "an expert record could not be read (" +
                                    std::generic_category().message(static_cast<int>(code)) + ")";
    throw runtime::RecoverableExecutionError(
        "DeepSeek-V4.1 MoE layer " + std::to_string(value >> 16U) + ": " + what);
}

std::optional<ExpertCacheStats> ProgramImpl::expert_cache_stats(const Lane& lane) const {
    const auto& s = residency_->stats();
    const auto& a = lane.cache_at_admission;
    return ExpertCacheStats{.routed        = s.routed - a.routed,
                            .hits          = s.hits - a.hits,
                            .decode_routed = s.decode_routed - a.decode_routed,
                            .decode_hits   = s.decode_hits - a.decode_hits};
}

ProgramImpl::StreamBindings ProgramImpl::stream_bindings() const {
    StreamBindings b;
    if (tier_ == nullptr) {
        std::vector<std::pair<const std::uint8_t*, std::uint64_t>> banks;
        for (const auto& bank : parameters_.model.expert_banks()) {
            banks.emplace_back(reinterpret_cast<const std::uint8_t*>(bank.planes.device_records),
                               bank.planes.record_stride);
        }
        b.record_of = [banks = std::move(banks)](std::uint32_t layer, std::uint32_t expert) {
            return banks[layer].first + static_cast<std::size_t>(expert) * banks[layer].second;
        };
        b.one_allocation = true;
        return b;
    }
    offload::HostExpertTier* tier = tier_;
    b.record_of                   = [tier](std::uint32_t layer, std::uint32_t expert) {
        return tier->record(tier->key(layer, expert));
    };
    b.hold = [tier](std::uint32_t layer, std::uint32_t expert) {
        tier->stream_pin(tier->key(layer, expert));
    };
    b.ssd.read = [tier](std::uint32_t layer, std::uint32_t expert) {
        return tier->stream_read(tier->key(layer, expert));
    };
    b.ssd.wait       = [tier](std::int32_t slot) { return tier->stream_wait(slot); };
    b.ssd.release    = [tier](std::int32_t slot) { tier->stream_release(slot); };
    b.ssd.slots      = [tier] { return tier->stream_slots(); };
    b.one_allocation = false;
    return b;
}

void ProgramImpl::maintain() {
    if (!walk_.active) { (void)placement_->apply_placement(true); }
    placement_->maintain_expert_state();
    if (prefix_) { prefix_->poll(); }
}

} // namespace infernix::models::deepseek_v41::detail
