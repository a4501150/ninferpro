// Host-to-device link probe and centralized CPU offload policy for Qwen4Exp
// (docs/maintainer/moe-offload-design.md §5.5-§5.6).

#include "models/qwen4_exp/program/program_impl.h"

#include <algorithm>
#include <cstdio>

namespace infernix::models::qwen4_exp::detail {
namespace {

// Automatic CPU offload policy defaults for Qwen3.8-Flash-Next (docs/maintainer/qwen3_8-flash-next-design.md):
// on fast PCIe x16 links (>= 40 GB/s), 104/256 (~40.6% PCIe) peaks on Ryzen 9 9950X3D2 under UCLK 1:1
// (offloaded vram=25%,ram=75%: C=1 196.3 vs 188.6 tok/s at 85/256; C=6 326.6 tok/s); narrower PCIe x8
// links keep upstream's 85/256 narrow and 51/256 wide from 8 columns.
constexpr offload::CpuOffloadProfile kCpuOffloadProfile{
    .default_workers      = 14,
    .default_ggml_workers = 16,
    .default_jobs         = 16,
    .default_wide_from    = ops::offloaded_moe::kMaxColumns,
    .fast_nvfp4_narrow    = 104,
    .fast_nvfp4_wide      = 104,
    .fast_ggml_narrow     = 104,
    .fast_ggml_wide       = 85,
    .slow_nvfp4_narrow    = 85,
    .slow_nvfp4_wide      = 51,
    .slow_ggml_narrow     = 85,
    .slow_ggml_wide       = 64,
};

} // namespace

offload::CpuExpertFormat ProgramImpl::cpu_expert_format() const noexcept {
    const auto& bank = *parameters_.layers.front().moe.bank;
    if (bank.planes.gate_up_format == QType::NVFP4_MUL) {
        return bank.activation == ops::offloaded_moe::ExpertActivation::kA16
                   ? offload::CpuExpertFormat::Nvfp4W4A16
                   : offload::CpuExpertFormat::Nvfp4W4A4;
    }
    if (bank.planes.gate_up_format == QType::FP8_E4M3FN_B128) {
        return offload::CpuExpertFormat::Fp8Block;
    }
    return offload::CpuExpertFormat::Ggml;
}

offload::ResolvedCpuOffload ProgramImpl::resolve_cpu_offload() const {
    return offload::resolve_cpu_offload(options_.cpu_offload, kCpuOffloadProfile, cpu_expert_format(),
                                        link_bytes_per_second_);
}

void ProgramImpl::measure_link() {
    double rate               = options_.link_bytes_per_second;
    const auto& first_bank    = *parameters_.layers.front().moe.bank;
    const void* source        = first_bank.planes.records;
    std::uint64_t source_size = source != nullptr
                                    ? static_cast<std::uint64_t>(first_bank.planes.record_stride) * c_.moe.experts
                                    : 0;
    if (source == nullptr && tier_) {
        source      = tier_->slot_bytes(0);
        source_size = tier_->first_chunk_bytes();
    }
    const std::uint64_t probe_bytes = std::min(plan_.staging, source_size);
    if (rate <= 0.0 && source != nullptr && staging_.p != nullptr && probe_bytes > 0) {
        rate = measure_h2d_bytes_per_second(source, staging_.p, probe_bytes, 3);
    }
    if (rate <= 0.0) { return; } // no frames to probe with: keep the reference rate
    link_bytes_per_second_ = rate;
    update_prefix_cost();
    char text[256];
    std::snprintf(text, sizeof(text),
                  "host-to-device link: %.1f GB/s%s; decode promotes every %llu tokens; prefill CPU split up to "
                  "%d columns",
                  rate / 1e9, options_.link_bytes_per_second > 0.0 ? " (set)" : " measured",
                  static_cast<unsigned long long>(promotion_interval()),
                  options_.prefill_cpu_split ? split_columns() : 0);
    diagnostic(text, DiagnosticLevel::Debug);
    std::snprintf(text, sizeof(text), "PCIe link to the GPU: %.1f GB/s%s", rate / 1e9,
                  options_.link_bytes_per_second > 0.0 ? " (fixed)" : " measured");
    diagnostic(text);
}

void ProgramImpl::update_prefix_cost() {
    if (!options_.prefix_cache) { return; }
    const std::uint64_t total_experts =
        static_cast<std::uint64_t>(c_.num_hidden_layers) * c_.moe.experts;
    const std::uint64_t resident =
        residency_ ? std::min<std::uint64_t>(residency_->frames(), total_experts) : total_experts;
    const double non_resident_share =
        total_experts > 0
            ? static_cast<double>(total_experts - resident) / static_cast<double>(total_experts)
            : 0.0;
    const double non_resident_bytes = static_cast<double>(total_experts - resident) *
                                      static_cast<double>(plan_.bytes.expert_frame_bytes);
    const double excess_dma =
        link_bytes_per_second_ > 0.0 ? non_resident_bytes / link_bytes_per_second_ : 0.0;
    options_.prefix_cost.h2d_bytes_per_second = link_bytes_per_second_;
    options_.prefix_cost.chunk_seconds =
        0.010 + 0.1545 * non_resident_share * (kReferenceLinkBytesPerSecond / link_bytes_per_second_);
    options_.prefix_span_seconds = excess_dma;
    if (prefix_) { prefix_->index().set_cost(options_.prefix_cost); }
}

std::int32_t ProgramImpl::split_columns() const noexcept {
    const double scaled = options_.cpu_split_columns * kReferenceLinkBytesPerSecond / link_bytes_per_second_;
    return static_cast<std::int32_t>(std::min<double>(scaled, ops::offloaded_moe::kMaxCpuCallColumns));
}

} // namespace infernix::models::qwen4_exp::detail
