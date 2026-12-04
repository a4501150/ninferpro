// Host-to-device link probe and centralized CPU offload policy for Qwen4
// (docs/maintainer/moe-offload-design.md §5.5-§5.6).

#include "models/qwen4/program/program_impl.h"

#include <algorithm>
#include <cstdio>

namespace infernix::models::qwen4::detail {

offload::ResolvedCpuOffload ProgramImpl::resolve_cpu_offload() const {
    return offload::resolve_cpu_offload(options_.cpu_offload);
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

} // namespace infernix::models::qwen4::detail
