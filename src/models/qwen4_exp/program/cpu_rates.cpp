// The CPU expert team's rates (docs/maintainer/moe-offload-design.md §5.5): measured at
// startup, for the configured workers, so the decode miss split and the prefill CPU split follow the
// machine's CPU as they follow its link. A temporary team of the service's size computes rounds of jobs
// on real records from the pinned banks, or the SSD tier's RAM copies (across layers, past the
// last-level cache, as misses are) while
// the link copies records into the staging slots, since the GPU staging's DRAM reads compete with the
// CPU's: one-column jobs (memory-bound: experts per second, decode's misses and the split's per-expert
// cost) and kNarrowColumns-column jobs (the narrow route's widest: expert columns per second, the
// split's per-column cost). Three batches of each, the best counts; about 60 ms a reading.
//
// The rates hold for the whole session, so they are taken on a quiet machine: an attempt during
// which other processes used kQuietShare or more of the CPU (another program's build, a virus scan)
// is repeated after a pause, for up to kRetryBudget, and the best rates of the attempts stand. With
// every core loaded by another program the team reads about half its rate (i9-13900K, 6 workers:
// ~10,500 against ~19,500 experts/s on synthetic records), which turned the decode divisor from 3
// to 2 and slowed decode by a fifth for the whole session. Memory is also slow for some seconds
// after the banks' load or the tier's fill, or after another process frees tens of GiB, so the
// readings repeat until they settle (cpu_rates.h settle_cpu_rates; measure_cpu_rate_settled).

#include "models/qwen4_exp/program/program_impl.h"

#include "core/host_load.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace infernix::models::qwen4_exp::detail {
namespace {

constexpr int kRateJobs   = 16;  // jobs per round, as cpu_expert_jobs' default
constexpr int kRounds     = 8;   // timed rounds per batch: 128 records, about 0.35 GiB
constexpr int kRepeats    = 3;   // batches per width, on distinct records
constexpr int kLoadCopies = 150; // records the link copies during a batch (~15 ms at 27.5 GB/s)
constexpr int kNarrowColumns = ops::offloaded_moe::kMaxCpuColumns; // the split's widest CPU job
// Other processes' share of the CPU under which an attempt stands, the pause between attempts and
// the time to keep trying: the busy-host readings that set the bound, and how far low readings move
// the decode divisor, are MoE offload design §5.5.
constexpr double kQuietShare = 0.25;
constexpr auto kRetryPause   = std::chrono::milliseconds(500);
constexpr auto kRetryBudget  = std::chrono::seconds(20);

} // namespace

std::optional<CpuRateReading> ProgramImpl::measure_cpu_rate(std::uint64_t record_stride) {
    namespace moe      = ops::offloaded_moe;
    const auto& layers = parameters_.layers;
    const auto L       = static_cast<std::uint32_t>(layers.size());
    const auto E       = c_.moe.experts;
    CpuRateReading reading;
    // The records the jobs read: the pinned banks, or the SSD tier's RAM copies once it is filled.
    const auto record_of = [&](std::uint32_t layer, std::uint32_t expert) -> const std::uint8_t* {
        const auto& bank = *layers[layer].moe.bank;
        if (bank.planes.records != nullptr) {
            return reinterpret_cast<const std::uint8_t*>(bank.planes.records) +
                   static_cast<std::uint64_t>(expert) * bank.planes.record_stride;
        }
        return tier_ ? tier_->record(tier_->key(layer, expert)) : nullptr;
    };
    std::vector<std::vector<std::uint32_t>> held(L); // per layer, the experts with a host copy
    bool measured = L > 0;
    int attempts = 0;
    bool quiet   = true;
    double first_share = 0.0, last_share = 0.0; // other processes' CPU share in the first and last attempt
    for (std::uint32_t l = 0; l < L && measured; ++l) {
        for (std::uint32_t e = 0; e < E; ++e) {
            if (record_of(l, e) != nullptr) { held[l].push_back(e); }
        }
        measured = !held[l].empty();
    }
    if (measured) {
        moe::CpuExpertTeam team({.workers    = static_cast<int>(cpu_workers()),
                                 .max_jobs   = kRateJobs,
                                 .activation = layers.front().moe.bank->activation,
                                 .ggml       = ggml_format(*layers.front().moe.bank).valid()});
        std::vector<std::uint16_t> x(static_cast<std::size_t>(moe::kHidden) * kNarrowColumns);
        std::vector<std::uint16_t> y(static_cast<std::size_t>(moe::kHidden) * kRateJobs * kNarrowColumns);
        for (std::size_t i = 0; i < x.size(); ++i) { x[i] = static_cast<std::uint16_t>(0x3C00U + (i * 7919U) % 640U); }
        std::vector<moe::CpuExpertJob> jobs(kRateJobs);
        const auto fill = [&](int round, int columns) {
            for (int k = 0; k < kRateJobs; ++k) {
                const std::uint32_t layer = static_cast<std::uint32_t>(round * kRateJobs + k) % L;
                const auto& bank          = *layers[layer].moe.bank;
                const auto& experts       = held[layer];
                const std::uint32_t expert =
                    experts[(static_cast<std::uint32_t>(round) * 131U + static_cast<std::uint32_t>(k) * 37U) % experts.size()];
                auto& job  = jobs[static_cast<std::size_t>(k)];
                job.record = record_of(layer, expert);
                job.ggml   = ggml_format(bank);
                job.scales = job.ggml.valid() ? moe::ExpertScales{} : bank.scales[expert];
                job.ncols  = columns;
                for (int c = 0; c < columns; ++c) {
                    job.x[c] = x.data() + static_cast<std::size_t>(c) * moe::kHidden;
                    job.y[c] = y.data() + (static_cast<std::size_t>(k) * kNarrowColumns + c) * moe::kHidden;
                }
            }
        };
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const std::uint64_t source_stride = layers.front().moe.bank->planes.record_stride; // ≤ the staging pitch
        // Jobs per second at `columns` columns: the best of kRepeats timed batches, as the link probe
        // takes its best (a batch another process slowed would otherwise move the splits between
        // startups). Each width's batches use their own records.
        const auto rate = [&](int columns, int first_round) {
            fill(first_round + kRepeats * kRounds, columns); // warm-up round
            team.run(jobs);
            double best = 0.0;
            for (int repeat = 0; repeat < kRepeats; ++repeat) {
                for (int i = 0; i < kLoadCopies; ++i) {
                    const auto& first = held.front();
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(staging_.p) + (i % kStagingSlots) * record_stride,
                                               record_of(0, first[static_cast<std::size_t>(i) % first.size()]),
                                               source_stride, cudaMemcpyHostToDevice, stream));
                }
                const auto start = std::chrono::steady_clock::now();
                for (int r = 0; r < kRounds; ++r) {
                    fill(first_round + repeat * kRounds + r, columns);
                    team.run(jobs);
                }
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                best = std::max(best, kRounds * kRateJobs / seconds);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            return best;
        };
        // Attempts until one runs while other processes leave the CPU quiet, or the budget is spent.
        const auto began = std::chrono::steady_clock::now();
        for (;;) {
            const HostCpuTimes before = host_cpu_times();
            const double experts      = rate(1, 0);
            const double columns      = rate(kNarrowColumns, (kRepeats + 1) * kRounds) * kNarrowColumns;
            const double others       = other_process_cpu_share(before, host_cpu_times());
            if (attempts == 0) { first_share = others; }
            last_share = others;
            ++attempts;
            reading.experts = std::max(reading.experts, experts);
            reading.columns = std::max(reading.columns, columns);
            quiet           = others < kQuietShare;
            if (quiet || std::chrono::steady_clock::now() - began >= kRetryBudget) { break; }
            std::this_thread::sleep_for(kRetryPause);
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        reading.note = tier_ ? "measured on the SSD tier's RAM copies" : "measured";
        char share[160];
        if (attempts > 1) {
            std::snprintf(share, sizeof(share), " after %d attempts: other processes used %.0f %% of the CPU at first, %.0f %% last",
                          attempts, 100.0 * first_share, 100.0 * last_share);
        } else {
            std::snprintf(share, sizeof(share), "; other processes used %.0f %% of the CPU", 100.0 * last_share);
        }
        reading.note += share;
        reading.busy_share = quiet ? -1.0 : last_share;
    }
    return measured ? std::optional(reading) : std::nullopt;
}

// The settled rates (cpu_rates.h settle_cpu_rates) the decode miss split and the prefill CPU split
// take, and their report.
void ProgramImpl::measure_cpu_rate_settled(std::uint64_t record_stride) {
    const SettledCpuRates rates = settle_cpu_rates([&] { return measure_cpu_rate(record_stride); });
    const bool measured         = !rates.readings.empty();
    if (measured) {
        cpu_expert_rate_ = rates.experts;
        cpu_column_rate_ = rates.columns;
    }
    const std::string how =
        measured ? rates.note + rates.readings_text() : "reference: no expert records in RAM yet";
    // The split the channels take: the share form names its fixed shares, the divisor rule its d,
    // and the wide share its threshold.
    char kept[160];
    if (const int share = pcie_share(); share > 0) {
        std::snprintf(kept, sizeof(kept), "%d/256", share);
    } else {
        std::snprintf(kept, sizeof(kept), "1/%d", pcie_divisor());
    }
    if (const auto [wide_share, wide_from] = wide_link_share(); wide_from > 0) {
        const std::size_t used = std::strlen(kept);
        std::snprintf(kept + used, sizeof(kept) - used, ", %d/256 from %d columns", wide_share, wide_from);
    }
    char text[512];
    std::snprintf(text, sizeof(text),
                  "CPU expert team: %u workers, %.0f experts/s and %.0f expert columns/s (%s); decode misses kept on "
                  "the link: %s",
                  cpu_workers(), cpu_expert_rate_, cpu_column_rate_, how.c_str(), kept);
    diagnostic(text, DiagnosticLevel::Debug);
    if (measured && rates.busy_share >= 0.0) {
        diagnostic("the CPU expert team's rates were measured while other processes kept the CPU busy (" +
                       std::to_string(static_cast<int>(100.0 * rates.busy_share + 0.5)) +
                       " %); the decode miss split follows them for this session and may leave decode slower; "
                       "start the engine when the machine is quieter",
                   DiagnosticLevel::Warning);
    }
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

int ProgramImpl::pcie_divisor() const noexcept {
    if (options_.cpu_pcie_divisor > 0) { return options_.cpu_pcie_divisor; }
    const double record_seconds =
        static_cast<double>(parameters_.layers.front().moe.bank->planes.record_stride) / link_bytes_per_second_;
    return std::max(1, static_cast<int>(std::floor(1.65 + cpu_expert_rate() * record_seconds)));
}

int ProgramImpl::pcie_share() const noexcept {
    if (options_.cpu_pcie_divisor > 0) { return 0; }
    const auto& bank = *parameters_.layers.front().moe.bank;
    if (bank.activation != ops::offloaded_moe::ExpertActivation::kA16 ||
        bank.planes.gate_up_format != QType::NVFP4_MUL) {
        return 0;
    }
    return link_bytes_per_second_ >= kFastLinkThresholdBytesPerSecond ? kDecodeLinkShare256
                                                                      : kDecodeLinkShareX8256;
}

std::pair<std::int32_t, std::int32_t> ProgramImpl::wide_link_share() const {
    if (options_.cpu_pcie_divisor > 0 ||
        parameters_.layers.front().moe.bank->planes.gate_up_format != QType::NVFP4_MUL) {
        return {0, 0};
    }
    const std::int32_t share = link_bytes_per_second_ >= kFastLinkThresholdBytesPerSecond
                                   ? kWideLinkShare256
                                   : kWideLinkShareX8256;
    return {share, ops::offloaded_moe::kMaxColumns};
}

int ProgramImpl::one_column_divisor() const noexcept {
    const bool speculative = mtp_k_ > 0 || options_.ngram_draft_tokens > 0;
    return c_.ggml_weights && !speculative && options_.cpu_pcie_divisor == 0 ? 1 : 0;
}

std::int32_t ProgramImpl::split_columns() const noexcept {
    const double scaled = options_.cpu_split_columns * kReferenceLinkBytesPerSecond / link_bytes_per_second_;
    return static_cast<std::int32_t>(std::min<double>(scaled, ops::offloaded_moe::kMaxCpuCallColumns));
}

} // namespace infernix::models::qwen4_exp::detail
