#include "ops/offloaded_sparse_moe/cpu/expert_team.h"

#include <pthread.h>
#include <sched.h>
#include <stdexcept>

#if defined(__x86_64__)
#    include <immintrin.h>
#endif

namespace infernix::ops::offloaded_moe {
namespace {

inline void cpu_relax() {
#if defined(__x86_64__)
    _mm_pause();
#endif
}

void pin_current_thread(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

std::size_t xs_index(const Geometry& geometry, int job, int col) {
    return (static_cast<std::size_t>(job) * kMaxColumns + col) * geometry.gate_up_blocks();
}

std::size_t h_index(const Geometry& geometry, int job, int col) {
    return (static_cast<std::size_t>(job) * kMaxColumns + col) * geometry.h_blocks();
}

} // namespace

CpuExpertTeam::CpuExpertTeam(Options options)
    : workers_(options.workers), isa_(options.isa), max_jobs_(options.max_jobs),
      spin_iterations_(options.spin_iterations), prefetch_bytes_(options.prefetch_bytes),
      activation_(options.activation), bank_mask_(options.bank_mask), geometry_(options.geometry) {
    if (workers_ < 1 || workers_ > geometry_.h_blocks()) {
        throw std::invalid_argument("CpuExpertTeam: workers must be in [1, " +
                                    std::to_string(geometry_.h_blocks()) + "]");
    }
    if (max_jobs_ < 1) { throw std::invalid_argument("CpuExpertTeam: max_jobs must be positive"); }
    if (bank_mask_ == 0) { throw std::invalid_argument("CpuExpertTeam: empty bank_mask"); }
    if (!cpu_isa_supported(isa_)) { throw std::invalid_argument("CpuExpertTeam: unsupported CPU ISA"); }
    const bool has_nvfp4 = (bank_mask_ & bank_mask_bit(ExpertBankKind::kNvfp4)) != 0;
    const bool has_ggml  = (bank_mask_ & (bank_mask_bit(ExpertBankKind::kGgml) |
                                          bank_mask_bit(ExpertBankKind::kFp8Block))) != 0;
    const bool has_exl3  = (bank_mask_ & bank_mask_bit(ExpertBankKind::kExl3)) != 0;
    if (activation_ != ExpertActivation::kA16 &&
        (geometry_.hidden != kDefaultGeometry.hidden ||
         geometry_.intermediate != kDefaultGeometry.intermediate ||
         geometry_.swiglu_limit != 0.0F)) {
        throw std::invalid_argument(
            "CpuExpertTeam: only the A16 teams take a non-default geometry");
    }
    if ((has_ggml || has_exl3) && activation_ != ExpertActivation::kA16) {
        throw std::invalid_argument("CpuExpertTeam: GGUF/FP8/EXL3 experts take the A16 activation");
    }
    const std::size_t max_cols = static_cast<std::size_t>(max_jobs_) * kMaxColumns;
    if (has_ggml) {
        xg_.resize(max_cols * (geometry_.hidden / 32));
        hg_.resize(max_cols * (geometry_.intermediate / 32));
    }
    if (has_exl3) {
        exl3_xh_gate_.resize(max_cols * geometry_.hidden);
        exl3_xh_up_.resize(max_cols * geometry_.hidden);
        exl3_xh_down_.resize(max_cols * geometry_.intermediate);
        exl3_up_.resize(max_cols * geometry_.intermediate);
    }
    if (activation_ == ExpertActivation::kA16) {
        hv_.resize(max_cols * geometry_.intermediate);
        if (has_nvfp4 || has_ggml) {
            if (has_nvfp4) {
                x16_.resize(xs_index(geometry_, max_jobs_, 0));
                h16_.resize(h_index(geometry_, max_jobs_, 0));
            }
            h_exp_.resize(max_cols);
            std::size_t table_sz = 64;
            int log2_sz          = 6;
            while (table_sz < max_cols * 2) {
                table_sz <<= 1;
                ++log2_sz;
            }
            x_dedup_.resize(table_sz);
            x_dedup_mask_  = table_sz - 1;
            x_dedup_shift_ = 64 - log2_sz;
            unique_x_.reserve(max_cols);
            unique_x_exp_.resize(max_cols);
            col_x_id_.resize(max_cols);
        }
    } else {
        x_gate_.resize(xs_index(geometry_, max_jobs_, 0));
        x_up_.resize(xs_index(geometry_, max_jobs_, 0));
        h_.resize(h_index(geometry_, max_jobs_, 0));
    }
    round_columns_.reserve(static_cast<std::size_t>(max_jobs_) * kMaxColumns);
    a4_x_columns_.reserve(static_cast<std::size_t>(max_jobs_) * kMaxColumns * 2);
    threads_.reserve(static_cast<std::size_t>(workers_ - 1));
    for (int w = 1; w < workers_; ++w) {
        const int cpu = w < static_cast<int>(options.cpus.size()) ? options.cpus[static_cast<std::size_t>(w)] : -1;
        threads_.emplace_back([this, w, cpu] {
            if (cpu >= 0) { pin_current_thread(cpu); }
            worker_main(w);
        });
    }
}

CpuExpertTeam::~CpuExpertTeam() {
    stop_.store(true, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_release);
    epoch_.notify_all();
    for (auto& t : threads_) { t.join(); }
}

void CpuExpertTeam::barrier() {
    if (workers_ == 1) { return; }
    const std::uint32_t generation = barrier_generation_.load(std::memory_order_acquire);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == workers_) {
        arrived_.store(0, std::memory_order_relaxed);
        barrier_generation_.store(generation + 1, std::memory_order_release);
        return;
    }
    while (barrier_generation_.load(std::memory_order_acquire) == generation) { cpu_relax(); }
}

// The A16 round (design §17.3): the same item scheme as the A4 round, with x encoded under each
// column's exponent, h kept in BF16 by Phase A and encoded under its own column exponent in Phase
// A' (that exponent spans all 40 units of a column), then Phase B on the encoded h.
void CpuExpertTeam::work_a16(int w) {
    const int n_jobs = static_cast<int>(jobs_.size());
    constexpr int kRowsPerItem = 4;
    const int gate_up_blocks   = geometry_.gate_up_blocks();
    const auto column = [](int job, int col) { return static_cast<std::size_t>(job) * kMaxColumns + col; };

    // Phase 0: each unique x vector encoded once across kSlices parallel slices using its exponent
    // computed once in run().
    constexpr int kSlices  = 8;
    const int encode_items = static_cast<int>(unique_x_.size()) * kSlices;
    for (int i = next_quantize_.fetch_add(1, std::memory_order_relaxed); i < encode_items;
         i = next_quantize_.fetch_add(1, std::memory_order_relaxed)) {
        const int slice = i % kSlices, id = i / kSlices;
        const int b0 = (slice * gate_up_blocks) / kSlices;
        const int b1 = ((slice + 1) * gate_up_blocks) / kSlices;
        encode_a16_blocks(unique_x_[static_cast<std::size_t>(id)], unique_x_exp_[static_cast<std::size_t>(id)], b0, b1,
                          &x16_[static_cast<std::size_t>(id) * gate_up_blocks]);
        beat(w);
    }
    barrier();
    // Phase A: gate/up units with SwiGLU, h in BF16.
    const int unit_items = n_jobs * geometry_.h_blocks();
    for (int i = next_unit_.fetch_add(1, std::memory_order_relaxed); i < unit_items;
         i = next_unit_.fetch_add(1, std::memory_order_relaxed)) {
        const int h_blocks = geometry_.h_blocks();
        const int j = i / h_blocks, u = i % h_blocks;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const canon::A16Block* xb[kMaxColumns];
        std::uint16_t* hv[kMaxColumns];
        int x_exp[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            const int id = col_x_id_[column(j, c)];
            xb[c]        = &x16_[static_cast<std::size_t>(id) * gate_up_blocks];
            x_exp[c]     = unique_x_exp_[static_cast<std::size_t>(id)];
            hv[c]        = &hv_[column(j, c) * geometry_.intermediate];
        }
        gate_up_units_a16(isa_, job.record, job.scales, xb, x_exp, job.ncols, u, u + 1, hv, prefetch_bytes_,
                          geometry_);
        beat(w);
    }
    barrier();
    // Phase A': each column's h encoded under its exponent.
    const int h_items = static_cast<int>(round_columns_.size());
    for (int i = next_encode_h_.fetch_add(1, std::memory_order_relaxed); i < h_items;
         i = next_encode_h_.fetch_add(1, std::memory_order_relaxed)) {
        const int packed = round_columns_[static_cast<std::size_t>(i)];
        const int j = packed / kMaxColumns, c = packed % kMaxColumns;
        h_exp_[column(j, c)] = encode_a16(&hv_[column(j, c) * geometry_.intermediate],
                                          geometry_.intermediate, &h16_[h_index(geometry_, j, c)]);
        beat(w);
    }
    barrier();
    // Phase B: down row groups.
    const int row_items = n_jobs * (geometry_.down_row_groups() / kRowsPerItem);
    for (int i = next_rows_.fetch_add(1, std::memory_order_relaxed); i < row_items;
         i = next_rows_.fetch_add(1, std::memory_order_relaxed)) {
        const int rg_item = geometry_.down_row_groups() / kRowsPerItem;
        const int j = i / rg_item, rg = (i % rg_item) * kRowsPerItem;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const canon::A16Block* hb[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) { hb[c] = &h16_[h_index(geometry_, j, c)]; }
        down_rows_a16(isa_, job.record, job.scales, hb, &h_exp_[column(j, 0)], job.ncols, rg,
                      rg + kRowsPerItem, job.y, prefetch_bytes_, geometry_);
        beat(w);
    }
}

// A round of GGUF records (ggml_expert.h): each unique x encoded once across parallel slices, the
// gate/up 16-intermediate units with SwiGLU (h in BF16), each active column's h encoded under its
// exponent, then the down rows in groups of 64. Every output is an exact sum rounded once, so the
// item split changes no bit.
void CpuExpertTeam::work_ggml(int w) {
    const int n_jobs = static_cast<int>(jobs_.size());
    constexpr int kUnitSize = 16, kRowsPerItem = 64, kSlices = 8;
    const int hidden = geometry_.hidden, inter = geometry_.intermediate;
    const int kUnits = inter / kUnitSize, kRowItems = hidden / kRowsPerItem;
    const int x_slices = hidden / 32, h_slices = inter / 32;
    const auto column      = [](int job, int col) { return static_cast<std::size_t>(job) * kMaxColumns + col; };
    const int encode_items = static_cast<int>(unique_x_.size()) * kSlices;
    for (int i = next_quantize_.fetch_add(1, std::memory_order_relaxed); i < encode_items;
         i = next_quantize_.fetch_add(1, std::memory_order_relaxed)) {
        const int slice = i % kSlices, id = i / kSlices;
        const int s0 = (slice * x_slices) / kSlices;
        const int s1 = ((slice + 1) * x_slices) / kSlices;
        ggml_encode_slices(unique_x_[static_cast<std::size_t>(id)], unique_x_exp_[static_cast<std::size_t>(id)], s0,
                           s1, &xg_[static_cast<std::size_t>(id) * x_slices]);
        beat(w);
    }
    barrier();
    const int unit_items = n_jobs * kUnits;
    for (int i = next_unit_.fetch_add(1, std::memory_order_relaxed); i < unit_items;
         i = next_unit_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / kUnits, u = i % kUnits;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const CpuLimbSlice* xs[kMaxColumns];
        std::uint16_t* hv[kMaxColumns];
        int x_exp[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            const int id = col_x_id_[column(j, c)];
            xs[c]        = &xg_[static_cast<std::size_t>(id) * x_slices];
            x_exp[c]     = unique_x_exp_[static_cast<std::size_t>(id)];
            hv[c]        = &hv_[column(j, c) * inter];
        }
        ggml_gate_up(isa_, job.record, job.format, xs, x_exp, job.ncols, kUnitSize * u, kUnitSize * u + kUnitSize, hv,
                     geometry_, prefetch_bytes_);
        beat(w);
    }
    barrier();
    const int h_items = static_cast<int>(round_columns_.size());
    for (int i = next_encode_h_.fetch_add(1, std::memory_order_relaxed); i < h_items;
         i = next_encode_h_.fetch_add(1, std::memory_order_relaxed)) {
        const int packed = round_columns_[static_cast<std::size_t>(i)];
        const int j = packed / kMaxColumns, c = packed % kMaxColumns;
        h_exp_[column(j, c)] = ggml_encode_column(&hv_[column(j, c) * inter], inter, &hg_[column(j, c) * h_slices]);
        beat(w);
    }
    barrier();
    const int row_items = n_jobs * kRowItems;
    for (int i = next_rows_.fetch_add(1, std::memory_order_relaxed); i < row_items;
         i = next_rows_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / kRowItems, r = (i % kRowItems) * kRowsPerItem;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const CpuLimbSlice* hs[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) { hs[c] = &hg_[column(j, c) * h_slices]; }
        ggml_down(isa_, job.record, job.format, hs, &h_exp_[column(j, 0)], job.ncols, r, r + kRowsPerItem, job.y,
                  geometry_, prefetch_bytes_);
        beat(w);
    }
}

void CpuExpertTeam::work_exl3(int w) {
    const int n_jobs   = static_cast<int>(jobs_.size());
    const int H        = geometry_.hidden;
    const int I        = geometry_.intermediate;
    const int h_blocks = H / 128;
    const int i_blocks = I / 128;
    const auto column = [](int job, int col) { return static_cast<std::size_t>(job) * kMaxColumns + col; };

    // Phase 0: per-(job, col) input Hadamard for gate and up (sliced across 128-element blocks).
    const int kSlices       = h_blocks >= 8 ? 8 : h_blocks;
    const int xh_items      = static_cast<int>(round_columns_.size()) * 2 * kSlices;
    for (int i = next_quantize_.fetch_add(1, std::memory_order_relaxed); i < xh_items;
         i = next_quantize_.fetch_add(1, std::memory_order_relaxed)) {
        const int slice     = i % kSlices;
        const int mat_col   = i / kSlices;
        const int is_up     = mat_col & 1;
        const int packed    = round_columns_[static_cast<std::size_t>(mat_col >> 1)];
        const int j = packed / kMaxColumns, c = packed % kMaxColumns;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const auto eg = exl3::expert_geometry(job.format.gate_up, 1, static_cast<std::uint64_t>(H),
                                              static_cast<std::uint64_t>(I));
        const std::uint8_t* payload = job.record + (is_up ? eg.up_offset : 0);
        const auto* suh = reinterpret_cast<const std::uint16_t*>(payload + eg.gate.suh_offset);
        float* dst = (is_up ? exl3_xh_up_.data() : exl3_xh_gate_.data()) + column(j, c) * H;
        const int b0 = (slice * h_blocks) / kSlices;
        const int b1 = ((slice + 1) * h_blocks) / kSlices;
        exl3_input_hadamard(isa_, job.x[c], suh, b0, b1, dst);
        beat(w);
    }
    barrier();

    // Phase A: gate and up 128-row output blocks (2 * i_blocks items per job for load balance).
    const int gu_per_job = 2 * i_blocks;
    const int unit_items = n_jobs * gu_per_job;
    for (int i = next_unit_.fetch_add(1, std::memory_order_relaxed); i < unit_items;
         i = next_unit_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / gu_per_job, local = i % gu_per_job;
        const bool is_up        = local >= i_blocks;
        const int nb            = is_up ? local - i_blocks : local;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const auto eg = exl3::expert_geometry(job.format.gate_up, 1, static_cast<std::uint64_t>(H),
                                              static_cast<std::uint64_t>(I));
        const std::uint8_t* payload = job.record + (is_up ? eg.up_offset : 0);
        const float* xh_ptrs[kMaxColumns];
        std::uint16_t* out_ptrs[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            const std::size_t idx = column(j, c);
            xh_ptrs[c]            = (is_up ? exl3_xh_up_.data() : exl3_xh_gate_.data()) + idx * H;
            out_ptrs[c]           = (is_up ? exl3_up_.data() : hv_.data()) + idx * I;
        }
        exl3_matrix_blocks(isa_, job.format.gate_up, payload, I, H, xh_ptrs, job.ncols, nb, nb + 1,
                           out_ptrs, prefetch_bytes_);
        beat(w);
    }
    barrier();

    // Phase A': SwiGLU + down input Hadamard per active column.
    const int h_items = static_cast<int>(round_columns_.size());
    for (int i = next_encode_h_.fetch_add(1, std::memory_order_relaxed); i < h_items;
         i = next_encode_h_.fetch_add(1, std::memory_order_relaxed)) {
        const int packed        = round_columns_[static_cast<std::size_t>(i)];
        const int j = packed / kMaxColumns, c = packed % kMaxColumns;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const auto eg = exl3::expert_geometry(job.format.gate_up, 1, static_cast<std::uint64_t>(H),
                                              static_cast<std::uint64_t>(I));
        const auto* down_suh =
            reinterpret_cast<const std::uint16_t*>(job.record + eg.down_offset + eg.down.suh_offset);
        const std::size_t idx = column(j, c);
        exl3_swiglu_down_xh(isa_, hv_.data() + idx * I, exl3_up_.data() + idx * I, down_suh, 0,
                            i_blocks, geometry_.swiglu_limit, exl3_xh_down_.data() + idx * I);
        beat(w);
    }
    barrier();

    // Phase B: down 128-row output blocks.
    const int row_items = n_jobs * h_blocks;
    for (int i = next_rows_.fetch_add(1, std::memory_order_relaxed); i < row_items;
         i = next_rows_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / h_blocks, nb = i % h_blocks;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const auto eg = exl3::expert_geometry(job.format.down, 1, static_cast<std::uint64_t>(H),
                                              static_cast<std::uint64_t>(I));
        const std::uint8_t* payload = job.record + eg.down_offset;
        const float* xh_ptrs[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            xh_ptrs[c] = exl3_xh_down_.data() + column(j, c) * I;
        }
        exl3_matrix_blocks(isa_, job.format.down, payload, H, I, xh_ptrs, job.ncols, nb, nb + 1,
                           job.y, prefetch_bytes_);
        beat(w);
    }
}

void CpuExpertTeam::work(int w) {
    if (!jobs_.empty()) {
        switch (jobs_.front().format.kind()) {
        case ExpertBankKind::kExl3: work_exl3(w); return;
        case ExpertBankKind::kGgml:
        case ExpertBankKind::kFp8Block: work_ggml(w); return;
        case ExpertBankKind::kNvfp4:
            if (activation_ == ExpertActivation::kA16) {
                work_a16(w);
                return;
            }
            break;
        }
    }
    const int n_jobs = static_cast<int>(jobs_.size());
    constexpr int kRowsPerItem = 4; // down row groups per item

    // Phase 0: A4 of every job's columns, once for the team (gate scale, and up scale if distinct),
    // in slices of a column's blocks: one decode job is otherwise a single serial item while the
    // other workers wait at the barrier. Blocks quantize independently, so slicing changes no bit.
    constexpr int kSlices = 8, kSliceBlocks = kGateUpBlocks / kSlices;
    static_assert(kGateUpBlocks % kSlices == 0);
    const int quantize_items = static_cast<int>(a4_x_columns_.size()) * kSlices;
    for (int i = next_quantize_.fetch_add(1, std::memory_order_relaxed); i < quantize_items;
         i = next_quantize_.fetch_add(1, std::memory_order_relaxed)) {
        const int slice = i % kSlices, column_item = a4_x_columns_[static_cast<std::size_t>(i / kSlices)];
        const int j = column_item / (kMaxColumns * 2), c = (column_item / 2) % kMaxColumns, up = column_item % 2;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const std::uint16_t* x = job.x[c] + static_cast<std::size_t>(slice) * kSliceBlocks * 16;
        const std::size_t first =
            xs_index(geometry_, j, c) + static_cast<std::size_t>(slice) * kSliceBlocks;
        if (up) {
            quantize_a4(x, kSliceBlocks * 16, job.scales.input_up, &x_up_[first]);
        } else {
            quantize_a4(x, kSliceBlocks * 16, job.scales.input_gate, &x_gate_[first]);
        }
        beat(w);
    }
    barrier();
    // Phase A: gate/up 16-intermediate units with SwiGLU and A4 of their h block.
    const int unit_items = n_jobs * kHBlocks;
    for (int i = next_unit_.fetch_add(1, std::memory_order_relaxed); i < unit_items;
         i = next_unit_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / kHBlocks, u = i % kHBlocks;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const bool shared = job.scales.input_gate == job.scales.input_up;
        const canon::A4Block* xg[kMaxColumns];
        const canon::A4Block* xu[kMaxColumns];
        canon::A4Block* hb[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            xg[c] = &x_gate_[xs_index(geometry_, j, c)];
            xu[c] = shared ? xg[c] : &x_up_[xs_index(geometry_, j, c)];
            hb[c] = &h_[h_index(geometry_, j, c)];
        }
        gate_up_units(isa_, job.record, job.scales, xg, xu, job.ncols, u, u + 1, hb, prefetch_bytes_);
        beat(w);
    }
    barrier();
    // Phase B: down row groups, reading all of A4(h).
    const int row_items = n_jobs * (kDownRowGroups / kRowsPerItem);
    for (int i = next_rows_.fetch_add(1, std::memory_order_relaxed); i < row_items;
         i = next_rows_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / (kDownRowGroups / kRowsPerItem), rg = (i % (kDownRowGroups / kRowsPerItem)) * kRowsPerItem;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const canon::A4Block* hb[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) { hb[c] = &h_[h_index(geometry_, j, c)]; }
        down_rows(isa_, job.record, job.scales, hb, job.ncols, rg, rg + kRowsPerItem, job.y, prefetch_bytes_);
        beat(w);
    }
}

void CpuExpertTeam::worker_main(int w) {
    std::uint64_t seen = 0;
    for (;;) {
        std::uint64_t now = epoch_.load(std::memory_order_acquire);
        for (int i = 0; now == seen && i < spin_iterations_; ++i) {
            cpu_relax();
            now = epoch_.load(std::memory_order_acquire);
        }
        while (now == seen) {
            sleepers_.fetch_add(1, std::memory_order_acq_rel);
            epoch_.wait(seen, std::memory_order_acquire);
            sleepers_.fetch_sub(1, std::memory_order_acq_rel);
            now = epoch_.load(std::memory_order_acquire);
        }
        seen = now;
        if (stop_.load(std::memory_order_acquire)) { return; }
        work(w);
        finished_.fetch_add(1, std::memory_order_acq_rel);
    }
}

void CpuExpertTeam::run(std::span<const CpuExpertJob> jobs, CpuExpertHeartbeat heartbeat) {
    if (jobs.empty()) { return; }
    if (static_cast<int>(jobs.size()) > max_jobs_) { throw std::invalid_argument("CpuExpertTeam: too many jobs"); }
    const ExpertBankKind kind = jobs.front().format.kind();
    const bool allowed        = (bank_mask_ & bank_mask_bit(kind)) != 0;
    for (const auto& job : jobs) {
        const ExpertBankKind jk = job.format.kind();
        const bool fmt_ok       = jk == ExpertBankKind::kNvfp4
                                      ? true
                                      : (jk == ExpertBankKind::kExl3
                                             ? exl3_cpu_supported(job.format, geometry_)
                                             : ggml_cpu_supported(job.format, geometry_));
        if (job.ncols < 1 || job.ncols > kMaxColumns || !job.record || jk != kind || !allowed || !fmt_ok) {
            throw std::invalid_argument("CpuExpertTeam: invalid job");
        }
        for (int c = 0; c < job.ncols; ++c) {
            if (!job.x[c] || !job.y[c]) { throw std::invalid_argument("CpuExpertTeam: invalid job"); }
        }
    }
    jobs_      = jobs;
    heartbeat_ = heartbeat;
    // Every round's active columns (published by the epoch below; capacities reserved: no
    // allocation here). NVFP4 A16 and GGUF/FP8 rounds also deduplicate shared job.x[c] pointers and
    // compute each unique column's exponent once (EXL3 has per-expert suh and skips exponent dedup).
    round_columns_.clear();
    if (kind == ExpertBankKind::kExl3) {
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            for (int c = 0; c < jobs[j].ncols; ++c) {
                round_columns_.push_back(
                    static_cast<std::int32_t>(j * kMaxColumns + static_cast<std::size_t>(c)));
            }
        }
    } else if (activation_ == ExpertActivation::kA16) {
        if (++x_dedup_gen_ == 0) {
            for (auto& e : x_dedup_) { e.gen = 0; }
            x_dedup_gen_ = 1;
        }
        unique_x_.clear();
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            for (int c = 0; c < jobs[j].ncols; ++c) {
                const auto packed = static_cast<std::int32_t>(j * kMaxColumns + static_cast<std::size_t>(c));
                round_columns_.push_back(packed);
                const std::uint16_t* p = jobs[j].x[c];
                const std::uint64_t h =
                    static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p)) * 11400714819323198485ULL;
                std::size_t slot = static_cast<std::size_t>(h >> x_dedup_shift_) & x_dedup_mask_;
                std::int32_t id  = -1;
                for (;;) {
                    DedupEntry& e = x_dedup_[slot];
                    if (e.gen != x_dedup_gen_) {
                        id    = static_cast<std::int32_t>(unique_x_.size());
                        e.ptr = p;
                        e.gen = x_dedup_gen_;
                        e.id  = id;
                        unique_x_.push_back(p);
                        unique_x_exp_[static_cast<std::size_t>(id)] = canon::a16_column_exponent(p, geometry_.hidden);
                        break;
                    }
                    if (e.ptr == p) {
                        id = e.id;
                        break;
                    }
                    slot = (slot + 1) & x_dedup_mask_;
                }
                col_x_id_[static_cast<std::size_t>(packed)] = id;
            }
        }
    } else {
        a4_x_columns_.clear();
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const bool up = jobs[j].scales.input_up != jobs[j].scales.input_gate;
            for (int c = 0; c < jobs[j].ncols; ++c) {
                const auto packed = static_cast<std::int32_t>(j * kMaxColumns + static_cast<std::size_t>(c));
                round_columns_.push_back(packed);
                a4_x_columns_.push_back(2 * packed);
                if (up) { a4_x_columns_.push_back(2 * packed + 1); }
            }
        }
    }
    finished_.store(0, std::memory_order_relaxed);
    next_quantize_.store(0, std::memory_order_relaxed);
    next_unit_.store(0, std::memory_order_relaxed);
    next_encode_h_.store(0, std::memory_order_relaxed);
    next_rows_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_release);
    if (sleepers_.load(std::memory_order_acquire) > 0) { epoch_.notify_all(); }
    work(0);
    while (finished_.load(std::memory_order_acquire) != workers_ - 1) { cpu_relax(); }
    jobs_      = {};
    heartbeat_ = {};
}

} // namespace infernix::ops::offloaded_moe
