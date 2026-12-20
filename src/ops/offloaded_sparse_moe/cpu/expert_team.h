#pragma once

// The CPU expert engine's worker team (docs/maintainer/moe-offload-design.md §5.3).
//
// A round runs phases separated by barriers, each handing out work through an atomic counter so
// that faster cores (P-cores on hybrid CPUs) take more of it: A4 quantization (A16 encoding) of every
// job's columns, the gate/up 16-intermediate units with SwiGLU and A4 of h (A16: h in BF16, then its
// encoding in a phase of its own, since h's column exponent spans all units), then the down row
// groups. Sums are exact int64, so the output bits do not depend on N, the ISA, which worker took
// which item, or the order in which workers finish; they equal expert_forward's (A16:
// expert_forward_a16's).
//
// The calling thread is worker 0 and starts computing at once. Idle workers spin for a bounded
// time, then park on a futex (std::atomic::wait).

#include "ops/offloaded_sparse_moe/cpu/exl3_expert.h"
#include "ops/offloaded_sparse_moe/cpu/ggml_expert.h"
#include "ops/offloaded_sparse_moe/cpu/w4a16_expert.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

namespace infernix::ops::offloaded_moe {

struct CpuExpertJob {
    const std::uint8_t* record = nullptr;
    ExpertScales scales{};
    ExpertFormat format{};                  // bank format (kNvfp4 default; scales unused otherwise)
    int ncols = 0;                          // 1..kMaxColumns
    const std::uint16_t* x[kMaxColumns]{};  // BF16 [kHidden] per column
    std::uint16_t* y[kMaxColumns]{};        // BF16 [kHidden] per column
};

// A liveness word the device watches (CpuMissService's heartbeat) and its writer's counter. At
// namespace scope: a struct nested in CpuExpertTeam cannot carry default member initializers and
// also be the braced default argument of a CpuExpertTeam member (its initializers are parsed only
// once the enclosing class is complete; GCC bug 96645, and Clang rejects it the same way).
struct CpuExpertHeartbeat {
    volatile std::uint32_t* word = nullptr;
    std::uint32_t* count         = nullptr;
};

class CpuExpertTeam {
public:
    struct Options {
        int workers         = 1;  // including the calling thread
        CpuIsa isa          = best_cpu_isa();
        int max_jobs        = 16; // per round
        int spin_iterations = 1 << 16; // pause-loop iterations before parking
        int prefetch_bytes  = kDefaultPrefetchBytes; // calibrated on the target (§18.1)
        ExpertActivation activation = ExpertActivation::kA4; // of every job's expert
        // Bitmask of ExpertBankKind values this team allocates scratch for (defaults to NVFP4).
        std::uint8_t bank_mask = bank_mask_bit(ExpertBankKind::kNvfp4);
        std::vector<int> cpus;         // optional: CPU of worker i (worker 0 is the caller, not pinned)
        // The record geometry of every job (expert_layout.h); A4 jobs are the default geometry's.
        Geometry geometry = kDefaultGeometry;
    };

    explicit CpuExpertTeam(Options options);
    ~CpuExpertTeam();
    CpuExpertTeam(const CpuExpertTeam&)            = delete;
    CpuExpertTeam& operator=(const CpuExpertTeam&) = delete;

    // Computes every job; returns when all outputs are written. Not reentrant. The calling thread
    // advances `heartbeat` after each item it completes, so a long round stays alive to the device
    // while a hung worker (worker 0 then waits at a barrier) still stops it.
    void run(std::span<const CpuExpertJob> jobs, CpuExpertHeartbeat heartbeat = {});

    [[nodiscard]] int workers() const { return workers_; }
    [[nodiscard]] CpuIsa isa() const { return isa_; }
    [[nodiscard]] ExpertActivation activation() const { return activation_; }

private:

    void worker_main(int w);
    void work(int w);
    void work_a16(int w);
    void work_ggml(int w);
    void work_exl3(int w);
    void barrier();
    // Worker 0's beat after an item.
    void beat(int w) const {
        if (w == 0 && heartbeat_.word != nullptr) { *heartbeat_.word = ++*heartbeat_.count; }
    }

    int workers_;
    CpuIsa isa_;
    int max_jobs_;
    int spin_iterations_;
    int prefetch_bytes_;
    std::vector<canon::A4Block> x_gate_; // [job][col][kGateUpBlocks]
    std::vector<canon::A4Block> x_up_;
    std::vector<canon::A4Block> h_; // [job][col][kHBlocks], shared between the phases
    std::vector<canon::A16Block> x16_; // A16 jobs: [unique_x][kGateUpBlocks]
    std::vector<canon::A16Block> h16_; // A16 jobs: [job][col][kHBlocks]
    std::vector<std::uint16_t> hv_;    // A16 jobs: BF16 h [job][col][kIntermediate]
    std::vector<int> h_exp_;           // A16/ggml jobs: h column exponents [job][col]
    std::vector<CpuLimbSlice> xg_, hg_; // ggml jobs: [unique_x][x_slices], [job][col][h_slices]
    std::vector<float> exl3_xh_gate_;   // EXL3 jobs: [job][col][H]
    std::vector<float> exl3_xh_up_;     // EXL3 jobs: [job][col][H]
    std::vector<float> exl3_xh_down_;   // EXL3 jobs: [job][col][I]
    std::vector<std::uint16_t> exl3_up_; // EXL3 jobs: BF16 up [job][col][I] (gate lives in hv_)
    ExpertActivation activation_;
    std::uint8_t bank_mask_ = bank_mask_bit(ExpertBankKind::kNvfp4);
    Geometry geometry_      = kDefaultGeometry;
    std::span<const CpuExpertJob> jobs_;
    CpuExpertHeartbeat heartbeat_;
    // Every round's per-column phases hand out only the round's real columns (set by run()): every
    // column as job * kMaxColumns + col, and the A4 round's x encodes as
    // (job * kMaxColumns + col) * 2 + up (up only for an expert whose up input scale differs from
    // its gate's). Walking every job's kMaxColumns slots instead took a contended counter increment
    // per empty slot (a one-column job used 8 of the A4 round's 128).
    std::vector<std::int32_t> round_columns_, a4_x_columns_;
    // Generation-stamped pointer table deduplicating job.x[c] across jobs for A16 and GGUF rounds
    // (whose x encoding depends only on the activation vector, not per-expert scales).
    struct DedupEntry {
        const std::uint16_t* ptr = nullptr;
        std::uint32_t gen        = 0;
        std::int32_t id          = 0;
    };
    std::vector<DedupEntry> x_dedup_;
    std::size_t x_dedup_mask_  = 0;
    int x_dedup_shift_         = 0;
    std::uint32_t x_dedup_gen_ = 0;
    std::vector<const std::uint16_t*> unique_x_;
    std::vector<int> unique_x_exp_;
    std::vector<std::int32_t> col_x_id_; // [job * kMaxColumns + col] -> index into unique_x_

    alignas(64) std::atomic<std::uint64_t> epoch_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    alignas(64) std::atomic<int> arrived_{0};
    alignas(64) std::atomic<std::uint32_t> barrier_generation_{0};
    alignas(64) std::atomic<int> finished_{0};
    alignas(64) std::atomic<int> next_quantize_{0};
    alignas(64) std::atomic<int> next_unit_{0};
    alignas(64) std::atomic<int> next_encode_h_{0};
    alignas(64) std::atomic<int> next_rows_{0};
    alignas(64) std::atomic<bool> stop_{false};
    std::vector<std::thread> threads_;
};

} // namespace infernix::ops::offloaded_moe
