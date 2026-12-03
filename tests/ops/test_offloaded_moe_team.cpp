// The CPU expert worker team of offloaded_sparse_moe (docs/maintainer/qwen3_8-flash-next-design.md
// §10.3): any worker count, job mix and ISA gives the single-thread expert_forward bits, and the
// team survives many rounds with workers spinning and parking. Host-only: needs no GPU.

#include "ops/offloaded_sparse_moe/cpu/expert_team.h"
#include "ops/offloaded_moe_fixtures.h"

#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace moe      = infernix::ops::offloaded_moe;
namespace fixtures = infernix::test::offloaded_moe;

namespace {

int g_failures = 0;
bool g_quick   = false; // --quick: fewer workers and rounds, for sanitizer builds

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

struct Round {
    std::vector<fixtures::Expert> experts;
    std::vector<std::vector<std::uint16_t>> x, y, ref;
    std::vector<int> ncols;
    std::vector<moe::CpuExpertJob> jobs;
};

Round make_round(std::mt19937& rng, const std::vector<fixtures::Expert>& pool, int n_jobs,
                 moe::ExpertActivation activation = moe::ExpertActivation::kA4) {
    const bool a16 = activation == moe::ExpertActivation::kA16;
    Round r;
    for (int j = 0; j < n_jobs; ++j) {
        const int n = 1 + static_cast<int>(rng() % moe::kMaxColumns);
        r.experts.push_back(pool[rng() % pool.size()]);
        r.x.push_back(a16 ? fixtures::wide_range_activations(rng, n) : fixtures::random_activations(rng, n));
        r.y.emplace_back(static_cast<std::size_t>(n) * moe::kHidden, 0xFFFF);
        r.ref.emplace_back(static_cast<std::size_t>(n) * moe::kHidden);
        r.ncols.push_back(n);
    }
    for (int j = 0; j < n_jobs; ++j) {
        moe::CpuExpertJob job;
        job.record = r.experts[j].record.data();
        job.scales = r.experts[j].scales;
        job.ncols  = r.ncols[j];
        const std::uint16_t* xr[moe::kMaxColumns];
        std::uint16_t* yr[moe::kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            job.x[c] = xr[c] = &r.x[j][static_cast<std::size_t>(c) * moe::kHidden];
            job.y[c] = &r.y[j][static_cast<std::size_t>(c) * moe::kHidden];
            yr[c]    = &r.ref[j][static_cast<std::size_t>(c) * moe::kHidden];
        }
        const moe::CpuIsa isa = g_quick ? moe::best_cpu_isa() : moe::CpuIsa::kScalar;
        if (a16) {
            moe::expert_forward_a16(isa, job.record, job.scales, job.ncols, xr, yr);
        } else {
            moe::expert_forward(isa, job.record, job.scales, job.ncols, xr, yr);
        }
        r.jobs.push_back(job);
    }
    return r;
}

bool equal(const Round& r) {
    for (std::size_t j = 0; j < r.y.size(); ++j) {
        if (r.y[j] != r.ref[j]) { return false; }
    }
    return true;
}

void test_worker_counts() {
    std::mt19937 rng(5);
    std::vector<fixtures::Expert> pool;
    for (int i = 0; i < 4; ++i) { pool.push_back(fixtures::random_expert(rng, i == 1)); }
    const std::vector<int> counts = g_quick ? std::vector<int>{1, 3, 4} : std::vector<int>{1, 2, 3, 4, 7, 13, 40};
    for (int workers : counts) {
        moe::CpuExpertTeam team({.workers = workers, .spin_iterations = 256, .cpus = {}});
        for (int n_jobs : {1, 2, 5}) {
            Round r = make_round(rng, pool, n_jobs);
            team.run(r.jobs);
            if (!equal(r)) {
                std::fprintf(stderr, "workers %d jobs %d differ\n", workers, n_jobs);
                check(false, "team output equals expert_forward");
            }
        }
    }
}

// A16 teams (design §17.3): any worker count gives expert_forward_a16's bits.
void test_worker_counts_a16() {
    std::mt19937 rng(6);
    std::vector<fixtures::Expert> pool;
    for (int i = 0; i < 4; ++i) { pool.push_back(fixtures::random_a16_expert(rng)); }
    const std::vector<int> counts = g_quick ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 3, 5, 13, 40};
    for (int workers : counts) {
        moe::CpuExpertTeam team({.workers = workers, .spin_iterations = 256,
                                 .activation = moe::ExpertActivation::kA16, .cpus = {}});
        for (int n_jobs : {1, 3, 6}) {
            Round r = make_round(rng, pool, n_jobs, moe::ExpertActivation::kA16);
            team.run(r.jobs);
            if (!equal(r)) {
                std::fprintf(stderr, "A16 workers %d jobs %d differ\n", workers, n_jobs);
                check(false, "A16 team output equals expert_forward_a16");
            }
        }
    }
}

// A16 teams with shared x pointers across jobs and columns, including in-place buffer overwrite
// between rounds (verifying per-round deduplication never reuses a previous round's encoding).
void test_shared_x_a16() {
    std::mt19937 rng(17);
    constexpr int kJobs = 8;
    std::vector<fixtures::Expert> pool;
    for (int i = 0; i < kJobs; ++i) { pool.push_back(fixtures::random_a16_expert(rng)); }
    std::vector<std::uint16_t> x0 = fixtures::wide_range_activations(rng, 1);
    std::vector<std::uint16_t> x1 = fixtures::wide_range_activations(rng, 1);
    std::vector<std::uint16_t> x_inf = fixtures::wide_range_activations(rng, 1);
    x_inf[77] = 0x7F80; // +inf
    const std::uint16_t* shared[3] = {x0.data(), x1.data(), x_inf.data()};

    moe::CpuExpertTeam team({.workers = 8, .max_jobs = kJobs, .spin_iterations = 256,
                             .activation = moe::ExpertActivation::kA16, .cpus = {}});
    for (int round = 0; round < 3; ++round) {
        if (round > 0) {
            // Overwrite x0/x1 in place at the exact same addresses to confirm re-encoding each round.
            const auto next0 = fixtures::wide_range_activations(rng, 1);
            const auto next1 = fixtures::wide_range_activations(rng, 1);
            std::copy(next0.begin(), next0.end(), x0.begin());
            std::copy(next1.begin(), next1.end(), x1.begin());
        }
        std::vector<std::vector<std::uint16_t>> got(kJobs), want(kJobs);
        std::vector<moe::CpuExpertJob> jobs(kJobs);
        for (int j = 0; j < kJobs; ++j) {
            const int ncols = (j % 3) + 1;
            got[j].assign(static_cast<std::size_t>(ncols) * moe::kHidden, 0xFFFF);
            want[j].assign(static_cast<std::size_t>(ncols) * moe::kHidden, 0);
            auto& job  = jobs[static_cast<std::size_t>(j)];
            job.record = pool[static_cast<std::size_t>(j)].record.data();
            job.scales = pool[static_cast<std::size_t>(j)].scales;
            job.ncols  = ncols;
            const std::uint16_t* xr[moe::kMaxColumns];
            std::uint16_t* yr[moe::kMaxColumns];
            for (int c = 0; c < ncols; ++c) {
                // Intentionally share pointers across jobs AND repeat shared[0] within the same job.
                const int pick = (j == 0 && c == 1) ? 0 : ((j + c) % 3);
                job.x[c] = xr[c] = shared[pick];
                job.y[c]         = &got[j][static_cast<std::size_t>(c) * moe::kHidden];
                yr[c]            = &want[j][static_cast<std::size_t>(c) * moe::kHidden];
            }
            moe::expert_forward_a16(moe::best_cpu_isa(), job.record, job.scales, ncols, xr, yr);
        }
        team.run(jobs);
        for (int j = 0; j < kJobs; ++j) {
            if (got[j] != want[j]) {
                std::fprintf(stderr, "A16 shared-x round %d job %d differs\n", round, j);
                check(false, "A16 shared-x team output equals expert_forward_a16");
                break;
            }
        }
    }
}

void test_many_rounds_with_parking() {
    std::mt19937 rng(9);
    std::vector<fixtures::Expert> pool;
    for (int i = 0; i < 3; ++i) { pool.push_back(fixtures::random_expert(rng, false)); }
    moe::CpuExpertTeam team({.workers = 4, .spin_iterations = 64, .cpus = {}});
    int bad = 0;
    for (int round = 0; round < (g_quick ? 12 : 60); ++round) {
        Round r = make_round(rng, pool, 1 + round % 3);
        if (round % 10 == 0) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); } // workers park
        team.run(r.jobs);
        bad += equal(r) ? 0 : 1;
    }
    check(bad == 0, "every round equals expert_forward, across spinning and parked workers");
}

} // namespace

int main(int argc, char** argv) {
    g_quick = argc > 1 && std::string(argv[1]) == "--quick";
    test_worker_counts();
    test_worker_counts_a16();
    test_shared_x_a16();
    test_many_rounds_with_parking();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all offloaded_moe team checks passed\n");
    return 0;
}
