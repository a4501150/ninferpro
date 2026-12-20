// Independent FP64 oracle tests for low_rank_transition_sample (include/infernix/ops/low_rank_transition_head.h):
//   - Sequential K-step first-order low-rank vocabulary transition + top-16 candidate sampling
//   - FP32 scalar confidence head over unnormalized [hidden; w1[prev]]
//   - R == 256 fast path and non-256 generic path, B in {1, 2, 4, 6, 8}, full vocab 129280
//   - Greedy + stochastic (temperature, top_k, min_p, top_p) + lower-id tie-breaking
//   - token_domain < vocab_stride exclusion, determinism, guard checks, CUDA Graph capture/replay

#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/low_rank_transition_head.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

namespace {

namespace t = infernix::test;
using infernix::DType;
using infernix::DecodeGraphDefinition;
using infernix::DecodeGraphExecutable;
using infernix::DeviceBuffer;
using infernix::DeviceContext;
using infernix::Tensor;
using namespace infernix::ops;

int failures = 0;

std::uint32_t lcg(std::uint32_t& st) { return st = st * 1664525U + 1013904223U; }
float uniform(std::uint32_t& st) {
    return static_cast<float>(static_cast<std::int32_t>(lcg(st) >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
}

unsigned long long host_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

float host_sampling_uniform(unsigned long long seed, int position, int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key = host_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ULL));
    key = host_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1DULL));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0F / 16777216.0F);
}

struct Case {
    std::string name;
    int vocab;
    int token_domain;
    int hidden_dim;
    int rank;
    int batch;
    int steps;
    std::vector<SamplingConfig> configs;
    bool graph_replay = false;
    bool force_ties   = false;
};

void run_case(const Case& tc, std::uint32_t seed) {
    std::uint32_t st  = seed;
    const int cols    = tc.batch * tc.steps;
    const int kC      = kSparseSpeculativeCandidates;

    std::vector<std::uint16_t> base_logits(static_cast<std::size_t>(cols) * tc.vocab);
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(cols) * tc.hidden_dim);
    std::vector<std::uint16_t> w1(static_cast<std::size_t>(tc.vocab) * tc.rank);
    std::vector<std::uint16_t> w2(static_cast<std::size_t>(tc.vocab) * tc.rank);
    std::vector<float> conf_proj(static_cast<std::size_t>(tc.hidden_dim + tc.rank));

    // Scale base_logits wider than dot(w2, w1) so FP32 vs FP64 rounding cannot flip top-16 order
    // except under intentional tie tests, while still keeping both terms significant.
    for (auto& v : base_logits) { v = t::f32_to_bf16(uniform(st) * 6.0F); }
    for (auto& v : hidden) { v = t::f32_to_bf16(uniform(st) * 0.5F); }
    for (auto& v : w1) { v = t::f32_to_bf16(uniform(st) * 0.25F); }
    for (auto& v : w2) { v = t::f32_to_bf16(uniform(st) * 0.25F); }
    for (auto& v : conf_proj) { v = uniform(st) * 0.05F; }

    // Put a huge logit in the excluded padding tail [token_domain, vocab) to prove exclusion.
    for (int col = 0; col < cols; ++col) {
        for (int v = tc.token_domain; v < tc.vocab; ++v) {
            base_logits[static_cast<std::size_t>(col) * tc.vocab + v] = t::f32_to_bf16(1000.0F);
        }
    }

    if (tc.force_ties) {
        // Zero w2 rows and set identical huge base_logits on 24 distinct token ids -> lower id wins.
        std::fill(w2.begin(), w2.end(), t::f32_to_bf16(0.0F));
        const int ids[24] = {199, 5, 1023, 7, 17, 512, 3, 999, 12, 42, 88, 120,
                             256, 300, 400, 500, 600, 700, 800, 900, 1, 2, 4, 6};
        for (int col = 0; col < cols; ++col) {
            for (int idx : ids) {
                if (idx < tc.token_domain) {
                    base_logits[static_cast<std::size_t>(col) * tc.vocab + idx] =
                        t::f32_to_bf16(42.0F);
                }
            }
        }
    }

    std::vector<std::int32_t> anchors(tc.batch);
    std::vector<std::int32_t> frontiers(tc.batch);
    for (int b = 0; b < tc.batch; ++b) {
        anchors[b]   = static_cast<std::int32_t>(lcg(st) % static_cast<std::uint32_t>(tc.token_domain));
        frontiers[b] = 10 + b * 37;
    }

    DeviceBuffer d_bl(base_logits.size() * 2), d_h(hidden.size() * 2);
    DeviceBuffer d_w1(w1.size() * 2), d_w2(w2.size() * 2), d_cp(conf_proj.size() * 4);
    DeviceBuffer d_anc(tc.batch * 4), d_fr(tc.batch * 4);
    DeviceBuffer d_cfg(static_cast<std::size_t>(tc.batch) * sizeof(SamplingConfig));
    d_bl.copy_from_host(base_logits.data(), d_bl.bytes);
    d_h.copy_from_host(hidden.data(), d_h.bytes);
    d_w1.copy_from_host(w1.data(), d_w1.bytes);
    d_w2.copy_from_host(w2.data(), d_w2.bytes);
    d_cp.copy_from_host(conf_proj.data(), d_cp.bytes);
    d_anc.copy_from_host(anchors.data(), d_anc.bytes);
    d_fr.copy_from_host(frontiers.data(), d_fr.bytes);
    d_cfg.copy_from_host(tc.configs.data(), d_cfg.bytes);

    t::GuardedDeviceBuffer d_drafts(static_cast<std::size_t>(cols) * 4);
    t::GuardedDeviceBuffer d_cands(static_cast<std::size_t>(cols) * kC * 4);
    t::GuardedDeviceBuffer d_q(static_cast<std::size_t>(cols) * kC * 4);
    t::GuardedDeviceBuffer d_conf(static_cast<std::size_t>(cols) * 4);
    d_drafts.fill(0xcc);
    d_cands.fill(0xcc);
    d_q.fill(0xcc);
    d_conf.fill(0xcc);

    const std::size_t ws_bytes = low_rank_transition_sample_workspace_bytes(tc.batch);
    DeviceBuffer d_ws(ws_bytes);

    Tensor t_bl(d_bl.p, DType::BF16, {tc.vocab, cols});
    Tensor t_h(d_h.p, DType::BF16, {tc.hidden_dim, cols});
    Tensor t_w1(d_w1.p, DType::BF16, {tc.rank, tc.vocab});
    Tensor t_w2(d_w2.p, DType::BF16, {tc.rank, tc.vocab});
    Tensor t_cp(d_cp.p, DType::FP32, {tc.hidden_dim + tc.rank});
    Tensor t_anc(d_anc.p, DType::I32, {tc.batch});
    Tensor t_fr(d_fr.p, DType::I32, {tc.batch});
    Tensor t_dr(d_drafts.data(), DType::I32, {tc.steps, tc.batch});
    Tensor t_ci(d_cands.data(), DType::I32, {kC, tc.steps, tc.batch});
    Tensor t_pq(d_q.data(), DType::FP32, {kC, tc.steps, tc.batch});
    Tensor t_cf(d_conf.data(), DType::FP32, {tc.steps, tc.batch});

    auto run_op = [&](cudaStream_t strm) {
        low_rank_transition_sample(t_bl, t_h, t_w1, t_w2, t_cp, t_anc, t_fr,
                                   static_cast<const SamplingConfig*>(d_cfg.p), tc.token_domain,
                                   tc.batch, tc.steps, d_ws.p, ws_bytes, t_dr, t_ci, t_pq, t_cf,
                                   strm);
    };

    if (tc.graph_replay) {
        DeviceContext ctx;
        DecodeGraphDefinition def;
        DecodeGraphExecutable exec;
        def.capture(ctx.stream, [&] { run_op(ctx.stream); });
        exec.instantiate(def);
        // Mutate anchors & frontiers before replay to confirm graph reads updated device buffers.
        for (int b = 0; b < tc.batch; ++b) {
            anchors[b]   = (anchors[b] + 17) % tc.token_domain;
            frontiers[b] += 5;
        }
        d_anc.copy_from_host(anchors.data(), d_anc.bytes);
        d_fr.copy_from_host(frontiers.data(), d_fr.bytes);
        d_drafts.fill(0xcc);
        d_cands.fill(0xcc);
        d_q.fill(0xcc);
        d_conf.fill(0xcc);
        exec.launch(ctx.stream);
        t::cuda_synchronize();
    } else {
        run_op(nullptr);
        t::cuda_synchronize();
    }

    failures += d_drafts.verify_guards(tc.name + " drafts");
    failures += d_cands.verify_guards(tc.name + " cands");
    failures += d_q.verify_guards(tc.name + " q");
    failures += d_conf.verify_guards(tc.name + " conf");

    const auto got_drafts = t::from_device<std::int32_t>(d_drafts.data(), cols);
    const auto got_cands  = t::from_device<std::int32_t>(d_cands.data(), cols * kC);
    const auto got_q      = t::from_device<float>(d_q.data(), cols * kC);
    const auto got_conf   = t::from_device<float>(d_conf.data(), cols);

    // Determinism check against second invocation.
    t::GuardedDeviceBuffer d_dr2(static_cast<std::size_t>(cols) * 4);
    t::GuardedDeviceBuffer d_ci2(static_cast<std::size_t>(cols) * kC * 4);
    t::GuardedDeviceBuffer d_q2(static_cast<std::size_t>(cols) * kC * 4);
    t::GuardedDeviceBuffer d_cf2(static_cast<std::size_t>(cols) * 4);
    Tensor t_dr2(d_dr2.data(), DType::I32, {tc.steps, tc.batch});
    Tensor t_ci2(d_ci2.data(), DType::I32, {kC, tc.steps, tc.batch});
    Tensor t_q2(d_q2.data(), DType::FP32, {kC, tc.steps, tc.batch});
    Tensor t_cf2(d_cf2.data(), DType::FP32, {tc.steps, tc.batch});
    low_rank_transition_sample(t_bl, t_h, t_w1, t_w2, t_cp, t_anc, t_fr,
                               static_cast<const SamplingConfig*>(d_cfg.p), tc.token_domain,
                               tc.batch, tc.steps, d_ws.p, ws_bytes, t_dr2, t_ci2, t_q2, t_cf2,
                               nullptr);
    t::cuda_synchronize();
    if (got_drafts != t::from_device<std::int32_t>(d_dr2.data(), cols) ||
        got_cands != t::from_device<std::int32_t>(d_ci2.data(), cols * kC) ||
        got_q != t::from_device<float>(d_q2.data(), cols * kC) ||
        got_conf != t::from_device<float>(d_cf2.data(), cols)) {
        std::fprintf(stderr, "FAIL %s: non-deterministic output across replay\n", tc.name.c_str());
        ++failures;
        return;
    }

    // Independent FP64 oracle.
    std::vector<double> got_conf_d, ref_conf_d;
    std::vector<double> got_q_d, ref_q_d;
    for (int b = 0; b < tc.batch; ++b) {
        int prev = anchors[b];
        for (int s = 0; s < tc.steps; ++s) {
            const int col = b * tc.steps + s;
            std::vector<double> e(tc.rank);
            for (int r = 0; r < tc.rank; ++r) {
                e[r] = t::bf16_to_f32(w1[static_cast<std::size_t>(prev) * tc.rank + r]);
            }
            double c_dot = 0.0;
            for (int d = 0; d < tc.hidden_dim; ++d) {
                c_dot += static_cast<double>(conf_proj[d]) *
                         t::bf16_to_f32(hidden[static_cast<std::size_t>(col) * tc.hidden_dim + d]);
            }
            for (int r = 0; r < tc.rank; ++r) {
                c_dot += static_cast<double>(conf_proj[tc.hidden_dim + r]) * e[r];
            }
            const double ref_conf = 1.0 / (1.0 + std::exp(-c_dot));
            got_conf_d.push_back(static_cast<double>(got_conf[col]));
            ref_conf_d.push_back(ref_conf);

            // Compute full-domain logits in FP64 and select exact top-16 (lower id breaks ties).
            std::vector<std::pair<double, int>> top;
            top.reserve(tc.token_domain);
            for (int v = 0; v < tc.token_domain; ++v) {
                double dot = 0.0;
                const auto* w2_row = w2.data() + static_cast<std::size_t>(v) * tc.rank;
                for (int r = 0; r < tc.rank; ++r) { dot += t::bf16_to_f32(w2_row[r]) * e[r]; }
                const double sc =
                    t::bf16_to_f32(base_logits[static_cast<std::size_t>(col) * tc.vocab + v]) + dot;
                top.emplace_back(sc, v);
            }
            const int take = std::min(kC, tc.token_domain);
            std::partial_sort(top.begin(), top.begin() + take, top.end(),
                              [](const auto& a, const auto& b_p) {
                                  return (a.first > b_p.first) ||
                                         (a.first == b_p.first && a.second < b_p.second);
                              });

            std::vector<int> exp_cand(kC);
            std::vector<double> exp_q(kC, 0.0);
            for (int j = 0; j < take; ++j) { exp_cand[j] = top[j].second; }
            int next = 0;
            for (int j = take; j < kC; ++j) {
                while (std::find(exp_cand.begin(), exp_cand.begin() + j, next) !=
                       exp_cand.begin() + j) {
                    ++next;
                }
                exp_cand[j] = next++;
            }

            const SamplingConfig& cfg = tc.configs[b];
            int exp_draft             = exp_cand[0];
            if (!(cfg.temperature > 0.0F)) {
                exp_q[0] = 1.0;
            } else {
                const int ranks = (cfg.top_k > 0 && cfg.top_k < take) ? cfg.top_k : take;
                const double inv_t = 1.0 / static_cast<double>(cfg.temperature);
                std::vector<double> w(ranks);
                double total = 0.0;
                for (int j = 0; j < ranks; ++j) {
                    w[j] = std::exp((top[j].first - top[0].first) * inv_t);
                    total += w[j];
                }
                const double floor_w = cfg.min_p > 0.0F ? static_cast<double>(cfg.min_p) : -1.0;
                const double target  = static_cast<double>(cfg.top_p) * total;
                double mass          = 0.0;
                int support          = 0;
                for (int j = 0; j < ranks; ++j) {
                    if (w[j] < floor_w) { break; }
                    mass += w[j];
                    support = j + 1;
                    if (cfg.top_p < 1.0F && mass >= target) { break; }
                }
                if (support < 1) {
                    support = 1;
                    mass    = w[0];
                }
                for (int j = 0; j < support; ++j) { exp_q[j] = w[j] / mass; }
                const double u = static_cast<double>(host_sampling_uniform(
                    cfg.seed, frontiers[b] + s, kSamplePurposeDraftProposal,
                    static_cast<unsigned int>(s)));
                int pick       = support - 1;
                double cum     = 0.0;
                for (int j = 0; j < support; ++j) {
                    cum += exp_q[j];
                    if (u < cum) {
                        pick = j;
                        break;
                    }
                }
                exp_draft = exp_cand[pick];
            }

            for (int j = 0; j < kC; ++j) {
                const int got_id = got_cands[static_cast<std::size_t>(col) * kC + j];
                if (got_id != exp_cand[j]) {
                    std::fprintf(stderr, "FAIL %s: cand[%d, s=%d, b=%d] got=%d exp=%d\n",
                                 tc.name.c_str(), j, s, b, got_id, exp_cand[j]);
                    ++failures;
                    return;
                }
                got_q_d.push_back(static_cast<double>(got_q[static_cast<std::size_t>(col) * kC + j]));
                ref_q_d.push_back(exp_q[j]);
            }
            if (got_drafts[col] != exp_draft) {
                std::fprintf(stderr, "FAIL %s: draft[s=%d, b=%d] got=%d exp=%d\n", tc.name.c_str(),
                             s, b, got_drafts[col], exp_draft);
                ++failures;
                return;
            }
            prev = exp_draft;
        }
    }

    const t::ReductionCriterion conf_crit{1e-5, 1e-5, 1e-4};
    failures += t::verify_reduction(tc.name + " confidence", got_conf_d, ref_conf_d, conf_crit);
    const t::ReductionCriterion q_crit{1e-5, 1e-5, 1e-4};
    failures += t::verify_reduction(tc.name + " proposal_q", got_q_d, ref_q_d, q_crit);
}

SamplingConfig greedy_cfg() {
    SamplingConfig c;
    c.temperature = 0.0F;
    return c;
}

SamplingConfig sample_cfg(float temp, int top_k, float top_p, float min_p, unsigned long long seed) {
    SamplingConfig c;
    c.temperature = temp;
    c.top_k       = top_k;
    c.top_p       = top_p;
    c.min_p       = min_p;
    c.seed        = seed;
    return c;
}

} // namespace

int main() {
    if (t::cuda_unavailable()) { return 77; }
    try {
        // R=256 fast path across all template batch tiers (B=1, 2, 4, 6, 8).
        run_case({"B1_R256_greedy", 2048, 2000, 5120, 256, 1, 5, {greedy_cfg()}}, 101);
        run_case({"B2_R256_mixed",
                  2048,
                  2000,
                  5120,
                  256,
                  2,
                  5,
                  {greedy_cfg(), sample_cfg(0.8F, 12, 0.9F, 0.02F, 777ULL)}},
                 202);
        run_case({"B4_R256_sampled",
                  2048,
                  2048,
                  5120,
                  256,
                  4,
                  5,
                  {sample_cfg(1.0F, 16, 1.0F, 0.0F, 11ULL),
                   sample_cfg(0.6F, 5, 0.85F, 0.05F, 22ULL),
                   greedy_cfg(),
                   sample_cfg(1.2F, 20, 0.95F, 0.0F, 33ULL)}},
                 303);
        run_case({"B6_R256_graph",
                  2048,
                  2000,
                  5120,
                  256,
                  6,
                  5,
                  {greedy_cfg(),
                   sample_cfg(0.7F, 8, 0.9F, 0.01F, 41ULL),
                   sample_cfg(1.0F, 16, 1.0F, 0.0F, 42ULL),
                   greedy_cfg(),
                   sample_cfg(0.9F, 10, 0.8F, 0.05F, 43ULL),
                   sample_cfg(1.1F, 16, 0.95F, 0.0F, 44ULL)},
                  /*graph_replay=*/true},
                 404);
        run_case({"B8_R256_mixed",
                  1024,
                  1000,
                  256,
                  256,
                  8,
                  5,
                  {greedy_cfg(),
                   sample_cfg(0.8F, 16, 0.9F, 0.0F, 1ULL),
                   greedy_cfg(),
                   sample_cfg(1.0F, 6, 1.0F, 0.1F, 2ULL),
                   sample_cfg(0.5F, 16, 0.8F, 0.0F, 3ULL),
                   greedy_cfg(),
                   sample_cfg(1.3F, 12, 0.95F, 0.02F, 4ULL),
                   sample_cfg(0.9F, 16, 1.0F, 0.0F, 5ULL)}},
                 505);

        // Non-256 generic paths (R=64 and R=320) + lower-id tie-break test.
        run_case({"B2_R64_generic",
                  1024,
                  1000,
                  256,
                  64,
                  2,
                  5,
                  {greedy_cfg(), sample_cfg(0.9F, 10, 0.9F, 0.0F, 99ULL)}},
                 606);
        run_case({"B2_R320_generic",
                  1024,
                  1024,
                  256,
                  320,
                  2,
                  5,
                  {sample_cfg(0.8F, 8, 0.9F, 0.05F, 88ULL), greedy_cfg()}},
                 707);
        run_case({"B2_R256_ties",
                  1024,
                  1024,
                  256,
                  256,
                  2,
                  5,
                  {greedy_cfg(), sample_cfg(1.0F, 16, 1.0F, 0.0F, 55ULL)},
                  /*graph_replay=*/false,
                  /*force_ties=*/true},
                 808);

        // Real production DSpark shape: V = token_domain = 129280, H = 5120, R = 256, K = 5, B = 2.
        run_case({"B2_V129280_real_shape",
                  129280,
                  129280,
                  5120,
                  256,
                  2,
                  5,
                  {greedy_cfg(), sample_cfg(1.0F, 16, 0.95F, 0.01F, 12345ULL)},
                  /*graph_replay=*/true},
                 909);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "low_rank_transition_head test exception: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
