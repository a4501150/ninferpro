// Recurrent-depth loop ops (include/infernix/ops/recurrent_loop.h) against independent FP64 oracles:
//   - recurrent_workspace_entry: both mul_ref_rms=true (alesha-v3) and mul_ref_rms=false (v1 rms_match)
//     at real 4-stream H=2560 rank=128 geometry across narrow (T<=16) and wide/chunked (T>16, T>512).
//   - recurrent_cross_pass_mixer: out-of-place and in-place (x aliasing out) across narrow & wide.
//   - lora_add: BF16 contiguous, BF16 pitched (slice), FP32 pitched (router logits), and pre-allocated
//     tmp overload across narrow, wide, and multi-chunk column counts.
//   - lora_add_pair: dual-output split projection sharing A @ x.
//   - loop_cd_hidden: global and per-stream RMS modes, out-of-place and in-place, positive/zero/negative omega.
//   - CUDA Graph capture and replay bit-exactness against eager execution.

#include "infernix/ops/recurrent_loop.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

int g_failures = 0;

std::vector<std::uint16_t> random_bf16(std::size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<std::uint16_t> out(n);
    for (auto& v : out) { v = f32_to_bf16(dist(rng)); }
    return out;
}

std::vector<float> random_f32(std::size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (auto& v : out) { v = dist(rng); }
    return out;
}

void check_bf16_vs_f64(const char* label, const std::vector<std::uint16_t>& actual,
                       const std::vector<double>& expected, double rel_tol, double abs_tol) {
    double max_err = 0.0;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double got  = static_cast<double>(bf16_to_f32(actual[i]));
        const double want = expected[i];
        const double err  = std::abs(got - want);
        const double lim  = abs_tol + rel_tol * std::abs(want);
        if (!std::isfinite(got) || err > lim) {
            if (bad < 3) {
                std::fprintf(stderr, "FAIL %s [%zu]: got=%.6g want=%.6g err=%.6g lim=%.6g\n",
                             label, i, got, want, err, lim);
            }
            ++bad;
        }
        max_err = std::max(max_err, err);
    }
    if (bad != 0) {
        std::fprintf(stderr, "FAIL %s: %zu/%zu mismatches (max_err=%.6g)\n",
                     label, bad, actual.size(), max_err);
        ++g_failures;
    }
}

void check_f32_vs_f64(const char* label, const std::vector<float>& actual,
                      const std::vector<double>& expected, double rel_tol, double abs_tol) {
    double max_err = 0.0;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double got  = static_cast<double>(actual[i]);
        const double want = expected[i];
        const double err  = std::abs(got - want);
        const double lim  = abs_tol + rel_tol * std::abs(want);
        if (!std::isfinite(got) || err > lim) {
            if (bad < 3) {
                std::fprintf(stderr, "FAIL %s [%zu]: got=%.6g want=%.6g err=%.6g lim=%.6g\n",
                             label, i, got, want, err, lim);
            }
            ++bad;
        }
        max_err = std::max(max_err, err);
    }
    if (bad != 0) {
        std::fprintf(stderr, "FAIL %s: %zu/%zu mismatches (max_err=%.6g)\n",
                     label, bad, actual.size(), max_err);
        ++g_failures;
    }
}

void test_workspace_entry_case(int streams, int hidden, int rank, int tokens, bool mul_ref_rms,
                               std::uint32_t seed) {
    std::mt19937 rng(seed);
    const int hc_dim = streams * hidden;
    constexpr float kEps = 1.0e-6F;

    const auto h_anchor = random_bf16(static_cast<std::size_t>(hc_dim) * tokens, rng, -1.5F, 1.5F);
    const auto h_prev   = random_bf16(static_cast<std::size_t>(hc_dim) * tokens, rng, -1.5F, 1.5F);
    const auto h_ns_w   = random_f32(hc_dim, rng, 0.5F, 1.5F);
    const auto h_na_w   = random_f32(hc_dim, rng, 0.5F, 1.5F);
    const auto h_ea     = random_f32(static_cast<std::size_t>(2 * hc_dim) * rank, rng, -0.05F, 0.05F);
    const auto h_eb     = random_f32(static_cast<std::size_t>(hc_dim) * rank, rng, -0.05F, 0.05F);
    const auto h_gs     = random_f32(hc_dim, rng, -0.8F, 0.8F);
    const auto h_gm     = random_f32(hc_dim, rng, -0.5F, 0.5F);

    // FP64 oracle.
    std::vector<double> exp_out(static_cast<std::size_t>(hc_dim) * tokens, 0.0);
    std::vector<double> ns_col(hc_dim), na_col(hc_dim), tmp(rank);
    std::vector<double> rms_a(streams), inv_ns_rms(streams);
    for (int t = 0; t < tokens; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * hc_dim;
        for (int s = 0; s < streams; ++s) {
            double ss = 0.0, sa = 0.0;
            for (int j = 0; j < hidden; ++j) {
                const double pv = static_cast<double>(bf16_to_f32(h_prev[base + s * hidden + j]));
                const double av = static_cast<double>(bf16_to_f32(h_anchor[base + s * hidden + j]));
                ss += pv * pv;
                sa += av * av;
            }
            const double inv_s = 1.0 / std::sqrt(ss / hidden + kEps);
            const double r_a   = std::sqrt(sa / hidden + kEps);
            const double inv_a = 1.0 / r_a;
            rms_a[s]           = r_a;
            double sns = 0.0;
            for (int j = 0; j < hidden; ++j) {
                const int idx = s * hidden + j;
                const double pv = static_cast<double>(bf16_to_f32(h_prev[base + idx]));
                const double av = static_cast<double>(bf16_to_f32(h_anchor[base + idx]));
                ns_col[idx] = pv * inv_s * static_cast<double>(h_ns_w[idx]);
                na_col[idx] = av * inv_a * static_cast<double>(h_na_w[idx]);
                sns += ns_col[idx] * ns_col[idx];
            }
            inv_ns_rms[s] = 1.0 / std::sqrt(sns / hidden + kEps);
        }
        for (int r = 0; r < rank; ++r) {
            double acc = 0.0;
            const std::size_t a_off = static_cast<std::size_t>(r) * (2 * hc_dim);
            for (int j = 0; j < hc_dim; ++j) {
                acc += ns_col[j] * static_cast<double>(h_ea[a_off + j]) +
                       na_col[j] * static_cast<double>(h_ea[a_off + hc_dim + j]);
            }
            tmp[r] = acc;
        }
        for (int j = 0; j < hc_dim; ++j) {
            const int s = j / hidden;
            double delta = 0.0;
            for (int r = 0; r < rank; ++r) {
                delta += tmp[r] * static_cast<double>(h_eb[static_cast<std::size_t>(r) * hc_dim + j]);
            }
            const double av    = static_cast<double>(bf16_to_f32(h_anchor[base + j]));
            const double scale = mul_ref_rms ? rms_a[s] : (rms_a[s] * inv_ns_rms[s]);
            const double s_hat = ns_col[j] * scale;
            exp_out[base + j] =
                av + static_cast<double>(h_gs[j]) * (s_hat - av) + static_cast<double>(h_gm[j]) * delta;
        }
    }

    DeviceBuffer d_anchor(h_anchor.size() * 2), d_prev(h_prev.size() * 2), d_out(h_anchor.size() * 2);
    DeviceBuffer d_ns_w(h_ns_w.size() * 4), d_na_w(h_na_w.size() * 4);
    DeviceBuffer d_ea(h_ea.size() * 4), d_eb(h_eb.size() * 4);
    DeviceBuffer d_gs(h_gs.size() * 4), d_gm(h_gm.size() * 4);
    d_anchor.copy_from_host(h_anchor.data(), d_anchor.bytes);
    d_prev.copy_from_host(h_prev.data(), d_prev.bytes);
    d_ns_w.copy_from_host(h_ns_w.data(), d_ns_w.bytes);
    d_na_w.copy_from_host(h_na_w.data(), d_na_w.bytes);
    d_ea.copy_from_host(h_ea.data(), d_ea.bytes);
    d_eb.copy_from_host(h_eb.data(), d_eb.bytes);
    d_gs.copy_from_host(h_gs.data(), d_gs.bytes);
    d_gm.copy_from_host(h_gm.data(), d_gm.bytes);

    const std::size_t ws_bytes =
        ops::recurrent_workspace_entry_workspace_bytes(streams, hidden, rank, tokens);
    WorkspaceArena work(ws_bytes);

    Tensor t_anchor(d_anchor.p, DType::BF16, {hc_dim, tokens});
    Tensor t_prev(d_prev.p, DType::BF16, {hc_dim, tokens});
    Tensor t_ns_w(d_ns_w.p, DType::FP32, {hc_dim});
    Tensor t_na_w(d_na_w.p, DType::FP32, {hc_dim});
    Tensor t_ea(d_ea.p, DType::FP32, {2 * hc_dim, rank});
    Tensor t_eb(d_eb.p, DType::FP32, {hc_dim, rank});
    Tensor t_gs(d_gs.p, DType::FP32, {hc_dim});
    Tensor t_gm(d_gm.p, DType::FP32, {hc_dim});
    Tensor t_out(d_out.p, DType::BF16, {hc_dim, tokens});

    ops::recurrent_workspace_entry(t_anchor, t_prev, t_ns_w, t_na_w, t_ea, t_eb, t_gs, t_gm,
                                   streams, hidden, kEps, mul_ref_rms, t_out, work, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    if (work.used() != 0 || work.peak_used() > ws_bytes) {
        std::fprintf(stderr, "FAIL workspace_entry ws contract: used=%zu peak=%zu cap=%zu\n",
                     work.used(), work.peak_used(), ws_bytes);
        ++g_failures;
    }

    std::vector<std::uint16_t> got(h_anchor.size());
    d_out.copy_to_host(got.data(), d_out.bytes);
    const std::string label = "workspace_entry T=" + std::to_string(tokens) +
                              " mul_ref=" + std::to_string(mul_ref_rms ? 1 : 0);
    // BF16 rounding tolerance (1 ULP ~= 2^-7 = 7.8125e-3) + small FP32 accumulation slack.
    check_bf16_vs_f64(label.c_str(), got, exp_out, 1.0e-2, 2.0e-3);
}

void test_cross_pass_mixer_case(int streams, int hidden, int rank, int tokens, bool inplace,
                                std::uint32_t seed) {
    std::mt19937 rng(seed);
    const int hc_dim     = streams * hidden;
    constexpr float kEps = 1.0e-6F;

    const auto h_x    = random_bf16(static_cast<std::size_t>(hc_dim) * tokens, rng, -1.5F, 1.5F);
    const auto h_prev = random_bf16(static_cast<std::size_t>(hc_dim) * tokens, rng, -1.5F, 1.5F);
    const auto h_nw   = random_f32(hc_dim, rng, 0.5F, 1.5F);
    const auto h_ma   = random_f32(static_cast<std::size_t>(hc_dim) * rank, rng, -0.05F, 0.05F);
    const auto h_mb   = random_f32(static_cast<std::size_t>(hc_dim) * rank, rng, -0.05F, 0.05F);
    const auto h_g    = random_f32(hc_dim, rng, -0.5F, 0.5F);
    const auto h_dk   = random_f32(hc_dim, rng, -0.3F, 0.3F);

    std::vector<double> exp_out(static_cast<std::size_t>(hc_dim) * tokens, 0.0);
    std::vector<double> u_col(hc_dim), tmp(rank);
    for (int t = 0; t < tokens; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * hc_dim;
        for (int s = 0; s < streams; ++s) {
            double ss = 0.0;
            for (int j = 0; j < hidden; ++j) {
                const double pv = static_cast<double>(bf16_to_f32(h_prev[base + s * hidden + j]));
                ss += pv * pv;
            }
            const double inv = 1.0 / std::sqrt(ss / hidden + kEps);
            for (int j = 0; j < hidden; ++j) {
                const int idx = s * hidden + j;
                u_col[idx] = static_cast<double>(bf16_to_f32(h_prev[base + idx])) * inv *
                             static_cast<double>(h_nw[idx]);
            }
        }
        for (int r = 0; r < rank; ++r) {
            double acc = 0.0;
            for (int j = 0; j < hc_dim; ++j) {
                acc += u_col[j] * static_cast<double>(h_ma[static_cast<std::size_t>(r) * hc_dim + j]);
            }
            tmp[r] = acc;
        }
        for (int j = 0; j < hc_dim; ++j) {
            double delta = 0.0;
            for (int r = 0; r < rank; ++r) {
                delta += tmp[r] * static_cast<double>(h_mb[static_cast<std::size_t>(r) * hc_dim + j]);
            }
            const double xv = static_cast<double>(bf16_to_f32(h_x[base + j]));
            exp_out[base + j] =
                xv + static_cast<double>(h_dk[j]) * xv + static_cast<double>(h_g[j]) * delta;
        }
    }

    DeviceBuffer d_x(h_x.size() * 2), d_prev(h_prev.size() * 2);
    DeviceBuffer d_out(inplace ? 256 : h_x.size() * 2);
    DeviceBuffer d_nw(h_nw.size() * 4), d_ma(h_ma.size() * 4), d_mb(h_mb.size() * 4);
    DeviceBuffer d_g(h_g.size() * 4), d_dk(h_dk.size() * 4);
    d_x.copy_from_host(h_x.data(), d_x.bytes);
    d_prev.copy_from_host(h_prev.data(), d_prev.bytes);
    d_nw.copy_from_host(h_nw.data(), d_nw.bytes);
    d_ma.copy_from_host(h_ma.data(), d_ma.bytes);
    d_mb.copy_from_host(h_mb.data(), d_mb.bytes);
    d_g.copy_from_host(h_g.data(), d_g.bytes);
    d_dk.copy_from_host(h_dk.data(), d_dk.bytes);

    const std::size_t ws_bytes =
        ops::recurrent_cross_pass_mixer_workspace_bytes(streams, hidden, rank, tokens);
    WorkspaceArena work(ws_bytes);

    Tensor t_x(d_x.p, DType::BF16, {hc_dim, tokens});
    Tensor t_prev(d_prev.p, DType::BF16, {hc_dim, tokens});
    Tensor t_nw(d_nw.p, DType::FP32, {hc_dim});
    Tensor t_ma(d_ma.p, DType::FP32, {hc_dim, rank});
    Tensor t_mb(d_mb.p, DType::FP32, {hc_dim, rank});
    Tensor t_g(d_g.p, DType::FP32, {hc_dim});
    Tensor t_dk(d_dk.p, DType::FP32, {hc_dim});
    Tensor t_out = inplace ? t_x : Tensor(d_out.p, DType::BF16, {hc_dim, tokens});

    ops::recurrent_cross_pass_mixer(t_x, t_prev, t_nw, t_ma, t_mb, t_g, t_dk, streams, hidden, kEps,
                                    t_out, work, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    if (work.used() != 0 || work.peak_used() > ws_bytes) {
        std::fprintf(stderr, "FAIL cross_pass_mixer ws contract: used=%zu peak=%zu cap=%zu\n",
                     work.used(), work.peak_used(), ws_bytes);
        ++g_failures;
    }

    std::vector<std::uint16_t> got(h_x.size());
    (inplace ? d_x : d_out).copy_to_host(got.data(), h_x.size() * 2);
    const std::string label = "cross_pass_mixer T=" + std::to_string(tokens) +
                              " inplace=" + std::to_string(inplace ? 1 : 0);
    check_bf16_vs_f64(label.c_str(), got, exp_out, 1.0e-2, 2.0e-3);
}

void test_lora_add_bf16(int K, int N, int N_alloc, int row_off, int R, int T, bool prealloc_tmp,
                        std::uint32_t seed) {
    std::mt19937 rng(seed);
    const auto h_x = random_bf16(static_cast<std::size_t>(K) * T, rng, -1.0F, 1.0F);
    const auto h_a = random_f32(static_cast<std::size_t>(K) * R, rng, -0.05F, 0.05F);
    const auto h_b = random_f32(static_cast<std::size_t>(N) * R, rng, -0.05F, 0.05F);
    const auto h_y = random_bf16(static_cast<std::size_t>(N_alloc) * T, rng, -1.5F, 1.5F);

    std::vector<double> exp_y(static_cast<std::size_t>(N_alloc) * T);
    for (std::size_t i = 0; i < h_y.size(); ++i) { exp_y[i] = static_cast<double>(bf16_to_f32(h_y[i])); }

    std::vector<double> tmp(R);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(bf16_to_f32(h_x[static_cast<std::size_t>(t) * K + k])) *
                       static_cast<double>(h_a[static_cast<std::size_t>(r) * K + k]);
            }
            tmp[r] = acc;
        }
        for (int o = 0; o < N; ++o) {
            double delta = 0.0;
            for (int r = 0; r < R; ++r) {
                delta += tmp[r] * static_cast<double>(h_b[static_cast<std::size_t>(r) * N + o]);
            }
            exp_y[static_cast<std::size_t>(t) * N_alloc + row_off + o] += delta;
        }
    }

    DeviceBuffer d_x(h_x.size() * 2), d_a(h_a.size() * 4), d_b(h_b.size() * 4), d_y(h_y.size() * 2);
    d_x.copy_from_host(h_x.data(), d_x.bytes);
    d_a.copy_from_host(h_a.data(), d_a.bytes);
    d_b.copy_from_host(h_b.data(), d_b.bytes);
    d_y.copy_from_host(h_y.data(), d_y.bytes);

    Tensor t_x(d_x.p, DType::BF16, {K, T});
    Tensor t_a(d_a.p, DType::FP32, {K, R});
    Tensor t_b(d_b.p, DType::FP32, {N, R});
    Tensor t_y_full(d_y.p, DType::BF16, {N_alloc, T});
    Tensor t_y = (N_alloc == N && row_off == 0) ? t_y_full : t_y_full.slice(0, row_off, N);

    const std::size_t ws_bytes = ops::lora_add_workspace_bytes(R, T);
    if (prealloc_tmp) {
        const int chunk = std::min(T, ops::kRecurrentLoopChunkTokens);
        DeviceBuffer d_tmp(static_cast<std::size_t>(R) * chunk * 4);
        Tensor t_tmp(d_tmp.p, DType::FP32, {R, chunk});
        ops::lora_add(t_x, t_a, t_b, t_y, t_tmp, nullptr);
    } else {
        WorkspaceArena work(ws_bytes);
        ops::lora_add(t_x, t_a, t_b, t_y, work, nullptr);
        if (work.used() != 0 || work.peak_used() > ws_bytes) {
            std::fprintf(stderr, "FAIL lora_add bf16 ws contract\n");
            ++g_failures;
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint16_t> got(h_y.size());
    d_y.copy_to_host(got.data(), d_y.bytes);
    const std::string label = "lora_add_bf16 K=" + std::to_string(K) + " N=" + std::to_string(N) +
                              "/" + std::to_string(N_alloc) + " T=" + std::to_string(T);
    check_bf16_vs_f64(label.c_str(), got, exp_y, 1.0e-2, 2.0e-3);
}

void test_lora_add_fp32_pitched(int K, int E, int R, int T, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const auto h_x = random_bf16(static_cast<std::size_t>(K) * T, rng, -1.0F, 1.0F);
    const auto h_a = random_f32(static_cast<std::size_t>(K) * R, rng, -0.05F, 0.05F);
    const auto h_b = random_f32(static_cast<std::size_t>(E) * R, rng, -0.05F, 0.05F);
    const auto h_y = random_f32(static_cast<std::size_t>(E + 1) * T, rng, -2.0F, 2.0F);

    std::vector<double> exp_y(h_y.begin(), h_y.end());
    std::vector<double> tmp(R);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(bf16_to_f32(h_x[static_cast<std::size_t>(t) * K + k])) *
                       static_cast<double>(h_a[static_cast<std::size_t>(r) * K + k]);
            }
            tmp[r] = acc;
        }
        for (int e = 0; e < E; ++e) {
            double delta = 0.0;
            for (int r = 0; r < R; ++r) {
                delta += tmp[r] * static_cast<double>(h_b[static_cast<std::size_t>(r) * E + e]);
            }
            exp_y[static_cast<std::size_t>(t) * (E + 1) + e] += delta;
        }
        // Row E (shared_score) must remain untouched!
    }

    DeviceBuffer d_x(h_x.size() * 2), d_a(h_a.size() * 4), d_b(h_b.size() * 4), d_y(h_y.size() * 4);
    d_x.copy_from_host(h_x.data(), d_x.bytes);
    d_a.copy_from_host(h_a.data(), d_a.bytes);
    d_b.copy_from_host(h_b.data(), d_b.bytes);
    d_y.copy_from_host(h_y.data(), d_y.bytes);

    Tensor t_x(d_x.p, DType::BF16, {K, T});
    Tensor t_a(d_a.p, DType::FP32, {K, R});
    Tensor t_b(d_b.p, DType::FP32, {E, R});
    Tensor t_y_full(d_y.p, DType::FP32, {E + 1, T});
    Tensor t_y = t_y_full.slice(0, 0, E);

    const int chunk = std::min(T, ops::kRecurrentLoopChunkTokens);
    DeviceBuffer d_tmp(static_cast<std::size_t>(R) * chunk * 4);
    Tensor t_tmp(d_tmp.p, DType::FP32, {R, chunk});
    ops::lora_add(t_x, t_a, t_b, t_y, t_tmp, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(h_y.size());
    d_y.copy_to_host(got.data(), d_y.bytes);
    const std::string label = "lora_add_fp32_pitched T=" + std::to_string(T);
    check_f32_vs_f64(label.c_str(), got, exp_y, 1.0e-4, 5.0e-5);
}

void test_lora_add_pair(int K, int N0, int N1, int R, int T, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const auto h_x  = random_bf16(static_cast<std::size_t>(K) * T, rng, -1.0F, 1.0F);
    const auto h_a  = random_f32(static_cast<std::size_t>(K) * R, rng, -0.05F, 0.05F);
    const auto h_b0 = random_f32(static_cast<std::size_t>(N0) * R, rng, -0.05F, 0.05F);
    const auto h_b1 = random_f32(static_cast<std::size_t>(N1) * R, rng, -0.05F, 0.05F);
    const auto h_y0 = random_bf16(static_cast<std::size_t>(N0) * T, rng, -1.5F, 1.5F);
    const auto h_y1 = random_bf16(static_cast<std::size_t>(N1) * T, rng, -1.5F, 1.5F);

    std::vector<double> exp0(h_y0.size()), exp1(h_y1.size());
    for (std::size_t i = 0; i < h_y0.size(); ++i) { exp0[i] = static_cast<double>(bf16_to_f32(h_y0[i])); }
    for (std::size_t i = 0; i < h_y1.size(); ++i) { exp1[i] = static_cast<double>(bf16_to_f32(h_y1[i])); }

    std::vector<double> tmp(R);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(bf16_to_f32(h_x[static_cast<std::size_t>(t) * K + k])) *
                       static_cast<double>(h_a[static_cast<std::size_t>(r) * K + k]);
            }
            tmp[r] = acc;
        }
        for (int o = 0; o < N0; ++o) {
            double d = 0.0;
            for (int r = 0; r < R; ++r) { d += tmp[r] * static_cast<double>(h_b0[static_cast<std::size_t>(r) * N0 + o]); }
            exp0[static_cast<std::size_t>(t) * N0 + o] += d;
        }
        for (int o = 0; o < N1; ++o) {
            double d = 0.0;
            for (int r = 0; r < R; ++r) { d += tmp[r] * static_cast<double>(h_b1[static_cast<std::size_t>(r) * N1 + o]); }
            exp1[static_cast<std::size_t>(t) * N1 + o] += d;
        }
    }

    DeviceBuffer d_x(h_x.size() * 2), d_a(h_a.size() * 4), d_b0(h_b0.size() * 4), d_b1(h_b1.size() * 4);
    DeviceBuffer d_y0(h_y0.size() * 2), d_y1(h_y1.size() * 2);
    d_x.copy_from_host(h_x.data(), d_x.bytes);
    d_a.copy_from_host(h_a.data(), d_a.bytes);
    d_b0.copy_from_host(h_b0.data(), d_b0.bytes);
    d_b1.copy_from_host(h_b1.data(), d_b1.bytes);
    d_y0.copy_from_host(h_y0.data(), d_y0.bytes);
    d_y1.copy_from_host(h_y1.data(), d_y1.bytes);

    Tensor t_x(d_x.p, DType::BF16, {K, T});
    Tensor t_a(d_a.p, DType::FP32, {K, R});
    Tensor t_b0(d_b0.p, DType::FP32, {N0, R});
    Tensor t_b1(d_b1.p, DType::FP32, {N1, R});
    Tensor t_y0(d_y0.p, DType::BF16, {N0, T});
    Tensor t_y1(d_y1.p, DType::BF16, {N1, T});

    WorkspaceArena work(ops::lora_add_workspace_bytes(R, T));
    ops::lora_add_pair(t_x, t_a, t_b0, t_b1, t_y0, t_y1, work, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint16_t> got0(h_y0.size()), got1(h_y1.size());
    d_y0.copy_to_host(got0.data(), d_y0.bytes);
    d_y1.copy_to_host(got1.data(), d_y1.bytes);
    const std::string l0 = "lora_add_pair.0 T=" + std::to_string(T);
    const std::string l1 = "lora_add_pair.1 T=" + std::to_string(T);
    check_bf16_vs_f64(l0.c_str(), got0, exp0, 1.0e-2, 2.0e-3);
    check_bf16_vs_f64(l1.c_str(), got1, exp1, 1.0e-2, 2.0e-3);
}

void test_loop_cd_hidden(int streams, int hidden, int tokens, float omega, bool global_rms,
                         bool inplace, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const int hc_dim     = streams * hidden;
    constexpr float kEps = 1.0e-6F;
    const auto h_cur     = random_bf16(static_cast<std::size_t>(hc_dim) * tokens, rng, -2.0F, 2.0F);
    const auto h_ref     = random_bf16(static_cast<std::size_t>(hc_dim) * tokens, rng, -2.0F, 2.0F);

    std::vector<double> exp_out(h_cur.size(), 0.0);
    const int seg_len  = global_rms ? hc_dim : hidden;
    const int num_segs = global_rms ? 1 : streams;
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < num_segs; ++s) {
            const std::size_t base = (static_cast<std::size_t>(t) * num_segs + s) * seg_len;
            double sc = 0.0, sb = 0.0;
            for (int i = 0; i < seg_len; ++i) {
                const double cv = static_cast<double>(bf16_to_f32(h_cur[base + i]));
                const double rv = static_cast<double>(bf16_to_f32(h_ref[base + i]));
                const double bv = cv + static_cast<double>(omega) * (cv - rv);
                sc += cv * cv;
                sb += bv * bv;
            }
            const double scale = std::sqrt(sc / seg_len + kEps) / std::sqrt(sb / seg_len + kEps);
            for (int i = 0; i < seg_len; ++i) {
                const double cv = static_cast<double>(bf16_to_f32(h_cur[base + i]));
                const double rv = static_cast<double>(bf16_to_f32(h_ref[base + i]));
                const double bv = cv + static_cast<double>(omega) * (cv - rv);
                exp_out[base + i] = bv * scale;
            }
        }
    }

    DeviceBuffer d_cur(h_cur.size() * 2), d_ref(h_ref.size() * 2);
    DeviceBuffer d_out(inplace ? 256 : h_cur.size() * 2);
    d_cur.copy_from_host(h_cur.data(), d_cur.bytes);
    d_ref.copy_from_host(h_ref.data(), d_ref.bytes);

    Tensor t_cur(d_cur.p, DType::BF16, {hc_dim, tokens});
    Tensor t_ref(d_ref.p, DType::BF16, {hc_dim, tokens});
    Tensor t_out = inplace ? t_cur : Tensor(d_out.p, DType::BF16, {hc_dim, tokens});
    ops::loop_cd_hidden(t_cur, t_ref, omega, streams, hidden, global_rms, kEps, t_out, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint16_t> got(h_cur.size());
    (inplace ? d_cur : d_out).copy_to_host(got.data(), h_cur.size() * 2);
    const std::string label = "loop_cd_hidden T=" + std::to_string(tokens) +
                              " global=" + std::to_string(global_rms ? 1 : 0) +
                              " inplace=" + std::to_string(inplace ? 1 : 0);
    check_bf16_vs_f64(label.c_str(), got, exp_out, 1.0e-2, 2.0e-3);
}

void test_cuda_graph_determinism() {
    DeviceContext dev(0);
    std::mt19937 rng(9001U);
    constexpr int S = 4, H = 2560, hc_dim = S * H, R = 128, T = 12;
    constexpr float kEps = 1.0e-6F;

    const auto h_anchor = random_bf16(hc_dim * T, rng, -1.0F, 1.0F);
    const auto h_prev   = random_bf16(hc_dim * T, rng, -1.0F, 1.0F);
    const auto h_nw     = random_f32(hc_dim, rng, 0.7F, 1.3F);
    const auto h_ea     = random_f32(2 * hc_dim * R, rng, -0.05F, 0.05F);
    const auto h_eb     = random_f32(hc_dim * R, rng, -0.05F, 0.05F);
    const auto h_gs     = random_f32(hc_dim, rng, -0.5F, 0.5F);
    const auto h_gm     = random_f32(hc_dim, rng, -0.5F, 0.5F);

    DeviceBuffer d_anchor(h_anchor.size() * 2), d_prev(h_prev.size() * 2), d_out(h_anchor.size() * 2);
    DeviceBuffer d_nw(h_nw.size() * 4), d_ea(h_ea.size() * 4), d_eb(h_eb.size() * 4);
    DeviceBuffer d_gs(h_gs.size() * 4), d_gm(h_gm.size() * 4);
    d_anchor.copy_from_host(h_anchor.data(), d_anchor.bytes);
    d_prev.copy_from_host(h_prev.data(), d_prev.bytes);
    d_nw.copy_from_host(h_nw.data(), d_nw.bytes);
    d_ea.copy_from_host(h_ea.data(), d_ea.bytes);
    d_eb.copy_from_host(h_eb.data(), d_eb.bytes);
    d_gs.copy_from_host(h_gs.data(), d_gs.bytes);
    d_gm.copy_from_host(h_gm.data(), d_gm.bytes);

    WorkspaceArena work(ops::recurrent_workspace_entry_workspace_bytes(S, H, R, T) +
                        ops::recurrent_cross_pass_mixer_workspace_bytes(S, H, R, T));
    Tensor t_anchor(d_anchor.p, DType::BF16, {hc_dim, T});
    Tensor t_prev(d_prev.p, DType::BF16, {hc_dim, T});
    Tensor t_nw(d_nw.p, DType::FP32, {hc_dim});
    Tensor t_ea(d_ea.p, DType::FP32, {2 * hc_dim, R});
    Tensor t_eb(d_eb.p, DType::FP32, {hc_dim, R});
    Tensor t_gs(d_gs.p, DType::FP32, {hc_dim});
    Tensor t_gm(d_gm.p, DType::FP32, {hc_dim});
    Tensor t_out(d_out.p, DType::BF16, {hc_dim, T});

    auto body = [&] {
        work.reset();
        ops::recurrent_workspace_entry(t_anchor, t_prev, t_nw, t_nw, t_ea, t_eb, t_gs, t_gm,
                                       S, H, kEps, true, t_out, work, dev.stream);
        ops::loop_cd_hidden(t_out, t_prev, 0.25F, S, H, true, kEps, t_out, dev.stream);
    };

    body();
    dev.synchronize();
    std::vector<std::uint16_t> eager(h_anchor.size());
    d_out.copy_to_host(eager.data(), d_out.bytes);

    DecodeGraphDefinition def;
    def.capture(dev.stream, body);
    DecodeGraphExecutable graph;
    graph.instantiate(def);
    graph.upload(dev.stream);

    for (int rep = 0; rep < 3; ++rep) {
        d_out.fill(0);
        graph.launch(dev.stream);
        dev.synchronize();
        std::vector<std::uint16_t> replayed(h_anchor.size());
        d_out.copy_to_host(replayed.data(), d_out.bytes);
        if (replayed != eager) {
            std::fprintf(stderr, "FAIL CUDA graph replay %d differs from eager\n", rep);
            ++g_failures;
            break;
        }
    }
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }

    // 1. HCWorkspaceEntry: narrow, boundary, wide, multi-chunk (>512), both s_hat modes.
    for (int T : {1, 6, 16, 17, 48}) {
        test_workspace_entry_case(4, 2560, 128, T, true, 100U + static_cast<std::uint32_t>(T));
        test_workspace_entry_case(4, 2560, 128, T, false, 200U + static_cast<std::uint32_t>(T));
    }
    test_workspace_entry_case(4, 256, 32, 520, true, 301U); // multi-chunk > kRecurrentLoopChunkTokens

    // 2. HCCrossPassMixer: out-of-place and in-place across narrow, wide, multi-chunk.
    for (int T : {1, 6, 16, 33}) {
        test_cross_pass_mixer_case(4, 2560, 128, T, false, 400U + static_cast<std::uint32_t>(T));
        test_cross_pass_mixer_case(4, 2560, 128, T, true, 500U + static_cast<std::uint32_t>(T));
    }
    test_cross_pass_mixer_case(4, 256, 32, 520, true, 555U);

    // 3. LoRA add (BF16 contiguous, BF16 pitched slice, prealloc tmp, FP32 pitched router logits).
    for (int T : {1, 6, 16, 17, 48}) {
        test_lora_add_bf16(2560, 10240, 10240, 0, 16, T, false, 600U + T);
        test_lora_add_bf16(2560, 48, 96, 0, 16, T, false, 650U + T);
        test_lora_add_bf16(2560, 48, 96, 48, 16, T, true, 700U + T);
        test_lora_add_bf16(6144, 2560, 2560, 0, 16, T, false, 750U + T);
        test_lora_add_fp32_pitched(2560, 512, 16, T, 800U + T);
    }
    test_lora_add_bf16(256, 128, 128, 0, 16, 520, false, 850U);
    test_lora_add_fp32_pitched(256, 64, 16, 520, 851U);

    // 4. LoRA dual-output pair (QSA q + gate split).
    for (int T : {1, 12, 33}) {
        test_lora_add_pair(2560, 6144, 6144, 16, T, 900U + T);
    }

    // 5. LoopCD-Hidden (global + per_stream, out-of-place + in-place, positive/zero/negative omega).
    for (int T : {1, 6, 32}) {
        test_loop_cd_hidden(4, 2560, T, 0.25F, true, false, 1000U + T);
        test_loop_cd_hidden(4, 2560, T, 0.25F, true, true, 1050U + T);
        test_loop_cd_hidden(4, 2560, T, -0.15F, false, true, 1100U + T);
        test_loop_cd_hidden(4, 2560, T, 0.0F, true, true, 1150U + T);
    }

    // 6. CUDA Graph capture/replay bit-exactness.
    test_cuda_graph_determinism();

    std::printf("%s recurrent_loop (failures=%d)\n", g_failures == 0 ? "OK" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
