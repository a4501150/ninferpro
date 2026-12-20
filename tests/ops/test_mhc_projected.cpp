// Projected mHC ops (`mhc_mix_projected`, `mhc_collapse`, `mhc_collapse_rmsnorm`,
// `mhc_init_pre_one_hot`) against an independent FP64 oracle and against the unfused composition.

#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/mhc.h"
#include "infernix/ops/rmsnorm.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace t = infernix::test;
using infernix::DType;
using infernix::DeviceBuffer;
using infernix::Tensor;

int failures = 0;

std::uint32_t lcg(std::uint32_t& st) { return st = st * 1664525U + 1013904223U; }
float uniform(std::uint32_t& st) {
    return static_cast<float>(static_cast<std::int32_t>(lcg(st) >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
}

void test_mix_and_collapse(int streams, int hidden, int cols, int sinkhorn_iters) {
    std::uint32_t st = static_cast<std::uint32_t>(streams * 1009 + hidden * 17 + cols);
    const int width  = streams * hidden;
    const int rows   = (2 + streams) * streams;

    std::vector<std::uint16_t> res_bits(static_cast<std::size_t>(width) * cols);
    for (auto& b : res_bits) { b = t::f32_to_bf16(uniform(st) * 1.5F); }
    std::vector<float> proj_host(static_cast<std::size_t>(rows) * cols);
    for (auto& v : proj_host) { v = uniform(st) * 3.0F; }
    std::vector<float> base_host(rows);
    for (auto& v : base_host) { v = uniform(st) * 0.5F; }
    std::vector<float> scale_host = {0.25F, 0.35F, 0.45F};
    std::vector<std::uint16_t> nw_bits(hidden);
    for (auto& b : nw_bits) { b = t::f32_to_bf16(0.5F + std::fabs(uniform(st))); }

    DeviceBuffer d_res(res_bits.size() * 2), d_proj(proj_host.size() * 4),
        d_base(base_host.size() * 4), d_scale(scale_host.size() * 4), d_nw(nw_bits.size() * 2);
    d_res.copy_from_host(res_bits.data(), d_res.bytes);
    d_proj.copy_from_host(proj_host.data(), d_proj.bytes);
    d_base.copy_from_host(base_host.data(), d_base.bytes);
    d_scale.copy_from_host(scale_host.data(), d_scale.bytes);
    d_nw.copy_from_host(nw_bits.data(), d_nw.bytes);

    t::GuardedDeviceBuffer d_pre(static_cast<std::size_t>(streams) * cols * 4);
    t::GuardedDeviceBuffer d_post(static_cast<std::size_t>(streams) * cols * 4);
    t::GuardedDeviceBuffer d_comb(static_cast<std::size_t>(streams) * streams * cols * 4);
    t::GuardedDeviceBuffer d_x(static_cast<std::size_t>(hidden) * cols * 2);
    t::GuardedDeviceBuffer d_xn_unfused(static_cast<std::size_t>(hidden) * cols * 2);
    t::GuardedDeviceBuffer d_xn_fused(static_cast<std::size_t>(hidden) * cols * 2);

    Tensor res(d_res.p, DType::BF16, {width, cols});
    Tensor proj(d_proj.p, DType::FP32, {rows, cols});
    Tensor base(d_base.p, DType::FP32, {rows, 1});
    Tensor scale(d_scale.p, DType::FP32, {3, 1});
    Tensor pre(d_pre.data(), DType::FP32, {streams, cols});
    Tensor post(d_post.data(), DType::FP32, {streams, cols});
    Tensor comb(d_comb.data(), DType::FP32, {streams * streams, cols});
    Tensor x(d_x.data(), DType::BF16, {hidden, cols});
    Tensor nw(d_nw.p, DType::BF16, {hidden});
    Tensor xn_unfused(d_xn_unfused.data(), DType::BF16, {hidden, cols});
    Tensor xn_fused(d_xn_fused.data(), DType::BF16, {hidden, cols});

    const float eps_norm = 1.0e-20F;
    const float eps      = 1.0e-6F;
    infernix::ops::mhc_mix_projected(res, proj, base, scale, streams, sinkhorn_iters, eps_norm, eps,
                                     pre, post, comb, nullptr);
    infernix::ops::mhc_collapse(res, pre, streams, x, nullptr);
    infernix::ops::rmsnorm(x, nw, eps_norm, false, xn_unfused, nullptr);
    infernix::ops::mhc_collapse_rmsnorm(res, pre, nw, streams, eps_norm, xn_fused, nullptr);
    t::cuda_synchronize();

    const std::string label = "mhc_projected S=" + std::to_string(streams) +
                              " H=" + std::to_string(hidden) + " T=" + std::to_string(cols);
    failures += d_pre.verify_guards(label + " pre");
    failures += d_post.verify_guards(label + " post");
    failures += d_comb.verify_guards(label + " comb");
    failures += d_x.verify_guards(label + " x");
    failures += d_xn_fused.verify_guards(label + " xn_fused");

    const auto got_pre  = t::from_device<float>(d_pre.data(), static_cast<std::size_t>(streams) * cols);
    const auto got_post = t::from_device<float>(d_post.data(), static_cast<std::size_t>(streams) * cols);
    const auto got_comb = t::from_device<float>(d_comb.data(), static_cast<std::size_t>(streams) * streams * cols);
    const auto got_x    = t::from_device<std::uint16_t>(d_x.data(), static_cast<std::size_t>(hidden) * cols);
    const auto got_xnu  = t::from_device<std::uint16_t>(d_xn_unfused.data(), static_cast<std::size_t>(hidden) * cols);
    const auto got_xnf  = t::from_device<std::uint16_t>(d_xn_fused.data(), static_cast<std::size_t>(hidden) * cols);

    // Verify FP64 oracle for mix_projected.
    auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    for (int col = 0; col < cols; ++col) {
        double sum_sq = 0.0;
        for (int m = 0; m < width; ++m) {
            const double v = t::bf16_to_f32(res_bits[static_cast<std::size_t>(col) * width + m]);
            sum_sq += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(width) + eps_norm);
        std::vector<double> f(rows);
        for (int r = 0; r < rows; ++r) {
            f[r] = static_cast<double>(proj_host[static_cast<std::size_t>(col) * rows + r]) * inv_rms;
        }
        for (int s = 0; s < streams; ++s) {
            const double ref_pre  = sigmoid(f[s] * scale_host[0] + base_host[s]) + eps;
            const double ref_post = 2.0 * sigmoid(f[streams + s] * scale_host[1] + base_host[streams + s]);
            if (std::fabs(got_pre[static_cast<std::size_t>(col) * streams + s] - ref_pre) > 1e-5 ||
                std::fabs(got_post[static_cast<std::size_t>(col) * streams + s] - ref_post) > 1e-5) {
                std::fprintf(stderr, "FAIL %s: pre/post mismatch at col=%d s=%d\n",
                             label.c_str(), col, s);
                ++failures;
                return;
            }
        }
        double c[4][4]{};
        for (int i = 0; i < streams; ++i) {
            double m = -1e30;
            double l[4]{};
            for (int j = 0; j < streams; ++j) {
                l[j] = f[2 * streams + i * streams + j] * scale_host[2] +
                       base_host[2 * streams + i * streams + j];
                m = std::max(m, l[j]);
            }
            double den = 0.0;
            for (int j = 0; j < streams; ++j) {
                c[i][j] = std::exp(l[j] - m);
                den += c[i][j];
            }
            for (int j = 0; j < streams; ++j) { c[i][j] = c[i][j] / den + eps; }
        }
        for (int j = 0; j < streams; ++j) {
            double sum = 0.0;
            for (int i = 0; i < streams; ++i) { sum += c[i][j]; }
            for (int i = 0; i < streams; ++i) { c[i][j] /= (sum + eps); }
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int i = 0; i < streams; ++i) {
                double sum = 0.0;
                for (int j = 0; j < streams; ++j) { sum += c[i][j]; }
                for (int j = 0; j < streams; ++j) { c[i][j] /= (sum + eps); }
            }
            for (int j = 0; j < streams; ++j) {
                double sum = 0.0;
                for (int i = 0; i < streams; ++i) { sum += c[i][j]; }
                for (int i = 0; i < streams; ++i) { c[i][j] /= (sum + eps); }
            }
        }
        for (int j = 0; j < streams; ++j) {
            for (int i = 0; i < streams; ++i) {
                const double g = got_comb[(static_cast<std::size_t>(col) * streams + j) * streams + i];
                if (std::fabs(g - c[i][j]) > 2e-5) {
                    std::fprintf(stderr, "FAIL %s: comb[%d][%d] got=%.7f ref=%.7f\n",
                                 label.c_str(), i, j, g, c[i][j]);
                    ++failures;
                    return;
                }
            }
        }
    }

    // Verify fused mhc_collapse_rmsnorm matches unfused mhc_collapse + rmsnorm within 1 BF16 ULP.
    std::vector<double> got_f, ref_u;
    got_f.reserve(got_xnf.size());
    ref_u.reserve(got_xnu.size());
    for (std::size_t i = 0; i < got_xnf.size(); ++i) {
        got_f.push_back(t::bf16_to_f32(got_xnf[i]));
        ref_u.push_back(t::bf16_to_f32(got_xnu[i]));
    }
    const t::ReductionCriterion crit{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
    failures += t::verify_reduction(label + " fused_vs_unfused", got_f, ref_u, crit);

    // Verify mhc_init_pre_one_hot.
    infernix::ops::mhc_init_pre_one_hot(pre, streams, nullptr);
    t::cuda_synchronize();
    const auto onehot = t::from_device<float>(d_pre.data(), static_cast<std::size_t>(streams) * cols);
    for (int col = 0; col < cols; ++col) {
        for (int s = 0; s < streams; ++s) {
            const float expected = (s == 0) ? 1.0F : 0.0F;
            if (onehot[static_cast<std::size_t>(col) * streams + s] != expected) {
                std::fprintf(stderr, "FAIL %s: mhc_init_pre_one_hot mismatch\n", label.c_str());
                ++failures;
                return;
            }
        }
    }
}

} // namespace

int main() {
    if (t::cuda_unavailable()) { return 77; }
    try {
        test_mix_and_collapse(4, 5120, 1, 20);
        test_mix_and_collapse(4, 5120, 8, 20);
        test_mix_and_collapse(4, 5120, 33, 20);
        test_mix_and_collapse(2, 130, 5, 10); // non-4 streams & non-multiple-of-4 hidden
        test_mix_and_collapse(1, 64, 3, 5);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mhc_projected test exception: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
