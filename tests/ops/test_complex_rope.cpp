// Complex tail RoPE (forward & inverse, plain theta and YaRN ramp) against an independent
// FP64 oracle, plus CUDA Graph replay verification (validating pass-by-value frequency table).

#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/complex_rope.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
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

int failures = 0;

std::vector<double> oracle_inv_freq(int rotary_dim, double theta, double factor,
                                    int orig_max_pos, double beta_fast, double beta_slow) {
    const int pairs = rotary_dim / 2;
    std::vector<double> freq(pairs);
    for (int i = 0; i < pairs; ++i) {
        freq[i] = 1.0 / std::pow(theta, static_cast<double>(2 * i) / static_cast<double>(rotary_dim));
    }
    if (orig_max_pos > 0) {
        auto corr = [&](double rot) {
            return static_cast<double>(rotary_dim) *
                   std::log(static_cast<double>(orig_max_pos) / (rot * 2.0 * M_PI)) /
                   (2.0 * std::log(theta));
        };
        const int low      = std::max(static_cast<int>(std::floor(corr(beta_fast))), 0);
        const int high     = std::min(static_cast<int>(std::ceil(corr(beta_slow))), rotary_dim - 1);
        const double denom = std::max(static_cast<double>(high - low), 1.0e-3);
        for (int i = 0; i < pairs; ++i) {
            double ramp = (static_cast<double>(i) - low) / denom;
            ramp        = std::min(std::max(ramp, 0.0), 1.0);
            freq[i]     = freq[i] * ((1.0 - ramp) + ramp / factor);
        }
    }
    return freq;
}

void run_case(int heads, int head_dim, int rotary_dim, int cols, float theta, float factor,
              int orig_max_pos, bool inverse, bool graph_replay) {
    const auto table =
        infernix::ops::prepare_complex_rope(rotary_dim, theta, factor, orig_max_pos);
    const auto ref_freq =
        oracle_inv_freq(rotary_dim, theta, factor, orig_max_pos, 32.0, 1.0);

    const std::size_t rows = static_cast<std::size_t>(heads) * head_dim;
    std::vector<std::uint16_t> x_in(rows * cols);
    std::uint32_t st = static_cast<std::uint32_t>(heads * 31 + head_dim * 7 + cols + (inverse ? 99 : 0));
    for (auto& b : x_in) {
        st = st * 1664525U + 1013904223U;
        const float v = static_cast<float>(static_cast<std::int32_t>(st >> 8) - (1 << 23)) /
                        static_cast<float>(1 << 23);
        b = t::f32_to_bf16(v * 2.0F);
    }
    std::vector<std::int32_t> pos(cols);
    for (int c = 0; c < cols; ++c) { pos[c] = c * 137 + 5; }

    t::GuardedDeviceBuffer dx(x_in.size() * 2);
    dx.copy_from_host(x_in.data(), dx.bytes());
    DeviceBuffer dpos(pos.size() * 4);
    dpos.copy_from_host(pos.data(), dpos.bytes);

    Tensor x(dx.data(), DType::BF16, {static_cast<std::int32_t>(rows), cols});
    Tensor p(dpos.p, DType::I32, {cols});

    if (graph_replay) {
        DeviceContext ctx;
        DecodeGraphDefinition def;
        DecodeGraphExecutable exec;
        {
            // Local table destroyed before graph launch to prove pass-by-value safety.
            const auto local_table =
                infernix::ops::prepare_complex_rope(rotary_dim, theta, factor, orig_max_pos);
            def.capture(ctx.stream, [&] {
                infernix::ops::complex_rope(x, p, heads, head_dim, local_table, inverse, ctx.stream);
            });
        }
        exec.instantiate(def);
        dx.copy_from_host(x_in.data(), dx.bytes());
        exec.launch(ctx.stream);
        t::cuda_synchronize();
    } else {
        infernix::ops::complex_rope(x, p, heads, head_dim, table, inverse, nullptr);
        t::cuda_synchronize();
    }

    const std::string label = "complex_rope H=" + std::to_string(heads) + " D=" +
                              std::to_string(head_dim) + " R=" + std::to_string(rotary_dim) +
                              " T=" + std::to_string(cols) + (inverse ? " inv" : " fwd") +
                              (orig_max_pos > 0 ? " yarn" : "") + (graph_replay ? " graph" : "");
    failures += dx.verify_guards(label);

    const auto out_bits = t::from_device<std::uint16_t>(dx.data(), rows * cols);
    std::vector<double> got, ref;
    got.reserve(rows * cols);
    ref.reserve(rows * cols);
    const int rot_off = head_dim - rotary_dim;
    for (int col = 0; col < cols; ++col) {
        for (int h = 0; h < heads; ++h) {
            const std::size_t base = static_cast<std::size_t>(col) * rows + static_cast<std::size_t>(h) * head_dim;
            // Leading non-rotary dimensions must be bit-identical.
            for (int d = 0; d < rot_off; ++d) {
                if (out_bits[base + d] != x_in[base + d]) {
                    std::fprintf(stderr, "FAIL %s: non-rotary dim modified at h=%d d=%d\n",
                                 label.c_str(), h, d);
                    ++failures;
                    return;
                }
            }
            for (int i = 0; i < rotary_dim / 2; ++i) {
                const std::size_t i0 = base + rot_off + 2 * i;
                const double a       = t::bf16_to_f32(x_in[i0]);
                const double b       = t::bf16_to_f32(x_in[i0 + 1]);
                const double angle   = static_cast<double>(pos[col]) * ref_freq[i];
                const double c       = std::cos(angle);
                const double s       = inverse ? -std::sin(angle) : std::sin(angle);
                got.push_back(t::bf16_to_f32(out_bits[i0]));
                ref.push_back(a * c - b * s);
                got.push_back(t::bf16_to_f32(out_bits[i0 + 1]));
                ref.push_back(a * s + b * c);
            }
        }
    }
    const t::ReductionCriterion crit{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
    failures += t::verify_reduction(label, got, ref, crit);
}

} // namespace

int main() {
    if (t::cuda_unavailable()) { return 77; }
    try {
        run_case(64, 512, 64, 1, 10000.0F, 1.0F, 0, false, false);
        run_case(64, 512, 64, 8, 160000.0F, 16.0F, 65536, false, false);
        run_case(64, 512, 64, 8, 160000.0F, 16.0F, 65536, true, false);
        run_case(1, 512, 64, 17, 160000.0F, 16.0F, 65536, false, false);
        run_case(32, 128, 64, 33, 160000.0F, 16.0F, 65536, false, false);
        run_case(3, 65, 64, 4, 10000.0F, 1.0F, 0, false, false); // odd head_dim scalar path
        run_case(64, 512, 64, 4, 160000.0F, 16.0F, 65536, false, true); // CUDA graph replay
    } catch (const std::exception& e) {
        std::fprintf(stderr, "complex_rope test exception: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
