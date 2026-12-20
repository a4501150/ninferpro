// Direct FP32 weight projection (`projection_fp32(bf16 x, fp32 w, fp32 out)`) against an
// independent FP64 dot-product oracle across narrow, wide small-N, wide large-N, unaligned K,
// and column-invariance / determinism checks.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/projection_fp32.h"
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
using infernix::DeviceBuffer;
using infernix::Tensor;

int failures = 0;

std::uint32_t lcg(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }
float uniform(std::uint32_t& state) {
    return static_cast<float>(static_cast<std::int32_t>(lcg(state) >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
}

void run_case(int n, int k, int cols, std::uint32_t seed, infernix::WorkspaceArena* ws = nullptr) {
    std::uint32_t st = seed;
    std::vector<std::uint16_t> x_bits(static_cast<std::size_t>(k) * cols);
    for (auto& b : x_bits) { b = t::f32_to_bf16(uniform(st) * 1.5F); }
    std::vector<float> w_host(static_cast<std::size_t>(k) * n);
    for (auto& v : w_host) { v = uniform(st) * 0.5F; }

    DeviceBuffer dx(x_bits.size() * 2), dw(w_host.size() * 4);
    dx.copy_from_host(x_bits.data(), dx.bytes);
    dw.copy_from_host(w_host.data(), dw.bytes);
    t::GuardedDeviceBuffer guard(static_cast<std::size_t>(n) * cols * 4);
    guard.fill(0xff);

    Tensor x(dx.p, DType::BF16, {k, cols});
    Tensor w(dw.p, DType::FP32, {k, n});
    Tensor out(guard.data(), DType::FP32, {n, cols});
    if (ws != nullptr) { ws->reset(); }
    infernix::ops::projection_fp32(x, w, out, nullptr, ws);
    t::cuda_synchronize();

    const std::string label =
        "projection_fp32_direct n=" + std::to_string(n) + " k=" + std::to_string(k) +
        " T=" + std::to_string(cols) + (ws != nullptr ? " splitk" : "");
    failures += guard.verify_guards(label);

    const std::vector<float> got =
        t::from_device<float>(guard.data(), static_cast<std::size_t>(n) * cols);

    double max_err = 0.0;
    double worst_bound = 0.0;
    for (int col = 0; col < cols; ++col) {
        if (cols > 16 && col > 3 && col < cols - 3 && (col % 17) != 0) { continue; }
        for (int row = 0; row < n; ++row) {
            if (n > 64 && (row % 11) != 0 && row != n - 1) { continue; }
            double dot = 0.0;
            double abs_sum = 0.0;
            for (int j = 0; j < k; ++j) {
                const double xv =
                    static_cast<double>(t::bf16_to_f32(x_bits[static_cast<std::size_t>(col) * k + j]));
                const double wv = static_cast<double>(w_host[static_cast<std::size_t>(row) * k + j]);
                dot += xv * wv;
                abs_sum += std::fabs(xv * wv);
            }
            const double g = static_cast<double>(got[static_cast<std::size_t>(col) * n + row]);
            const double err = std::fabs(g - dot);
            const double bound = std::max(1e-6, abs_sum * static_cast<double>(k) * (1.0 / 16777216.0));
            if (err > bound) {
                std::fprintf(stderr, "FAIL %s [%d,%d]: got=%.8g ref=%.8g err=%.3e bound=%.3e\n",
                             label.c_str(), row, col, g, dot, err, bound);
                ++failures;
                return;
            }
            max_err = std::max(max_err, err);
            worst_bound = std::max(worst_bound, bound);
        }
    }

    // Determinism across replay.
    t::GuardedDeviceBuffer guard2(static_cast<std::size_t>(n) * cols * 4);
    guard2.fill(0x55);
    Tensor out2(guard2.data(), DType::FP32, {n, cols});
    if (ws != nullptr) { ws->reset(); }
    infernix::ops::projection_fp32(x, w, out2, nullptr, ws);
    t::cuda_synchronize();
    const std::vector<float> got2 =
        t::from_device<float>(guard2.data(), static_cast<std::size_t>(n) * cols);
    if (got != got2) {
        std::fprintf(stderr, "FAIL %s: non-deterministic output across replay\n", label.c_str());
        ++failures;
    }

    // Column invariance: column 0 at T = cols (<= 8) must equal T = 1 bit-exact.
    if (cols > 1 && cols <= 8) {
        t::GuardedDeviceBuffer guard1(static_cast<std::size_t>(n) * 4);
        guard1.fill(0x33);
        Tensor x1(dx.p, DType::BF16, {k, 1});
        Tensor out1(guard1.data(), DType::FP32, {n, 1});
        if (ws != nullptr) { ws->reset(); }
        infernix::ops::projection_fp32(x1, w, out1, nullptr, ws);
        t::cuda_synchronize();
        const std::vector<float> got1 = t::from_device<float>(guard1.data(), static_cast<std::size_t>(n));
        if (!std::equal(got1.begin(), got1.end(), got.begin())) {
            std::fprintf(stderr, "FAIL %s: T=%d column 0 != T=1 bit-exact\n", label.c_str(), cols);
            ++failures;
        }
    }
}

} // namespace

int main() {
    if (t::cuda_unavailable()) { return 77; }
    try {
        infernix::WorkspaceArena ws(16ULL << 20);
        // Real shapes: mHC (24 x 20480), indexer weights (32 x 5120), MoE router (384 x 5120),
        // Engram wkv (10240 x 4096), covering narrow, 32x64, 64x64, and 64x128 wide TC + Split-K.
        for (infernix::WorkspaceArena* arena : {static_cast<infernix::WorkspaceArena*>(nullptr), &ws}) {
            run_case(24, 20480, 1, 101, arena);
            run_case(24, 20480, 6, 102, arena);
            run_case(24, 20480, 8, 102, arena);
            run_case(24, 20480, 130, 116, arena);
            run_case(32, 5120, 1, 104, arena);
            run_case(32, 5120, 6, 105, arena);
            run_case(32, 5120, 65, 106, arena);
            run_case(384, 5120, 1, 107, arena);
            run_case(384, 5120, 6, 108, arena);
            run_case(384, 5120, 129, 111, arena);
        }
        run_case(24, 20480, 33, 103, &ws);
        run_case(32, 5120, 9, 105, &ws);
        run_case(384, 5120, 9, 109, &ws);
        run_case(384, 5120, 64, 110, &ws);
        run_case(10240, 4096, 130, 117, &ws);
        // Unaligned K & small edge cases.
        run_case(17, 13, 1, 112, &ws);
        run_case(17, 13, 8, 113, &ws);
        run_case(17, 13, 19, 114, &ws);
        run_case(67, 19, 67, 115, &ws);
        // K % 8 == 0 but K % 32 != 0 (tail tile zero-fill in wide TC).
        run_case(24, 40, 65, 118, &ws);
        run_case(67, 40, 130, 119, &ws);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "projection_fp32_direct test exception: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
