// T0 independent FP64 oracle tests for `hashed_embedding_dequant_mxfp8` and
// `hashed_embedding_gate` (in-place and out-of-place, aligned and unaligned hidden widths).

#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/hashed_embedding.h"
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

std::uint32_t lcg(std::uint32_t& s) { return s = s * 1664525U + 1013904223U; }
float uniform(std::uint32_t& s) {
    return static_cast<float>(static_cast<std::int32_t>(lcg(s) >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
}

double fp8_e4m3_to_f64(std::uint8_t bits) {
    const bool neg    = (bits & 0x80u) != 0;
    const unsigned e  = (bits >> 3) & 0xFu;
    const unsigned m  = bits & 0x7u;
    if (e == 15 && m == 7) { return NAN; }
    const double val = (e == 0) ? std::ldexp(static_cast<double>(m), -9)
                                : std::ldexp(1.0 + static_cast<double>(m) / 8.0, static_cast<int>(e) - 7);
    return neg ? -val : val;
}

void test_dequant(int n_hash_cols, int head_dim, int block_size, int cols) {
    const int scales_per_row = head_dim / block_size;
    const int row_bytes      = head_dim + scales_per_row;
    const int total_rows     = n_hash_cols * cols;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(total_rows) * row_bytes);
    std::uint32_t st = static_cast<std::uint32_t>(n_hash_cols * 31 + head_dim + cols);
    for (int r = 0; r < total_rows; ++r) {
        std::uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
        for (int i = 0; i < head_dim; ++i) {
            std::uint8_t b = static_cast<std::uint8_t>(lcg(st) >> 24);
            if ((b & 0x7Fu) == 0x7Fu) { b = 0x7Eu; } // finite E4M3FN
            rp[i] = b;
        }
        for (int b = 0; b < scales_per_row; ++b) {
            rp[head_dim + b] = static_cast<std::uint8_t>(118 + (lcg(st) >> 28)); // 2^-9 .. 2^6
        }
    }

    DeviceBuffer d_raw(raw.size());
    d_raw.copy_from_host(raw.data(), d_raw.bytes);
    t::GuardedDeviceBuffer d_out(static_cast<std::size_t>(total_rows) * head_dim * 2);
    d_out.fill(0xaa);

    Tensor t_raw(d_raw.p, DType::U8, {n_hash_cols * row_bytes, cols});
    Tensor t_out(d_out.data(), DType::BF16, {n_hash_cols * head_dim, cols});
    infernix::ops::hashed_embedding_dequant_mxfp8(t_raw, head_dim, block_size, t_out, nullptr);
    t::cuda_synchronize();

    const std::string label = "engram_dequant H=" + std::to_string(n_hash_cols) + " D=" +
                              std::to_string(head_dim) + " T=" + std::to_string(cols);
    failures += d_out.verify_guards(label);
    const auto got = t::from_device<std::uint16_t>(d_out.data(), static_cast<std::size_t>(total_rows) * head_dim);

    int mismatches = 0;
    for (int r = 0; r < total_rows; ++r) {
        const std::uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
        for (int b = 0; b < scales_per_row; ++b) {
            const double sc = std::ldexp(1.0, static_cast<int>(rp[head_dim + b]) - 127);
            for (int i = 0; i < block_size; ++i) {
                const int d               = b * block_size + i;
                const double ref          = fp8_e4m3_to_f64(rp[d]) * sc;
                const std::uint16_t ref_b = t::f32_to_bf16(static_cast<float>(ref));
                if (got[static_cast<std::size_t>(r) * head_dim + d] != ref_b) { ++mismatches; }
            }
        }
    }
    if (mismatches > 0) {
        std::fprintf(stderr, "FAIL %s: %d bit mismatches\n", label.c_str(), mismatches);
        ++failures;
    }
}

void test_gate(int streams, int hidden, int cols, bool inplace) {
    std::uint32_t st = static_cast<std::uint32_t>(streams * 997 + hidden * 13 + cols + (inplace ? 7 : 0));
    std::vector<std::uint16_t> res_bits(static_cast<std::size_t>(streams) * hidden * cols);
    for (auto& b : res_bits) { b = t::f32_to_bf16(uniform(st) * 1.5F); }
    std::vector<float> kv_host(static_cast<std::size_t>(streams + 1) * hidden * cols);
    for (auto& v : kv_host) { v = uniform(st) * 1.5F; }
    std::vector<std::uint16_t> qw_bits(static_cast<std::size_t>(streams) * hidden);
    std::vector<std::uint16_t> kw_bits(static_cast<std::size_t>(streams) * hidden);
    for (auto& b : qw_bits) { b = t::f32_to_bf16(0.5F + uniform(st) * 0.4F); }
    for (auto& b : kw_bits) { b = t::f32_to_bf16(0.5F + uniform(st) * 0.4F); }

    t::GuardedDeviceBuffer d_res(res_bits.size() * 2);
    d_res.copy_from_host(res_bits.data(), d_res.bytes());
    DeviceBuffer d_kv(kv_host.size() * 4), d_qw(qw_bits.size() * 2), d_kw(kw_bits.size() * 2);
    d_kv.copy_from_host(kv_host.data(), d_kv.bytes);
    d_qw.copy_from_host(qw_bits.data(), d_qw.bytes);
    d_kw.copy_from_host(kw_bits.data(), d_kw.bytes);
    t::GuardedDeviceBuffer d_out(res_bits.size() * 2);
    d_out.fill(0xff);

    Tensor t_res(d_res.data(), DType::BF16, {streams * hidden, cols});
    Tensor t_kv(d_kv.p, DType::FP32, {(streams + 1) * hidden, cols});
    Tensor t_qw(d_qw.p, DType::BF16, {hidden, streams});
    Tensor t_kw(d_kw.p, DType::BF16, {hidden, streams});
    Tensor t_out(inplace ? d_res.data() : d_out.data(), DType::BF16, {streams * hidden, cols});

    const float eps   = 1.0e-20F;
    const float clamp = 1.0e-6F;
    infernix::ops::hashed_embedding_gate(t_res, t_kv, t_qw, t_kw, eps, clamp, t_out, nullptr);
    t::cuda_synchronize();

    const std::string label = "engram_gate S=" + std::to_string(streams) + " H=" +
                              std::to_string(hidden) + " T=" + std::to_string(cols) +
                              (inplace ? " inplace" : "");
    failures += (inplace ? d_res : d_out).verify_guards(label);
    const auto got_bits =
        t::from_device<std::uint16_t>(inplace ? d_res.data() : d_out.data(), res_bits.size());

    std::vector<double> got, ref;
    got.reserve(res_bits.size());
    ref.reserve(res_bits.size());
    for (int c = 0; c < cols; ++c) {
        const std::size_t rbase = static_cast<std::size_t>(c) * streams * hidden;
        const std::size_t kbase = static_cast<std::size_t>(c) * (streams + 1) * hidden;
        for (int s = 0; s < streams; ++s) {
            double h2 = 0.0, k2 = 0.0, dot = 0.0;
            for (int d = 0; d < hidden; ++d) {
                const double h = t::bf16_to_f32(res_bits[rbase + static_cast<std::size_t>(s) * hidden + d]);
                const double k = kv_host[kbase + static_cast<std::size_t>(s) * hidden + d];
                const double w = static_cast<double>(t::bf16_to_f32(qw_bits[static_cast<std::size_t>(s) * hidden + d])) *
                                 static_cast<double>(t::bf16_to_f32(kw_bits[static_cast<std::size_t>(s) * hidden + d]));
                h2 += h * h;
                k2 += k * k;
                dot += h * w * k;
            }
            const double rstd = (1.0 / std::sqrt(h2 / hidden + eps)) * (1.0 / std::sqrt(k2 / hidden + eps));
            const double sc   = dot * rstd / std::sqrt(static_cast<double>(hidden));
            const double mag  = std::sqrt(std::max(std::fabs(sc), static_cast<double>(clamp)));
            const double smag = std::copysign(mag, sc);
            const double gate = 1.0 / (1.0 + std::exp(-smag));
            for (int d = 0; d < hidden; ++d) {
                const std::size_t idx = rbase + static_cast<std::size_t>(s) * hidden + d;
                const double h        = t::bf16_to_f32(res_bits[idx]);
                const double v        = kv_host[kbase + static_cast<std::size_t>(streams) * hidden + d];
                got.push_back(t::bf16_to_f32(got_bits[idx]));
                ref.push_back(h + gate * v);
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
        test_dequant(24, 256, 32, 1);
        test_dequant(24, 256, 32, 8);
        test_dequant(24, 256, 32, 65);
        test_gate(4, 5120, 1, false);
        test_gate(4, 5120, 8, true);
        test_gate(4, 5120, 33, true);
        test_gate(2, 130, 5, false); // unaligned hidden scalar fallback
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hashed_embedding test exception: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
