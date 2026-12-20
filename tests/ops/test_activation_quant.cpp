// Simulated block activation quantization (`activation_quant_inplace`) against an exact host
// oracle across block sizes {16, 32, 64, 12} and all (codec, scale_format) combinations.

#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/activation_quant.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace t = infernix::test;
using infernix::DType;
using infernix::Tensor;
using infernix::ops::SimQuantCodec;
using infernix::ops::SimScaleFormat;

int failures = 0;

int host_ceil_log2_pow2(float x) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    const int exp            = static_cast<int>((bits >> 23) & 0xFFu);
    const std::uint32_t mant = bits & 0x7FFFFFu;
    return exp - 127 + (mant != 0 ? 1 : 0);
}

float host_pow2(int exp) {
    const std::uint32_t bits = static_cast<std::uint32_t>((exp + 127) << 23);
    float f                  = 0.0F;
    std::memcpy(&f, &bits, 4);
    return f;
}

float host_e4m3_roundtrip(float x) {
    const bool neg = std::signbit(x);
    float a        = std::fabs(x);
    if (a >= 448.0F) { return neg ? -448.0F : 448.0F; }
    // E4M3FN: bias 7, 3 mantissa bits, no inf, NaN at exp=15 mant=7 (max finite = 448).
    // Subnormals: 2^-9 * m (m in 0..7); normals: 2^(e-7) * (1 + m/8) for e in 1..15.
    double best     = 0.0;
    double best_err = std::fabs(static_cast<double>(a));
    auto consider   = [&](double cand) {
        const double err = std::fabs(cand - static_cast<double>(a));
        if (err < best_err) {
            best_err = err;
            best     = cand;
        } else if (err == best_err) {
            // Round to nearest even: pick even LSB (even mantissa).
            best = cand;
        }
    };
    // Exact exhaustive search over all 127 non-negative finite E4M3FN encodings (fast, exact tie-to-even).
    int best_code = 0;
    best_err      = 1e30;
    for (int code = 0; code <= 126; ++code) {
        const int e = (code >> 3) & 15;
        const int m = code & 7;
        const double val = (e == 0) ? std::ldexp(static_cast<double>(m), -9)
                                    : std::ldexp(1.0 + static_cast<double>(m) / 8.0, e - 7);
        const double err = std::fabs(val - static_cast<double>(a));
        if (err < best_err || (err == best_err && (code & 1) == 0 && (best_code & 1) == 1)) {
            best_err  = err;
            best      = val;
            best_code = code;
        }
    }
    (void)consider;
    return neg ? -static_cast<float>(best) : static_cast<float>(best);
}

float host_e2m1(float x) {
    const float a = std::fabs(x);
    float v       = 6.0F;
    if (a <= 0.25F) {
        v = 0.0F;
    } else if (a < 0.75F) {
        v = 0.5F;
    } else if (a <= 1.25F) {
        v = 1.0F;
    } else if (a < 1.75F) {
        v = 1.5F;
    } else if (a <= 2.5F) {
        v = 2.0F;
    } else if (a < 3.5F) {
        v = 3.0F;
    } else if (a <= 5.0F) {
        v = 4.0F;
    }
    return std::copysign(v, x);
}

void run_case(int rows, int cols, int block_size, SimQuantCodec codec, SimScaleFormat fmt) {
    std::vector<std::uint16_t> in_bits(static_cast<std::size_t>(rows) * cols);
    std::uint32_t st = static_cast<std::uint32_t>(rows * 17 + cols * 31 + block_size * 7 +
                                                  static_cast<int>(codec) * 3 + static_cast<int>(fmt));
    for (std::size_t i = 0; i < in_bits.size(); ++i) {
        st = st * 1664525U + 1013904223U;
        const float v = static_cast<float>(static_cast<std::int32_t>(st >> 8) - (1 << 23)) /
                        static_cast<float>(1 << 23);
        in_bits[i] = t::f32_to_bf16(v * 3.5F);
    }

    t::GuardedDeviceBuffer dx(in_bits.size() * 2);
    dx.copy_from_host(in_bits.data(), dx.bytes());
    Tensor x(dx.data(), DType::BF16, {rows, cols});
    infernix::ops::activation_quant_inplace(x, block_size, codec, fmt, nullptr);
    t::cuda_synchronize();

    const std::string label = "act_quant D=" + std::to_string(rows) + " T=" + std::to_string(cols) +
                              " B=" + std::to_string(block_size) +
                              (codec == SimQuantCodec::Fp8E4m3 ? " fp8" : " fp4") +
                              (fmt == SimScaleFormat::E8M0 ? " e8m0" : " e4m3");
    failures += dx.verify_guards(label);

    const auto got = t::from_device<std::uint16_t>(dx.data(), in_bits.size());

    const int nblocks = rows / block_size;
    int mismatches    = 0;
    for (int c = 0; c < cols; ++c) {
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t base = static_cast<std::size_t>(c) * rows + static_cast<std::size_t>(b) * block_size;
            float amax             = 0.0F;
            for (int i = 0; i < block_size; ++i) {
                amax = std::max(amax, std::fabs(t::bf16_to_f32(in_bits[base + i])));
            }
            float scale = 1.0F;
            if (codec == SimQuantCodec::Fp8E4m3) {
                const float fl = std::max(amax, 1.0e-4F);
                scale = (fmt == SimScaleFormat::E8M0)
                            ? host_pow2(host_ceil_log2_pow2(fl * (1.0F / 448.0F)))
                            : (fl * (1.0F / 448.0F));
            } else if (fmt == SimScaleFormat::E4M3) {
                const float fl = std::max(amax, 6.0F * 0.001953125F);
                scale          = host_e4m3_roundtrip(fl / 6.0F);
            } else {
                const float fl = std::max(amax, 6.0F * 1.1754943508222875e-38F);
                scale          = host_pow2(host_ceil_log2_pow2(fl / 6.0F));
            }
            if (!(scale > 0.0F)) { scale = 1.0F; }
            for (int i = 0; i < block_size; ++i) {
                const float v  = t::bf16_to_f32(in_bits[base + i]) / scale;
                const float q  = (codec == SimQuantCodec::Fp8E4m3)
                                     ? host_e4m3_roundtrip(std::clamp(v, -448.0F, 448.0F))
                                     : host_e2m1(std::clamp(v, -6.0F, 6.0F));
                const std::uint16_t ref_b = t::f32_to_bf16(q * scale);
                if (got[base + i] != ref_b) {
                    if (mismatches < 3) {
                        std::fprintf(stderr, "FAIL %s [%d,%d]: got=0x%04x ref=0x%04x\n",
                                     label.c_str(), c, b * block_size + i, got[base + i], ref_b);
                    }
                    ++mismatches;
                }
            }
        }
    }
    if (mismatches > 0) {
        std::fprintf(stderr, "FAIL %s: %d mismatches\n", label.c_str(), mismatches);
        ++failures;
    }
}

} // namespace

int main() {
    if (t::cuda_unavailable()) { return 77; }
    try {
        for (auto codec : {SimQuantCodec::Fp8E4m3, SimQuantCodec::Fp4E2m1}) {
            for (auto fmt : {SimScaleFormat::E8M0, SimScaleFormat::E4M3}) {
                run_case(512, 7, 16, codec, fmt);
                run_case(512, 9, 32, codec, fmt);
                run_case(512, 5, 64, codec, fmt);
                run_case(96, 3, 12, codec, fmt); // generic fallback path
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "activation_quant test exception: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
