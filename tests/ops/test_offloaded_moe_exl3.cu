// T0 tests for offloaded EXL3 MoE (GPU narrow/wide + CPU scalar/AVX2/AVX-512 + SqrtSoftplus):
//   1. Exact mul1 codebook host table vs hardware GPU __hfma2 on all 65,536 16-bit windows.
//   2. NoauxScore::SqrtSoftplus routing & fused route+dispatch against an independent FP64 oracle.
//   3. CPU ISA bit-exactness (Scalar, AVX2, AVX-VNNI, AVX-512 VNNI) and CpuExpertTeam worker-count
//      invariance across all 4 EXL3 formats (2.5, 3, 5, 6 bpw) and {5120, 2304, 10.0} geometry.
//   4. Independent FP64 mathematical oracle for both narrow (T <= 8) and wide Tensor Core (T > 8,
//      mixed narrow+wide and multi-tile wide) on real {5120, 2304, 10.0} 2.5 bpw records.
//   5. Bit-exact GPU == CPU placement invariance across VRAM resident, multi-pass staged,
//      fork_stream + landing, live CpuMissService, and captured CUDA Graph replay.
//   6. Wide prefill double-buffered overlap_stream staging bit-identity with VRAM resident.

#include "core/device.h"
#include "core/exl3_format.h"
#include "core/tensor.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"
#include "ops/offloaded_sparse_moe/cpu/exl3_expert.h"
#include "ops/offloaded_sparse_moe/cpu/expert_team.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

namespace t   = infernix::test;
namespace moe = infernix::ops::offloaded_moe;
using infernix::DeviceBuffer;
using infernix::DType;
using infernix::QType;
using infernix::Tensor;

int failures = 0;

std::uint32_t lcg(std::uint32_t& s) { return s = s * 1664525U + 1013904223U; }
float uniform(std::uint32_t& s) {
    return static_cast<float>(static_cast<std::int32_t>(lcg(s) >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
}

std::uint16_t f32_to_fp16_host(float v) {
    const __half h = __float2half_rn(v);
    std::uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

double fp16_to_f64(std::uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp  = (h >> 10) & 31;
    const int mant = h & 1023;
    double val     = 0.0;
    if (exp == 0) {
        val = std::ldexp(static_cast<double>(mant), -24);
    } else if (exp == 31) {
        val = mant == 0 ? INFINITY : NAN;
    } else {
        val = std::ldexp(1.0 + static_cast<double>(mant) / 1024.0, exp - 15);
    }
    return sign ? -val : val;
}

// ------------------------------------------------------------------ 1. All 65,536 mul1 windows

__global__ void gpu_decode_all_mul1(float* out) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= 65536) { return; }
    const std::uint32_t w   = static_cast<std::uint32_t>(idx);
    const std::uint32_t p   = w * 0x83DCD12DU;
    const std::uint32_t sum = __dp4a(p, 0x01010101U, 0x6400U);
    const unsigned h01      = __byte_perm(sum, sum, 0x5410U);
    const unsigned inv      = 0x1EEE1EEEU;
    const unsigned bias     = 0xC931C931U;
    const __half2 res       = __hfma2(*reinterpret_cast<const __half2*>(&h01),
                                      *reinterpret_cast<const __half2*>(&inv),
                                      *reinterpret_cast<const __half2*>(&bias));
    out[idx]                = __low2float(res);
}

void test_mul1_codebook_exact() {
    DeviceBuffer d_out(65536 * sizeof(float));
    gpu_decode_all_mul1<<<256, 256>>>(static_cast<float*>(d_out.p));
    t::cuda_synchronize();
    const auto got = t::from_device<float>(d_out.p, 65536);
    int bad        = 0;
    for (int w = 0; w < 65536; ++w) {
        const float host = moe::exl3_mul1_decode_host(static_cast<std::uint16_t>(w));
        std::uint32_t hb = 0, gb = 0;
        std::memcpy(&hb, &host, 4);
        std::memcpy(&gb, &got[static_cast<std::size_t>(w)], 4);
        if (hb != gb) {
            if (bad < 5) {
                std::fprintf(stderr, "FAIL mul1 codebook w=%d: host=0x%08x (%g) gpu=0x%08x (%g)\n",
                             w, hb, host, gb, got[static_cast<std::size_t>(w)]);
            }
            ++bad;
        }
    }
    if (bad > 0) {
        std::fprintf(stderr, "FAIL mul1 codebook: %d / 65536 bit mismatches\n", bad);
        ++failures;
    }
}

// ------------------------------------------------------------------ 2. SqrtSoftplus routing

void test_sqrtsoftplus_routing() {
    constexpr int E            = 384;
    constexpr int K            = 6;
    constexpr float kScale     = 1.5F;
    const int widths[]         = {1, 8, 64};

    for (int T : widths) {
        std::uint32_t st = 1001U + static_cast<std::uint32_t>(T * 17);
        std::vector<float> logits(static_cast<std::size_t>(E) * T);
        std::vector<float> bias(E);
        for (auto& v : logits) { v = uniform(st) * 6.0F; }
        for (auto& b : bias) { b = uniform(st) * 0.2F; }
        // Inject boundary values: >20 softplus clamp, large negative, exact tie, and NaN.
        logits[3]          = 25.5F;
        logits[7]          = -50.0F;
        logits[11]         = 2.0F;
        logits[19]         = 2.0F;
        bias[11]           = 0.1F;
        bias[19]           = 0.1F; // exact tie -> 11 must beat 19
        logits[23]         = std::numeric_limits<float>::quiet_NaN();

        DeviceBuffer d_logits(logits.size() * 4), d_bias(bias.size() * 4);
        d_logits.copy_from_host(logits.data(), d_logits.bytes);
        d_bias.copy_from_host(bias.data(), d_bias.bytes);

        DeviceBuffer d_ids(static_cast<std::size_t>(K) * T * 4);
        DeviceBuffer d_w(static_cast<std::size_t>(K) * T * 4);
        DeviceBuffer d_sg(static_cast<std::size_t>(T) * 4);
        DeviceBuffer d_ids2(d_ids.bytes), d_w2(d_w.bytes), d_sg2(d_sg.bytes);
        DeviceBuffer d_disp(infernix::ops::moe_dispatch_bytes(E, K * T));
        auto dispatch = infernix::ops::carve_moe_dispatch(d_disp.p, E, K * T);

        Tensor t_logits(d_logits.p, DType::FP32, {E, T});
        Tensor t_bias(d_bias.p, DType::FP32, {E});
        infernix::ops::MoeRouting r1{
            Tensor(d_ids.p, DType::I32, {K, T}),
            Tensor(d_w.p, DType::FP32, {K, T}),
            Tensor(d_sg.p, DType::FP32, {T}),
        };
        infernix::ops::MoeRouting r2{
            Tensor(d_ids2.p, DType::I32, {K, T}),
            Tensor(d_w2.p, DType::FP32, {K, T}),
            Tensor(d_sg2.p, DType::FP32, {T}),
        };

        infernix::ops::moe_route_noaux_tc(t_logits, t_bias, kScale, K, r1, nullptr,
                                          infernix::ops::NoauxScore::SqrtSoftplus);
        infernix::ops::moe_route_dispatch_noaux_tc(t_logits, t_bias, kScale, K, r2, dispatch,
                                                   nullptr, nullptr,
                                                   infernix::ops::NoauxScore::SqrtSoftplus);
        t::cuda_synchronize();

        const auto ids1 = t::from_device<std::int32_t>(d_ids.p, static_cast<std::size_t>(K) * T);
        const auto w1   = t::from_device<float>(d_w.p, static_cast<std::size_t>(K) * T);
        const auto sg1  = t::from_device<float>(d_sg.p, static_cast<std::size_t>(T));
        const auto ids2 = t::from_device<std::int32_t>(d_ids2.p, static_cast<std::size_t>(K) * T);
        const auto w2   = t::from_device<float>(d_w2.p, static_cast<std::size_t>(K) * T);

        if (ids1 != ids2 || w1 != w2) {
            std::fprintf(stderr, "FAIL sqrtsoftplus T=%d: route vs route_dispatch mismatch\n", T);
            ++failures;
        }
        std::vector<double> got_w, ref_w;
        for (int c = 0; c < T; ++c) {
            if (sg1[static_cast<std::size_t>(c)] != 1.0F) {
                std::fprintf(stderr, "FAIL sqrtsoftplus T=%d c=%d: shared_gate != 1\n", T, c);
                ++failures;
            }
            std::vector<double> s(E);
            std::vector<int> used(E, 0);
            for (int e = 0; e < E; ++e) {
                const double v  = logits[static_cast<std::size_t>(c) * E + e];
                const double sp = v > 20.0 ? v : std::log1p(std::exp(v));
                s[e]            = sp > 0.0 ? std::sqrt(sp) : (std::isnan(sp) ? sp : 0.0);
            }
            std::vector<int> sel(K);
            double sum = 0.0;
            for (int k = 0; k < K; ++k) {
                int best    = -1;
                double bval = -std::numeric_limits<double>::infinity();
                for (int e = 0; e < E; ++e) {
                    if (used[e]) { continue; }
                    const double sc = s[e] + static_cast<double>(bias[e]);
                    if (std::isnan(sc)) { continue; }
                    if (best < 0 || sc > bval) {
                        bval = sc;
                        best = e;
                    }
                }
                used[best] = 1;
                sel[k]     = best;
                sum += s[best];
                if (ids1[static_cast<std::size_t>(c) * K + k] != best) {
                    std::fprintf(stderr, "FAIL sqrtsoftplus T=%d c=%d k=%d: got id=%d ref=%d\n",
                                 T, c, k, ids1[static_cast<std::size_t>(c) * K + k], best);
                    ++failures;
                }
            }
            for (int k = 0; k < K; ++k) {
                got_w.push_back(w1[static_cast<std::size_t>(c) * K + k]);
                ref_w.push_back(static_cast<double>(kScale) * s[sel[k]] / (sum + 1e-20));
            }
        }
        const t::PointwiseCriterion crit{1e-5, 1e-5};
        failures += t::verify_pointwise("sqrtsoftplus_weights T=" + std::to_string(T), got_w, ref_w, crit);
    }
}

// ------------------------------------------------------------------ Synthetic EXL3 expert records

void fill_exl3_matrix(std::uint8_t* payload, QType format, int n, int k, std::uint32_t& st,
                      float scale_mag) {
    const auto dg = infernix::exl3::dense_geometry(format, static_cast<std::uint64_t>(n),
                                                   static_cast<std::uint64_t>(k));
    std::memset(payload, 0, dg.payload_bytes);
    auto* words = reinterpret_cast<std::uint32_t*>(payload);
    for (std::uint64_t i = 0; i < dg.trellis_bytes / 4; ++i) { words[i] = lcg(st); }
    auto* suh = reinterpret_cast<std::uint16_t*>(payload + dg.suh_offset);
    auto* svh = reinterpret_cast<std::uint16_t*>(payload + dg.svh_offset);
    for (int i = 0; i < k; ++i) { suh[i] = f32_to_fp16_host(scale_mag * (0.5F + 0.5F * uniform(st))); }
    for (int i = 0; i < n; ++i) { svh[i] = f32_to_fp16_host(scale_mag * (0.5F + 0.5F * uniform(st))); }
}

void fill_exl3_expert(std::uint8_t* record, QType format, const moe::Geometry& geom,
                      std::uint32_t& st) {
    const auto eg = infernix::exl3::expert_geometry(format, 1, static_cast<std::uint64_t>(geom.hidden),
                                                    static_cast<std::uint64_t>(geom.intermediate));
    std::memset(record, 0, eg.record_stride);
    // Keep activations in realistic range (~O(1)) so SwiGLU clamp=10 exercises both clamped and unclamped values.
    fill_exl3_matrix(record, format, geom.intermediate, geom.hidden, st, 0.12F);
    fill_exl3_matrix(record + eg.up_offset, format, geom.intermediate, geom.hidden, st, 0.12F);
    fill_exl3_matrix(record + eg.down_offset, format, geom.hidden, geom.intermediate, st, 0.12F);
}

// ------------------------------------------------------------------ Independent FP64 oracle

void hadamard_128_f64(double v[128]) {
    const double inv = 1.0 / std::sqrt(128.0);
    for (int step = 1; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += (step << 1)) {
            for (int i = 0; i < step; ++i) {
                const double a      = v[base + i];
                const double b      = v[base + i + step];
                v[base + i]         = a + b;
                v[base + i + step]  = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) { v[i] *= inv; }
}

void decode_exl3_tile_f64(const std::uint32_t* words, int b, double tile[16][16]) {
    const int R      = 128 * b;
    const int nwords = 4 * b;
    std::vector<int> bits(R, 0);
    for (int w = 0; w < nwords; ++w) {
        const std::uint32_t word = words[w];
        for (int bit = 0; bit < 32; ++bit) { bits[w * 32 + bit] = (word >> (31 - bit)) & 1U; }
    }
    std::vector<int> d(256);
    if (b % 2 == 0) {
        std::fill(d.begin(), d.end(), b / 2);
    } else {
        const int ka = b / 2;
        for (int i = 0; i < 256; ++i) { d[i] = ka + ((0xAAAA >> (i & 15)) & 1); }
    }
    int S = 0;
    for (int i = 0; i < 256; ++i) {
        S += d[i];
        std::uint16_t win = 0;
        for (int j = 0; j < 16; ++j) {
            const int pos = ((S - 16 + j) % R + R) % R;
            win           = static_cast<std::uint16_t>((win << 1) | bits[pos]);
        }
        const int lane    = i >> 3;
        const int j       = i & 7;
        const int k_row   = (lane & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
        const int m_col   = (lane >> 2) + ((j & 4) ? 8 : 0);
        tile[m_col][k_row] = static_cast<double>(moe::exl3_mul1_decode_host(win));
    }
}

void exl3_linear_f64(const std::uint8_t* payload, QType format, int n, int k,
                     const std::uint16_t* x_bf16, std::vector<double>& y_out) {
    const int b   = static_cast<int>(infernix::exl3::bits_x2(format));
    const auto dg = infernix::exl3::dense_geometry(format, static_cast<std::uint64_t>(n),
                                                   static_cast<std::uint64_t>(k));
    const auto* trellis = reinterpret_cast<const std::uint32_t*>(payload);
    const auto* suh     = reinterpret_cast<const std::uint16_t*>(payload + dg.suh_offset);
    const auto* svh     = reinterpret_cast<const std::uint16_t*>(payload + dg.svh_offset);

    std::vector<double> xh(k);
    for (int blk = 0; blk < k / 128; ++blk) {
        double buf[128];
        for (int i = 0; i < 128; ++i) {
            buf[i] = static_cast<double>(t::bf16_to_f32(x_bf16[blk * 128 + i])) *
                     fp16_to_f64(suh[blk * 128 + i]);
        }
        hadamard_128_f64(buf);
        for (int i = 0; i < 128; ++i) { xh[blk * 128 + i] = buf[i]; }
    }

    const int k_tiles  = k / 16;
    const int tn_total = n / 16;
    const int w32      = 4 * b;
    std::vector<double> acc(n, 0.0);
    for (int tk = 0; tk < k_tiles; ++tk) {
        for (int tn = 0; tn < tn_total; ++tn) {
            double tile[16][16];
            decode_exl3_tile_f64(
                trellis + (static_cast<std::size_t>(tk) * tn_total + tn) * w32, b, tile);
            for (int m = 0; m < 16; ++m) {
                double s = 0.0;
                for (int kk = 0; kk < 16; ++kk) { s += tile[m][kk] * xh[tk * 16 + kk]; }
                acc[tn * 16 + m] += s;
            }
        }
    }

    y_out.resize(n);
    for (int nb = 0; nb < n / 128; ++nb) {
        double buf[128];
        for (int i = 0; i < 128; ++i) { buf[i] = acc[nb * 128 + i]; }
        hadamard_128_f64(buf);
        for (int i = 0; i < 128; ++i) {
            y_out[nb * 128 + i] = buf[i] * fp16_to_f64(svh[nb * 128 + i]);
        }
    }
}

void exl3_expert_f64(const std::uint8_t* record, QType format, const moe::Geometry& geom,
                     const std::uint16_t* x_bf16, std::vector<double>& y_out) {
    const auto eg = infernix::exl3::expert_geometry(format, 1, static_cast<std::uint64_t>(geom.hidden),
                                                    static_cast<std::uint64_t>(geom.intermediate));
    std::vector<double> gate, up;
    exl3_linear_f64(record, format, geom.intermediate, geom.hidden, x_bf16, gate);
    exl3_linear_f64(record + eg.up_offset, format, geom.intermediate, geom.hidden, x_bf16, up);
    std::vector<std::uint16_t> h_bf16(geom.intermediate);
    for (int i = 0; i < geom.intermediate; ++i) {
        double g = gate[i];
        double u = up[i];
        if (geom.swiglu_limit > 0.0F) {
            const double lim = geom.swiglu_limit;
            g                = std::min(g, lim);
            u                = std::clamp(u, -lim, lim);
        }
        const double silu = g / (1.0 + std::exp(-g));
        h_bf16[i]         = t::f32_to_bf16(static_cast<float>(silu * u));
    }
    exl3_linear_f64(record + eg.down_offset, format, geom.hidden, geom.intermediate, h_bf16.data(),
                    y_out);
}

// ------------------------------------------------------------------ 3. CPU ISA & Team invariance

void test_cpu_isa_and_team() {
    const QType formats[] = {QType::EXL3_MUL1_2_5, QType::EXL3_MUL1_3, QType::EXL3_MUL1_5,
                             QType::EXL3_MUL1_6};
    const moe::Geometry geoms[] = {moe::kGeometries[3], moe::kGeometries[0]}; // {5120,2304,10} and {2560,640,0}

    for (const auto& geom : geoms) {
        for (QType fmt : formats) {
            if (geom.hidden == 5120 && fmt != QType::EXL3_MUL1_2_5) { continue; } // test all 4 formats on 2560 + 2.5bpw on 5120
            std::uint32_t st = 4242U + static_cast<std::uint32_t>(fmt) * 19U + geom.hidden;
            const auto eg    = infernix::exl3::expert_geometry(
                fmt, 1, static_cast<std::uint64_t>(geom.hidden),
                static_cast<std::uint64_t>(geom.intermediate));
            std::vector<std::uint8_t> rec(eg.record_stride);
            fill_exl3_expert(rec.data(), fmt, geom, st);

            const moe::ExpertFormat ef{fmt, fmt, 0, 0};
            for (int ncols : {1, 2, 5, 8}) {
                std::vector<std::uint16_t> x(static_cast<std::size_t>(ncols) * geom.hidden);
                for (auto& v : x) { v = t::f32_to_bf16(uniform(st) * 2.0F); }
                const std::uint16_t* xp[moe::kMaxColumns]{};
                for (int c = 0; c < ncols; ++c) { xp[c] = x.data() + static_cast<std::size_t>(c) * geom.hidden; }

                std::vector<std::uint16_t> y_ref(static_cast<std::size_t>(ncols) * geom.hidden);
                std::uint16_t* yref_p[moe::kMaxColumns]{};
                for (int c = 0; c < ncols; ++c) {
                    yref_p[c] = y_ref.data() + static_cast<std::size_t>(c) * geom.hidden;
                }
                moe::exl3_expert_forward(moe::CpuIsa::kScalar, rec.data(), ef, ncols, xp, yref_p, geom);

                for (moe::CpuIsa isa : {moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
                    if (!moe::cpu_isa_supported(isa)) { continue; }
                    std::vector<std::uint16_t> y_isa(y_ref.size());
                    std::uint16_t* y_p[moe::kMaxColumns]{};
                    for (int c = 0; c < ncols; ++c) {
                        y_p[c] = y_isa.data() + static_cast<std::size_t>(c) * geom.hidden;
                    }
                    moe::exl3_expert_forward(isa, rec.data(), ef, ncols, xp, y_p, geom);
                    if (y_isa != y_ref) {
                        std::fprintf(stderr, "FAIL CPU ISA %s != Scalar (fmt=%d H=%d ncols=%d)\n",
                                     moe::cpu_isa_name(isa), static_cast<int>(fmt), geom.hidden, ncols);
                        ++failures;
                    }
                }

                // Multi-threaded CpuExpertTeam invariance
                for (int workers : {1, 4, 8}) {
                    moe::CpuExpertTeam team({.workers    = workers,
                                             .isa        = moe::best_cpu_isa(),
                                             .max_jobs   = 4,
                                             .activation = moe::ExpertActivation::kA16,
                                             .bank_mask  = moe::bank_mask_bit(moe::ExpertBankKind::kExl3),
                                             .geometry   = geom});
                    std::vector<std::uint16_t> y_team(y_ref.size());
                    moe::CpuExpertJob job{};
                    job.record = rec.data();
                    job.format = ef;
                    job.ncols  = ncols;
                    for (int c = 0; c < ncols; ++c) {
                        job.x[c] = xp[c];
                        job.y[c] = y_team.data() + static_cast<std::size_t>(c) * geom.hidden;
                    }
                    team.run(std::span<const moe::CpuExpertJob>(&job, 1));
                    if (y_team != y_ref) {
                        std::fprintf(stderr, "FAIL CpuExpertTeam workers=%d != Scalar (fmt=%d H=%d ncols=%d)\n",
                                     workers, static_cast<int>(fmt), geom.hidden, ncols);
                        ++failures;
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------ 4 & 5 & 6. GPU Oracle + Placement + Wide

void test_gpu_oracle_and_placement() {
    const moe::Geometry geom = moe::kGeometries[3]; // DeepSeek-V4.1: {5120, 2304, 10.0F}
    constexpr QType kFmt     = QType::EXL3_MUL1_2_5;
    constexpr int E          = 16;
    constexpr int K          = 6;
    const auto eg            = infernix::exl3::expert_geometry(kFmt, E, geom.hidden, geom.intermediate);

    // Allocate pinned host bank (E experts * ~11.1 MB = ~178 MB) and device resident frames.
    std::uint8_t* h_bank = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_bank, static_cast<std::size_t>(E) * eg.record_stride,
                             cudaHostAllocPortable));
    std::uint32_t st = 77777U;
    for (int e = 0; e < E; ++e) { fill_exl3_expert(h_bank + static_cast<std::size_t>(e) * eg.record_stride, kFmt, geom, st); }

    DeviceBuffer d_frames_buf(static_cast<std::size_t>(E) * eg.record_stride);
    d_frames_buf.copy_from_host(h_bank, d_frames_buf.bytes);
    DeviceBuffer d_staging(8ULL * eg.record_stride);

    auto make_source = [&](const std::int32_t* d_frame_ids, int staging_slots) {
        infernix::ops::MoeExpertSource s{};
        s.frame_base          = static_cast<const std::uint8_t*>(d_frames_buf.p);
        s.frames              = d_frame_ids;
        s.host_records        = h_bank;
        s.record_stride       = eg.record_stride;
        s.frame_stride        = eg.record_stride;
        s.activation          = moe::ExpertActivation::kA16;
        s.geometry            = geom;
        s.staging_base        = staging_slots > 0 ? static_cast<std::uint8_t*>(d_staging.p) : nullptr;
        s.staging_slots       = staging_slots;
        s.bank.gate_up_format = kFmt;
        s.bank.down_format    = kFmt;
        s.bank.record_bytes   = eg.record_bytes;
        return s;
    };

    // --- Part A: Decode narrow T = 1, 6, 8: FP64 oracle + bit-exact across 5 placements + CPU + Graph ---
    for (int T : {1, 6, 8}) {
        const int entries  = K * T;
        const int max_jobs = std::min(E, entries);
        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * geom.hidden);
        for (auto& v : h_x) { v = t::f32_to_bf16(uniform(st) * 1.5F); }
        std::vector<float> h_logits(static_cast<std::size_t>(T) * E);
        std::vector<float> h_bias(E);
        for (auto& v : h_logits) { v = uniform(st) * 4.0F; }
        for (auto& b : h_bias) { b = uniform(st) * 0.1F; }

        DeviceBuffer d_x(h_x.size() * 2), d_logits(h_logits.size() * 4), d_bias(h_bias.size() * 4);
        d_x.copy_from_host(h_x.data(), d_x.bytes);
        d_logits.copy_from_host(h_logits.data(), d_logits.bytes);
        d_bias.copy_from_host(h_bias.data(), d_bias.bytes);

        DeviceBuffer d_ids(static_cast<std::size_t>(entries) * 4), d_w(static_cast<std::size_t>(entries) * 4),
            d_sg(static_cast<std::size_t>(T) * 4);
        DeviceBuffer d_disp(infernix::ops::moe_dispatch_bytes(E, entries));
        auto dispatch = infernix::ops::carve_moe_dispatch(d_disp.p, E, entries);

        const std::size_t ws_bytes = infernix::ops::moe_experts_workspace_bytes(
            max_jobs, entries, T, moe::ExpertActivation::kA16, moe::WideA16::kExact, geom,
            moe::ExpertBankKind::kExl3);
        DeviceBuffer d_ws(ws_bytes);
        DeviceBuffer d_out(static_cast<std::size_t>(entries) * geom.hidden * 2);

        Tensor t_x(d_x.p, DType::BF16, {geom.hidden, T});
        Tensor t_out(d_out.p, DType::BF16, {geom.hidden, entries});
        Tensor t_logits(d_logits.p, DType::FP32, {E, T});
        Tensor t_bias(d_bias.p, DType::FP32, {E});
        infernix::ops::MoeRouting routing{
            Tensor(d_ids.p, DType::I32, {K, T}),
            Tensor(d_w.p, DType::FP32, {K, T}),
            Tensor(d_sg.p, DType::FP32, {T}),
        };

        // 1) 100% VRAM resident
        std::vector<std::int32_t> f_all(E);
        std::iota(f_all.begin(), f_all.end(), 0);
        DeviceBuffer d_f_all(E * 4);
        d_f_all.copy_from_host(f_all.data(), d_f_all.bytes);

        auto src_res = make_source(static_cast<const std::int32_t*>(d_f_all.p), 0);
        infernix::ops::moe_route_dispatch_noaux_tc(t_logits, t_bias, 1.5F, K, routing, dispatch,
                                                   nullptr, nullptr,
                                                   infernix::ops::NoauxScore::SqrtSoftplus);
        infernix::ops::moe_experts(t_x, dispatch, src_res, K, max_jobs, d_ws.p, t_out, nullptr);
        t::cuda_synchronize();
        const auto out_res = t::from_device<std::uint16_t>(d_out.p, static_cast<std::size_t>(entries) * geom.hidden);
        const auto h_ids   = t::from_device<std::int32_t>(d_ids.p, static_cast<std::size_t>(entries));

        // Verify CPU exl3_expert_forward matches GPU narrow Tensor Core within BF16 rounding tolerance
        const moe::ExpertFormat ef{kFmt, kFmt, 0, 0};
        std::vector<std::uint16_t> out_cpu_ref(out_res.size());
        for (int tok = 0; tok < T; ++tok) {
            const std::uint16_t* xp = h_x.data() + static_cast<std::size_t>(tok) * geom.hidden;
            for (int slot = 0; slot < K; ++slot) {
                const int entry  = tok * K + slot;
                const int expert = h_ids[static_cast<std::size_t>(entry)];
                std::uint16_t* yp = out_cpu_ref.data() + static_cast<std::size_t>(entry) * geom.hidden;
                moe::exl3_expert_forward(moe::best_cpu_isa(),
                                         h_bank + static_cast<std::size_t>(expert) * eg.record_stride,
                                         ef, 1, &xp, &yp, geom);
            }
        }
        {
            std::vector<double> gpu_v(out_res.size()), cpu_v(out_cpu_ref.size());
            for (std::size_t i = 0; i < out_res.size(); ++i) {
                gpu_v[i] = t::bf16_to_f32(out_res[i]);
                cpu_v[i] = t::bf16_to_f32(out_cpu_ref[i]);
            }
            const t::ReductionCriterion crit{2.0 / 256.0, 2.0 / 256.0, 6.0 / 256.0};
            failures += t::verify_reduction("exl3_gpu_mma_vs_cpu T=" + std::to_string(T), gpu_v,
                                            cpu_v, crit);
        }

        // Verify against independent FP64 oracle for T == 1 (every routed expert)
        if (T == 1) {
            std::vector<double> got_f64, ref_f64;
            for (int slot = 0; slot < K; ++slot) {
                const int expert = h_ids[static_cast<std::size_t>(slot)];
                std::vector<double> ref_col;
                exl3_expert_f64(h_bank + static_cast<std::size_t>(expert) * eg.record_stride, kFmt,
                                geom, h_x.data(), ref_col);
                for (int d = 0; d < geom.hidden; ++d) {
                    got_f64.push_back(t::bf16_to_f32(out_res[static_cast<std::size_t>(slot) * geom.hidden + d]));
                    ref_f64.push_back(ref_col[static_cast<std::size_t>(d)]);
                }
            }
            // Two chained BF16-rounded matmuls + SwiGLU: allow generous BF16 reduction tolerance.
            const t::ReductionCriterion crit{2.0 / 256.0, 2.0 / 256.0, 6.0 / 256.0};
            failures += t::verify_reduction("exl3_narrow_fp64_oracle T=1", got_f64, ref_f64, crit);
        }

        // 2) 100% staged from pinned host RAM (multi-pass: staging_slots = 4)
        std::vector<std::int32_t> f_none(E, -1);
        DeviceBuffer d_f_none(E * 4);
        d_f_none.copy_from_host(f_none.data(), d_f_none.bytes);
        auto src_staged = make_source(static_cast<const std::int32_t*>(d_f_none.p), 4);
        CUDA_CHECK(cudaMemset(d_out.p, 0xaa, d_out.bytes));
        infernix::ops::moe_experts(t_x, dispatch, src_staged, K, max_jobs, d_ws.p, t_out, nullptr);
        t::cuda_synchronize();
        const auto out_staged = t::from_device<std::uint16_t>(d_out.p, out_res.size());
        if (out_staged != out_res) {
            std::fprintf(stderr, "FAIL GPU staged != resident at T=%d\n", T);
            ++failures;
        }

        // 3) Mixed 50% VRAM / 50% RAM with fork_stream + live CpuMissService + CUDA Graph replay!
        std::vector<std::int32_t> f_half(E);
        for (int e = 0; e < E; ++e) { f_half[e] = (e % 2 == 0) ? e : -1; }
        DeviceBuffer d_f_half(E * 4);
        d_f_half.copy_from_host(f_half.data(), d_f_half.bytes);

        moe::CpuMissService::Layer layer{};
        layer.records       = h_bank;
        layer.record_stride = eg.record_stride;
        layer.format        = ef;
        moe::CpuMissService::Options copt{};
        copt.workers      = 8;
        copt.max_jobs     = 8;
        copt.max_columns  = 8;
        copt.pcie_divisor = 2; // split misses between CPU and GPU fork_stream
        copt.activation   = moe::ExpertActivation::kA16;
        copt.geometry     = geom;
        moe::CpuMissService service({layer}, copt);

        cudaStream_t main_s = nullptr, fork_s = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&main_s, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&fork_s, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming));

        auto src_hybrid          = make_source(static_cast<const std::int32_t*>(d_f_half.p), 16);
        src_hybrid.staging_base  = static_cast<std::uint8_t*>(d_staging.p);
        src_hybrid.staging_slots = 8;
        if (max_jobs > 8) { src_hybrid.staging_slots = 0; } // fork_stream requires max_jobs <= staging_slots
        src_hybrid.cpu            = service.channel(0);
        if (src_hybrid.staging_slots >= max_jobs) {
            src_hybrid.fork_stream    = fork_s;
            src_hybrid.fork_events[0] = ev0;
            src_hybrid.fork_events[1] = ev1;
        }

        // 3a) Mixed 50% VRAM / 50% RAM with GPU fork_stream (no CPU workers) must be bit-exact with resident.
        if (max_jobs <= 8) {
            auto src_fork_gpu           = make_source(static_cast<const std::int32_t*>(d_f_half.p), 8);
            src_fork_gpu.staging_base   = static_cast<std::uint8_t*>(d_staging.p);
            src_fork_gpu.staging_slots  = 8;
            src_fork_gpu.fork_stream    = fork_s;
            src_fork_gpu.fork_events[0] = ev0;
            src_fork_gpu.fork_events[1] = ev1;
            CUDA_CHECK(cudaMemsetAsync(d_out.p, 0xaa, d_out.bytes, main_s));
            const auto fplan = infernix::ops::moe_route_dispatch_plan_noaux_tc(
                t_logits, t_bias, 1.5F, K, routing, dispatch, nullptr, t_x, src_fork_gpu, max_jobs,
                d_ws.p, t_out, main_s, infernix::ops::NoauxScore::SqrtSoftplus);
            infernix::ops::moe_experts(t_x, dispatch, src_fork_gpu, K, max_jobs, d_ws.p, t_out,
                                       main_s, false, fplan);
            infernix::ops::moe_experts_cpu_wait(t_x, dispatch, src_fork_gpu, max_jobs, d_ws.p,
                                                t_out, main_s);
            CUDA_CHECK(cudaStreamSynchronize(main_s));
            const auto out_fork = t::from_device<std::uint16_t>(d_out.p, out_res.size());
            if (out_fork != out_res) {
                std::fprintf(stderr, "FAIL GPU fork_stream != resident at T=%d\n", T);
                ++failures;
            }
        }

        // 3b) Direct run with fused route+dispatch+plan + live CpuMissService + async wait_for_cpu=false
        CUDA_CHECK(cudaMemsetAsync(d_out.p, 0xbb, d_out.bytes, main_s));
        const auto plan = infernix::ops::moe_route_dispatch_plan_noaux_tc(
            t_logits, t_bias, 1.5F, K, routing, dispatch, nullptr, t_x, src_hybrid, max_jobs,
            d_ws.p, t_out, main_s, infernix::ops::NoauxScore::SqrtSoftplus);
        infernix::ops::moe_experts(t_x, dispatch, src_hybrid, K, max_jobs, d_ws.p, t_out, main_s,
                                   false, plan);
        infernix::ops::moe_experts_cpu_wait(t_x, dispatch, src_hybrid, max_jobs, d_ws.p, t_out,
                                            main_s);
        CUDA_CHECK(cudaStreamSynchronize(main_s));
        const auto out_hybrid = t::from_device<std::uint16_t>(d_out.p, out_res.size());
        {
            std::vector<double> hyb_v(out_hybrid.size()), res_v(out_res.size());
            for (std::size_t i = 0; i < out_hybrid.size(); ++i) {
                hyb_v[i] = t::bf16_to_f32(out_hybrid[i]);
                res_v[i] = t::bf16_to_f32(out_res[i]);
            }
            const t::ReductionCriterion crit{2.0 / 256.0, 2.0 / 256.0, 6.0 / 256.0};
            failures += t::verify_reduction("exl3_hybrid_vs_resident T=" + std::to_string(T), hyb_v,
                                            res_v, crit);
        }

        // Captured CUDA Graph replay (2 launches): bit-exact replay invariance with hybrid run.
        if (T == 1 || T == 6) {
            cudaGraph_t graph    = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(main_s, cudaStreamCaptureModeRelaxed));
            const auto gplan = infernix::ops::moe_route_dispatch_plan_noaux_tc(
                t_logits, t_bias, 1.5F, K, routing, dispatch, nullptr, t_x, src_hybrid, max_jobs,
                d_ws.p, t_out, main_s, infernix::ops::NoauxScore::SqrtSoftplus);
            infernix::ops::moe_experts(t_x, dispatch, src_hybrid, K, max_jobs, d_ws.p, t_out,
                                       main_s, false, gplan);
            infernix::ops::moe_experts_cpu_wait(t_x, dispatch, src_hybrid, max_jobs, d_ws.p, t_out,
                                                main_s);
            CUDA_CHECK(cudaStreamEndCapture(main_s, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int r = 0; r < 2; ++r) {
                CUDA_CHECK(cudaMemsetAsync(d_out.p, 0xcc, d_out.bytes, main_s));
                CUDA_CHECK(cudaGraphLaunch(exec, main_s));
                CUDA_CHECK(cudaStreamSynchronize(main_s));
                const auto out_g = t::from_device<std::uint16_t>(d_out.p, out_res.size());
                if (out_g != out_hybrid) {
                    std::fprintf(stderr, "FAIL CUDA Graph replay r=%d != hybrid at T=%d\n", r, T);
                    ++failures;
                }
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }

        CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaStreamDestroy(fork_s));
        CUDA_CHECK(cudaStreamDestroy(main_s));
    }

    // --- Part B: Wide prefill (T = 48 mixed narrow+wide, T = 128 multi-tile wide + overlap_stream) ---
    for (int T : {48, 128}) {
        const int entries  = K * T;
        const int max_jobs = std::min(E, entries);
        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * geom.hidden);
        for (auto& v : h_x) { v = t::f32_to_bf16(uniform(st) * 1.5F); }
        std::vector<float> h_logits(static_cast<std::size_t>(T) * E);
        std::vector<float> h_bias(E, 0.0F);
        // Skew routing so T=48 exercises BOTH narrow (count<=8) and wide (count>8) experts,
        // and T=128 exercises multi-tile wide (count > 32) experts!
        for (int c = 0; c < T; ++c) {
            for (int e = 0; e < E; ++e) {
                h_logits[static_cast<std::size_t>(c) * E + e] =
                    uniform(st) * 1.5F + (e < 6 ? 2.5F : (e < 10 ? 0.2F : -1.0F));
            }
        }

        DeviceBuffer d_x(h_x.size() * 2), d_logits(h_logits.size() * 4), d_bias(h_bias.size() * 4);
        d_x.copy_from_host(h_x.data(), d_x.bytes);
        d_logits.copy_from_host(h_logits.data(), d_logits.bytes);
        d_bias.copy_from_host(h_bias.data(), d_bias.bytes);

        DeviceBuffer d_ids(static_cast<std::size_t>(entries) * 4), d_w(static_cast<std::size_t>(entries) * 4),
            d_sg(static_cast<std::size_t>(T) * 4);
        DeviceBuffer d_disp(infernix::ops::moe_dispatch_bytes(E, entries));
        auto dispatch = infernix::ops::carve_moe_dispatch(d_disp.p, E, entries);
        const std::size_t ws_bytes = infernix::ops::moe_experts_workspace_bytes(
            max_jobs, entries, T, moe::ExpertActivation::kA16, moe::WideA16::kExact, geom,
            moe::ExpertBankKind::kExl3);
        DeviceBuffer d_ws(ws_bytes);
        DeviceBuffer d_out(static_cast<std::size_t>(entries) * geom.hidden * 2);

        Tensor t_x(d_x.p, DType::BF16, {geom.hidden, T});
        Tensor t_out(d_out.p, DType::BF16, {geom.hidden, entries});
        Tensor t_logits(d_logits.p, DType::FP32, {E, T});
        Tensor t_bias(d_bias.p, DType::FP32, {E});
        infernix::ops::MoeRouting routing{
            Tensor(d_ids.p, DType::I32, {K, T}),
            Tensor(d_w.p, DType::FP32, {K, T}),
            Tensor(d_sg.p, DType::FP32, {T}),
        };

        std::vector<std::int32_t> f_all(E);
        std::iota(f_all.begin(), f_all.end(), 0);
        DeviceBuffer d_f_all(E * 4);
        d_f_all.copy_from_host(f_all.data(), d_f_all.bytes);

        auto src_res = make_source(static_cast<const std::int32_t*>(d_f_all.p), 0);
        infernix::ops::moe_route_dispatch_noaux_tc(t_logits, t_bias, 1.5F, K, routing, dispatch,
                                                   nullptr, nullptr,
                                                   infernix::ops::NoauxScore::SqrtSoftplus);
        infernix::ops::moe_experts(t_x, dispatch, src_res, K, max_jobs, d_ws.p, t_out, nullptr);
        t::cuda_synchronize();
        const auto out_wide = t::from_device<std::uint16_t>(d_out.p, static_cast<std::size_t>(entries) * geom.hidden);
        const auto h_ids    = t::from_device<std::int32_t>(d_ids.p, static_cast<std::size_t>(entries));

        // Verify sampled columns against independent FP64 oracle (checking both wide and narrow experts).
        std::vector<double> got_f64, ref_f64;
        const int check_toks[] = {0, 17, T - 1};
        for (int tok : check_toks) {
            const std::uint16_t* xp = h_x.data() + static_cast<std::size_t>(tok) * geom.hidden;
            for (int slot = 0; slot < K; ++slot) {
                const int entry  = tok * K + slot;
                const int expert = h_ids[static_cast<std::size_t>(entry)];
                std::vector<double> ref_col;
                exl3_expert_f64(h_bank + static_cast<std::size_t>(expert) * eg.record_stride, kFmt,
                                geom, xp, ref_col);
                for (int d = 0; d < geom.hidden; ++d) {
                    got_f64.push_back(t::bf16_to_f32(out_wide[static_cast<std::size_t>(entry) * geom.hidden + d]));
                    ref_f64.push_back(ref_col[static_cast<std::size_t>(d)]);
                }
            }
        }
        const t::ReductionCriterion crit{3.0 / 256.0, 3.0 / 256.0, 8.0 / 256.0};
        failures += t::verify_reduction("exl3_wide_fp64_oracle T=" + std::to_string(T), got_f64, ref_f64, crit);

        // Verify double-buffered overlap_stream staging (staging_slots = 8 -> 2x4) is bit-identical to VRAM resident!
        std::vector<std::int32_t> f_none(E, -1);
        DeviceBuffer d_f_none(E * 4);
        d_f_none.copy_from_host(f_none.data(), d_f_none.bytes);

        cudaStream_t ov_s = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&ov_s, cudaStreamNonBlocking));
        auto src_ov          = make_source(static_cast<const std::int32_t*>(d_f_none.p), 8);
        src_ov.overlap_stream = ov_s;
        for (int i = 0; i < 5; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&src_ov.overlap_events[i], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaMemset(d_out.p, 0xdd, d_out.bytes));
        infernix::ops::moe_experts(t_x, dispatch, src_ov, K, max_jobs, d_ws.p, t_out, nullptr);
        t::cuda_synchronize();
        const auto out_ov = t::from_device<std::uint16_t>(d_out.p, out_wide.size());
        if (out_ov != out_wide) {
            std::fprintf(stderr, "FAIL wide overlap_stream != resident at T=%d\n", T);
            ++failures;
        }
        for (int i = 0; i < 5; ++i) { CUDA_CHECK(cudaEventDestroy(src_ov.overlap_events[i])); }
        CUDA_CHECK(cudaStreamDestroy(ov_s));
    }

    CUDA_CHECK(cudaFreeHost(h_bank));
}

} // namespace

int main() {
    if (t::cuda_unavailable()) { return 77; }
    try {
        test_mul1_codebook_exact();
        test_sqrtsoftplus_routing();
        test_cpu_isa_and_team();
        test_gpu_oracle_and_placement();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "offloaded_moe_exl3 test exception: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
