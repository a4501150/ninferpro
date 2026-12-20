// EXL3 mul1 dense linear (2.5/3/5/6 bpw) against an independent FP64 oracle.
//
// The oracle decodes the stored format from its description (tools/artifact/codecs/exl3.py): packed
// 16x16 tail-biting tiles, the mul1 codebook, tile_perm, the two normalized 128-point Sylvester
// Hadamard transforms and the FP16 per-axis scales suh/svh. It evaluates the complete logical
// weight in FP64 and each output column as a naive FP64 dot product from the represented BF16
// activation. The kernel's FP32 transforms, accumulation order and final BF16 storage are private
// implementation effects covered by the BF16 reduction/pointwise criterion.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace t = infernix::test;
using infernix::DType;
using infernix::DeviceArena;
using infernix::DeviceBuffer;
using infernix::DeviceContext;
using infernix::DecodeGraphDefinition;
using infernix::DecodeGraphExecutable;
using infernix::QType;
using infernix::Tensor;

int failures = 0;

std::uint32_t next(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }
float uniform(std::uint32_t& state) {
    return static_cast<float>(static_cast<std::int32_t>(next(state) >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
}

double fp16_to_f64(std::uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp  = (h >> 10) & 31;
    const int mant = h & 1023;
    double value   = 0.0;
    if (exp == 0) {
        value = std::ldexp(static_cast<double>(mant), -24);
    } else if (exp == 31) {
        value = mant == 0 ? INFINITY : NAN;
    } else {
        value = std::ldexp(1.0 + static_cast<double>(mant) / 1024.0, exp - 15);
    }
    return sign ? -value : value;
}

std::uint16_t f64_to_fp16(double value) {
    const int sign = std::signbit(value) ? 1 : 0;
    value          = std::fabs(value);
    if (value == 0.0) { return static_cast<std::uint16_t>(sign << 15); }
    if (value >= 65504.0) { return static_cast<std::uint16_t>((sign << 15) | 0x7c00u); }
    int exp = 0;
    double frac = std::frexp(value, &exp); // value = frac * 2^exp, frac in [0.5,1)
    int biased = exp - 1 + 15;
    std::uint32_t mant = 0;
    if (biased <= 0) {
        const double scaled = value * std::ldexp(1.0, 24);
        mant                = static_cast<std::uint32_t>(std::nearbyint(scaled));
        if (mant >= 1024u) { return static_cast<std::uint16_t>((sign << 15) | (1u << 10)); }
        return static_cast<std::uint16_t>((sign << 15) | mant);
    }
    const double significand = frac * 2.0; // [1,2)
    mant = static_cast<std::uint32_t>(std::nearbyint((significand - 1.0) * 1024.0));
    if (mant == 1024u) {
        mant = 0;
        ++biased;
    }
    if (biased >= 31) { return static_cast<std::uint16_t>((sign << 15) | 0x7c00u); }
    return static_cast<std::uint16_t>((sign << 15) | (static_cast<std::uint32_t>(biased) << 10) |
                                      mant);
}

// Independent decoder of the stored EXL3 mul1 trellis format.
struct Exl3Codec {
    static int bits_x2(QType qtype) {
        switch (qtype) {
        case QType::EXL3_MUL1_2_5: return 5;
        case QType::EXL3_MUL1_3: return 6;
        case QType::EXL3_MUL1_5: return 10;
        case QType::EXL3_MUL1_6: return 12;
        default: throw std::invalid_argument("not an EXL3 format");
        }
    }
    static int words_per_tile(int b) { return 8 * b; }

    static std::vector<int> step_widths(int b) {
        std::vector<int> d(256);
        if (b % 2 == 0) {
            std::fill(d.begin(), d.end(), b / 2);
        } else {
            const int ka = b / 2;
            for (int i = 0; i < 256; ++i) { d[i] = ka + ((0xAAAA >> (i & 15)) & 1); }
        }
        return d;
    }

    static std::vector<double> decode_codebook(const std::vector<std::uint16_t>& windows) {
        const double k_inv  = fp16_to_f64(0x1EEE);
        const double k_bias = fp16_to_f64(0xC931);
        std::vector<double> out(windows.size());
        for (std::size_t i = 0; i < windows.size(); ++i) {
            const std::uint32_t product =
                static_cast<std::uint32_t>(windows[i]) * 0x83DCD12DU;
            const std::uint32_t bsum = (product & 0xFFu) + ((product >> 8) & 0xFFu) +
                                       ((product >> 16) & 0xFFu) + ((product >> 24) & 0xFFu);
            const std::uint16_t h_bits = static_cast<std::uint16_t>(0x6400u + bsum);
            const double value =
                fp16_to_f64(h_bits) * k_inv + k_bias; // exact in FP64, one FP16 rounding
            out[i] = fp16_to_f64(f64_to_fp16(value));
        }
        return out;
    }

    static std::vector<double> decode_tile(const std::uint16_t* words, int b) {
        const int R    = 128 * b;
        const int nbit = R;
        std::vector<int> bits(nbit, 0);
        const int nwords = 4 * b; // 32-bit words
        for (int w = 0; w < nwords; ++w) {
            const std::uint32_t word = static_cast<std::uint32_t>(words[2 * w]) |
                                       (static_cast<std::uint32_t>(words[2 * w + 1]) << 16);
            for (int bit = 0; bit < 32; ++bit) {
                bits[w * 32 + bit] = (word >> (31 - bit)) & 1u;
            }
        }
        const std::vector<int> d = step_widths(b);
        std::vector<int> S(256);
        int acc = 0;
        for (int i = 0; i < 256; ++i) {
            acc += d[i];
            S[i] = acc;
        }
        std::vector<std::uint16_t> windows(256);
        for (int i = 0; i < 256; ++i) {
            std::uint16_t w = 0;
            for (int j = 0; j < 16; ++j) {
                const int pos = ((S[i] - 16 + j) % R + R) % R;
                w = static_cast<std::uint16_t>((w << 1) | bits[pos]);
            }
            windows[i] = w;
        }
        const std::vector<double> ring = decode_codebook(windows);
        std::vector<double> tile(256);
        for (int i = 0; i < 256; ++i) {
            const int tt = i / 8;
            const int j  = i % 8;
            const int r  = (tt % 4) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
            const int c  = tt / 4 + ((j & 4) ? 8 : 0);
            tile[r * 16 + c] = ring[i];
        }
        return tile;
    }

    // Returns the logical weight W[n,k] in FP64: row-major [n][k].
    static std::vector<double> logical_weight(const std::vector<std::uint16_t>& trellis,
                                              const std::vector<std::uint16_t>& suh,
                                              const std::vector<std::uint16_t>& svh, int n, int k,
                                              int b) {
        const int tk = k / 16;
        const int tn = n / 16;
        const int wpt = words_per_tile(b);
        // W_hat stored [k, n] (transpose of the logical Weight [n, k]).
        std::vector<double> what(static_cast<std::size_t>(k) * n);
        for (int a = 0; a < tk; ++a) {
            for (int c = 0; c < tn; ++c) {
                const std::uint16_t* words = trellis.data() +
                    (static_cast<std::size_t>(a) * tn + c) * wpt;
                const std::vector<double> tile = decode_tile(words, b);
                for (int r = 0; r < 16; ++r) {
                    for (int col = 0; col < 16; ++col) {
                        what[static_cast<std::size_t>(a * 16 + r) * n + (c * 16 + col)] =
                            tile[r * 16 + col];
                    }
                }
            }
        }
        const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
        // Hadamard on k for each n column (128-point blocks).
        for (int kb = 0; kb < k / 128; ++kb) {
            for (int c = 0; c < n; ++c) {
                std::vector<double> blk(128);
                for (int r = 0; r < 128; ++r) {
                    blk[r] = what[static_cast<std::size_t>(kb * 128 + r) * n + c];
                }
                for (int stride = 1; stride < 128; stride <<= 1) {
                    for (int i = 0; i < 128; i += stride * 2) {
                        for (int j = 0; j < stride; ++j) {
                            const double a = blk[i + j];
                            const double b2 = blk[i + j + stride];
                            blk[i + j]          = a + b2;
                            blk[i + j + stride] = a - b2;
                        }
                    }
                }
                for (int r = 0; r < 128; ++r) {
                    what[static_cast<std::size_t>(kb * 128 + r) * n + c] =
                        blk[r] * inv_sqrt128;
                }
            }
        }
        // Hadamard on n for each k row.
        for (int r = 0; r < k; ++r) {
            for (int nb = 0; nb < n / 128; ++nb) {
                std::vector<double> blk(128);
                for (int c = 0; c < 128; ++c) {
                    blk[c] = what[static_cast<std::size_t>(r) * n + nb * 128 + c];
                }
                for (int stride = 1; stride < 128; stride <<= 1) {
                    for (int i = 0; i < 128; i += stride * 2) {
                        for (int j = 0; j < stride; ++j) {
                            const double a = blk[i + j];
                            const double b2 = blk[i + j + stride];
                            blk[i + j]          = a + b2;
                            blk[i + j + stride] = a - b2;
                        }
                    }
                }
                for (int c = 0; c < 128; ++c) {
                    what[static_cast<std::size_t>(r) * n + nb * 128 + c] =
                        blk[c] * inv_sqrt128;
                }
            }
        }
        // Logical W[n,k] = suh[k] * what[k,n] * svh[n].
        std::vector<double> w(static_cast<std::size_t>(n) * k);
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < k; ++col) {
                w[static_cast<std::size_t>(row) * k + col] =
                    what[static_cast<std::size_t>(col) * n + row] * fp16_to_f64(suh[col]) *
                    fp16_to_f64(svh[row]);
            }
        }
        return w;
    }
};

struct HostMatrix {
    int n = 0, k = 0, b = 0;
    std::vector<std::uint16_t> trellis;
    std::vector<std::uint16_t> suh;
    std::vector<std::uint16_t> svh;

    static HostMatrix make(QType qtype, int n, int k, std::uint32_t seed) {
        HostMatrix m;
        m.n = n;
        m.k = k;
        m.b = Exl3Codec::bits_x2(qtype);
        const int tk = k / 16, tn = n / 16, wpt = Exl3Codec::words_per_tile(m.b);
        m.trellis.resize(static_cast<std::size_t>(tk) * tn * wpt);
        std::uint32_t state = seed;
        for (auto& word : m.trellis) { word = static_cast<std::uint16_t>(next(state) >> 16); }
        m.suh.resize(k);
        m.svh.resize(n);
        for (int i = 0; i < k; ++i) {
            const float s = 0.25F + 0.5F * std::fabs(uniform(state));
            m.suh[i] = f64_to_fp16(static_cast<double>(s));
        }
        for (int i = 0; i < n; ++i) {
            const float s = 0.25F + 0.5F * std::fabs(uniform(state));
            m.svh[i] = f64_to_fp16(static_cast<double>(s));
        }
        return m;
    }
};

std::uint16_t activation_value(int column, int token) {
    const int centered = ((column * 29 + token * 71 + 17) & 0xff) - 128;
    return t::f32_to_bf16(static_cast<float>(centered) * (1.0F / 256.0F));
}

int run_case(QType qtype, int n, int k, int tokens, bool graph_replay = false) {
    const HostMatrix host = HostMatrix::make(qtype, n, k, static_cast<std::uint32_t>(n * 131 + k * 17 + tokens));
    std::vector<std::uint16_t> x_bits(static_cast<std::size_t>(k) * tokens);
    for (int token = 0; token < tokens; ++token) {
        for (int col = 0; col < k; ++col) {
            x_bits[static_cast<std::size_t>(token) * k + col] = activation_value(col, token);
        }
    }
    DeviceBuffer dt(host.trellis.size() * 2), d_suh(host.suh.size() * 2), d_svh(host.svh.size() * 2);
    dt.copy_from_host(host.trellis.data(), dt.bytes);
    d_suh.copy_from_host(host.suh.data(), d_suh.bytes);
    d_svh.copy_from_host(host.svh.data(), d_svh.bytes);
    DeviceBuffer dx(x_bits.size() * 2);
    dx.copy_from_host(x_bits.data(), dx.bytes);
    t::GuardedDeviceBuffer guard(static_cast<std::size_t>(n) * tokens * 2);
    guard.fill(0xff);

    infernix::Weight weight{};
    weight.qtype       = qtype;
    weight.n           = n;
    weight.k           = k;
    weight.qdata       = dt.p;
    weight.scales      = d_suh.p;
    weight.qhigh       = d_svh.p;
    weight.scale_dtype = DType::FP16;
    weight.layout      = infernix::QuantLayout::Exl3Dense;

    Tensor x(dx.p, DType::BF16, {k, tokens});
    Tensor out(guard.data(), DType::BF16, {n, tokens});
    const std::size_t ws_bytes =
        infernix::ops::linear_workspace_capacity_bytes(qtype, n, k, infernix::ops::LinearPolicy::A16Only,
                                                       1, tokens);
    DeviceArena arena(std::max<std::size_t>(ws_bytes, 256));
    infernix::ops::linear(x, weight, out, infernix::ops::LinearPolicy::A16Only, arena, nullptr);
    t::cuda_synchronize();
    if (graph_replay) {
        DeviceContext context;
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(context.stream, [&] {
            infernix::ops::linear(x, weight, out, infernix::ops::LinearPolicy::A16Only, arena,
                                  context.stream);
        });
        executable.instantiate(definition);
        guard.fill(0xff);
        executable.launch(context.stream);
        t::cuda_synchronize();
    }

    const std::string label = "exl3 b=" + std::to_string(host.b) + " n=" + std::to_string(n) +
                              " k=" + std::to_string(k) + " T=" + std::to_string(tokens) +
                              (graph_replay ? " graph" : "");
    failures += guard.verify_guards(label);

    const std::vector<std::uint16_t> out_bits =
        t::from_device<std::uint16_t>(guard.data(), static_cast<std::size_t>(n) * tokens);
    const std::vector<double> w = Exl3Codec::logical_weight(host.trellis, host.suh, host.svh, n, k, host.b);

    // Sample columns/rows when large; otherwise check everything.
    std::vector<int> rows;
    const int row_samples = n <= 64 ? n : 24;
    for (int i = 0; i < row_samples; ++i) {
        rows.push_back(row_samples == 1
                           ? 0
                           : static_cast<int>((static_cast<long long>(n - 1) * i) / (row_samples - 1)));
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    std::vector<int> cols;
    const int col_samples = tokens <= 8 ? tokens : 8;
    for (int i = 0; i < col_samples; ++i) {
        cols.push_back(col_samples == 1
                           ? 0
                           : static_cast<int>((static_cast<long long>(tokens - 1) * i) / (col_samples - 1)));
    }
    std::sort(cols.begin(), cols.end());
    cols.erase(std::unique(cols.begin(), cols.end()), cols.end());

    std::vector<double> got, ref;
    for (int col : cols) {
        std::vector<double> xv(k);
        for (int j = 0; j < k; ++j) {
            xv[j] = t::bf16_to_f32(x_bits[static_cast<std::size_t>(col) * k + j]);
        }
        for (int row : rows) {
            double dot = 0.0;
            const double* wr = w.data() + static_cast<std::size_t>(row) * k;
            for (int j = 0; j < k; ++j) { dot += wr[j] * xv[j]; }
            got.push_back(t::bf16_to_f32(out_bits[static_cast<std::size_t>(col) * n + row]));
            ref.push_back(dot);
        }
    }
    // Output is BF16 (one rounding = 1/256 relative) plus FP32 accumulation; the A16 reduction
    // criterion is the linear Op contract's criterion.
    const t::ReductionCriterion criterion{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
    failures += t::verify_reduction(label, got, ref, criterion);

    // Determinism check: replay into a fresh buffer and require bit-identical BF16 output.
    t::GuardedDeviceBuffer guard2(static_cast<std::size_t>(n) * tokens * 2);
    guard2.fill(0x5a);
    Tensor out2(guard2.data(), DType::BF16, {n, tokens});
    infernix::ops::linear(x, weight, out2, infernix::ops::LinearPolicy::A16Only, arena, nullptr);
    t::cuda_synchronize();
    const auto out_bits2 =
        t::from_device<std::uint16_t>(guard2.data(), static_cast<std::size_t>(n) * tokens);
    if (out_bits != out_bits2) {
        std::fprintf(stderr, "FAIL %s: non-deterministic output bits across replay\n",
                     label.c_str());
        ++failures;
    }
    return 0;
}

int run_grouped_case(QType qtype, int groups, int n_g, int k_g, int tokens) {
    std::vector<HostMatrix> hosts;
    std::vector<DeviceBuffer> d_trellis, d_suh, d_svh;
    std::vector<infernix::Weight> weights(groups);
    hosts.reserve(groups);
    d_trellis.reserve(groups);
    d_suh.reserve(groups);
    d_svh.reserve(groups);
    for (int g = 0; g < groups; ++g) {
        hosts.push_back(HostMatrix::make(
            qtype, n_g, k_g, static_cast<std::uint32_t>(g * 997 + n_g * 31 + k_g * 7 + tokens)));
        const auto& h = hosts.back();
        d_trellis.emplace_back(h.trellis.size() * 2);
        d_suh.emplace_back(h.suh.size() * 2);
        d_svh.emplace_back(h.svh.size() * 2);
        d_trellis.back().copy_from_host(h.trellis.data(), d_trellis.back().bytes);
        d_suh.back().copy_from_host(h.suh.data(), d_suh.back().bytes);
        d_svh.back().copy_from_host(h.svh.data(), d_svh.back().bytes);
        weights[g].qtype       = qtype;
        weights[g].n           = n_g;
        weights[g].k           = k_g;
        weights[g].qdata       = d_trellis.back().p;
        weights[g].scales      = d_suh.back().p;
        weights[g].qhigh       = d_svh.back().p;
        weights[g].scale_dtype = DType::FP16;
        weights[g].layout      = infernix::QuantLayout::Exl3Dense;
    }

    const int k_all = groups * k_g;
    const int n_all = groups * n_g;
    std::vector<std::uint16_t> x_bits(static_cast<std::size_t>(k_all) * tokens);
    for (int token = 0; token < tokens; ++token) {
        for (int col = 0; col < k_all; ++col) {
            x_bits[static_cast<std::size_t>(token) * k_all + col] = activation_value(col, token);
        }
    }
    DeviceBuffer dx(x_bits.size() * 2);
    dx.copy_from_host(x_bits.data(), dx.bytes);
    t::GuardedDeviceBuffer guard(static_cast<std::size_t>(n_all) * tokens * 2);
    guard.fill(0xff);

    Tensor x(dx.p, DType::BF16, {k_all, tokens});
    Tensor out(guard.data(), DType::BF16, {n_all, tokens});
    const std::size_t ws_bytes = infernix::ops::linear_grouped_workspace_capacity_bytes(
        qtype, groups, n_g, k_g, infernix::ops::LinearPolicy::A16Only, 1, tokens);
    DeviceArena arena(std::max<std::size_t>(ws_bytes, 256));
    infernix::ops::linear_grouped(x, weights, out, infernix::ops::LinearPolicy::A16Only, arena,
                                  nullptr);
    t::cuda_synchronize();

    const std::string label = "exl3_grouped G=" + std::to_string(groups) + " b=" +
                              std::to_string(hosts[0].b) + " n_g=" + std::to_string(n_g) +
                              " k_g=" + std::to_string(k_g) + " T=" + std::to_string(tokens);
    failures += guard.verify_guards(label);
    const auto out_bits =
        t::from_device<std::uint16_t>(guard.data(), static_cast<std::size_t>(n_all) * tokens);

    std::vector<double> got, ref;
    for (int g = 0; g < groups; ++g) {
        const auto w = Exl3Codec::logical_weight(hosts[g].trellis, hosts[g].suh, hosts[g].svh, n_g,
                                                 k_g, hosts[g].b);
        for (int tok : {0, tokens / 2, tokens - 1}) {
            std::vector<double> xv(k_g);
            for (int j = 0; j < k_g; ++j) {
                xv[j] = t::bf16_to_f32(
                    x_bits[static_cast<std::size_t>(tok) * k_all + g * k_g + j]);
            }
            for (int r = 0; r < n_g; r += std::max(1, n_g / 16)) {
                double dot = 0.0;
                const double* wr = w.data() + static_cast<std::size_t>(r) * k_g;
                for (int j = 0; j < k_g; ++j) { dot += wr[j] * xv[j]; }
                got.push_back(t::bf16_to_f32(
                    out_bits[static_cast<std::size_t>(tok) * n_all + g * n_g + r]));
                ref.push_back(dot);
            }
        }
    }
    const t::ReductionCriterion criterion{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
    failures += t::verify_reduction(label, got, ref, criterion);
    return 0;
}

} // namespace

int main() {
    if (t::cuda_unavailable()) { return 77; }
    try {
        // Both half-integer and integer rates, narrow/wide/split-k boundaries.
        for (QType q : {QType::EXL3_MUL1_2_5, QType::EXL3_MUL1_3, QType::EXL3_MUL1_5,
                        QType::EXL3_MUL1_6}) {
            run_case(q, 128, 128, 1);
            run_case(q, 128, 256, 5);
            run_case(q, 128, 512, 8);
            run_case(q, 256, 128, 9);
            run_case(q, 256, 256, 17);
            run_case(q, 256, 256, 32);
            run_case(q, 256, 256, 33);
        }
        run_case(QType::EXL3_MUL1_2_5, 256, 256, 64);
        run_case(QType::EXL3_MUL1_2_5, 256, 256, 65);
        run_case(QType::EXL3_MUL1_5, 128, 1024, 1);    // high split-K narrow
        run_case(QType::EXL3_MUL1_5, 128, 1024, 8);    // high split-K narrow T=8
        run_case(QType::EXL3_MUL1_5, 128, 1024, 33);   // split-K wide
        run_case(QType::EXL3_MUL1_3, 512, 1280, 1);    // real-aligned narrow
        run_case(QType::EXL3_MUL1_3, 512, 1280, 64);   // real-aligned wide
        run_case(QType::EXL3_MUL1_2_5, 128, 128, 3, true); // CUDA graph replay
        run_case(QType::EXL3_MUL1_3, 256, 256, 40, true);  // CUDA graph wide replay

        // Batched grouped EXL3 linear (8 groups like grouped attention output projection).
        run_grouped_case(QType::EXL3_MUL1_3, 8, 128, 256, 1);
        run_grouped_case(QType::EXL3_MUL1_3, 8, 128, 256, 8);
        run_grouped_case(QType::EXL3_MUL1_3, 8, 128, 256, 33);
        run_grouped_case(QType::EXL3_MUL1_3, 8, 128, 256, 65);
        run_grouped_case(QType::EXL3_MUL1_5, 4, 256, 128, 5);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXL3 test exception: %s\n", e.what());
        return 1;
    }
    if (failures != 0) {
        std::fprintf(stderr, "EXL3 linear test: %d failure(s)\n", failures);
        return 1;
    }
    return 0;
}
