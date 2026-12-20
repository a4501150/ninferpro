// Independent FP64 oracle tests for the batched, paged, native-FP4 sparse latent attention and
// indexer Op suite:
//   - compressor_pool_norm_batched (ratio=1 and ratio=2, multi-lane mixed even/odd, prefill)
//   - paged_index_k_append_mxfp4 + index_q_rope_quant_mxfp4 + paged_indexer_scores_mxfp4
//     (SM120a hardware MXFP4 Tensor Core dots, unmasked & candidate-masked)
//   - paged_indexer_candidate_blocks (including visible==0 edge case & num_blocks > topk_blocks)
//   - paged_indexer_select (dense visible<=top_k and sparse exact top-k ascending ids)
//   - paged_compressed_kv_append_nvfp4 + window_ring_write_batched + paged_sparse_latent_attention
//     (ratio=0/1/2, dense & sparse, Split-KV decode & single-split prefill, CUDA Graph replay)

#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/complex_rope.h"
#include "infernix/ops/sparse_latent_attention.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cfloat>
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

double decode_e2m1(std::uint8_t nib) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v                  = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

double decode_e4m3(std::uint8_t byte) {
    const bool neg   = (byte & 0x80u) != 0;
    const unsigned e = (byte >> 3) & 0xFu;
    const unsigned m = byte & 0x7u;
    const double v   = (e == 0) ? std::ldexp(static_cast<double>(m), -9)
                                : std::ldexp(1.0 + static_cast<double>(m) / 8.0, static_cast<int>(e) - 7);
    return neg ? -v : v;
}

double decode_e8m0(std::uint8_t byte) { return std::ldexp(1.0, static_cast<int>(byte) - 127); }

std::vector<double> decode_mxfp4_vec(const std::uint8_t* data, const std::uint8_t* scales, int d) {
    std::vector<double> out(d);
    for (int b = 0; b < d / 32; ++b) {
        const double sc = decode_e8m0(scales[b]);
        for (int i = 0; i < 32; ++i) {
            const int idx        = b * 32 + i;
            const std::uint8_t u = data[idx >> 1];
            const std::uint8_t n = (idx & 1) ? (u >> 4) : (u & 0xFu);
            out[idx]             = decode_e2m1(n) * sc;
        }
    }
    return out;
}

std::vector<double> decode_nvfp4_vec(const std::uint8_t* data, const std::uint8_t* scales, int d) {
    std::vector<double> out(d);
    for (int b = 0; b < d / 16; ++b) {
        const double sc = decode_e4m3(scales[b]);
        for (int i = 0; i < 16; ++i) {
            const int idx        = b * 16 + i;
            const std::uint8_t u = data[idx >> 1];
            const std::uint8_t n = (idx & 1) ? (u >> 4) : (u & 0xFu);
            out[idx]             = decode_e2m1(n) * sc;
        }
    }
    return out;
}

void zero_buf(DeviceBuffer& b) { cudaMemset(b.p, 0, b.bytes); }

void test_compressor_ratio2_batched() {
    // 2 sequences, step through 5 tokens in 2 calls: first W=3 (pos 0,1,2 and 0,1,2), then W=2
    // (pos 3,4 and 3,4), testing cross-call state handoff and mixed even/odd lanes!
    constexpr int D = 512, B = 2, ratio = 2, rows = 4;
    std::uint32_t st = 42;
    std::vector<std::uint16_t> nw(D);
    for (auto& v : nw) { v = t::f32_to_bf16(0.5F + std::fabs(uniform(st))); }
    DeviceBuffer d_nw(D * 2);
    d_nw.copy_from_host(nw.data(), d_nw.bytes);

    DeviceBuffer d_skv(static_cast<std::size_t>(D) * ratio * rows * 4);
    DeviceBuffer d_ssc(static_cast<std::size_t>(D) * ratio * rows * 4);
    zero_buf(d_skv);
    zero_buf(d_ssc);
    DeviceBuffer d_bt(rows * 4 * 4);
    zero_buf(d_bt);
    std::vector<std::int32_t> h_rows = {1, 3};
    DeviceBuffer d_rows(B * 4);
    d_rows.copy_from_host(h_rows.data(), d_rows.bytes);

    // Full 5 tokens for each of the 2 sequences.
    constexpr int total_t = 5;
    std::vector<float> all_kv(static_cast<std::size_t>(B) * total_t * D);
    std::vector<float> all_sc(static_cast<std::size_t>(B) * total_t * D);
    for (auto& v : all_kv) { v = uniform(st) * 2.0F; }
    for (auto& v : all_sc) { v = uniform(st) * 1.5F; }

    auto run_chunk = [&](int pos0, int W, std::vector<std::uint16_t>& out_host) {
        const int cols = B * W;
        std::vector<float> c_kv(static_cast<std::size_t>(cols) * D);
        std::vector<float> c_sc(static_cast<std::size_t>(cols) * D);
        std::vector<std::int32_t> pos(cols);
        for (int b = 0; b < B; ++b) {
            for (int w = 0; w < W; ++w) {
                const int c = b * W + w;
                pos[c]      = pos0 + w;
                std::copy_n(all_kv.data() + (static_cast<std::size_t>(b) * total_t + pos0 + w) * D,
                            D, c_kv.data() + static_cast<std::size_t>(c) * D);
                std::copy_n(all_sc.data() + (static_cast<std::size_t>(b) * total_t + pos0 + w) * D,
                            D, c_sc.data() + static_cast<std::size_t>(c) * D);
            }
        }
        DeviceBuffer d_kv(c_kv.size() * 4), d_sc(c_sc.size() * 4), d_pos(pos.size() * 4);
        d_kv.copy_from_host(c_kv.data(), d_kv.bytes);
        d_sc.copy_from_host(c_sc.data(), d_sc.bytes);
        d_pos.copy_from_host(pos.data(), d_pos.bytes);
        t::GuardedDeviceBuffer d_out(static_cast<std::size_t>(cols) * D * 2);
        d_out.fill(0x00);

        LatentBatch batch{
            .block_tables = Tensor(d_bt.p, DType::I32, {4, rows}),
            .table_rows   = Tensor(d_rows.p, DType::I32, {B}),
            .positions    = Tensor(d_pos.p, DType::I32, {cols}),
            .batch        = B,
            .width        = W,
        };
        Tensor t_kv(d_kv.p, DType::FP32, {D, cols});
        Tensor t_sc(d_sc.p, DType::FP32, {D, cols});
        Tensor t_nw(d_nw.p, DType::BF16, {D});
        Tensor t_skv(d_skv.p, DType::FP32, {D, ratio, rows});
        Tensor t_ssc(d_ssc.p, DType::FP32, {D, ratio, rows});
        Tensor t_out(d_out.data(), DType::BF16, {D, cols});
        compressor_pool_norm_batched(t_kv, &t_sc, t_nw, 1.0e-20F, ratio, batch, &t_skv, &t_ssc,
                                     t_out, nullptr);
        t::cuda_synchronize();
        failures += d_out.verify_guards("compressor_ratio2");
        out_host = t::from_device<std::uint16_t>(d_out.data(), static_cast<std::size_t>(cols) * D);
    };

    std::vector<std::uint16_t> out1, out2;
    run_chunk(0, 3, out1); // completes group 0 at w=1 (pos 1), saves pos 2 to state!
    run_chunk(3, 2, out2); // completes group 1 at w=0 (pos 3, reading pos 2 from state!)

    // Verify group 0 (from out1, w=1) and group 1 (from out2, w=0) for both sequences against FP64 oracle.
    std::vector<double> got, ref;
    for (int b = 0; b < B; ++b) {
        for (int grp = 0; grp < 2; ++grp) {
            const int p0 = grp * 2;
            const int p1 = p0 + 1;
            std::vector<double> pooled(D);
            double sum_sq = 0.0;
            for (int d = 0; d < D; ++d) {
                const double s0 = all_sc[(static_cast<std::size_t>(b) * total_t + p0) * D + d];
                const double s1 = all_sc[(static_cast<std::size_t>(b) * total_t + p1) * D + d];
                const double v0 = all_kv[(static_cast<std::size_t>(b) * total_t + p0) * D + d];
                const double v1 = all_kv[(static_cast<std::size_t>(b) * total_t + p1) * D + d];
                const double m  = std::max(s0, s1);
                const double e0 = std::exp(s0 - m), e1 = std::exp(s1 - m);
                const double pv = t::bf16_to_f32(t::f32_to_bf16(static_cast<float>((e0 * v0 + e1 * v1) / (e0 + e1))));
                pooled[d]       = pv;
                sum_sq += pv * pv;
            }
            const double inv_rms = 1.0 / std::sqrt(sum_sq / D + 1.0e-20);
            const auto& obuf     = (grp == 0) ? out1 : out2;
            const int col        = (grp == 0) ? (b * 3 + 1) : (b * 2 + 0);
            for (int d = 0; d < D; ++d) {
                got.push_back(t::bf16_to_f32(obuf[static_cast<std::size_t>(col) * D + d]));
                ref.push_back(pooled[d] * inv_rms * t::bf16_to_f32(nw[d]));
            }
        }
    }
    const t::ReductionCriterion crit{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
    failures += t::verify_reduction("compressor_pool_norm_batched_r2", got, ref, crit);
}

void test_indexer_pipeline(int ratio, int seq_len, int top_k, bool use_candidates) {
    constexpr int H_idx = 32, D_idx = 128;
    const int compress_len  = seq_len / ratio;
    const int score_width   = ((compress_len + 8) / 8) * 8; // multiple of 8 and >= compress_len + 1
    const int pages_needed  = (seq_len + 63) / 64;
    const int slots_per_pg  = 64 / ratio;
    const auto rope         = prepare_complex_rope(64, 160000.0F, 16.0F, 65536);

    std::uint32_t st = static_cast<std::uint32_t>(ratio * 1009 + seq_len * 17 + (use_candidates ? 7 : 0));

    // Scrambled physical page table to prove true paged addressing.
    std::vector<std::int32_t> bt(pages_needed);
    for (int i = 0; i < pages_needed; ++i) { bt[i] = pages_needed - 1 - i; }
    std::vector<std::int32_t> rows_h = {0};
    std::vector<std::int32_t> pos_all(seq_len);
    std::iota(pos_all.begin(), pos_all.end(), 0);

    DeviceBuffer d_bt(bt.size() * 4), d_rows(4), d_pos(pos_all.size() * 4);
    d_bt.copy_from_host(bt.data(), d_bt.bytes);
    d_rows.copy_from_host(rows_h.data(), 4);
    d_pos.copy_from_host(pos_all.data(), d_pos.bytes);

    // Build and append all index keys via paged_index_k_append_mxfp4.
    std::vector<float> k_raw_h(static_cast<std::size_t>(seq_len) * D_idx);
    for (auto& v : k_raw_h) { v = uniform(st) * 1.5F; }
    std::vector<std::uint16_t> knorm_h(D_idx);
    for (auto& v : knorm_h) { v = t::f32_to_bf16(0.5F + std::fabs(uniform(st))); }

    DeviceBuffer d_kraw(k_raw_h.size() * 4), d_knorm(D_idx * 2);
    d_kraw.copy_from_host(k_raw_h.data(), d_kraw.bytes);
    d_knorm.copy_from_host(knorm_h.data(), d_knorm.bytes);

    DeviceBuffer d_kdata(static_cast<std::size_t>(pages_needed) * slots_per_pg * 64);
    DeviceBuffer d_kscale(static_cast<std::size_t>(pages_needed) * slots_per_pg * 4);
    zero_buf(d_kdata);
    zero_buf(d_kscale);

    PagedFp4CacheView k_cache{
        .data_pages  = Tensor(d_kdata.p, DType::U8, {64 / ratio, 64, 1, pages_needed}),
        .scale_pages = Tensor(d_kscale.p, DType::U8, {4 / ratio, 64, 1, pages_needed}),
        .ratio       = ratio,
    };
    LatentBatch prefill_batch{
        .block_tables = Tensor(d_bt.p, DType::I32, {pages_needed, 1}),
        .table_rows   = Tensor(d_rows.p, DType::I32, {1}),
        .positions    = Tensor(d_pos.p, DType::I32, {seq_len}),
        .batch        = 1,
        .width        = seq_len,
    };
    Tensor t_kraw(d_kraw.p, DType::FP32, {D_idx, seq_len});
    Tensor t_knorm(d_knorm.p, DType::BF16, {D_idx});
    paged_index_k_append_mxfp4(t_kraw, t_knorm, 1.0e-20F, rope, prefill_batch, k_cache, nullptr);

    // Score 4 query columns at distinct positions (including pos=0 for visible==0 edge case on ratio=2!).
    std::vector<std::int32_t> q_pos = {0, std::min(seq_len - 1, 7), seq_len / 2, seq_len - 1};
    const int Qcols                 = static_cast<int>(q_pos.size());
    std::vector<std::uint16_t> q_bf16_h(static_cast<std::size_t>(Qcols) * H_idx * D_idx);
    for (auto& v : q_bf16_h) { v = t::f32_to_bf16(uniform(st) * 1.5F); }
    std::vector<float> w_h(static_cast<std::size_t>(Qcols) * H_idx);
    for (auto& v : w_h) { v = uniform(st) * 2.0F; }

    DeviceBuffer d_qpos(Qcols * 4), d_qbf16(q_bf16_h.size() * 2), d_w(w_h.size() * 4);
    d_qpos.copy_from_host(q_pos.data(), d_qpos.bytes);
    d_qbf16.copy_from_host(q_bf16_h.data(), d_qbf16.bytes);
    d_w.copy_from_host(w_h.data(), d_w.bytes);

    DeviceBuffer d_qdata(static_cast<std::size_t>(Qcols) * H_idx * 64);
    DeviceBuffer d_qscale(static_cast<std::size_t>(Qcols) * H_idx * 4);
    Tensor t_qbf16(d_qbf16.p, DType::BF16, {H_idx * D_idx, Qcols});
    Tensor t_qpos(d_qpos.p, DType::I32, {Qcols});
    Tensor t_qdata(d_qdata.p, DType::U8, {H_idx * 64, Qcols});
    Tensor t_qscale(d_qscale.p, DType::U8, {H_idx * 4, Qcols});
    index_q_rope_quant_mxfp4(t_qbf16, t_qpos, H_idx, D_idx, rope, t_qdata, t_qscale, nullptr);

    // Optional bit-packed candidate mask (keep ~half of keys, exercising non-trivial bit patterns).
    const int mask_stride = (score_width + 7) / 8;
    std::vector<std::uint8_t> mask_h(static_cast<std::size_t>(Qcols) * mask_stride, 0xFFu);
    DeviceBuffer d_mask(mask_h.size());
    Tensor t_mask(d_mask.p, DType::U8, {mask_stride, Qcols});
    if (use_candidates) {
        std::fill(mask_h.begin(), mask_h.end(), 0u);
        for (int c = 0; c < Qcols; ++c) {
            for (int j = 0; j < score_width; ++j) {
                // Mix whole-byte and partial-byte active masks to exercise bit-level indexing.
                const bool active = ((j / 8) % 2 == 0) || ((j / 4) % 3 == 0);
                if (active) {
                    mask_h[static_cast<std::size_t>(c) * mask_stride + (j >> 3)] |=
                        static_cast<std::uint8_t>(1u << (j & 7));
                }
            }
        }
        d_mask.copy_from_host(mask_h.data(), d_mask.bytes);
    }

    t::GuardedDeviceBuffer d_scores(static_cast<std::size_t>(Qcols) * score_width * 4);
    Tensor t_scores(d_scores.data(), DType::FP32, {score_width, Qcols});
    Tensor t_w(d_w.p, DType::FP32, {H_idx, Qcols});
    LatentBatch q_batch{
        .block_tables = Tensor(d_bt.p, DType::I32, {pages_needed, 1}),
        .table_rows   = Tensor(d_rows.p, DType::I32, {1}),
        .positions    = t_qpos,
        .batch        = 1,
        .width        = Qcols,
    };
    const float w_scale = 1.0F / 64.0F;
    paged_indexer_scores_mxfp4(t_qdata, t_qscale, k_cache, t_w, q_batch, score_width, w_scale,
                               use_candidates ? &t_mask : nullptr, t_scores, nullptr);

    // Run candidate blocks for both block_size=8 (aligned fast path) and block_size=4 (unaligned).
    constexpr int blk_size = 8;
    const int num_blocks   = (score_width + blk_size - 1) / blk_size;
    const int topk_blocks  = std::max(1, num_blocks / 2);
    DeviceBuffer d_bscores(static_cast<std::size_t>(Qcols) * num_blocks * 4);
    t::GuardedDeviceBuffer d_cand_out(static_cast<std::size_t>(Qcols) * mask_stride);
    Tensor t_bscores(d_bscores.p, DType::FP32, {num_blocks, Qcols});
    Tensor t_cand_out(d_cand_out.data(), DType::U8, {mask_stride, Qcols});
    paged_indexer_candidate_blocks(t_scores, t_qpos, ratio, score_width, blk_size, topk_blocks,
                                   t_bscores, t_cand_out, nullptr);

    constexpr int blk_size4 = 4;
    const int num_blocks4   = (score_width + blk_size4 - 1) / blk_size4;
    const int topk_blocks4  = std::max(1, num_blocks4 / 2);
    DeviceBuffer d_bscores4(static_cast<std::size_t>(Qcols) * num_blocks4 * 4);
    t::GuardedDeviceBuffer d_cand_out4(static_cast<std::size_t>(Qcols) * mask_stride);
    Tensor t_bscores4(d_bscores4.p, DType::FP32, {num_blocks4, Qcols});
    Tensor t_cand_out4(d_cand_out4.data(), DType::U8, {mask_stride, Qcols});
    paged_indexer_candidate_blocks(t_scores, t_qpos, ratio, score_width, blk_size4, topk_blocks4,
                                   t_bscores4, t_cand_out4, nullptr);

    // Run exact top-k selection.
    const std::size_t sel_ws = paged_indexer_select_workspace_bytes(Qcols, compress_len);
    DeviceBuffer d_sel_ws(sel_ws);
    t::GuardedDeviceBuffer d_sel(static_cast<std::size_t>(Qcols) * top_k * 4);
    t::GuardedDeviceBuffer d_cnt(static_cast<std::size_t>(Qcols) * 4);
    Tensor t_sel(d_sel.data(), DType::I32, {top_k, Qcols});
    Tensor t_cnt(d_cnt.data(), DType::I32, {Qcols});
    paged_indexer_select(t_scores, t_qpos, ratio, score_width, top_k, compress_len, d_sel_ws.p,
                         sel_ws, t_sel, t_cnt, nullptr);
    t::cuda_synchronize();

    const std::string label = "indexer r=" + std::to_string(ratio) + " L=" +
                              std::to_string(seq_len) + (use_candidates ? " masked" : "");
    failures += d_scores.verify_guards(label + " scores");
    failures += d_cand_out.verify_guards(label + " cand8");
    failures += d_cand_out4.verify_guards(label + " cand4");
    failures += d_sel.verify_guards(label + " sel");
    failures += d_cnt.verify_guards(label + " cnt");

    // Verify hardware MXFP4 Tensor Core scores against independent host FP64 decode of stored MXFP4 Q & K!
    const auto h_qdata  = t::from_device<std::uint8_t>(d_qdata.p, d_qdata.bytes);
    const auto h_qscale = t::from_device<std::uint8_t>(d_qscale.p, d_qscale.bytes);
    const auto h_kdata  = t::from_device<std::uint8_t>(d_kdata.p, d_kdata.bytes);
    const auto h_kscale = t::from_device<std::uint8_t>(d_kscale.p, d_kscale.bytes);
    const auto h_scores = t::from_device<float>(d_scores.data(), static_cast<std::size_t>(Qcols) * score_width);
    const auto h_cand   = t::from_device<std::uint8_t>(d_cand_out.data(), static_cast<std::size_t>(Qcols) * mask_stride);
    const auto h_cand4  = t::from_device<std::uint8_t>(d_cand_out4.data(), static_cast<std::size_t>(Qcols) * mask_stride);
    const auto h_sel    = t::from_device<std::int32_t>(d_sel.data(), static_cast<std::size_t>(Qcols) * top_k);
    const auto h_cnt    = t::from_device<std::int32_t>(d_cnt.data(), Qcols);

    const auto check_cand_oracle = [&](int bs, int nb, int tk,
                                       const std::vector<std::uint8_t>& got_mask,
                                       const char* tag) -> bool {
        for (int c = 0; c < Qcols; ++c) {
            const int visible = (q_pos[c] + 1) / ratio;
            const float* sc   = h_scores.data() + static_cast<std::size_t>(c) * score_width;
            std::vector<float> bmax(nb, -FLT_MAX);
            for (int b = 0; b < nb; ++b) {
                const int j0 = b * bs, j1 = std::min(score_width, j0 + bs);
                float m = -FLT_MAX;
                for (int j = j0; j < j1; ++j) { m = std::max(m, sc[j]); }
                if (visible > 0 && b == (visible - 1) / bs) { m = INFINITY; }
                bmax[b] = m;
            }
            std::vector<int> order(nb);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return bmax[a] > bmax[b];
            });
            std::vector<bool> keep(nb, false);
            const int take = std::min(tk, nb);
            for (int i = 0; i < take; ++i) {
                if (bmax[order[i]] > -FLT_MAX) { keep[order[i]] = true; }
            }
            for (int j = 0; j < score_width; ++j) {
                const bool want = keep[j / bs];
                const bool got =
                    ((got_mask[static_cast<std::size_t>(c) * mask_stride + (j >> 3)] >> (j & 7)) &
                     1u) != 0u;
                if (got != want) {
                    std::fprintf(stderr, "FAIL %s %s: mask[%d,%d] got=%d want=%d\n", label.c_str(),
                                 tag, c, j, got ? 1 : 0, want ? 1 : 0);
                    ++failures;
                    return false;
                }
            }
        }
        return true;
    };
    if (!check_cand_oracle(blk_size, num_blocks, topk_blocks, h_cand, "cand8") ||
        !check_cand_oracle(blk_size4, num_blocks4, topk_blocks4, h_cand4, "cand4")) {
        return;
    }

    for (int c = 0; c < Qcols; ++c) {
        const int visible = (q_pos[c] + 1) / ratio;
        std::vector<std::vector<double>> qv(H_idx);
        for (int h = 0; h < H_idx; ++h) {
            const std::size_t hi = static_cast<std::size_t>(c) * H_idx + h;
            qv[h] = decode_mxfp4_vec(h_qdata.data() + hi * 64, h_qscale.data() + hi * 4, D_idx);
        }
        for (int j = 0; j < score_width; ++j) {
            const float got = h_scores[static_cast<std::size_t>(c) * score_width + j];
            const bool mask_bit =
                ((mask_h[static_cast<std::size_t>(c) * mask_stride + (j >> 3)] >> (j & 7)) & 1u) !=
                0u;
            const bool ok = (j < visible) && (!use_candidates || mask_bit);
            if (!ok) {
                if (got != -FLT_MAX) {
                    std::fprintf(stderr, "FAIL %s: masked score[%d,%d] = %g != -FLT_MAX\n",
                                 label.c_str(), c, j, got);
                    ++failures;
                    return;
                }
                continue;
            }
            const int pg     = bt[(j * ratio) >> 6];
            const int slot   = j & (slots_per_pg - 1);
            const std::size_t gs = static_cast<std::size_t>(pg) * slots_per_pg + slot;
            const auto kv    = decode_mxfp4_vec(h_kdata.data() + gs * 64, h_kscale.data() + gs * 4, D_idx);
            double ref_score = 0.0;
            for (int h = 0; h < H_idx; ++h) {
                double dot = 0.0;
                for (int d = 0; d < D_idx; ++d) { dot += qv[h][d] * kv[d]; }
                ref_score += std::max(dot, 0.0) * static_cast<double>(w_h[static_cast<std::size_t>(c) * H_idx + h] * w_scale);
            }
            const double err = std::fabs(static_cast<double>(got) - ref_score);
            if (err > std::max(1e-4, 1e-4 * std::fabs(ref_score))) {
                std::fprintf(stderr, "FAIL %s score[%d,%d]: got=%.7f ref=%.7f err=%.3e\n",
                             label.c_str(), c, j, got, ref_score, err);
                ++failures;
                return;
            }
        }
        // Verify exact top-k selection against host sort of h_scores!
        if (visible <= top_k) {
            if (h_cnt[c] != -1) {
                std::fprintf(stderr, "FAIL %s: expected dense count -1 for visible=%d, got %d\n",
                             label.c_str(), visible, h_cnt[c]);
                ++failures;
                return;
            }
        } else {
            if (h_cnt[c] != top_k) {
                std::fprintf(stderr, "FAIL %s: expected count %d, got %d\n", label.c_str(), top_k,
                             h_cnt[c]);
                ++failures;
                return;
            }
            std::vector<int> ids(visible);
            std::iota(ids.begin(), ids.end(), 0);
            const float* sc = h_scores.data() + static_cast<std::size_t>(c) * score_width;
            std::partial_sort(ids.begin(), ids.begin() + top_k, ids.end(), [&](int a, int b) {
                if (sc[a] != sc[b]) { return sc[a] > sc[b]; }
                return a < b;
            });
            ids.resize(top_k);
            std::sort(ids.begin(), ids.end());
            for (int k = 0; k < top_k; ++k) {
                if (h_sel[static_cast<std::size_t>(c) * top_k + k] != ids[k]) {
                    std::fprintf(stderr, "FAIL %s: topk[%d][%d] got=%d ref=%d\n", label.c_str(), c,
                                 k, h_sel[static_cast<std::size_t>(c) * top_k + k], ids[k]);
                    ++failures;
                    return;
                }
            }
        }
    }
}

void test_attention_pipeline(int ratio, int batch_n, int width, int hist_len, int top_k,
                             int splits, bool sparse_mode, bool graph_replay) {
    constexpr int H = 64, D = 512, window = 128;
    const int cols          = batch_n * width;
    const int max_pos       = hist_len + width;
    const int pages_per_row = (max_pos + 63) / 64 + 1;
    const int total_pages   = batch_n * pages_per_row;
    const int slots_per_pg  = (ratio > 0) ? (64 / ratio) : 64;
    const auto rope         = prepare_complex_rope(64, 160000.0F, 16.0F, 65536);

    std::uint32_t st = static_cast<std::uint32_t>(ratio * 101 + batch_n * 31 + width * 7 + hist_len + splits * 13);

    // Distinct table rows & reversed physical pages per sequence.
    std::vector<std::int32_t> bt(static_cast<std::size_t>(batch_n) * pages_per_row);
    std::vector<std::int32_t> rows_h(batch_n);
    for (int b = 0; b < batch_n; ++b) {
        rows_h[b] = b;
        for (int p = 0; p < pages_per_row; ++p) {
            bt[static_cast<std::size_t>(b) * pages_per_row + p] =
                b * pages_per_row + (pages_per_row - 1 - p);
        }
    }
    DeviceBuffer d_bt(bt.size() * 4), d_rows(batch_n * 4);
    d_bt.copy_from_host(bt.data(), d_bt.bytes);
    d_rows.copy_from_host(rows_h.data(), d_rows.bytes);

    // Populate window ring with history [0..hist_len-1] for each sequence.
    std::vector<std::uint16_t> hist_win(static_cast<std::size_t>(batch_n) * hist_len * D);
    for (auto& v : hist_win) { v = t::f32_to_bf16(uniform(st) * 0.8F); }
    DeviceBuffer d_ring(static_cast<std::size_t>(batch_n) * window * D * 2);
    zero_buf(d_ring);
    WindowRingView ring_view{Tensor(d_ring.p, DType::BF16, {D, window, batch_n})};
    if (hist_len > 0) {
        DeviceBuffer d_hwin(hist_win.size() * 2);
        d_hwin.copy_from_host(hist_win.data(), d_hwin.bytes);
        std::vector<std::int32_t> hpos(static_cast<std::size_t>(batch_n) * hist_len);
        for (int b = 0; b < batch_n; ++b) {
            for (int p = 0; p < hist_len; ++p) { hpos[static_cast<std::size_t>(b) * hist_len + p] = p; }
        }
        DeviceBuffer d_hpos(hpos.size() * 4);
        d_hpos.copy_from_host(hpos.data(), d_hpos.bytes);
        LatentBatch hb{
            .block_tables = Tensor(d_bt.p, DType::I32, {pages_per_row, batch_n}),
            .table_rows   = Tensor(d_rows.p, DType::I32, {batch_n}),
            .positions    = Tensor(d_hpos.p, DType::I32, {batch_n * hist_len}),
            .batch        = batch_n,
            .width        = hist_len,
        };
        Tensor t_hwin(d_hwin.p, DType::BF16, {D, batch_n * hist_len});
        window_ring_write_batched(t_hwin, hb, ring_view, nullptr);
    }

    // Populate paged native-NVFP4 compressed KV for all positions [0..max_pos-1] when ratio > 0.
    DeviceBuffer d_cdata(static_cast<std::size_t>(total_pages) * slots_per_pg * 256);
    DeviceBuffer d_cscale(static_cast<std::size_t>(total_pages) * slots_per_pg * 32);
    zero_buf(d_cdata);
    zero_buf(d_cscale);
    PagedFp4CacheView comp_cache{
        .data_pages  = Tensor(d_cdata.p, DType::U8, {256 / std::max(ratio, 1), 64, 1, total_pages}),
        .scale_pages = Tensor(d_cscale.p, DType::U8, {32 / std::max(ratio, 1), 64, 1, total_pages}),
        .ratio       = std::max(ratio, 1),
    };
    if (ratio > 0) {
        std::vector<std::uint16_t> lat_h(static_cast<std::size_t>(batch_n) * max_pos * D);
        for (auto& v : lat_h) { v = t::f32_to_bf16(uniform(st) * 0.8F); }
        std::vector<std::int32_t> ap(static_cast<std::size_t>(batch_n) * max_pos);
        for (int b = 0; b < batch_n; ++b) {
            for (int p = 0; p < max_pos; ++p) { ap[static_cast<std::size_t>(b) * max_pos + p] = p; }
        }
        DeviceBuffer d_lat(lat_h.size() * 2), d_ap(ap.size() * 4);
        d_lat.copy_from_host(lat_h.data(), d_lat.bytes);
        d_ap.copy_from_host(ap.data(), d_ap.bytes);
        LatentBatch ab{
            .block_tables = Tensor(d_bt.p, DType::I32, {pages_per_row, batch_n}),
            .table_rows   = Tensor(d_rows.p, DType::I32, {batch_n}),
            .positions    = Tensor(d_ap.p, DType::I32, {batch_n * max_pos}),
            .batch        = batch_n,
            .width        = max_pos,
        };
        Tensor t_lat(d_lat.p, DType::BF16, {D, batch_n * max_pos});
        paged_compressed_kv_append_nvfp4(t_lat, rope, ab, comp_cache, nullptr);
    }

    // Current chunk queries, window_kv, sink, positions, topk.
    std::vector<std::uint16_t> q_h(static_cast<std::size_t>(cols) * H * D);
    std::vector<std::uint16_t> wkv_h(static_cast<std::size_t>(cols) * D);
    std::vector<float> sink_h(H);
    for (auto& v : q_h) { v = t::f32_to_bf16(uniform(st) * 0.7F); }
    for (auto& v : wkv_h) { v = t::f32_to_bf16(uniform(st) * 0.8F); }
    for (auto& v : sink_h) { v = uniform(st) * 0.5F; }

    std::vector<std::int32_t> cur_pos(cols);
    for (int b = 0; b < batch_n; ++b) {
        for (int w = 0; w < width; ++w) { cur_pos[b * width + w] = hist_len + w; }
    }

    std::vector<std::int32_t> topk_h(static_cast<std::size_t>(cols) * std::max(top_k, 1), -1);
    std::vector<std::int32_t> cnt_h(cols, -1);
    if (ratio > 0 && sparse_mode) {
        for (int c = 0; c < cols; ++c) {
            const int vis = (cur_pos[c] + 1) / ratio;
            const int k   = std::min(top_k, vis);
            cnt_h[c]      = k;
            for (int i = 0; i < k; ++i) {
                // Pick strided ascending indices across [0, vis).
                topk_h[static_cast<std::size_t>(c) * top_k + i] =
                    static_cast<int>((static_cast<long long>(i) * vis) / std::max(k, 1));
            }
        }
    }

    DeviceBuffer d_q(q_h.size() * 2), d_wkv(wkv_h.size() * 2), d_sink(H * 4), d_cpos(cols * 4);
    DeviceBuffer d_topk(topk_h.size() * 4), d_cnt(cols * 4);
    d_q.copy_from_host(q_h.data(), d_q.bytes);
    d_wkv.copy_from_host(wkv_h.data(), d_wkv.bytes);
    d_sink.copy_from_host(sink_h.data(), d_sink.bytes);
    d_cpos.copy_from_host(cur_pos.data(), d_cpos.bytes);
    d_topk.copy_from_host(topk_h.data(), d_topk.bytes);
    d_cnt.copy_from_host(cnt_h.data(), d_cnt.bytes);

    t::GuardedDeviceBuffer d_out(static_cast<std::size_t>(cols) * H * D * 2);
    d_out.fill(0xff);

    const std::size_t ws_bytes = paged_sparse_latent_attention_workspace_bytes(H, D, cols, splits);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));

    LatentBatch cur_batch{
        .block_tables = Tensor(d_bt.p, DType::I32, {pages_per_row, batch_n}),
        .table_rows   = Tensor(d_rows.p, DType::I32, {batch_n}),
        .positions    = Tensor(d_cpos.p, DType::I32, {cols}),
        .batch        = batch_n,
        .width        = width,
    };
    Tensor t_q(d_q.p, DType::BF16, {H * D, cols});
    Tensor t_wkv(d_wkv.p, DType::BF16, {D, cols});
    Tensor t_sink(d_sink.p, DType::FP32, {H});
    Tensor t_topk(d_topk.p, DType::I32, {std::max(top_k, 1), cols});
    Tensor t_cnt(d_cnt.p, DType::I32, {cols});
    Tensor t_out(d_out.data(), DType::BF16, {H * D, cols});
    const float scale = 1.0F / std::sqrt(static_cast<float>(D));

    auto run_op = [&](cudaStream_t strm) {
        paged_sparse_latent_attention(
            t_q, t_wkv, ring_view, ratio > 0 ? &comp_cache : nullptr,
            (ratio > 0 && sparse_mode) ? &t_topk : nullptr, ratio > 0 ? &t_cnt : nullptr, t_sink,
            cur_batch, window, scale, splits, d_ws.p, ws_bytes, t_out, strm);
    };

    if (graph_replay) {
        DeviceContext ctx;
        DecodeGraphDefinition def;
        DecodeGraphExecutable exec;
        def.capture(ctx.stream, [&] { run_op(ctx.stream); });
        exec.instantiate(def);
        d_out.fill(0xff);
        exec.launch(ctx.stream);
        t::cuda_synchronize();
    } else {
        run_op(nullptr);
        t::cuda_synchronize();
    }

    const std::string label = "paged_attn r=" + std::to_string(ratio) + " B=" +
                              std::to_string(batch_n) + " W=" + std::to_string(width) +
                              " hist=" + std::to_string(hist_len) + " S=" + std::to_string(splits) +
                              (sparse_mode ? " sparse" : " dense") + (graph_replay ? " graph" : "");
    failures += d_out.verify_guards(label);

    const auto out_bits = t::from_device<std::uint16_t>(d_out.data(), static_cast<std::size_t>(cols) * H * D);
    const auto h_cdata  = t::from_device<std::uint8_t>(d_cdata.p, d_cdata.bytes);
    const auto h_cscale = t::from_device<std::uint8_t>(d_cscale.p, d_cscale.bytes);

    // Determinism check.
    t::GuardedDeviceBuffer d_out2(static_cast<std::size_t>(cols) * H * D * 2);
    d_out2.fill(0x55);
    Tensor t_out2(d_out2.data(), DType::BF16, {H * D, cols});
    paged_sparse_latent_attention(
        t_q, t_wkv, ring_view, ratio > 0 ? &comp_cache : nullptr,
        (ratio > 0 && sparse_mode) ? &t_topk : nullptr, ratio > 0 ? &t_cnt : nullptr, t_sink,
        cur_batch, window, scale, splits, d_ws.p, ws_bytes, t_out2, nullptr);
    t::cuda_synchronize();
    const auto out_bits2 = t::from_device<std::uint16_t>(d_out2.data(), static_cast<std::size_t>(cols) * H * D);
    if (out_bits != out_bits2) {
        std::fprintf(stderr, "FAIL %s: non-deterministic output across replay\n", label.c_str());
        ++failures;
        return;
    }

    // Independent FP64 oracle over sampled columns & heads.
    std::vector<double> got, ref;
    for (int c = 0; c < cols; ++c) {
        if (cols > 6 && c > 1 && c < cols - 2 && (c % 13) != 0) { continue; }
        const int b = c / width;
        const int p = cur_pos[c];
        // Gather exact list of keys (window BF16 + compressed NVFP4 decoded in FP64).
        std::vector<std::vector<double>> keys;
        const int win_first = std::max(0, p - window + 1);
        for (int qp = win_first; qp <= p; ++qp) {
            std::vector<double> kv(D);
            const std::uint16_t* src =
                (qp >= hist_len)
                    ? (wkv_h.data() + static_cast<std::size_t>(b * width + (qp - hist_len)) * D)
                    : (hist_win.data() + (static_cast<std::size_t>(b) * hist_len + qp) * D);
            for (int d = 0; d < D; ++d) { kv[d] = t::bf16_to_f32(src[d]); }
            keys.push_back(std::move(kv));
        }
        if (ratio > 0) {
            const int vis = (p + 1) / ratio;
            const int cnt = sparse_mode ? cnt_h[c] : vis;
            for (int i = 0; i < cnt; ++i) {
                const int j = sparse_mode ? topk_h[static_cast<std::size_t>(c) * top_k + i] : i;
                if (j < 0) { continue; }
                const int pg         = bt[static_cast<std::size_t>(b) * pages_per_row + ((j * ratio) >> 6)];
                const int slot       = j & (slots_per_pg - 1);
                const std::size_t gs = static_cast<std::size_t>(pg) * slots_per_pg + slot;
                keys.push_back(decode_nvfp4_vec(h_cdata.data() + gs * 256, h_cscale.data() + gs * 32, D));
            }
        }

        for (int h : {0, 1, 7, 8, 15, 16, 31, 47, 63}) {
            std::vector<double> qv(D);
            for (int d = 0; d < D; ++d) {
                qv[d] = t::bf16_to_f32(q_h[(static_cast<std::size_t>(c) * H + h) * D + d]);
            }
            std::vector<double> sc(keys.size());
            double m = -1e30;
            for (std::size_t k = 0; k < keys.size(); ++k) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) { dot += qv[d] * keys[k][d]; }
                sc[k] = dot * scale;
                m     = std::max(m, sc[k]);
            }
            double l = std::exp(static_cast<double>(sink_h[h]) - m);
            std::vector<double> acc(D, 0.0);
            for (std::size_t k = 0; k < keys.size(); ++k) {
                const double w = std::exp(sc[k] - m);
                l += w;
                for (int d = 0; d < D; ++d) { acc[d] += w * keys[k][d]; }
            }
            for (int d = 0; d < D; ++d) {
                got.push_back(t::bf16_to_f32(out_bits[(static_cast<std::size_t>(c) * H + h) * D + d]));
                ref.push_back(acc[d] / l);
            }
        }
    }
    const t::ReductionCriterion crit{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
    failures += t::verify_reduction(label, got, ref, crit);
}

void test_compressor_state_commit() {
    // Verify non-mutating compressor_pool_norm_batched(..., update_state=false) + selective
    // compressor_state_commit() against sequential ground truth across heterogeneous counts.
    constexpr int D = 512, B = 4, W = 6, ratio = 2, rows = 6;
    std::uint32_t st = 1337;
    std::vector<std::uint16_t> nw(D);
    for (auto& v : nw) { v = t::f32_to_bf16(0.6F + std::fabs(uniform(st))); }

    // Initial state at positions {0, 1, 2, 3} -> lanes {0, 1, 2, 3} start at pos {2, 3, 4, 5}.
    const std::vector<std::int32_t> table_rows = {5, 1, 3, 0};
    const std::vector<std::int32_t> base_pos   = {2, 3, 4, 5};
    const std::vector<std::int32_t> counts     = {0, 1, 3, 6};

    std::vector<float> init_kv(static_cast<std::size_t>(rows) * ratio * D, 0.0F);
    std::vector<float> init_sc(static_cast<std::size_t>(rows) * ratio * D, 0.0F);
    for (auto& v : init_kv) { v = uniform(st); }
    for (auto& v : init_sc) { v = uniform(st) * 1.5F; }

    std::vector<float> kv(static_cast<std::size_t>(B * W) * D);
    std::vector<float> sc(static_cast<std::size_t>(B * W) * D);
    for (auto& v : kv) { v = uniform(st); }
    for (auto& v : sc) { v = uniform(st) * 1.5F; }

    std::vector<std::int32_t> pos(B * W);
    for (int b = 0; b < B; ++b) {
        for (int w = 0; w < W; ++w) { pos[b * W + w] = base_pos[b] + w; }
    }

    DeviceBuffer d_nw(D * 2), d_kv(kv.size() * 4), d_sc(sc.size() * 4);
    DeviceBuffer d_skv(init_kv.size() * 4), d_ssc(init_sc.size() * 4);
    DeviceBuffer d_rows(B * 4), d_pos(B * W * 4), d_cnt(B * 4), d_bt(16);
    t::GuardedDeviceBuffer d_out(static_cast<std::size_t>(B * W) * D * 2);
    d_out.fill(0xaa);
    d_nw.copy_from_host(nw.data(), d_nw.bytes);
    d_kv.copy_from_host(kv.data(), d_kv.bytes);
    d_sc.copy_from_host(sc.data(), d_sc.bytes);
    d_skv.copy_from_host(init_kv.data(), d_skv.bytes);
    d_ssc.copy_from_host(init_sc.data(), d_ssc.bytes);
    d_rows.copy_from_host(table_rows.data(), d_rows.bytes);
    d_pos.copy_from_host(pos.data(), d_pos.bytes);
    d_cnt.copy_from_host(counts.data(), d_cnt.bytes);

    Tensor t_nw(d_nw.p, DType::BF16, {D});
    Tensor t_kv(d_kv.p, DType::FP32, {D, B * W});
    Tensor t_sc(d_sc.p, DType::FP32, {D, B * W});
    Tensor t_skv(d_skv.p, DType::FP32, {D, ratio, rows});
    Tensor t_ssc(d_ssc.p, DType::FP32, {D, ratio, rows});
    Tensor t_out(d_out.data(), DType::BF16, {D, B * W});
    Tensor t_pos(d_pos.p, DType::I32, {B * W});
    Tensor t_rows(d_rows.p, DType::I32, {B});
    Tensor t_cnt(d_cnt.p, DType::I32, {B});
    LatentBatch lb{.block_tables = Tensor(d_bt.p, DType::I32, {1, B}),
                   .table_rows   = t_rows,
                   .positions    = t_pos,
                   .batch        = B,
                   .width        = W};

    // Non-mutating verify call: state must remain bit-identical to init_{kv,sc}.
    compressor_pool_norm_batched(t_kv, &t_sc, t_nw, 1e-6F, ratio, lb, &t_skv, &t_ssc, t_out,
                                 nullptr, /*update_state=*/false);
    t::cuda_synchronize();
    failures += d_out.verify_guards("compressor_nonmutating");
    const auto after_nomut_kv = t::from_device<float>(d_skv.p, init_kv.size());
    const auto after_nomut_sc = t::from_device<float>(d_ssc.p, init_sc.size());
    if (after_nomut_kv != init_kv || after_nomut_sc != init_sc) {
        std::fprintf(stderr, "FAIL compressor_nonmutating: update_state=false mutated state\n");
        ++failures;
        return;
    }

    // Selective commit of [0 .. counts[b]-1].
    compressor_state_commit(t_kv, t_sc, t_pos, t_rows, t_cnt, B, W, ratio, t_skv, t_ssc, nullptr);
    t::cuda_synchronize();
    const auto got_kv = t::from_device<float>(d_skv.p, init_kv.size());
    const auto got_sc = t::from_device<float>(d_ssc.p, init_sc.size());

    auto exp_kv = init_kv;
    auto exp_sc = init_sc;
    for (int b = 0; b < B; ++b) {
        const int cnt = counts[b];
        const int r   = table_rows[b];
        for (int w = std::max(0, cnt - ratio); w < cnt; ++w) {
            const int c    = b * W + w;
            const int slot = pos[c] % ratio;
            for (int d = 0; d < D; ++d) {
                const std::size_t src = static_cast<std::size_t>(c) * D + d;
                const std::size_t dst = (static_cast<std::size_t>(r) * ratio + slot) * D + d;
                exp_kv[dst]           = kv[src];
                exp_sc[dst]           = sc[src];
            }
        }
    }
    if (got_kv != exp_kv || got_sc != exp_sc) {
        std::fprintf(stderr, "FAIL compressor_state_commit: bit mismatch vs reference\n");
        ++failures;
    }
}

void test_window_ring_write_committed() {
    constexpr int D = 512, B = 4, W = 6, window = 128, rows = 6;
    std::uint32_t st = 4242;
    std::vector<std::uint16_t> init_ring(static_cast<std::size_t>(rows) * window * D);
    for (auto& v : init_ring) { v = t::f32_to_bf16(uniform(st)); }
    std::vector<std::uint16_t> wkv(static_cast<std::size_t>(B * W) * D);
    for (auto& v : wkv) { v = t::f32_to_bf16(uniform(st) * 2.0F); }

    const std::vector<std::int32_t> table_rows = {4, 0, 5, 2};
    const std::vector<std::int32_t> base_pos   = {125, 0, 255, 10}; // wrap boundary + fresh start
    const std::vector<std::int32_t> counts     = {4, 0, 6, 1};
    std::vector<std::int32_t> pos(B * W);
    for (int b = 0; b < B; ++b) {
        for (int w = 0; w < W; ++w) { pos[b * W + w] = base_pos[b] + w; }
    }

    DeviceBuffer d_ring(init_ring.size() * 2), d_wkv(wkv.size() * 2);
    DeviceBuffer d_pos(B * W * 4), d_rows(B * 4), d_cnt(B * 4);
    d_ring.copy_from_host(init_ring.data(), d_ring.bytes);
    d_wkv.copy_from_host(wkv.data(), d_wkv.bytes);
    d_pos.copy_from_host(pos.data(), d_pos.bytes);
    d_rows.copy_from_host(table_rows.data(), d_rows.bytes);
    d_cnt.copy_from_host(counts.data(), d_cnt.bytes);

    WindowRingView rv{Tensor(d_ring.p, DType::BF16, {D, window, rows})};
    window_ring_write_committed(Tensor(d_wkv.p, DType::BF16, {D, B * W}),
                                Tensor(d_pos.p, DType::I32, {B * W}),
                                Tensor(d_rows.p, DType::I32, {B}),
                                Tensor(d_cnt.p, DType::I32, {B}), B, W, rv, nullptr);
    t::cuda_synchronize();

    const auto got = t::from_device<std::uint16_t>(d_ring.p, init_ring.size());
    auto exp       = init_ring;
    for (int b = 0; b < B; ++b) {
        const int cnt = counts[b];
        const int r   = table_rows[b];
        for (int w = std::max(0, cnt - window); w < cnt; ++w) {
            const int c    = b * W + w;
            const int slot = pos[c] % window;
            std::copy_n(wkv.data() + static_cast<std::size_t>(c) * D, D,
                        exp.data() + (static_cast<std::size_t>(r) * window + slot) * D);
        }
    }
    if (got != exp) {
        std::fprintf(stderr, "FAIL window_ring_write_committed: bit mismatch vs reference\n");
        ++failures;
    }
}

void test_window_block_latent_attention(int batch_n, int block_size,
                                        const std::vector<std::int32_t>& frontiers, int splits,
                                        bool graph_replay) {
    constexpr int H = 64, D = 512, window = 128, rows = 8;
    const int cols   = batch_n * block_size;
    std::uint32_t st = 9001u + static_cast<std::uint32_t>(batch_n * 31 + splits * 7 +
                                                          (graph_replay ? 100 : 0));

    std::vector<std::int32_t> table_rows(batch_n);
    for (int b = 0; b < batch_n; ++b) { table_rows[b] = rows - 1 - b; }

    // Populate ring by writing sequential history [0 .. frontiers[b]-1] mod window into each lane.
    std::vector<std::uint16_t> ring_h(static_cast<std::size_t>(rows) * window * D, 0);
    for (int b = 0; b < batch_n; ++b) {
        const int r  = table_rows[b];
        const int f  = frontiers[b];
        const int lo = std::max(0, f - window);
        for (int p = lo; p < f; ++p) {
            const int slot = p % window;
            auto* dst      = ring_h.data() + (static_cast<std::size_t>(r) * window + slot) * D;
            for (int d = 0; d < D; ++d) { dst[d] = t::f32_to_bf16(uniform(st) * 0.8F); }
        }
    }

    std::vector<std::uint16_t> q_h(static_cast<std::size_t>(cols) * H * D);
    std::vector<std::uint16_t> bkv_h(static_cast<std::size_t>(cols) * D);
    std::vector<float> sink_h(H);
    for (auto& v : q_h) { v = t::f32_to_bf16(uniform(st) * 0.7F); }
    for (auto& v : bkv_h) { v = t::f32_to_bf16(uniform(st) * 0.8F); }
    for (auto& v : sink_h) { v = uniform(st) * 0.5F; }

    DeviceBuffer d_ring(ring_h.size() * 2), d_q(q_h.size() * 2), d_bkv(bkv_h.size() * 2);
    DeviceBuffer d_sink(H * 4), d_front(batch_n * 4), d_rows(batch_n * 4);
    d_ring.copy_from_host(ring_h.data(), d_ring.bytes);
    d_q.copy_from_host(q_h.data(), d_q.bytes);
    d_bkv.copy_from_host(bkv_h.data(), d_bkv.bytes);
    d_sink.copy_from_host(sink_h.data(), d_sink.bytes);
    d_front.copy_from_host(frontiers.data(), d_front.bytes);
    d_rows.copy_from_host(table_rows.data(), d_rows.bytes);

    t::GuardedDeviceBuffer d_out(static_cast<std::size_t>(cols) * H * D * 2);
    d_out.fill(0xff);
    const std::size_t ws_bytes = window_block_latent_attention_workspace_bytes(H, D, cols, splits);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));

    WindowRingView rv{Tensor(d_ring.p, DType::BF16, {D, window, rows})};
    Tensor t_q(d_q.p, DType::BF16, {H * D, cols});
    Tensor t_bkv(d_bkv.p, DType::BF16, {D, cols});
    Tensor t_sink(d_sink.p, DType::FP32, {H});
    Tensor t_front(d_front.p, DType::I32, {batch_n});
    Tensor t_rows(d_rows.p, DType::I32, {batch_n});
    Tensor t_out(d_out.data(), DType::BF16, {H * D, cols});
    const float scale = 1.0F / std::sqrt(static_cast<float>(D));

    auto run_op = [&](cudaStream_t strm) {
        window_block_latent_attention(t_q, t_bkv, rv, t_sink, t_front, t_rows, batch_n, block_size,
                                      window, scale, splits, d_ws.p, ws_bytes, t_out, strm);
    };
    if (graph_replay) {
        DeviceContext ctx;
        DecodeGraphDefinition def;
        DecodeGraphExecutable exec;
        def.capture(ctx.stream, [&] { run_op(ctx.stream); });
        exec.instantiate(def);
        d_out.fill(0xff);
        exec.launch(ctx.stream);
        t::cuda_synchronize();
    } else {
        run_op(nullptr);
        t::cuda_synchronize();
    }

    const std::string label = "window_block_attn B=" + std::to_string(batch_n) +
                              " blk=" + std::to_string(block_size) + " S=" + std::to_string(splits) +
                              (graph_replay ? " graph" : "");
    failures += d_out.verify_guards(label);
    const auto out_bits = t::from_device<std::uint16_t>(d_out.data(), static_cast<std::size_t>(cols) * H * D);

    // Determinism check.
    t::GuardedDeviceBuffer d_out2(static_cast<std::size_t>(cols) * H * D * 2);
    d_out2.fill(0x55);
    Tensor t_out2(d_out2.data(), DType::BF16, {H * D, cols});
    window_block_latent_attention(t_q, t_bkv, rv, t_sink, t_front, t_rows, batch_n, block_size,
                                  window, scale, splits, d_ws.p, ws_bytes, t_out2, nullptr);
    t::cuda_synchronize();
    const auto out_bits2 = t::from_device<std::uint16_t>(d_out2.data(), static_cast<std::size_t>(cols) * H * D);
    if (out_bits != out_bits2) {
        std::fprintf(stderr, "FAIL %s: non-deterministic output across replay\n", label.c_str());
        ++failures;
        return;
    }

    // Independent FP64 oracle: every query in sequence b attends to all committed ring slots
    // [0 .. min(window, frontiers[b])-1] PLUS all `block_size` block_kv entries (bidirectional!).
    std::vector<double> got, ref;
    for (int c = 0; c < cols; ++c) {
        const int b   = c / block_size;
        const int r   = table_rows[b];
        const int ctx = std::min(window, std::max(0, frontiers[b]));
        std::vector<std::vector<double>> keys;
        keys.reserve(static_cast<std::size_t>(ctx + block_size));
        for (int k = 0; k < ctx; ++k) {
            std::vector<double> kv(D);
            const auto* src = ring_h.data() + (static_cast<std::size_t>(r) * window + k) * D;
            for (int d = 0; d < D; ++d) { kv[d] = t::bf16_to_f32(src[d]); }
            keys.push_back(std::move(kv));
        }
        for (int j = 0; j < block_size; ++j) {
            std::vector<double> kv(D);
            const auto* src = bkv_h.data() + static_cast<std::size_t>(b * block_size + j) * D;
            for (int d = 0; d < D; ++d) { kv[d] = t::bf16_to_f32(src[d]); }
            keys.push_back(std::move(kv));
        }
        for (int h : {0, 1, 15, 16, 31, 47, 63}) {
            std::vector<double> qv(D);
            for (int d = 0; d < D; ++d) {
                qv[d] = t::bf16_to_f32(q_h[(static_cast<std::size_t>(c) * H + h) * D + d]);
            }
            std::vector<double> sc(keys.size());
            double m = -1e30;
            for (std::size_t k = 0; k < keys.size(); ++k) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) { dot += qv[d] * keys[k][d]; }
                sc[k] = dot * scale;
                m     = std::max(m, sc[k]);
            }
            double l = std::exp(static_cast<double>(sink_h[h]) - m);
            std::vector<double> acc(D, 0.0);
            for (std::size_t k = 0; k < keys.size(); ++k) {
                const double w = std::exp(sc[k] - m);
                l += w;
                for (int d = 0; d < D; ++d) { acc[d] += w * keys[k][d]; }
            }
            for (int d = 0; d < D; ++d) {
                got.push_back(t::bf16_to_f32(out_bits[(static_cast<std::size_t>(c) * H + h) * D + d]));
                ref.push_back(acc[d] / l);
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
        test_compressor_ratio2_batched();
        test_compressor_state_commit();
        test_window_ring_write_committed();

        // Indexer full pipeline: ratio=1 & ratio=2, short & long (sparse top-k), masked & unmasked.
        test_indexer_pipeline(2, 160, 64, false);
        test_indexer_pipeline(2, 320, 64, true);
        test_indexer_pipeline(1, 200, 64, false);
        test_indexer_pipeline(1, 600, 128, true);

        // Attention full pipeline: window-only (ratio=0), ratio=1, ratio=2, multi-lane decode
        // (Split-KV S=8), prefill (S=1), dense & sparse top-k, CUDA Graph replay.
        test_attention_pipeline(0, 4, 1, 150, 0, 8, false, false);
        test_attention_pipeline(2, 6, 1, 300, 64, 8, false, false);
        test_attention_pipeline(2, 6, 1, 300, 64, 8, true, false);
        test_attention_pipeline(1, 4, 1, 200, 96, 8, true, true);  // CUDA graph replay!
        test_attention_pipeline(2, 1, 33, 180, 64, 1, true, false); // prefill single-split
        test_attention_pipeline(1, 1, 17, 0, 32, 1, false, false);  // fresh prompt start (hist=0)

        // Bidirectional sliding-window + block attention (DSpark draft shape: block_size=5).
        test_window_block_latent_attention(1, 5, {0}, 1, false);
        test_window_block_latent_attention(1, 5, {37}, 1, false);
        test_window_block_latent_attention(1, 5, {200}, 4, false);
        test_window_block_latent_attention(6, 5, {0, 12, 128, 129, 255, 513}, 1, false);
        test_window_block_latent_attention(6, 5, {0, 12, 128, 129, 255, 513}, 4, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sparse_latent_attention test exception: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
