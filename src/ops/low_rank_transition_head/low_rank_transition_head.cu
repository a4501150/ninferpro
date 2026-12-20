#include "infernix/ops/low_rank_transition_head.h"

#include "core/device.h"
#include "ops/kernel/sampling_device.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kCandidates = kSparseSpeculativeCandidates; // 16
constexpr int kMaxBatch   = 8;
constexpr int kMaxRank    = 512;
constexpr int kNumTiles   = 256;

std::size_t align256(std::size_t n) { return (n + 255U) / 256U * 256U; }

void check_cuda(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

__device__ __forceinline__ bool is_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ bool is_worse(float va, int ia, float vb, int ib) {
    return (va < vb) || (va == vb && ia > ib);
}

// Phase 1 per step: streams w2 [R, V] ONCE across all B rows (grid = kNumTiles, block = 256 = 8
// warps), accumulates base_logits + dot(w2[v], w1[prev[b]]), extracts each tile's exact top-16
// per row into partial_{val,id}, and computes confidence[step, b] on block 0.
template <int kMaxB>
__global__ __launch_bounds__(256) void low_rank_transition_partial_kernel(
    const bf16* __restrict__ base_logits, const bf16* __restrict__ hidden,
    const bf16* __restrict__ w1, const bf16* __restrict__ w2,
    const float* __restrict__ confidence_proj, const std::int32_t* __restrict__ prev_tokens,
    int vocab_stride, int token_domain, int hidden_dim, int rank, int batch, int steps, int step,
    float* __restrict__ partial_val, std::int32_t* __restrict__ partial_id,
    float* __restrict__ confidence) {
    constexpr int kWarps = 8;

    __shared__ float smem_e[kMaxB][kMaxRank];
    __shared__ float smem_top_v[kMaxB][kWarps][kCandidates];
    __shared__ int smem_top_id[kMaxB][kWarps][kCandidates];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int tile    = static_cast<int>(blockIdx.x);

    // Load w1[prev_tokens[b]] into shared memory for all active rows b < batch.
    for (int b = 0; b < batch; ++b) {
        int tok = prev_tokens[b];
        if (tok < 0 || tok >= vocab_stride) { tok = 0; }
        const bf16* row_ptr = w1 + static_cast<std::size_t>(tok) * rank;
        for (int r = tid; r < rank; r += 256) { smem_e[b][r] = __bfloat162float(row_ptr[r]); }
    }
    // Initialize warp top-16 tables in shared memory.
    for (int idx = tid; idx < kMaxB * kWarps * kCandidates; idx += 256) {
        const int rem                                          = idx % (kWarps * kCandidates);
        smem_top_v[idx / (kWarps * kCandidates)][rem / kCandidates][rem % kCandidates]  = -INFINITY;
        smem_top_id[idx / (kWarps * kCandidates)][rem / kCandidates][rem % kCandidates] = token_domain;
    }
    __syncthreads();

    // Block 0 computes confidence[b * steps + step] = sigmoid(dot(confidence_proj, [h; e])) in FP32.
    if (tile == 0 && warp_id < batch) {
        const int b        = warp_id;
        const bf16* h_col  = hidden + static_cast<std::size_t>(b * steps + step) * hidden_dim;
        float dot          = 0.0F;
        for (int d = lane; d < hidden_dim; d += 32) {
            dot = fmaf(confidence_proj[d], __bfloat162float(h_col[d]), dot);
        }
        for (int r = lane; r < rank; r += 32) {
            dot = fmaf(confidence_proj[hidden_dim + r], smem_e[b][r], dot);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, off);
        }
        if (lane == 0) { confidence[b * steps + step] = 1.0F / (1.0F + expf(-dot)); }
    }

    // Tile vocab slice [v_start, v_end).
    const int v_start = (token_domain * tile) / kNumTiles;
    const int v_end   = (token_domain * (tile + 1)) / kNumTiles;

    float min_v[kMaxB];
    int min_id[kMaxB];
    int min_slot[kMaxB];
#pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
        min_v[b]    = -INFINITY;
        min_id[b]   = token_domain;
        min_slot[b] = 0;
    }

    const int r8_count = rank >> 3; // rank is a multiple of 8

    for (int v = v_start + warp_id; v < v_end; v += kWarps) {
        const auto* w2_row =
            reinterpret_cast<const uint4*>(w2 + static_cast<std::size_t>(v) * rank);
        float acc[kMaxB];
#pragma unroll
        for (int b = 0; b < kMaxB; ++b) { acc[b] = 0.0F; }

        if (r8_count == 32) {
            // Fast path for R = 256: exactly one coalesced 16-byte load per lane.
            const uint4 raw    = __ldg(w2_row + lane);
            const float2 f0    = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1    = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float2 f2    = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            const float2 f3    = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            const int r0       = lane << 3;
#pragma unroll
            for (int b = 0; b < kMaxB; ++b) {
                if (b < batch) {
                    const float4 e0 = *reinterpret_cast<const float4*>(&smem_e[b][r0]);
                    const float4 e1 = *reinterpret_cast<const float4*>(&smem_e[b][r0 + 4]);
                    acc[b]          = fmaf(f0.x, e0.x, acc[b]);
                    acc[b]          = fmaf(f0.y, e0.y, acc[b]);
                    acc[b]          = fmaf(f1.x, e0.z, acc[b]);
                    acc[b]          = fmaf(f1.y, e0.w, acc[b]);
                    acc[b]          = fmaf(f2.x, e1.x, acc[b]);
                    acc[b]          = fmaf(f2.y, e1.y, acc[b]);
                    acc[b]          = fmaf(f3.x, e1.z, acc[b]);
                    acc[b]          = fmaf(f3.y, e1.w, acc[b]);
                }
            }
        } else {
            for (int c8 = lane; c8 < r8_count; c8 += 32) {
                const uint4 raw = __ldg(w2_row + c8);
                const float2 f0 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f1 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                const float2 f2 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
                const float2 f3 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
                const int r0 = c8 << 3;
#pragma unroll
                for (int b = 0; b < kMaxB; ++b) {
                    if (b < batch) {
                        const float4 e0 = *reinterpret_cast<const float4*>(&smem_e[b][r0]);
                        const float4 e1 = *reinterpret_cast<const float4*>(&smem_e[b][r0 + 4]);
                        acc[b]          = fmaf(f0.x, e0.x, acc[b]);
                        acc[b]          = fmaf(f0.y, e0.y, acc[b]);
                        acc[b]          = fmaf(f1.x, e0.z, acc[b]);
                        acc[b]          = fmaf(f1.y, e0.w, acc[b]);
                        acc[b]          = fmaf(f2.x, e1.x, acc[b]);
                        acc[b]          = fmaf(f2.y, e1.y, acc[b]);
                        acc[b]          = fmaf(f3.x, e1.z, acc[b]);
                        acc[b]          = fmaf(f3.y, e1.w, acc[b]);
                    }
                }
            }
        }

#pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
            if (b < batch) {
                float dot = acc[b];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFU, dot, off);
                }
                if (lane == 0) {
                    const float score =
                        __bfloat162float(
                            base_logits[static_cast<std::size_t>(b * steps + step) * vocab_stride +
                                        v]) +
                        dot;
                    if (is_better(score, v, min_v[b], min_id[b])) {
                        smem_top_v[b][warp_id][min_slot[b]]  = score;
                        smem_top_id[b][warp_id][min_slot[b]] = v;
                        float wv = smem_top_v[b][warp_id][0];
                        int wi   = smem_top_id[b][warp_id][0];
                        int ws   = 0;
#pragma unroll
                        for (int s = 1; s < kCandidates; ++s) {
                            const float cv = smem_top_v[b][warp_id][s];
                            const int ci   = smem_top_id[b][warp_id][s];
                            if (is_worse(cv, ci, wv, wi)) {
                                wv = cv;
                                wi = ci;
                                ws = s;
                            }
                        }
                        min_v[b]    = wv;
                        min_id[b]   = wi;
                        min_slot[b] = ws;
                    }
                }
            }
        }
    }

    __syncthreads();

    // Warp b merges the 8 warps' 16-entry lists (128 candidates = 4 per lane) into the tile's
    // exact top-16 sorted descending by (val, -id).
    if (warp_id < batch) {
        const int b = warp_id;
        float lv[4];
        int li[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = lane + u * 32; // 0..127
            lv[u]         = smem_top_v[b][idx >> 4][idx & 15];
            li[u]         = smem_top_id[b][idx >> 4][idx & 15];
        }
        const std::size_t out_base =
            (static_cast<std::size_t>(b) * kNumTiles + tile) * kCandidates;
        for (int k = 0; k < kCandidates; ++k) {
            float bv = lv[0];
            int bi   = li[0];
            int bu   = 0;
#pragma unroll
            for (int u = 1; u < 4; ++u) {
                if (is_better(lv[u], li[u], bv, bi)) {
                    bv = lv[u];
                    bi = li[u];
                    bu = u;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFU, bv, off);
                const int oi   = __shfl_xor_sync(0xFFFFFFFFU, bi, off);
                if (is_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                partial_val[out_base + k] = bv;
                partial_id[out_base + k]  = bi;
            }
            if (li[bu] == bi && lv[bu] == bv) {
                lv[bu] = -INFINITY;
                li[bu] = token_domain;
            }
        }
    }
}

// Phase 2 per step: one 256-thread CTA per row merges kNumTiles * 16 = 4096 partial candidates
// into the exact global top-16, applies SamplingConfig (greedy or top-16 sparse sampling), writes
// drafts / candidate_ids / proposal_q, and advances prev_tokens[b] for the next step.
__global__ __launch_bounds__(256) void low_rank_transition_merge_sample_kernel(
    const float* __restrict__ partial_val, const std::int32_t* __restrict__ partial_id,
    const SamplingConfig* __restrict__ configs, const std::int32_t* __restrict__ frontiers,
    int token_domain, int steps, int step, std::int32_t* __restrict__ prev_tokens,
    std::int32_t* __restrict__ drafts, std::int32_t* __restrict__ candidate_ids,
    float* __restrict__ proposal_q) {
    constexpr int kTotal = kNumTiles * kCandidates; // 4096
    constexpr int kWarps = 8;

    __shared__ float smem_v[kTotal];
    __shared__ int smem_id[kTotal];
    __shared__ float smem_wv[kWarps];
    __shared__ int smem_wi[kWarps];
    __shared__ int smem_wp[kWarps];
    __shared__ float out_v[kCandidates];
    __shared__ int out_id[kCandidates];

    const int b       = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const std::size_t in_base = static_cast<std::size_t>(b) * kTotal;
    for (int i = tid; i < kTotal; i += 256) {
        smem_v[i]  = partial_val[in_base + i];
        smem_id[i] = partial_id[in_base + i];
    }
    __syncthreads();

    for (int k = 0; k < kCandidates; ++k) {
        float bv = -INFINITY;
        int bi   = token_domain;
        int bp   = -1;
        for (int i = tid; i < kTotal; i += 256) {
            const float cv = smem_v[i];
            const int ci   = smem_id[i];
            if (is_better(cv, ci, bv, bi)) {
                bv = cv;
                bi = ci;
                bp = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFU, bv, off);
            const int oi   = __shfl_xor_sync(0xFFFFFFFFU, bi, off);
            const int op   = __shfl_xor_sync(0xFFFFFFFFU, bp, off);
            if (is_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        if (lane == 0) {
            smem_wv[warp_id] = bv;
            smem_wi[warp_id] = bi;
            smem_wp[warp_id] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = smem_wv[0];
            int gi   = smem_wi[0];
            int gp   = smem_wp[0];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) {
                if (is_better(smem_wv[w], smem_wi[w], gv, gi)) {
                    gv = smem_wv[w];
                    gi = smem_wi[w];
                    gp = smem_wp[w];
                }
            }
            out_v[k]  = gv;
            out_id[k] = gi;
            if (gp >= 0) {
                smem_v[gp]  = -INFINITY;
                smem_id[gp] = token_domain;
            }
        }
        __syncthreads();
    }

    if (tid != 0) { return; }

    // Count valid candidates (finite score and id < token_domain).
    int count = 0;
    for (int j = 0; j < kCandidates; ++j) {
        if (out_id[j] >= 0 && out_id[j] < token_domain && isfinite(out_v[j])) {
            ++count;
        } else {
            break;
        }
    }
    if (count == 0) {
        out_id[0] = 0;
        out_v[0]  = 0.0F;
        count     = 1;
    }

    const int col        = b * steps + step;
    std::int32_t* cand   = candidate_ids + static_cast<std::size_t>(col) * kCandidates;
    float* q             = proposal_q + static_cast<std::size_t>(col) * kCandidates;
    for (int j = 0; j < count; ++j) {
        cand[j] = out_id[j];
        q[j]    = 0.0F;
    }
    int next = 0;
    for (int j = count; j < kCandidates; ++j) {
        bool taken = true;
        while (taken) {
            taken = false;
            for (int i = 0; i < j; ++i) { taken |= (cand[i] == next); }
            if (taken) { ++next; }
        }
        cand[j] = next++;
        q[j]    = 0.0F;
    }

    const SamplingConfig cfg = configs[b];
    if (!(cfg.temperature > 0.0F)) {
        q[0]            = 1.0F;
        drafts[col]     = cand[0];
        prev_tokens[b]  = cand[0];
        return;
    }

    const int ranks   = (cfg.top_k > 0 && cfg.top_k < count) ? cfg.top_k : count;
    const float inv_t = 1.0F / cfg.temperature;
    const auto weight = [&](int j) { return expf((out_v[j] - out_v[0]) * inv_t); };
    float total       = 0.0F;
    for (int j = 0; j < ranks; ++j) { total += weight(j); }
    const float floor_w = cfg.min_p > 0.0F ? cfg.min_p : -1.0F;
    const float target  = cfg.top_p * total;
    float mass          = 0.0F;
    int support         = 0;
    for (int j = 0; j < ranks; ++j) {
        const float w = weight(j);
        if (w < floor_w) { break; }
        mass += w;
        support = j + 1;
        if (cfg.top_p < 1.0F && mass >= target) { break; }
    }
    if (support < 1) {
        support = 1;
        mass    = weight(0);
    }
    for (int j = 0; j < support; ++j) { q[j] = weight(j) / mass; }
    const float u =
        sampling_uniform(cfg.seed, frontiers[b] + step, kSamplePurposeDraftProposal,
                         static_cast<unsigned int>(step));
    int pick         = support - 1;
    float cumulative = 0.0F;
    for (int j = 0; j < support; ++j) {
        cumulative += q[j];
        if (u < cumulative) {
            pick = j;
            break;
        }
    }
    drafts[col]    = cand[pick];
    prev_tokens[b] = cand[pick];
}

template <int kMaxB>
void launch_partial(const bf16* base_logits, const bf16* hidden, const bf16* w1, const bf16* w2,
                    const float* confidence_proj, const std::int32_t* prev_tokens, int vocab_stride,
                    int token_domain, int hidden_dim, int rank, int batch, int steps, int step,
                    float* partial_val, std::int32_t* partial_id, float* confidence,
                    cudaStream_t stream) {
    low_rank_transition_partial_kernel<kMaxB><<<kNumTiles, 256, 0, stream>>>(
        base_logits, hidden, w1, w2, confidence_proj, prev_tokens, vocab_stride, token_domain,
        hidden_dim, rank, batch, steps, step, partial_val, partial_id, confidence);
}

} // namespace

std::size_t low_rank_transition_sample_workspace_bytes(std::int32_t max_batch) {
    if (max_batch < 1 || max_batch > kMaxBatch) {
        throw std::invalid_argument("low_rank_transition_sample_workspace_bytes: invalid max_batch");
    }
    const std::size_t vals =
        align256(static_cast<std::size_t>(max_batch) * kNumTiles * kCandidates * sizeof(float));
    const std::size_t ids =
        align256(static_cast<std::size_t>(max_batch) * kNumTiles * kCandidates * sizeof(std::int32_t));
    const std::size_t prev = align256(static_cast<std::size_t>(max_batch) * sizeof(std::int32_t));
    return vals + ids + prev;
}

void low_rank_transition_sample(const Tensor& base_logits, const Tensor& hidden, const Tensor& w1,
                                const Tensor& w2, const Tensor& confidence_proj,
                                const Tensor& anchors, const Tensor& frontiers,
                                const SamplingConfig* configs, std::int32_t token_domain,
                                std::int32_t batch, std::int32_t steps, void* workspace,
                                std::size_t workspace_bytes, Tensor& drafts, Tensor& candidate_ids,
                                Tensor& proposal_q, Tensor& confidence, cudaStream_t stream) {
    if (batch < 1 || batch > kMaxBatch || steps < 1 || configs == nullptr) {
        throw std::invalid_argument("low_rank_transition_sample: invalid batch/steps/configs");
    }
    const int cols = batch * steps;
    if (base_logits.data == nullptr || base_logits.dtype != DType::BF16 ||
        !base_logits.is_contiguous() || hidden.data == nullptr || hidden.dtype != DType::BF16 ||
        !hidden.is_contiguous() || w1.data == nullptr || w1.dtype != DType::BF16 ||
        !w1.is_contiguous() || w2.data == nullptr || w2.dtype != DType::BF16 ||
        !w2.is_contiguous() || confidence_proj.data == nullptr ||
        confidence_proj.dtype != DType::FP32 || !confidence_proj.is_contiguous() ||
        anchors.data == nullptr || anchors.dtype != DType::I32 || !anchors.is_contiguous() ||
        frontiers.data == nullptr || frontiers.dtype != DType::I32 || !frontiers.is_contiguous() ||
        drafts.data == nullptr || drafts.dtype != DType::I32 || !drafts.is_contiguous() ||
        candidate_ids.data == nullptr || candidate_ids.dtype != DType::I32 ||
        !candidate_ids.is_contiguous() || proposal_q.data == nullptr ||
        proposal_q.dtype != DType::FP32 || !proposal_q.is_contiguous() ||
        confidence.data == nullptr || confidence.dtype != DType::FP32 ||
        !confidence.is_contiguous()) {
        throw std::invalid_argument("low_rank_transition_sample: invalid tensor dtype/layout");
    }
    const int vocab = base_logits.ne[0];
    const int h     = hidden.ne[0];
    const int rank  = w1.ne[0];
    if (base_logits.ne[1] != cols || hidden.ne[1] != cols || w1.ne[1] != vocab ||
        w2.ne[0] != rank || w2.ne[1] != vocab || rank < 8 || rank > kMaxRank || (rank & 7) != 0 ||
        token_domain < 1 || token_domain > vocab || confidence_proj.numel() != static_cast<std::size_t>(h + rank) ||
        anchors.ne[0] != batch || frontiers.ne[0] != batch || drafts.ne[0] != steps ||
        drafts.ne[1] != batch || candidate_ids.ne[0] != kCandidates ||
        candidate_ids.ne[1] != steps || candidate_ids.ne[2] != batch ||
        proposal_q.ne[0] != kCandidates || proposal_q.ne[1] != steps ||
        proposal_q.ne[2] != batch || confidence.ne[0] != steps || confidence.ne[1] != batch) {
        throw std::invalid_argument("low_rank_transition_sample: shape mismatch");
    }
    const std::size_t need = low_rank_transition_sample_workspace_bytes(batch);
    if (workspace == nullptr || workspace_bytes < need) {
        throw std::invalid_argument("low_rank_transition_sample: insufficient workspace");
    }
    const std::size_t vals_bytes =
        align256(static_cast<std::size_t>(batch) * kNumTiles * kCandidates * sizeof(float));
    const std::size_t ids_bytes = align256(static_cast<std::size_t>(batch) * kNumTiles *
                                           kCandidates * sizeof(std::int32_t));
    auto* ws              = static_cast<std::uint8_t*>(workspace);
    auto* partial_val     = reinterpret_cast<float*>(ws);
    auto* partial_id      = reinterpret_cast<std::int32_t*>(ws + vals_bytes);
    auto* prev_tokens_buf = reinterpret_cast<std::int32_t*>(ws + vals_bytes + ids_bytes);

    CUDA_CHECK(cudaMemcpyAsync(prev_tokens_buf, anchors.data,
                               static_cast<std::size_t>(batch) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToDevice, stream));

    const auto* bl_p  = static_cast<const bf16*>(base_logits.data);
    const auto* h_p   = static_cast<const bf16*>(hidden.data);
    const auto* w1_p  = static_cast<const bf16*>(w1.data);
    const auto* w2_p  = static_cast<const bf16*>(w2.data);
    const auto* cp_p  = static_cast<const float*>(confidence_proj.data);
    const auto* fr_p  = static_cast<const std::int32_t*>(frontiers.data);
    auto* dr_p        = static_cast<std::int32_t*>(drafts.data);
    auto* ci_p        = static_cast<std::int32_t*>(candidate_ids.data);
    auto* pq_p        = static_cast<float*>(proposal_q.data);
    auto* cf_p        = static_cast<float*>(confidence.data);

    for (int s = 0; s < steps; ++s) {
        if (batch == 1) {
            launch_partial<1>(bl_p, h_p, w1_p, w2_p, cp_p, prev_tokens_buf, vocab, token_domain, h,
                              rank, batch, steps, s, partial_val, partial_id, cf_p, stream);
        } else if (batch <= 2) {
            launch_partial<2>(bl_p, h_p, w1_p, w2_p, cp_p, prev_tokens_buf, vocab, token_domain, h,
                              rank, batch, steps, s, partial_val, partial_id, cf_p, stream);
        } else if (batch <= 4) {
            launch_partial<4>(bl_p, h_p, w1_p, w2_p, cp_p, prev_tokens_buf, vocab, token_domain, h,
                              rank, batch, steps, s, partial_val, partial_id, cf_p, stream);
        } else if (batch <= 6) {
            launch_partial<6>(bl_p, h_p, w1_p, w2_p, cp_p, prev_tokens_buf, vocab, token_domain, h,
                              rank, batch, steps, s, partial_val, partial_id, cf_p, stream);
        } else {
            launch_partial<8>(bl_p, h_p, w1_p, w2_p, cp_p, prev_tokens_buf, vocab, token_domain, h,
                              rank, batch, steps, s, partial_val, partial_id, cf_p, stream);
        }
        low_rank_transition_merge_sample_kernel<<<batch, 256, 0, stream>>>(
            partial_val, partial_id, configs, fr_p, token_domain, steps, s, prev_tokens_buf, dr_p,
            ci_p, pq_p);
    }
    check_cuda("low_rank_transition_sample");
}

} // namespace infernix::ops
