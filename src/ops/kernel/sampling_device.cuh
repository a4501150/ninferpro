#pragma once

// Shared implementation primitives for include/infernix/ops/sampling.h and
// include/infernix/ops/speculative_round.h. The ordering key is exact for finite BF16
// logits (including numeric-zero ties); candidate storage is bounded by the
// semantic top-20 cap and all global staging is supplied by the caller.

#include "ops/common/math.h"
#include "ops/common/sampling_workspace.h"
#include "ops/common/score_id_order.cuh"
#include "infernix/ops/sampling.h"

#include <cuda_bf16.h>
#include <climits>
#include <cstdint>
#include <math_constants.h>

namespace infernix::ops {

// Exact descending 32-lane bitonic warp sort and threshold-filtered top-20 merge.
// Kept intra-TU __noinline__ so multiple merge sites share one compact bitonic network in I-cache.
static __device__ __noinline__ unsigned long long sampling_warp_sort32_desc(unsigned long long v,
                                                                            int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool lo_lane         = ((lane & stride) == 0);
            const bool take_max        = (lo_lane != asc);
            v                          = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ unsigned long long
sampling_warp_merge_top20_from32(unsigned long long top20, unsigned long long in_key,
                                 unsigned int mask, int lane) {
    const int n_pass = __popc(mask);
    if (n_pass <= 12) {
        const int r = lane - 20;
        const unsigned int s_lane =
            (r >= 0 && r < n_pass) ? __fns(mask, 0u, r + 1) : 0u;
        const unsigned long long s = __shfl_sync(0xffffffffu, in_key, static_cast<int>(s_lane));
        return sampling_warp_sort32_desc((lane < 20) ? top20 : ((r < n_pass) ? s : 0ull), lane);
    }
    if (mask & 0x00000FFFu) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20) ? (lane - 20) : 0);
        top20 = sampling_warp_sort32_desc((lane < 20) ? top20 : s, lane);
    }
    if (mask & 0x00FFF000u) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20) ? (lane - 8) : 0);
        top20 = sampling_warp_sort32_desc((lane < 20) ? top20 : s, lane);
    }
    if (mask & 0xFF000000u) {
        const unsigned long long s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20 && lane < 28) ? (lane + 4) : 0);
        top20 = sampling_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? s : 0ull), lane);
    }
    return top20;
}

__device__ __forceinline__ unsigned long long
sampling_warp_merge_top20(unsigned long long top20, unsigned long long cand20, int cap, int lane) {
    const unsigned long long thresh   = __shfl_sync(0xffffffffu, top20, cap - 1);
    const unsigned long long cand_max = __shfl_sync(0xffffffffu, cand20, 0);
    if (cand_max <= thresh) { return top20; }
    const unsigned long long lo12 =
        __shfl_sync(0xffffffffu, cand20, (lane >= 20) ? (lane - 20) : 0);
    top20 =
        sampling_warp_sort32_desc((lane < 20) ? top20 : ((lane - 20 < cap) ? lo12 : 0ull), lane);
    if (cap > 12) {
        const unsigned long long new_thresh = __shfl_sync(0xffffffffu, top20, cap - 1);
        const unsigned long long c12        = __shfl_sync(0xffffffffu, cand20, 12);
        if (c12 > new_thresh) {
            const unsigned long long hi8 =
                __shfl_sync(0xffffffffu, cand20, (lane >= 20 && lane < 28) ? (lane - 8) : 0);
            top20 = sampling_warp_sort32_desc(
                (lane < 20) ? top20 : ((lane < 28 && lane - 8 < cap) ? hi8 : 0ull), lane);
        }
    }
    return top20;
}

__device__ inline unsigned long long sampling_block_max_key(unsigned long long key,
                                                            unsigned long long* warp_keys) {
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_down_sync(kMask, key, offset);
        if (other > key) { key = other; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { warp_keys[warp] = key; }
    __syncthreads();
    key = (warp == 0 && lane < (blockDim.x >> 5)) ? warp_keys[lane] : 0ull;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other = __shfl_down_sync(kMask, key, offset);
            if (other > key) { key = other; }
        }
    }
    return key;
}

__device__ __forceinline__ unsigned long long sampling_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Uniform float in [0,1) from (seed, position, purpose, sub). Pure function of
// its inputs so it is safe under CUDA-graph replay (no mutable RNG state).
__device__ __forceinline__ float sampling_uniform(unsigned long long seed, int position,
                                                  int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key                    = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40); // 24 bits
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

// Candidate ordering: higher value wins, ties broken by lower vocab index.
__device__ __forceinline__ bool sampling_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

// True when (v,i) ranks strictly below pivot (pv,pi) in the ordering above.
__device__ __forceinline__ bool sampling_worse_than(float v, int i, float pv, int pi) {
    return pv > v || (pv == v && pi < i);
}

__device__ __forceinline__ unsigned long long sampling_sort_key(float v, int idx) {
    return score_id_order_key(v, idx);
}

__device__ __forceinline__ float sampling_key_float(unsigned long long key) {
    return score_from_order_key(key);
}

__device__ __forceinline__ int sampling_key_index(unsigned long long key) {
    return id_from_order_key(key);
}

__device__ __forceinline__ int sampling_candidate_cap(const SamplingConfig& cfg,
                                                      std::int32_t vocab) {
    // top_k is clamped to the pipeline cap: top_k <= 0 (no explicit limit) or a
    // top_k larger than the cap both select the full kSamplerCandidateCap set.
    int cap = kSamplerCandidateCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) { cap = cfg.top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap;
}

__device__ __forceinline__ int sampling_partial_offset(const SamplingWorkspace& workspace, int col,
                                                       int partial, int j) {
    return ((col * workspace.partial_stride + partial) * kSamplerCandidateCap) + j;
}

__device__ __forceinline__ int sampling_dist_offset(int col, int j) {
    return col * kSamplerCandidateCap + j;
}

// Whether a row's logits take sampling_adjusted_logit's penalties or its open-reasoning exclusion (the
// grammar mask is tested separately by each caller).
__device__ __forceinline__ bool sampling_adjusts(const SamplingConfig& c) {
    return c.presence_penalty != 0.0f || c.frequency_penalty != 0.0f || c.reasoning_close >= 0;
}

// Applies presence/frequency penalties to a raw logit. `overlay`/`overlay_len`
// carry a round-local count overlay: tokens already committed earlier in the
// current speculative round but not yet flushed to the global `token_counts`. For speculative
// verify column `col` the overlay is exactly drafts[0..col-1] (statically known,
// since column `col` is only consumed when every earlier draft was accepted), so
// the penalty at each column sees the same prefix a per-token sampler would.
// Non-speculative callers pass no overlay. The scan is bounded by k and
// only runs when penalties are active, so it is free on the no-penalty path.
// An end-of-turn token of a row in open reasoning is excluded until the overlay holds the close token
// (SamplingConfig::reasoning_close).
__device__ __forceinline__ float sampling_adjusted_logit(float raw, int v, const SamplingConfig& c,
                                                         const std::int32_t* overlay = nullptr,
                                                         int overlay_len             = 0) {
    if (c.mask.words && !(c.mask.words[overlay_len * c.mask.stride + v / 32] & (1u << (v % 32)))) {
        return -CUDART_INF_F;
    }
    if (c.reasoning_close >= 0 && (v == c.reasoning_ends[0] || v == c.reasoning_ends[1])) {
        bool closed = false;
        for (int j = 0; j < overlay_len; ++j) { closed = closed || overlay[j] == c.reasoning_close; }
        if (!closed) { return -CUDART_INF_F; }
    }
    float x = raw;
    if (c.presence_penalty == 0.0f && c.frequency_penalty == 0.0f) { return x; }
    int cnt = c.token_counts != nullptr ? c.token_counts[v] : 0;
    for (int j = 0; j < overlay_len; ++j) {
        if (overlay[j] == v) { ++cnt; }
    }
    if (cnt > 0) { x -= c.presence_penalty; }
    if (c.frequency_penalty != 0.0f) { x -= c.frequency_penalty * static_cast<float>(cnt); }
    return x;
}

__device__ __forceinline__ void sampling_insert_candidate(float* vals, int* idxs, int cap, float v,
                                                          int idx) {
    if (cap <= 0 || !sampling_better(v, idx, vals[cap - 1], idxs[cap - 1])) { return; }
    int pos = cap - 1;
    while (pos > 0 && sampling_better(v, idx, vals[pos - 1], idxs[pos - 1])) {
        vals[pos] = vals[pos - 1];
        idxs[pos] = idxs[pos - 1];
        --pos;
    }
    vals[pos] = v;
    idxs[pos] = idx;
}

__device__ inline void sampling_sort_tile_desc(float* vals, int* idxs) {
    const int tid = threadIdx.x;
    for (int size = 2; size <= kSamplerTileItems; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int other = tid ^ stride;
            __syncthreads();
            if (other > tid) {
                const float ov        = vals[other];
                const int oi          = idxs[other];
                const bool descending = ((tid & size) == 0);
                const bool swap       = descending ? sampling_better(ov, oi, vals[tid], idxs[tid])
                                                   : sampling_better(vals[tid], idxs[tid], ov, oi);
                if (swap) {
                    const float tv = vals[tid];
                    const int ti   = idxs[tid];
                    vals[tid]      = ov;
                    idxs[tid]      = oi;
                    vals[other]    = tv;
                    idxs[other]    = ti;
                }
            }
            __syncthreads();
        }
    }
}

// A logit as FP32 (exact for both storage types; FP32 logits are the lossless route's).
__device__ __forceinline__ float sampling_logit(__nv_bfloat16 value) { return __bfloat162float(value); }
__device__ __forceinline__ float sampling_logit(float value) { return value; }

// A row without a finite selection (sampling.h): the model's execution failed (the caller provides
// nonempty masks). It is reported through cfg.nonfinite for the caller to fail the request, and
// token 0, an id every consumer of the round can index, takes the selection's place.
__device__ __forceinline__ int sampling_report_nonfinite(const SamplingConfig& cfg) {
    if (cfg.nonfinite != nullptr) { *cfg.nonfinite = 1; }
    return 0;
}

__device__ inline void sampling_normalize_support(const SamplingConfig& cfg, float* cand_val,
                                                  int* cand_idx, float* prob, int* n_support,
                                                  int n) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        while (n > 0 && !isfinite(cand_val[n - 1])) { --n; }
        if (n == 0 || !isfinite(cand_val[0])) {
            // No finite support: a one-token support at token 0 keeps every pick in range.
            cand_idx[0] = sampling_report_nonfinite(cfg);
            prob[0]     = 1.0f;
            *n_support  = 1;
        } else {
            const float inv_temp = 1.0f / cfg.temperature;
            const float m        = cand_val[0] * inv_temp;
            float sum            = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float e = __expf(cand_val[j] * inv_temp - m);
                prob[j]       = e;
                sum += e;
            }
            const float e0           = prob[0];
            const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * e0 : -1.0f;
            const bool top_p_active  = (cfg.top_p < 1.0f);
            const float top_p_target = cfg.top_p * sum;
            float cum                = 0.0f;
            int support              = 0;
            for (int j = 0; j < n; ++j) {
                if (min_p_thresh >= 0.0f && prob[j] < min_p_thresh) { break; }
                cum += prob[j];
                support = j + 1;
                if (top_p_active && cum >= top_p_target) { break; }
            }
            if (support < 1) { support = 1; }
            float ssum = 0.0f;
            for (int j = 0; j < support; ++j) { ssum += prob[j]; }
            const float inv = 1.0f / ssum;
            for (int j = 0; j < support; ++j) { prob[j] *= inv; }
            *n_support = support;
        }
    }
    __syncthreads();
}

// All threads of the block must call. Small-column exact truncated support
// builder used by unit tests and any <=256-token column. It sorts one shared
// tile and then applies the same top-p/min-p renormalization as the large path.
template <class Logit>
__device__ inline void
sampling_build_truncated_small(const Logit* logits, std::int64_t base, std::int32_t vocab,
                               const SamplingConfig& cfg, float* tile_val, int* tile_idx,
                               float* cand_val, int* cand_idx, float* prob, int* n_support,
                               const std::int32_t* overlay = nullptr, int overlay_len = 0) {
    const int tid = threadIdx.x;
    const int cap = sampling_candidate_cap(cfg, vocab);
    if (tid < kSamplerTileItems) {
        if (tid < vocab) {
            const float x = sampling_adjusted_logit(sampling_logit(logits[base + tid]), tid, cfg,
                                                    overlay, overlay_len);
            tile_val[tid] = x;
            tile_idx[tid] = tid;
        } else {
            tile_val[tid] = -CUDART_INF_F;
            tile_idx[tid] = INT_MAX;
        }
    }
    __syncthreads();
    sampling_sort_tile_desc(tile_val, tile_idx);
    if (tid < cap) {
        cand_val[tid] = tile_val[tid];
        cand_idx[tid] = tile_idx[tid];
    }
    __syncthreads();
    sampling_normalize_support(cfg, cand_val, cand_idx, prob, n_support, cap);
}

// Single-block fallback for large columns when the finite multi-block workspace
// route cannot represent the launch. It still reads each vocab entry once and
// keeps a bounded per-thread top-20, so it avoids a top_k*vocab global reread.
template <class Logit>
__device__ inline void sampling_build_truncated_block_fast(
    const Logit* logits, std::int64_t base, std::int32_t vocab, const SamplingConfig& cfg,
    float* merge_val, int* merge_idx, float* cand_val, int* cand_idx, float* prob, int* n_support,
    const std::int32_t* overlay = nullptr, int overlay_len = 0) {
    const int tid = threadIdx.x;
    const int cap = sampling_candidate_cap(cfg, vocab); // always <= kSamplerFastCandidates

    float local_val[kSamplerFastCandidates];
    int local_idx[kSamplerFastCandidates];
#pragma unroll
    for (int j = 0; j < kSamplerFastCandidates; ++j) {
        local_val[j] = -CUDART_INF_F;
        local_idx[j] = INT_MAX;
    }

    const int fast_cap = cap;
    for (int v = tid; v < vocab; v += blockDim.x) {
        const float x = sampling_adjusted_logit(sampling_logit(logits[base + v]), v, cfg, overlay,
                                                overlay_len);
        sampling_insert_candidate(local_val, local_idx, fast_cap, x, v);
    }

    for (int j = 0; j < kSamplerFastCandidates; ++j) {
        const int off  = tid * kSamplerFastCandidates + j;
        merge_val[off] = local_val[j];
        merge_idx[off] = local_idx[j];
    }
    __syncthreads();

    if (tid == 0) {
        for (int j = 0; j < cap; ++j) {
            cand_val[j] = -CUDART_INF_F;
            cand_idx[j] = INT_MAX;
        }
        const int merge_n = blockDim.x * kSamplerFastCandidates;
        for (int p = 0; p < merge_n; ++p) {
            const int idx = merge_idx[p];
            if (idx == INT_MAX) { continue; }
            sampling_insert_candidate(cand_val, cand_idx, fast_cap, merge_val[p], idx);
        }
    }
    __syncthreads();
    sampling_normalize_support(cfg, cand_val, cand_idx, prob, n_support, fast_cap);
}

// Per-warp running top-`cap` accumulator with a 12-lane deferred sort buffer in lanes [20, 32).
// Every element in lanes [0, cap) came from strictly earlier chunks, so for non-negative
// adjustments any subsequent raw logit <= thresh_val cannot enter top-`cap` even on tie-break.
struct SamplingWarpTopK {
    unsigned long long top20  = 0ull;
    unsigned long long thresh = 0ull;
    float thresh_val          = 0.0f;
    __nv_bfloat162 thresh_bf162{};
    bool initialized          = false;
    bool thresh_finite        = false;
    int pending               = 0;
    int cap                   = kSamplerCandidateCap;
    int lane                  = 0;

    __device__ __forceinline__ void init(int c, int l) {
        thresh_val = -CUDART_INF_F;
        cap        = c;
        lane       = l;
    }

    __device__ __forceinline__ void refresh_thresh() {
        thresh        = __shfl_sync(0xffffffffu, top20, cap - 1);
        thresh_val    = (thresh != 0ull) ? sampling_key_float(thresh) : -CUDART_INF_F;
        thresh_finite = (thresh != 0ull) && isfinite(thresh_val);
        if (thresh_finite) {
            thresh_bf162 = __bfloat162bfloat162(__float2bfloat16_rd(thresh_val));
        }
    }

    __device__ __forceinline__ void flush() {
        if (pending > 0) {
            top20   = sampling_warp_sort32_desc((lane < 20 + pending) ? top20 : 0ull, lane);
            pending = 0;
            refresh_thresh();
        }
    }

    __device__ __forceinline__ void push32(unsigned long long in_key) {
        if (!initialized) {
            top20       = sampling_warp_sort32_desc(in_key, lane);
            initialized = true;
            refresh_thresh();
            return;
        }
        unsigned int mask = __ballot_sync(0xffffffffu, in_key > thresh);
        if (mask == 0u) { return; }
        int n_pass = __popc(mask);
        if (pending + n_pass <= 12) {
            const int r = lane - (20 + pending);
            const unsigned int src =
                (r >= 0 && r < n_pass) ? __fns(mask, 0u, r + 1) : 0u;
            const unsigned long long s = __shfl_sync(0xffffffffu, in_key, static_cast<int>(src));
            if (r >= 0 && r < n_pass) { top20 = s; }
            pending += n_pass;
            if (pending == 12) { flush(); }
            return;
        }
        if (pending > 0) {
            flush();
            mask = __ballot_sync(0xffffffffu, in_key > thresh);
            if (mask == 0u) { return; }
            n_pass = __popc(mask);
            if (n_pass <= 12) {
                const int r = lane - 20;
                const unsigned int src =
                    (r >= 0 && r < n_pass) ? __fns(mask, 0u, r + 1) : 0u;
                const unsigned long long s =
                    __shfl_sync(0xffffffffu, in_key, static_cast<int>(src));
                if (r >= 0 && r < n_pass) { top20 = s; }
                pending = n_pass;
                if (pending == 12) { flush(); }
                return;
            }
        }
        top20 = sampling_warp_merge_top20_from32(top20, in_key, mask, lane);
        refresh_thresh();
    }
};

// 3-step parallel tree merge of 8 warps' sorted top-`cap` lists into smem[0][0..cap-1].
// Returns warp 0's final merged lane key; other warps' return values are unused.
template <int NumWarps>
__device__ __forceinline__ unsigned long long
sampling_block_merge_warps(unsigned long long my_top20, int cap, int warp, int lane,
                           unsigned long long (&smem)[NumWarps][kSamplerCandidateCap]) {
    static_assert(NumWarps == 8);
    if (lane < kSamplerCandidateCap) { smem[warp][lane] = (lane < cap) ? my_top20 : 0ull; }
    __syncthreads();
#pragma unroll 1
    for (int stride = NumWarps / 2; stride > 0; stride >>= 1) {
        if (warp < stride) {
            const unsigned long long cand = (lane < cap) ? smem[warp + stride][lane] : 0ull;
            my_top20                      = sampling_warp_merge_top20(my_top20, cand, cap, lane);
            if (lane < kSamplerCandidateCap) { smem[warp][lane] = (lane < cap) ? my_top20 : 0ull; }
        }
        __syncthreads();
    }
    return my_top20;
}

__device__ __forceinline__ float sampling_extract_bf16_u4(const uint4& raw4, int e) {
    const std::uint32_t w = (e < 4) ? ((e < 2) ? raw4.x : raw4.y) : ((e < 6) ? raw4.z : raw4.w);
    const std::uint16_t h = static_cast<std::uint16_t>((e & 1) ? (w >> 16) : (w & 0xffffu));
    return __bfloat162float(__ushort_as_bfloat16(h));
}

__device__ __forceinline__ float sampling_extract_f32_f4(const float4& raw4, int e) {
    return (e < 2) ? ((e == 0) ? raw4.x : raw4.y) : ((e == 2) ? raw4.z : raw4.w);
}

// Scans one vocab tile [t_begin, t_end) and stores its top-`cap` keys into
// workspace.partial_keys[col, tile, 0..cap-1] (or [0] when greedy).
template <class Logit>
__device__ inline void
sampling_tile_topk_scan(const Logit* logits, std::int64_t base, std::int32_t token_domain,
                        std::int32_t num_tiles, std::int32_t tile, const SamplingConfig& cfg,
                        int cap, bool greedy, const std::int32_t* overlay, int overlay_len,
                        SamplingWorkspace workspace, int col) {
    const int tile_len = div_up(div_up(token_domain, num_tiles), 256) * 256;
    const int t_begin  = tile * tile_len;
    // Rounding tile_len up to 256 can leave trailing empty tiles; exit before signed tail masking.
    if (t_begin >= token_domain) {
        const int tid = static_cast<int>(threadIdx.x);
        if (greedy) {
            if (tid == 0) {
                workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = 0ull;
            }
        } else if (tid < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, tid)] = 0ull;
        }
        return;
    }
    const int t_end          = min(token_domain, t_begin + tile_len);
    const bool adjusts       = sampling_adjusts(cfg);
    const bool needs_adjust  = adjusts || cfg.mask.words != nullptr;
    const bool can_prefilter = !needs_adjust ||
                               (isfinite(cfg.presence_penalty) && isfinite(cfg.frequency_penalty) &&
                                cfg.presence_penalty >= 0.0f && cfg.frequency_penalty >= 0.0f);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        float best_val          = -CUDART_INF_F;
        bool best_finite        = false;
        const int tid           = static_cast<int>(threadIdx.x);
        int scalar_begin        = t_begin;

        if constexpr (std::is_same_v<Logit, __nv_bfloat16>) {
            const bool aligned =
                (reinterpret_cast<std::uintptr_t>(logits + base + t_begin) & 15u) == 0u;
            if (aligned) {
                const int vec_end = t_begin + ((t_end - t_begin) & ~255);
                for (int block = t_begin; block < vec_end; block += kSamplerBlock * 8) {
                    const int v0 = block + tid * 8;
                    if (v0 < vec_end) {
                        const uint4 raw4 =
                            *reinterpret_cast<const uint4*>(logits + base + v0);
                        const std::uint32_t words[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
                        if (can_prefilter && best_finite) {
                            const __nv_bfloat162 b2 =
                                __bfloat162bfloat162(__float2bfloat16_rd(best_val));
                            const unsigned int m0 = __hgtu2_mask(
                                *reinterpret_cast<const __nv_bfloat162*>(&words[0]), b2);
                            const unsigned int m1 = __hgtu2_mask(
                                *reinterpret_cast<const __nv_bfloat162*>(&words[1]), b2);
                            const unsigned int m2 = __hgtu2_mask(
                                *reinterpret_cast<const __nv_bfloat162*>(&words[2]), b2);
                            const unsigned int m3 = __hgtu2_mask(
                                *reinterpret_cast<const __nv_bfloat162*>(&words[3]), b2);
                            if ((m0 | m1 | m2 | m3) == 0u) { continue; }
                        }
                        const auto* bf = reinterpret_cast<const __nv_bfloat16*>(words);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float raw = __bfloat162float(bf[e]);
                            if (can_prefilter && best_finite && raw <= best_val) { continue; }
                            const int v = v0 + e;
                            const float x =
                                needs_adjust
                                    ? sampling_adjusted_logit(raw, v, cfg, overlay, overlay_len)
                                    : raw;
                            const unsigned long long key = sampling_sort_key(x, v);
                            if (key > best) {
                                best        = key;
                                best_val    = x;
                                best_finite = isfinite(x);
                            }
                        }
                    }
                }
                scalar_begin = vec_end;
            }
        }

        for (int v = scalar_begin + tid; v < t_end; v += kSamplerBlock) {
            const float raw = sampling_logit(logits[base + v]);
            if (can_prefilter && best_finite && raw <= best_val) { continue; }
            const float x =
                needs_adjust ? sampling_adjusted_logit(raw, v, cfg, overlay, overlay_len) : raw;
            const unsigned long long key = sampling_sort_key(x, v);
            if (key > best) {
                best        = key;
                best_val    = x;
                best_finite = isfinite(x);
            }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    SamplingWarpTopK state;
    state.init(cap, lane);

    int scalar_begin = t_begin;

    if constexpr (std::is_same_v<Logit, __nv_bfloat16>) {
        const bool aligned =
            (reinterpret_cast<std::uintptr_t>(logits + base + t_begin) & 15u) == 0u;
        if (aligned) {
            const int vec_end = t_begin + ((t_end - t_begin) & ~255);
            for (int block = t_begin + warp * 256; block < vec_end; block += kSamplerBlock * 8) {
                const uint4 raw4 =
                    reinterpret_cast<const uint4*>(logits + base + block)[lane];
                const int v_base = block + lane * 8;
                if (can_prefilter && state.thresh_finite) {
                    const unsigned int m0 = __hgtu2_mask(
                        *reinterpret_cast<const __nv_bfloat162*>(&raw4.x), state.thresh_bf162);
                    const unsigned int m1 = __hgtu2_mask(
                        *reinterpret_cast<const __nv_bfloat162*>(&raw4.y), state.thresh_bf162);
                    const unsigned int m2 = __hgtu2_mask(
                        *reinterpret_cast<const __nv_bfloat162*>(&raw4.z), state.thresh_bf162);
                    const unsigned int m3 = __hgtu2_mask(
                        *reinterpret_cast<const __nv_bfloat162*>(&raw4.w), state.thresh_bf162);
                    if (__ballot_sync(0xffffffffu, (m0 | m1 | m2 | m3) != 0u) == 0u) { continue; }
                    const unsigned int pass8 =
                        ((m0 & 0xffffu) ? 1u : 0u) | ((m0 >> 16) ? 2u : 0u) |
                        ((m1 & 0xffffu) ? 4u : 0u) | ((m1 >> 16) ? 8u : 0u) |
                        ((m2 & 0xffffu) ? 16u : 0u) | ((m2 >> 16) ? 32u : 0u) |
                        ((m3 & 0xffffu) ? 64u : 0u) | ((m3 >> 16) ? 128u : 0u);
#pragma unroll 1
                    for (int e = 0; e < 8; ++e) {
                        const bool me = (pass8 & (1u << e)) != 0u;
                        if (__ballot_sync(0xffffffffu, me) == 0u) { continue; }
                        unsigned long long key = 0ull;
                        if (me) {
                            const int v     = v_base + e;
                            const float raw = sampling_extract_bf16_u4(raw4, e);
                            const float x   = needs_adjust ? sampling_adjusted_logit(
                                                               raw, v, cfg, overlay, overlay_len)
                                                           : raw;
                            key             = sampling_sort_key(x, v);
                        }
                        state.push32(key);
                    }
                } else {
#pragma unroll 1
                    for (int e = 0; e < 8; ++e) {
                        const int v     = v_base + e;
                        const float raw = sampling_extract_bf16_u4(raw4, e);
                        if (can_prefilter && state.thresh_finite) {
                            const bool may_pass = !(raw < state.thresh_val);
                            if (__ballot_sync(0xffffffffu, may_pass) == 0u) { continue; }
                            unsigned long long key = 0ull;
                            if (may_pass) {
                                const float x = needs_adjust
                                                    ? sampling_adjusted_logit(raw, v, cfg, overlay,
                                                                              overlay_len)
                                                    : raw;
                                key           = sampling_sort_key(x, v);
                            }
                            state.push32(key);
                        } else {
                            const float x = needs_adjust ? sampling_adjusted_logit(
                                                               raw, v, cfg, overlay, overlay_len)
                                                         : raw;
                            state.push32(sampling_sort_key(x, v));
                            if (can_prefilter && !state.thresh_finite) { state.flush(); }
                        }
                    }
                }
            }
            scalar_begin = vec_end;
        }
    } else if constexpr (std::is_same_v<Logit, float>) {
        const bool aligned =
            (reinterpret_cast<std::uintptr_t>(logits + base + t_begin) & 15u) == 0u;
        if (aligned) {
            const int vec_end = t_begin + ((t_end - t_begin) & ~127);
            for (int block = t_begin + warp * 128; block < vec_end; block += kSamplerBlock * 4) {
                const float4 raw4 = reinterpret_cast<const float4*>(logits + base + block)[lane];
                const int v_base  = block + lane * 4;
                if (can_prefilter && state.thresh_finite) {
                    const float tv = state.thresh_val;
                    const unsigned int pass4 =
                        (!(raw4.x <= tv) ? 1u : 0u) | (!(raw4.y <= tv) ? 2u : 0u) |
                        (!(raw4.z <= tv) ? 4u : 0u) | (!(raw4.w <= tv) ? 8u : 0u);
                    if (__ballot_sync(0xffffffffu, pass4 != 0u) == 0u) { continue; }
#pragma unroll 1
                    for (int e = 0; e < 4; ++e) {
                        const bool pe = (pass4 & (1u << e)) != 0u;
                        if (__ballot_sync(0xffffffffu, pe) == 0u) { continue; }
                        unsigned long long key = 0ull;
                        if (pe) {
                            const int v     = v_base + e;
                            const float raw = sampling_extract_f32_f4(raw4, e);
                            const float x   = needs_adjust ? sampling_adjusted_logit(
                                                               raw, v, cfg, overlay, overlay_len)
                                                           : raw;
                            key             = sampling_sort_key(x, v);
                        }
                        state.push32(key);
                    }
                } else {
#pragma unroll 1
                    for (int e = 0; e < 4; ++e) {
                        const int v     = v_base + e;
                        const float raw = sampling_extract_f32_f4(raw4, e);
                        if (can_prefilter && state.thresh_finite) {
                            const bool may_pass = !(raw < state.thresh_val);
                            if (__ballot_sync(0xffffffffu, may_pass) == 0u) { continue; }
                            unsigned long long key = 0ull;
                            if (may_pass) {
                                const float x = needs_adjust
                                                    ? sampling_adjusted_logit(raw, v, cfg, overlay,
                                                                              overlay_len)
                                                    : raw;
                                key           = sampling_sort_key(x, v);
                            }
                            state.push32(key);
                        } else {
                            const float x = needs_adjust ? sampling_adjusted_logit(
                                                               raw, v, cfg, overlay, overlay_len)
                                                         : raw;
                            state.push32(sampling_sort_key(x, v));
                            if (can_prefilter && !state.thresh_finite) { state.flush(); }
                        }
                    }
                }
            }
            scalar_begin = vec_end;
        }
    }

    for (int chunk = scalar_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v       = chunk + lane;
        const bool in_rng = v < t_end;
        const float raw   = in_rng ? sampling_logit(logits[base + v]) : -CUDART_INF_F;
        if (can_prefilter && state.thresh_finite) {
            const bool may_pass = in_rng && !(raw <= state.thresh_val);
            if (__ballot_sync(0xffffffffu, may_pass) == 0u) { continue; }
            unsigned long long key = 0ull;
            if (may_pass) {
                const float x = needs_adjust
                                    ? sampling_adjusted_logit(raw, v, cfg, overlay, overlay_len)
                                    : raw;
                key           = sampling_sort_key(x, v);
            }
            state.push32(key);
        } else {
            unsigned long long key = 0ull;
            if (in_rng) {
                const float x = needs_adjust
                                    ? sampling_adjusted_logit(raw, v, cfg, overlay, overlay_len)
                                    : raw;
                key           = sampling_sort_key(x, v);
            }
            state.push32(key);
            if (can_prefilter && !state.thresh_finite) { state.flush(); }
        }
    }

    state.flush();

    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    const unsigned long long merged =
        sampling_block_merge_warps(state.top20, cap, warp, lane, smem);
    if (warp == 0 && lane < cap) {
        workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
    }
}

// Merges all `num_tiles` partial candidate lists for column `col` in one CTA into `cand_val`/`cand_idx`.
__device__ inline void sampling_merge_partial_tiles(SamplingWorkspace workspace, int col,
                                                    int num_tiles, int cap, bool greedy,
                                                    float* cand_val, int* cand_idx) {
    const int tid = static_cast<int>(threadIdx.x);
    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                workspace.partial_keys[sampling_partial_offset(workspace, col, t, 0)];
            if (key > best) { best = key; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            cand_val[0] = sampling_key_float(best);
            cand_idx[0] = sampling_key_index(best);
        }
        __syncthreads();
        return;
    }

    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    unsigned long long top20 = 0ull;
    for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
        const unsigned long long cand =
            (lane < cap) ? workspace.partial_keys[sampling_partial_offset(workspace, col, t, lane)]
                         : 0ull;
        top20 = (t == warp) ? cand : sampling_warp_merge_top20(top20, cand, cap, lane);
    }

    __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
    const unsigned long long merged = sampling_block_merge_warps(top20, cap, warp, lane, smem);
    if (warp == 0 && lane < cap) {
        cand_val[lane] = sampling_key_float(merged);
        cand_idx[lane] = sampling_key_index(merged);
    }
    __syncthreads();
}

// thread-0 helper: inverse-CDF pick over a normalized `prob[0..n-1]` support,
// optionally excluding `exclude` (a rejected draft token) and renormalizing over
// the remainder. `u` is a uniform in [0,1). Returns the chosen vocab id.
__device__ __forceinline__ int sampling_pick_from_support(const int* cand_idx, const float* prob,
                                                          int n, int exclude, float u) {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        mass += prob[j];
    }
    if (mass <= 0.0f) {
        // Degenerate: support is only the excluded token. Return it (caller only
        // reaches this when accept probability was ~1, i.e. it will not happen).
        return cand_idx[0];
    }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = -1;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        acc += prob[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

} // namespace infernix::ops
