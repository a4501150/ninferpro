#pragma once

// Implements: include/infernix/ops/sampling.h
// Match: contiguous FP32 or BF16 logits, physical stride >= token domain, and at most
// sixteen columns on the multi-block route.
// Algorithm assumptions: <= kSamplerMaxTiles threshold-filtered warp-bitonic top-20 tiles feed
// one finalize CTA per column through caller-owned workspace; unsupported finite geometries
// use the semantically identical single-block fallback.

#include "ops/kernel/sampling_device.cuh"

namespace infernix::ops {

template <class Logit>
__launch_bounds__(kSamplerBlock) __global__
    void sample_row_kernel(const Logit* logits, std::int32_t* out,
                           const SamplingConfig* configs, const std::int32_t* logical_positions,
                           std::int32_t purpose, std::int32_t token_domain,
                           std::int32_t physical_rows) {
    const int row            = static_cast<int>(blockIdx.x);
    const std::int64_t base  = static_cast<std::int64_t>(row) * physical_rows;
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = configs[row];

    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];

    // With penalties disabled this remains the exact raw-logit argmax route.
    if (!(cfg.temperature > 0.0f)) {
        float bv             = -CUDART_INF_F;
        int bi               = INT_MAX;
        const bool penalties = sampling_adjusts(cfg);
        if (!penalties && cfg.mask.words == nullptr) {
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float x = sampling_logit(logits[base + v]);
                if (sampling_better(x, v, bv, bi)) {
                    bv = x;
                    bi = v;
                }
            }
        } else {
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float x = sampling_adjusted_logit(sampling_logit(logits[base + v]), v, cfg);
                if (sampling_better(x, v, bv, bi)) {
                    bv = x;
                    bi = v;
                }
            }
        }
        red_val[tid] = bv;
        red_idx[tid] = bi;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s &&
                sampling_better(red_val[tid + s], red_idx[tid + s], red_val[tid], red_idx[tid])) {
                red_val[tid] = red_val[tid + s];
                red_idx[tid] = red_idx[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int picked = isfinite(red_val[0]) ? red_idx[0] : sampling_report_nonfinite(cfg);
            out[row] = picked;
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
        }
        return;
    }

    // No-op when the multi-block path owns this shape (see sample_batch_launch).
    if (sampler_multiblock_ok(token_domain, static_cast<int>(gridDim.x))) { return; }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ float merge_val[kSamplerBlock * kSamplerFastCandidates];
    __shared__ int merge_idx[kSamplerBlock * kSamplerFastCandidates];

    if (token_domain <= kSamplerTileItems) {
        sampling_build_truncated_small(logits, base, token_domain, cfg, red_val, red_idx, cand_val,
                                       cand_idx, prob, &n_support);
    } else {
        sampling_build_truncated_block_fast(logits, base, token_domain, cfg, merge_val, merge_idx,
                                            cand_val, cand_idx, prob, &n_support);
    }

    if (tid != 0) { return; }
    const int support = n_support;
    const float u     = sampling_uniform(cfg.seed, logical_positions[row], purpose, 0u);
    float acc         = 0.0f;
    int picked        = cand_idx[support - 1];
    for (int j = 0; j < support; ++j) {
        acc += prob[j]; // prob is normalized: goal == u
        if (u < acc) {
            picked = cand_idx[j];
            break;
        }
    }
    out[row] = picked;
    if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
}

template <class Logit>
__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_kernel(const Logit* logits, const SamplingConfig* cfg_ptr,
                                      std::int32_t token_domain, std::int32_t physical_rows,
                                      std::int32_t num_tiles, SamplingWorkspace workspace) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tile           = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = cfg_ptr[col];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base  = static_cast<std::int64_t>(col) * physical_rows;
    sampling_tile_topk_scan(logits, base, token_domain, num_tiles, tile, cfg, cap, greedy, nullptr,
                            0, workspace, col);
}

__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t purpose, std::int32_t token_domain, std::int32_t num_tiles,
    SamplingWorkspace workspace) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = static_cast<int>(threadIdx.x);
    const SamplingConfig cfg = cfg_ptr[col];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;

    sampling_merge_partial_tiles(workspace, col, num_tiles, cap, greedy, cand_val, cand_idx);

    if (greedy) {
        if (tid == 0) {
            const int picked =
                isfinite(cand_val[0]) ? cand_idx[0] : sampling_report_nonfinite(cfg);
            out[col] = picked;
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
        }
        return;
    }

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (tid == 0) {
        const int support = n_support;
        const float u     = sampling_uniform(cfg.seed, logical_positions[col], purpose, 0u);
        float acc         = 0.0f;
        int picked        = cand_idx[support - 1];
        for (int j = 0; j < support; ++j) {
            acc += prob[j];
            if (u < acc) {
                picked = cand_idx[j];
                break;
            }
        }
        out[col] = picked;
        if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
    }
}

} // namespace infernix::ops
