#pragma once

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/softmax_attention/dense/causal_cache/fast_prompt_plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/fast_tiled_plan.h"
#include "ops/softmax_attention/dense/causal_cache/vq2/plan.h"
#include "ops/softmax_attention/dense/causal_cache/vq2/prompt.cuh"

#include <stdexcept>

namespace infernix::ops::detail {

template <class G, KVCacheVqKeyCodec Codec>
void vq_kv_prompt_routes(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                         const KVCacheVqStaging* staging, std::size_t split_budget, bool pv8,
                         WorkspaceArena& workspace, cudaStream_t stream) {
    validate_vq_causal_operands<G>(p, cache);
    if (p.batch != 1)
        throw std::invalid_argument("VQ prompt attention requires a complete single query row");
    const FastPromptPlan plan =
        int8_fast_prompt_plan(G::QHeads, p.width, p.visible_capacity, split_budget);
    auto scope                = workspace.scope();
    FastPromptPartials partials{};
    if (plan.splits > 1)
        partials = allocate_fast_prompt_partials(workspace, G::QHeads, p.width, plan.splits);
    const VqPromptStaging stage_source =
        staging ? VqPromptStaging{staging->k_codes, staging->v_codes, staging->k_scales,
                                  staging->v_scales}
                : VqPromptStaging{nullptr, nullptr, nullptr, nullptr};
    const auto launch_prompt = [&]<int Warps, bool Split, bool Pv8, int Bc, class Metadata>(
                                   Metadata metadata) {
        using Shape           = VqPromptShape<Codec, Warps, Bc>;
        constexpr auto kernel = vq_prompt_kernel<G, Metadata, Codec, Warps, Split, Pv8, Bc>;
        static const auto status = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Shape::SmemBytes);
        CUDA_CHECK(status);
        const dim3 grid(G::QHeads, div_up(p.width, Shape::Br), plan.splits);
        kernel<<<grid, Shape::Threads, Shape::SmemBytes, stream>>>(
            p.q, cache, metadata, stage_source, p.positions, p.scale, p.out, p.width,
            static_cast<float*>(partials.rows.data), static_cast<float2*>(partials.stats.data));
        CUDA_CHECK(cudaGetLastError());
    };
    const auto invoke = [&]<class Metadata>(Metadata metadata, const std::int32_t* valid) {
        // 64-key tiles once the call sees kVqPromptWideTileKeys keys (mostly code tiles, whose load
        // the prefetch hides); 32-key tiles with double-buffered INT8 tiles for shorter calls,
        // whose tiles are mostly exact rows loaded before use.
        const bool wide_tiles = p.visible_capacity >= kVqPromptWideTileKeys;
        const auto launch     = [&]<int Warps, bool Split>() {
            if (pv8) {
                if (wide_tiles)
                    launch_prompt.template operator()<Warps, Split, true, kVqPromptWideBc, Metadata>(
                        metadata);
                else
                    launch_prompt.template operator()<Warps, Split, true, kVqPromptBc, Metadata>(
                        metadata);
                return;
            }
            if (wide_tiles)
                launch_prompt.template operator()<Warps, Split, false, kVqPromptWideBc, Metadata>(
                    metadata);
            else
                launch_prompt.template operator()<Warps, Split, false, kVqPromptBc, Metadata>(
                    metadata);
        };
        if (plan.splits == 1) {
            if (plan.warps == 4)
                launch.template operator()<4, false>();
            else
                launch.template operator()<8, false>();
            return;
        }
        launch.template operator()<8, true>();
        constexpr float Log2E = 1.4426950408889634074f;
        causal_attention_prompt_fast_merge_kernel<G>
            <<<dim3(p.width, G::QHeads), kCausalPromptHeadDim, 0, stream>>>(
                static_cast<const float*>(partials.rows.data),
                static_cast<const float2*>(partials.stats.data), valid, p.width, plan.splits,
                p.scale * Log2E, p.out);
        CUDA_CHECK(cudaGetLastError());
    };
    if (!cache.table_rows)
        invoke(PagedKVDirectMetadata{cache.tables}, nullptr);
    else if (cache.valid_columns)
        invoke(PagedKVBatchMetadata<true>{cache.tables, cache.valid_columns, cache.table_rows,
                                          cache.table_stride},
               cache.valid_columns);
    else
        invoke(PagedKVBatchMetadata<false>{cache.tables, nullptr, cache.table_rows,
                                           cache.table_stride},
               nullptr);
}

template <KVCacheVqKeyCodec Codec>
void launch_vq_kv_prompt(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                         const KVCacheVqStaging* staging, std::size_t split_budget, bool pv8,
                         WorkspaceArena& workspace, cudaStream_t stream) {
    if (p.query_heads == 24)
        vq_kv_prompt_routes<CausalD256H24Kv4, Codec>(p, cache, staging, split_budget, pv8,
                                                     workspace, stream);
    else
        vq_kv_prompt_routes<CausalD256H16Kv2, Codec>(p, cache, staging, split_budget, pv8,
                                                     workspace, stream);
}

} // namespace infernix::ops::detail
