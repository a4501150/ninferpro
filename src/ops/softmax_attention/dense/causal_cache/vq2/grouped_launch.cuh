#pragma once

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.h"
#include "ops/softmax_attention/common/causal_merge.cuh"
#include "ops/softmax_attention/dense/causal_cache/int8/schedule.cuh"
#include "ops/softmax_attention/dense/causal_cache/vq2/grouped.cuh"
#include "ops/softmax_attention/dense/causal_cache/vq2/plan.h"

#include <stdexcept>

namespace infernix::ops::detail {

// The natural merge of the grouped kernels applies the inverse rotation over whole rows.
using VqMergeSchedule = Int8KvMergeSchedule<256>;

// Keys per tile of the grouped kernel. A 64-key tile halves the number of tiles and their barriers,
// worth 7-11 % on vq2 where a block already has the SM to itself, and worth it nowhere else: an
// eight-column block loses its second CTA per SM to the extra shared memory, and single-token
// decode would lose it too (the measured variant costs are in RESEARCH_NOTES.md, "VQ2
// grouped-kernel key tiles"). So 64 keys need Tokens > 8, and must
// fit one block: k4v2's 130-byte K rows never do at that width, so it keeps 32 everywhere.
template <class Geometry, int Tokens, KVCacheVqKeyCodec Codec>
inline constexpr int kVqGroupedKeyRows =
    Tokens > 8 && vq_kv_grouped_smem_bytes<Codec, 64, Tokens, Geometry::GroupSize>() <=
                      kVqGroupedSmemLimit
        ? 64
        : 32;

template <class G, KVCacheVqKeyCodec Codec, int Tokens, bool MultiBatch, bool Masked, bool Parallel>
void vq_kv_grouped_dispatch(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                            CausalKvPartition partition, int window_splits,
                            CausalPartialView partial, cudaStream_t stream) {
    using Shape            = VqKvGroupedShape<Codec, kVqGroupedKeyRows<G, Tokens, Codec>>;
    constexpr int kThreads = kVqGroupedWarps<Tokens> * 32;
    validate_vq_causal_operands<G>(p, cache);
    if ((!Parallel && p.width != Tokens) || MultiBatch != (p.batch > 1) ||
        Masked != (cache.valid_columns != nullptr) || partition.capacity < 1 ||
        partition.target > CausalKvPartition::kMaxSplits || partition.target < 1 ||
        partition.key_shift < 6 || partition.key_shift > 12 ||
        partition.capacity != partition.bound(p.visible_capacity) || !partial.acc ||
        !partial.maximum || !partial.sum)
        throw std::invalid_argument("VQ grouped attention: invalid schedule/partials");
    if (window_splits < 1 || window_splits > kVqMaxWindowSplits ||
        window_splits + partition.capacity > CausalKvPartition::kMaxSplits)
        throw std::invalid_argument("VQ grouped attention: invalid split count");
    // Verification trees arrive only on masked rows of three or more columns.
    constexpr bool TreeCapable = Masked && Tokens >= 3;
    if (!TreeCapable && cache.tree_masks)
        throw std::invalid_argument("VQ grouped attention: this route has no tree");
    const auto launch = [&]<bool Tree>() {
        constexpr auto kernel =
            vq_kv_grouped_kernel<G, Tokens, MultiBatch, Masked, Codec,
                                 kVqGroupedKeyRows<G, Tokens, Codec>, Parallel, Tree>;
        static const auto status = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Shape::kArenaBytes);
        CUDA_CHECK(status);
        const dim3 grid(G::KVHeads * (Parallel ? div_up(p.width, Tokens) : 1),
                        window_splits + partition.capacity, p.batch);
        CUDA_CHECK(pdl::launch_consumer({grid, dim3(kThreads), Shape::kArenaBytes, stream}, kernel,
                                        p.q, p.positions, cache, p.width, p.visible_capacity,
                                        partition, window_splits, p.scale, partial.acc,
                                        partial.maximum, partial.sum));
    };
    if constexpr (TreeCapable) {
        if (cache.tree_masks) {
            launch.template operator()<true>();
        } else {
            launch.template operator()<false>();
        }
    } else {
        launch.template operator()<false>();
    }
    launch_causal_natural_merge<G, VqMergeSchedule, MultiBatch, Masked, true>(
        p, cache.valid_columns, vq_merge_partition(window_splits + partition.capacity), partial,
        stream);
}

template <class G, KVCacheVqKeyCodec Codec>
void vq_kv_grouped_routes(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                          const VqKvCausalPlan& vq, CausalPartialView partial,
                          cudaStream_t stream) {
    const CausalKvPartition partition = vq.plan.partition;
    const int window_splits           = vq.window_splits;
    const auto batch = [&]<int Tokens, bool Parallel>() {
        const bool masked = cache.valid_columns != nullptr;
        if (p.batch == 1) {
            if (masked)
                vq_kv_grouped_dispatch<G, Codec, Tokens, false, true, Parallel>(
                    p, cache, partition, window_splits, partial, stream);
            else
                vq_kv_grouped_dispatch<G, Codec, Tokens, false, false, Parallel>(
                    p, cache, partition, window_splits, partial, stream);
        } else {
            if (masked)
                vq_kv_grouped_dispatch<G, Codec, Tokens, true, true, Parallel>(
                    p, cache, partition, window_splits, partial, stream);
            else
                vq_kv_grouped_dispatch<G, Codec, Tokens, true, false, Parallel>(
                    p, cache, partition, window_splits, partial, stream);
        }
    };
    if (vq.plan.family == Int8KvFamily::ParallelGrouped) {
        if (vq.parallel_tile == kVqParallelTile)
            batch.template operator()<kVqParallelTile, true>();
        else
            batch.template operator()<8, true>();
        return;
    }
    switch (p.width) {
    case 1: return batch.template operator()<1, false>();
    case 2: return batch.template operator()<2, false>();
    case 3: return batch.template operator()<3, false>();
    case 4: return batch.template operator()<4, false>();
    case 5: return batch.template operator()<5, false>();
    case 6: return batch.template operator()<6, false>();
    case 7: return batch.template operator()<7, false>();
    case 8: return batch.template operator()<8, false>();
    }
    throw std::logic_error("VQ grouped plan exceeds the selected token tile");
}

template <KVCacheVqKeyCodec Codec>
void launch_vq_kv_grouped(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                          const VqKvCausalPlan& vq, CausalPartialView partial,
                          cudaStream_t stream) {
    if (p.query_heads == 24)
        vq_kv_grouped_routes<CausalD256H24Kv4, Codec>(p, cache, vq, partial, stream);
    else
        vq_kv_grouped_routes<CausalD256H16Kv2, Codec>(p, cache, vq, partial, stream);
}

} // namespace infernix::ops::detail
