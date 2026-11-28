#pragma once

#include "ops/kv_cache/append/launch.h"
#include "ops/softmax_attention/dense/causal_cache/fast_prompt_plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/vq2/operands.h"

#include <cstddef>

namespace infernix::ops::detail {

struct VqKvCausalPlan {
    Int8KvCausalPlan plan;
    int window_splits = 0;
    int parallel_tile = 8;
    // The prompt route's split plan and its FP32 partials must use the workspace bound the
    // planning call was given (CausalAttentionExecutionEnvelope::prompt_split_workspace_bytes),
    // so the plan carries it to the launch.
    std::size_t prompt_split_workspace_bytes = kCausalPromptSplitWorkspaceDefaultBytes;
    // CausalAttentionExecutionEnvelope::fast_prompt_pv8: the prompt route's PV runs on 8-bit
    // Tensor Cores over the tile's INT8 V rows. It changes no allocation, so the plan carries it.
    bool prompt_pv8 = false;
};

void vq_kv_grouped_vq2_launch(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                              const VqKvCausalPlan& vq, CausalPartialView partial,
                              cudaStream_t stream);

void vq_kv_grouped_k4v2_launch(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                               const VqKvCausalPlan& vq, CausalPartialView partial,
                               cudaStream_t stream);

void vq_kv_prompt_vq2_launch(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                             const KVCacheVqStaging* staging, std::size_t split_budget, bool pv8,
                             WorkspaceArena& workspace, cudaStream_t stream);

void vq_kv_prompt_k4v2_launch(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                              const KVCacheVqStaging* staging, std::size_t split_budget, bool pv8,
                              WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::ops::detail
