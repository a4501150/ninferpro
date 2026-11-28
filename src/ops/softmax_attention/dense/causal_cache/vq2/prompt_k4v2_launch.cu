#include "ops/softmax_attention/dense/causal_cache/vq2/prompt_launch.cuh"

namespace infernix::ops::detail {

void vq_kv_prompt_k4v2_launch(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                              const KVCacheVqStaging* staging, std::size_t split_budget, bool pv8,
                              WorkspaceArena& workspace, cudaStream_t stream) {
    launch_vq_kv_prompt<KVCacheVqKeyCodec::Q4>(p, cache, staging, split_budget, pv8, workspace,
                                               stream);
}

} // namespace infernix::ops::detail
