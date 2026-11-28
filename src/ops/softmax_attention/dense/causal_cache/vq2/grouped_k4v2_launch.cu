#include "ops/softmax_attention/dense/causal_cache/vq2/grouped_launch.cuh"

namespace infernix::ops::detail {

void vq_kv_grouped_k4v2_launch(const CausalAttentionOperands& p, const VqKvCacheView& cache,
                               const VqKvCausalPlan& vq, CausalPartialView partial,
                               cudaStream_t stream) {
    launch_vq_kv_grouped<KVCacheVqKeyCodec::Q4>(p, cache, vq, partial, stream);
}

} // namespace infernix::ops::detail
