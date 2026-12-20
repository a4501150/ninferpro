#pragma once

#include "core/tensor.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_round.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/// Caller-owned transient workspace bytes for low_rank_transition_sample().
/// Covers B in [1, max_batch] for any vocabulary size and step count.
[[nodiscard]] std::size_t low_rank_transition_sample_workspace_bytes(std::int32_t max_batch);

/// Sequential first-order low-rank vocabulary transition head with exact top-16 candidate sampling
/// and per-step scalar confidence head.
///
/// For each row b in [0, B) and step s in [0, K) sequentially (prev[b] starts at anchors[b]):
///   e[b]             = w1[:, prev[b]]                                          (BF16 [R] -> FP32)
///   confidence[s, b] = sigmoid(dot(confidence_proj, [hidden[:, s, b]; e[b]]))  (FP32)
///   logit[v, b]      = base_logits[v, s, b] + dot(w2[:, v], e[b])              for v in [0, D)
/// Extracts the exact top-16 (logit, v) pairs over v in [0, token_domain) (lower id breaks ties),
/// samples drafts[s, b] from the top-16 distribution under configs[b] (greedy argmax with one-hot q
/// when temperature <= 0; temperature/top_k/min_p/top_p over top-16 with sampling_uniform(seed,
/// frontiers[b] + s, kSamplePurposeDraftProposal, s) otherwise), writes candidate_ids[:, s, b] and
/// proposal_q[:, s, b], and advances prev[b] = drafts[s, b].
///
/// Logical shapes (all contiguous; ne[0] is the innermost dimension):
///   base_logits:     BF16 [V, K * B]   (column b * K + s)
///   hidden:          BF16 [H, K * B]   (column b * K + s; unnormalized)
///   w1:              BF16 [R, V]       (R multiple of 8, 8 <= R <= 512)
///   w2:              BF16 [R, V]
///   confidence_proj: FP32 [H + R]
///   anchors:         I32  [B]          (1 <= B <= 8)
///   frontiers:       I32  [B]
///   configs:         device SamplingConfig[B]
///   drafts:          I32  [K, B]       (flat index b * K + s)
///   candidate_ids:   I32  [16, K, B]
///   proposal_q:      FP32 [16, K, B]
///   confidence:      FP32 [K, B]
void low_rank_transition_sample(const Tensor& base_logits, const Tensor& hidden, const Tensor& w1,
                                const Tensor& w2, const Tensor& confidence_proj,
                                const Tensor& anchors, const Tensor& frontiers,
                                const SamplingConfig* configs, std::int32_t token_domain,
                                std::int32_t batch, std::int32_t steps, void* workspace,
                                std::size_t workspace_bytes, Tensor& drafts, Tensor& candidate_ids,
                                Tensor& proposal_q, Tensor& confidence, cudaStream_t stream);

} // namespace infernix::ops
