#pragma once

#include "core/tensor.h"
#include "infernix/ops/complex_rope.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/// Batched sequence metadata for B sequences of W consecutive positions each (columns = B * W).
/// Column c = b * W + w belongs to sequence b (table row r = table_rows[b]) at absolute token
/// position p = positions[c] (= positions[b * W] + w). Every Op reads positions and table rows on
/// the device so captured CUDA graphs run with arbitrary dynamic positions.
struct LatentBatch {
    Tensor block_tables; // I32 [pages_per_row, rows]: pool-local physical page per logical 64-tok page
    Tensor table_rows;   // I32 [batch]: active table row of each sequence
    Tensor positions;    // I32 [batch * width]: absolute token position of each column
    std::int32_t batch = 0;
    std::int32_t width = 0;
};

/// One source layer's paged native-FP4 cache in page-major plane order (64-token logical pages,
/// slots_per_page = 64 / ratio). Compressed slot j lives at logical page (j * ratio) >> 6,
/// slot j & (slots_per_page - 1):
///   - compressed_kv (NVFP4, D=512, block=16, E4M3 scale):
///       data_pages:  U8 [256 / ratio, 64, 1, pages]  (256 B/slot: 512 packed E2M1 nibbles)
///       scale_pages: U8 [32 / ratio,  64, 1, pages]  (32 B/slot:  32 E4M3FN scales)
///   - index_k (MXFP4, D=128, block=32, E8M0 scale):
///       data_pages:  U8 [64 / ratio,  64, 1, pages]  (64 B/slot:  128 packed E2M1 nibbles)
///       scale_pages: U8 [4 / ratio,   64, 1, pages]  (4 B/slot:   4 UE8M0 scales)
struct PagedFp4CacheView {
    Tensor data_pages;
    Tensor scale_pages;
    std::int32_t ratio = 1; // 1 or 2
};

/// Per-layer sliding window ring cache indexed by sequence table row r in [0, rows).
/// ring: contiguous BF16 [head_dim, window, rows]. Position p lives at slot p % window of row r.
struct WindowRingView {
    Tensor ring;
};

/// Batched compressor pooling + fused RMSNorm.
/// For every column c = b * W + w at position p = positions[c]:
///   - When ratio == 1: rounds kv_proj[:, c] (FP32) to BF16, applies RMSNorm(norm_weight, eps),
///     and writes latent_norm[:, c] (BF16). score_proj/state_* may be empty.
///   - When ratio > 1: if (p % ratio) == ratio - 1, pools the `ratio` tokens (p - ratio + 1 .. p)
///     from kv_proj/score_proj (or state_kv/state_score for tokens before b * W) via per-channel
///     FP32 softmax, rounds to BF16, applies RMSNorm(norm_weight, eps), and writes latent_norm[:, c].
///     Then updates state_kv/state_score (FP32 [D, ratio, rows]) with the trailing tokens of each
///     sequence for subsequent calls.
void compressor_pool_norm_batched(const Tensor& kv_proj, const Tensor* score_proj,
                                  const Tensor& norm_weight, float eps, std::int32_t ratio,
                                  const LatentBatch& batch, Tensor* state_kv, Tensor* state_score,
                                  Tensor& latent_norm, cudaStream_t stream,
                                  bool update_state = true);

/// Commits the trailing min(counts[b], ratio) tokens of each sequence's prefix [0, counts[b])
/// from kv_proj/score_proj into state_kv/state_score (FP32 [D, ratio, rows]). Used to commit
/// accepted columns after a non-mutating compressor_pool_norm_batched(..., update_state=false).
/// counts: I32 [batch] with 0 <= counts[b] <= width.
void compressor_state_commit(const Tensor& kv_proj, const Tensor& score_proj,
                             const Tensor& positions, const Tensor& table_rows,
                             const Tensor& counts, std::int32_t batch, std::int32_t width,
                             std::int32_t ratio, Tensor& state_kv, Tensor& state_score,
                             cudaStream_t stream);

/// Fused index-key cast + RMSNorm + tail complex RoPE + MXFP4 (block=32, E8M0) quant + paged append.
/// For each column c where (positions[c] % cache.ratio) == cache.ratio - 1, writes compressed slot
/// j = positions[c] / cache.ratio with RoPE position j * cache.ratio into `cache`.
/// k_raw: FP32 [128, B*W]; key_norm: BF16 [128].
void paged_index_k_append_mxfp4(const Tensor& k_raw, const Tensor& key_norm, float eps,
                                const ComplexRopeTable& rope_table, const LatentBatch& batch,
                                PagedFp4CacheView& cache, cudaStream_t stream);

/// Fused compressed-KV tail complex RoPE + NVFP4 (block=16, E4M3) quant + paged append.
/// For each column c where (positions[c] % cache.ratio) == cache.ratio - 1, writes compressed slot
/// j = positions[c] / cache.ratio with RoPE position j * cache.ratio into `cache`.
/// latent_norm: BF16 [512, B*W].
void paged_compressed_kv_append_nvfp4(const Tensor& latent_norm, const ComplexRopeTable& rope_table,
                                      const LatentBatch& batch, PagedFp4CacheView& cache,
                                      cudaStream_t stream);

/// Fused index-query tail complex RoPE + MXFP4 (block=32, E8M0) quantization.
/// q_bf16: BF16 [heads * 128, T]; positions: I32 [T];
/// q_data: U8 [heads * 64, T]; q_scales: U8 [heads * 4, T].
void index_q_rope_quant_mxfp4(const Tensor& q_bf16, const Tensor& positions, int heads,
                              int head_dim, const ComplexRopeTable& rope_table, Tensor& q_data,
                              Tensor& q_scales, cudaStream_t stream);

/// Hardware SM120a MXFP4 Tensor Core indexer scoring over paged MXFP4 keys.
/// scores[j, c] = sum_h (weights[h, c] * weight_scale) * relu(dot(q_h(c), k_cache(row, j))) for
/// j < (positions[c] + 1) / k_cache.ratio and unmasked; -FLT_MAX otherwise.
/// q_data: U8 [32 * 64, B*W]; q_scales: U8 [32 * 4, B*W]; weights: FP32 [32, B*W];
/// candidate_mask (optional): bit-packed U8 [(score_width + 7) / 8, B*W] (bit j & 7 of byte
/// j >> 3 enables key j); scores: FP32 [score_width, B*W].
/// score_width must be positive and a multiple of 8 (or >= max visible keys).
void paged_indexer_scores_mxfp4(const Tensor& q_data, const Tensor& q_scales,
                                const PagedFp4CacheView& k_cache, const Tensor& weights,
                                const LatentBatch& batch, std::int32_t score_width,
                                float weight_scale, const Tensor* candidate_mask, Tensor& scores,
                                cudaStream_t stream);

/// Candidate-block selection over indexer scores (bit-packed U8 [(score_width + 7) / 8, B*W]
/// output mask, bit j & 7 of byte j >> 3).
/// Block scores take max over block_size positions, pinning block (visible - 1) / block_size to
/// +inf ONLY when visible > 0. Keeps top min(topk_blocks, num_blocks) blocks with finite > -FLT_MAX
/// score. block_scores: FP32 [ceil(score_width / block_size), B*W] scratch.
void paged_indexer_candidate_blocks(const Tensor& scores, const Tensor& positions,
                                    std::int32_t ratio, std::int32_t score_width,
                                    std::int32_t block_size, std::int32_t topk_blocks,
                                    Tensor& block_scores, Tensor& mask, cudaStream_t stream);

/// Caller-owned scratch bytes for paged_indexer_select().
[[nodiscard]] std::size_t paged_indexer_select_workspace_bytes(std::int32_t columns,
                                                               std::int32_t max_compress_len);

/// Exact top-k selection over indexer scores via multi-slice 2048-bin radix select.
/// For each column c with visible = (positions[c] + 1) / ratio:
///   - If visible <= top_k: writes counts[c] = -1 (dense causal; selected[:, c] untouched).
///   - Otherwise: writes the top `top_k` indices sorted ascending to selected[:, c] and
///     counts[c] = top_k.
/// scores: FP32 [score_width, columns]; positions: I32 [columns];
/// selected: I32 [top_k, columns]; counts: I32 [columns].
void paged_indexer_select(const Tensor& scores, const Tensor& positions, std::int32_t ratio,
                          std::int32_t score_width, std::int32_t top_k, std::int32_t max_compress_len,
                          void* workspace, std::size_t workspace_bytes, Tensor& selected,
                          Tensor& counts, cudaStream_t stream);

/// Caller-owned scratch bytes for paged_sparse_latent_attention().
/// splits == 0 selects automatic split count (8 for columns <= 8, 4 for <= 16, 1 for > 16).
[[nodiscard]] std::size_t paged_sparse_latent_attention_workspace_bytes(std::int32_t heads,
                                                                        std::int32_t head_dim,
                                                                        std::int32_t columns,
                                                                        std::int32_t splits = 0);

/// Batched SM120a Tensor Core MQA sparse latent attention over the sliding window (BF16) and
/// paged native-NVFP4 compressed KV cache, with per-head attention sink and FlashDecoding Split-KV.
///   q, out:         BF16 [heads * head_dim, B * W]  (heads % 16 == 0, head_dim == 512)
///   window_kv:      BF16 [head_dim, B * W]
///   window_ring:    BF16 [head_dim, window, rows]
///   compressed_kv:  optional PagedFp4CacheView (null when ratio == 0)
///   topk_indices:   optional I32 [top_k, B * W] (null when ratio == 0)
///   topk_counts:    optional I32 [B * W] (-1 means dense causal over 0..visible-1; null when ratio == 0)
///   attn_sink:      FP32 [heads]
void paged_sparse_latent_attention(const Tensor& q, const Tensor& window_kv,
                                   const WindowRingView& window_ring,
                                   const PagedFp4CacheView* compressed_kv,
                                   const Tensor* topk_indices, const Tensor* topk_counts,
                                   const Tensor& attn_sink, const LatentBatch& batch,
                                   std::int32_t window, float scale, std::int32_t splits,
                                   void* workspace, std::size_t workspace_bytes, Tensor& out,
                                   cudaStream_t stream);

/// Writes the trailing min(W, window) columns of each sequence in window_kv (BF16 [D, B*W])
/// into window_ring.ring (BF16 [D, window, rows]) at slot positions[b*W + w] % window of row
/// table_rows[b].
void window_ring_write_batched(const Tensor& window_kv, const LatentBatch& batch,
                               WindowRingView& window_ring, cudaStream_t stream);

/// Writes the trailing min(counts[b], window) columns of each sequence's prefix [0, counts[b])
/// from window_kv (BF16 [D, B*W]) into window_ring.ring (BF16 [D, window, rows]) at slot
/// positions[b*W + w] % window of row table_rows[b]. counts: I32 [batch], 0 <= counts[b] <= W.
void window_ring_write_committed(const Tensor& window_kv, const Tensor& positions,
                                 const Tensor& table_rows, const Tensor& counts,
                                 std::int32_t batch, std::int32_t width,
                                 WindowRingView& window_ring, cudaStream_t stream);

/// Caller-owned scratch bytes for window_block_latent_attention().
[[nodiscard]] std::size_t window_block_latent_attention_workspace_bytes(std::int32_t heads,
                                                                        std::int32_t head_dim,
                                                                        std::int32_t columns,
                                                                        std::int32_t splits = 0);

/// Non-causal (bidirectional) SM120a Tensor Core MQA attention for a block of `block_size` queries
/// per sequence over its committed sliding window ring plus all `block_size` block KV entries,
/// with per-head attention sink:
///   - q, out:      BF16 [heads * head_dim, batch * block_size] (heads % 16 == 0, head_dim == 512)
///   - block_kv:    BF16 [head_dim, batch * block_size]
///   - window_ring: BF16 [head_dim, window, rows]
///   - attn_sink:   FP32 [heads]
///   - frontiers:   I32 [batch] (committed context count before the block; attends 0..min(window,F)-1)
///   - table_rows:  I32 [batch]
void window_block_latent_attention(const Tensor& q, const Tensor& block_kv,
                                   const WindowRingView& window_ring, const Tensor& attn_sink,
                                   const Tensor& frontiers, const Tensor& table_rows,
                                   std::int32_t batch, std::int32_t block_size,
                                   std::int32_t window, float scale, std::int32_t splits,
                                   void* workspace, std::size_t workspace_bytes, Tensor& out,
                                   cudaStream_t stream);

} // namespace infernix::ops
