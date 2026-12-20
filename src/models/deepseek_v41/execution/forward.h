#pragma once

// DeepSeek-V4.1-Flash forward pass: token embedding expanded to four mHC streams, 40 blocks of
// optional Engram MXFP8 gating (layers 1 and 14), sliding-window + compressed native-FP4 paged
// sparse latent attention with SM120a MXFP4 DSA indexer and mHC residual updates, EXL3 offloaded
// routed MoE (384 experts, top-6 sqrtsoftplus noaux_tc) + shared SwiGLU expert, final mHC stream
// collapse, RMSNorm, and EXL3 LM head.
//
// One call runs `batch` sequences of `width` consecutive positions (`T = batch * width`): a prefill
// chunk is one sequence of many positions; a decode round is up to eight sequences of one. Every
// operation runs on the device with zero host synchronization so decode rounds capture into CUDA
// Graphs and prefill spans execute through the layer-major expert-stream walk.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "infernix/ops/sparse_latent_attention.h"
#include "models/deepseek_v41/execution/parameters.h"
#include "models/offload/expert_stream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::deepseek_v41::execution {

// Faults the Forward's own kernels report in the experts' error word (ForwardExperts::error).
inline constexpr std::uint32_t kErrorTokenId = 0xFF11;

inline constexpr std::size_t kMaxEngramLayers = 4;

// Program-owned persistent caches across all lanes (indexed by table_rows[b] in [0, lanes)).
struct ForwardKV {
    Tensor block_tables;                                  // I32 [pages_per_row, lanes]
    std::vector<ops::WindowRingView> window_ring;         // [num_hidden_layers]: BF16 [D, window, lanes]
    std::vector<ops::PagedFp4CacheView> compressed_kv;    // [kv_source_layers.size()]: NVFP4 paged
    std::vector<ops::PagedFp4CacheView> index_k;          // [index_key_owner_count]: MXFP4 paged
    std::vector<Tensor> compressor_kv_state;              // [compressor_state_count]: FP32 [D, ratio, lanes]
    std::vector<Tensor> compressor_score_state;           // [compressor_state_count]: FP32 [D, ratio, lanes]
};

// Where each layer's routed EXL3 experts live: device frames, pinned host bank or RAM/SSD tier,
// staging slots, CPU miss service, landing frames, and prefill stream.
struct ForwardExperts {
    std::vector<const std::uint8_t*> frame_bases;
    std::vector<std::uint64_t> frame_pitches;
    std::vector<const std::int32_t*> frames;
    std::int32_t* route_log  = nullptr;
    std::size_t route_stride = 0;
    std::vector<const std::uint8_t* const*> host_tables;
    std::vector<ops::MoeFetchChannel> fetch;
    std::vector<ops::MoeCpuChannel> cpu;
    std::uint8_t* staging_base = nullptr;
    std::int32_t staging_slots = 0;
    const std::int32_t* landing = nullptr;
    std::int32_t* landed        = nullptr;
    std::int32_t landing_slots  = 0;
    std::uint32_t* error        = nullptr;
    cudaStream_t overlap_stream = nullptr;
    std::array<cudaEvent_t, 5> overlap_events{};
    bool resident               = false;
    offload::ExpertStream* stream = nullptr;
};

struct ForwardVerifyRecords {
    std::vector<Tensor> window_kv;  // [num_hidden_layers]: BF16 [D, T]
    std::vector<Tensor> comp_kv;    // [compressor_state_count]: FP32 [D, T]
    std::vector<Tensor> comp_score; // [compressor_state_count]: FP32 [D, T]
};

struct ForwardBatch {
    Tensor ids;           // I32 [T]
    Tensor positions;     // I32 [T]: absolute token position of each column
    Tensor table_rows;    // I32 [batch]: active lane/table row of each sequence
    Tensor logit_columns; // optional I32 [n]: columns whose logits are produced (empty: no logits)
    std::int32_t batch        = 0;
    std::int32_t width        = 0;
    // Optional host-known maximum cache position for eager (non-graphed) prefill so the indexer
    // sizes its score width and work to actual context rather than max_context_.
    std::int32_t max_position = -1;
    // Pre-staged raw MXFP8 Engram rows on device, one per configured Engram layer:
    // U8 [n_hash_cols * row_bytes, T]. Uploaded before launch so decode graphs stay pure GPU.
    std::array<Tensor, kMaxEngramLayers> engram_raw{};
    // Optional BF16 [H, T] copy of the final collapsed hidden state (causal scoring).
    Tensor hidden_out;
    // Optional BF16 [H, 1] copy of the last column's final collapsed hidden state (prefix cache
    // prompt-end capture for zero-token resume).
    Tensor head_hidden_out;
    // Optional speculative verification records: when non-null, window_ring and compressor states
    // are left untouched and the computed per-column KVs/compressor inputs are saved here for
    // commit_verified(). Enables batched multi-column verify (batch > 1, width > 1).
    const ForwardVerifyRecords* verify = nullptr;
    // Optional DSpark target feature tap: BF16 [taps * H, M] receiving the stream mean of
    // columns.residual[feature_offset .. feature_offset + M - 1] at the attention input of each
    // layer in config_.dspark->target_layer_ids.
    Tensor feature_out;
    std::int32_t feature_offset = 0;
};

// Optional observation of every block for verification / reference comparison.
struct ForwardTap {
    std::vector<Tensor>* residuals = nullptr; // BF16 [S*H, T] per layer
    std::vector<Tensor>* routes    = nullptr; // I32 [top_k, T] per layer
};

class Forward {
public:
    Forward(const Parameters& parameters, DeviceContext& device, WorkspaceArena& work, ForwardKV kv,
            ForwardExperts experts, std::int32_t max_context);
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    // Runs a full forward pass. If `logits` is non-null (and batch.logit_columns is non-empty),
    // writes BF16 [vocab, logit_columns.ne[0]] logits.
    void run(const ForwardBatch& batch, Tensor* logits, const ForwardTap* tap = nullptr);

    // Inter-layer state carried across layers for one chunk (used both by run() and by the
    // layer-major prefill walk so every chunk runs identical arithmetic layer by layer).
    struct CallColumns {
        Tensor residual;       // BF16 [S*H, T]
        Tensor prev_pre;       // FP32 [S, T]
        Tensor topk_indices;   // I32 [index_topk, T]
        Tensor topk_counts;    // I32 [T]
        Tensor candidate_mask; // bit-packed U8 [(cand_score_width + 7) / 8, T] (when has_candidate_source)
    };

    // Expert-stream boundaries crossed by one step of a layer walk.
    struct StreamUse {
        bool first = true;
        bool last  = true;
    };

    // Score-buffer width required by paged_indexer_scores_mxfp4 / paged_indexer_select for
    // `context_limit` tokens at compress ratio `ratio` (multiple of 8, >= max_compress_len + 1).
    [[nodiscard]] static std::int32_t score_width_for(std::int32_t context_limit,
                                                      std::int32_t ratio) noexcept;

    void begin_call(const ForwardBatch& batch);
    void embed(const ForwardBatch& batch, CallColumns& columns);
    void step(std::uint32_t layer_idx, const ForwardBatch& batch, CallColumns& columns,
              StreamUse stream, const ForwardTap* tap = nullptr);
    void finish(const ForwardBatch& batch, const CallColumns& columns, Tensor* logits);

    // Final norm + EXL3 LM head over contiguous BF16 [H, n] collapsed hidden vectors -> BF16 [V, n].
    void head_logits(const Tensor& hidden, Tensor& logits);

    // Commits the accepted prefix [0, counts[b]) of a speculative verify call into window_ring and
    // compressor_{kv,score}_state on device (CUDA-Graphable).
    void commit_verified(const ForwardVerifyRecords& verify, const Tensor& positions,
                         const Tensor& table_rows, const Tensor& counts, std::int32_t batch,
                         std::int32_t width);

    // Transient workspace capacity required by Forward for calls up to `columns` columns and
    // `max_context` tokens.
    [[nodiscard]] static std::size_t workspace_bytes(const Config& config, std::int32_t columns,
                                                     std::int32_t max_context);

    [[nodiscard]] bool experts_resident() const noexcept { return experts_.resident; }
    void set_experts_resident(bool resident) noexcept { experts_.resident = resident; }
    void set_fork_experts(bool enable) noexcept { fork_experts_ = enable; }

private:
    void layer(std::uint32_t layer_idx, const ForwardBatch& batch, CallColumns& columns,
               const ForwardTap* tap);
    void engram_gate(std::uint32_t layer_idx, std::uint32_t engram_idx, const ForwardBatch& batch,
                     Tensor& residual);
    Tensor attention(std::uint32_t layer_idx, const AttentionParameters& a, const Tensor& x_norm,
                     const ForwardBatch& batch, CallColumns& columns);
    Tensor moe(std::uint32_t layer_idx, const MoeParameters& p, const Tensor& x_norm,
               Tensor* route_tap);
    void head(const Tensor& hidden, Tensor& logits);
    [[nodiscard]] std::int32_t active_context_limit(const ForwardBatch& batch) const noexcept;

    const Parameters& parameters_;
    const Config& config_;
    const TextConfig& text_;
    DeviceContext& device_;
    WorkspaceArena& work_;
    ForwardKV kv_;
    ForwardExperts experts_;
    std::int32_t max_context_ = 0;
    bool eager_               = false;
    bool fork_experts_        = true;
    StreamUse stream_{};
};

} // namespace infernix::models::deepseek_v41::execution
