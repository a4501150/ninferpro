#pragma once

// Native execution parameters of a loaded DeepSeek-V4.1 model: EXL3 linear weights, direct
// BF16/FP32 parameter tensors, complex RoPE tables, Engram metadata, and each layer's EXL3 expert
// bank.

#include "core/tensor.h"
#include "infernix/ops/complex_rope.h"
#include "infernix/ops/linear.h"
#include "models/deepseek_v41/execution/engram.h"
#include "models/deepseek_v41/model.h"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace infernix::models::deepseek_v41::execution {

struct LinearParameters {
    Weight weight;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

struct HyperConnectionParameters {
    Tensor fn;    // FP32 [S*H, rows]: fn projection of the flattened stream
    Tensor base;  // FP32 [rows]
    Tensor scale; // FP32 [3]
};

struct CompressorParameters {
    std::int32_t ratio = 0;
    Tensor norm;                 // BF16 [head_dim]
    Tensor wkv;                  // FP32 [H, head_dim]
    std::optional<Tensor> wgate; // FP32 [H, head_dim] when ratio > 1
};

struct IndexerParameters {
    LinearParameters query_up; // EXL3 [index_heads*index_head_dim, q_lora]
    Tensor key;                // FP32 [head_dim, index_head_dim] (when owns_index_key)
    Tensor key_norm;           // BF16 [index_head_dim] (when owns_index_key)
    Tensor weights;            // FP32 [H, index_heads]
};

struct AttentionParameters {
    Tensor sink; // FP32 [heads]
    LinearParameters query_down, query_up, latent, wo_b;
    Tensor query_norm, latent_norm; // BF16 [rank / head_dim]
    std::array<Weight, 8> wo_a_weights{};
    ops::LinearPolicy wo_a_policy = ops::LinearPolicy::A16Only;
    std::optional<CompressorParameters> compressor;
    std::optional<IndexerParameters> indexer;
};

struct EngramParameters {
    Tensor wkv;      // FP32 [n_hash_cols*head_dim, H*(S+1)]
    Tensor q_weight; // BF16 [H, S]
    Tensor k_weight; // BF16 [H, S]
};

struct MoeParameters {
    Tensor router;      // FP32 [H, E]
    Tensor router_bias; // FP32 [E], device
    LinearParameters shared_w1, shared_w3, shared_w2;
    const ExpertBank* bank = nullptr;
};

struct BlockParameters {
    HyperConnectionParameters attn_hc, ffn_hc;
    Tensor input_norm, post_attention_norm; // BF16 [H]
    AttentionParameters attention;
    std::optional<EngramParameters> engram;
    MoeParameters moe;
};

struct DSparkAttentionParameters {
    Tensor sink; // FP32 [heads]
    LinearParameters query_down, query_up, latent, wo_b;
    Tensor query_norm, latent_norm; // BF16 [rank / head_dim]
    std::array<Weight, 8> wo_a_weights{};
    ops::LinearPolicy wo_a_policy = ops::LinearPolicy::A16Only;
};

struct DSparkMoeParameters {
    Tensor router;      // FP32 [H, E]
    Tensor router_bias; // FP32 [E]
    LinearParameters shared_w1, shared_w3, shared_w2;
    const ExpertBank* bank = nullptr; // VRAM-resident EXL3 bank
};

struct DSparkBlockParameters {
    HyperConnectionParameters attn_hc, ffn_hc;
    Tensor input_norm, post_attention_norm; // BF16 [H]
    DSparkAttentionParameters attention;
    DSparkMoeParameters moe;
};

struct DSparkParameters {
    LinearParameters main_proj; // EXL3 [H, taps * H]
    Tensor main_norm;           // BF16 [H]
    std::vector<DSparkBlockParameters> layers;
    Tensor final_norm;          // BF16 [H]
    Tensor markov_w1;           // BF16 [R, V]
    Tensor markov_w2;           // BF16 [R, V]
    Tensor confidence_proj;     // FP32 [H + R, 1]
    ops::ComplexRopeTable rope_window;
};

class Parameters {
public:
    explicit Parameters(const Model& model);
    ~Parameters();
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;

    const Model& model;
    Weight token_embedding; // BF16 [V, H]
    Tensor final_norm;      // BF16 [H]
    LinearParameters output_head;
    std::vector<BlockParameters> layers;
    ops::ComplexRopeTable rope_window;     // layers with compress_ratio == 0
    ops::ComplexRopeTable rope_compressed; // layers with compress_ratio > 0
    EngramHashMeta engram_meta;
    std::optional<DSparkParameters> dspark;

    // Geometry & compact-index helpers for the attention and KV-source schedule.
    [[nodiscard]] std::uint32_t kv_source_for(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::uint32_t index_key_owner_for(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::int32_t kv_source_index(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::int32_t index_key_owner_index(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::int32_t compressor_state_index(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::uint32_t index_key_owner_count() const noexcept { return index_key_owners_; }
    [[nodiscard]] std::uint32_t compressor_state_count() const noexcept {
        return compressor_states_;
    }

private:
    std::vector<std::int32_t> kv_source_idx_;
    std::vector<std::int32_t> index_key_owner_idx_;
    std::vector<std::int32_t> compressor_state_idx_;
    std::uint32_t index_key_owners_  = 0;
    std::uint32_t compressor_states_ = 0;
};

} // namespace infernix::models::deepseek_v41::execution
