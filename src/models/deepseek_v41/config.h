#pragma once

// DeepSeek-V4.1-Flash (DeepseekV41ForCausalLM) text model configuration recorded by the
// converter (tools/convert/deepseek_v41.py). The mathematics is fixed by this implementation; the
// config supplies dimensions and per-layer schedules.

#include "models/load_options.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace infernix::artifact {
struct Directory;
}

namespace infernix::models::deepseek_v41 {

struct RopeConfig {
    bool yarn                     = false;
    float factor                  = 1.0F;
    float beta_fast               = 32.0F;
    float beta_slow               = 1.0F;
    std::uint32_t original_max_positions = 0;
};

struct EngramConfig {
    bool present = false;
    std::vector<uint32_t> layer_ids;
    std::vector<std::uint64_t> num_embeddings;
    std::uint32_t max_ngram_size         = 0;
    std::uint64_t vocab_size             = 0;
    std::uint32_t n_heads                = 0;
    std::uint32_t head_dim               = 0;
    std::uint32_t block_size             = 32;
    std::uint32_t pad_token_id           = 0;
    std::uint32_t compressed_vocab_size  = 0;
};

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    std::uint32_t moe_intermediate        = 0;
    std::uint32_t heads                   = 0;
    std::uint32_t head_dim                = 0;
    std::uint32_t q_lora_rank             = 0;
    std::uint32_t o_lora_rank             = 0;
    std::uint32_t o_groups                = 0;
    std::uint32_t qk_rope_head_dim        = 0;
    std::uint32_t window_size             = 0;
    std::uint32_t experts                 = 0;
    std::uint32_t top_k                   = 0;
    std::uint32_t shared_experts          = 1;
    std::uint32_t index_heads             = 0;
    std::uint32_t index_head_dim          = 0;
    std::uint32_t index_topk              = 0;
    std::uint32_t candidate_source_layer  = 0;
    bool has_candidate_source             = false;
    std::uint32_t candidate_topk_blocks   = 0;
    std::uint32_t candidate_block_size    = 0;
    std::uint32_t hc_streams              = 0;
    std::uint32_t hc_sinkhorn_iters       = 0;
    float rms_norm_eps                    = 0.0F;
    float swiglu_limit                    = 0.0F;
    float routed_scaling_factor           = 0.0F;
    float hc_eps                          = 0.0F;
    float rope_theta                      = 0.0F;
    float compress_rope_theta             = 0.0F;
    RopeConfig rope_scaling;
    std::vector<std::uint32_t> compress_ratios;
    std::vector<std::uint32_t> kv_source_layers;
    std::vector<std::uint32_t> index_source_layers;
    std::vector<std::uint32_t> engram_layer_ids;
    std::vector<std::uint64_t> engram_num_embeddings;
    std::vector<std::int32_t> eos_token_ids;
    // Routed expert record sizing (set by the loader from the bank geometry): largest record stride
    // and mean record bytes (the expert cache's frame sizing unit).
    std::uint64_t expert_frame_stride = 0;
    std::uint64_t expert_frame_bytes  = 0;

    [[nodiscard]] std::uint32_t query_width() const noexcept { return heads * head_dim; }
    [[nodiscard]] std::uint32_t residual_width() const noexcept { return hc_streams * hidden_size; }
    [[nodiscard]] bool is_kv_source(std::uint32_t layer) const noexcept {
        for (const auto l : kv_source_layers) { if (l == layer) { return true; } }
        return false;
    }
    [[nodiscard]] bool is_index_source(std::uint32_t layer) const noexcept {
        for (const auto l : index_source_layers) { if (l == layer) { return true; } }
        return false;
    }
    [[nodiscard]] bool owns_index_key(std::uint32_t layer) const noexcept {
        return is_index_source(layer) && is_kv_source(layer);
    }
    [[nodiscard]] std::optional<std::uint32_t> engram_index(std::uint32_t layer) const noexcept;
};

struct DSparkConfig {
    std::uint32_t num_hidden_layers  = 0;
    std::uint32_t hidden_size        = 0;
    std::uint32_t vocab_size         = 0;
    std::uint32_t moe_intermediate   = 0;
    std::uint32_t heads              = 0;
    std::uint32_t head_dim           = 0;
    std::uint32_t qk_rope_head_dim   = 0;
    std::uint32_t q_lora_rank        = 0;
    std::uint32_t o_lora_rank        = 0;
    std::uint32_t o_groups           = 0;
    std::uint32_t window_size        = 0;
    std::uint32_t hc_streams         = 0;
    std::uint32_t hc_sinkhorn_iters  = 0;
    float rms_norm_eps               = 0.0F;
    float swiglu_limit               = 0.0F;
    float routed_scaling_factor      = 0.0F;
    float hc_eps                     = 0.0F;
    float rope_theta                 = 0.0F;
    RopeConfig rope_scaling;
    std::uint32_t block_size         = 0;
    std::uint32_t noise_token_id     = 0;
    std::vector<std::uint32_t> target_layer_ids;
    std::uint32_t markov_rank        = 0;
    std::uint32_t experts            = 0;
    std::uint32_t top_k              = 0;

    [[nodiscard]] std::uint32_t query_width() const noexcept { return heads * head_dim; }
    [[nodiscard]] std::uint32_t residual_width() const noexcept { return hc_streams * hidden_size; }
    [[nodiscard]] std::uint32_t feature_width() const noexcept {
        return static_cast<std::uint32_t>(target_layer_ids.size()) * hidden_size;
    }
};

struct Config {
    TextConfig text;
    EngramConfig engram;
    std::optional<DSparkConfig> dspark;
};

Config parse_config(const artifact::Directory& directory, const LoadOptions& options);
DSparkConfig parse_dspark_config(const artifact::Directory& directory, const TextConfig& target);

} // namespace infernix::models::deepseek_v41
