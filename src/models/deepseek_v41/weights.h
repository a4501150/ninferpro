#pragma once

// Logical parameter handles of a loaded DeepSeek-V4.1 model. Names follow the converter
// (tools/convert/deepseek_v41.py); handles index the frozen Model's bound weights.

#include "core/weight_view.h"
#include "infernix/ops/linear.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct WeightId {
    std::size_t index                          = std::numeric_limits<std::size_t>::max();
    friend bool operator==(WeightId, WeightId) = default;
    [[nodiscard]] bool valid() const noexcept { return index != std::numeric_limits<std::size_t>::max(); }
};

struct BoundWeight {
    std::string name;
    WeightView view;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

struct HyperConnectionWeights {
    WeightId fn, base, scale;
};

struct AttentionWeights {
    WeightId sink;
    WeightId query_down, query_norm, query_up, latent, latent_norm;
    WeightId wo_a[8];
    WeightId wo_b;
    std::optional<WeightId> compressor_norm, compressor_wkv, compressor_wgate;
    std::optional<WeightId> index_query_up, index_key, index_norm, index_weights;
};

struct EngramWeights {
    WeightId wkv, q_weight, k_weight;
};

struct MoeWeights {
    WeightId router, router_bias, router_bias_vl;
    WeightId shared_w1, shared_w3, shared_w2;
    WeightId experts;
};

struct BlockWeights {
    HyperConnectionWeights attn_hc, ffn_hc;
    WeightId input_norm, post_attention_norm;
    AttentionWeights attention;
    std::optional<EngramWeights> engram;
    MoeWeights moe;
};

struct DSparkAttentionWeights {
    WeightId sink;
    WeightId query_down, query_norm, query_up, latent, latent_norm;
    WeightId wo_a[8];
    WeightId wo_b;
};

struct DSparkMoeWeights {
    WeightId router, router_bias;
    WeightId shared_w1, shared_w3, shared_w2;
    WeightId experts;
};

struct DSparkBlockWeights {
    HyperConnectionWeights attn_hc, ffn_hc;
    WeightId input_norm, post_attention_norm;
    DSparkAttentionWeights attention;
    DSparkMoeWeights moe;
};

struct DSparkWeights {
    WeightId main_proj, main_norm;
    std::vector<DSparkBlockWeights> layers;
    WeightId final_norm;
    WeightId markov_w1, markov_w2, confidence_proj;
};

struct TextWeights {
    WeightId token_embedding, final_norm, output_head;
    std::vector<BlockWeights> layers;
    std::optional<DSparkWeights> dspark;
};

} // namespace infernix::models::deepseek_v41
