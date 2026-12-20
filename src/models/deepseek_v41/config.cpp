#include "models/deepseek_v41/config.h"

#include "artifact/schema.h"
#include "models/registry.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::deepseek_v41 {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) {
    return integer(config.at(name), name);
}

std::uint64_t u64(const Json& config, const char* name) {
    return artifact::require_u64(config.at(name), name, true);
}

float finite_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result)) { throw ArtifactError(std::string(name) + " must be finite FP32"); }
    return result;
}

float positive_float(const Json& config, const char* name) {
    const float result = finite_float(config, name);
    if (result <= 0.0F) { throw ArtifactError(std::string(name) + " must be positive"); }
    return result;
}

std::vector<std::uint32_t> layer_list(const Json& text, const char* name, std::uint32_t layers) {
    const auto& array = text.at(name);
    if (!array.is_array()) { throw ArtifactError(std::string(name) + " must be an array"); }
    std::vector<std::uint32_t> out;
    std::uint32_t previous = 0;
    bool first = true;
    for (const auto& item : array) {
        const auto v = integer(item, name, false);
        if (v >= layers) { throw ArtifactError(std::string(name) + " layer out of range"); }
        if (!first && v <= previous) { throw ArtifactError(std::string(name) + " must be ascending"); }
        first    = false;
        previous = v;
        out.push_back(v);
    }
    return out;
}

TextConfig text_config(const Json& value) {
    require_members(value,
                    {"architectures", "model_type", "vocab_size", "hidden_size",
                     "moe_intermediate_size", "num_hidden_layers", "num_attention_heads",
                     "head_dim", "q_lora_rank", "o_lora_rank", "o_groups", "n_routed_experts",
                     "num_experts_per_tok", "max_position_embeddings", "qk_rope_head_dim",
                     "rms_norm_eps", "swiglu_limit", "routed_scaling_factor", "rope_theta",
                     "compress_rope_theta", "rope_scaling", "sliding_window", "compress_ratios",
                     "kv_source_layers", "index_source_layers", "index_n_heads",
                     "index_head_dim", "index_topk", "candidate_source_layer",
                     "candidate_topk_blocks", "candidate_block_size", "hc_mult",
                     "hc_sinkhorn_iters", "hc_eps", "eos_token_id", "tie_word_embeddings"},
                    {"num_nextn_predict_layers", "engram_layer_ids", "engram_num_embeddings",
                     "engram_max_ngram_size", "engram_vocab_size", "engram_n_heads",
                     "engram_head_dim", "engram_pad_id", "engram_compressed_vocab_size",
                     "dspark_block_size", "dspark_noise_token_id", "dspark_target_layer_ids",
                     "dspark_markov_rank", "dspark_n_routed_experts",
                     "dspark_num_experts_per_tok", "num_key_value_heads", "sessions",
                     "vision_config", "use_cache", "initializer_range", "scoring_func",
                     "topk_method", "norm_topk_prob", "n_shared_experts", "hidden_act",
                     "attention_bias", "attention_dropout"},
                    "text config");
    const auto& names = value.at("architectures");
    if (!names.is_array() || names.size() != 1) {
        throw ArtifactError("architectures must name one implementation");
    }
    if (resolve_architecture(artifact::require_id(names[0], "architecture"),
                             artifact::require_id(value.at("model_type"), "model_type")) !=
        Architecture::DeepSeekV41) {
        throw ArtifactError("text component is not DeepSeek-V4.1");
    }
    if (value.at("tie_word_embeddings") != false) {
        throw ArtifactError("DeepSeek-V4.1 requires untied embeddings");
    }
    TextConfig out;
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.moe_intermediate        = dimension(value, "moe_intermediate_size");
    out.heads                   = dimension(value, "num_attention_heads");
    out.head_dim                = dimension(value, "head_dim");
    out.q_lora_rank             = dimension(value, "q_lora_rank");
    out.o_lora_rank             = dimension(value, "o_lora_rank");
    out.o_groups                = dimension(value, "o_groups");
    out.qk_rope_head_dim        = dimension(value, "qk_rope_head_dim");
    out.window_size             = dimension(value, "sliding_window");
    out.experts                 = dimension(value, "n_routed_experts");
    out.top_k                   = dimension(value, "num_experts_per_tok");
    out.index_heads             = dimension(value, "index_n_heads");
    out.index_head_dim          = dimension(value, "index_head_dim");
    out.index_topk              = dimension(value, "index_topk");
    out.hc_streams              = dimension(value, "hc_mult");
    out.hc_sinkhorn_iters       = dimension(value, "hc_sinkhorn_iters");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    out.swiglu_limit            = positive_float(value, "swiglu_limit");
    out.routed_scaling_factor   = positive_float(value, "routed_scaling_factor");
    out.hc_eps                  = positive_float(value, "hc_eps");
    out.rope_theta              = positive_float(value, "rope_theta");
    out.compress_rope_theta     = positive_float(value, "compress_rope_theta");
    const auto& scaling         = value.at("rope_scaling");
    if (!scaling.is_object() || !scaling.contains("rope_type") ||
        !scaling.at("rope_type").is_string()) {
        throw ArtifactError("rope_scaling must be an object with rope_type");
    }
    const auto type = scaling.at("rope_type").get<std::string>();
    if (type == "yarn") {
        out.rope_scaling.yarn = true;
        out.rope_scaling.factor =
            positive_float(scaling, "factor");
        out.rope_scaling.beta_fast =
            positive_float(scaling, "beta_fast");
        out.rope_scaling.beta_slow =
            positive_float(scaling, "beta_slow");
        out.rope_scaling.original_max_positions =
            dimension(scaling, "original_max_position_embeddings");
    } else if (type != "default") {
        throw ArtifactError("rope_scaling must be yarn or default");
    }
    const auto& ratio_array = value.at("compress_ratios");
    if (!ratio_array.is_array() || ratio_array.size() != out.num_hidden_layers) {
        throw ArtifactError("compress_ratios must cover every layer");
    }
    for (const auto& item : ratio_array) {
        const auto ratio = integer(item, "compress_ratios", false);
        if (ratio > 2) { throw ArtifactError("compress_ratios above 2 are not supported"); }
        out.compress_ratios.push_back(ratio);
    }
    out.kv_source_layers    = layer_list(value, "kv_source_layers", out.num_hidden_layers);
    out.index_source_layers = layer_list(value, "index_source_layers", out.num_hidden_layers);
    if (out.kv_source_layers.empty() || out.index_source_layers.empty()) {
        throw ArtifactError("at least one KV and index source layer are required");
    }
    const auto& candidate_json = value.at("candidate_source_layer");
    if (!candidate_json.is_number_integer()) {
        throw ArtifactError("candidate_source_layer must be an integer");
    }
    const std::int64_t candidate = candidate_json.get<std::int64_t>();
    if (candidate >= 0) {
        if (static_cast<std::uint64_t>(candidate) >= out.num_hidden_layers) {
            throw ArtifactError("candidate_source_layer out of range");
        }
        out.has_candidate_source   = true;
        out.candidate_source_layer = static_cast<std::uint32_t>(candidate);
        out.candidate_topk_blocks  = dimension(value, "candidate_topk_blocks");
        out.candidate_block_size   = dimension(value, "candidate_block_size");
    }
    const auto& eos = value.at("eos_token_id");
    if (!eos.is_array() || eos.empty()) { throw ArtifactError("eos_token_id must list token ids"); }
    for (const auto& id : eos) {
        const auto token = integer(id, "eos_token_id", false);
        if (token >= out.vocab_size) { throw ArtifactError("eos_token_id exceeds vocabulary"); }
        out.eos_token_ids.push_back(static_cast<std::int32_t>(token));
    }
    // Geometry checks required by the kernels and this family's fixed implementation.
    if (out.hidden_size % 128 || out.head_dim != 512 || out.qk_rope_head_dim != 64 ||
        out.heads != 64 || out.o_groups != 8 || out.o_lora_rank != 1024 ||
        out.q_lora_rank != 1280 || out.moe_intermediate % 128 || out.hc_streams != 4 ||
        out.window_size != 128 || out.index_heads != 32 || out.index_head_dim != 128 ||
        out.index_topk > 512 || out.top_k == 0 || out.top_k > out.experts) {
        throw ArtifactError("DeepSeek-V4.1 geometry is outside the supported fixed shapes");
    }
    for (const auto l : out.kv_source_layers) {
        if (out.compress_ratios[l] <= 0) {
            throw ArtifactError("kv_source_layers require positive compress ratios");
        }
    }
    for (const auto l : out.index_source_layers) {
        if (out.compress_ratios[l] <= 0) {
            throw ArtifactError("index_source_layers require positive compress ratios");
        }
    }
    if (value.contains("engram_layer_ids")) {
        const auto& layers = value.at("engram_layer_ids");
        const auto& rows   = value.at("engram_num_embeddings");
        if (!layers.is_array() || !rows.is_array() || layers.size() != rows.size()) {
            throw ArtifactError("engram_layer_ids and engram_num_embeddings must be paired arrays");
        }
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto layer = integer(layers[i], "engram_layer_ids", false);
            if (layer >= out.num_hidden_layers) {
                throw ArtifactError("engram layer id out of range");
            }
            out.engram_layer_ids.push_back(layer);
            out.engram_num_embeddings.push_back(
                artifact::require_u64(rows[i], "engram_num_embeddings", true));
        }
    }
    return out;
}

EngramConfig engram_config(const artifact::Directory& directory, const TextConfig& text) {
    EngramConfig out;
    if (!directory.components.contains("engram")) {
        if (!text.engram_layer_ids.empty()) {
            throw ArtifactError("text expects an engram component that the artifact lacks");
        }
        return out;
    }
    const auto& value = directory.component("engram").config;
    require_members(value,
                    {"model_type", "layer_ids", "num_embeddings", "max_ngram_size", "vocab_size",
                     "n_heads", "head_dim", "pad_token_id", "compressed_vocab_size", "block_size"},
                    {"format"}, "engram config");
    if (value.at("model_type") != "deepseek_v41_engram") {
        throw ArtifactError("engram component has the wrong model_type");
    }
    out.present = true;
    out.max_ngram_size = dimension(value, "max_ngram_size");
    out.vocab_size = u64(value, "vocab_size");
    out.n_heads = dimension(value, "n_heads");
    out.head_dim = dimension(value, "head_dim");
    out.block_size = dimension(value, "block_size");
    out.pad_token_id = dimension(value, "pad_token_id");
    out.compressed_vocab_size = dimension(value, "compressed_vocab_size");
    const auto& layers = value.at("layer_ids");
    const auto& rows = value.at("num_embeddings");
    if (!layers.is_array() || !rows.is_array() || layers.size() != rows.size() || layers.empty() ||
        layers.size() != text.engram_layer_ids.size()) {
        throw ArtifactError("engram layer_ids/num_embeddings mismatch text config");
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto layer = integer(layers[i], "engram.layer_ids", false);
        if (layer != text.engram_layer_ids[i]) {
            throw ArtifactError("engram component layer order differs from text config");
        }
        out.layer_ids.push_back(layer);
        const auto n = artifact::require_u64(rows[i], "engram.num_embeddings", true);
        if (n != text.engram_num_embeddings[i]) {
            throw ArtifactError("engram num_embeddings differs from text config");
        }
        out.num_embeddings.push_back(n);
    }
    if (out.head_dim != 256 || out.block_size != 32 || out.max_ngram_size < 2) {
        throw ArtifactError("engram geometry is outside the supported fixed shapes");
    }
    return out;
}

} // namespace

std::optional<std::uint32_t> TextConfig::engram_index(std::uint32_t layer) const noexcept {
    for (std::uint32_t i = 0; i < engram_layer_ids.size(); ++i) {
        if (engram_layer_ids[i] == layer) { return i; }
    }
    return std::nullopt;
}

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        if (options.speculative != SpeculativeBackend::None &&
            options.speculative != SpeculativeBackend::DSpark) {
            throw ArtifactError("DeepSeek-V4.1 supports only SpeculativeBackend::None or DSpark");
        }
        if (options.speculative == SpeculativeBackend::DSpark &&
            options.purpose == EnginePurpose::Generation && options.draft_model.empty()) {
            throw ArtifactError("DeepSeek-V4.1 --spec dspark requires --draft-model FILE");
        }
        if (options.speculative == SpeculativeBackend::None && !options.draft_model.empty()) {
            throw ArtifactError("DeepSeek-V4.1 --draft-model requires --spec dspark");
        }
        if (options.vision) {
            throw ArtifactError("DeepSeek-V4.1 text-only serving does not load the vision tower");
        }
        if (options.proposal_head != ProposalHead::Full) {
            throw ArtifactError("DeepSeek-V4.1 uses the full output head");
        }
        Config out;
        const auto& value = directory.component("text").config;
        out.text          = text_config(value);
        // Engram config in the text config must match the component geometry if enabled.
        out.engram = engram_config(directory, out.text);
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("DeepSeek-V4.1 config: ") + error.what());
    }
}

DSparkConfig parse_dspark_config(const artifact::Directory& directory, const TextConfig& target) {
    try {
        if (!directory.components.contains("dspark")) {
            throw ArtifactError("companion artifact has no 'dspark' component");
        }
        const auto& value = directory.component("dspark").config;
        require_members(
            value,
            {"model_type", "num_hidden_layers", "hidden_size", "vocab_size",
             "moe_intermediate_size", "num_attention_heads", "head_dim", "qk_rope_head_dim",
             "q_lora_rank", "o_lora_rank", "o_groups", "sliding_window", "hc_mult",
             "hc_sinkhorn_iters", "rms_norm_eps", "swiglu_limit", "routed_scaling_factor",
             "hc_eps", "rope_theta", "rope_scaling", "block_size", "noise_token_id",
             "target_layer_ids", "markov_rank", "n_routed_experts", "num_experts_per_tok"},
            {}, "dspark config");
        if (value.at("model_type") != "deepseek_v41_dspark") {
            throw ArtifactError("dspark component has the wrong model_type");
        }
        DSparkConfig out;
        out.num_hidden_layers     = dimension(value, "num_hidden_layers");
        out.hidden_size           = dimension(value, "hidden_size");
        out.vocab_size            = dimension(value, "vocab_size");
        out.moe_intermediate      = dimension(value, "moe_intermediate_size");
        out.heads                 = dimension(value, "num_attention_heads");
        out.head_dim              = dimension(value, "head_dim");
        out.qk_rope_head_dim      = dimension(value, "qk_rope_head_dim");
        out.q_lora_rank           = dimension(value, "q_lora_rank");
        out.o_lora_rank           = dimension(value, "o_lora_rank");
        out.o_groups              = dimension(value, "o_groups");
        out.window_size           = dimension(value, "sliding_window");
        out.hc_streams            = dimension(value, "hc_mult");
        out.hc_sinkhorn_iters     = dimension(value, "hc_sinkhorn_iters");
        out.rms_norm_eps          = positive_float(value, "rms_norm_eps");
        out.swiglu_limit          = positive_float(value, "swiglu_limit");
        out.routed_scaling_factor = positive_float(value, "routed_scaling_factor");
        out.hc_eps                = positive_float(value, "hc_eps");
        out.rope_theta            = positive_float(value, "rope_theta");
        const auto& scaling       = value.at("rope_scaling");
        if (!scaling.is_object() || !scaling.contains("rope_type") ||
            !scaling.at("rope_type").is_string()) {
            throw ArtifactError("dspark.rope_scaling must be an object with rope_type");
        }
        const auto type = scaling.at("rope_type").get<std::string>();
        if (type == "yarn") {
            out.rope_scaling.yarn                   = true;
            out.rope_scaling.factor                 = positive_float(scaling, "factor");
            out.rope_scaling.beta_fast              = positive_float(scaling, "beta_fast");
            out.rope_scaling.beta_slow              = positive_float(scaling, "beta_slow");
            out.rope_scaling.original_max_positions =
                dimension(scaling, "original_max_position_embeddings");
        } else if (type != "default") {
            throw ArtifactError("dspark.rope_scaling must be yarn or default");
        }
        out.block_size       = dimension(value, "block_size");
        out.noise_token_id   = integer(value.at("noise_token_id"), "noise_token_id", false);
        out.target_layer_ids = layer_list(value, "target_layer_ids", target.num_hidden_layers);
        out.markov_rank      = dimension(value, "markov_rank");
        out.experts          = dimension(value, "n_routed_experts");
        out.top_k            = dimension(value, "num_experts_per_tok");

        if (out.hidden_size != target.hidden_size || out.vocab_size != target.vocab_size ||
            out.moe_intermediate != target.moe_intermediate || out.heads != target.heads ||
            out.head_dim != target.head_dim || out.qk_rope_head_dim != target.qk_rope_head_dim ||
            out.q_lora_rank != target.q_lora_rank || out.o_lora_rank != target.o_lora_rank ||
            out.o_groups != target.o_groups || out.window_size != target.window_size ||
            out.hc_streams != target.hc_streams) {
            throw ArtifactError("dspark geometry disagrees with the target text model");
        }
        if (out.noise_token_id >= out.vocab_size) {
            throw ArtifactError("dspark.noise_token_id exceeds vocab_size");
        }
        if (out.target_layer_ids.empty()) {
            throw ArtifactError("dspark.target_layer_ids must not be empty");
        }
        if (out.top_k > out.experts || out.o_groups != 8 || out.block_size == 0 ||
            out.block_size > 16 || (out.markov_rank % 8) != 0 || out.markov_rank > 512) {
            throw ArtifactError("dspark dimensions are outside the supported execution envelope");
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("DeepSeek-V4.1 dspark config: ") + error.what());
    }
}

} // namespace infernix::models::deepseek_v41
