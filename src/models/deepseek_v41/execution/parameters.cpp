#include "models/deepseek_v41/execution/parameters.h"

#include "core/device.h"
#include "core/weight_view.h"
#include "infernix/ops/weight_input.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::deepseek_v41::execution {
namespace {

template <class Function>
auto with_context(const std::string& context, Function&& function) {
    try {
        return function();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(context + ": " + error.what());
    }
}

class Prepare {
public:
    explicit Prepare(const Model& model) : model_(model) {}

    LinearParameters linear(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] {
            const auto single = ops::prepare_linear_weight(
                ops::WeightInput{bound.view, bound.policy, std::nullopt});
            return LinearParameters{single.weight, single.policy};
        });
    }

    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] {
            const auto& view = bound.view;
            if (view.shape.size() > 4) {
                throw std::invalid_argument("direct parameter exceeds Tensor rank");
            }
            std::array<std::int32_t, 4> axes{1, 1, 1, 1};
            for (std::size_t i = 0; i < view.shape.size(); ++i) {
                const auto extent = view.shape[view.shape.size() - 1 - i];
                if (extent > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
                    throw std::invalid_argument("direct parameter exceeds Tensor extent");
                }
                axes[i] = static_cast<std::int32_t>(extent);
            }
            return weight_tensor(view, {axes[0], axes[1], axes[2], axes[3]});
        });
    }

    HyperConnectionParameters hc(const HyperConnectionWeights& w) const {
        return {tensor(w.fn), tensor(w.base), tensor(w.scale)};
    }

    AttentionParameters attention(const AttentionWeights& w, std::uint32_t layer,
                                  const TextConfig& c) const {
        AttentionParameters out;
        out.sink        = tensor(w.sink);
        out.query_down  = linear(w.query_down);
        out.query_up    = linear(w.query_up);
        out.latent      = linear(w.latent);
        out.wo_b        = linear(w.wo_b);
        out.query_norm  = tensor(w.query_norm);
        out.latent_norm = tensor(w.latent_norm);
        for (std::uint32_t g = 0; g < 8; ++g) {
            const LinearParameters grp = linear(w.wo_a[g]);
            if (g == 0) {
                out.wo_a_policy = grp.policy;
            } else if (grp.policy != out.wo_a_policy) {
                throw std::invalid_argument("wo_a groups must share one activation policy");
            }
            out.wo_a_weights[g] = grp.weight;
        }
        if (w.compressor_norm) {
            CompressorParameters compressor;
            compressor.ratio = static_cast<std::int32_t>(c.compress_ratios[layer]);
            compressor.norm  = tensor(*w.compressor_norm);
            compressor.wkv   = tensor(*w.compressor_wkv);
            if (w.compressor_wgate) {
                compressor.wgate = tensor(*w.compressor_wgate);
            } else if (compressor.ratio > 1) {
                throw std::invalid_argument("compressor ratio above one requires wgate");
            }
            out.compressor = std::move(compressor);
        }
        if (w.index_query_up) {
            IndexerParameters indexer;
            indexer.query_up = linear(*w.index_query_up);
            if (w.index_key) {
                indexer.key      = tensor(*w.index_key);
                indexer.key_norm = tensor(*w.index_norm);
            }
            indexer.weights = tensor(*w.index_weights);
            out.indexer     = std::move(indexer);
        }
        return out;
    }

    EngramParameters engram(const EngramWeights& w) const {
        return {tensor(w.wkv), tensor(w.q_weight), tensor(w.k_weight)};
    }

    MoeParameters moe(const MoeWeights& w, const ExpertBank& bank) const {
        MoeParameters out;
        out.router      = tensor(w.router);
        out.router_bias = tensor(w.router_bias);
        out.shared_w1   = linear(w.shared_w1);
        out.shared_w3   = linear(w.shared_w3);
        out.shared_w2   = linear(w.shared_w2);
        out.bank        = &bank;
        return out;
    }

private:
    const Model& model_;
};

} // namespace

Parameters::Parameters(const Model& source) : model(source) {
    const Prepare prepare(source);
    const auto& w = source.weights();
    const auto& c = source.config().text;

    const auto& embedding = source.weight(w.token_embedding);
    token_embedding =
        with_context(embedding.name, [&] { return device_native_weight(embedding.view); });
    if (token_embedding.qtype != QType::BF16) {
        throw std::invalid_argument(embedding.name + ": the token embedding must be BF16 rows");
    }
    final_norm  = prepare.tensor(w.final_norm);
    output_head = prepare.linear(w.output_head);

    const auto banks = source.expert_banks();
    if (banks.size() != c.num_hidden_layers) {
        throw std::logic_error("DeepSeek-V4.1: one expert bank per layer");
    }
    kv_source_idx_.assign(c.num_hidden_layers, -1);
    index_key_owner_idx_.assign(c.num_hidden_layers, -1);
    compressor_state_idx_.assign(c.num_hidden_layers, -1);
    std::int32_t next_kv = 0, next_ik = 0, next_cs = 0;

    layers.reserve(c.num_hidden_layers);
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        if (c.is_kv_source(i)) {
            kv_source_idx_[i] = next_kv++;
            if (c.compress_ratios[i] > 1) { compressor_state_idx_[i] = next_cs++; }
        }
        if (c.owns_index_key(i)) { index_key_owner_idx_[i] = next_ik++; }
        const auto& layer = w.layers[i];
        layers.push_back(with_context("text/layers/" + std::to_string(i), [&] {
            BlockParameters out;
            out.attn_hc             = prepare.hc(layer.attn_hc);
            out.ffn_hc              = prepare.hc(layer.ffn_hc);
            out.input_norm          = prepare.tensor(layer.input_norm);
            out.post_attention_norm = prepare.tensor(layer.post_attention_norm);
            out.attention           = prepare.attention(layer.attention, i, c);
            if (layer.engram) { out.engram = prepare.engram(*layer.engram); }
            out.moe = prepare.moe(layer.moe, banks[i]);
            return out;
        }));
    }
    index_key_owners_  = static_cast<std::uint32_t>(next_ik);
    compressor_states_ = static_cast<std::uint32_t>(next_cs);

    const int rotary = static_cast<int>(c.qk_rope_head_dim);
    rope_window      = ops::prepare_complex_rope(rotary, c.rope_theta);
    if (c.rope_scaling.yarn) {
        rope_compressed = ops::prepare_complex_rope(
            rotary, c.compress_rope_theta, c.rope_scaling.factor,
            static_cast<std::int32_t>(c.rope_scaling.original_max_positions),
            c.rope_scaling.beta_fast, c.rope_scaling.beta_slow);
    } else {
        rope_compressed = ops::prepare_complex_rope(rotary, c.compress_rope_theta);
    }

    if (source.config().engram.present) {
        engram_meta = parse_engram_hash_meta(source.resources().engram_hash_meta, source.config());
    }

    if (w.dspark && source.config().dspark) {
        const auto& dw      = *w.dspark;
        const auto& dc      = *source.config().dspark;
        const auto dbanks   = source.dspark_expert_banks();
        if (dbanks.size() != dc.num_hidden_layers) {
            throw std::logic_error("DSpark: one expert bank per stage");
        }
        DSparkParameters dp;
        dp.main_proj = prepare.linear(dw.main_proj);
        dp.main_norm = prepare.tensor(dw.main_norm);
        dp.layers.reserve(dc.num_hidden_layers);
        for (std::uint32_t i = 0; i < dc.num_hidden_layers; ++i) {
            const auto& dl = dw.layers[i];
            dp.layers.push_back(with_context("dspark/layers/" + std::to_string(i), [&] {
                DSparkBlockParameters out;
                out.attn_hc             = prepare.hc(dl.attn_hc);
                out.ffn_hc              = prepare.hc(dl.ffn_hc);
                out.input_norm          = prepare.tensor(dl.input_norm);
                out.post_attention_norm = prepare.tensor(dl.post_attention_norm);
                out.attention.sink        = prepare.tensor(dl.attention.sink);
                out.attention.query_down  = prepare.linear(dl.attention.query_down);
                out.attention.query_up    = prepare.linear(dl.attention.query_up);
                out.attention.latent      = prepare.linear(dl.attention.latent);
                out.attention.wo_b        = prepare.linear(dl.attention.wo_b);
                out.attention.query_norm  = prepare.tensor(dl.attention.query_norm);
                out.attention.latent_norm = prepare.tensor(dl.attention.latent_norm);
                for (std::uint32_t g = 0; g < 8; ++g) {
                    const LinearParameters grp = prepare.linear(dl.attention.wo_a[g]);
                    if (g == 0) {
                        out.attention.wo_a_policy = grp.policy;
                    } else if (grp.policy != out.attention.wo_a_policy) {
                        throw std::invalid_argument("wo_a groups must share one activation policy");
                    }
                    out.attention.wo_a_weights[g] = grp.weight;
                }
                out.moe.router      = prepare.tensor(dl.moe.router);
                out.moe.router_bias = prepare.tensor(dl.moe.router_bias);
                out.moe.shared_w1   = prepare.linear(dl.moe.shared_w1);
                out.moe.shared_w3   = prepare.linear(dl.moe.shared_w3);
                out.moe.shared_w2   = prepare.linear(dl.moe.shared_w2);
                out.moe.bank        = &dbanks[i];
                return out;
            }));
        }
        dp.final_norm      = prepare.tensor(dw.final_norm);
        dp.markov_w1       = prepare.tensor(dw.markov_w1);
        dp.markov_w2       = prepare.tensor(dw.markov_w2);
        dp.confidence_proj = prepare.tensor(dw.confidence_proj);
        dp.rope_window =
            ops::prepare_complex_rope(static_cast<int>(dc.qk_rope_head_dim), dc.rope_theta);
        dspark = std::move(dp);
    }
}

Parameters::~Parameters() = default;

std::uint32_t Parameters::kv_source_for(std::uint32_t layer) const noexcept {
    const auto& c        = model.config().text;
    std::uint32_t result = UINT32_MAX;
    for (const auto l : c.kv_source_layers) {
        if (l <= layer) {
            result = l;
        } else {
            break;
        }
    }
    return result;
}

std::uint32_t Parameters::index_key_owner_for(std::uint32_t layer) const noexcept {
    const auto& c        = model.config().text;
    std::uint32_t result = UINT32_MAX;
    for (const auto l : c.kv_source_layers) {
        if (c.is_index_source(l) && l <= layer) { result = l; }
    }
    return result;
}

std::int32_t Parameters::kv_source_index(std::uint32_t layer) const noexcept {
    return layer < kv_source_idx_.size() ? kv_source_idx_[layer] : -1;
}

std::int32_t Parameters::index_key_owner_index(std::uint32_t layer) const noexcept {
    return layer < index_key_owner_idx_.size() ? index_key_owner_idx_[layer] : -1;
}

std::int32_t Parameters::compressor_state_index(std::uint32_t layer) const noexcept {
    return layer < compressor_state_idx_.size() ? compressor_state_idx_[layer] : -1;
}

} // namespace infernix::models::deepseek_v41::execution
