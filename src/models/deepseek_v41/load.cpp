#include "models/deepseek_v41/load.h"

#include "artifact/binder.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "artifact/views.h"
#include "core/device.h"
#include "core/exl3_format.h"
#include "core/weight_view.h"
#include "models/registry.h"

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace infernix::models::deepseek_v41 {
namespace {

using artifact::ArtifactError;
using artifact::Residency;
using artifact::Shape;

ops::LinearPolicy linear_policy(artifact::ActivationPolicy policy) {
    switch (policy) {
    case artifact::ActivationPolicy::A16Only:
        return ops::LinearPolicy::A16Only;
    case artifact::ActivationPolicy::AllowA8:
        return ops::LinearPolicy::AllowA8;
    case artifact::ActivationPolicy::AllowA4:
        return ops::LinearPolicy::AllowA4;
    }
    throw ArtifactError("unknown activation policy");
}

struct PendingWeight {
    artifact::ParameterReference reference;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

class Bindings {
public:
    explicit Bindings(artifact::Binder& binder, std::size_t base_index = 0)
        : binder_(binder), base_(base_index) {}

    WeightId parameter(std::string name, Shape shape, std::string_view input = {},
                       std::optional<QType> exact_format = {},
                       Residency residency                = Residency::Device) {
        if (ids_.contains(name)) { throw ArtifactError(name + ": duplicate parameter declaration"); }
        PendingWeight pending;
        pending.reference = binder_.parameter(name, std::move(shape), residency, exact_format);
        if (!input.empty()) {
            const auto& use = binder_.use(name, input);
            if (!use.activation_policy) {
                throw ArtifactError(name + "@" + std::string(input) + ": missing activation policy");
            }
            if (!use.auxiliaries.empty()) {
                throw ArtifactError(name + ": DeepSeek weights carry no Use auxiliaries");
            }
            pending.policy = linear_policy(*use.activation_policy);
        }
        const WeightId id{base_ + weights.size()};
        ids_.emplace(std::move(name), id);
        weights.push_back(std::move(pending));
        return id;
    }

    WeightId direct(std::string name, Shape shape, QType format = QType::BF16,
                    Residency residency = Residency::Device) {
        return parameter(std::move(name), std::move(shape), {}, format, residency);
    }

    std::vector<PendingWeight> weights;

private:
    artifact::Binder& binder_;
    std::size_t base_ = 0;
    std::map<std::string, WeightId, std::less<>> ids_;
};

HyperConnectionWeights bind_hc(Bindings& b, const TextConfig& c, const std::string& prefix) {
    const std::uint64_t width = c.residual_width(), rows = (2ULL + c.hc_streams) * c.hc_streams;
    return {b.direct(prefix + "fn", {rows, width}, QType::FP32),
            b.direct(prefix + "base", {rows}, QType::FP32),
            b.direct(prefix + "scale", {3}, QType::FP32)};
}

AttentionWeights bind_attention(Bindings& b, const TextConfig& c, std::uint32_t layer,
                                const std::string& prefix) {
    const std::uint64_t h = c.hidden_size, d = c.head_dim, qr = c.q_lora_rank, orank = c.o_lora_rank,
                        groups = c.o_groups, heads = c.heads, q = c.query_width();
    const std::string mixer = prefix + "mixer_input", p = prefix + "attention/";
    AttentionWeights out;
    out.sink         = b.direct(p + "attn_sink", {heads}, QType::FP32);
    out.query_down   = b.parameter(p + "wq_a", {qr, h}, mixer);
    out.query_norm   = b.direct(p + "q_norm", {qr});
    out.query_up     = b.parameter(p + "wq_b", {q, qr}, p + "query_rank");
    out.latent       = b.parameter(p + "wkv", {d, h}, mixer);
    out.latent_norm  = b.direct(p + "kv_norm", {d});
    if (q / groups > 0 && q % groups == 0) {
        for (std::uint32_t g = 0; g < 8; ++g) {
            out.wo_a[g] = b.parameter(p + "wo_a/" + std::to_string(g),
                                      {orank, q / groups}, p + "attention_groups");
        }
    }
    out.wo_b = b.parameter(p + "wo_b", {h, groups * orank}, p + "attention_output");
    if (c.is_kv_source(layer)) {
        out.compressor_norm = b.direct(p + "compressor/norm", {d});
        out.compressor_wkv  = b.direct(p + "compressor/wkv", {d, h}, QType::FP32);
        if (c.compress_ratios[layer] > 1) {
            out.compressor_wgate = b.direct(p + "compressor/wgate", {d, h}, QType::FP32);
        }
    }
    if (c.is_index_source(layer)) {
        const std::uint64_t ih = c.index_heads, id = c.index_head_dim;
        out.index_query_up = b.parameter(p + "indexer/wq_b", {ih * id, qr}, p + "query_rank");
        if (c.is_kv_source(layer)) {
            out.index_key  = b.direct(p + "indexer/wk", {id, d}, QType::FP32);
            out.index_norm = b.direct(p + "indexer/k_norm", {id});
        }
        out.index_weights = b.direct(p + "indexer/weights_proj", {ih, h}, QType::FP32);
    }
    return out;
}

EngramWeights bind_engram(Bindings& b, const Config& c, const std::string& prefix) {
    const std::uint64_t h = c.text.hidden_size, s = c.text.hc_streams;
    const std::uint64_t n_hash_cols = (c.engram.max_ngram_size - 1) * c.engram.n_heads;
    const std::uint64_t idim = c.engram.head_dim;
    EngramWeights out;
    out.wkv      = b.direct(prefix + "engram/wkv", {h * (s + 1), n_hash_cols * idim}, QType::FP32);
    out.q_weight = b.direct(prefix + "engram/q_weight", {s, h});
    out.k_weight = b.direct(prefix + "engram/k_weight", {s, h});
    return out;
}

MoeWeights bind_moe(Bindings& b, const TextConfig& c, const std::string& prefix, Residency experts) {
    const std::uint64_t h = c.hidden_size, e = c.experts, i = c.moe_intermediate;
    const std::string input = prefix + "ffn_input", p = prefix + "moe/";
    MoeWeights out;
    out.router         = b.direct(p + "router", {e, h}, QType::FP32);
    out.router_bias    = b.direct(p + "router_bias", {e}, QType::FP32);
    out.router_bias_vl = b.direct(p + "router_bias_vl", {e}, QType::FP32);
    out.shared_w1      = b.parameter(p + "shared/w1", {i, h}, input);
    out.shared_w3      = b.parameter(p + "shared/w3", {i, h}, input);
    out.shared_w2      = b.parameter(p + "shared/w2", {h, i}, p + "shared/product");
    out.experts        = b.parameter(p + "experts", {e, h, i}, input, std::nullopt, experts);
    return out;
}

TextWeights bind_text(Bindings& b, const Config& c, Residency experts) {
    const auto& t = c.text;
    const std::uint64_t h = t.hidden_size, v = t.vocab_size;
    TextWeights out;
    out.token_embedding = b.parameter("text/token_embedding", {v, h}, {}, QType::BF16);
    out.final_norm      = b.direct("text/final_norm", {h});
    out.output_head     = b.parameter("text/output_head", {v, h}, "text/final_hidden");
    for (std::uint32_t i = 0; i < t.num_hidden_layers; ++i) {
        const std::string prefix = "text/layers/" + std::to_string(i) + "/";
        BlockWeights block;
        block.attn_hc             = bind_hc(b, t, prefix + "attn_hc/");
        block.ffn_hc              = bind_hc(b, t, prefix + "ffn_hc/");
        block.input_norm          = b.direct(prefix + "input_norm", {h});
        block.post_attention_norm = b.direct(prefix + "post_attention_norm", {h});
        block.attention           = bind_attention(b, t, i, prefix);
        if (t.engram_index(i).has_value()) {
            block.engram = bind_engram(b, c, prefix);
        }
        block.moe = bind_moe(b, t, prefix, experts);
        out.layers.push_back(std::move(block));
    }
    return out;
}

DSparkWeights bind_dspark(Bindings& b, const DSparkConfig& c) {
    const std::uint64_t h = c.hidden_size, d = c.head_dim, qr = c.q_lora_rank,
                        orank = c.o_lora_rank, groups = c.o_groups, heads = c.heads,
                        q = c.query_width(), ir = c.moe_intermediate, e = c.experts,
                        v = c.vocab_size, rank = c.markov_rank, fw = c.feature_width(),
                        rw = c.residual_width(), hc_rows = (2ULL + c.hc_streams) * c.hc_streams;
    DSparkWeights out;
    out.main_proj = b.parameter("dspark/main_proj", {h, fw}, "dspark/target_features");
    out.main_norm = b.direct("dspark/main_norm", {h});
    out.layers.reserve(c.num_hidden_layers);
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        const std::string prefix = "dspark/layers/" + std::to_string(i) + "/";
        DSparkBlockWeights block;
        block.attn_hc = {b.direct(prefix + "attn_hc/fn", {hc_rows, rw}, QType::FP32),
                         b.direct(prefix + "attn_hc/base", {hc_rows}, QType::FP32),
                         b.direct(prefix + "attn_hc/scale", {3}, QType::FP32)};
        block.ffn_hc  = {b.direct(prefix + "ffn_hc/fn", {hc_rows, rw}, QType::FP32),
                         b.direct(prefix + "ffn_hc/base", {hc_rows}, QType::FP32),
                         b.direct(prefix + "ffn_hc/scale", {3}, QType::FP32)};
        block.input_norm          = b.direct(prefix + "input_norm", {h});
        block.post_attention_norm = b.direct(prefix + "post_attention_norm", {h});

        const std::string ap = prefix + "attention/", mixer = prefix + "mixer_input";
        block.attention.sink        = b.direct(ap + "attn_sink", {heads}, QType::FP32);
        block.attention.query_down  = b.parameter(ap + "wq_a", {qr, h}, mixer);
        block.attention.query_norm  = b.direct(ap + "q_norm", {qr});
        block.attention.query_up    = b.parameter(ap + "wq_b", {q, qr}, ap + "query_rank");
        block.attention.latent      = b.parameter(ap + "wkv", {d, h}, mixer);
        block.attention.latent_norm = b.direct(ap + "kv_norm", {d});
        for (std::uint32_t g = 0; g < 8; ++g) {
            block.attention.wo_a[g] = b.parameter(ap + "wo_a/" + std::to_string(g),
                                                  {orank, q / groups}, ap + "attention_groups");
        }
        block.attention.wo_b =
            b.parameter(ap + "wo_b", {h, groups * orank}, ap + "attention_output");

        const std::string mp = prefix + "moe/", ffn_in = prefix + "ffn_input";
        block.moe.router      = b.direct(mp + "router", {e, h}, QType::FP32);
        block.moe.router_bias = b.direct(mp + "router_bias", {e}, QType::FP32);
        block.moe.shared_w1   = b.parameter(mp + "shared/w1", {ir, h}, ffn_in);
        block.moe.shared_w3   = b.parameter(mp + "shared/w3", {ir, h}, ffn_in);
        block.moe.shared_w2   = b.parameter(mp + "shared/w2", {h, ir}, mp + "shared/product");
        // All 3 x 128 DSpark routed experts (4.76 GiB at 3.0 bpw) stay resident in VRAM.
        block.moe.experts =
            b.parameter(mp + "experts", {e, h, ir}, ffn_in, std::nullopt, Residency::Device);
        out.layers.push_back(std::move(block));
    }
    out.final_norm      = b.direct("dspark/final_norm", {h});
    out.markov_w1       = b.direct("dspark/markov_w1", {v, rank});
    out.markov_w2       = b.direct("dspark/markov_w2", {v, rank});
    out.confidence_proj = b.direct("dspark/confidence_proj", {1, h + rank}, QType::FP32);
    return out;
}

FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    const auto resource = [&](std::string_view component, std::string_view role) {
        const auto bytes = binder.host_object(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("text", "tokenizer.json");
    out.tokenizer_config_json  = resource("text", "tokenizer_config.json");
    out.chat_template_jinja    = resource("text", "chat_template.jinja");
    out.generation_config_json = resource("text", "generation_config.json");
    if (config.engram.present) {
        out.engram_hash_meta = resource("text", "engram_hash_meta.bin");
    }
    parse_resources(out, {.vocab_size = config.text.vocab_size});
    return out;
}

const MoeWeights& moe_of(const BlockWeights& block) { return block.moe; }

} // namespace

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    TextWeights weights;
    std::vector<PendingWeight> pending;
    artifact::MaterializationPlan materialization;
    FrontendResources resources;
    InstanceInfo info;
    std::unique_ptr<artifact::Reader> draft_reader;
    std::optional<artifact::MaterializationPlan> draft_materialization;
    std::size_t draft_first = 0;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    return impl_->materialization;
}

std::uint64_t LoadPlan::device_bytes() const {
    return impl_->materialization.device_capacity_bytes +
           (impl_->draft_materialization ? impl_->draft_materialization->device_capacity_bytes : 0);
}

std::uint32_t LoadPlan::public_token_count() const {
    return static_cast<std::uint32_t>(impl_->resources.public_token_count);
}

std::uint64_t LoadPlan::pinned_expert_bytes() const {
    return impl_->materialization.pinned_capacity_bytes;
}

void LoadPlan::set_host_reserve(std::uint64_t reserve_bytes, std::uint64_t later_pinned_bytes) {
    impl_->materialization.host_reserve_bytes = reserve_bytes;
    impl_->materialization.later_pinned_bytes = later_pinned_bytes;
}

bool is_deepseek_v41(const artifact::Reader& reader) {
    const auto& config = reader.directory().component("text").config;
    if (!config.contains("architectures") || !config.contains("model_type")) { return false; }
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1 || !names[0].is_string() ||
        !config.at("model_type").is_string()) {
        return false;
    }
    try {
        return resolve_architecture(names[0].get<std::string>(),
                                    config.at("model_type").get<std::string>()) ==
               Architecture::DeepSeekV41;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    auto out     = std::make_unique<LoadPlan::Impl>();
    out->options = options;
    out->config  = parse_config(reader.directory(), options);
    if (options.dspark() && options.purpose == EnginePurpose::Generation) {
        out->draft_reader  = std::make_unique<artifact::Reader>(options.draft_model);
        out->config.dspark = parse_dspark_config(out->draft_reader->directory(), out->config.text);
    }
    artifact::Binder binder(reader);
    out->resources = bind_resources(binder, out->config);
    Bindings bindings(binder);
    out->weights = bind_text(bindings, out->config,
                             options.stream_experts ? Residency::Streamed : Residency::HostPinned);
    {
        auto& text = out->config.text;
        std::uint64_t stride_sum = 0;
        for (std::uint32_t i = 0; i < text.num_hidden_layers; ++i) {
            const auto id = out->weights.layers[i].moe.experts;
            const auto& parts = bindings.weights.at(id.index).reference.binding.parts;
            if (parts.size() != 1) {
                throw ArtifactError("DeepSeek-V4.1: each routed expert bank must be one parent");
            }
            const auto& tensor = reader.directory().tensor(parts.front().object);
            const auto g = weight_geometry(artifact::parse_format(tensor.format),
                                           artifact::parse_layout(tensor.layout), tensor.shape);
            if (g.layout != QuantLayout::Exl3Expert || !exl3::is_exl3(g.format)) {
                throw ArtifactError("DeepSeek-V4.1: routed experts must be EXL3 expert banks");
            }
            text.expert_frame_stride = std::max(text.expert_frame_stride, g.record_stride);
            stride_sum += g.record_stride;
        }
        text.expert_frame_bytes = (stride_sum + text.num_hidden_layers - 1) /
                                  text.num_hidden_layers;
    }
    out->pending = std::move(bindings.weights);
    if (out->config.dspark) {
        artifact::Binder draft_binder(*out->draft_reader);
        (void)draft_binder.use("text/output_head", "dspark/final_hidden");
        Bindings draft(draft_binder, out->pending.size());
        out->draft_first    = out->pending.size();
        out->weights.dspark = bind_dspark(draft, *out->config.dspark);
        for (std::uint32_t i = 0; i < out->config.dspark->num_hidden_layers; ++i) {
            const auto id = out->weights.dspark->layers[i].moe.experts;
            const auto& parts =
                draft.weights.at(id.index - out->draft_first).reference.binding.parts;
            if (parts.size() != 1) {
                throw ArtifactError("DSpark: each routed expert bank must be one parent");
            }
            const auto& tensor = out->draft_reader->directory().tensor(parts.front().object);
            const auto g = weight_geometry(artifact::parse_format(tensor.format),
                                           artifact::parse_layout(tensor.layout), tensor.shape);
            if (g.layout != QuantLayout::Exl3Expert || !exl3::is_exl3(g.format)) {
                throw ArtifactError("DSpark: routed experts must be EXL3 expert banks");
            }
        }
        for (auto& weight : draft.weights) { out->pending.push_back(std::move(weight)); }
        out->draft_materialization = std::move(draft_binder).finish();
    }
    out->materialization  = std::move(binder).finish();
    out->info.name        = reader.directory().metadata.value(
        "name", std::string(architecture_name(Architecture::DeepSeekV41)));
    out->info.metadata_json   = reader.directory().metadata.dump();
    out->info.provenance_json = reader.directory().provenance.dump();
    out->info.artifact_id     = reader.artifact_id();
    if (out->draft_reader) { out->info.draft_artifact_id = out->draft_reader->artifact_id(); }
    return LoadPlan(std::move(out));
}

Model::Model(Config config, LoadOptions options, TextWeights weights, std::vector<BoundWeight> bound,
             std::vector<ExpertBank> banks, std::vector<ExpertBank> dspark_banks,
             FrontendResources resources, InstanceInfo info,
             artifact::MaterializedArtifact backing,
             std::optional<offload::ExpertStore> expert_store,
             std::optional<artifact::MaterializedArtifact> draft_backing)
    : backing_(std::move(backing)), draft_backing_(std::move(draft_backing)),
      expert_store_(std::move(expert_store)), config_(std::move(config)), options_(options),
      weights_(std::move(weights)), bound_(std::move(bound)), banks_(std::move(banks)),
      dspark_banks_(std::move(dspark_banks)), resources_(std::move(resources)),
      info_(std::move(info)) {}

Model::~Model() = default;

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer) {
    if (!plan.impl_) { throw ArtifactError("load plan was already consumed"); }
    auto data                      = std::move(plan.impl_);
    const artifact::Reader& reader = *data->materialization.source;
    auto backing = artifact::materialize(reader, std::move(data->materialization), device, observer);
    std::optional<artifact::MaterializedArtifact> draft_backing;
    if (data->draft_materialization) {
        draft_backing = artifact::materialize(*data->draft_reader,
                                              std::move(*data->draft_materialization), device,
                                              observer);
    }
    std::vector<BoundWeight> bound;
    bound.reserve(data->pending.size());
    for (std::size_t i = 0; i < data->pending.size(); ++i) {
        auto& item = data->pending[i];
        BoundWeight weight;
        weight.name   = item.reference.name;
        weight.policy = item.policy;
        weight.view   = artifact::bind_view(
            item.reference, draft_backing && i >= data->draft_first ? *draft_backing : backing);
        bound.push_back(std::move(weight));
    }
    std::vector<ExpertBank> banks;
    const auto& c = data->config.text;
    const bool streamed = data->options.stream_experts;
    std::vector<artifact::ObjectHandle> bank_objects;
    std::vector<std::uint64_t> bank_strides;
    std::vector<std::vector<float>> multipliers;
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        const WeightId experts = moe_of(data->weights.layers[i]).experts;
        const auto& view       = bound.at(experts.index).view;
        if (view.parts.size() != 1 || !is_complete_weight(view)) {
            throw ArtifactError(bound.at(experts.index).name + ": an expert bank must be one complete parent");
        }
        ExpertBank bank;
        if (streamed) {
            const auto object  = data->pending.at(experts.index).reference.binding.parts.front().object;
            const auto& parent = *view.parts.front().parent;
            if (parent.geometry.scale_bytes != 0) {
                throw ArtifactError(bound.at(experts.index).name + ": EXL3 expert banks carry no multiplier tail");
            }
            bank.planes = expert_bank_layout(parent.geometry, nullptr);
            bank_objects.push_back(object);
            bank_strides.push_back(bank.planes.record_stride);
            multipliers.emplace_back();
        } else {
            bank.planes = expert_bank_planes(*view.parts.front().parent);
        }
        if (bank.planes.experts != c.experts || bank.planes.hidden != c.hidden_size ||
            bank.planes.intermediate != c.moe_intermediate) {
            throw ArtifactError("expert bank geometry differs from the text config");
        }
        banks.push_back(std::move(bank));
    }
    std::vector<ExpertBank> dspark_banks;
    if (data->weights.dspark && data->config.dspark) {
        const auto& dc = *data->config.dspark;
        dspark_banks.reserve(dc.num_hidden_layers);
        for (std::uint32_t i = 0; i < dc.num_hidden_layers; ++i) {
            const WeightId experts = data->weights.dspark->layers[i].moe.experts;
            const auto& view       = bound.at(experts.index).view;
            if (view.parts.size() != 1 || !is_complete_weight(view)) {
                throw ArtifactError(bound.at(experts.index).name +
                                    ": a DSpark expert bank must be one complete parent");
            }
            const auto& parent = *view.parts.front().parent;
            if (!parent.device) {
                throw ArtifactError(bound.at(experts.index).name +
                                    ": DSpark expert bank must reside in device memory");
            }
            ExpertBank bank;
            bank.planes                = expert_bank_layout(parent.geometry, nullptr);
            bank.planes.device_records = parent.device;
            if (bank.planes.experts != dc.experts || bank.planes.hidden != dc.hidden_size ||
                bank.planes.intermediate != dc.moe_intermediate) {
                throw ArtifactError("DSpark expert bank geometry differs from dspark config");
            }
            dspark_banks.push_back(std::move(bank));
        }
    }
    std::optional<offload::ExpertStore> store;
    if (streamed) {
        store.emplace(backing.stream_source(), bank_objects, std::move(bank_strides), c.experts,
                      std::move(multipliers));
    }
    return std::unique_ptr<Model>(new Model(
        std::move(data->config), data->options, std::move(data->weights), std::move(bound),
        std::move(banks), std::move(dspark_banks), std::move(data->resources),
        std::move(data->info), std::move(backing), std::move(store), std::move(draft_backing)));
}

std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                  DeviceContext& device, const StartupObserver* observer) {
    artifact::Reader reader(path);
    return materialize_model(plan_load(reader, options), device, observer);
}

} // namespace infernix::models::deepseek_v41
