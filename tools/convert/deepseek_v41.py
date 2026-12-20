"""DeepSeek-V4.1-Flash (``DeepseekV41ForCausalLM``) architecture adapter for EXL3 checkpoints.

The text model (0-indexed layers): token embedding; per layer four mHC residual streams, an
attention block with a sliding window of 128 raw KV entries plus (on layers whose compress ratio is
nonzero) shared compressed KV produced by a softmax-gated compressor and indexed by a small FP4
indexer, and an MoE with 384 routed EXL3 experts (top-6, sqrtsoftplus routing) plus one shared
SwiGLU expert; two layers (1 and 14) also add an Engram n-gram table from the external FP8 shards.
Every EXL3 linear is imported bit-exactly into ``exl3_mul1_v1`` (``Exl3Matrix``) and each layer's
routed experts into one ``exl3_expert_mul1_v1`` bank (``Exl3ExpertBank``).

The checkpoint is Mia-AiLab's 2.5 bpw EXL3 export; the Engram tables are the official
``deepseek-ai/DeepSeek-V4.1-Flash-1214`` shards 47/48 (``--engram-dir`` / sibling files). The vision
tower and the DSpark MTP layers are stored in the checkpoint; this adapter records the text model
and the Engram table geometry (a separate component) first.
"""

from __future__ import annotations

import json
import os
import struct
from math import prod
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from .config_values import _f32, _fixed, _positive
from .model import Model, Parameter
from .resources import token_domain
from .sources.exl3_sources import Exl3ExpertBank, Exl3Matrix, import_exl3_expert_bank, import_exl3_matrix
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURES = ("DeepseekV41ForCausalLM",)


def is_deepseek_v41(config: Mapping) -> bool:
    architectures = config.get("architectures")
    return isinstance(architectures, list) and any(a in ARCHITECTURES for a in architectures)


def _source_eos(source: dict, raw: dict) -> list[int]:
    value = raw.get("eos_token_id", source.get("eos_token_id"))
    if isinstance(value, list):
        values = value
    elif type(value) is int:
        values = [value]
    else:
        raise ValueError("deepseek_v41: eos_token_id must be an integer or list")
    if not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError("deepseek_v41: eos_token_id must hold token ids")
    return list(values)


def text_config(source: dict) -> dict:
    architectures = source.get("architectures")
    if (not isinstance(architectures, list) or len(architectures) != 1
            or architectures[0] not in ARCHITECTURES):
        raise ValueError(f"unsupported DeepSeek-V4.1 architecture {architectures!r}")
    raw = source.get("text_config")
    if not isinstance(raw, dict):
        raise ValueError("deepseek_v41: config.json has no text_config")
    _fixed(raw, "hidden_act", "silu", "text")
    _fixed(raw, "attention_bias", False, "text")
    _fixed(raw, "attention_dropout", 0.0, "text")
    _fixed(raw, "tie_word_embeddings", False, "text")
    _fixed(raw, "scoring_func", "sqrtsoftplus", "text")
    _fixed(raw, "topk_method", "noaux_tc", "text")
    _fixed(raw, "norm_topk_prob", True, "text")
    _fixed(raw, "n_shared_experts", 1, "text")
    _fixed(raw, "num_key_value_heads", 1, "text")
    result = {"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41_text"}
    for key in (
        "vocab_size", "hidden_size", "moe_intermediate_size", "num_hidden_layers",
        "num_attention_heads", "head_dim", "q_lora_rank", "o_lora_rank", "o_groups",
        "n_routed_experts", "num_experts_per_tok", "max_position_embeddings",
    ):
        result[key] = _positive(raw.get(key), "text." + key)
    result["tie_word_embeddings"] = False
    result["qk_rope_head_dim"] = _positive(raw.get("qk_rope_head_dim", raw.get("rope_head_dim")),
                                           "text.qk_rope_head_dim")
    if result["qk_rope_head_dim"] > result["head_dim"]:
        raise ValueError("text.qk_rope_head_dim exceeds head_dim")
    for key in ("rms_norm_eps", "swiglu_limit", "routed_scaling_factor", "rope_theta",
                "compress_rope_theta", "hc_eps"):
        result[key] = _f32(raw.get(key), "text." + key)
    result["rope_theta"] = _f32(raw.get("rope_theta", 10_000.0), "text.rope_theta")
    result["compress_rope_theta"] = _f32(raw.get("compress_rope_theta", 160_000.0),
                                         "text.compress_rope_theta")
    scaling = raw.get("rope_scaling")
    if scaling is not None:
        if not isinstance(scaling, dict) or scaling.get("rope_type") not in ("yarn", "default"):
            raise ValueError("text.rope_scaling must be a YaRN/default object")
        rope = {"rope_type": scaling["rope_type"]}
        if scaling["rope_type"] == "yarn":
            rope["factor"] = _f32(scaling.get("factor"), "text.rope_scaling.factor")
            rope["beta_fast"] = _f32(scaling.get("beta_fast"), "text.rope_scaling.beta_fast")
            rope["beta_slow"] = _f32(scaling.get("beta_slow"), "text.rope_scaling.beta_slow")
            rope["original_max_position_embeddings"] = _positive(
                scaling.get("original_max_position_embeddings"),
                "text.rope_scaling.original_max_position_embeddings")
        result["rope_scaling"] = rope
    else:
        result["rope_scaling"] = {"rope_type": "default"}

    result["sliding_window"] = _positive(raw.get("sliding_window"), "text.sliding_window")
    layers = result["num_hidden_layers"]
    nextn = int(raw.get("num_nextn_predict_layers", 0))
    ratios = raw.get("compress_ratios")
    # The checkpoint's array covers the backbone followed by the MTP layers' own entries.
    if (not isinstance(ratios, list) or len(ratios) < layers
            or len(ratios) != layers + nextn
            or any(type(v) is not int or v < 0 for v in ratios)):
        raise ValueError(
            "text.compress_ratios must hold one nonnegative integer per backbone and MTP layer")
    result["compress_ratios"] = [int(v) for v in ratios[:layers]]
    kv_sources = raw.get("kv_source_layer_ids", raw.get("kv_source_layers"))
    index_sources = raw.get("index_source_layer_ids", raw.get("index_source_layers"))
    for label, values in (("kv_source_layer_ids", kv_sources), ("index_source_layer_ids", index_sources)):
        if (not isinstance(values, list) or any(type(v) is not int or not 0 <= v < layers for v in values)
                or len(set(values)) != len(values) or values != sorted(values)):
            raise ValueError(f"text.{label} must be an ascending list of layer ids")
    if not kv_sources:
        raise ValueError("text.kv_source_layer_ids must not be empty")
    if any(result["compress_ratios"][i] <= 0 for i in kv_sources):
        raise ValueError("every kv source layer needs a positive compress ratio")
    if any(result["compress_ratios"][i] <= 0 for i in index_sources):
        raise ValueError("every index source layer needs a positive compress ratio")
    result["kv_source_layers"] = list(kv_sources)
    result["index_source_layers"] = list(index_sources)
    result["index_n_heads"] = _positive(raw.get("index_n_heads"), "text.index_n_heads")
    result["index_head_dim"] = _positive(raw.get("index_head_dim"), "text.index_head_dim")
    result["index_topk"] = _positive(raw.get("index_topk"), "text.index_topk")
    candidate = raw.get("candidate_source_layer_id",
                        raw.get("candidate_source_layer", -1))
    result["candidate_source_layer"] = int(candidate)
    if result["candidate_source_layer"] >= 0:
        if not 0 <= result["candidate_source_layer"] < layers:
            raise ValueError("text.candidate_source_layer is outside the layer range")
        result["candidate_topk_blocks"] = _positive(raw.get("candidate_topk_blocks"),
                                                    "text.candidate_topk_blocks")
        result["candidate_block_size"] = _positive(raw.get("candidate_block_size"),
                                                   "text.candidate_block_size")
    else:
        result["candidate_topk_blocks"] = int(raw.get("candidate_topk_blocks", 0))
        result["candidate_block_size"] = int(raw.get("candidate_block_size", 0))

    result["hc_mult"] = _positive(raw.get("hc_mult"), "text.hc_mult")
    result["hc_sinkhorn_iters"] = _positive(raw.get("hc_sinkhorn_iters"), "text.hc_sinkhorn_iters")
    if result["hc_mult"] < 2:
        raise ValueError("text.hc_mult must exceed 1")

    engram_layers = raw.get("engram_layer_ids", [])
    engram_rows = raw.get("engram_num_embeddings", [])
    if (not isinstance(engram_layers, list) or not isinstance(engram_rows, list)
            or len(engram_layers) != len(engram_rows)
            or any(type(v) is not int or not 0 <= v < layers for v in engram_layers)
            or len(set(engram_layers)) != len(engram_layers)
            or any(type(v) is not int or v <= 0 for v in engram_rows)):
        raise ValueError("deepseek_v41: engram layer ids and num_embeddings disagree")
    result["engram_layer_ids"] = list(engram_layers)
    result["engram_num_embeddings"] = list(engram_rows)
    if engram_layers:
        result["engram_max_ngram_size"] = _positive(raw.get("engram_max_ngram_size"),
                                                    "text.engram_max_ngram_size")
        result["engram_vocab_size"] = _positive(raw.get("engram_vocab_size"), "text.engram_vocab_size")
        result["engram_n_heads"] = _positive(raw.get("engram_n_heads"), "text.engram_n_heads")
        result["engram_head_dim"] = _positive(raw.get("engram_head_dim"), "text.engram_head_dim")
        pad = raw.get("engram_pad_token_id", raw.get("engram_pad_id"))
        if type(pad) is not int or pad < 0:
            raise ValueError("text.engram_pad_id: expected a nonnegative integer")
        result["engram_pad_id"] = pad
        result["engram_compressed_vocab_size"] = _positive(raw.get("engram_compressed_vocab_size"),
                                                           "text.engram_compressed_vocab_size")
        if result["engram_max_ngram_size"] < 2:
            raise ValueError("text.engram_max_ngram_size must be at least 2")
        if result["engram_pad_id"] >= result["vocab_size"]:
            raise ValueError("text.engram_pad_id is outside the vocabulary")
    result["num_nextn_predict_layers"] = int(raw.get("num_nextn_predict_layers", 0))
    for key in ("dspark_block_size", "dspark_noise_token_id", "dspark_target_layer_ids",
                "dspark_markov_rank", "dspark_n_routed_experts", "dspark_num_experts_per_tok"):
        if key in raw:
            result[key] = raw[key]
    result["eos_token_id"] = _source_eos(source, raw)
    if any(v >= result["vocab_size"] for v in result["eos_token_id"]):
        raise ValueError("deepseek_v41: eos_token_id exceeds the vocabulary")
    return result


def engram_config(config: dict) -> dict:
    """The Engram table component record (geometry and hash layout inputs)."""

    if not config["engram_layer_ids"]:
        return {}
    return {
        "model_type": "deepseek_v41_engram",
        "layer_ids": list(config["engram_layer_ids"]),
        "num_embeddings": list(config["engram_num_embeddings"]),
        "max_ngram_size": config["engram_max_ngram_size"],
        "vocab_size": config["engram_vocab_size"],
        "n_heads": config["engram_n_heads"],
        "head_dim": config["engram_head_dim"],
        "pad_token_id": config["engram_pad_id"],
        "compressed_vocab_size": config["engram_compressed_vocab_size"],
        "block_size": 32,
        "format": "fp8_e4m3fn_block32_ue8m0",
    }


def dspark_config(source: dict, target: dict) -> dict:
    """The DSpark MTP drafter component record checked against its DeepSeek-V4.1 target."""

    raw = source.get("text_config")
    if not isinstance(raw, dict):
        raise ValueError("deepseek_v41 dspark: config.json has no text_config")
    layers = target["num_hidden_layers"]
    nextn = _positive(raw.get("num_nextn_predict_layers"), "dspark.num_nextn_predict_layers")
    ratios = raw.get("compress_ratios")
    if not isinstance(ratios, list) or len(ratios) != layers + nextn or any(
        int(v) != 0 for v in ratios[layers:]
    ):
        raise ValueError("dspark: every MTP layer must have compress_ratio == 0")
    block_size = _positive(raw.get("dspark_block_size"), "dspark.block_size")
    noise_id = raw.get("dspark_noise_token_id")
    if type(noise_id) is not int or not 0 <= noise_id < target["vocab_size"]:
        raise ValueError("dspark.noise_token_id is outside the target vocabulary")
    taps = raw.get("dspark_target_layer_ids")
    if (not isinstance(taps, list) or not taps
            or any(type(v) is not int or not 0 <= v < layers for v in taps)
            or len(set(taps)) != len(taps) or taps != sorted(taps)):
        raise ValueError("dspark.target_layer_ids must be a non-empty ascending list of target layers")
    markov_rank = _positive(raw.get("dspark_markov_rank"), "dspark.markov_rank")
    n_experts = _positive(raw.get("dspark_n_routed_experts"), "dspark.n_routed_experts")
    top_k = _positive(raw.get("dspark_num_experts_per_tok"), "dspark.num_experts_per_tok")
    if top_k > n_experts:
        raise ValueError("dspark.num_experts_per_tok exceeds dspark.n_routed_experts")
    return {
        "model_type": "deepseek_v41_dspark",
        "num_hidden_layers": nextn,
        "hidden_size": target["hidden_size"],
        "vocab_size": target["vocab_size"],
        "moe_intermediate_size": target["moe_intermediate_size"],
        "num_attention_heads": target["num_attention_heads"],
        "head_dim": target["head_dim"],
        "qk_rope_head_dim": target["qk_rope_head_dim"],
        "q_lora_rank": target["q_lora_rank"],
        "o_lora_rank": target["o_lora_rank"],
        "o_groups": target["o_groups"],
        "sliding_window": target["sliding_window"],
        "hc_mult": target["hc_mult"],
        "hc_sinkhorn_iters": target["hc_sinkhorn_iters"],
        "rms_norm_eps": target["rms_norm_eps"],
        "swiglu_limit": target["swiglu_limit"],
        "routed_scaling_factor": target["routed_scaling_factor"],
        "hc_eps": target["hc_eps"],
        "rope_theta": target["rope_theta"],
        "rope_scaling": dict(target["rope_scaling"]),
        "block_size": block_size,
        "noise_token_id": noise_id,
        "target_layer_ids": list(taps),
        "markov_rank": markov_rank,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
    }


class _Builder:
    """Names the logical text parameters from one EXL3 checkpoint (no packing groups)."""

    def __init__(self, model: Model):
        self.model = model

    def direct(self, name: str, store: SafetensorsSource, source_name: str, shape,
               *, direct: str = "bf16", offset: int = 0, source_shape=None):
        shape = tuple(shape)
        original = shape if source_shape is None else tuple(source_shape)
        source = tensor_source(store, source_name, shape, offset=offset, source_shape=original)
        self.model.add(Parameter(name, shape, source, None, (), direct,
                                 residency=name.split("/", 1)[0]))

    def exl3(self, name: str, store: SafetensorsSource, prefix: str, shape, *, input_name: str):
        shape = tuple(shape)
        source = Exl3Matrix(store, prefix, shape)
        self.model.add(Parameter(name, shape, source, None, (input_name,), source.format.name,
                                 residency=name.split("/", 1)[0]))

    def expert_bank(self, name: str, store: SafetensorsSource, prefix: str, shape, *, input_name: str):
        shape = tuple(shape)
        source = Exl3ExpertBank(store, prefix, shape)
        self.model.add(Parameter(name, shape, source, None, (input_name,), source.format.name,
                                 residency=name.split("/", 1)[0]))

    def hyper_connection(self, prefix: str, source_prefix: str, store: SafetensorsSource, config: dict):
        rows = (2 + config["hc_mult"]) * config["hc_mult"]
        width = config["hc_mult"] * config["hidden_size"]
        self.direct(prefix + "fn", store, source_prefix + "_fn", (rows, width), direct="fp32")
        self.direct(prefix + "base", store, source_prefix + "_base", (rows,), direct="fp32")
        self.direct(prefix + "scale", store, source_prefix + "_scale", (3,), direct="fp32")

    def attention(self, index: int, store: SafetensorsSource, config: dict):
        h = config["hidden_size"]
        heads = config["num_attention_heads"]
        d = config["head_dim"]
        q_rank = config["q_lora_rank"]
        o_rank = config["o_lora_rank"]
        groups = config["o_groups"]
        sp = f"layers.{index}.attn."
        prefix = f"text/layers/{index}/attention/"
        mixer = f"text/layers/{index}/mixer_input"
        if heads * d % groups:
            raise ValueError("attention heads*head_dim must be divisible by o_groups")
        self.direct(prefix + "attn_sink", store, sp + "attn_sink", (heads,), direct="fp32")
        self.exl3(prefix + "wq_a", store, sp + "wq_a", (q_rank, h), input_name=mixer)
        self.direct(prefix + "q_norm", store, sp + "q_norm.weight", (q_rank,))
        self.exl3(prefix + "wq_b", store, sp + "wq_b", (heads * d, q_rank),
                  input_name=prefix + "query_rank")
        self.exl3(prefix + "wkv", store, sp + "wkv", (d, h), input_name=mixer)
        self.direct(prefix + "kv_norm", store, sp + "kv_norm.weight", (d,))
        for g in range(groups):
            self.exl3(prefix + f"wo_a/{g}", store, sp + f"wo_a.slice.{g}",
                      (o_rank, (heads * d) // groups), input_name=prefix + "attention_groups")
        self.exl3(prefix + "wo_b", store, sp + "wo_b", (h, groups * o_rank),
                  input_name=prefix + "attention_output")
        ratio = config["compress_ratios"][index]
        if index in config["kv_source_layers"]:
            self.direct(prefix + "compressor/norm", store, sp + "compressor.norm.weight", (d,))
            self.direct(prefix + "compressor/wkv", store, sp + "compressor.wkv.weight", (d, h),
                        direct="fp32")
            if ratio > 1:
                self.direct(prefix + "compressor/wgate", store, sp + "compressor.wgate.weight",
                            (d, h), direct="fp32")
        if index in config["index_source_layers"]:
            ih, idim = config["index_n_heads"], config["index_head_dim"]
            self.exl3(prefix + "indexer/wq_b", store, sp + "indexer.wq_b",
                      (ih * idim, q_rank), input_name=prefix + "query_rank")
            if index in config["kv_source_layers"]:
                self.direct(prefix + "indexer/wk", store, sp + "indexer.wk.weight", (idim, d),
                            direct="fp32")
                self.direct(prefix + "indexer/k_norm", store, sp + "indexer.k_norm.weight", (idim,))
            self.direct(prefix + "indexer/weights_proj", store, sp + "indexer.weights_proj.weight",
                        (ih, h), direct="fp32")

    def engram(self, index: int, store: SafetensorsSource, config: dict):
        h = config["hidden_size"]
        n_hash_cols = (config["engram_max_ngram_size"] - 1) * config["engram_n_heads"]
        idim = config["engram_head_dim"]
        rows = h * (config["hc_mult"] + 1)
        sp = f"layers.{index}.engram."
        prefix = f"text/layers/{index}/engram/"
        self.direct(prefix + "wkv", store, sp + "wkv.weight", (rows, n_hash_cols * idim),
                    direct="fp32")
        self.direct(prefix + "q_weight", store, sp + "q_weight",
                    (config["hc_mult"], h))
        self.direct(prefix + "k_weight", store, sp + "k_weight",
                    (config["hc_mult"], h))

    def moe(self, index: int, store: SafetensorsSource, config: dict):
        h = config["hidden_size"]
        ir = config["moe_intermediate_size"]
        e = config["n_routed_experts"]
        sp = f"layers.{index}.ffn."
        prefix = f"text/layers/{index}/moe/"
        ffn_input = f"text/layers/{index}/ffn_input"
        self.direct(prefix + "router", store, sp + "gate.weight", (e, h), direct="fp32")
        self.direct(prefix + "router_bias", store, sp + "gate.bias", (e,), direct="fp32")
        self.direct(prefix + "router_bias_vl", store, sp + "gate.bias_vl", (e,), direct="fp32")
        self.exl3(prefix + "shared/w1", store, sp + "shared_experts.w1", (ir, h),
                  input_name=ffn_input)
        self.exl3(prefix + "shared/w3", store, sp + "shared_experts.w3", (ir, h),
                  input_name=ffn_input)
        self.exl3(prefix + "shared/w2", store, sp + "shared_experts.w2", (h, ir),
                  input_name=prefix + "shared/product")
        self.expert_bank(prefix + "experts", store, sp + "experts.", (e, h, ir),
                         input_name=ffn_input)

    def block(self, index: int, store: SafetensorsSource, config: dict):
        h = config["hidden_size"]
        prefix = f"text/layers/{index}/"
        sp = f"layers.{index}."
        self.hyper_connection(prefix + "attn_hc/", sp + "hc_attn", store, config)
        self.hyper_connection(prefix + "ffn_hc/", sp + "hc_ffn", store, config)
        self.direct(prefix + "input_norm", store, sp + "attn_norm.weight", (h,))
        self.direct(prefix + "post_attention_norm", store, sp + "ffn_norm.weight", (h,))
        self.attention(index, store, config)
        if index in config["engram_layer_ids"]:
            self.engram(index, store, config)
        self.moe(index, store, config)

    def dspark(self, store: SafetensorsSource, config: dict):
        h = config["hidden_size"]
        v = config["vocab_size"]
        heads = config["num_attention_heads"]
        d = config["head_dim"]
        q_rank = config["q_lora_rank"]
        o_rank = config["o_lora_rank"]
        groups = config["o_groups"]
        ir = config["moe_intermediate_size"]
        e = config["n_routed_experts"]
        taps = len(config["target_layer_ids"])
        rank = config["markov_rank"]
        stages = config["num_hidden_layers"]
        if heads * d % groups:
            raise ValueError("dspark: heads*head_dim must be divisible by o_groups")

        self.exl3("dspark/main_proj", store, "mtp.0.main_proj", (h, taps * h),
                  input_name="dspark/target_features")
        self.direct("dspark/main_norm", store, "mtp.0.main_norm.weight", (h,))

        for stage in range(stages):
            prefix = f"dspark/layers/{stage}/"
            sp = f"mtp.{stage}."
            self.hyper_connection(prefix + "attn_hc/", sp + "hc_attn", store, config)
            self.hyper_connection(prefix + "ffn_hc/", sp + "hc_ffn", store, config)
            self.direct(prefix + "input_norm", store, sp + "attn_norm.weight", (h,))
            self.direct(prefix + "post_attention_norm", store, sp + "ffn_norm.weight", (h,))

            ap = prefix + "attention/"
            asp = sp + "attn."
            mixer = prefix + "mixer_input"
            self.direct(ap + "attn_sink", store, asp + "attn_sink", (heads,), direct="fp32")
            self.exl3(ap + "wq_a", store, asp + "wq_a", (q_rank, h), input_name=mixer)
            self.direct(ap + "q_norm", store, asp + "q_norm.weight", (q_rank,))
            self.exl3(ap + "wq_b", store, asp + "wq_b", (heads * d, q_rank),
                      input_name=ap + "query_rank")
            self.exl3(ap + "wkv", store, asp + "wkv", (d, h), input_name=mixer)
            self.direct(ap + "kv_norm", store, asp + "kv_norm.weight", (d,))
            for g in range(groups):
                self.exl3(ap + f"wo_a/{g}", store, asp + f"wo_a.slice.{g}",
                          (o_rank, (heads * d) // groups), input_name=ap + "attention_groups")
            self.exl3(ap + "wo_b", store, asp + "wo_b", (h, groups * o_rank),
                      input_name=ap + "attention_output")

            mp = prefix + "moe/"
            msp = sp + "ffn."
            ffn_input = prefix + "ffn_input"
            self.direct(mp + "router", store, msp + "gate.weight", (e, h), direct="fp32")
            self.direct(mp + "router_bias", store, msp + "gate.bias", (e,), direct="fp32")
            self.exl3(mp + "shared/w1", store, msp + "shared_experts.w1", (ir, h),
                      input_name=ffn_input)
            self.exl3(mp + "shared/w3", store, msp + "shared_experts.w3", (ir, h),
                      input_name=ffn_input)
            self.exl3(mp + "shared/w2", store, msp + "shared_experts.w2", (h, ir),
                      input_name=mp + "shared/product")
            self.expert_bank(mp + "experts", store, msp + "experts.", (e, h, ir),
                             input_name=ffn_input)

        last_sp = f"mtp.{stages - 1}."
        self.direct("dspark/final_norm", store, last_sp + "norm.weight", (h,))
        self.direct("dspark/markov_w1", store, last_sp + "markov_head.markov_w1.weight", (v, rank))
        self.direct("dspark/markov_w2", store, last_sp + "markov_head.markov_w2.weight", (v, rank))
        self.direct("dspark/confidence_proj", store, last_sp + "confidence_head.proj.weight",
                    (1, h + rank), direct="fp32")


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def _next_prime(start: int, seen: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen:
        candidate += 1
    return candidate


def _compressed_token_map(config: dict, tokenizer_json: bytes) -> tuple[list[int], int]:
    """The reference tokenizer normalization: decode each token, normalize text alike tokens to one id."""
    from tokenizers import Regex, Tokenizer, normalizers

    tokenizer = Tokenizer.from_str(tokenizer_json.decode("utf-8"))
    vocab = tokenizer.get_vocab_size(True)
    if vocab != config["vocab_size"]:
        raise ValueError(
            f"deepseek_v41: tokenizer has {vocab} tokens, config expects {config['vocab_size']}")
    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    key_to_new: dict[str, int] = {}
    lookup: list[int] = []
    for token_id in range(vocab):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tokenizer.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup.append(new_id)
    return lookup, len(key_to_new)


def _engram_hash_meta(config: dict, tokenizer_json: bytes) -> bytes:
    """Serialize the runtime ``INFXENGM`` Engram hash metadata (engram.cpp)."""

    layer_ids = config["engram_layer_ids"]
    if not layer_ids:
        return b""
    max_ngram_size = config["engram_max_ngram_size"]
    n_heads = config["engram_n_heads"]
    n_hash_cols = (max_ngram_size - 1) * n_heads
    token_map, compressed_vocab = _compressed_token_map(config, tokenizer_json)
    if compressed_vocab != config["engram_compressed_vocab_size"]:
        raise ValueError(
            f"deepseek_v41: tokenizer compresses to {compressed_vocab} token ids, "
            f"config expects {config['engram_compressed_vocab_size']}")
    pad_id = token_map[config["engram_pad_id"]]
    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // compressed_vocab) // 2)
    multipliers: list[int] = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(0, bound, size=max_ngram_size, dtype=np.int64)
        multipliers.extend(int(v) for v in (values * 2 + 1))
    primes: list[int] = []
    seen: set[int] = set()
    per_layer_sizes: list[list[int]] = []
    for _ in layer_ids:
        sizes: list[int] = []
        for _ in range(max_ngram_size - 1):
            current = config["engram_vocab_size"] - 1
            for _ in range(n_heads):
                current = _next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
        primes.extend(sizes)
        per_layer_sizes.extend(sizes)
    offsets: list[int] = []
    for index in range(len(layer_ids)):
        sizes = per_layer_sizes[index * n_hash_cols:(index + 1) * n_hash_cols]
        partial = 0
        for size in sizes:
            offsets.append(partial)
            partial += size
    header = struct.pack(
        "<8sIIIIIIII", b"INFXENGM", 1, config["vocab_size"], len(layer_ids),
        max_ngram_size, n_heads, compressed_vocab, pad_id, n_hash_cols)
    return (
        header
        + np.asarray(config["engram_num_embeddings"], dtype="<u8").tobytes()
        + np.asarray(token_map, dtype="<u4").tobytes()
        + np.asarray(multipliers, dtype="<u8").tobytes()
        + np.asarray(primes, dtype="<u8").tobytes()
        + np.asarray(offsets, dtype="<u8").tobytes()
    )


def _engram_volume_header(config: dict) -> tuple[bytes, list[int]]:
    layer_ids = config["engram_layer_ids"]
    if not 1 <= len(layer_ids) <= 8:
        raise ValueError("deepseek_v41: the Engram volume supports one to eight layers")
    head_dim = config["engram_head_dim"]
    block_size = 32
    if head_dim != 256:
        raise ValueError("deepseek_v41: the Engram volume requires head_dim 256")
    record_bytes = head_dim + head_dim // block_size
    rows = [int(v) for v in config["engram_num_embeddings"]]
    offsets: list[int] = []
    cursor = 256
    for count in rows:
        offsets.append(cursor)
        cursor += count * record_bytes
    header = struct.pack("<8sIIII", b"INFXENGV", 1, len(layer_ids), head_dim, block_size)
    header += struct.pack("<8Q", *(rows + [0] * (8 - len(rows))))
    header += struct.pack("<8Q", *(offsets + [0] * (8 - len(offsets))))
    return header.ljust(256, b"\0"), offsets


def _locate_engram_tensors(config: dict, directory: Path) -> dict[str, dict]:
    """Locate the official Engram tensor rows in the safetensors shards of ``directory``."""

    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"deepseek_v41: Engram source directory {directory} does not exist")
    wanted: set[str] = set()
    for layer in config["engram_layer_ids"]:
        wanted.add(f"layers.{layer}.engram.embed.weight")
        wanted.add(f"layers.{layer}.engram.embed.scale")
    found: dict[str, dict] = {}
    for path in sorted(directory.glob("*.safetensors")):
        with SafetensorsSource(path) as store:
            for name in sorted(wanted):
                if not store.has(name):
                    continue
                if name in found:
                    raise ValueError(f"deepseek_v41: Engram tensor {name} appears in two shards")
                info = store.describe(name)
                found[name] = {
                    "path": info.file, "offset": info.offset, "bytes": info.bytes,
                    "dtype": info.dtype, "shape": info.shape,
                }
    missing = sorted(wanted - found.keys())
    if missing:
        raise FileNotFoundError(
            f"deepseek_v41: missing Engram tensors {missing[:2]} in {directory} "
            "(provide the official DeepSeek-V4.1 Flash shards)")
    return found


def engram_volume_sources(config: dict, directory: Path) -> list[Path]:
    located = _locate_engram_tensors(config, directory)
    return sorted({entry["path"] for entry in located.values()})


def write_engram_volume(config: dict, directory: Path, path: Path, *, progress=None) -> dict:
    """Write the mmap-able ``INFXENGV`` Engram table volume from the official FP8/E8M0 shards."""

    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Engram volume already exists: {path}")
    layer_ids = config["engram_layer_ids"]
    head_dim = config["engram_head_dim"]
    block_size = 32
    blocks = head_dim // block_size
    record_bytes = head_dim + blocks
    located = _locate_engram_tensors(config, directory)
    header, offsets = _engram_volume_header(config)
    temporary = path.with_name(path.name + ".tmp")
    chunk_rows = 16384
    written_rows = 0
    try:
        with temporary.open("xb") as output:
            output.write(header)
            for index, layer in enumerate(layer_ids):
                if progress is not None:
                    progress(index, len(layer_ids))
                weight = located[f"layers.{layer}.engram.embed.weight"]
                scale = located[f"layers.{layer}.engram.embed.scale"]
                rows = config["engram_num_embeddings"][index]
                if (weight["dtype"] != "F8_E4M3" or weight["shape"] != (rows, head_dim)
                        or weight["bytes"] != rows * head_dim):
                    raise ValueError(f"layers.{layer}.engram.embed.weight: unexpected tensor geometry")
                if (scale["dtype"] != "F8_E8M0" or scale["shape"] != (rows, blocks)
                        or scale["bytes"] != rows * blocks):
                    raise ValueError(f"layers.{layer}.engram.embed.scale: unexpected tensor geometry")
                if output.tell() != offsets[index]:
                    raise ValueError("Engram volume offset ordering is inconsistent")
                weight_fd = os.open(weight["path"], os.O_RDONLY)
                try:
                    scale_fd = os.open(scale["path"], os.O_RDONLY)
                    try:
                        for begin in range(0, rows, chunk_rows):
                            count = min(chunk_rows, rows - begin)
                            raw_weight = os.pread(weight_fd, count * head_dim,
                                                  weight["offset"] + begin * head_dim)
                            raw_scale = os.pread(scale_fd, count * blocks,
                                                 scale["offset"] + begin * blocks)
                            if (len(raw_weight) != count * head_dim
                                    or len(raw_scale) != count * blocks):
                                raise ValueError("short read from an Engram shard")
                            records = np.empty((count, record_bytes), dtype=np.uint8)
                            records[:, :head_dim] = np.frombuffer(
                                raw_weight, dtype=np.uint8).reshape(count, head_dim)
                            records[:, head_dim:] = np.frombuffer(
                                raw_scale, dtype=np.uint8).reshape(count, blocks)
                            output.write(records.tobytes())
                            written_rows += count
                    finally:
                        os.close(scale_fd)
                finally:
                    os.close(weight_fd)
        expected = offsets[-1] + int(config["engram_num_embeddings"][-1]) * record_bytes
        if temporary.stat().st_size != expected:
            raise ValueError("Engram volume size differs from its geometry")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"layers": len(layer_ids), "rows": written_rows, "bytes": expected}


def _resources(base: SafetensorsSource, config: dict,
               overrides: Mapping[str, str | Path] | None) -> tuple[dict, dict, int, tuple[int, ...]]:
    """Token-domain resources plus the synthesized generation_config.json (DeepSeek ships none).

    The engine's tokenizer loader reads ``eos_token_id`` from generation_config.json; the
    checkpoint keeps it in config.json, so the artifact carries ``{"eos_token_id": [...]}`` as the
    generation config resource. The Engram hash metadata derives from the same tokenizer."""

    overrides = {} if overrides is None else dict(overrides)
    allowed = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
    if overrides.keys() - allowed:
        raise ValueError(f"resource overrides have no selected consumer: {sorted(overrides.keys()-allowed)}")
    root = base.root
    refs: dict[str, str] = {}
    payloads: dict[str, bytes] = {}
    parsed: dict[str, dict] = {}
    for role in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        path = Path(overrides[role]) if role in overrides else root / role
        if not path.is_file():
            raise FileNotFoundError(f"deepseek_v41: missing {path}")
        data = path.read_bytes()
        object_id = f"resource/text/{role}"
        refs[role] = object_id
        payloads[object_id] = data
        if role.endswith(".json"):
            parsed[role] = json.loads(data.decode("utf-8"))
    generation = json.dumps({"eos_token_id": list(config["eos_token_id"])}, indent=2).encode() + b"\n"
    refs["generation_config.json"] = "resource/text/generation_config.json"
    payloads["resource/text/generation_config.json"] = generation
    if config["engram_layer_ids"]:
        meta = _engram_hash_meta(config, payloads[refs["tokenizer.json"]])
        refs["engram_hash_meta.bin"] = "resource/text/engram_hash_meta.bin"
        payloads["resource/text/engram_hash_meta.bin"] = meta
    count, special = token_domain(parsed["tokenizer.json"], parsed["tokenizer_config.json"],
                                  config["vocab_size"])
    return refs, payloads, count, special


def build_model(base: SafetensorsSource, *, components: tuple[str, ...] = ("text",),
                resource_overrides: Mapping[str, str | Path] | None = None) -> Model:
    """The DeepSeek-V4.1 text model (plus the Engram table geometry component) of an EXL3 checkpoint."""

    selected = set(components)
    if "text" not in selected or not selected <= {"text", "engram"}:
        raise ValueError("DeepSeek-V4.1 converts the text component and the Engram table record")
    config = text_config(base.config)
    refs, resources, count, special = _resources(base, config, resource_overrides)
    components_record = {"text": {"config": config, "resources": refs}}
    engram = engram_config(config)
    if engram:
        components_record["engram"] = {"config": engram, "target": "text"}
    model = Model(components_record, resources=resources, token_count=count,
                  special_token_ids=special)
    builder = _Builder(model)
    h, v = config["hidden_size"], config["vocab_size"]
    builder.direct("text/token_embedding", base, "embed.weight", (v, h))
    builder.direct("text/final_norm", base, "norm.weight", (h,))
    builder.exl3("text/output_head", base, "head", (v, h), input_name="text/final_hidden")
    for index in range(config["num_hidden_layers"]):
        builder.block(index, base, config)
    return model


def build_dspark_companion(base: SafetensorsSource) -> Model:
    """A companion artifact holding only the embedded DSpark MTP drafter of a DeepSeek-V4.1 EXL3
    checkpoint (``--components dspark``, loaded beside any target artifact via ``--draft-model``).
    The drafter reuses the target's token embedding and output head (declared external Use)."""

    target = text_config(base.config)
    config = dspark_config(base.config, target)
    _, _, count, special = _resources(base, target, None)
    model = Model(
        {"dspark": {"config": config, "target": "text"}},
        token_count=count,
        special_token_ids=special,
        target=target,
        external_uses=(("text/output_head", "dspark/final_hidden"),),
    )
    _Builder(model).dspark(base, config)
    return model


__all__ = [
    "ARCHITECTURES", "is_deepseek_v41", "text_config", "engram_config", "dspark_config",
    "build_model", "build_dspark_companion", "engram_volume_sources", "write_engram_volume",
]
