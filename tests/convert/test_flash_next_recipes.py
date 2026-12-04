"""The format maps of the Qwen3.8-Flash-Next recipes (design §6.2): recipe A keeps every main-model
tensor as NVIDIA stores it and re-quantizes only the MTP drafter; recipe B (Dense8) adds q8_g32_fp16 for
the dense projection classes that dominate per-token weight reads and leaves the rest as recipe A; recipe
C (weight-only exports) is selected by its W4A16 banks."""
from __future__ import annotations

import pytest
import torch

from tools.convert.methods import cast_direct, grouped_absmax, grouped_mse
from tools.convert.model import Model, Parameter
from tools.convert.official_recipes import (
    qwen3_8_flash_next_dflash2,
    qwen3_8_flash_next_fp8,
    qwen3_8_flash_next_nvfp4,
    qwen3_8_flash_next_nvfp4_dense8,
    qwen3_8_flash_next_nvfp4_orcarouter,
)
from tools.convert.qwen4 import Fp8ExpertBankSource, import_fp8_expert_bank
from tools.convert.sources.nvfp4_banks import ExpertBankSource, import_expert_bank
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source

Q4 = "q4_g64_fp16"
Q8 = "q8_g32_fp16"
LAYER = "text/layers/0"
MTP = "mtp/layers/0"

DENSE8 = (
    f"{LAYER}/attn_hc/down", f"{LAYER}/attn_hc/inject", f"{LAYER}/attn_hc/up",
    f"{LAYER}/mlp_hc/down", f"{LAYER}/mlp_hc/inject", f"{LAYER}/mlp_hc/up",
    f"{LAYER}/gdn/query", f"{LAYER}/gdn/key", f"{LAYER}/gdn/value", f"{LAYER}/gdn/z", f"{LAYER}/gdn/output",
    f"{LAYER}/attention/output",
    f"{LAYER}/moe/shared/gate", f"{LAYER}/moe/shared/up", f"{LAYER}/moe/shared/down",
    f"{LAYER}/ple/key_projection", f"{LAYER}/ple/value_projection",
    "text/final_mixer/down", "text/final_mixer/up", "text/output_head",
)
# Kept as NVIDIA stores them in both recipes.
KEPT = (
    "text/token_embedding",
    f"{LAYER}/gdn/a_projection", f"{LAYER}/gdn/b_projection",
    f"{LAYER}/attention/query", f"{LAYER}/attention/key", f"{LAYER}/attention/value",
    f"{LAYER}/attention/indexer_query",
    f"{LAYER}/moe/router", f"{LAYER}/moe/shared_score",
)
DRAFTER_Q8 = (f"{MTP}/attention/query", f"{MTP}/attention/output", f"{MTP}/moe/shared/up")
DRAFTER_KEPT = (f"{MTP}/moe/router", f"{MTP}/moe/shared_score")
DRAFTER_EXPERTS = (f"{MTP}/moe/experts/0/gate", f"{MTP}/moe/experts/0/down")
BANK = f"{LAYER}/moe/experts"


def _model() -> Model:
    model = Model({"text": {"config": {"architectures": ["Qwen4ForCausalLM"]}}})
    for name in (*DENSE8, *KEPT, *DRAFTER_Q8, *DRAFTER_KEPT, *DRAFTER_EXPERTS):
        inputs = () if name == "text/token_embedding" else ("input",)
        source = array_source(torch.ones((4, 64), dtype=torch.bfloat16), name)
        model.add(Parameter(name, (4, 64), source, inputs=inputs))
    bank = array_source(torch.ones((2, 4, 64), dtype=torch.bfloat16), BANK)
    model.add(Parameter(BANK, (2, 4, 64), bank, inputs=("input",)))
    return model


def _selections(recipe_function) -> dict:
    model = _model()
    recipe = Recipe(model)
    recipe_function(model, recipe, {})
    return recipe.selections


def _only(selections, name):
    chosen = selections.get(name, [])
    assert len(chosen) == 1, f"{name}: {len(chosen)} selections"
    return chosen[0]


def _check_common(selections) -> None:
    bank = _only(selections, BANK)
    assert (bank.format, bank.layout, bank.method) == ("nvfp4_mul", "nvfp4_expert_rg16_v1", import_expert_bank)
    for name in DRAFTER_EXPERTS:
        chosen = _only(selections, name)
        assert (chosen.format, chosen.method) == (Q4, grouped_mse), name
    for name in DRAFTER_Q8:
        chosen = _only(selections, name)
        assert (chosen.format, chosen.method) == (Q8, grouped_absmax), name
    for name in (*KEPT, *DRAFTER_KEPT):
        chosen = _only(selections, name)
        assert (chosen.format, chosen.method) == ("bf16", cast_direct), f"{name} must keep NVIDIA's representation"


def test_recipe_a_keeps_the_main_model_and_requantizes_only_the_drafter() -> None:
    selections = _selections(qwen3_8_flash_next_nvfp4)
    _check_common(selections)
    for name in DENSE8:
        chosen = _only(selections, name)
        assert (chosen.format, chosen.method) == ("bf16", cast_direct), f"recipe A must keep {name} as stored"


def test_recipe_b_adds_q8_for_the_dense_classes_only() -> None:
    selections = _selections(qwen3_8_flash_next_nvfp4_dense8)
    _check_common(selections)
    for name in DENSE8:
        chosen = _only(selections, name)
        assert (chosen.format, chosen.method) == (Q8, grouped_absmax), name


def _weight_only_model() -> Model:
    model = _model()
    del model.parameters[BANK]
    bank = ExpertBankSource((2, 4, 64), BANK, None, "experts.", packed=True)
    model.add(Parameter(BANK, (2, 4, 64), bank, inputs=("input",)))
    return model


def test_weight_only_experts_take_recipe_c_and_modelopt_ones_recipes_a_and_b() -> None:
    # A weight-only bank has no activation scales: recipes A and B (W4A4) refuse it, recipe C (W4A16)
    # refuses a ModelOpt bank.
    for recipe_function in (qwen3_8_flash_next_nvfp4, qwen3_8_flash_next_nvfp4_dense8):
        model = _weight_only_model()
        with pytest.raises(ValueError, match="recipe C"):
            recipe_function(model, Recipe(model), {})
    model = _model()
    with pytest.raises(ValueError, match="weight-only"):
        qwen3_8_flash_next_nvfp4_orcarouter(model, Recipe(model), {"base": None})


def _fp8_model() -> Model:
    model = _model()
    del model.parameters[BANK]
    bank = Fp8ExpertBankSource((2, 128, 128), BANK, None, "experts.")
    model.add(Parameter(BANK, (2, 128, 128), bank, inputs=("input",)))
    return model


def test_fp8_recipe_imports_the_block_fp8_banks_verbatim() -> None:
    """F-A keeps every dense tensor as stored and the experts as fp8_e4m3fn_b128 records; only the
    drafter is re-quantized, its routed experts q2_g64_fp16 (MSE scales). The NVFP4 recipes refuse an
    FP8 bank and the FP8 recipe an NVFP4 one."""

    model = _fp8_model()
    recipe = Recipe(model)
    qwen3_8_flash_next_fp8(model, recipe, {})
    bank = _only(recipe.selections, BANK)
    assert (bank.format, bank.layout, bank.method) == ("fp8_e4m3fn_b128", "fp8_expert_b128_v1", import_fp8_expert_bank)
    for name in (*DENSE8, *KEPT, *DRAFTER_KEPT):
        chosen = _only(recipe.selections, name)
        assert (chosen.format, chosen.method) == ("bf16", cast_direct), name
    for name in DRAFTER_Q8:
        chosen = _only(recipe.selections, name)
        assert (chosen.format, chosen.method) == (Q8, grouped_absmax), name
    for name in DRAFTER_EXPERTS:
        chosen = _only(recipe.selections, name)
        assert (chosen.format, chosen.method) == ("q2_g64_fp16", grouped_mse), name
    for recipe_function in (qwen3_8_flash_next_nvfp4, qwen3_8_flash_next_nvfp4_dense8):
        model = _fp8_model()
        with pytest.raises(ValueError, match="FP8 recipe"):
            recipe_function(model, Recipe(model), {})
    model = _model()
    with pytest.raises(ValueError, match="block-FP8"):
        qwen3_8_flash_next_fp8(model, Recipe(model), {})


def test_iq3s_recipe_tiles_the_tiled_formats_and_takes_a_q2_drafter() -> None:
    """On a GGUF-built model the IQ3_S recipe stores the Q4_K, Q5_K, Q6_K and IQ4_XS dense matrices in
    ggml_tiles16_v1 and every other GGUF format, and the token embedding (a row gather), in
    ggml_rows_v1, each by the verbatim import; the drafter's routed experts take q2_g64_fp16."""

    from types import SimpleNamespace

    from tools.convert.methods import import_ggml_rows
    from tools.convert.official_recipes import qwen3_8_flash_next_gsq_rco_iq3s

    encoded = {f"{LAYER}/gdn/query": "ggml_q6_k", f"{LAYER}/gdn/z": "ggml_iq4_xs", f"{LAYER}/moe/shared/gate": "ggml_q4_k",
               f"{LAYER}/attention/query": "ggml_q5_k", f"{LAYER}/attention/output": "ggml_iq4_nl",
               "text/token_embedding": "ggml_q6_k"}
    tiled = {"ggml_q4_k", "ggml_q5_k", "ggml_q6_k", "ggml_iq4_xs"}
    m = Model({"text": {"config": {"architectures": ["Qwen4ForCausalLM"], "gdn_a": "direct"}}})
    for name, fmt in encoded.items():
        source = SimpleNamespace(shape=(32, 256), read_encoded=lambda start, count, fmt=fmt: SimpleNamespace(format=fmt))
        m.add(Parameter(name, (32, 256), source, inputs=() if name == "text/token_embedding" else ("input",)))
    for name in (*DRAFTER_Q8, *DRAFTER_KEPT, *DRAFTER_EXPERTS):
        m.add(Parameter(name, (4, 64), array_source(torch.ones((4, 64), dtype=torch.bfloat16), name), inputs=("input",)))
    recipe = Recipe(m)
    qwen3_8_flash_next_gsq_rco_iq3s(m, recipe, {})
    for name, fmt in encoded.items():
        chosen = _only(recipe.selections, name)
        layout = "ggml_tiles16_v1" if fmt in tiled and name != "text/token_embedding" else "ggml_rows_v1"
        assert (chosen.format, chosen.layout or "ggml_rows_v1", chosen.method) == (fmt, layout, import_ggml_rows), name
    for name in DRAFTER_EXPERTS:
        chosen = _only(recipe.selections, name)
        assert (chosen.format, chosen.method) == ("q2_g64_fp16", grouped_mse), name


def test_fp8_bank_import_writes_each_expert_verbatim(tmp_path) -> None:
    """Each record is the expert's gate, up and down codes, then their BF16 tile scales, padded to
    4 KiB, read back by the codec's decoder; a non-BF16 scale plane is refused."""

    import numpy as np
    from safetensors.torch import save_file

    from tools.artifact.codecs.fp8_b128 import decode_expert
    from tools.artifact.layouts import fp8_expert_geometry
    from tools.artifact.schema import TensorSpec
    from tools.convert.methods import MethodInput, PrepareRequest
    from tools.convert.sources.safetensors import SafetensorsSource

    rng = np.random.default_rng(3)
    experts, hidden, inter = 2, 256, 128
    tensors, expected = {}, []
    for e in range(experts):
        parts = []
        for role, shape in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
            codes = rng.integers(0, 256, size=shape, dtype=np.uint8)
            codes[codes & 0x7F == 0x7F] = 0x3C  # no NaN codes
            scales = torch.from_numpy(rng.uniform(2.0**-12, 2.0**-6, size=(shape[0] // 128, shape[1] // 128)))
            scales = scales.to(torch.bfloat16)
            tensors[f"experts.{e}.{role}_proj.weight"] = torch.from_numpy(codes).view(torch.float8_e4m3fn)
            tensors[f"experts.{e}.{role}_proj.weight_scale_inv"] = scales
            parts.append((codes, scales.view(torch.int16).numpy().view(np.uint16)))
        expected.append(parts)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    class Output:
        def __init__(self, size):
            self.data = bytearray(size)

        def write_bytes(self, offset, data):
            self.data[offset : offset + len(data)] = data

    with SafetensorsSource(tmp_path / "model.safetensors") as store:
        bank = Fp8ExpertBankSource((experts, hidden, inter), BANK, store, "experts.")
        g = fp8_expert_geometry("fp8_e4m3fn_b128", bank.shape)
        assert g.record_stride % 4096 == 0 and g.record_bytes == 3 * hidden * inter + 3 * 2 * 2
        spec = TensorSpec("weight/0", bank.shape, "fp8_e4m3fn_b128", "fp8_expert_b128_v1")
        out = Output(g.payload_bytes)
        import_fp8_expert_bank(PrepareRequest(spec, (MethodInput("experts", bank, ()),), {}, {})).produce(out)
    for e in range(experts):
        record = bytes(out.data[e * g.record_stride : (e + 1) * g.record_stride])
        for (codes, words), (got_codes, got_words) in zip(expected[e], decode_expert(record, hidden, inter)):
            assert np.array_equal(codes, got_codes) and np.array_equal(words, got_words)
        assert record[g.record_bytes :] == bytes(g.record_stride - g.record_bytes)

    tensors["experts.1.down_proj.weight_scale_inv"] = tensors["experts.1.down_proj.weight_scale_inv"].float()
    save_file(tensors, str(tmp_path / "f32.safetensors"))
    with SafetensorsSource(tmp_path / "f32.safetensors") as store:
        bank = Fp8ExpertBankSource((experts, hidden, inter), BANK, store, "experts.")
        out = Output(g.payload_bytes)
        with pytest.raises(ValueError, match="BF16"):
            import_fp8_expert_bank(PrepareRequest(spec, (MethodInput("experts", bank, ()),), {}, {})).produce(out)


# ---------------------------------------------------------------- DFlash2 companion (--draft-model)

D2 = "dflash2/layers/0"
D2_Q8 = (
    "dflash2/feature_projection",
    f"{D2}/attention/query", f"{D2}/attention/key", f"{D2}/attention/value", f"{D2}/attention/output",
    f"{D2}/mlp/gate", f"{D2}/mlp/up", f"{D2}/mlp/down",
)
D2_BF16_PROJECTIONS = (
    f"{D2}/attention_conv/kernel_projection", f"{D2}/mlp_conv/kernel_projection",
    "dflash2/candidate_selector/hidden_projection",
)
D2_DIRECT = ("dflash2/final_norm", f"{D2}/input_norm", "dflash2/candidate_selector/predecessor_codebook")
TARGET_HEADS = (("text/output_head", "dflash2/final_hidden"), ("proposal/head", "dflash2/final_hidden"))


def _companion(external_uses=TARGET_HEADS) -> Model:
    model = Model(
        {"dflash2": {"config": {"num_hidden_layers": 1}, "target": "text"}},
        target={"architectures": ["Qwen4ForCausalLM"]},
        external_uses=external_uses,
    )
    for name in (*D2_Q8, *D2_BF16_PROJECTIONS, f"{D2}/attention/context_key", f"{D2}/attention/context_value"):
        model.add(Parameter(name, (4, 64), array_source(torch.ones((4, 64), dtype=torch.bfloat16), name), inputs=("x",)))
    for name in D2_DIRECT:
        model.add(Parameter(name, (64,), array_source(torch.ones((64,), dtype=torch.bfloat16), name)))
    return model


def test_dflash2_companion_takes_the_official_27b_drafter_quantization() -> None:
    model = _companion()
    recipe = Recipe(model)
    qwen3_8_flash_next_dflash2(model, recipe, {})
    for name in D2_Q8:
        chosen = _only(recipe.selections, name)
        assert (chosen.format, chosen.method) == (Q8, grouped_absmax), name
    for name in (*D2_BF16_PROJECTIONS, *D2_DIRECT):
        assert _only(recipe.selections, name).format == "bf16", name
    # The context K/V projections share the block's K/V words.
    assert recipe.aliases[f"{D2}/attention/context_key"] == f"{D2}/attention/key"
    assert recipe.aliases[f"{D2}/attention/context_value"] == f"{D2}/attention/value"
    # Its Uses of the target's heads are declared (16-bit activations), with no binding of their own.
    for key in TARGET_HEADS:
        assert recipe.policies[key] == "A16Only"
        assert key[0] not in recipe.selections


def test_dflash2_companion_recipe_refuses_other_models() -> None:
    model = _model()
    with pytest.raises(ValueError, match="companion"):
        qwen3_8_flash_next_dflash2(model, Recipe(model), {})
    other = _companion()
    other.target = {"architectures": ["Glm5NextForCausalLM"]}
    with pytest.raises(ValueError, match="companion"):
        qwen3_8_flash_next_dflash2(other, Recipe(other), {})
    # An external Use names a parameter of the target, never one of the companion's own.
    with pytest.raises(ValueError, match="external Use"):
        Recipe(_companion(external_uses=(("dflash2/feature_projection", "dflash2/final_hidden"),)))


def test_qwen4_35b_a3b_q8_recipe_and_bf16_bank_quantization(tmp_path) -> None:
    """qwen4_35b_a3b_q8 quantizes BF16 routed experts to ggml_q8_0 (ggml_expert_q8_0_v1), dense
    projection classes to q8_g32_fp16, and keeps routers/attention-QKV/embeddings in BF16."""

    import numpy as np
    from safetensors.torch import save_file

    from tools.artifact.codecs.ggml import decode_q8_0
    from tools.artifact.layouts import ggml_expert_geometry
    from tools.artifact.schema import TensorSpec
    from tools.convert.methods import MethodInput, PrepareRequest
    from tools.convert.official_recipes import RECIPES, qwen4_35b_a3b_q8
    from tools.convert.quantization.groupwise import quantize_matrix
    from tools.convert.qwen4 import Bf16ExpertBankSource, quantize_ggml_q8_0_expert_bank
    from tools.convert.sources.safetensors import SafetensorsSource

    model = _model()
    del model.parameters[BANK]
    bank = Bf16ExpertBankSource((2, 64, 32), BANK, None, "experts.", fused=True)
    model.add(Parameter(BANK, (2, 64, 32), bank, inputs=("input",)))
    recipe = Recipe(model)
    qwen4_35b_a3b_q8(model, recipe, {})
    chosen_bank = _only(recipe.selections, BANK)
    assert (chosen_bank.format, chosen_bank.layout, chosen_bank.method) == (
        "ggml_q8_0",
        "ggml_expert_q8_0_v1",
        quantize_ggml_q8_0_expert_bank,
    )
    assert recipe.policies[(BANK, "input")] == "A16Only"
    for name in DENSE8:
        chosen = _only(recipe.selections, name)
        assert (chosen.format, chosen.method) == (Q8, grouped_absmax), name
    for name in KEPT:
        chosen = _only(recipe.selections, name)
        assert (chosen.format, chosen.method) == ("bf16", cast_direct), name
    # Cross-recipe guards: NVFP4 refuses BF16 banks and Q8 refuses non-BF16 banks.
    with pytest.raises(ValueError, match="qwen4_35b_a3b_q8"):
        qwen3_8_flash_next_nvfp4(model, Recipe(model), {})
    with pytest.raises(ValueError, match="BF16 routed expert banks"):
        qwen4_35b_a3b_q8(_model(), Recipe(_model()), {})
    assert RECIPES["qwen4_dflash2"] is qwen3_8_flash_next_dflash2

    # Round-trip fused and unfused BF16 expert banks against quantize_matrix("q8_g32_fp16").
    experts, hidden, inter = 2, 64, 32
    gen = torch.Generator().manual_seed(23)
    gu = (torch.randn((experts, 2 * inter, hidden), generator=gen) * 0.25).to(torch.bfloat16)
    dn = (torch.randn((experts, hidden, inter), generator=gen) * 0.25).to(torch.bfloat16)
    fused_path = tmp_path / "fused.safetensors"
    save_file({"experts.gate_up_proj": gu, "experts.down_proj": dn}, str(fused_path))
    unfused = {}
    for e in range(experts):
        unfused[f"experts.{e}.gate_proj.weight"] = gu[e, :inter].contiguous()
        unfused[f"experts.{e}.up_proj.weight"] = gu[e, inter:].contiguous()
        unfused[f"experts.{e}.down_proj.weight"] = dn[e].contiguous()
    unfused_path = tmp_path / "unfused.safetensors"
    save_file(unfused, str(unfused_path))

    class Output:
        def __init__(self, size):
            self.data = bytearray(size)

        def write_bytes(self, offset, data):
            self.data[offset : offset + len(data)] = data

    g = ggml_expert_geometry("ggml_expert_q8_0_v1", "ggml_q8_0", (experts, hidden, inter))
    spec = TensorSpec("weight/0", (experts, hidden, inter), "ggml_q8_0", "ggml_expert_q8_0_v1")
    outputs = []
    for path, is_fused in ((fused_path, True), (unfused_path, False)):
        with SafetensorsSource(path) as store:
            src = Bf16ExpertBankSource((experts, hidden, inter), BANK, store, "experts.", fused=is_fused)
            out = Output(g.payload_bytes)
            quantize_ggml_q8_0_expert_bank(
                PrepareRequest(spec, (MethodInput("experts", src, ()),), {}, {}, device="cpu")
            ).produce(out)
            outputs.append(bytes(out.data))
    assert outputs[0] == outputs[1]
    for e in range(experts):
        rec = outputs[0][e * g.record_stride : (e + 1) * g.record_stride]
        assert rec[g.record_bytes :] == bytes(g.record_stride - g.record_bytes)
        for mat, start, end, rows, cols in (
            (gu[e, :inter], 0, g.gate_bytes, inter, hidden),
            (gu[e, inter:], g.gate_bytes, 2 * g.gate_bytes, inter, hidden),
            (dn[e], g.down_offset, g.record_bytes, hidden, inter),
        ):
            ref = quantize_matrix(mat, "q8_g32_fp16", device="cpu")
            groups = cols // 32
            got_codes, got_scales = decode_q8_0(rec[start:end], rows, cols)
            assert np.array_equal(got_codes, ref.codes[:, :groups, :].reshape(rows, cols).numpy())
            assert np.array_equal(got_scales, ref.scales[:, :groups].numpy().view("<u2"))


def test_qwen4_35b_a3b_text_and_causal_dflash2_configs() -> None:
    """Qwen4MoeForConditionalGeneration target config and RadixArk causal DFlash2 config parse cleanly."""

    from tools.convert.qwen4 import is_qwen4, text_config
    from tools.convert.qwen_common import draft_config

    raw_target = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
            "max_position_embeddings": 1048576,
            "full_attention_interval": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "rope_type": "default",
            },
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank": 256,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512,
            "split_ngram_parts": 128,
            "eos_token_id": 248044,
        },
    }
    assert is_qwen4(raw_target)
    target = text_config(raw_target, mtp=False)
    assert target["architectures"] == ["Qwen4ForCausalLM"]
    assert target["layer_types"][3] == "full_attention" and target["layer_types"][0] == "linear_attention"

    raw_draft = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 2048,
        "vocab_size": 248320,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-6,
        "is_causal": True,
        "use_gemma_norm": False,
        "attention_sink_bias": False,
        "num_target_layers": None,
        "layer_types": ["sliding_attention"] * 5,
        "sliding_window": 2048,
        "rope_parameters": {
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": False,
        },
        "dflash_config": {
            "target_layer_ids": [19, 23, 27, 31, 35],
            "mask_token_id": 248077,
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
            "attention_sink_bias": False,
            "attention_value_scale": None,
        },
    }
    parsed = draft_config(raw_draft, target, "dflash2")
    assert parsed["dflash_config"]["is_causal"] is True
    assert parsed["num_attention_heads"] == 16 and parsed["num_key_value_heads"] == 2
    for bad_key, bad_val in (("use_gemma_norm", True), ("attention_sink_bias", True)):
        bad = dict(raw_draft, **{bad_key: bad_val})
        with pytest.raises(ValueError, match=bad_key):
            draft_config(bad, target, "dflash2")
    bad_rope = dict(raw_draft, rope_parameters=dict(raw_draft["rope_parameters"], use_fope=True))
    with pytest.raises(ValueError, match="use_fope"):
        draft_config(bad_rope, target, "dflash2")
