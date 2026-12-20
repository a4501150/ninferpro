"""Official representation recipes built from the same public conversion functions."""

from __future__ import annotations

from .methods import (
    cast_direct,
    fp8_row_maxabs,
    grouped_absmax,
    grouped_mse,
    import_encoded,
)

Q2 = "q2_g64_fp16"
Q4 = "q4_g64_fp16"
Q5 = "q5_g64_fp16"
Q6 = "q6_g64_fp16"
Q8 = "q8_g32_fp16"
FP8 = "fp8_e4m3fn_row_bf16"


def _assign(recipe, name, format, *, source=None, method=grouped_absmax):
    method = method if format in (Q2, Q4, Q5, Q6, Q8) else cast_direct
    recipe.assign(name, format=format, method=method, source=source)


def _optional(model, recipe, *, method=grouped_absmax):
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        if name.startswith("vision/"):
            if name == "vision/patch_embedding":
                format = Q6
            elif name.startswith("vision/merger/"):
                format = Q8
            elif name.endswith(
                ("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")
            ):
                format = Q4
            else:
                format = Q5
            _assign(recipe, name, format, method=method)
        elif name.startswith(("mtp/", "dflash/", "dflash2/")):
            if name.endswith(
                (
                    "/moe/router",
                    "/moe/shared_score",
                    "/attention_conv/kernel_projection",
                    "/mlp_conv/kernel_projection",
                    "/candidate_selector/hidden_projection",
                )
            ):
                continue
            _assign(recipe, name, Q8, method=method)
    for backend in ("dflash", "dflash2"):
        if backend not in model.components:
            continue
        layers = model.components[backend]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{backend}/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


def _flash_next_drafter(model, recipe, experts=Q4):
    """The MTP drafter of both Qwen3.8-Flash-Next recipes. It only proposes tokens that the main
    model verifies, so its precision changes acceptance, never output (design §11). Its
    projections are ``q8_g32_fp16`` except the router and shared-expert gate (BF16, as NVIDIA stores
    them), and its 512 routed experts, block-FP8 in NVIDIA's checkpoint, ``q4_g64_fp16`` with
    MSE-chosen group scales (1.34 GB, all VRAM-resident; Strata keeps them at 2.25 bits), or
    ``experts`` (``q2_g64_fp16``: 0.71 GB, the 0.63 GB difference going to expert-cache frames)."""
    for name, parameter in model.parameters.items():
        if not name.startswith("mtp/") or not parameter.projection:
            continue
        if name.endswith(("/moe/router", "/moe/shared_score")):
            continue
        if "/moe/experts/" in name:
            _assign(recipe, name, experts, method=grouped_mse)
        else:
            _assign(recipe, name, Q8)


def _is_qwen4_model(model) -> bool:
    return model.config.get("architectures") in (["Qwen4ForCausalLM"], ["Qwen4ExpForCausalLM"])


def qwen3_8_flash_next_nvfp4(model, recipe, sources):
    """Recipe A of Qwen3.8-Flash-Next (design §6.2): the main model and the vision tower bit-exact to
    NVIDIA's checkpoint. Every NVIDIA-quantized tensor keeps its codes and scales (the routed
    experts become exact ``nvfp4_mul`` banks in ``nvfp4_expert_rg16_v1`` with each matrix's own
    ModelOpt input scale; the FP8 n-gram table is written to its own volume) and every BF16 or FP32
    tensor keeps its dtype. Only the MTP drafter is re-quantized (``_flash_next_drafter``)."""
    from .qwen4 import Bf16ExpertBankSource, Fp8ExpertBankSource
    from .sources.nvfp4_banks import import_expert_bank, weight_only_bank

    if not _is_qwen4_model(model):
        raise ValueError("this official recipe requires Qwen4 mathematics")
    for name, parameter in model.parameters.items():
        if name.startswith("text/layers/") and name.endswith("/moe/experts"):
            if isinstance(parameter.source, Bf16ExpertBankSource):
                raise ValueError(f"{name}: BF16 experts take the Q8 recipe (qwen4_35b_a3b_q8)")
            if weight_only_bank(parameter.source):
                raise ValueError(f"{name}: weight-only experts take recipe C (qwen3_8_flash_next_nvfp4_orcarouter)")
            if isinstance(parameter.source, Fp8ExpertBankSource):
                raise ValueError(f"{name}: block-FP8 experts take the FP8 recipe (qwen3_8_flash_next_fp8)")
            recipe.assign(
                name,
                format="nvfp4_mul",
                layout="nvfp4_expert_rg16_v1",
                method=import_expert_bank,
                activation_policy="AllowA4",
            )
            recipe.group(name, shape=parameter.shape)
    _flash_next_drafter(model, recipe)


def qwen3_8_flash_next_nvfp4_dense8(model, recipe, sources):
    """Recipe B of Qwen3.8-Flash-Next (design §6.2): recipe A, plus the dense projection classes
    that dominate per-token weight reads in ``q8_g32_fp16`` (W8A16): the GDN q/k/v/z and output
    projections, the QSA output projection, the shared experts, the hyper-connection mixers, the
    PLE projections and ``lm_head``. ``q8_g32_fp16`` is used for every class rather than FP8 rows: a
    32-element group scale and an 8-bit integer give far finer resolution at 1.06 bytes per weight.
    The router, shared-expert gate, GDN a/b, the QSA query/gate/key/value/indexer group and the
    embedding stay as recipe A has them, and so does the drafter."""

    qwen3_8_flash_next_nvfp4(model, recipe, sources)
    _flash_next_dense8(model, recipe)


def _flash_next_dense8(model, recipe):
    """Recipe B's dense projection classes in ``q8_g32_fp16`` (W8A16)."""

    dense8 = (
        "/attn_hc/down", "/attn_hc/inject", "/attn_hc/up",
        "/mlp_hc/down", "/mlp_hc/inject", "/mlp_hc/up",
        "/gdn/query", "/gdn/key", "/gdn/value", "/gdn/z", "/gdn/output",
        "/attention/output",
        "/moe/shared/gate", "/moe/shared/up", "/moe/shared/down",
        "/ple/key_projection", "/ple/value_projection",
    )
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(dense8):
            _assign(recipe, name, Q8)
    for name in ("text/final_mixer/down", "text/final_mixer/up", "text/output_head"):
        _assign(recipe, name, Q8)


def qwen3_8_flash_next_fp8(model, recipe, sources):
    """Qwen3.8-Flash-Next's official FP8 checkpoint (docs/maintainer/qwen3_8-flash-next-design.md §6.2): Qwen's official
    FP8 checkpoint bit-exact. The routed experts keep their E4M3FN codes and BF16 128 x 128 tile scales
    (``fp8_e4m3fn_b128`` in ``fp8_expert_b128_v1``, run W8A16 with exact arithmetic); every BF16 or
    FP32 tensor keeps its dtype; the n-gram table is the FP8 volume recipes A-C write. Only the MTP
    drafter is re-quantized (``_flash_next_drafter``), its routed experts in ``q2_g64_fp16``: the
    0.63 GB saved against ``q4_g64_fp16`` goes to expert-cache frames."""

    from .qwen4 import Fp8ExpertBankSource, import_fp8_expert_bank

    if not _is_qwen4_model(model):
        raise ValueError("this official recipe requires Qwen4 mathematics")
    banks = [name for name in model.parameters if name.startswith("text/layers/") and name.endswith("/moe/experts")]
    if not banks or not all(isinstance(model.parameters[name].source, Fp8ExpertBankSource) for name in banks):
        raise ValueError("the FP8 recipe imports Qwen's block-FP8 experts (Qwen/Qwen3.8-Flash-Next-FP8)")
    for name in banks:
        recipe.assign(name, format="fp8_e4m3fn_b128", layout="fp8_expert_b128_v1", method=import_fp8_expert_bank,
                      activation_policy="A16Only")
        recipe.group(name, shape=model.parameters[name].shape)
    _flash_next_drafter(model, recipe, experts=Q2)


def qwen3_8_flash_next_nvfp4_orcarouter(model, recipe, sources):
    """Recipe C of Qwen3.8-Flash-Next (design §6.2): orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4,
    a weight-only compressed-tensors export of the abliterated model, served with BF16 activations.

    Bit-exact where the checkpoint is quantized: the routed experts' NVFP4 codes and block scales (a
    W4A16 bank, design §17.3: the global scale stored as its FP32 reciprocal, no activation scales)
    and the row-scaled FP8 GDN, QSA and shared-expert projections (W8A16). Its BF16 classes follow
    recipe B: the hyper-connection mixers, the PLE projections and ``lm_head`` in ``q8_g32_fp16``;
    the router, shared-expert gate, GDN a/b, QSA indexer, embedding and vision tower stay BF16. The
    n-gram table is quantized per tensor (qwen4.NgramTable), which reproduces NVIDIA's FP8 table
    of the same base model word for word. The drafter is recipe A's, from the checkpoint's BF16 MTP.

    The QSA query/gate/key/value projections (FP8) and the indexer (BF16) form two parents, which the
    model runs as two projections."""

    from .sources.nvfp4_banks import import_expert_bank, weight_only_bank

    if not _is_qwen4_model(model):
        raise ValueError("this official recipe requires Qwen4 mathematics")
    banks = [name for name in model.parameters if name.startswith("text/layers/") and name.endswith("/moe/experts")]
    if not banks or not all(weight_only_bank(model.parameters[name].source) for name in banks):
        raise ValueError("recipe C imports weight-only compressed-tensors experts (W4A16 banks)")
    base = sources["base"]
    fp8 = (
        "/gdn/query", "/gdn/key", "/gdn/value", "/gdn/z", "/gdn/output",
        "/attention/query", "/attention/gate", "/attention/key", "/attention/value", "/attention/output",
        "/moe/shared/gate", "/moe/shared/up", "/moe/shared/down",
    )
    dense8 = (
        "/attn_hc/down", "/attn_hc/inject", "/attn_hc/up",
        "/mlp_hc/down", "/mlp_hc/inject", "/mlp_hc/up",
        "/ple/key_projection", "/ple/value_projection",
    )
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/"):
            continue
        if name.endswith("/moe/experts"):
            recipe.assign(
                name,
                format="nvfp4_mul",
                layout="nvfp4_expert_rg16_v1",
                method=import_expert_bank,
                activation_policy="A16Only",
            )
            recipe.group(name, shape=parameter.shape)
        elif name.endswith(fp8):
            recipe.assign(
                name,
                format=FP8,
                method=import_encoded,
                source=model.source(name, base, FP8),
                activation_policy="A16Only",
            )
        elif name.endswith(dense8):
            _assign(recipe, name, Q8)
    for name in ("text/final_mixer/down", "text/final_mixer/up", "text/output_head"):
        _assign(recipe, name, Q8)
    for layer, kind in enumerate(model.config["layer_types"]):
        if kind == "full_attention":
            p = f"text/layers/{layer}/attention/"
            recipe.group([p + "query", p + "gate", p + "key", p + "value"])
            recipe.group([p + "index_query", p + "index_key"])
    _flash_next_drafter(model, recipe)


def qwen3_8_flash_next_gsq_rco_iq3s(model, recipe, sources):
    """ISTA-DASLab's GSQ-RCO IQ3_S GGUF of Qwen3.8-Flash-Next, bit-exact
    (docs/maintainer/qwen3_8-flash-next-design.md §6.2). Every GGUF block format is stored verbatim:
    dense matrices of the tiled formats (Q4_K, Q5_K, Q6_K, IQ4_XS) in ``ggml_tiles16_v1`` (the same
    blocks in 16-row tiles, so a tile's block is one contiguous run for the narrow kernels), the
    others and the token embedding (a row gather) in ``ggml_rows_v1``, each in its own per-tensor
    ggml format; the routed experts as ``ggml_expert_*_v1`` banks (gate/up format, the layout naming
    the down format), the one Q8_0 tensor as the identical ``q8_g32_fp16`` words, BF16 and FP32
    tensors in their dtype, and the zero-centred norms as the BF16 values llama.cpp shifted by one
    (qwen4_gguf checks every one is exact). The arithmetic is A16 everywhere. Only the MTP
    drafter, which the GGUF lacks, is built from Qwen's checkpoint and re-quantized as recipes A-C
    build it (``_flash_next_drafter``), its routed experts in ``q2_g64_fp16`` (Strata's 2.25-bit
    drafter precision): the drafter only proposes tokens, and against ``q4_g64_fp16`` experts MTP 4
    + n-gram 7 decoded 201.4-203.1 against 196.1-196.7 tok/s (2026-10-16), with 0.63 GB of VRAM more
    for expert-cache frames.
    """

    from tools.artifact.layouts import GGML_TILES16_FORMATS

    from .sources.ggml_sources import GgmlExpertBank, import_ggml_expert_bank
    from .methods import import_ggml_rows

    if not _is_qwen4_model(model) or model.config.get("gdn_a") != "direct":
        raise ValueError("this recipe requires a Qwen4 model built from a GGUF (tools.convert --gguf)")
    for name, parameter in model.parameters.items():
        if not name.startswith("text/"):
            continue
        source = parameter.source
        if isinstance(source, GgmlExpertBank):
            recipe.assign(name, format=source.gate_up_format, layout=source.layout, method=import_ggml_expert_bank,
                          activation_policy="A16Only")
            recipe.group(name, shape=parameter.shape)
        elif source.read_encoded is not None:
            stored = source.read_encoded(0, 1).format
            if stored == Q8:
                recipe.assign(name, format=stored, method=import_encoded)
            elif stored in GGML_TILES16_FORMATS and name != "text/token_embedding":
                recipe.assign(name, format=stored, layout="ggml_tiles16_v1", method=import_ggml_rows)
            else:
                recipe.assign(name, format=stored, method=import_ggml_rows)
    _flash_next_drafter(model, recipe, experts=Q2)


def qwen4_35b_a3b_q8(model, recipe, sources):
    """Qwen4-35B-A3B from a BF16 Safetensors checkpoint (e.g. OpenUncensored/Qwen4-35B-A3B-Uncensored):
    weight-only symmetric Q8 (W8A16, no calibration data required).

    Routed experts are quantized per 32-element group to ``ggml_q8_0`` in ``ggml_expert_q8_0_v1``
    (exact A16 decode + BF16 prefill); dense projection classes (hyper-connection mixers, GDN
    q/k/v/z and output, QSA output, shared experts, PLE projections, and ``lm_head``) use
    ``q8_g32_fp16`` (enabling the fused ``linear_topk`` fast path for DFlash2); routers, shared
    expert gates, GDN a/b, QSA q/gate/k/v/indexer, token embedding, and the optional vision tower
    remain BF16. Paired with ``--ngram-format bf16`` (the default for this recipe) to keep the PLE
    n-gram volume lossless in BF16."""

    from .qwen4 import Bf16ExpertBankSource, quantize_ggml_q8_0_expert_bank

    if not _is_qwen4_model(model):
        raise ValueError("this official recipe requires Qwen4 mathematics")
    banks = [name for name in model.parameters if name.startswith("text/layers/") and name.endswith("/moe/experts")]
    if not banks or not all(isinstance(model.parameters[name].source, Bf16ExpertBankSource) for name in banks):
        raise ValueError("qwen4_35b_a3b_q8 requires BF16 routed expert banks")
    for name in banks:
        recipe.assign(
            name,
            format="ggml_q8_0",
            layout="ggml_expert_q8_0_v1",
            method=quantize_ggml_q8_0_expert_bank,
            activation_policy="A16Only",
        )
        recipe.group(name, shape=model.parameters[name].shape)
    _flash_next_dense8(model, recipe)
    _flash_next_drafter(model, recipe)


def qwen3_8_flash_next_dflash2(model, recipe, sources):
    """A Qwen4 DFlash2 drafter as a companion artifact (``tools.convert --components dflash2``):
    every projection in ``q8_g32_fp16`` (absmax group scales; the context K/V roles share the query
    block's K/V words) except the dynamic-convolution kernel projections and the selector's hidden
    projection, which stay BF16 with the norms, base kernels and codebooks. Works for both
    non-causal (Qwen3.8-Flash-Next) and causal (RadixArk Qwen4-35B-A3B-Dflash2) drafters."""

    if set(model.components) != {"dflash2"} or not _is_qwen4_model(model):
        raise ValueError("this recipe converts a Qwen4 DFlash2 companion (--components dflash2)")
    _optional(model, recipe)



# The dense text projections the Q8-dense GLM-5.3-Flash recipe stores in Q8
# (docs/maintainer/glm5_3-flash-design.md §17.2): KDA's q/k/v and output, MLA's query down/latent,
# query up and output, the dense MLPs and the shared experts — the bulk of the bytes a decode token
# reads besides the routed experts.
_GLM_Q8_DENSE = (
    "/kda/query", "/kda/key", "/kda/value", "/kda/output",
    "/attention/query_down", "/attention/latent", "/attention/query_up", "/attention/output",
    "/mlp/gate", "/mlp/up", "/mlp/down",
    "/moe/shared/gate", "/moe/shared/up", "/moe/shared/down",
)


def glm5_3_flash_nvfp4_orcarouter(model, recipe, sources):
    """GLM-5.3-Flash from orcarouter/GLM-5.3-Flash-Uncensored-NVFP4 (docs/maintainer/glm5_3-flash-design.md
    §3), a weight-only compressed-tensors export served with BF16 activations. The routed experts of
    layers 3-44 keep their NVFP4 codes and block scales (W4A16 ``nvfp4_mul`` banks in
    ``nvfp4_expert_rg16_v1``, the global scale stored as its FP32 reciprocal); every other tensor keeps
    its stored dtype (BF16, or FP32 for the mHC bases and scales, the KDA ``A_log`` and ``dt_bias``
    and the routers' correction biases). The converter selects the ``vision`` component by default
    for this checkpoint, so the artifact also carries the vision tower and its processor config,
    every tower tensor BF16 direct (the recipe assigns nothing there)."""

    from .sources.nvfp4_banks import import_expert_bank, weight_only_bank

    if model.config.get("architectures") != ["Glm5NextForCausalLM"]:
        raise ValueError("this official recipe requires Glm5Next mathematics")
    banks = [name for name in model.parameters if name.startswith("text/layers/") and name.endswith("/moe/experts")]
    if not banks or not all(weight_only_bank(model.parameters[name].source) for name in banks):
        raise ValueError("this recipe imports weight-only compressed-tensors experts (W4A16 banks)")
    for name in banks:
        recipe.assign(name, format="nvfp4_mul", layout="nvfp4_expert_rg16_v1", method=import_expert_bank,
                      activation_policy="A16Only")
        recipe.group(name, shape=model.parameters[name].shape)


def glm5_3_flash_nvfp4_orcarouter_q8dense(model, recipe, sources):
    """glm5_3_flash_nvfp4_orcarouter with the dense text projections of ``_GLM_Q8_DENSE`` quantized
    from their stored BF16 to Q8 (``grouped_mse``); the token embedding and ``lm_head``, the routers,
    the KDA control projections, MLA's absorbed ``key_up``/``value_up`` and the indexer stay BF16.
    Not served: it misses the KL gate against the BF16-dense artifact
    (docs/maintainer/glm5_3-flash-design.md §17.2)."""

    glm5_3_flash_nvfp4_orcarouter(model, recipe, sources)
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(_GLM_Q8_DENSE):
            _assign(recipe, name, Q8, method=grouped_mse)


def glm5_3_flash_gcsa_gguf(model, recipe, sources):
    """GLM-5.3-Flash from GCSA-AiLab's GGUF builds, bit-exact (tools/convert/glm5_next_gguf.py,
    docs/maintainer/glm5_3-flash-design.md §3): the routed experts as ``ggml_expert_*_v1`` banks
    (the RCO-GSQ Q4 build's Q4_K, Q3_K and Q2_K blocks, or with ``--gguf-experts`` the Q8_0 build's
    Q8_0 blocks, verbatim; the gate/up format per layer, the layout naming the down format), every
    Q8_0 matrix as the identical ``q8_g32_fp16`` words, and the rest in its dtype (BF16, or FP32
    where the engine binds FP32). The arithmetic is A16 everywhere."""

    from .sources.ggml_sources import GgmlExpertBank, import_ggml_expert_bank

    if model.config.get("architectures") != ["Glm5NextForCausalLM"]:
        raise ValueError("this official recipe requires Glm5Next mathematics")
    banks = 0
    for name, parameter in model.parameters.items():
        if not name.startswith("text/"):
            continue
        source = parameter.source
        if isinstance(source, GgmlExpertBank):
            recipe.assign(name, format=source.gate_up_format, layout=source.layout, method=import_ggml_expert_bank,
                          activation_policy="A16Only")
            recipe.group(name, shape=parameter.shape)
            banks += 1
        elif parameter.source_factory is None and source.read_encoded is not None:
            # The GGUF's own matrices; the checkpoint's (source_factory set) stay in their dtype.
            stored = source.read_encoded(0, 1).format
            if stored != Q8:
                raise ValueError(f"{name}: the Glm5Next GGUF import stores Q8_0 matrices only, found {stored}")
            recipe.assign(name, format=stored, method=import_encoded)
    if banks == 0:
        raise ValueError("this recipe requires a Glm5Next model built from a GGUF (tools.convert --gguf)")


def glm5_3_flash_dflash2(model, recipe, sources):
    """A GLM-5.3-Flash DFlash2 drafter (incoai/GLM-5.3-Flash-DFlash2) as a companion artifact
    (``tools.convert --components dflash2``), stored as the Qwen3.8-Flash-Next drafter is: every
    projection in ``q8_g32_fp16`` except the dynamic-convolution kernel projections and the selector's
    hidden projection, which stay BF16 with the norms, base kernels and codebooks."""

    if set(model.components) != {"dflash2"} or model.config.get("architectures") != ["Glm5NextForCausalLM"]:
        raise ValueError("this recipe converts a Glm5Next DFlash2 companion (--components dflash2)")
    _optional(model, recipe)


def deepseek_v41_exl3(model, recipe, sources):
    """DeepSeek-V4.1-Flash from Mia-AiLab's EXL3 export, imported bit-exactly
    (tools/convert/deepseek_v41.py): every EXL3 linear keeps its trellis/suh/svh words in
    ``exl3_mul1_v1`` and every layer's routed experts in one ``exl3_expert_mul1_v1`` bank; direct
    BF16/FP32 tensors keep their dtype (FP16 checkpoint tensors are stored as their exact FP32
    values)."""

    from .sources.exl3_sources import Exl3ExpertBank, Exl3Matrix, import_exl3_expert_bank, import_exl3_matrix

    if model.config.get("architectures") != ["DeepseekV41ForCausalLM"]:
        raise ValueError("this official recipe requires DeepSeek-V4.1 mathematics")
    banks = 0
    for name, parameter in model.parameters.items():
        source = parameter.source
        if isinstance(source, Exl3Matrix):
            recipe.assign(name, format=source.format.name, layout="exl3_mul1_v1",
                          method=import_exl3_matrix, activation_policy="A16Only")
        elif isinstance(source, Exl3ExpertBank):
            recipe.assign(name, format=source.format.name, layout="exl3_expert_mul1_v1",
                          method=import_exl3_expert_bank, activation_policy="A16Only")
            recipe.group(name, shape=parameter.shape)
            banks += 1
    if banks == 0:
        raise ValueError("this recipe requires an EXL3 DeepSeek-V4.1 checkpoint")


RECIPES = {
    "qwen3_8_flash_next_nvfp4": qwen3_8_flash_next_nvfp4,
    "qwen3_8_flash_next_nvfp4_dense8": qwen3_8_flash_next_nvfp4_dense8,
    "qwen3_8_flash_next_nvfp4_orcarouter": qwen3_8_flash_next_nvfp4_orcarouter,
    "qwen3_8_flash_next_fp8": qwen3_8_flash_next_fp8,
    "qwen3_8_flash_next_gsq_rco_iq3s": qwen3_8_flash_next_gsq_rco_iq3s,
    "qwen3_8_flash_next_dflash2": qwen3_8_flash_next_dflash2,
    "qwen4_35b_a3b_q8": qwen4_35b_a3b_q8,
    "qwen4_dflash2": qwen3_8_flash_next_dflash2,
    "glm5_3_flash_nvfp4_orcarouter": glm5_3_flash_nvfp4_orcarouter,
    "glm5_3_flash_nvfp4_orcarouter_q8dense": glm5_3_flash_nvfp4_orcarouter_q8dense,
    "glm5_3_flash_gcsa_gguf": glm5_3_flash_gcsa_gguf,
    "glm5_3_flash_dflash2": glm5_3_flash_dflash2,
    "deepseek_v41_exl3": deepseek_v41_exl3,
    "deepseek_v41_dspark": deepseek_v41_exl3,
}
