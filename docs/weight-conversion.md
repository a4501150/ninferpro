# Weight conversion

The engine's converter creates `.infernix` artifacts from local weights and a Python recipe; the
container is the one NInfer named `.ninfer`, and the engine loads either extension, so the examples
below that write `.ninfer` work unchanged with `--out <name>.infernix`. A recipe
can reuse an official conversion, change selected layers or projections, combine sources, or call
your own conversion method. The artifact contains the resulting configuration, encoded weights,
logical bindings and frontend resources.

Run the commands below from the repository root.

## Start with an official recipe

Source-weight conversion requires a Python 3.11 environment with PyTorch and NumPy. It uses CUDA
by default; `--device cpu` selects CPU conversion, and `--workers N` converts up to N weight objects
at once on the CPU (written in order; each in-flight object, at most 2N, is held whole in RAM). The
input paths below are placeholders for your local checkpoint directories.

For Qwen3.8-Flash-Next (recipe C, weight-only NVFP4/FP8):

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-Flash-Next-Uncensored-NVFP4 \
  --recipe qwen3_8_flash_next_nvfp4_orcarouter \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-flash-next \
  --out models/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.infernix
```

`--components` defaults to `text`; a Glm5Next checkpoint that carries a vision tower defaults to
`text,vision` (its tower is stored in the artifact, BF16, with its `processor_config.json`
resource). Include only the optional components you want to distribute.
`--proposal` adds the indexed proposal head used by speculative decoding. Its rows are the most
frequent tokens of a token ranking, the repository's by default
(`--ranking tools/freq_corpus/fixtures/ranking/ranking.train.counts.i64`), and it keeps 131,072 of
them by default (`--proposal-rows`). The ordinary full-vocabulary output head is retained.

The built-in recipes are ordinary Python functions in
[`official_recipes.py`](../tools/convert/official_recipes.py):

| Recipe | Main representation choices | Additional source |
|---|---|---|
| `qwen3_8_flash_next_nvfp4` | Qwen3.8-Flash-Next recipe A: every tensor as NVIDIA stores it (routed experts as exact `nvfp4_mul` banks, the FP8 n-gram table in its own volume); only the MTP drafter re-quantized (Q8 projections, Q4 experts) ([guide](qwen3_8-flash-next.md)) | None |
| `qwen3_8_flash_next_nvfp4_dense8` | Recipe B (Dense8): recipe A plus Q8 for the dense projection classes that dominate per-token weight reads (GDN, QSA output, shared experts, hyper-connection mixers, PLE projections, `lm_head`) | None |
| `qwen3_8_flash_next_nvfp4_orcarouter` | Recipe C (the production artifact): the orcarouter weight-only export bit-exact — `nvfp4_mul` routed experts (W4A16), row-scaled FP8 GDN/QSA and shared-expert projections (W8A16), Q8 mixers, PLE and `lm_head` ([guide](qwen3_8-flash-next.md)) | None |
| `qwen3_8_flash_next_fp8` | Qwen's official FP8 checkpoint bit-exact: `fp8_e4m3fn_b128` routed experts (E4M3FN codes, BF16 128×128 tile scales, W8A16), BF16/FP32 tensors unchanged, the MTP drafter re-quantized (`q2_g64_fp16` experts) | None |
| `qwen3_8_flash_next_gsq_rco_iq3s` | ISTA-DASLab's GSQ-RCO IQ3_S GGUF bit-exact: every GGML block format stored verbatim, dense tiled formats in 16-row tiles, routed experts as ggml banks, A16 everywhere | `--gguf` |
| `qwen3_8_flash_next_dflash2` | Qwen4 DFlash2 drafter as a companion artifact (`--components dflash2`): `q8_g32_fp16` projections, BF16 dynamic-convolution kernel projections, selector and norms (supports both non-causal Flash-Next and causal Qwen4-35B-A3B drafters) | `dflash2` |
| `qwen4_35b_a3b_q8` | Qwen4-35B-A3B weight-only symmetric Q8 (W8A16): `ggml_q8_0` routed expert banks, `q8_g32_fp16` dense projection classes and `lm_head`, BF16 routers/QSA inputs/embedding/vision tower, and BF16 PLE n-gram volume | None |
| `qwen4_dflash2` | Alias for `qwen3_8_flash_next_dflash2` | `dflash2` |
| `glm5_3_flash_nvfp4_orcarouter` | GLM-5.3-Flash NVFP4 (default): compressed-tensors `nvfp4_mul` routed experts (W4A16, 4096×2048), BF16 dense projections, embedding, head and vision tower, FP32 routers, norms and mHC scalars ([design](maintainer/glm5_3-flash-design.md)) | None |
| `glm5_3_flash_nvfp4_orcarouter_q8dense` | Opt-in Q8-dense variant of `glm5_3_flash_nvfp4_orcarouter`: KDA q/k/v/o, MLA query down/latent/up/output, dense MLP and shared experts quantized to `q8_g32_fp16`; embedding, `lm_head`, control projections, `k_b`/`v_b` and indexer stay BF16 | None |
| `glm5_3_flash_gcsa_gguf` | GCSA-AiLab RCO-GSQ GGUF bit-exact: `ggml_expert_*_v1` banks (Q4_K/Q3_K/Q2_K, A16), `q8_g32_fp16` dense projections, BF16 embedding (decoded from GGUF Q8_0), BF16 `lm_head`/`query_down` and FP32 `A_log` (verified against the GGUF from `--model`), BF16 MLA/KDA control tensors, FP32 norms/routers/mHC; no MTP; vision tower imported from `--model` when `vision` is selected | `--gguf` |
| `glm5_3_flash_dflash2` | GLM-5.3-Flash DFlash2 companion drafter (`--components dflash2`): `q8_g32_fp16` projections, BF16 norms/selector/feature fusion | `dflash2` |
| `deepseek_v41_exl3` | DeepSeek-V4.1-Flash EXL3 bit-exact: `exl3_mul1_v1` dense matrices and `exl3_expert_mul1_v1` routed expert banks (A16), BF16/FP32 tensors unchanged (FP16 stored as exact FP32), plus sibling `.engram` FP8 volume from `--engram-dir` ([guide](deepseek-v4_1-flash.md)) | `--engram-dir` (optional, defaults to `--model`) |
| `deepseek_v41_dspark` | DeepSeek-V4.1-Flash embedded 3-layer 3.0 bpw EXL3 DSpark companion drafter (`--components dspark`, alias for `deepseek_v41_exl3` on the companion component) | None (embedded in `--model`) |

These names select conversion choices. Runtime execution is selected from the architecture,
configuration and actual bindings stored in the artifact. `--name` sets the public model name;
it does not select kernels.

For GLM-5.3-Flash NVFP4 (with its vision tower included by default when present):

```bash
python3 -m tools.convert \
  --model /path/to/GLM-5.3-Flash-Uncensored-NVFP4 \
  --recipe glm5_3_flash_nvfp4_orcarouter \
  --components text,vision,mtp \
  --proposal \
  --name glm-5.3-flash \
  --out models/GLM-5.3-Flash-Uncensored-NVFP4-Infernix.infernix
```

MTP and Vision use the main source. DeepSeek-V4.1's DSpark companion (`--components dspark`) also
reads its embedded 3-layer weights from `--model`, while its external Engram shards come from
`--engram-dir` (defaulting to `--model`). DFlash and DFlash2 use the corresponding named source, supplied
as `--source dflash=PATH` or `--source dflash2=PATH`. An artifact may contain several optional
components; the Engine loads only the ones selected at startup, including at most one speculative
backend. Component availability and startup selection are independent.

Keep a checkpoint's MTP layer in the artifact: convert it whenever the checkpoint has one, even when
another drafter (DFlash2) will run. MTP is optional at run time, never at conversion: the Engine
binds the MTP weights and allocates their state only with `--spec mtp`, so an unused MTP layer costs
disk space and nothing else, and the artifact can still run MTP later without a reconversion.
GLM-5.3-Flash's converter stores the layer (component `mtp`) with the text model; its engine runs
DFlash2 only. The same converter stores the checkpoint's vision tower as a `vision` component
(every tower tensor BF16 as the checkpoint keeps it, and the checkpoint's `processor_config.json`
— a single file holding the image and the video processor — kept byte for byte as the component's
one resource) by default; `--components text` converts text only, and a checkpoint without
`model.visual.*` tensors converts text only regardless. The GLM engine binds `vision` when started
with `--vision` (streaming the tower from pinned RAM with `--vision-offload on`).

A Qwen3.8-Flash-Next DFlash2 drafter is converted on its own, into a companion artifact that runs
beside any Flash-Next artifact (`--spec dflash2 --draft-model FILE`): `--components dflash2` alone,
with `--model` naming any Flash-Next checkpoint for its config and tokenizer (no weights are read
from it):

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-Flash-Next-FP8 \
  --source dflash2=/path/to/Qwen3.8-Flash-Next-DFlash2 \
  --components dflash2 \
  --recipe qwen3_8_flash_next_dflash2 \
  --name Qwen3.8-Flash-Next-DFlash2-Infernix \
  --out models/Qwen3.8-Flash-Next-DFlash2-Infernix.infernix
```

The recipe stores the drafter with
`q8_g32_fp16` projections (absmax scales; the context K/V projections share the block's K/V words),
BF16 dynamic-convolution kernel projections, selector projection and codebooks, norms and base
kernels. The drafter reuses the main artifact's token embedding and its text or proposal head, so
the companion holds none of them (776 MB). See [container §4.3](maintainer/artifact-container.md#43-companion-artifacts).

## Change part of a recipe

Save the following as `my_recipe.py`:

```python
from tools.convert.official_recipes import qwen3_8_flash_next_nvfp4_dense8


def configure(model, recipe, sources):
    qwen3_8_flash_next_nvfp4_dense8(model, recipe, sources)
    recipe.assign(
        "text/layers/0/moe/shared/down",
        format="q6_g64_fp16",
        method="grouped_absmax",
    )
```

Run it with the same source and component selection:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --recipe my_recipe.py \
  --components text,vision,mtp \
  --proposal \
  --out models/my_qwen.infernix
```

The default entry function is `configure`; `--recipe my_recipe.py:customize` selects another
function. Alternatively, use an official `--recipe` and put only the changes in an `--override`
file. Overrides run after the base recipe and optional proposal-head setup.

`model.parameters` maps logical names to their shape, source and mathematical inputs. To see the
available names for your selected components, a recipe can print them:

```python
for name, parameter in model.parameters.items():
    print(name, parameter.shape, parameter.inputs)
```

`recipe.assign` accepts one name, a list of names, or shell-style patterns such as
`text/layers/*/mlp/down`. A selector that matches nothing fails. Assignments run in Python order;
later assignments replace only the explicitly supplied choices. Changing `format` does not
automatically change `method`. Use `layout="auto"` to select the registered layout for the format
when overriding an earlier explicit layout choice.

The principal choices are:

| Argument | Meaning |
|---|---|
| `format` | Persistent numeric format |
| `layout` | Physical encoding; inferred from format unless explicitly set |
| `method` | Built-in method name or Python callable |
| `source` | Logical values or encoded rows from the selected source |
| `parameters` | JSON-serializable numerical parameters passed to the method |
| `rows=(begin, end)` | Override complete leading-axis rows in a half-open range |
| `activation_policy` | Permission for activation precision at the parameter's mathematical inputs |

For example, `rows=(0, 128)` can give the first 128 rows a different format. This creates multiple
physical parts when necessary. The container can represent that result; the intended Op must also
support consuming those parts. Current native projections generally require a contiguous parent
region, so arbitrary splits of one projection are not automatically executable.

## Formats, methods and activation precision

The converter currently writes these formats:

| Format | Built-in method for floating-point input | Import of already encoded input |
|---|---|---|
| `bf16`, `fp32`, `int32` | `cast_direct` | Direct words through the source reader |
| `q2_g64_fp16`, `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16` | `grouped_absmax` | Supply a custom method/source if needed |
| `fp8_e4m3fn_row_bf16` | `fp8_row_maxabs` | `import_encoded` |
| `nvfp4` | `nvfp4_absmax`, `nvfp4_mse` | `import_encoded` |
| `nvfp4_mul`, `fp8_e4m3fn_b128`, the `ggml_*` block formats | — | Imported verbatim by the Flash-Next recipes: expert banks from NVIDIA's, Qwen's FP8 or a GGUF checkpoint ([guide](qwen3_8-flash-next.md#convert)) |

`grouped_absmax` stores one FP16 scale per group and signed integer codes. `fp8_row_maxabs` first
rounds input values to BF16, then produces E4M3FN codes and one BF16 multiplier per row.
`nvfp4_absmax` maps each 16-value group's largest magnitude to the largest E2M1 code (6) through
an E4M3FN group scale, with one FP32 divisor for the whole parent; `nvfp4_mse` evaluates every
positive finite E4M3FN group scale and keeps the one with the least squared reconstruction error
(ModelOpt's NVFP4 weight-MSE scale sweep), so it is never worse, group by group, than any fixed
max-magnitude target at the same divisor. Both round codes to nearest with ties to even. They quantize weights only: an `AllowA4` use still needs its activation
divisor supplied through `recipe.use`, so for an uncalibrated parent use `A16Only`.
`import_encoded` preserves compatible code and scale words, including NVFP4's matrix weight divisor.
It does not dequantize and requantize them.

The exact numeric and packing rules are in [numeric formats](maintainer/tensor-formats.md) and
[storage layouts](maintainer/storage-layouts.md). Source format names alone do not establish
compatibility: scale direction, granularity, code meaning and axis order must also match.

Activation permissions are independent of the stored weight format:

| Policy | Permitted activation paths |
|---|---|
| `A16Only` | A16 |
| `AllowA8` | A16, A8 |
| `AllowA4` | A16, A8, A4 |

They permit choices; they do not force a kernel to use the lowest precision. A fused operation that
shares one activation across several projections must respect the intersection of their
permissions. `recipe.use(parameter, input_name, ...)` can set one mathematical input independently;
the names are available in `parameter.inputs`.

An NVFP4 A4 input requires a positive finite activation divisor. `import_encoded` obtains it from
the selected source, or a recipe supplies it through
`recipe.use(..., auxiliaries={"activation_input_divisor": value})`. Shared weights retain separate
Use records; sharing weights does not share calibration implicitly.

## Fused parents and logical projections

The Qwen adapter exposes Q, K, gate and V separately, even when they came from fused source tensors.
It also supplies finite packing groups for attention, GDN, MLP and MoE. Compatible selections are
packed into a shared parent automatically by the built-in methods.

For example, an override can assign all four full-attention input projections together so they pack
into one single-parent FP8 weight:

```python
def configure(model, recipe, sources):
    for layer, kind in enumerate(model.config["layer_types"]):
        if kind != "full_attention":
            continue
        prefix = f"text/layers/{layer}/attention/"
        recipe.assign(
            [prefix + role for role in ("query", "key", "gate", "value")],
            format="fp8_e4m3fn_row_bf16",
            layout="auto",
            method="fp8_row_maxabs",
            activation_policy="AllowA8",
        )
```

Use this file as `--override` after an official Qwen4 recipe such as
`qwen3_8_flash_next_nvfp4_dense8`. It leaves the other parameters under that recipe. The adapter
handles source Q/gate row order; the override works with logical projections. Changing their
representation can change numerical results and the physical kernels.

For explicit organization, `recipe.group([names...])` concatenates compatible selections in the
given order, `recipe.separate(names)` disables automatic grouping for those parameters, and
`recipe.share(parameter, target)` binds equal-shaped parameters to the same physical data.
Explicit groups must be disjoint and use unsplit selections with matching format, layout, method
and method parameters. NVFP4 parents also require a common weight divisor. Automatic grouping is
limited to built-in methods; custom methods can request explicit groups.

Grouping chooses storage. Model execution code chooses the supported fused implementation. The
loader uploads the stored representation, without repacking an inconvenient arrangement.

## Read another source

`--model` supplies the main config, default resources and the source named `base`. Add other
Safetensors sources with repeated `--source NAME=PATH`; they are opened when used. Single-file
Safetensors and indexed shards are supported. Additional tensor-only sources can omit model config;
sources carrying config are checked against the relevant model geometry.

To replace a logical parameter from another compatible checkpoint in a recipe:

```python
name = "text/layers/0/mlp/down"
recipe.assign(
    name,
    source=model.source(name, sources["alternate"]),
    format="q6_g64_fp16",
    method="grouped_absmax",
)
```

Supply `--source alternate=/path/to/alternate-checkpoint`. `model.source` applies the architecture's
source-name and axis mapping, including Q/gate extraction. The built-in compressed-tensors reader
understands the implemented per-row FP8 and NVFP4 code/scale conventions. It can expose decoded
values for another quantizer or encoded rows for exact import.

For another file format or quantization convention, provide a `LogicalSource`. Its value reader
accepts flat C-order element bounds and returns exactly that range. For example, a recipe can read
a logical matrix from a NumPy file stored beside the recipe:

```python
from pathlib import Path
import numpy as np
import torch
from tools.convert.sources.logical import LogicalSource


def configure(model, recipe, sources):
    name = "text/layers/0/mlp/down"
    path = Path(__file__).with_name("mlp-down.npy")
    data = np.load(path, mmap_mode="r")
    if tuple(data.shape) != model.parameters[name].shape or not data.flags.c_contiguous:
        raise ValueError("mlp-down.npy must have the logical shape and C-order storage")

    def read_values(begin, end):
        values = data.reshape(-1)[begin:end].astype(np.float32, copy=True)
        return torch.from_numpy(values)

    source = LogicalSource(tuple(data.shape), str(path), read_values)
    recipe.assign(name, source=source, format="q6_g64_fp16", method="grouped_absmax")
```

Use this as an override. The NumPy file must already follow the logical row/column order. For an
unfamiliar quantized source, its reader performs the corresponding decoding before returning
values. To preserve existing compatible encoded words, also provide `read_encoded` returning
`EncodedRows`, and the format's required divisor accessors. Their definitions are in
[`sources/logical.py`](../tools/convert/sources/logical.py).

## Convert from a GGUF quant instead of the full checkpoint

The base `--model` checkpoint only needs to supply `config.json` and the frontend
resources (tokenizer, chat template, generation config); it does not need every
weight tensor present. If you already have a GGUF export of the model -- F16, or a
ggml quant level such as `Q8_0` or `Q4_K_M` -- an override recipe can read the actual
tensor values from that file instead of downloading the multi-gigabyte Safetensors
checkpoint again. Keep only the checkpoint's small config/tokenizer files locally, and
pass the GGUF file as a named `--source`:

```bash
python3 -m tools.convert \
  --model /path/to/checkpoint-config-only \
  --recipe qwen3_8_flash_next_nvfp4_dense8 \
  --source quantized=/path/to/model-Q4_K_M.gguf \
  --override use_gguf_source.py \
  --out models/my_qwen.infernix
```

`tools/convert/sources/gguf.py` reads the GGUF file (via the `gguf` package --
`pip install gguf`; it performs the actual block dequantization, since GGUF's quant
byte layouts are intricate enough that reusing the maintained ggml-org reader beats
reimplementing them) and exposes its tensors as FP32 values. Because GGUF tensor
names never match the HF Safetensors names a recipe's `source_name`s are written
against (`model.layers.0.self_attn.q_proj.weight` vs. `blk.0.attn_q.weight`), and
some architectures reorder tensors on export, `HFAliasSource` wraps a `GGUFSource`
with an explicit `{hf_name: gguf_name}` map (plus optional per-tensor transforms)
so it satisfies the same interface a recipe already expects from `sources["..."]`.

`use_gguf_source.py` (using a family's GGUF name map, such as `qwen35_vision_name_map` in
`tools/convert/qwen_common.py` or a custom `{hf_name: gguf_name}` dictionary):

```python
from tools.convert.sources.gguf import HFAliasSource


def configure(model, recipe, sources):
    gguf_source = sources["quantized"]  # opened as a GGUFSource because the path ends in .gguf
    name_map = { ... }  # explicit {hf_tensor_name: gguf_tensor_name} mapping
    quantized = HFAliasSource(gguf_source, name_map)
    for name, parameter in model.parameters.items():
        if parameter.source_factory is None:
            continue
        recipe.assign(name, source=model.source(name, quantized))
```

Parameters whose HF source name isn't in `name_map` (mixture-of-experts routing,
MTP, vision, ...) fail with a clear "no GGUF tensor mapped for ..." error rather
than silently reading the wrong bytes; extend `name_map`/`transforms` for those
before assigning them too, or leave them assigned to the base recipe's original
source by only looping over the names you've actually mapped.

### MTP, vision, and DFlash2 from GGUF

`--components text,vision,mtp,dflash2` works with GGUF sources too, matching a
normal multi-component conversion, though each component needs its own wiring:

- **MTP** is usually exported as a *separate* GGUF file (llama.cpp names these
  `mtp-*.gguf`), not fused into the main model's file. Pass it its own
  `--source mtp_quantized=mtp-*.gguf` and wrap that in its own `HFAliasSource`.

- **Vision** is exported as a separate `mmproj-*.gguf` file (GGUF architecture
  `clip`, not the text model's `qwen35`/`qwen35moe`) covering the ViT tower and
  the projector MLP. `qwen35_vision_name_map(depth, hidden_size=..., patch_size=...,
  temporal_patch_size=..., ...)` in `tools/convert/qwen_common.py` builds its name
  map from the checkpoint's own
  `vision_config`. It also needs a `--source vision_quantized=mmproj-*.gguf`.
  One tensor needs more than a name/value transform: the patch-embed Conv3d
  kernel's temporal dimension is split across two separate GGUF tensors
  (`v.patch_embd.weight` / `.weight.1`), which `HFAliasSource`'s `composites`
  argument reassembles by reading both from the underlying `GGUFSource` and
  stacking them -- see its docstring if you need the same pattern elsewhere.

- **DFlash2** needs no GGUF-specific code at all in the cases seen so far: it's
  a small enough draft head that a plain Safetensors checkpoint for it is the
  normal way to get one, and `tools.convert` already reads that natively via
  `--source dflash2=PATH` plus `--components dflash2` -- the same mechanism
  `qwen3_8_flash_next_dflash2`'s example above already uses. An override recipe
  only needs to touch `dflash2/*` parameters if you actually have a GGUF export
  of the draft head to source them from instead.

`qwen35_vision_name_map` was checked against a real checkpoint/GGUF pair: vision
uses LayerNorm (no +1 norm shift), and the patch-embed temporal split reassembles
to the exact original kernel (the vision map does not cover deepstack layers).

This keeps every format/method choice the base recipe already made; only the byte
source for each parameter's values changes. Formats needing
higher source fidelity than the GGUF file provides will simply re-quantize its
already-lossy values -- e.g. re-deriving `q4_g64_fp16` from a `Q4_K_M` source
compounds two rounds of quantization error. Prefer the highest-fidelity GGUF you
have (F16 or `Q8_0`/`Q6_K`) as the source when the target format is more precise
than the GGUF's own quant level.

Run `python3 -m tools.convert.sources.gguf /path/to/model.gguf` to list every tensor
name, shape and ggml type in your file, and see `tools/convert/qwen4_gguf.py` and
`tools/convert/glm5_next_gguf.py` for complete MoE GGUF importers. Verify a full conversion's outputs (`tools.artifact.inspect`, then the
normal CLI/serving smoke test) before relying on it -- name-mapping mistakes for a
component this map doesn't cover fail as a missing-tensor error, but a wrong
element ordering for a component it does claim to cover would not.

## Write a conversion method

A method receives a `PrepareRequest` and returns `request.job(produce=...)`. Preparation validates
the target and determines auxiliary values. The `produce` function reads bounded source regions
and writes values or codes/scales through `TensorOutput`; the writer owns placement and file I/O.

This example adds explicit clipping before the existing grouped quantizer. It demonstrates the
method interface; the clipping threshold is a numerical choice made by the recipe author.

```python
import math
import torch
from tools.artifact.formats import QuantFormat, get_format
from tools.convert.quantization.groupwise import quantize_matrix


def clipped_grouped(request):
    if len(request.target.shape) != 2 or not isinstance(
        get_format(request.target.format), QuantFormat
    ):
        raise ValueError("clipped_grouped requires a grouped-integer matrix")
    limit = float(request.parameters["clip"])
    if not math.isfinite(limit) or limit <= 0 or request.rows_per_chunk <= 0:
        raise ValueError("clip and rows_per_chunk must be positive")
    n, k = request.target.shape

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            values = request.values(begin * k, end * k).reshape(end - begin, k)
            if not bool(torch.isfinite(values).all()):
                raise ValueError("source contains non-finite values")
            encoded = quantize_matrix(
                values.clamp(-limit, limit),
                request.target.format,
                device=request.device,
            )
            output.write_codes(begin, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def configure(model, recipe, sources):
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method=clipped_grouped,
        parameters={"clip": 1.0},
    )
```

Use this as an override. `request.values` traverses the prepared logical inputs in parent order,
including explicit groups. `output.write_codes` performs the registered packing and validates
codes/scales; the method should not duplicate that byte-layout logic. Direct output uses
`output.write_values`. Keep source blocks and temporary device tensors bounded to the method's
working set. `--rows-per-chunk` defaults to 512; custom methods own how they use it.

## Resources, files and inspection

Text includes `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and
`generation_config.json`. Vision adds its image and video processor configs. Resources come from
`--model`; `--resource ROLE=PATH` replaces a selected resource:

```text
--resource chat_template.jinja=/path/to/chat_template.jinja
```

The official conversion examples select these maintained templates:

| Model | Template | Defaults |
|---|---|---|
| Qwen3.8-Flash-Next / Qwen4 | [qwen3_8.jinja](../tools/chat_templates/qwen3_8.jinja) | thinking on; effort `xhigh`; closed-turn reasoning retained |
| Qwen (closed-turn omission variant) | [qwen3_6.jinja](../tools/chat_templates/qwen3_6.jinja) | thinking on; closed-turn reasoning omitted |

Use your own Jinja file to change the artifact's default template. A startup
[`--chat-template FILE`](cli.md#text-input) overrides the stored template.
`generation_config.json` is preserved; sampling presets remain determined by the architecture
and explicit application/request settings.

The default maximum file size is 32,000,000,000 bytes, including framing. Smaller artifacts remain
one file. Larger artifacts use an entry such as `models/my_qwen.ninfer` plus
`my_qwen.ninfer.part-0001`, `my_qwen.ninfer.part-0002`, and so on in the same directory. Pass only the
entry path to the engine and keep all its recorded parts together. `--max-file-bytes` changes the limit.

Conversion writes `models/my_qwen.ninfer.conversion.json` alongside the artifact, recording sources,
methods, formats, component configs, files and timing. Existing output files are not overwritten.
The report is useful for reproducing a recipe; the Engine reads the artifact itself.

```bash
python3 -m tools.artifact.inspect models/my_qwen.ninfer --objects --bindings
python3 -m tools.artifact.inspect models/my_qwen.ninfer --json
```

Inspection reads directory facts without running inference.

```bash
python3 -m tools.artifact.rename models/my_qwen.ninfer my_qwen.infernix
```

Renaming moves a whole file set in place, for example a `.ninfer` artifact to `.infernix`: the parts
take the new entry's names and the entry's file table is rewritten inside its existing directory
space, so no payload moves. `--numbered` names the files as numbered shards instead,
`my_qwen-00001-of-00003.infernix` (the entry, the file to open) to `my_qwen-00003-of-00003.infernix`.
The conversion report follows; other sidecars (an n-gram volume, a saved expert state) are listed
and keep their names.

Conversion rejects missing logical coverage, invalid source geometry, unsupported encodings and
invalid method output. Actual Op
support is checked by consumers during preparation, resource queries, warmup or execution. A
valid file may need additional Op support before its chosen combination can run. Exercise the
phases and optional components you intend to use through the normal [CLI](cli.md) or
[serving](serving.md) route.
