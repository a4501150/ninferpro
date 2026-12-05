# Qwen3.8-Flash-Next (`Qwen4ExpForCausalLM`)

ninferpro runs four checkpoint conversions of Qwen3.8-Flash-Next on one `sm_120a` GPU: NVIDIA's
NVFP4 checkpoint (recipes A and B), weight-only NVFP4 exports such as orcarouter (recipe C,
production default), ISTA-DASLab's GSQ-RCO IQ3_S GGUF bit-exactly, and Qwen's official FP8
checkpoint. The 24,576 routed experts (63 GiB for NVFP4) live across VRAM, RAM, and SSD through
the shared offload runtime ([Expert placement](expert-placement.md)).

Internal architecture, per-layer decode pipeline, QSA/YaRN math, and qualification evidence live
in [Qwen3.8-Flash-Next design](maintainer/qwen3_8-flash-next-design.md).

## Requirements

- **GPU.** One `sm_120a` card. A 96 GB card holds all 24,576 NVFP4 experts in VRAM (`vram=100%`:
  90.6 GiB process VRAM with INT8 KV, 6 lanes, 262,144-token context). A 32 GB card holds ~9,000
  expert frames and serves the rest from RAM/SSD over PCIe (x16 strongly preferred over x8).
- **RAM.** `vram=100%` uses ~12.8 GiB process RAM (8 GiB Host prefix cache plus engine heap).
  Holding every routed expert in RAM needs ~64.5 GiB pinned for NVFP4, 46.9 GiB for IQ3_S GGUF, or
  112.6 GiB for FP8. See [Expert placement](expert-placement.md#vram-and-host-ram-budgets) for the
  VRAM and Host RAM ledgers.
- **Disk.** ~80 GB for the NVFP4 artifact plus the PLE n-gram volume (52 GB FP8, 29.1 GB IQ4_NL,
  or ~109 GB BF16) on a fast NVMe drive (random 4 KiB reads).

## Convert

### NVFP4 checkpoints (recipes A, B, C)

| Recipe | Source / artifact | Dense projections and `lm_head` | Expert arithmetic |
|---|---|---|---|
| **A** `qwen3_8_flash_next_nvfp4` | NVIDIA NVFP4 | Bit-exact BF16 (80.4 GB) | Exact W4A4 |
| **B** `qwen3_8_flash_next_nvfp4_dense8` | NVIDIA NVFP4 | `q8_g32_fp16` (76.9 GB; faster decode) | Exact W4A4 |
| **C** `qwen3_8_flash_next_nvfp4_orcarouter` (production) | orcarouter NVFP4 (weight-only) | FP8 dense + recipe B BF16 classes | Exact W4A16 |

Pass `--proposal` for `--lm-head-draft`, `--resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja`
for the maintained Qwen3.8 chat template, and `--ngram-reuse <volume>` when sharing an existing
n-gram volume across artifacts:

```bash
python -m tools.convert --model <orcarouter NVFP4 dir> \
  --recipe qwen3_8_flash_next_nvfp4_orcarouter --components text,vision,mtp --proposal \
  --device cpu --name Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --out <dir>/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.infernix \
  --ngram-out <nvme>/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.ngram
python -m tools.artifact.rename <dir>/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.infernix \
  Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.infernix --numbered
python -m tools.flash_next.verify_artifact --model <checkpoint> --artifact <part 1> --ngram <volume>
```

### GGUF import (ISTA-DASLab GSQ-RCO IQ3_S)

Recipe `qwen3_8_flash_next_gsq_rco_iq3s` imports GGUF blocks byte for byte (`IQ2_S`–`IQ4_NL`
experts, `Q4_K`–`IQ4_NL` dense tiles, 56.8 GB total, 46.9 GiB experts, 29.1 GB `IQ4_NL` n-gram
volume), computed with exact BF16-activation integer arithmetic. Fetch the MTP weights from a
pinned Qwen checkpoint and pass `--mmproj` for the BF16 vision tower:

```bash
python -m tools.convert.fetch_tensors --repo Qwen/Qwen3.8-Flash-Next-FP8 \
  --revision 236dfdf285828023ca3bcd3f37366c58a3469b13 \
  --out <dir>/Qwen3.8-Flash-Next-FP8-partial --pattern "mtp.*"
python -m tools.convert --model <dir>/Qwen3.8-Flash-Next-FP8-partial \
  --gguf <IQ3_S-00001-of-00002.gguf> --gguf <IQ3_S-00002-of-00002.gguf> \
  --mmproj <mmproj-BF16.gguf> --recipe qwen3_8_flash_next_gsq_rco_iq3s \
  --components text,vision,mtp --proposal --device cpu \
  --name Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix \
  --out <dir>/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.infernix \
  --ngram-out <nvme>/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.ngram
```

### Official FP8 checkpoint

Recipe `qwen3_8_flash_next_fp8` imports `Qwen/Qwen3.8-Flash-Next-FP8` bit-exactly (`fp8_e4m3fn_b128`
experts, 132.7 GB total, 112.6 GiB experts) with the BF16 n-gram volume (`--ngram-reuse`):

```bash
python -m tools.convert --model <dir>/Qwen3.8-Flash-Next-FP8 --recipe qwen3_8_flash_next_fp8 \
  --components text,vision,mtp --proposal --device cpu --name Qwen3.8-Flash-Next-FP8-Infernix \
  --out <dir>/Qwen3.8-Flash-Next-FP8-Infernix.infernix \
  --ngram-reuse <nvme>/Qwen3.8-Flash-Next-BF16.ngram
```

### DFlash2 companion drafter

```bash
python -m tools.convert --model <checkpoint dir> \
  --source dflash2=<incoai/Qwen3.8-Flash-Next-DFlash2 dir> \
  --components dflash2 --recipe qwen3_8_flash_next_dflash2 --device cpu \
  --name Qwen3.8-Flash-Next-DFlash2-Infernix \
  --out <dir>/Qwen3.8-Flash-Next-DFlash2-Infernix.infernix
```

### Qwen4-35B-A3B (weight-only Q8 + causal DFlash2)

Weight-only Q8 quantization (`q8_g32_fp16` dense + `GGML_Q8_0` routed experts, no calibration data
needed) and companion causal DFlash2 conversion:

```bash
python -m tools.convert --model <Qwen4-35B-A3B checkpoint dir> \
  --recipe qwen4_35b_a3b_q8 --components text,vision,mtp --proposal --device cpu \
  --name Qwen4-35B-A3B-Q8-Infernix \
  --out <dir>/Qwen4-35B-A3B-Q8-Infernix.infernix \
  --ngram-out <nvme>/Qwen4-35B-A3B-BF16.ngram

python -m tools.convert --model <Qwen4-35B-A3B checkpoint dir> \
  --source dflash2=<RadixArk/Qwen4-35B-A3B-Dflash2 dir> \
  --components dflash2 --recipe qwen4_35b_a3b_dflash2 --device cpu \
  --name Qwen4-35B-A3B-DFlash2-Infernix \
  --out <dir>/Qwen4-35B-A3B-DFlash2-Infernix.infernix
```

## Run

Production uses `configs/Qwen3.8-Flash-Next.toml` (`vram=100%` by default on a 96 GB card):

```bash
build/apps/infernix-serve --config configs/Qwen3.8-Flash-Next.toml
```

Or override a profile from the command line (for example, switching a smaller card off `vram=100%`):

```bash
build/apps/infernix-serve --config configs/Qwen3.8-Flash-Next.toml --experts vram=50%,ram=50%
```

Or pass every required engine and serve flag directly on the command line:

```bash
infernix-serve <artifact>.infernix --host 0.0.0.0 --port 8000 \
  --ngram-volume Qwen3.8-Flash-Next-BF16.ngram --ngram-residency volume \
  --kv-dtype int8 --max-context 262144 --kv-capacity 1572864 --max-concurrency 6 \
  --experts vram=100% --prefill-chunk 16384 --prefill-chunk-beside-decode 1024 \
  --cpu-expert-workers 14 --cpu-expert-jobs 16 --cpu-pcie-share 104 \
  --host-context-mib 8192 \
  --spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix \
  --draft-tokens auto --lm-head-draft --vision --vision-offload on
```

Model-specific options:

- **KV cache (`--kv-dtype`, `--rope-yarn-factor`).** Production uses `int8` (`INT8-G64`, 3.82 GB
  per 262K context across 13 KV layers; preferred across all models for higher accuracy than `fp8`
  at minimal extra VRAM). Also supports `fp8` (3.74 GB per 262K), `bf16`, `nvfp4`,
  `k8v4`, `vq2`, and `k4v2`. Native context is 262,144; `--rope-yarn-factor F` (`1..4`) extends the
  ceiling to `262144 * F` (up to 1,048,576; set `--max-context` alongside it).
- **Elastic KV under partial VRAM placements.** When not all experts sit in VRAM, startup maps
  only the first 32K tokens of KV and grows into expert frames on demand, returning freed memory
  when requests finish (resident `vram=100%` maps the full KV pool upfront).
- **Prefill chunking (`--prefill-chunk`, `--prefill-chunk-beside-decode`).** Production uses
  `--prefill-chunk 16384`. While another lane decodes, prompts split to
  `--prefill-chunk-beside-decode` (`1024` in production) and ride inside the decode round's
  Forward (mixed rounds).
- **Speculation (`--spec dflash2` or `--spec mtp`, `--ngram-draft-tokens`).** DFlash2
  (`--draft-tokens auto --lm-head-draft`, 776 MB companion artifact) is recommended and runs
  batched drafting at any concurrency with an online cost fit. MTP (`--spec mtp --draft-tokens
  auto`) uses the bundled MTP layer (1.34 GB experts) with `--spec-min-p` (0 by default). N-gram
  copy proposals (`--ngram-draft-tokens`) work alone or alongside either ([ngram](ngram.md)).
- **Vision (`--vision`, `--vision-offload on|off`).** `on` streams the 856 MiB vision tower from
  pinned RAM through lent expert frames (or temporary device allocation under `vram=100%`).
- **Chat template.** Older artifacts converted without `--resource chat_template.jinja=...` reject
  non-leading system messages; pass `--chat-template tools/chat_templates/qwen3_8.jinja`.
- **Approximate tail skip (`--expert-tail-skip R`, `1..9`, off by default).** On decode/verify
  misses, skips non-resident experts routed only at rank `R` or lower (top-10). Trades quality for
  speed on memory-constrained placements.
- **Recurrent-depth loop adapter (`--loop-adapter FILE`, `--loop-passes T`, `--loop-cd-omega F`).**
  Loads a safetensors gated-workspace recurrent-depth adapter (such as `Looped-Qwen3.8-Flash-Next`
  `ckpt_final.safetensors` with sibling `ckpt_final.json`, supporting both `alesha-v3` and
  `looped-*-v1` schemas) onto an existing `.infernix` artifact with zero base-weight edits or
  reconversion. Loops core layers `L16..31` `T` times (`2..8`, adapter JSON default `2`) with
  isolated virtual GDN/QSA state slots, pre-folded per-pass Core/Coda LoRAs, and DFlash2 target
  feature capture from the final core pass. `configs/Qwen3.8-Flash-Next-Looped.toml` configures a
  ready-to-serve `T=2` profile (`kv-capacity = 1048576` across 16 virtual QSA layers so 100% of
  routed experts remain resident in 96 GB VRAM).

## PLE n-gram table

`--ngram-volume FILE` passes the external PLE n-gram table when it is not `<artifact>.ngram`. Any
Qwen3.8-Flash-Next artifact runs with any of the three row formats (header-detected):

| Format | Volume size | Source |
|---|---|---|
| **BF16** (production) | ~109 GB | Qwen BF16 checkpoint (`python -m tools.flash_next.ngram_bf16`) |
| **FP8** | 52 GB | NVIDIA NVFP4 checkpoint |
| **IQ4_NL** | 29.1 GB (27.1 GiB) | GSQ-RCO IQ3_S GGUF |

Building the BF16 volume:

```bash
python -m tools.convert.fetch_tensors --repo Qwen/Qwen3.8-Flash-Next --revision <sha> --out <dir> \
  --pattern "model.language_model.layers.*.ple.ple_embedding.*"
python -m tools.flash_next.ngram_bf16 --model <dir> --out <nvme>/Qwen3.8-Flash-Next-BF16.ngram --verify
```

`--ngram-residency ram|volume` chooses residency: `volume` reads on demand through a `2^20`-row
host cache (recommended for the 109 GB BF16 table); `ram` pins the whole table in RAM (fails if it
does not fit the RAM ledger).

## Prefix cache and Disk tier

`infernix-serve` enables the hybrid prefix cache unless `--no-prefix-reuse` is passed
([design §15](maintainer/qwen3_8-flash-next-design.md#15-prefix-cache-preemption-and-scheduling)).
Pass `--host-context-mib N` explicitly (production profile uses `8192`, ~110 MiB per snapshot;
`0` is allowed when `--prefix-cache-disk` is set).

**Optional SSD tier:** `--prefix-cache-disk DIR` (`--prefix-cache-disk-gib N`,
default 64 GiB) adds a persistent cuFile-backed SSD tier (GPUDirect Storage with `nvidia_fs`,
else compatibility mode). With a Host tier, a background writer copies retained snapshots to SSD so
RAM drops backed copies first; with `--host-context-mib 0`, captures write through to SSD using
354 MiB of VRAM staging. Restarts rebuild the index from its journal; changing artifact, n-gram
volume, loop adapter/passes, KV format, drafter, size, or server binary resets the directory.

## Expert placement and VRAM

All placement flags (`--experts`, `--expert-placement`, `--expert-swap`, `--expert-state`,
`--expert-stripe`), `POST /admin/expert-placement`, and VRAM/RAM ledgers are shared across
offloaded MoE models in [Expert placement](expert-placement.md).

## Performance

See the RTX PRO 6000 Blackwell placement matrix in [README.md](../README.md#measured) and the
reproduction commands in [Performance](performance.md).
