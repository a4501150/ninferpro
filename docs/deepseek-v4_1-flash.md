# DeepSeek-V4.1-Flash (`deepseek_v41`)

DeepSeek-V4.1-Flash (`DeepseekV41ForCausalLM`, serving profile
`configs/DeepSeek-V4.1-Flash-2.5bpw.toml`) imports Mia-AiLab's 2.5 bpw EXL3 (`mul1` trellis)
checkpoint bit-exactly alongside the official Engram FP8 table shards and the embedded 3-layer
3.0 bpw EXL3 DSpark drafter. It implements 4-stream manifold-constrained hyper-connections (mHC),
sparse latent attention with a 128-token BF16 sliding window plus compressed native-FP4 paged KV
and an MXFP4 DSA indexer with a bit-packed candidate mask, 15,360 routed EXL3 experts (40 layers ×
384 experts, top-6 `sqrtsoftplus` routing, plus one shared SwiGLU expert) on the shared three-tier
offload runtime ([Expert placement](expert-placement.md)), external `O_DIRECT` AIO Engram n-gram
tables on layers 1 and 14, DSML tool calls, a centralized 3-tier prefix cache with zero-token
prompt-end resume, and online per-batch DSpark speculative decoding.

## Artifacts and requirements

| Profile / artifact | Weights | Serving split (96 GB card) | Measured GPU VRAM | Host RAM (experts + prefix) |
|---|---|---|---|---|
| **EXL3 2.5 bpw + DSpark 3.0 bpw** `configs/DeepSeek-V4.1-Flash-2.5bpw.toml` | EXL3/BF16 dense 7.2 GiB, DSpark 5.10 GiB (VRAM resident), EXL3 routed experts 158.8 GiB | `vram=48%,ram=52%` | ~90.3 GiB (~2.69 GiB free on 96 GB card) | ~82.6 GiB experts + 8,192 MiB prefix |

- **GPU.** One `sm_120a` card. The checked-in profile runs 6 concurrent lanes up to 524,288 tokens
  each sharing one fixed 1,048,576-token unified native-FP4 paged KV pool (`0.87 GiB`), with
  DSpark resident in VRAM (`5.10 GiB`, 3 × 128 routed experts at 3.0 bpw). Full VRAM residency
  (`vram=100%`) exceeds 96 GB and is refused.
- **Host RAM and SSD.** Keeping the remaining 52% of routed experts in pinned Host RAM needs
  ~82.6 GiB plus the 8,192 MiB Host prefix cache and pinned I/O staging (~92 GiB free RAM total).
  Smaller-RAM hosts can assign an SSD share (`--experts vram=...,ram=...,ssd=...`) and lower
  `--host-context-mib` explicitly. The Engram table stays on NVMe (`ngram-residency = "volume"`),
  read via parallel `O_DIRECT` AIO.
- **Pure GPU + PCIe Gen5 staging.** EXL3 trellis decoding is far faster on SM120a FP16 Tensor
  Cores after PCIe Gen5 staging than on CPU workers across all batch sizes (measured by
  `infernix_moe_cpu_vs_pcie_bench`), so the checked-in profile disables CPU-served misses
  (`cpu-expert-workers = 0`, `cpu-expert-jobs = 0`, `cpu-pcie-share = "0"`).

## Convert

Convert with Python 3.11 (`.venv-convert/bin/python`; see [Weight conversion](weight-conversion.md)).
The main text conversion imports EXL3 dense matrices into `exl3_mul1_v1`, routed experts into
`exl3_expert_mul1_v1` banks, and writes the sibling `.engram` volume from the official Engram
shards (`--engram-dir`, defaulting to `--model`). The DSpark companion converts the checkpoint's
embedded 3-layer MTP/DSpark weights without needing a second source directory:

```bash
# Main text artifact + sibling .engram volume
python -m tools.convert \
  --model <Mia-AiLab DeepSeek-V4.1-Flash 2.5bpw EXL3 dir> \
  --engram-dir <official DeepSeek-V4.1-Flash Engram shards dir> \
  --recipe deepseek_v41_exl3 --components text --device cpu \
  --name DeepSeek-V4.1-Flash-2.5bpw \
  --out DeepSeek-V4.1-Flash-2.5bpw.infernix

# DSpark 3.0 bpw companion drafter (embedded in the same checkpoint)
python -m tools.convert \
  --model <Mia-AiLab DeepSeek-V4.1-Flash 2.5bpw EXL3 dir> \
  --recipe deepseek_v41_dspark --components dspark --device cpu \
  --name DeepSeek-V4.1-Flash-2.5bpw-DSpark \
  --out DeepSeek-V4.1-Flash-2.5bpw.dspark.infernix
```

## Run

Use the checked-in profile directly or through `infernix-monitor`:

```bash
build/apps/infernix-serve --config configs/DeepSeek-V4.1-Flash-2.5bpw.toml

# Or through infernix-monitor:
build/apps/infernix-monitor load DeepSeek-V4.1-Flash-2.5bpw
```

Key options specific to DeepSeek-V4.1-Flash:

- **Native-FP4 unified KV pool (`--max-context`, `--kv-capacity`).** DeepSeek-V4.1-Flash always
  stores its compressed latent KV and MXFP4 DSA indexer keys in its native-FP4 paged pool
  (`0.87 GiB` for `1,048,576` tokens, shared across 6 lanes up to `524,288` tokens each with
  incremental KV reservation and pause/Replay recovery). The bit-packed indexer candidate mask
  shrinks the 512K workspace mask 8× (from 1,024 MiB to 128 MiB). Supply `--kv-dtype int8` (as in
  the checked-in profile) to satisfy the shared strict configuration core.
- **Engram volume (`--ngram-volume`, `--ngram-residency volume`).** Defaults to
  `<artifact>.engram` when omitted; reads layers 1 and 14 via parallel `O_DIRECT` AIO, overlapped
  in 2,048-token slices behind preceding GPU layers during prefill walks.
- **DSpark speculative decoding (`--spec dspark --draft-model FILE --draft-tokens 1..5|auto`).**
  DSpark is a 3-layer VRAM-resident semi-autoregressive drafter (`block_size = 5`) that taps target
  stream means at layers 37–39, runs CUDA-Graphed propose/verify/commit with rollback-safe
  compressor and window-ring updates, and selects 0–5 verified drafts per round online via
  `RoundCostModel`. Multi-row speculation is bounded to the MoE fork route (`batch * (k + 1) <= 8`,
  so batch 5+ decodes plainly). `--spec-min-p` is supported; `--lm-head-draft` and
  `--ngram-draft-tokens` are not.
- **Prefix cache (`--host-context-mib`, `--prefix-cache-disk`, `--prefix-cache-disk-gib`).**
  Composes the centralized 3-tier cache (`src/models/common/prefix/`): VRAM KV pages + idle-lane
  GPU mirrors backed by pinned Host RAM (`8,192 MiB` in the checked-in profile) and optional cuFile
  Disk. Taps land on the prefill chunk grid, off-grid prompt-end captures are `exact_only` for
  zero-token repeat resume, and snapshots persist DSpark's 3-layer context ring alongside decoder
  window rings and compressor pooling state.
- **Prefill (`--prefill-chunk`, `--prefill-chunk-beside-decode`).** The checked-in profile sets
  `prefill-chunk = 2048` and `prefill-chunk-beside-decode = 256`, running layer-major walks over
  `ExpertStream` with layer-balanced frame lending so long prompts avoid re-reading cold experts
  per chunk.
- **Text-only (`--no-vision`).** Vision tower loading is not enabled for `deepseek_v41`; startup
  rejects `--vision`. `--expert-tail-skip` is also rejected (every routed expert is computed).

## Performance

Measured on one RTX PRO 6000 Blackwell (96 GB, PCIe Gen5 x16, Ryzen 9 9950X3D2, Linux) on the
2.5 bpw EXL3 artifact (`configs/DeepSeek-V4.1-Flash-2.5bpw.toml`, `vram=48%,ram=52%`, 6 lanes ×
524K over 1M unified native-FP4 KV pool, `cpu-expert-workers = 0`):

- **T3 live HTTP serving (`make t3 FAMILY=deepseek_v41`, DSpark `auto`, 2026-12-20):**
  `short_C1` **114 tok/s**, `ctx30k_C1` **119 tok/s**, `prefill30k` **4,020 tok/s**, `C6_agg`
  **159 tok/s** (2.69 GiB VRAM free).
- **DSpark C=1 speedup (2026-12-20):** CLI C=1 greedy decode **68 → 140–143 tok/s** (2.05–2.10×,
  256/256 bit-exact against plain decode); live T3 `short_C1` +34% (83 → 111 tok/s), `ctx30k_C1`
  +68% (71 → 119 tok/s), `C6_agg` 161 → 163 tok/s.
- **Non-DSpark T1/T2 baseline (`vram=50%,ram=50%`, plain decode):** T1 round bench 76.1 tok/s
  (`1x1`) to 302.3 tok/s (`6x1`) before the SM120a PDL/SwiGLU fusion pass (+5.8–7.9% across
  `1x1..6x1`); T2 in-process engine bench 219.6 tok/s median (`C=6`).
