# GLM-5.3-Flash (`glm5_next`)

GLM-5.3-Flash is ninferpro's default serving model (`configs/GLM-5.3-Flash.toml` for NVFP4;
`configs/GLM-5.3-Flash-GSQ.toml` for GSQ-Q4 GGUF). It implements Kimi Delta Attention (KDA),
sparse MLA over a BF16 or INT8-G64 latent KV cache with a pooled DSA indexer up to 1M context,
manifold-constrained hyper-connections (mHC), 12,096 routed experts across VRAM/RAM/SSD
([Expert placement](expert-placement.md)), DFlash2 speculative decoding, incremental KV
reservation with pause/Replay, prefix caching, and image/video input (`--vision`).

Full architecture, mathematics, kernel details, and T3 benchmark tables live in
[GLM-5.3-Flash design](maintainer/glm5_3-flash-design.md).

## Artifacts and requirements

| Profile / artifact | Weights | Serving split (96 GB card) | Measured GPU VRAM | Host RAM (experts + prefix) |
|---|---|---|---|---|
| **NVFP4 (default)** `configs/GLM-5.3-Flash.toml` | BF16 dense 15.44 GiB, NVFP4 experts 159.5 GiB | `vram=39%,ram=61%` (4,717 / 7,379 / 0) | 91,492 MiB | ~97.5 GiB experts + 13.81 GiB prefix |
| **GSQ-Q4 GGUF** `configs/GLM-5.3-Flash-GSQ.toml` | Q8 dense 9.25 GiB, Q4_K/Q3_K/Q2_K experts 118.1 GiB | `vram=59%,ram=41%` (7,098 / 4,998 / 0) | 92,512 MiB | ~63.4 GiB experts + 13.81 GiB prefix |

- **GPU.** One `sm_120a` card. Both serving profiles stay under the 95 % VRAM cap (92,993 MiB on
  an RTX PRO 6000 Blackwell) with 6 lanes up to 524,288 tokens sharing a 1,048,576-token INT8 KV
  pool (`6.36 GiB`), DFlash2 `auto`, and `--vision`. Full VRAM residency (`vram=100%`) exceeds
  96 GB and is refused.
- **Host RAM.** Keeping every off-GPU expert in RAM needs ~115 GiB free for NVFP4 or ~82 GiB free
  for GSQ-Q4 (including the auto-sized Host prefix tier, pinned embeddings, and streamed vision
  tower). Smaller-RAM hosts can assign an SSD share (`--experts vram=...,ram=...,ssd=...`); the
  auto Host prefix tier automatically clamps to spare RAM after RAM experts so it never forces
  experts to SSD.

## Convert

Convert with Python 3.11 (`.venv-convert/bin/python`; see [Weight conversion](weight-conversion.md)):

```bash
# NVFP4 (orcarouter) + vision
python -m tools.convert --model <orcarouter GLM-5.3-Flash NVFP4 dir> \
  --recipe glm5_3_flash_nvfp4_orcarouter --components text,vision --device cpu \
  --name GLM-5.3-Flash-Uncensored-NVFP4-Infernix \
  --out GLM-5.3-Flash-Uncensored-NVFP4-Infernix.infernix

# GSQ-Q4 GGUF (GCSA-AiLab RCO-GSQ) + vision from orcarouter
python -m tools.convert --model <orcarouter GLM-5.3-Flash NVFP4 dir> \
  --gguf <GSQ-Q4-00001-of-0000N.gguf> ... \
  --recipe glm5_3_flash_gguf --components text,vision --device cpu \
  --name GLM-5.3-Flash-Uncensored-GSQ-Q4-Infernix \
  --out GLM-5.3-Flash-Uncensored-GSQ-Q4-Infernix.infernix

# DFlash2 companion drafter (shared by both artifacts)
python -m tools.convert --model <orcarouter GLM-5.3-Flash NVFP4 dir> \
  --source dflash2=<GLM-5.3-Flash DFlash2 dir> \
  --components dflash2 --recipe glm5_3_flash_dflash2 --device cpu \
  --name GLM-5.3-Flash-DFlash2-Infernix \
  --out GLM-5.3-Flash-DFlash2-Infernix.infernix
```

## Run

Use one of the checked-in profiles directly or through `infernix-monitor`:

```bash
build/apps/infernix-serve --config configs/GLM-5.3-Flash.toml
build/apps/infernix-serve --config configs/GLM-5.3-Flash-GSQ.toml

# Or through infernix-monitor:
build/apps/infernix-monitor load                  # loads GLM-5.3-Flash
build/apps/infernix-monitor load GLM-5.3-Flash-GSQ
```

Key options specific to GLM-5.3-Flash:

- **KV cache and unified pool (`--kv-dtype`, `--max-context`, `--kv-capacity`).** Supports `bf16`
  and `int8` (INT8-G64 latent cache, recommended for serving: 3.18 GiB per 524,288-token line,
  6.36 GiB per 1,048,576 tokens); other KV formats are refused. Native context reaches 1,048,576
  tokens. Setting an explicit `--kv-capacity` (such as `1048576` with `--max-context 524288` and
  `--max-concurrency 6`) allocates one fixed paged KV pool shared across lanes; requests reserve
  pages incrementally as they prefill and decode, evicting unpinned prefix-cache blocks or
  pausing/Replaying a younger lane if active tokens exceed the pool. Passing `--kv-capacity auto`
  allocates `max-concurrency * max-context`.
- **Prefix cache (`--host-context-mib`, `--prefix-cache-disk`, `--prefix-cache-disk-gib`).**
  Uses the centralized 3-tier cache: VRAM KV pages and idle-lane GPU snapshot mirrors backed by
  pinned Host RAM and/or a persistent Linux cuFile Disk tier (`--host-context-mib 0` is allowed
  with `--prefix-cache-disk`; `--prefix-cache-file`, `--device-snapshot-slots`, and
  `--cache-tool-hold-secs` are refused).
  Taps land on the prefill chunk grid plus value-gated prompt-end zero-token resume. Passing
  `--host-context-mib auto` computes `lines * KV_bytes(max-context) + 4 * max-concurrency * snapshot_bytes`
  from the loaded model's exact KV slab and StateImage sizes (no hardcoded GiB floor): `1` line when
  all lanes fit in the KV pool, `2` lines when `max-concurrency * max-context / kv-capacity <= 2`,
  and `3` lines above 2× (`13.81 GiB` at 6 × 524K over a 1M INT8 pool with DFlash2), clamped against
  half of spare Host RAM after RAM experts (failing fast if below one snapshot).
- **Speculative decoding (`--spec dflash2 --draft-model FILE --draft-tokens auto`).** Uses a
  per-batch-size online `RoundCostModel` over calibrated draft probabilities: one-row rounds verify
  0..5 drafts (0 falls back to plain decode), and multi-row rounds (batch 2..4, capped at
  `batch * (k + 1) <= 8`; batch 5+ decode plainly) gate shared drafting on measured per-batch verify
  cost vs plain decode (disabling automatically when multi-row expert misses erase the gain). Fixed
  `--draft-tokens 1..7` and `--spec-min-p P` are supported.
- **Prefill (`--prefill-chunk`, `--prefill-expert-stream`).** `--prefill-chunk auto` selects
  2,048-token chunks (`--prefill-chunk-beside-decode auto` selects 1,024) with the streamed expert
  ring on; layer-major walks activate automatically on long prompts to avoid re-reading cold experts
  per chunk. Wide prefill expert calls run `WideA16::kA4Residual` (NVFP4) and `WideA16::kGgmlBf16`
  (GSQ-Q4) unconditionally across KV formats.
- **Vision (`--vision`, `--vision-offload auto|on|off`).** `auto` streams the 1.13 GB vision tower
  from pinned RAM through lent expert frames (~2.5 ms upload overhead over resident).
- **Reasoning (`--reasoning-effort low|high|max`).** Defaults to `max`; individual requests may
  override.

## Performance

Measured T3 HTTP serving matrices (`make t3 FAMILY=glm5_next`) and agentic concurrency frontier
(`make t3-frontier`, `--concurrency 1,2,4,6 --seconds 150`) on commit `0b11c7275` (2026-12-03,
RTX PRO 6000 Blackwell, Ryzen 9 9950X3D2 UCLK 1:1, DFlash2 `auto`, INT8 KV, 6 lanes × 524K over a
1M unified KV pool, `--vision`; full four-placement and frontier tables in
[GLM-5.3-Flash design §1](maintainer/glm5_3-flash-design.md#1-status-and-measured-performance)):

- **NVFP4 (`vram=39%,ram=61%`, 89.4 GiB VRAM):** `short_C1` 50 tok/s (return 50), `ctx30k_C1`
  48 tok/s, `prefill30k` 6,010 tok/s (return 5,960), `C6_agg` 66 tok/s; agentic frontier (C1–C6,
  0 errors): 80.0–82.3% cache hit, SLA pick C1 (40.9 med / 36.2 p10 tok/s/user, 37.2 total; peak
  38.6 total at C2).
- **GSQ-Q4 (`vram=59%,ram=41%`, 90.3 GiB VRAM):** `short_C1` 102 tok/s (return 103), `ctx30k_C1`
  96 tok/s, `prefill30k` 4,560 tok/s (return 4,570), `C6_agg` 152 tok/s (return 155); agentic
  frontier (C1–C6, 0 errors): 80.4–83.6% cache hit, SLA pick C1 (77.9 med / 59.2 p10 tok/s/user,
  91.9 total; C6 45.1 med / 38.5 p10 tok/s/user, 79.0 total, 1.82 s p50 TTFT).
