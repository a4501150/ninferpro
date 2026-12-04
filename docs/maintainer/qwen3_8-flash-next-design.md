# Qwen4 family (`qwen4`): current design

Design authority for the `qwen4` model family — covering **Qwen3.8-Flash-Next**
(`Qwen4ExpForCausalLM`, `H=2560`, 48 layers, 512 experts) and **Qwen4-35B-A3B**
(`Qwen4MoeForConditionalGeneration` / `Qwen4ForCausalLM`, `H=2048`, 40 layers, 256 experts,
weight-only Q8 + causal DFlash2) — as built. Shared mechanisms live in their own authorities and
are not repeated here:

- **Offload tier & vision streaming:** [MoE offload design](moe-offload-design.md) (**MoE §N**).
- **DFlash2 math & calibrated auto length:** [DFlash and DFlash2](dflash.md).
- **Prefix cache index & multi-tier residency:** [Hybrid prefix cache](hybrid-prefix-cache-spec.md) (**HPC §N**).
- **Verification & correctness:** [Model quality](model-quality.md) §6.
- **User guide & serving flags:** [Qwen3.8-Flash-Next](../qwen3_8-flash-next.md) and [Expert placement](../expert-placement.md).

---

## 1. Goals, hardware and status

### 1.1 Supported capabilities

`Qwen4ExpForCausalLM` runs through the public Engine (`infernix`, `infernix-serve`,
`infernix-perplexity`, `infernix_bench`): 1–8 lanes, MTP (`--spec mtp`), DFlash2
(`--spec dflash2 --draft-model`, batched with online cost fit), n-gram copy proposals, QSA over
all seven KV profiles (`bf16`, `int8`, `fp8`, `nvfp4`, `k8v4`, `vq2`, `k4v2`), YaRN up to 1M,
`--vision` (`--vision-offload auto`), three-tier expert placement (`--experts`,
`/admin/expert-placement`), prefix cache with optional Linux cuFile Disk tier, and prefill beside
decode (mixed rounds).

### 1.2 Hardware

Production runs on one RTX PRO 6000 Blackwell (96 GB, `sm_120a`, PCIe Gen5 x16, Linux, 182 GiB
RAM), where all 24,576 routed NVFP4 experts fit in VRAM (`vram=100%`). Smaller Blackwell cards
(e.g., 32 GB RTX 5090 on Linux) keep working via the RAM/SSD offload tiers, though they are not
measured on this machine.

### 1.3 Status and measured speeds

Production (`configs/Qwen3.8-Flash-Next.toml`) serves recipe C (`orcarouter` NVFP4) with DFlash2
`auto`, BF16 n-gram volume, INT8 KV, 6 lanes × 262,144, 8 GiB Host prefix cache, and `--vision`.
Four-placement live-switch T3 results live in [README.md](../../README.md#measured) and
[performance.md](../performance.md).

## 2. Model facts

Parsed and checked in `src/models/qwen4/config.cpp` (table shows Qwen3.8-Flash-Next; Qwen4-35B-A3B
uses the same family with 40 layers = 30 GDN + 10 QSA, H=2048, GDN 16×128 K / 32×128 V, QSA
16Q/2KV×256, 256 routed experts top-8 width 512, and BF16 PLE at layer 2):

| Quantity | Value |
|---|---|
| Layers | 48: 36 GDN (`linear_attention`) + 12 QSA (`qwen_sparse_attention`, every 4th from layer 3) |
| Hidden width / HC residual | H = 2,560; 4 hyper-connection streams (10,240 wide), two mixers/layer, rank 320 |
| GDN | 16 key heads × 128, 48 value heads × 128, conv kernel 4, FP32 state (113 MB/lane) |
| QSA | 24 Q heads, 2 KV heads, head dim 256; indexer 4×128 Q / 1×128 K; budget 2,048 in 4-token blocks; partial rotary 0.25 |
| MoE | 512 routed experts/layer (24,576 total), top-10, width 640; gated shared expert width 640 |
| PLE n-gram table | 1 injection before layer 1; 16 rows × 160 values/token; 320,001,536 rows (51.2 GB FP8 / 102.4 GB BF16); conv kernel 4 |
| MTP / Vocabulary / Context | 1 QSA+MoE block (512 experts); 248,320 vocab (untied, no final norm); 262,144 native (1,048,576 with YaRN ×4) |

Byte budget (NVFP4 recipes A–C): one routed expert `2,764,800 B` (2.64 MiB), all 24,576 = `67.9 GB`
(1.33 GB read/token); dense text `8.6 GB` BF16 (A) or `~5.1 GB` 8-bit (B/C); token embedding
`1.27 GB` pinned host; KV per token (13 layers) `27.5 KB` `bf16`, `14.6 KB` `int8`, `14.2 KB`
`fp8`, `8.3 KB` `nvfp4`, `4.3 KB` `vq2`.

## 3. Standing design principles

- **Exact placement-invariant expert arithmetic (§17, MoE §2):** GPU frames, staging, and CPU
  workers produce bit-identical BF16 outputs.
- **Dense path sets the decode ceiling:** on an RTX PRO 6000 at `vram=100%`, a 1×1 round takes
  ~4.6 ms (~3.0 ms speed of light), so 8-bit dense recipes, PDL chaining, and speculation drive
  throughput.
- **Mechanism vs. policy (MoE §4.8):** placement counts come from startup flags or
  `/admin/expert-placement`; LFRU swaps within counts.

## 4. Performance model

One decode round costs `t_round ≈ t_gpu(T) + Σ t_exposed(l) + t_draft`. Rather than fixed
projections, round costs are fitted online per placement (exponentially weighted least squares for
MTP and per-batch-size plain EMA + verify regression for DFlash2, resetting on every placement
switch or tier refill via `reset_round_costs`; §11). On partially resident cards, host DRAM
(`CPU + DMA <= BW_dram * t_round`) and PCIe (`DMA <= BW_pcie * t_round`) bound miss traffic.

## 5. Design overview

One GPU holds dense weights, drafter, KV pages, GDN/conv state, workspaces, and VRAM expert frames
(`24,576` at `vram=100%`). Host RAM holds pinned RAM expert slots (when tiered), the 8 GiB prefix
Host tier, the PLE n-gram row cache, and the CPU miss workers. NVMe holds the artifact (SSD expert
tier), `.ngram` volume, and optional cuFile Disk prefix tier. Decode runs inside one CUDA Graph per
`(batch, width)` with PDL chaining across ~25 kernels/layer; host `after_round` runs between rounds
(overlapped with the next DFlash2 proposal).

## 6. Artifact and conversion

Conversion commands live in [Qwen3.8-Flash-Next guide](../qwen3_8-flash-next.md#convert); recipes
live in `tools/convert/official_recipes.py` (`qwen4_35b_a3b_q8` / `qwen4_35b_a3b_dflash2` for
Qwen4-35B-A3B) and `tools/convert/qwen4_gguf.py`.

### 6.2 Recipes

| Recipe | Source | Exact import | Re-quantized |
|---|---|---|---|
| **A** `qwen3_8_flash_next_nvfp4` | NVIDIA ModelOpt W4A4 | All tensors verbatim (`nvfp4_mul` W4A4 experts, BF16 dense) | MTP drafter (Q8 dense, Q4 experts) |
| **B** `qwen3_8_flash_next_nvfp4_dense8` | NVIDIA ModelOpt W4A4 | Routed experts, norms, QSA QKV, router, indexer | MTP + 629 dense tensors (`q8_g32_fp16`) |
| **C** `qwen3_8_flash_next_nvfp4_orcarouter` (prod) | Weight-only NVFP4 export | `nvfp4_mul` W4A16 experts, row-FP8 GDN/QSA/shared projections | MTP + B's 8-bit classes (mixers, PLE, `lm_head`) |
| `qwen3_8_flash_next_fp8` | Official FP8 checkpoint | `fp8_e4m3fn_b128` W8A16 experts + BF16 dense | MTP (Q8 dense, `q2_g64_fp16` experts) |
| `qwen3_8_flash_next_gsq_rco_iq3s` | ISTA-DASLab IQ3_S GGUF | GGUF blocks byte-for-byte + `IQ4_NL` n-gram volume | MTP (`q2_g64_fp16` experts, fetched from Qwen FP8) |
| `qwen3_8_flash_next_dflash2` | DFlash2 companion | Companion artifact (`target_config` checked at load) | Q8 projections (BF16 conv/selector/norms) |

`--proposal` adds a 131,072-row `q4_g64_fp16` proposal head (178 MB) for `--lm-head-draft`.

### 6.3 Expert banks and model-role tensors

- **`nvfp4_mul` in `nvfp4_expert_rg16_v1`** (`storage-layouts.md` §6): contiguous 2,764,800 B
  record (`675 × 4 KiB`) shared unchanged by GPU narrow/wide kernels, DMA, and AVX-512/AVX2 CPU
  kernels; rows grouped by 16 (144-byte units: 128 code + 16 scale bytes; gate/up interleaved
  1,843,200 B, down 921,600 B). Multiplier plane `FP32 [experts, 3]` and (for W4A4)
  `expert_input_scales` sit beside each bank; loader forms `α = fl32(m_w * g)` once on the host.
- **`fp8_e4m3fn_b128` in `fp8_expert_b128_v1`** (`storage-layouts.md` §9): 4.69 MiB/expert (112.6
  GiB total), exact W8A16.
- **GGUF banks (`ggml_expert_iq4_nl_v1`, `ggml_expert_q2_0_v1`, `storage-layouts.md` §8):** gate/up
  in `IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`, down in `IQ4_NL`/`Q2_0`, 4 KiB-padded, per-layer record
  sizes (up to 7 frame pools).
- **N-gram volume (§6.4, §12):** standalone `*.ngram` file in 4 KiB blocks (header + 16-byte volume
  id + BF16 FP8 scale word at byte 60); `--ngram-reuse` verifies geometry and 512 sampled rows.
- **Residency (§6.5):** dense/drafter `device`; scales `values`; embeddings, vision offload tower,
  and RAM experts `host_pinned` (`O_DIRECT` parallel load into one registered block); SSD experts
  `streamed` in place.

## 7. Ownership

`src/models/qwen4/` owns config, loader, `Forward`, `Program`, physical prefix storage, vision
window, and linear shape tables. Shared offload runtime (including `ExpertStream`) lives in
`src/models/offload/`; shared model-independent pieces (BPE tokenizer, chat template driver, media
cache, output session, tool grammar/decoder, prefix block keys, constrained-generation table,
draft-length policy, and vision weight stream) live in `src/models/common/`; shared Qwen frontend
dialects, n-gram archive, and vision tower live in `src/models/qwen_common/`.

## 8. Decode pipeline

### 8.1 Threads and streams

- **Threads:** Engine worker (`decode`/`commit`), `CpuMissService` (14 workers for NVFP4/FP8 on
  16-core hosts, clamped to hardware threads; 16 for compute-bound GGUF; spins then parks after 20 ms), `HostExpertTier` read agent, and VRAM monitor
  (warnings only).
- **Streams:** compute stream (CUDA Graph captured), `shared_stream` (shared expert fork/join),
  `overlap_stream` (decode/verify staging fork and prefill double-buffered ring), plus copy streams
  owned by the offload and prefix caches.

### 8.2 Host-device protocol

Mapped pinned mailboxes with `__threadfence_system()` + sequence words and `.cv` loads (`__ldcv`):
- `upload_pinned`: round io (`ids`, `positions`, `rope`, `block_starts`, `slots`, `rows`) via SM
  mapped loads so small inputs never queue behind bulk CE copies.
- `upload_pinned_when`: device-side n-gram row gate (§12.4; 120 s timeout writes
  `kErrorRowGateTimeout`, never traps).
- `MoeCpuChannel` / `MoeFetchChannel`: 10 s heartbeat timeout (`kHeartbeatTimeoutNs`), 2 s fallback;
  faults write the mapped `layer << 16 | code` error word (no `trap` instructions).
- Per-lane `SamplingConfig::nonfinite` fails only the affected lane (`NonFiniteLogits`) while other
  lanes continue.

### 8.3 Per-layer kernel sequence

Per GDN layer (QSA layers swap steps 2–4 for QSA projections, fused prepare, attention, and output
gate; §14), ~25 PDL-chained kernels/layer (1,139 kernels per 6×1 round; 0.4 % inter-kernel gap):

1. **Attention HC mixer (`hc_down_tma_q8` / `hc_down_partials` + `hc_up_tma_q8` / `hc_up_collapse`):**
   fused up to 28 columns (16 if norm unaligned); Q8 `T = 1..6` (including 1-col `PendingInject`)
   uses TMA-staged `<= 128`-reg co-resident PDL kernels, and `T = 7..28` uses tuned TMA/cluster-less
   register-cached fused kernels (`hyper_connection_mix_fused.cu`); composed wider.
2. **GDN input (`gdn_input_proj`, FP8 sliced-K PDL with direct `LinearBf16RowParts` output `a16_rows`
   and 4-warp aligned `Bf16N96K2560Simt4W` inside `composed_kernel`):** `gdn-conv-fused` folds conv1d
   into projection epilogue on 1-column Q8 decode; QSA input runs 4-warp aligned `composed_kernel`
   for `T <= 8` and standalone PDL `a16_rows` + 40×8-warp `Bf16A16SlicedKMmaSchedule<16, 16, 8, 64, 2>`
   (`n640_k2560.cu`) for `T = 9..16`.
3. **`gated_delta_net_batch_update_gating` / `recurrent_record_conv_kernel`:** gates fused inside
   recurrent update at decode width; streaming `__ldcs`/`__stcs` FP32 state transfers,
   `pdl::trigger_dependents()`, and a 68-register `recurrent_record_conv_kernel` (7 CTAs/SM).
4. **`gated_rmsnorm` + `out_proj [2560, 6144]`** (FP8 sliced-K PDL with stage-0 weight prefetch).
5. **MLP HC mixer:** at 1 column, `hyper_connection_inject_mix` folds residual inject into K1a.
6. **MoE:** shared expert on `shared_stream`; router `projection_fp32` (`[513, 2560]`, hardware
   `fma8_bf16` with zero-SMEM 1-warp `projection_direct_kernel` at `T <= 8`, SMEM row mapping at
   `T = 9..20`, 16×16/32×32 wide tiles above); fused `route_dispatch_plan_kernel` (≤ 32 cols,
   ≤ 1,024 entries) or in-place `route_dispatch_resolve_kernel` (resident A16 skips staging/encode);
   `gate_up_rows_kernel_a16` (held-weight `cp.async` staging, branchless FP32 A16 encoding,
   warp-shuffle SwiGLU with 16-byte `h_plane` write and one release per 8 elements) and
   `down_rows_kernel_a16`; CPU wait; `moe_combine_inject`.
7. **LM head (`projection_fp32`):** runs Q8 Tensor Core MMA (`Q8HeadSchedule16` for `T <= 16`,
   `Q8HeadSchedule32` for `T > 16`, both `KWarps = 4`, PDL with stage-0 weight prefetch: 348.5 us =
   96.4 % of measured read rate for `[248320, 2560]`).

On RTX PRO 6000 (recipe C, 2,013–2,020 GB/s measured read rate, T1): `1×1` = 4.66 ms (`1.54×` SOL),
`6×1` = 8.29 ms (`1.33×` SOL, 75 % of read rate), `1×4` = 6.88 ms (`1.48×` SOL), `6×2` = 12.41 ms
(`1.48×` SOL, forward 11.68 ms + commit 0.74 ms), `6×3` = 16.28 ms (`1.56×` SOL, 16.99 ms at
`131072,1024` context).

## 9. Expert residency: tiers, cache, placement and memory budget

Shared machinery is **MoE §4** (`src/models/offload/`). Family-specific constants and bindings:

- **Pools (§9.1):** 1 pool for NVFP4/FP8 (24,576 keys); up to 7 pools for GGUF record sizes.
- **LFRU (§9.2):** halving period `kLfruHalvingPeriod = 8,192` ticks (scaled per pool), saved count
  cap 16, fallback seed `calibrated_expert_order` (`48 × 512`, `kSeedShare = 50 %`), prompt credit
  `kPromptSeedCredit = 256`.
- **Boundary (§9.3):** synchronous `Program` (`rounds_in_flight = 1`, slack frames 0); failed rounds
  raise `RecoverableExecutionError` and clear prefix cache.
- **Leases (§9.4):** used by prefill expert ring (§13), vision encode window (§16), and elastic KV
  growth (§14.4). Refused under `vram=100%` (falls back to temporary device allocation).
- **Placement & startup (§9.6–§9.8):** default probes `vram=all` + 512-frame margin (always resident
  on 96 GB card; falls back to maximal RAM tier on 32 GB card). `grow` refills 512 keys/tick. VRAM
  budget uses `size_expert_frames` (headroom 256 headless / 512 display+elastic / 1024
  display+fixed; graph reserve `max(256 MiB, 128 + 4 * min(graphs, 32))`). Host RAM ledger
  (`--ram-headroom-mib 2048`) covers experts, pinned embedding, 256 MiB Program buffers,
  `--host-context-mib`, pageable n-gram row cache, 264 MiB staging, 1 GiB working set, 0.25 % lock
  overhead.

## 10. CPU expert engine

Shared machinery is **MoE §5** (`src/ops/offloaded_sparse_moe/cpu/`). Family constants:

- **Record kinds:** NVFP4 W4A4 (`w4a4_expert.h`, AVX-512 VNNI `vpdpbusd` over biased LUT
  `2*e2m1 + 12`), NVFP4 W4A16 (`w4a16_expert.h`, 3-byte limbs), GGUF (`ggml_expert.h`, int16 limbs
  + int128 sums), block-FP8 (`fp8_exact.h`). Prefetch default `kDefaultPrefetchBytes = 2,048`.
- **Workers & jobs:** resolved through the shared offload policy (`models/offload/cpu_offload_policy.h`,
  MoE §5.6) with CLI/TOML overrides (`--cpu-expert-workers`, `--cpu-expert-jobs`, `--cpu-pcie-share`).
  Defaults: 14 workers for NVFP4/FP8 (clamped to host hardware threads), 16 for GGUF, 16 CPU jobs
  per layer call.
- **Link probe & split:** live `<50 ms` PCIe H2D link probe clamped to the RAM tier's first chunk
  selects fast (`>= 40 GB/s`) vs narrow (`< 40 GB/s`) link shares (`104/256` NVFP4 and `104/256`
  narrow / `85/256` from 8 cols GGUF on x16; `85/256` narrow and `51/256` NVFP4 / `64/256` GGUF
  from 8 cols on x8). Under UCLK = MEMCLK (1:1) on Ryzen 9 9950X3D2 (`vram=25%,ram=75%`,
  2026-12-03), `104/256` peaked at C=1 196.3 tok/s (+4.1 % over 85/256, +15.1 % over UCLK 1:2) and
  C=6 326.6 tok/s (+7.4 % over UCLK 1:2). Prefill CPU split uses concurrent-with-PCIe reference
  rates (15,400 experts/s, 120,000 cols/s; no 4–8 s startup settle sleep), `kSplitRateShare = 0.3`,
  `cpu_split_columns = 1,536` (link-scaled), `kAssistMaxColumns = 255`, `cpu_assist_jobs = 256`.

## 11. Speculative decoding

Shared DFlash2 math, dynamic convolution, selector, context ring, and calibrated auto-length
mechanics live in [dflash.md](dflash.md). Chain verification only (`--draft-tree-nodes` refused),
neural `K <= 7` (`W <= 8`), n-gram copy up to 15.

- **MTP drafter (§11.2):** bundled 1-layer QSA+MoE block (`q8_g32_fp16` dense, 512 resident experts
  in `q4_g64_fp16` 1.34 GB for A–C or `q2_g64_fp16` 0.71 GB for FP8/GGUF); extra KV layer in the
  same page group; optional 131,072-row Q4 proposal head (`--lm-head-draft`). One-row argmax rounds
  with `--spec-min-p` use CUDA conditional IF graph nodes (`capture_gated_chain`) to stop drafting on
  device once `log_p < log(min_p)`.
- **DFlash2 companion (§11.3):** `q8_g32_fp16` projections (`q8-sliced-k` tuned `[2560, 12800]`
  feature proj on Dense8), 5 local layers (`H=2560`, taps `[5,15,25,35,45]`, 40 MiB ring/lane),
  two-launch bitonic top-16 over 131,072-row proposal head (zero atomics, bit-equal to full sort).

### 11.4 Draft-length policy

- **MTP `auto` (1-row):** chooses `K ∈ [0, 7]` maximizing expected tokens / `(1 + kWidthCost * K)`
  with online WLS cost fit (prior `kWidthCost = 0.31`), probe +1 every 8 rounds, and `--spec-min-p`
  cut (default `0.5`).
- **DFlash2 `auto` (1-row):** proposes 7 and verifies `k` maximizing calibrated decile acceptance
  over fixed prior `1 + 0.1 + 0.31 * k` (probe +1 every 8 rounds).
- **Multi-row rounds (§11.5):** always active. MTP pairs
  draft shared `K ∈ [0, 2]` (`kPairWidthCost = 0.47`; B >= 3 plain). DFlash2 drafts shared `K` at
  any batch size via per-batch-size online plain EMA + verify regression (`batch_cost_`, 5 %
  margin `kBatchDraftMargin`, placement-aware warm-up priors `per_draft = 0.30` when resident vs
  `0.60` when offloaded, reset on placement switch/refill).
- **Verification & fused kernels (§11.6):** greedy or sparse rejection sampling on FP32 logits;
  sampled MTP drafts draw from top-4; one-row verify (`W <= 16`) fuses
  conv+gating+GDN record in `gated_delta_net_replay_record_conv` (bit-exact).
- **N-gram copy proposals (§11.7):** request-local proposer (`ngram_proposer.h`, no cross-request
  archive), `1..15` drafts, match-length bucket EWMAs (priors 0.75/0.88/0.93/0.96).

## 12. PLE n-gram table

- **Hashing & volume (§12.1–§12.2):** 16 rows/token (8 bigram + 8 trigram heads, EOS-padded),
  hashed on host (`NgramHash::row_ids`), consumed by `ple_embed` before layer 1. Three header-detected
  row formats in 4 KiB blocks: **FP8** (160 B, 25/blk, 52.4 GB, scalar BF16 scale), **IQ4_NL**
  (90 B, 45/blk, 29.1 GB), **BF16** (320 B, 12/blk, 109.2 GB, production default). Any artifact runs
  with any volume format; prefix Disk-store signature includes format, volume id, and FP8 scale.
- **Host read path (§12.3):** opened unmapped (`FileMapping::None`), direct-mapped `2^20`-row
  pageable host cache (~170 MB), sorted distinct 4 KiB unbuffered reads via persistent per-caller
  Linux kernel AIO (64-block ring for small calls; 8 threads × 16-block rings for `>= 512` blocks).
- **Device-side gate (§12.4):** `upload_pinned_when` overlaps host row reads with layer 0 inside
  captured graphs (`read_queued_ngram` batches all lanes in one volume call; plain rounds gate only
  when host cache misses; streamed prefill reads behind the gate; walk spans prefetch next span).
  `GateRelease` prevents deadlock on exceptions; reads > 100 ms log a warning.
- **RAM residency (§12.5):** `--ngram-residency auto|ram|volume`; `auto` pins the whole volume only
  when every routed expert still fits pinned beside it (BF16 stays on volume).

## 13. Prefill

- **Chunking & workspaces (§13.1):** default `--prefill-chunk 16384`, 16-token GDN grid. Calls
  `<= 512` use the static arena; wider calls size `Forward::workspace_bytes` by liveness peak
  (~4.5 GiB at 16,384) and halve the chunk at startup if it
  cannot fit (`fit_wide_work_to_cache` / `fit_wide_work_to_free`).
- **Layer walk (§13.2):** consecutive streamed calls (`>= 256` cols) run layer-major over spans up
  to `kWalkMaxTokens = 65,536` (`prefill_walk.cpp`), grouping `layer_moe` up to `kWalkMoeColumns =
  32,768` cols while preserving chunk-major bits (`ExpertStream::complete` runs one-pass when all
  non-resident experts sit in the ring). Inner prefix taps capture layer-by-layer inside the span.
- **Streamed ring & wide routes (§13.3–§13.5):** `ExpertStream` copies non-resident experts 2 layers
  ahead (`CopyBatch` / `cudaMemcpyBatchAsync`, plus `kReadAhead = 2` SSD reads into stream slots).
  Experts with `> 8` cols (and equal gate/up input scales) take the wide grouped GEMM: TMA
  `mxf4nvf4` for W4A4 (`wide_expert.cuh`), 3-term residual FP4 Tensor Core tiles
  (`WideA16::kA4Residual`) for NVFP4 W4A16, exact int8 tensor-core tiles for block-FP8, and BF16
  tiles (`WideA16::kGgmlBf16`, `LinearRoutes::GgmlBf16Wide` at `>= 32` cols dense / `>= 14,336`
  cols experts) for GGUF. Wide calls do not promote (MoE §7.3); calls `<= 8` cols
  promote at decode rate.

## 14. KV, attention and long context

13 KV layers (12 QSA + 1 MTP) share one 64-token page group (`paged-kv-cache.md`). Below 2,051
visible tokens, QSA equals dense causal attention.

### 14.1 Selection over the pooled index-key plane

Each 4-token block's pooled key is the RMS-normed, RoPE'd BF16 mean of its 4 raw index keys (at the
block's first token), stored in a dedicated BF16 plane (`64 B/tok/layer`, `832 B/tok` total, `208
MiB/lane` at 256K). `--kv-dtype` never alters selection. `src/ops/qsa/qsa_select.cu` runs fixed-order
FP32 scoring + exact radix top-512 select (workspace-spilled bitmap past 512K keeps smem ≤ 48 KiB
through 1M+).

### 14.2 Attention routes and kernels

- `ByWidth` decode/verification (`2 * columns * kv_heads < SMs`): barrier-free 1-warp Tensor Core
  `qsa_decode_mma_kernel` (`qsa_prompt.cu`) overlapping `cp.async` Q gather + Hadamard rotation with
  tile 0's KV gather, followed by a 64-thread `float4` 4-way unrolled `qsa_split_merge_kernel` over
  compacted live splits (PDL chained). Fixed 32 splits for `<= 8` cols preserve decode width
  invariance; wider decode calls target up to 3 CTAs/SM capped at 16 splits (10.2–16.4 us at 1K and
  16.4–28.7 us at 131K for FP8 KV across widths 1–18).
- Wide calls (`2 * columns * kv_heads >= SMs`): unsplit Tensor Core `qsa_prompt_kernel` (1 or 2
  stages, width-invariant).

### 14.3 KV profiles

| `--kv-dtype` | Per tok/head | Per context tok (13 L) | 256K context |
|---|---:|---:|---:|
| `bf16` | 1,024 B | 27.5 KB | 7.20 GB |
| `int8` (prod, INT8-G64) | 528 B | 14.6 KB | 3.82 GB |
| `fp8` (E4M3-row256) | 516 B | 14.2 KB | 3.74 GB |
| `k8v4` | 402 B | 11.3 KB | 2.96 GB |
| `nvfp4` | 288 B | 8.3 KB | 2.18 GB |
| `k4v2` / `vq2` | 196 / 132 B | 5.9 / 4.3 KB | 1.55 / 1.12 GB (+15 MB exact window/lane) |

### 14.4 Long-context KV memory and YaRN (§14.5)

- **Elastic VMM pool:** under non-resident placements, startup maps only 512 pages (32,768 tokens)
  and grows in 64-page units into expert frames on demand, shrinking back after 60 s idle. Resident
  `vram=100%` maps the full `--max-context` pool upfront.
- **YaRN (`--rope-yarn-factor F`, `1..4`):** extends allowed context to `262,144 * F` (up to 1M);
  slightly alters shorter contexts, so off by default.

## 15. Prefix cache, preemption and scheduling

Shared index, multi-tier residency rules 1–7, and prompt-end zero-token resume live in
[Hybrid prefix cache](hybrid-prefix-cache-spec.md) (**HPC §17**); permits and preemption live in
[Resource scheduling](resource-scheduling-and-context-cache.md). Code:
`src/models/qwen4/program/prefix/`.

- **Index & binding (§15.1):** composes shared `runtime/prefix_cache` (`PrefixCacheIndex` and
  `call_plan`) and the centralized 3-tier `common::prefix::TieredPrefixCache` (VRAM KV + idle-lane
  GPU snapshot slots → Host RAM and/or cuFile Disk tier; finish endpoints adopt their own released
  lane at zero copy; `Qwen4StateImageAdapter` maps Qwen4Exp's GDN/PLE/QSA/MTP/DFlash2 state).
  Captures copy per layer group on the transfer stream; restores wait per layer
  (`ForwardBatch::layer_waits`). Captures never supersede earlier taps of the same prompt (only the
  first capture supersedes the resume snapshot).
- **MTP rules MR1–MR9 (§15.2):** cell `c` pairs residual `c` with token `c+1`; `Lane::mtp_cells ∈
  {state_tokens-1, state_tokens}` (MR1); cancelled plain rounds repair `saved` (MR2); finish runs a
  1-cell KV flush so endpoints are `mtp_written` (MR3); nodes/snapshots store `mtp_next` (MR4);
  Device adoption requires matching `mtp_next` (MR5); resumes copy-on-write the anchor on next-token
  mismatch or at `F == n` zero-token resume (MR6); prepends re-pool the partial 4-block from tails
  (MR7); off-branch boundaries count `mtp_branch_mismatches` (MR8); drafts/records never cached
  (MR9).

### 15.3 Taps, the call planner and the cost model

`plan_taps` + pure `plan_calls`: Boundary exact taps (Explicit, Structural, coalescing, branch)
always split; opener/Automatic taps split only if added cost `<= 0.1 s` (CPU-served `<= 8` cols).

- **Branch tap:** exact boundary tap where prompt leaves cached path (`>= 1,024` tokens past
  resume frontier).
- **Tail tap:** exact boundary tap at the last 16-token grid point before prompt end for fresh
  one-call spans (so repeats of one-call prompts resume instead of starting from root).
- **Cost model:** `ContextMachineCostModel` compiled presets include RTX PRO 6000 Blackwell
  (54.0/53.1/2646 GB/s D2H/H2D/D2D) alongside RTX 5090; `update_prefix_cost()` sets chunk overhead
  to `0.010 s` and span overhead to `0.0 s` when all experts are VRAM-resident, scaling dynamically
  by `non_resident_bytes` and measured PCIe link rate on placement switches.

### 15.4 Zero-token resume

Value-gated prompt-end capture (HPC §17.2) stores `head_residual` (shared with MTP's saved
residual; under MTP the anchor publishes only once cell `n-1` is written by the first round or MR3
flush). Skipped within 64 tokens of the deepest published frontier.

### 15.5 Disk tier, preemption and mixed rounds

- **Disk tier (Linux only):** `--prefix-cache-disk DIR` (`--prefix-cache-disk-gib 64`) via
  `core/cufile_io.h` (cuFile batch I/O for device memory up to 10.5 GiB/s; `pread`/`pwrite` on 4
  threads for host memory to avoid cuFile 1.19 compat host-batch bug; driver opens once per process)
  and CRC-journaled `DiskStore`. `--host-context-mib 0` writes through via 354 MiB VRAM staging.
- **Preemption & mixed rounds (§15.7–§15.8):** pause publishes an Endpoint snapshot and holds it
  (Disk-first; restores without replay). While another lane decodes, a prefill splits to
  `--prefill-chunk-beside-decode` (1,024) and rides inside the decode round's Forward
  (`ForwardBatch::prefill_part`).

## 16. Vision

Uses `src/models/qwen_common/` (tower/frontend) and shares `src/models/common/vision/`
(pinned overlay layout + 2-slot `VisionWeightStream` over lent expert frames; **MoE §4.5**) with
GLM-5.3-Flash:

- **Tower geometry:** depth 27, hidden 1,152, intermediate 4,304, 16 heads (dim 72), patch 16,
  temporal patch 2, merge 2, 2,304 pos embeds (48×48), merger output 2,560 (2,048 on Qwen4-35B-A3B);
  856 MiB BF16 weights (135.9 MiB staging: prelude + merger + 2 layer slots); caps 32,768 merged
  tokens/prompt, 16,384/item, video 2 fps (4–768 frames). Uses `qwen4`'s registered BF16 TMA tower
  shapes.
- **M-RoPE (§16.3):** interleaved sections `[11, 11, 10]`, rotary 64/256, theta `1e7`. Every text
  call stages axis-major `rope I32 [columns, 3]` and `block_rope [batch, 3]` (12 B/col) so CUDA
  Graph topology is media-independent.
- **Encode window (`vision_window.*`):** placement **W** runs in one step from idle prefill
  workspace when within 0.25 s; placement **L** steps `ceil(depth * 0.25 s / estimate)` layers per
  call between decode rounds. Under `vram=100%` (no lending), allocates a temporary device window
  for encode lifetime. Verified by `test_vision_oracle_real.cpp` past the 2,051-token QSA threshold.

## 17. Numerics and qualification

The shared verification model lives in
[model-quality.md §6](model-quality.md#6-verification-and-correctness-model);
this section owns family arithmetic and production routes.

### 17.1 Op oracles

All Ops qualify against independent FP64 or exact scalar oracles (`tests/ops/`,
`tools/flash_next/block_check.py`): `offloaded_sparse_moe` routing/A4 quantizer/narrow/wide/GGUF/
FP8 (exhaustive over all 65,536 BF16 inputs for `exp_c`/`swiglu_bf16`), resident MTP experts,
`hyper_connection`, `qsa_prep`/`qsa_select`, and storage-generic QSA attention (`infernix_qsa_test`).

### 17.2 The canonical W4A4 arithmetic

Defined in `src/ops/common/canonical_math.h` (host `-ffp-contract=off -fno-fast-math`, device
explicit `_rn` intrinsics). For `c2(c) = 2*e2m1(c)` and `Ŝ(w) = e4m3fn(w) * 2^9`:
- A4 quantize per 16-block: `s = e4m3fn_satfinite_rn(amax / fl(6 * g))`; `code_j = e2m1_satfinite_rn(v_j / fl(e4m3fn(s) * g))` (no ModelOpt `1e-5` guard).
- Exact integer row sum: `P_b = Σ c2(w) * c2(a)` (int32), `S = Σ_b P_b * Ŝ(ws) * Ŝ(as)` (int64,
  `< 2^55`, order-independent), `y = bf16_rn((fl32_rn(S) * 2^-20) * α)` where `α = fl32(m_w * g)`.
- SwiGLU uses shared degree-7 Taylor `exp_c` (0.857 ulp max over BF16) with sign-split `silu_c`
  between BF16 gate/up and BF16 `h`, then A4 down → BF16 `y_e` → FP32 combine → BF16.

### 17.3 W4A16 and exact block arithmetic

- **W4A16 (`a16_*` in `canonical_math.h`):** BF16 column encoded once to 21-bit signed integers
  `X_j = sign_j * rne(M_j * 2^13 / 2^(emax - e_j))`; exact int64 `S = Σ_b (Σ c2(w)*X) * Ŝ(ws)`,
  `y = bf16_rn((fl32_rn(S) * 2^(emax - 157)) * m)`. GPU narrow `<= 128` cols uses register-streamed
  dp4a (3-byte limbs), wider exact jobs use int8 `mma.m16n8k32` over `[8*c2 | c2]`, CPU uses
  `vpmaddubsw`; all exact routes are bit-identical across VRAM, RAM, and SSD placements.
- **GGUF (`src/ops/ggml/ggml_exact.h`) & block-FP8 (`src/ops/fp8_block/fp8_exact.h`):** weights
  evaluated against `X` in exact int128 (`R`) rounded once to FP32 (`exact::to_f32_scaled_rn`) then
  BF16, making GPU narrow/wide and CPU AVX-512/AVX2 bit-identical at every width and placement.

### 17.4 Production routes

`qwen4` runs a single production route across all KV formats (including preferred `int8` KV):

- **Dense projections (`Forward::production_dense_routes`):** `Q8SlicedK | Fp8A8Pair |
  GgmlBf16Wide | Q8HcSlicedK | Bf16IndexMma` (with `GgmlBf16Wide` active on wide prefill chunks).
- **QSA prepare & attention:** fused `ops::qsa_prepare` whenever `ops::qsa_prepare_supports`
  covers the KV format (`bf16`, `int8`, `fp8`, `nvfp4`, `k8v4`); composed fallback for vector-quantized
  codecs (`vq2`, `k4v2`). Width-routed QSA attention (`qsa_decode_mma_kernel` + `qsa_split_merge`
  for decode/verify, `qsa_prompt_kernel` for wide calls).
- **GDN:** fused Q8 decode conv+gating; chunked GDN selects `Compensated` for row-FP8 dense
  (recipe C), `Fp16Accumulate` for GGUF/BF16 dense, and `Exact` for Q8 dense.
- **Routed experts (`WideA16`):** `kA4Residual` for NVFP4 W4A16 banks, `kGgmlBf16` for GGUF banks
  in wide prefill calls, and `kExact` for block-FP8 banks; narrow decode/verify stays placement-invariant.
- **Scheduling:** mixed rounds, multi-row speculation, free prefix-cache resume, preemption, and
  sampled MTP drafts are always enabled.

### 17.5 Tests

`make t1` (determinism + golden hashes on `int8` KV), `make t2` (production smoke + deterministic
golden tokens + placement-switch bit-exactness), `infernix_qwen4_forward_real_test`,
`infernix_qwen4_expert_fault_real_test`, prefix-cache and preemption real tests across KV
profiles.

### 17.6 Precision boundaries and measured quality

BF16 residual stream kept (FP32 residual worsened chat NLL +0.051 nats); router and LM-head logits
kept FP32 (`--logits-dtype fp32`, eliminating BF16 near-tie flips at zero speed cost);
single-rounding GDN gated norm; dense BF16/Q8/FP8 weights beat GGUF baselines on chat
([model-quality.md §4.1](model-quality.md#41-measured-quality)).

## 18. Calibration and configuration

No standalone calibration CLI exists. Family defaults live in `ProgramOptions` (`program.h`) and
the centralized CPU offload policy (`models/offload/cpu_offload_policy.h`), adjusted at startup by
`measure_link()` (<50 ms: selects fast vs narrow PCIe shares, rescales prefix restore rate, walk
span cost, and prefill CPU split width cap) and overridable via `--cpu-expert-workers`,
`--cpu-expert-jobs`, and `--cpu-pcie-share` (CLI or TOML). Configuration flags live in
`src/serve/serve_options.cpp`, [serving.md](../serving.md#server-options),
[qwen3_8-flash-next.md](../qwen3_8-flash-next.md#run), and
[expert-placement.md](../expert-placement.md).

## 19. Rejected and not built

Shared offload rejections live in [MoE offload design §10](moe-offload-design.md#10-rejected-and-not-built);
kernel and quantization rejections live in [model-quality.md §7](model-quality.md#7-rejected-and-not-built).
Family-specific items:

- **FP32 residual stream:** +0.030 nats overall (+0.051 chat) on real text; rejected.
- **BF16 wide tensor-core route for W4A16 experts:** width-dependent bits broke prefix-cache
  resumes; replaced by exact int8-MMA route (§17.3).
- **Residency-bounded MTP draft routing & separate MTP expert pool:** never built; 512 resident Q4/
  Q2 MTP experts fit in 0.71–1.34 GB.
- **Tensor-core QSA decode at 1 column:** slower than staged SIMT (23.1 vs 14.3 us).
- **Fused PLE gate / 10,240-wide offset RMSNorm:** broke bit exactness for ~2–5 us/round.
- **N-gram copy gate / expert refill after prefill frame loan:** regressed MTP decode (−5.3 to
  −6.1 %).
- **Stand-alone `infernix-calibrate` CLI & profile files:** replaced by startup link/CPU probes and
  online draft-cost fits (§18).
