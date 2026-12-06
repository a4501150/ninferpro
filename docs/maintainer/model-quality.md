# Model-Level Numerical Quality

Op qualification ([Op development](op-development.md#6-qualification)) proves each kernel against a
naive FP32/FP64 oracle. This reference covers the step after it: how the engine verifies model-level
correctness across all model families, how rounding noise behaves at model scale, how to compare
weight or KV-cache formats without being misled by noise, and the empirical results recorded so far.

## 1. Rounding noise at model scale

On artifacts with 4-bit (NVFP4) activations, a change that only reorders arithmetic still moves
the output distribution measurably. A 1-ulp difference near an E2M1 rounding boundary flips a
whole FP4 step, and 64 layers compound it. The prefill chunk size is the cleanest example: it
changes only the order of operations (the GDN state is FP32, the convolution history keeps the
BF16 projections one pass uses, and activation divisors are static), yet:

| Official Qwen3.8-27B NVFP4 artifact, 409,687-token corpus, 14,336-token windows | Against one pass per window |
|---|---|
| Chunks of 256, 1024, 4096 or 7168 tokens (INT8 KV; 256 and 1024 also BF16 KV) | KL divergence 0.025-0.033, top-1 agreement about 0.960, perplexity -0.6 % to +0.8 % with no trend in the chunk size |
| BF16 KV against INT8 KV, both one pass | KL 0.026 (the same size) |
| Q6 artifact (16-bit activations), 256-token chunks | KL 0.0021, top-1 agreement 0.991 (15 times smaller) |

Two NVFP4 runs differ from each other more (KL about 0.026) than either differs from the same
weights run with 16-bit activations at the 4-bit sites (KL about 0.020): each run scatters around the
16-bit answer, and the chunk size only picks the scatter. So:

- A perplexity difference under about 1 % between two NVFP4 builds or settings is noise unless it
  holds at several chunk sizes. Compare means over several chunk sizes, paired by chunk size, and
  report the spread.
- Prefer KL divergence to a fixed reference (such as BF16 KV or a higher-precision weight artifact)
  over perplexity alone: it measures the distance from the intended distribution, not whether noise
  happened to favour the corpus.

## 2. Tools

| Tool | Measures |
|---|---|
| `make t0` (`tests/ops/`) | Op-level correctness against independent naive FP32/FP64 or exact scalar oracles across real model shapes |
| `make t1 [FAMILY=...]` (`infernix_<family>_round_bench`) | Production Forward + CUDA Graph determinism (`--determinism`) and golden logits/state hashes ([round-bench](round-bench.md)) |
| `make t2 [FAMILY=...]` (`infernix_<family>_smoke_real_test`) | In-process Engine smoke test: deterministic greedy golden tokens, placement-switch bit-exactness, prefix reuse, and concurrent DFlash2 |
| `infernix-perplexity --prefill-chunk N` | Fixed-window causal perplexity at a chosen prefill pass size ([guide](../perplexity.md)) |
| `infernix-perplexity --save-top-tokens FILE` | Top-64 token reference distribution (for example at `--kv-dtype bf16`) |
| `infernix-perplexity --kl-reference FILE` | Paired KL divergence, top-1 agreement, and NLL delta against a saved reference |

## 3. Recorded results

Measured on 2026-10-05 on an RTX 5090 (CUDA 13.4, Windows), pre-fork Infernix against NInfer (a
historical baseline study; nothing current runs those builds), official Qwen3.8-27B NVFP4 artifact
unless stated. The study's reference lifted 4-bit (MLP) sites to 16-bit activations (and in §3.3
also repeated with every 8-bit site lifted).

### 3.1 Where the activation error comes from

Only the MLP runs 4-bit activations on these artifacts. Each group alone at 16-bit activations,
KL to the reference at one pass / 4096-token chunks, with uncached prefill time for the corpus:

| 16-bit activations at | KL | Top-1 agreement | Prefill time |
|---|---|---|---|
| none (production) | 0.0200 / 0.0231 | 0.966 | 1.0x |
| attention, GDN, output projections (no 4-bit sites) | unchanged (bit-identical) | | 1.0x |
| MLP gate and up | 0.0146 / 0.0134 | 0.974 | 2.6x |
| MLP down | 0.0169 / 0.0184 | 0.969 | 1.4x |
| every 4-bit site (the reference here) | 0 | 1 | 3.0x |

### 3.2 Infernix against NInfer, prefill

Perplexity at six chunk sizes (512, 1024, 2048, 3584, 7168 and one 14,336-token pass), paired by
chunk size: BF16 KV identical at all six (2.33446 both); INT8 KV −0.12 % (Infernix lower at 5 of
6; t = −1.4, not significant); NVFP4 KV +0.02 % (spread 0.54 %, worst +0.89 % at 1024).
The INT8 and NVFP4 prompt-attention kernels are as accurate as NInfer's within this resolution.

### 3.3 Infernix against NInfer, decode

32 corpus segments of 1,536 tokens, 384 greedy tokens each (12,288 tokens per build), DFlash2 with
7 drafts and the proposal head, INT8 KV, judged on each build's own prefixes by the 16-bit
references. NInfer, Infernix and Infernix with n-gram drafting (15 drafts, min match 12) agree with
the reference at 0.9729-0.9764 with regret 0.0071-0.0087; the differences are a few tenths of a
percent and change order between references, so they are within noise. Builds share their first
54-68 generated tokens on average before rounding noise makes them diverge; Infernix with and
without n-gram drafting shares 267 of 384.

## 4. Qwen3.8-Flash-Next: NVFP4 artifact against the Unsloth UD-Q4_K_XL GGUF

This compares ninferpro's Flash-Next artifact, which imports NVIDIA's NVFP4 checkpoint
(`nvidia/Qwen3.8-Flash-Next-NVFP4`) bit-exactly
([design §6.2](qwen3_8-flash-next-design.md#62-recipes)),
with `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-Q4_K_XL`. That GGUF is the file the Strata engine runs
on this machine. The quality figures were measured. The speed figures are **estimates, not
measurements**: no UD-Q4_K_XL support exists in ninferpro.

### 4.1 Measured quality

Teacher-forced on identical token ids
([design §17.6](qwen3_8-flash-next-design.md#176-precision-boundaries-and-measured-quality)),
recorded 2026-10-07. Recipe B (`e3be72cde`) ran with INT8 KV; Strata 0.1.40 ran UD-Q4_K_XL
with INT8 KV. The texts were 2,557 positions of code, a document and a chat transcript, all ≤ 1,024
tokens.

| | Perplexity (Infernix / Strata) | ΔNLL (Infernix − Strata) | Top-1 agreement | KL(Strata ‖ Infernix) mean / p99 |
|---|---:|---:|---:|---:|
| Code | 1.9050 / 1.8994 | +0.003 ± 0.013 | 95.7 % | 0.023 / 0.30 |
| Document | 9.7812 / 9.7209 | +0.006 ± 0.014 | 86.4 % | 0.052 / 0.59 |
| Chat | 3.4774 / 3.8520 | **−0.102 ± 0.023** | 90.7 % | 0.106 / 1.64 |
| All | 4.6635 / 4.8435 | **−0.038 ± 0.011** | | |

Recipe B ties Strata on code and the document and is better on chat. Recipe B (8-bit dense) cost
+0.008 ± 0.010 nats against recipe A on an earlier checkpoint with the same BF16 dense weights;
recipe A was not converted from NVIDIA's checkpoint.

**This compares engines as well as weights.** Several of Strata's numerical choices differ:
- It rounds 195 of the file's Q8_0 tensors to BF16 when it packs them: every hyper-connection
  up/down matrix, `output_hc_*` and the PLE value projection (`--compat-bf16`).
- It keeps an FP32 residual stream. In ninferpro that measured +0.030 ± 0.009 nats worse.
- It quantizes expert activations to Q8_1.

How much of the chat gap comes from the weights alone has not been measured.

### 4.2 What the file contains

These facts come from the GGUF headers (4 shards, 111.3 GB).

| Tensor class | GGUF format | Recipe B |
|---|---|---|
| Routed experts | Q4_K gate/up (Q5_K in layer 2); Q5_1 down (Q8_0 in layers 2, 4, 30, 46, 47). 71.73 GiB | NVFP4, 63.3 GiB |
| Bytes per expert | 3,072,000; 3,584,000 in the Q8_0-down layers; 3,993,600 in layer 2. **+13 %** on average | 2,764,800 |
| All dense projections, `lm_head`, embedding | Q8_0: the same codes and FP16 scale per 32 as `q8_g32_fp16`, so the same bytes | `q8_g32_fp16` |
| Router, GDN a/b, HC inject | F32 holding exact BF16 values | BF16 |
| QSA indexer | BF16 | BF16 |
| PLE n-gram table | IQ4_NL, 28.8 GB (90 B per row) | FP8, 51.2 GB |
| MTP layer, vision tower | **absent** | present |

At 4.5 bits per weight, Q4_K is the same size as NVFP4. The dense path has the same bytes in both
artifacts. The differences are the larger down projections, plus the format of the arithmetic.

Average bits per weight of the text decoder (176.944 G weights in each; scales counted, vision and
the MTP drafter excluded since the GGUF files hold neither):

| | Routed experts | Dense and other | PLE n-gram table | All | Without the n-gram table |
|---|---:|---:|---:|---:|---:|
| `nvidia/Qwen3.8-Flash-Next-NVFP4` | 4.50 | 16.00 | 8.00 | 5.83 | 4.95 |
| Recipe B + n-gram volume | 4.50 | 10.34 | 8.19 (4 KiB block padding) | 5.73 | 4.73 |
| Unsloth UD-Q4_K_XL | 5.10 | 8.90 | 4.50 | 5.03 | 5.25 |

## 5. Repeating the measurements

```bash
# BF16-KV reference, one pass per window
./build/apps/infernix-perplexity model.infernix --text corpus.txt \
  --context 14336 --stride 7168 --kv-dtype bf16 --prefill-chunk 14336 \
  --save-top-tokens ref.top

# Setting under test (for example INT8 KV at production chunk size)
./build/apps/infernix-perplexity model.infernix --text corpus.txt \
  --context 14336 --stride 7168 --kv-dtype int8 --prefill-chunk 4096 \
  --kl-reference ref.top
```

## 6. Verification and correctness model

Every model family (`glm5_next`, `qwen4`, and future families) runs a **single
production route** without an exact-route/fast-path split or per-configuration gate registry
([Engine architecture §1.2](engine-architecture.md#12-shared-design-cores)). Correctness rests on
four centralized verification tiers:

1. **Op qualification (T0, `make t0`).** Every CUDA and CPU Op qualifies against an independent
   naive FP32/FP64 oracle (or exact scalar oracle for exact codecs and transforms) over real model
   shapes, boundary values, and packed weights decoded independently with their stored scales
   ([Op development §6](op-development.md#6-qualification)). Offloaded MoE placement invariance —
   identical bits across VRAM frames, staging slots, CPU execution, and streamed prefill — is
   enforced directly at the Op contract level.
2. **Deterministic Forward and CUDA Graph replay (T1, `make t1 [FAMILY=...]`).** Runs the real
   artifact's production Forward and CUDA Graphs across golden shapes, replays each shape multiple
   times from identical state (`--determinism`) failing on any bit difference, and checks output
   hashes against `bench/models/<family>/round_hashes.txt` ([round-bench](round-bench.md)). A
   change meant to preserve bits passes T1 unchanged; an intended numerical change records updated
   hashes with `make t1-record` in the same commit and states why they changed.
3. **Engine smoke and placement invariance (T2, `make t2 [FAMILY=...]`).** Runs the public Engine
   in process with production options (concurrent requests, DFlash2 drafting, prefix-cache resume,
   and live expert-placement switching), checks deterministic greedy tokens without the drafter
   against `tests/models/<family>/smoke_golden.txt`, and verifies bit-exact greedy invariance
   across expert-placement switches.
4. **Distribution and serving checks (`infernix-perplexity`, T3).** Standalone
   `infernix-perplexity` (`--save-top-tokens` / `--kl-reference`) evaluates weight quantization
   recipes, KV-cache formats, and major arithmetic changes against a fixed reference distribution.
   `make t3` and `make t3-frontier` verify full HTTP serving stability, live placement switching,
   and end-to-end throughput.

### 6.1 Standing numerical choices

Choices established empirically across families and preserved by default:

- **Preferred `int8` (`INT8-G64`) KV cache.** Higher numerical accuracy than `fp8` at modest extra
  VRAM; used by default across production serving profiles, `infernix-perplexity`, and T1/T2
  harnesses.
- **FP32 vocabulary-head and router logits.** `glm5_next` and `qwen4` keep router logits FP32
  and read FP32 LM-head logits by default (`--logits-dtype fp32`), eliminating BF16 near-tie
  collapses at zero speed cost.
- **BF16 residual stream.** Kept BF16 across layers (an FP32 residual stream worsened real-text
  NLL by +0.030 nats overall and +0.051 on chat on Qwen3.8-Flash-Next).
- **Wide-call tensor-core acceleration with exact narrow decode.** On offloaded MoE models, decode
  and narrow verification calls keep exact narrow dp4a / CPU routes (placement-invariant across
  VRAM, RAM, and SSD); wide prefill calls use high-throughput tensor-core routes:
  - 3-term NVFP4 residual activations (`WideA16::kA4Residual`) on NVFP4 W4A16 expert banks (on
    GLM-5.3-Flash NVFP4: −1.72e-4 mean KL against exact W4A16, +60 % prefill throughput);
  - BF16 tensor-core tiles (`WideA16::kGgmlBf16`, `LinearRoutes::GgmlBf16Wide`) on GGUF K-quant
    expert and dense banks (on GLM-5.3-Flash GSQ-Q4: −1.4e-4 mean KL, ~3× faster expert prefill);
  - Compensated hi/lo-pair chunked GDN (`GdnChunkArithmetic::Compensated`, 40× smaller state error
    than plain chunked), two-term power-of-two `Fp8A8Pair`, `Q8HcSlicedK`, `Bf16IndexMma`, and
    fused `ops::qsa_prepare` on Qwen3.8-Flash-Next recipe C.
- **Exact speculative acceptance and constrained decoding.** DFlash2, MTP, n-gram copy proposals,
  and tree verification preserve the target model's greedy output and exact sampling distribution.

## 7. Rejected and not built

### 7.1 Adaptive (4 or 6) activation block scaling

Choosing max-to-6 vs. max-to-4 per 16-value activation block worsened NVIDIA NVFP4 KL by +12 % and
slowed prefill/decode by 0.4–0.75 %. Rejected; `quantize_nvfp4_k16` keeps single amax-to-6 scaling.

### 7.2 Truncated QSA index planes

Truncating QSA's pooled 128-wide BF16 index keys (256 B/block, 208 MiB/lane at 256K;
[design §14.1](qwen3_8-flash-next-design.md#141-selection-over-the-pooled-index-key-plane)) to 4-bit
(80 B/block) failed top-512 selected-set agreement at `>= 128K` context (mean 0.9213, worst layer
0.8951 vs. 0.95/0.90 bar). 12-bit truncation passed agreement (0.9618) but saved under 1 % of
expert frames while complicating every plane reader. Rejected.

### 7.3 Rejected approximate kernel variants

Historical kernel variants evaluated and discarded during development:

- **Single-term A4/A8 batched decode** (`batched-a4-decode`, `batched-a8-decode`) and **one-term
  A4 gate/up with "four over six" scales:** coarse 4-bit/8-bit activation floors degraded decode
  distribution quality; two-term residual accumulation (`AllowA4Residual`/`AllowA8Residual`)
  resolved it.
- **Groupwise Q4 MLP `w4a8` (`q4-w4a8`):** per-token INT8 activations on Q4 gate/up degraded KL
  unacceptably despite +11.5 % prefill speed; removed.
- **2+3 residual split for `WideA16::kA4Residual`:** degraded tail KL compared to the 3-term
  residual schedule.
- **`max/448` scale pairs for `Fp8A8Pair`:** worsened decode tail and NLL; replaced by
  power-of-two scale pairs.

### 7.4 A UD-Q4_K_XL artifact for Qwen3.8-Flash-Next (not built)

Not built: UD-Q4_K_XL takes ~13 % more expert bytes than NVFP4 recipe B, loses ~12 % VRAM frames,
and runs INT8 rather than FP4 tensor cores while scoring lower quality (§4.1–§4.2). Adding it would
only require `q5_1` support and Q4_K/Q5_K + Q5_1/Q8_0 expert-bank pairs
([design §6.3](qwen3_8-flash-next-design.md#63-expert-banks-and-model-role-tensors),
[§17.3](qwen3_8-flash-next-design.md#173-w4a16-and-exact-block-arithmetic)).

### 7.5 Converter-side NVFP4 methods (OSFP4, DualQuant — not adopted)

Evaluated against `nvfp4_absmax` / `nvfp4_mse` on 25 real Qwen3.8-Flash-Next matrices with a
pre-registered bar (`>= 22/25` wins, median relative Frobenius GEMM-error reduction `>= 10 %`):
neither cleared the bar (OSFP4 smoothing 3.94 % median reduction, OSFP4 scale selection alone
2.57 %, DualQuant −3.75 %, 0/25 wins) because `nvfp4_mse` already runs an exhaustive E4M3FN group
scale search. Both methods also require per-channel runtime activation scales unsupported by the
closed `nvfp4` scalar-divisor format. Not adopted.

### 7.6 SealKV Q6/Q8 KV cache (arXiv:2612.02036 — not adopted)

Evaluated 2026-12-06 on RTX PRO 6000 via an in-place BF16 KV hook in `infernix-perplexity`
(`wikitext/00.txt`, 8K context, 4K stride, 15 windows, KL against BF16 KV; simulated `INT8-G64`
calibrated within 0.6–1.5 % of native `int8`, `p >= 0.29`). SealKV's CPTC `L = 10` (and `L = 16`)
codebook indexes a 64-entry symmetric E2M5 table (127 distinct levels), hard-capping Gaussian
accuracy at 5.94 effective bits (`b = 6`: 5.41, `b = 8`: 5.94) vs. `INT8-G64`'s 7.40 effective bits
(it beats `FP8-E4M3` only because FP8 has 5.26 effective bits).

| Variant (KL `×10⁻³` vs. BF16 KV) | Qwen3.8-Flash-Next (65K tok, chunk 128, sink 128 / win 256+) | GLM-5.3-Flash (63K tok, chunk 2048, sink 128 / win 0) |
|---|---:|---:|
| Native `int8` (`INT8-G64`, unprotected) | 9.00 | 6.73 |
| Native `fp8` / `nvfp4` / `k4v2` | 12.02 / 22.57 / 22.30 | — |
| SealKV `K4V4` (protected) | 9.93 | 8.53 |
| SealKV `K6V6` / `K8V8` (unprotected) | 10.06 / 9.76 | 7.26 / 6.98 |
| SealKV `K6V6` / `K8V8` (protected) | 8.47 / 8.68 | 6.73 / 6.62 |
| Scalar `INT6-G64` + RHT + BMS (protected) | 8.43 | — |
| Our `INT8-G64` + same BF16 protection | 8.40 | 6.37 |
| `INT8-row` / `INT8-G64` + RHT + BMS (protected) | 8.12 / 8.20 | — / 6.34 |

- **At 6–8 bits, RHT + BMS + BF16 sink/window drives the gain, not CPTC:** unprotected `K6V6`/`K8V8`
  lose to native `int8` on both models, and matched-protection `INT8-G64` beats both (plain
  `INT6-G64` also ties `K6V6` with no Viterbi search). BF16 protection accounts for most of the drop
  (−5.9 % on Qwen, −4.8 % on GLM); RHT + BMS adds −3.4 % on Qwen (`INT8-row`, 12/15 windows,
  `p = 0.011`; −9.1 % total vs. native `int8`, 15/15, `p = 0.0009`) and −1.0 % on GLM (`p = 0.43`),
  with top-1 agreement changing `< 0.05` points and perplexity flat.
- **Why `INT6 + RHT + BMS + sink/window` is not adopted for the fleet:** once FP16 scales, INT4
  block means, and unchanged BF16 pooled index keys (64 B/tok/layer) are counted, it cuts KV VRAM
  by only ~19 % (~1.2 GiB on GLM-5.3-Flash's 1M pool, +0.7–1.1 % resident experts; ~3.3–3.8 GiB on
  Qwen3.8-Flash-Next, where all experts already fit in VRAM). That does not pay for non-byte-aligned
  6-bit unpacking, breaking 1-token KV independence across prefix snapshots/forks/Replay, or the
  mismatch between 16-token BMS blocks and 4-token sparse QSA/DSA selection.
- **Where SealKV wins is 4 bits:** `K4V4` (4.32 b/v, `9.93 × 10⁻³` KL on Qwen) cuts KL more than 2×
  below `nvfp4` and `k4v2` and beats `fp8`. Not adopted to replace `INT8-G64`; worth revisiting only
  if a 4-bit serving tier becomes a requirement.
