# GLM-5.3-Flash: design

This document is the design authority for `Glm5NextForConditionalGeneration` (GLM-5.3-Flash),
model family `glm5_next`. Shared mechanisms live in their own authorities:
[MoE offload design](moe-offload-design.md) (**MoE §N**), [DFlash and DFlash2](dflash.md),
[Hybrid prefix cache](hybrid-prefix-cache-spec.md), [Model quality](model-quality.md) §6, and
user guides [GLM-5.3-Flash](../glm5_3-flash.md) / [Expert placement](../expert-placement.md).
[Qwen3.8-Flash-Next's design](qwen3_8-flash-next-design.md) is cited as **FN §x** only for
comparative measurements.

Built: the Engine, `infernix`, `infernix-serve`, `infernix_bench` and causal scoring; NVFP4
W4A16 and GGUF K-quant (Q4_K/Q3_K/Q2_K) routed experts in any VRAM : RAM : SSD ratio; BF16 and
INT8-G64 latent caches; online per-batch DFlash2 speculation (`--draft-tokens auto`, 1–6 lanes);
prefill by streamed experts, layer-major walk spans (1-chunk beside-decode stepping) and wide
tensor-core expert routes (`WideA16::kA4Residual`, `WideA16::kGgmlBf16`); centralized 3-tier prefix cache (idle-lane
GPU + auto Host RAM + optional cuFile Disk); stepped image and video prompts. This family is the default serving
profile (`configs/GLM-5.3-Flash.toml`, loaded via `build/apps/infernix-monitor load` or
`build/apps/infernix-serve --config configs/GLM-5.3-Flash.toml`), with
`configs/GLM-5.3-Flash-GSQ.toml` for the GGUF K-quant build.
Every rejected option and open/not-built item is in §17 with its reason.

Every number is labelled **measured** (date, machine and placement named), **upstream** (the
model card, reference code or artifact metadata, §19) or **model** (computed from stated inputs).
Measurements ran on the production machine — one RTX PRO 6000 Blackwell (96 GB, `sm_120a`,
188 SMs, 1.79 TB/s), PCIe Gen5 x16, a Ryzen 9 9950X3D2 with 182 GiB of usable RAM, one Gen5 NVMe
(T710) — on 2026-11-27 unless an earlier date is stated.

---

## Contents

1. [Status and measured performance](#1-status-and-measured-performance)
2. [Model facts](#2-model-facts)
3. [Artifact and conversion](#3-artifact-and-conversion)
4. [Ownership in the engine](#4-ownership-in-the-engine)
5. [Decode round](#5-decode-round)
6. [Expert residency, placement and miss service](#6-expert-residency-placement-and-miss-service)
7. [Sparse MLA attention and the pooled indexer](#7-sparse-mla-attention-and-the-pooled-indexer)
8. [Kimi Delta Attention](#8-kimi-delta-attention)
9. [Manifold-constrained hyper-connections](#9-manifold-constrained-hyper-connections)
10. [Speculative decoding](#10-speculative-decoding)
11. [Prefill](#11-prefill)
12. [Prefix cache](#12-prefix-cache)
13. [Memory](#13-memory)
14. [Numerics and qualification](#14-numerics-and-qualification)
15. [Frontend, vision and serving](#15-frontend-vision-and-serving)
16. [Configuration](#16-configuration)
17. [Rejected and not built](#17-rejected-and-not-built)
18. [External evidence](#18-external-evidence)
19. [Sources](#19-sources)

---

## 1. Status and measured performance

**Serving configurations:**

- **NVFP4 (default)** (`configs/GLM-5.3-Flash.toml`): `orcarouter/GLM-5.3-Flash-Uncensored-NVFP4`
  (BF16 dense 15.44 GiB, NVFP4 experts 159.5 GiB), `--experts vram=39%,ram=61%` (4,717 VRAM /
  7,379 RAM / 0 SSD), INT8 latents, `--max-context 524288`, unified `--kv-capacity 1048576`
  (6.36 GiB) shared across six concurrent lanes via incremental KV reservation and pause/Replay,
  online per-batch DFlash2 `--draft-tokens auto` (§10.2), the centralized 3-tier prefix cache with
  idle-lane GPU residency, auto-sized Host tier (13.81 GiB = 3 × 512K INT8 lines + 24 snapshots) and
  optional cuFile Disk tier (§12), and `--vision` with the tower streamed from pinned RAM.
- **GSQ-Q4 GGUF (optional)** (`configs/GLM-5.3-Flash-GSQ.toml`): `GCSA-AiLab` RCO-GSQ Q4
  GGUF (Q8 dense 9.25 GiB, Q4_K/Q3_K/Q2_K experts 118.1 GiB, §3.3), `--experts vram=59%,ram=41%`
  (7,098 VRAM / 4,998 RAM / 0 SSD), same serving flags (`--vision` imports the tower from the
  orcarouter checkpoint).

Both configurations stay under the 95 % VRAM cap (92,993 MiB). Explicit `--kv-capacity` sizes one
unified paged KV pool shared across concurrent lanes (6.36 GiB INT8 at 1,048,576 tokens), while
requests reserve KV incrementally per unit and recover by pause/Replay if active tokens exceed the
pool; automatic mode sizes KV to `max-concurrency × max-context`.

Measured on the 2026-11-28 build for decode and T1 (and 2026-11-27 for prefill and perplexity:
LRFU-Blend shared offload cache policy with adaptive decode admissions, fused route/dispatch/plan
with inline `encode_x_acts` / `ggml_encode_x` and fast-skip `fetch_plan`, online DFlash2
`RoundCostModel`, 3-term `expert-a4-residual` and `ggml-bf16-prefill` wide prefill, 16-warp
`64h × 16t` sparse MLA prefill, double-buffered `mhc`, direct `linear_rows` for BF16 skinny GEMVs
(2-inst unpack) and shared Q8 sliced-K decode routes plus composed `linear_group`, hoisted/double-buffered
4-column narrow W4A16 rows, L2 warming scaled to device L2 size, `MmaR128T128` Q8 dense prefill, and
14-worker / 16-job per-width miss splits (`128/120` NVFP4, `128/104` GGUF);
`infernix_glm5_next_engine_bench` 512 tokens, median and range of four sets after warm-up;
`infernix_bench` INT8 KV chunk 4,096; `infernix-perplexity` quick corpus, context 8192, stride 4096,
INT8 KV, 252,823 positions):

| Measurement | NVFP4, `vram=40%,ram=60%` (4,838 / 7,258 / 0) | GSQ-Q4, `vram=59%,ram=41%` (7,098 / 4,998 / 0) |
|---|---|---|
| Decode, 1 request, plain | 44.0 (43.0-44.7) tok/s | 70.0 (69.8-70.0) tok/s |
| Decode, 1 request, DFlash2 `auto` (greedy) | 56.8 (54.1-61.4) tok/s | 100.0 (92.5-100.9) tok/s |
| Decode, 1 request, DFlash2 `auto` (T = 1.0) | 57.9 (51.8-58.5) tok/s | 97.7 (90.8-106.6) tok/s |
| Decode, 4 requests, plain (aggregate) | 76.8 (75.5-78.6) tok/s | 150.0 (145.5-152.6) tok/s |
| T1 `round_bench` at equal `vram=40%` (`1x1` / `4x1` / `1x4`) | 43.2 / 134.5 / 105.0 tok/s | 52.4 / 151.2 / 105.7 tok/s |
| Prefill (`infernix_bench` `pp4096` / `pp16384` / `pp32768`) | 2.37k / 5.75k / 5.68k tok/s | 4.48k / 4.46k / 4.32k tok/s |
| Live serving prefill, 17.6K prompt beside 3 decodes | 5.68k tok/s | 4.40k tok/s |
| Live serving peak VRAM (3 × 1K decodes + 17.6K prompt + repeat, `--vision`) | 92,666 MiB (headroom 327 MiB) | 91,986 MiB (headroom 1,007 MiB) |
| Quick-corpus perplexity (different abliterations; not a quant comparison) | 3.1496 (`mean_nll` 1.1473) | 3.2526 (`mean_nll` 1.1794) |

Full T3 HTTP serving matrices (`make t3 FAMILY=glm5_next`, `bench/t3/bench_infernix.py`, commit
`0b11c7275`, 2026-12-03, Ryzen 9 9950X3D2 UCLK = MEMCLK 1:1, one boot per artifact, placements
switched live via `POST /admin/expert-placement`, online per-batch DFlash2 `auto`, INT8 KV, 6 lanes
× 524,288 sharing a 1,048,576-token unified KV pool, `--vision`, CPU offload `auto`, zero disturbed
rows):

| Artifact / placement | VRAM / RAM / SSD experts | Switch | Proc VRAM (experts / KV / other GiB) | `short_C1` | `ctx30k_C1` | `prefill30k` | `C6_agg` | Accept |
|---|---|---|---|---|---|---|---|---|
| **NVFP4** `vram=39%,ram=61%` | 4,675 / 7,131 / 290 | 0.0 s | 89.4 (62.2 / 6.4 / 20.9) | 50 tok/s | 48 tok/s | 6,010 tok/s | 66 tok/s | 72.3 % |
| **NVFP4** `vram=30%,ram=70%` | 3,587 / 8,182 / 327 | 17.4 s | 75.1 (47.9 / 6.4 / 20.9) | 39 tok/s | 39 tok/s | 5,930 tok/s | 48 tok/s | 75.8 % |
| **NVFP4** `vram=25%,ram=55%,ssd=20%` | 3,024 / 6,653 / 2,419 | 16.2 s | 67.1 (39.9 / 6.4 / 20.9) | 29 tok/s | 29 tok/s | 5,830 tok/s | 37 tok/s | 73.4 % |
| **NVFP4** `vram=39%,ram=61%` (return) | 4,675 / 7,128 / 293 | 25.3 s | 89.4 (62.2 / 6.4 / 20.9) | 50 tok/s | 48 tok/s | 5,960 tok/s | 66 tok/s | 74.9 % |
| **GSQ-Q4** `vram=59%,ram=41%` | 7,056 / 4,899 / 141 | 8.8 s | 90.3 (69.4 / 6.4 / 14.6) | 102 tok/s | 96 tok/s | 4,560 tok/s | 152 tok/s | 66.5 % |
| **GSQ-Q4** `vram=45%,ram=55%` | 5,376 / 6,521 / 199 | 11.3 s | 74.0 (53.1 / 6.4 / 14.6) | 68 tok/s | 72 tok/s | 4,540 tok/s | 103 tok/s | 70.1 % |
| **GSQ-Q4** `vram=40%,ram=40%,ssd=20%` | 4,792 / 4,836 / 2,468 | 9.3 s | 68.3 (47.3 / 6.4 / 14.6) | 53 tok/s | 49 tok/s | 4,570 tok/s | 80 tok/s | 70.8 % |
| **GSQ-Q4** `vram=59%,ram=41%` (return) | 7,056 / 4,900 / 140 | 16.3 s | 90.4 (69.4 / 6.4 / 14.6) | 103 tok/s | 96 tok/s | 4,570 tok/s | 155 tok/s | 65.6 % |

Over the prior `a894e68a7` baseline (2026-12-02, UCLK 1:2, before CPU MoE/KDA commit optimizations
in `892ebb7ce` and centralized CPU offload policy in `0b11c7275`), GSQ-Q4 improved across every
placement (`vram=59%` `short_C1` 98 → 102–103, `ctx30k_C1` 91–93 → 96, `C6_agg` 151 → 152–155;
`vram=45%` `ctx30k_C1` 67 → 72, `C6_agg` 99 → 103; `vram=40%,ram=40%,ssd=20%` `short_C1` 50 → 53,
`C6_agg` 76 → 80) and NVFP4 improved on `ctx30k_C1` (45 → 48 at `vram=39%`, 36 → 39 at `vram=30%`),
`prefill30k` (5,820 → 6,010), and `C6_agg` (64–65 → 66 at `vram=39%`, 46 → 48 at `vram=30%`;
`vram=25%,ram=55%,ssd=20%` stayed within 1 tok/s at 29 vs 30 `short_C1`, 29 vs 28 `ctx30k_C1`, and
37 vs 38 `C6_agg`). Each
`vram + ram = 100 %` row starts the workload at 0 SSD experts (`4,717 / 7,379 / 0` NVFP4;
`7,098 / 4,998 / 0` GSQ-Q4); the small post-workload SSD counts (`140–327`) are experts evicted by
`prefill30k`'s frame lease immediately before `C6`, which idle `settle_placement()` releases shadows
for and pulls back into RAM (`0` shadows remaining after settle).

Agentic concurrency frontier (`make t3-frontier`, `bench/t3/bench_infernix_frontier.py`, commit
`0b11c7275`, 2026-12-03, production-shaped `agentic` traffic, seed 1000, scale 1.0, 150 s/level,
SLA 30 tok/s per user, 0 request errors across all levels):

| Artifact / placement | `C` | Reqs | Total out tok/s | Per-user tok/s (med / p10) | TTFT p50 / p90 s | Accept | Cache hit | Proc VRAM | Frontier |
|---|---:|---:|---:|---|---|---|---|---:|---|
| **GSQ-Q4** `vram=59%,ram=41%` | 1 | 18 | 91.9 | 77.9 / 59.2 | 1.46 / 5.26 | 76.9 % | 80.4 % | 90.3 GiB | yes (SLA) |
| **GSQ-Q4** `vram=59%,ram=41%` | 2 | 24 | 75.6 | 46.0 / 38.2 | 1.78 / 7.42 | 80.2 % | 82.6 % | 90.3 GiB | |
| **GSQ-Q4** `vram=59%,ram=41%` | 4 | 26 | 70.7 | 39.5 / 31.8 | 1.91 / 10.78 | 76.3 % | 83.6 % | 90.3 GiB | |
| **GSQ-Q4** `vram=59%,ram=41%` | 6 | 22 | 79.0 | 45.1 / 38.5 | 1.82 / 9.56 | 80.1 % | 81.4 % | 90.3 GiB | |
| **NVFP4** `vram=39%,ram=61%` | 1 | 20 | 37.2 | 40.9 / 36.2 | 2.14 / 4.17 | 81.7 % | 82.0 % | 89.4 GiB | yes (SLA) |
| **NVFP4** `vram=39%,ram=61%` | 2 | 21 | 38.6 | 24.2 / 22.7 | 2.64 / 6.74 | 82.6 % | 81.3 % | 89.4 GiB | yes |
| **NVFP4** `vram=39%,ram=61%` | 4 | 16 | 37.2 | 21.6 / 18.9 | 2.81 / 5.53 | 79.2 % | 80.0 % | 89.4 GiB | |
| **NVFP4** `vram=39%,ram=61%` | 6 | 23 | 27.8 | 18.5 / 17.6 | 3.06 / 7.91 | 80.6 % | 82.3 % | 89.4 GiB | |

Because `agentic` traffic feeds live model outputs back into subsequent turns over a 150 s issue
window, aggregate `Total out tok/s` reflects each level's realized output-to-prefill ratio (for
example, GSQ-Q4 `C=1` completed 80.4K output tokens across an 875 s drain span, whereas NVFP4 `C=6`
generated 4.2K output tokens across 207K computed prefill tokens in 153 s while keeping 18.5 med /
17.6 p10 tok/s/user).

Long-context and vision checks (NVFP4, 2026-11-24): a 255,771-token prompt prefills and decodes
without error; one-lane decode after a 130,164-token prompt retains 97 % of its 3,964-token speed
(36.8 vs 38.1 tok/s on the 2026-11-24 build); adding image (551 tokens) and video (1,544 tokens)
requests under `--vision` stays within the text-serving VRAM peak.

Speeds sit below Flash-Next's (440 tok/s at `vram=100%`, README `#measured`) because routed experts exceed
VRAM (159.5 / 118.1 GiB), each miss moves 8.26-14.16 MB (3-5× Flash-Next's 2.76 MB), dense reads
per token are large (≈ 16.7 GB BF16 on NVFP4; ≈ 9.3 GB Q8 on GSQ-Q4), and routing locality is
flatter (§18). Current 6-lane / 524K serving VRAM ledgers are in §13.1.

An opt-in Q8-dense NVFP4 recipe (`glm5_3_flash_nvfp4_orcarouter_q8dense`, model 9.17 GiB,
fitting `vram=44%`) is built but not served: even with embeddings, `lm_head`, routers, KDA
control projections, `key_up`/`value_up` and the indexer kept in BF16, it measured mean KL
0.0058, p99 0.066, top-1 97.3 % (PPL 3.1515 vs 3.1489) against BF16 dense, above the 0.002 KL
gate (§17.2).

## 2. Model facts

### 2.1 Configuration (upstream)

From `zai-org/GLM-5.3-Flash` `config.json` and Transformers `configuration_glm5_next.py`. The
loader checks the artifact's own `config.json` against these.

| Quantity | Value |
|---|---|
| Layers | 45 + 1 MTP layer (index 45). Layer i is KDA when i % 4 ≠ 3, sparse MLA when i % 4 = 3: 34 KDA, 11 MLA (3, 7, …, 43) |
| Hidden width | H = 4096; RMSNorm eps 1e-5, weight multiplies (no unit offset) |
| Residual | mHC, 4 streams (16,384 wide), two mixers per layer, 20 Sinkhorn iterations, eps 1e-6 |
| KDA | 64 heads, head dimension 128, short conv kernel 4 (per q/k/v, SiLU), gate lower bound −5, FP32 state 64 × 128 × 128 per layer. Separate `q_proj`, `k_proj`, `v_proj` [8192 × 4096] and separate `q_conv1d`, `k_conv1d`, `v_conv1d` weights [8192, 1, 4] |
| Sparse MLA | 64 heads; q_lora_rank 1536; kv_lora_rank 512; qk_nope 256, **qk_rope 0 (no positional encoding anywhere in the text model)**; v_head 256; softmax scale 256^−½ |
| Indexer (every MLA layer `full`) | 32 heads × 128, LayerNorm keys, softmax-gated pools of 4 tokens with a learned positional bias, relu scores weighted per head, top 512 pools (2,048 tokens) plus the incomplete tail |
| MoE | Layers 0-2 dense SwiGLU (I = 12,288); layers 3-44: 288 routed experts, top-8, width 2,048, 1 ungated shared expert of width 2,048 |
| Router | FP32 logits, sigmoid scores; selection on scores + `e_score_correction_bias`; weights = unbiased scores of the 8, normalized, × 2.5 (`noaux_tc`, n_group = topk_group = 1) |
| SwiGLU clamp | gate ≤ 10, up ∈ [−10, 10] (`swiglu_limit` 10), on routed, shared and dense MLPs |
| Vocabulary | 154,880; untied `lm_head`; final RMSNorm after the unweighted mean of the 4 streams |
| Context | 1,048,576 positions (no RoPE, so no YaRN question) |
| MTP layer | enorm, hnorm, `eh_proj` [4096 × 8192], one sparse-MLA block with its own indexer and MoE (288 routed + shared), `shared_head.norm`, the main `lm_head`; no hyper-connections. Stored in BF16 in the default artifact, including its 288 routed experts; the engine does not load it (§17.1) |

### 2.2 Mathematics (upstream, Transformers `modeling_glm5_next.py`)

Written once here so every Op and oracle uses the same statement. Shapes per token; R is the
residual, 4 streams of H.

**Embedding.** R_s = embed(t) for s = 0..3 (four identical copies).

**mHC mixer** (`Glm5NextTextHyperConnection`; `fn` BF16 [24, 16384] upcast to FP32, `base`/`scale`
FP32; the block input norm is an unweighted RMSNorm with eps 1e-5 over the flattened 16,384
values):

```text
f      = fn · (R_flat / rms(R_flat))            rms with eps 1e-5, no weight; f computed in FP32
pre    = sigmoid(f[0:4]  · scale0 + base[0:4]) + 1e-6
post   = 2 · sigmoid(f[4:8] · scale1 + base[4:8])
comb   = softmax_row(f[8:24] · scale2 + base[8:24] as 4×4) + 1e-6
comb   = comb / (colsum(comb) + 1e-6);  repeat 19×: comb /= rowsum + 1e-6; comb /= colsum + 1e-6
x      = bf16( Σ_s pre_s · R_s )                                     collapse in FP32, rounded once
... block (norm, attention or MLP) produces y ...
R'     = bf16(post) ⊙ y + bf16(comb)ᵀ @ R      the reference computes the update in BF16,
                                               matmul included; streams stay BF16
```

**Decoder layer.** `(post, comb, x) = attn_hc(R)`; `x = input_layernorm(x)`; `y = attn(x)`;
R = mix(post, comb, y, R); `(post, comb, x) = ffn_hc(R)`; `x = post_attention_layernorm(x)`;
`y = mlp(x)`; R = mix(...). Head: `logits = lm_head(norm(mean_s R_s))`.

**KDA layer** (`Glm5NextTextLinearAttention`):

```text
q, k, v = SiLU(conv4(W_q x)), SiLU(conv4(W_k x)), SiLU(conv4(W_v x))   each 64 × 128; decode runs
                                               causal_conv1d_update over the concatenated q|k|v
                                               channels (one conv state, 24,576 channels)
g_in    = W_fb (W_fa x) + dt_bias                                              64 × 128, FP32
log α   = −5 · sigmoid(exp(A_log) · g_in)                                      per channel
β       = sigmoid(W_b x)                                                       64
q, k    = l2norm(q), l2norm(k)  (FP32, eps 1e-6: x / sqrt(Σx² + eps));  q *= 128^−½
S_h     = S_h · diag(α);  S_h += β (v − S_h k) kᵀ;  o = S_h q                    FP32 state
o       = FP32 gated RMSNorm(o; w_o, eps 1e-5) · sigmoid(W_gb (W_ga x));  y = W_o o
```

This is exactly the `kimi_delta_attention` Op contract (lower bound in [−5, 0]): the Op takes the
raw gate input `g_in` with `dt_bias` and applies the sigmoid itself, including β.

**Sparse MLA layer** (`Glm5NextTextAttention`, NoPE):

```text
c_q   = RMSNorm(W_qa x)                       1536        (also the indexer's query input)
q_h   = W_qb,h c_q                            64 × 256
c_kv  = RMSNorm(W_kva x)                      512         cached per token (the latent)
k_h   = W_uk,h c_kv;  v_h = W_uv,h c_kv       W_kvb = [W_uk; W_uv] per head, 64 × (256 + 256)
o_h   = softmax_j(q_h·k_h,j / 16) v_h,j  over the selected tokens j
y     = W_o concat_h(o_h)                     16384 → 4096
```

**Indexer** (`Glm5NextTextIndexer`), per MLA layer:

```text
k_t   = LayerNorm(W_k x_t; γ, β, eps 1e-6)                        128 (weight and bias)
z_t   = W_g x_t                                                   128 (index_kpool_compress_gate)
pool p covers tokens 4p..4p+3 (pools start at the sequence's first valid key);
key_p = Σ_{i<4} p_i ⊙ k_{4p+i}   p_i = softmax_i(z_{4p+i} + ape[i]) cast to the key dtype (BF16),
                                 the weighted sum in BF16 — the reference's pooled keys are BF16
q_h   = W_qb_idx c_q                                              32 × 128
w_h   = (W_w x)_h · 32^−½
score_p = Σ_h w_h · relu(q_h · key_p · 128^−½)                     a pool is selectable only when its
                                                                   last token is visible
selected = top-min(512, P) pools by score  ∪  the visible incomplete tail (up to 3 tokens)
```

While the visible context is at most 2,051 tokens every token is selected and the layer equals
dense causal attention. Ties are broken by lower pool id in the engine (Transformers' `topk` leaves
them unspecified).

**MoE** (`Glm5NextTextMoE`): `s = sigmoid(W_r x)` (FP32 logits from the FP32 `gate.weight`);
`top8 = argtop8(s + bias)` (the group mask is a no-op: n_group = topk_group = 1);
`w_i = 2.5 · s_i / (Σ_{top8} s + 1e-20)`; `y = Σ_i w_i E_i(x) + E_shared(x)` with
`E(x) = W_d (SiLU(min(W_g x, 10)) ⊙ clamp(W_u x, −10, 10))` — the clamp applies to the dense,
shared and routed MLPs alike.

**NVFP4 expert** (compressed-tensors `nvfp4-pack-quantized`): `W = dequant(W_packed, W_scale,
W_global_scale)` with two FP4 E2M1 values per byte, one FP8 E4M3 scale per 16 inputs and one FP32
global scale per matrix; the engine computes `y = W x` at BF16 activations (W4A16, §5.3).

Where the reference's precision choices (BF16 residual update, BF16 pooled keys, the FP32 norms
and the clamp scope) look unintentional they are still the oracle's; §9 and §14 state where the
engine computes more precisely and how that is bounded.

### 2.3 Parameters and bytes

| Item | Parameters | Bytes stored (NVFP4 artifact) | Bytes read per decode token |
|---|---:|---:|---:|
| One routed expert: gate, up [4096 → 2048] and down [2048 → 4096], FP4 packed + FP8 E4M3 scale per 16 inputs + FP32 global scale | 25,165,824 | **14,155,776 = 13.5 MiB = 3,456 × 4 KiB** (§3.2) | — |
| Routed bank, 42 × 288 | 304.4 B | **171.2 GB (159.4 GiB)** | 336 experts: **4.76 GB** |
| Dense text: KDA projections 4.68 B, MLA 1.37 B, shared experts 1.06 B, dense MLPs 0.45 B, routers FP32 0.05 B, mHC/conv/`A_log`/`dt_bias`/norms ≈ 0.05 B | 7.66 B | **≈ 15.4 GB** (BF16, FP32 where the vendor kept it) | same |
| `lm_head` (BF16, untied) | 0.63 B | 1.27 GB | whole matrix |
| Token embedding (BF16) | 0.63 B | 1.27 GB | one row (host-resident) |
| MTP layer 45, BF16 | 7.44 B | ≈ 14.9 GB | — (not loaded) |
| Vision tower (24 blocks, BF16) | 0.56 B | ≈ 1.13 GB | — |
| **Whole artifact** (index `total_size`) | | **191.0 GiB in 65 shards** | |

What follows from these bytes (model, at the card's 1.79 TB/s):

- **The dense BF16 reads rival the experts.** ≈ 16.7 GB of dense weights (including `lm_head`)
  per token against 4.76 GB of all-hit routed weights: an all-hit NVFP4 token reads ≈ 21.8 GB
  (≈ 12.2 ms, ceiling ≈ 82 tok/s). The dense GEMVs take ≈ 8.1-8.4 ms per round (§6.5). An opt-in
  Q8-dense NVFP4 recipe cuts model bytes to 9.17 GiB (not default: it misses the 0.002 KL gate,
  §17.2), while the GSQ-Q4 GGUF artifact (§3.3) uses Q8_0 dense projections (model 9.25 GiB).
- **A miss moves 14.16 MB**, 5.1× Flash-Next's 2.76 MB record.
- **The KV cache is small.** One MLA latent is 512 values per token and layer: 11 MLA layers ×
  1 KiB = 11 KiB per token in BF16, plus 64 B of pooled index key per layer.
- **The recurrent state is large.** 34 × 64 × 128 × 128 × 4 B = 136 MiB of FP32 KDA state per
  sequence, read and written every token.
- **No n-gram table.** The official config has no n-gram keys and its 76,108-tensor index holds no
  table, so this family has no n-gram drafting (§17.3).

## 3. Artifact and conversion

### 3.1 The default artifact

[orcarouter/GLM-5.3-Flash-Uncensored-NVFP4](https://huggingface.co/orcarouter/GLM-5.3-Flash-Uncensored-NVFP4)
(the owner's choice): compressed-tensors `nvfp4-pack-quantized`, 191.0 GiB in 65 shards, the
layout of `RedHatAI/GLM-5.3-Flash-NVFP4`. The abliterated edit is orcarouter's, baked into its
block-FP8 checkpoint `orcarouter/GLM-5.3-Flash-Uncensored-FP8` before quantization. Only the routed
experts of layers 3-44 are quantized; every other tensor is BF16 dequantized from the vendor's
block FP8, with FP32 kept where the vendor had FP32.

| Tensor class | Stored | Engine form |
|---|---|---|
| Routed experts, 42 × 288 | per expert and matrix (`gate_proj`, `up_proj`, `down_proj`): `weight_packed` uint8, `weight_scale` FP8 E4M3 (one per 16 inputs), `weight_global_scale` FP32 | Packed words and per-16 scales relaid out verbatim as `nvfp4_expert_rg16_v1` records at GLM geometry (§3.2); the three global scales per expert ride the bank's binding |
| Everything else | BF16; F32 for `hc_*_base`, `hc_*_scale`, `A_log`, `dt_bias`, router `gate.weight`, `e_score_correction_bias` | Direct |
| `hc_attn_fn`, `hc_ffn_fn` | BF16 [24, 16384] (upcast to FP32 in the Op) | Direct |
| MTP layer 45 | BF16 throughout, including its 288 routed experts | Stored as the `mtp` component; not loaded |
| Vision tower | 24 blocks, BF16, plus `processor_config.json` | The `vision` component, every tensor BF16 as stored |

The checkpoint declares FP4 input activations (vLLM runs it W4A4). This engine runs the experts at
**A16**: the exact W4A16 arithmetic and record layout Qwen3.8-Flash-Next already uses (FN §6.3), so
no new expert kernel or codec was needed, and the activation side is strictly more precise.

**Quality is the card's published numbers.** Perplexity 2.894 against 2.788 for the FP8 source
(+3.8 %), mean KL 0.073 and top-1 agreement 91.7 % (upstream). The engine does not re-measure the
quantization (owner decision); its qualification is against references built from the same
checkpoint (§14).

### 3.2 Recipe and expert record

One recipe, `glm5_3_flash_nvfp4_orcarouter` (`tools/convert/official_recipes.py`), imports the
artifact as stored: `tools/convert/glm5_next.py` binds the parameters, the expert banks are written
by `tools/convert/sources/nvfp4_banks.py`, and the dense BF16/FP32 tensors pass through unchanged.
The converter refuses a compressed-tensors NVFP4 artifact whose quantized set or scale layout
differs (other quantized classes, a scale group other than 16 inputs, missing global scales),
naming the property. The DFlash2 drafter is a companion artifact
(`--components dflash2 --source dflash2=PATH`, recipe `glm5_3_flash_dflash2`).

**Record layout `nvfp4_expert_rg16_v1` at GLM geometry** (H = 4,096, I = 2,048; the
[storage layout](storage-layouts.md) with the geometry a compile-time parameter of the Op, §4.2).
A work unit is a 16-input block of a 16-row group: 16 rows × (8 packed bytes + 1 scale byte) =
144 B.

| Section | Content | Groups × blocks × 144 B | Bytes |
|---|---|---|---:|
| gate/up | row groups interleaved gate/up (2 × I / 16 = 256 groups), K / 16 = 256 blocks each | 256 × 256 × 144 | 9,437,184 |
| down | H / 16 = 256 row groups, I / 16 = 128 blocks each | 256 × 128 × 144 | 4,718,592 |
| **Record** | | | **14,155,776 = 13.5 MiB = 3,456 × 4 KiB** |

Scales live inside the record and every record is 4 KiB-aligned. The layout id carries no
geometry: H and I are properties of the bank, recorded in its binding. The records live in the
`.infernix` file set, and the shared SSD tier reads them in place with unbuffered reads (MoE §4.7);
that layout is what lets the converted artifact stream experts where a GGUF or safetensors file
read directly would not.

`kv_b` ([64 × 512 × 512] BF16, per head `[W_uk; W_uv]`) is stored as the Ops read it: `value_up`
[64 × 256 × 512] holds each head's W_uv as stored, and `key_up` [64 × 512 × 256] holds each head's
W_uk transposed, both BF16, so the absorbed products (§7.1) read one contiguous row per output. The
converter transposes it once.

### 3.3 The GGUF artifact

[GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF)
`Q4/GLM-5.3-Flash-Uncensored-GSQ-RCO-Q4.gguf` (llama.cpp arch `glm5-next`, 1,383 tensors;
served via `configs/GLM-5.3-Flash-GSQ.toml` at `vram=59%,ram=41%`) imports
bit-exactly: `tools.convert --model <orcarouter snapshot> --gguf <file> --recipe
glm5_3_flash_gcsa_gguf` (`tools/convert/glm5_next_gguf.py`). It reuses the 3.5-bit mixed
tensor-type allocation of `pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF` (`2 Q4_K / 105 Q3_K / 19 Q2_K`)
on top of GCSA's merged LoRA v2 abliteration (distinct from orcarouter's: the plain tensors equal
the orcarouter checkpoint's, while the residual-writing matrices and embedding differ).

| Tensor class | GGUF | Artifact |
|---|---|---|
| Routed experts, layer 3 | Q4_K gate/up, Q3_K down | `ggml_expert_q3_k_v1` banks, records verbatim (13.0 MB) |
| Routed experts, layers 4-37 | Q3_K | `ggml_expert_q3_k_v1` (10.8 MB) |
| Routed experts, layer 38 | Q3_K gate/up, Q2_K down | `ggml_expert_q2_k_v1` (9.96 MB) |
| Routed experts, layers 39-44 | Q2_K | `ggml_expert_q2_k_v1` (8.26 MB) |
| KDA q/k/v/o, MLA query up and output, dense MLP, shared expert | Q8_0 | `q8_g32_fp16`, the same codes and scales |
| `kv_a_mqa`, `k_b`, `v_b`, KDA beta and gate/forget ranks | BF16 | BF16 (`k_b`/`v_b` are already the absorbed blocks of §3.2) |
| Norms, router, mHC, indexer, `dt_bias`, convolutions | F32 | BF16 where every value is a BF16 value, FP32 where the engine binds FP32; the three KDA kernels fused as §8 reads them |
| Token embedding | Q8_0 | BF16 rows: d × code rounded once |
| `lm_head`, MLA `q_a`, KDA `A_log` | Q8_0, Q8_0, A = -exp(A_log) | from the checkpoint (the head and `q_a` BF16, because the head's rows and `q_a`'s packing with the BF16 latent need BF16), each checked against the GGUF: every Q8_0 value within half a step plus its binary16 scale's rounding of the checkpoint's, and -exp(A_log) within one binary32 ulp of A |
| MTP layer, vision tower | absent | no MTP; the tower from the checkpoint |

The routed experts take 118.1 GiB against the NVFP4 artifact's 159.5 GiB. The experts run the exact
A16 ggml arithmetic (`src/ops/ggml/ggml_exact.h`; Q2_K's per-16 minimum term reads each column's
16-element X sums) on the GPU and on the CPU miss lane, so a miss's route never changes the bits.
Up to 8 columns (`moe::kMaxColumns`) run the exact narrow dp4a kernels (`ggml_dp4a.cuh`, block-level
4-lane cooperative `add_block_quad` with `cp.async` row/block staging). Wide calls (prefill) run
BF16 tensor-core tiles (`WideA16::kGgmlBf16`, `ggml_bf16_tile.cuh` `compute_decode`, persistent one-CTA-per-SM grid over
(tile, row block) items with templated 128/64/32/16-column warp layouts, natural-K swizzled `sm.x`
with `ldmatrix_x4`, 1-warp-per-row `cp.async`, CTA-wide `compute_xsum`, `__byte_perm` unsigned BF16
decode, and SMEM-transposed `uint4` epilogue stores): calls of 64 or more columns
(`kGgmlBf16AllJobsMinColumns`) route every active non-CPU job through the BF16 tiles directly from
BF16 x (skipping limb encoding, the exact-tile plan and the narrow dp4a pass), while calls of 9-63
columns keep narrow dp4a for jobs of at most 8 entries. Narrow decode calls (`<= 8` columns) use
block-coalesced limb/sum encoding (`store_group_coalesced`) with specialized `kCols = 1/2/4`
gate/up and down kernels and cooperative 4-warp `h` encoding, while Q8 dense prefill adds a
1-barrier double-buffered `MmaR128T128` schedule (`WeightStages = 2`, 16-code magic-bias dequant,
2D L2 swizzle, coalesced `uint4` epilogue). Each 128 x 128 expert tile copies its rows' raw
256-element units by cp.async one unit ahead and decodes them in the K loop, x and h stay as
stored, and the sums are FP32. Q3_K's and Q2_K's code times sub-scale fits 8 bits, so it is stored
exact in BF16 and the MMAs sum a whole block before one multiply by d; Q4_K and Q8_0 scale per
slice. A 4,096-token chunk gives an expert about 114 entries, one tile, so a decoded plane (the
default geometry's form) would be used once. The record strides differ by layer, so the expert
cache keeps one frame pool per stride and gives every layer the same frame count (a switch target
rounds down to a multiple of 42). The RAM tier sizes every slot at the largest stride (layer 3's
13.0 MB), so it holds about 20 % fewer records than its bytes would at the mean stride.

Performance against the NVFP4 artifact is in §1. No published reference shares this artifact's
abliteration, so its quantization loss is not measured. GCSA's Q8_0 build of the same repository
is not one: against the Q4 build, `attn_output` of layers 15-44 (the 30 layers its adapter
targets) differs by a rank-1 term beyond any rounding, and layer 20's routed experts differ 4-6
times more along that direction than along a random one, while layers 0-14 match byte for byte or
as another rounding (2026-11-26, the converter's `require_shared_tensors` refuses it for
`--gguf-experts`).

A placement switch that rebuilds the RAM tier runs off the engine thread ([MoE offload
§4.8](moe-offload-design.md#48-placement-forms-and-the-runtime-switch)): switching `ram=41%` to
`25%` and back under a streaming decode (2026-11-26, `vram=59%`) left the longest gap between
tokens at 318 and 411 ms, against 17 s and more when the engine thread pinned, copied and freed
the tiers itself.

## 4. Ownership in the engine

### 4.1 The family

| Component | Owner | Location |
|---|---|---|
| Config interpretation (exact key set, refusals), mathematics, binding, block order, DFlash2 alignment | Model | `src/models/glm5_next/` (`config.*`, `weights.h`, `load.*`, `model.h`, `instance.*`, `options.*`, `sampling_defaults.h`, `execution/`, `shapes/`, `frontend/`) |
| Lanes, KDA state, MLA latent KV and index keys, the prefix cache binding, the DFlash2 drafter, graphs, the offload-tier composition, the prefill walk, vision encodes | Program | `src/models/glm5_next/program/` |
| Engine instance | Model | `instance.{h,cpp}`, instantiating `EngineBackendFor` over its own instance. The family enters `src/models/registry.*` only through `detect_artifact_architecture`, `family_option_rules` and `construct_engine_backend`, registers its linear shape tables in `src/models/shapes.cpp`, and is in `tests/test_layering.py`'s `FAMILIES` |
| Tokenizer pre-tokenizer, chat template, tool-call and reasoning parsing, image and video processing | Frontend | `src/models/glm5_next/frontend/` (§15) |
| Recipe, compressed-tensors import, block checks and reference forwards | Converter and tools | `tools/convert/glm5_next.py`, `tools/convert/sources/compressed_tensors.py`, `official_recipes.py`, `tools/glm5_next/` |

The vision weight stream and the pinned tower layout are shared with Qwen3.8-Flash-Next through
`src/models/common/vision/` (§15.2).

### 4.2 The shared offload tier and what this family added

The family composes `src/models/offload/` as Qwen3.8-Flash-Next does (MoE §1-§2); its own code is
the Forward's wiring, the round boundary and its error codes (`program/experts.cpp`). Placement
keys count the MoE layers only: key `b * experts + e` is expert e of model layer
`dense_layers + b`, and a placement file's layer rows are MoE layers.

Additions to the shared tier and Ops, each costing Qwen3.8-Flash-Next nothing:

- **Expert geometry as a compile-time parameter** (`src/ops/offloaded_sparse_moe/expert_layout.h`:
  `Geometry`, `Nvfp4Geometry<H, I>`), with instances 2560 × 640 (`qwen4_exp`, compiled code and
  bits unchanged) and 4096 × 2048 (this family) of the CPU and GPU routes.
- **`noaux_tc` routing** (`moe_route_dispatch_plan_noaux_tc`): FP32 sigmoid, bias in selection only,
  the unbiased scores normalized and × 2.5, the lower id on exact ties; a separate variant beside
  the softmax route, whose kernels are untouched.
- **The ungated shared expert and the SwiGLU clamp** (limit 10) as semantic inputs on every MLP
  class (`silu_mul_clamped`).
- **Q2_K/Q3_K GGUF expert banks, per-pool decode landing, and LFRU-Blend adaptive admissions**
  (MoE §4.3, §4.4, §9).

New Ops: `mhc` (§9), `dsa_indexer` (§7.3, sharing the exact radix select of
`src/ops/common/exact_topk_select.*` with `qsa`), `mla_sparse_attention` (§7.2) and the KDA calls
`kimi_delta_attention_batch_update`, `kimi_delta_attention_batch_verify` and
`kimi_delta_attention_fold` (§8). Core gained nothing.

## 5. Decode round

### 5.1 Round structure

```text
embed(host row) → 4 streams
per layer l (45):
  mhc_mix → RMSNorm → KDA (q/k/v projections, conv, gates, recurrence, gated norm, o_proj)
                      or MLA (q/kv latents, indexer, top-512 select, latent attention, o_proj)
  mhc_update_mix → RMSNorm → MLP:
     layers 0-2: dense SwiGLU
     layers 3-44: router (noaux_tc) → residency → GPU jobs | staged misses | CPU misses
                  shared expert ‖ routed experts (narrow W4A16 or ggml) ‖ CPU misses → combine
  mhc_update
head: mean of streams → norm → lm_head (FP32 logits) → sample → DFlash2 proposal (§10)
```

One round is captured as a CUDA graph per (batch, width). The Program is synchronous: one round in
flight. Host time between rounds is small against 14-24 ms decode rounds, so chained rounds are
not built (Flash-Next measured its own and kept the synchronous contract, FN §8.8).

### 5.2 Router and miss classification

The router computes FP32 logits (BF16 logits create ties, FN §17.7), selects the top-8 of
`sigmoid(logit) + bias` with the lower id winning exact ties, and weights the unbiased scores as
§2.2 states. Classification and the job list are the shared dispatch plan (MoE §6.1-§6.2): a
`READY` frame is a GPU job; a RAM-resident miss is a CPU job or a staged copy; an SSD-only miss
goes to the fetch channel. The arbitration is MoE §6.1; this family's split is §6.3.

### 5.3 Expert arithmetic: W4A16

Every routed expert, on every route and processor, computes the same bits (MoE §2):

1. **Dequantization.** FP4 nibbles decode through the E2M1 table; each 16-weight group multiplies
   its FP8 E4M3 scale and the matrix's FP32 global scale, giving BF16 weights. The operation is
   fixed-order and identical everywhere.
2. **Dot products.** Narrow calls (`T <= 128` or narrow jobs `<= 8` entries) encode BF16 activations
   into 24-bit fixed-point limbs per column and accumulate exact int64 row sums: GPU narrow dp4a
   row kernels (`gate_up_rows_kernel_a16`, `down_rows_kernel_a16`, streaming double-buffered
   weight chunks decoded once and reused across up to 4 columns with direct `__ldg` activations and
   pre-wait `w0` down-weight preloading at the 4096 × 2048 geometry) and the bit-exact CPU W4A16
   AVX-512 path (`src/ops/offloaded_sparse_moe/cpu/w4a16_expert.cpp`). Wide prefill calls run
   3-term residual FP4 Tensor Core tiles (`WideA16::kA4Residual`, §14) on NVFP4 banks and BF16
   tensor-core tiles (`WideA16::kGgmlBf16`, §3.3) on GGUF K-quant banks.
3. **Clamp and SwiGLU.** gate and up outputs are clamped as exact operations on BF16 values,
   SwiGLU runs in FP32 and h rounds to BF16. The combine is `y = bf16(Σ_i w_i · y_i + y_shared)` in
   FP32, in ascending expert id, so placement cannot change it.

## 6. Expert residency, placement and miss service

The tiers, frame pools, LFRU-Blend policy, landing, leases, the RAM tier, the SSD tier, the
placement forms, the runtime switch and the memory laws are the shared tier's (MoE §4). The
subject is the 12,096 routed keys (42 × 288).

### 6.1 Placement

The serving splits are `vram=39%,ram=61%` for NVFP4 (4,717 / 7,379 / 0) and `vram=59%,ram=41%`
for GSQ-Q4 (7,098 / 4,998 / 0); the opt-in Q8-dense NVFP4 artifact fits `vram=44%` at 4 lanes.
Each is the largest VRAM share that stays under the 95 % cap (92,993 MiB) with the prefix cache
on at 6 lanes × 524,288 sharing a unified 1,048,576-token INT8 KV pool and puts no expert on the
SSD. Adding an SSD share measured slower under production's DFlash2 and prefix-cache settings
(NVFP4, `infernix_glm5_next_engine_bench`, 4 × 262K, K = 3, 4 sets, 2026-11-24):

| Split | VRAM / RAM / SSD experts | One request, tok/s | Four requests, aggregate tok/s |
|---|---|---|---|
| `vram=40%,ram=60%` | 4,838 / 7,258 / 0 | 41.1 (37.1-42.7) | 59.9 (56.5-62.0) |
| `vram=40%,ram=50%,ssd=10%` | 4,838 / 6,048 / 1,210 | 37.9 (34.0-38.5) | 54.7 (52.2-57.7) |
| `vram=40%,ram=40%,ssd=20%` | 4,839 / 4,838 / 2,419 | 34.2 (32.6-36.3) | 54.5 (50.9-57.2) |

### 6.2 VRAM policy and promotions

Decode and verification rounds use the shared **LFRU-Blend** adaptive decode policy
(`ExpertResidency::after_round`, MoE §4.3-§4.4: `kLandingSlots = 16`/layer, `kDecodeAdaptiveH2DCap
= 6` H2D admissions/round, cold pre-demotion, steady landing frontier). Unconditional per-token
promotion saturated PCIe and lost ≈ 25 % decode speed (§17.1). `kDecodePromotionInterval = 32`
(`decode_budget`) applies only to small prefill chunks (`<= 8` columns); wide prefill calls and
layer walks promote nothing (MoE §7.3).

### 6.3 Miss service

CPU-served misses resolve through the shared offload policy (`models/offload/cpu_offload_policy.h`,
MoE §5.6) after the startup PCIe link probe (`measure_link()`), with manual CLI/TOML overrides
(`--cpu-expert-workers`, `--cpu-expert-jobs`, `--cpu-pcie-share`). Automatic defaults are 14
workers (clamped to host hardware threads), up to 16 CPU jobs per layer call, `128/256` (50 % PCIe,
preserving `M / 2` landing copies so `M = 2` misses never starve VRAM cache warm-up) on narrow
calls (`T = 1..3`), stepping at `T >= 4` to `120/256` (~46.9 % PCIe) for NVFP4 and `104/256`
(~40.6 % PCIe) for GGUF K-quant banks on fast links (`>= 40 GB/s`), and `64/256` on narrower links.
Re-swept under BIOS UCLK = MEMCLK (1:1) on Ryzen 9 9950X3D2 (2026-12-03, cold-DRAM CPU rate rose
+32.6 % from 54.3 → 72.0 GB/s on GGUF Q3_K and 75.0 GB/s on NVFP4): because CPU workers and PCIe
DMA share the DDR5 bus, `wide = 104/256` remained optimal on GSQ-Q4 (`vram=59%`, `1x1` 64.8, `4x1`
178.5, `6x1` 245.9, `1x4` 158.4 tok/s; `14` workers beat `16` by ~0.8 %) and `104–120/256` formed a
flat ±1 % plateau on NVFP4 (`vram=39%`, `120/256`: `1x1` 42.5, `4x1` 110.5, `6x1` 151.3, `1x4`
107.0 tok/s; dropping narrow share to `64/256` lost 28 % on `1x1` from landing starvation). The CPU
runs alongside 4-block batched AVX-512 VNNI K-quant decoding with SIMD sub-scales, fused min terms,
vectorized SwiGLU, and batch prefetching (`kDefaultPrefetchBytes = 2,048`) in `cpu/ggml_expert.cpp`,
deduplicated CPU `x` encoding in `cpu/expert_team.cpp`, a 32-CTA × 32 KiB staging window in
`moe_layer.cu`, and fused route/dispatch/plan with inline `encode_x_acts` / `ggml_encode_x` and
fast-skip `fetch_plan` (MoE §5.2-§5.6). The CPU computes any column count without changing a bit,
since every W4A16 and exact ggml route is bit-exact. While the host computes a call's misses the
device runs the shared expert and warms the next layer's attention mix and projection chain into L2
(budget scaled to `7/8` of device L2 at one column and `3/4` wider — 112 / 96 MiB on Blackwell's
128 MiB L2; fallback 40 / 16 MiB).

### 6.4 Staging slots

Staging slots are sized in `plan_device` (`program/construct.cpp`) to
`max(32, top_k × min(max(lanes, width), 8))`: each slot costs as much VRAM as one max-stride
expert record. A call keeps the expert Op's fork route (staging beside resident experts, staged
misses landing in reserved frames) only while its jobs fit the slots; past them it stages in
serial passes and lands nothing. Serving (`--max-concurrency 4`, `--draft-tokens auto` → width 6)
allocates **48 staging slots** (0.63 GiB NVFP4; 0.59 GiB GGUF at layer 3's 13.0 MB stride); plain
four-lane decode or fixed K ≤ 3 takes 32 slots (0.42 GiB), and fixed K = 7 takes 64 slots
(0.85 GiB). The prefill ring, walk span and vision encode borrow frames through leases (MoE §4.5).

### 6.5 Decode round attribution

Nsight round attribution (`make t2-bench FAMILY=glm5_next PROFILE=1`, NVFP4, 2026-11-24):
one-row rounds are ≥ 98 % GPU-busy; the DFlash2 drafter's own kernels take ≤ 2 ms per round and
80-84 % of a verify round is target expert service. At plain one-row decode (`vram=42%`, 21.3 ms
round), time split into BF16 dense GEMVs 8.1 ms (at DRAM roofline), hit experts 4.3 ms, miss
staging 4.2 ms, CPU wait 2.7 ms, and 0.5 ms GPU idle. Current plain one-row decode rounds average
≈ 22.7 ms on NVFP4 (`vram=40%`, 44.0 tok/s) and ≈ 14.3 ms on GSQ-Q4 (`vram=59%`, 70.0 tok/s).

### 6.6 RAM tier, warm start and multi-pool landing

The RAM tier, its ranking and the host RAM ledger are MoE §4.6 and §4.10. At the serving split
the RAM tier holds every expert outside VRAM (7,258 NVFP4 records, ≈ 96 GiB; 4,998 GGUF records at
`vram=59%,ram=41%`, 63.4 GiB, 0 on SSD). The shared expert state file (`--expert-state`) warm-starts
the tiers from the saved ranking; without one, auto placement seeds `kSeedShare` (90 %) of frames in
layer-spread order (`pp4096` rose from 1,856 to 4,206 tok/s and `pp256` from 117 to 305 tok/s on
2026-11-27), and explicit placements walk the tier fill in windows so every VRAM frame fills even
when VRAM frames exceed the RAM tier's slot count (eliminating unintended SSD spill on GGUF
`vram=59%,ram=41%`). Decode landing frames are reserved independently per frame pool
(`ExpertResidency::before_round`), so multi-pool GGUF banks land misses into frames freed by a
prefill lease in the Q3_K pool even when the other pools are full (raising GGUF `vram=40%` T1
`4x1` from 45.3 to 85.0 tok/s and `1x1` from 27.9 to 34.2 tok/s on 2026-11-27).

## 7. Sparse MLA attention and the pooled indexer

No sm_120 kernels existed for either (FlashMLA's sparse kernels and DeepGEMM's indexer kernels are
SM90/SM100), so both are engine Ops.

### 7.1 The absorbed form

With no RoPE part, the latent is the whole key, and the reference attention is exactly an MQA over
the latents:

```text
q'_h     = W_uk,hᵀ q_h                       512 per head (W_uk,h: 256 × 512)
score_hj = q'_h · c_j / 16                   c_j: the cached 512-value latent of token j
u_h      = Σ_j softmax_j(score_hj) c_j       512 per head
o_h      = W_uv,h u_h                        256 per head
```

The reference materializes k_h and v_h in BF16; those are private intermediates, so the absorbed
form is a legal private arithmetic ([op development §6](op-development.md#6-qualification)),
qualified against an FP64 oracle of the reference formula.

### 7.2 Attention (`mla_sparse_attention`)

- **Decode and short prompts (< 64 columns):** per layer and sequence, Q' is 64 × 512 and the
  selected latents ≤ 2,051 × 512. Eight-warp (256-thread) `mma.sync` tiles (`kSplitMmaTokens = 16`)
  over 16-head groups run S = Q'Cᵀ (BF16 MMA, FP32 acc) and U = P C with online softmax between
  them, split over 32-token blocks and merged in fixed block order. A CTA gathers whole 4-token
  pools through the block table plus the tail tokens.
- **Prompt calls of 64 or more columns** take the tensor-core envelope (`attention_mma_kernel`, 16
  warps = 512 threads, `REG: 128`, `STACK: 0`, 99,872 B shared memory): one CTA per column with all
  64 heads sharing its 16-token tiles, SM-wave-aligned chunks (`carve_mma` rounds down to 752 = 4 ×
  188 columns), 1-warp-per-token `cp.async` overlap for INT8 latents, parity-interleaved decode into
  swizzled `k_s`, and `4 mt × 16 tokens × 4 K-quarters` Score MMAs (2× Q reuse) with FP32
  accumulation. One route serves both regimes (dense below 2,051 visible tokens and sparse above),
  in the absorbed form throughout. Against the FP64 oracle both routes pass the `2.8e-3` relative-L2
  / `5.0e-3` gross-relative criterion and strict bitwise column invariance. The prefill is
  bit-identical across chunks of 1,024, 4,096 and 8,192.
- **INT8-G64 latents** are staged as stored (codes and FP16 group scales) and decoded in the score
  and value folds: a lane's 16 dimensions lie in one group of 64, so the group scale multiplies the
  lane's partial dot once. For `kInt8 = true`, both `attention_split_kernel` and
  `attention_mma_kernel` run the Value phase with a single `mma_f16` (per-group `s_max`
  normalization, `w = p · scale / s_max`, rescaled into FP32 `acc`), halving Value MMAs and
  lowering `context = 16,384, T = 4,096` attention time from 11.87 ms to 7.74 ms per layer
  (`infernix_mla_sparse_bench --width 4096 --tensor-cores --int8 --attention-only`, 1.53×; BF16 KV
  11.79 → 8.69 ms, 1.36×, 2026-11-27); BF16 latents keep the BF16 high/low probability pair.

### 7.3 The indexer (`dsa_indexer`)

Every step follows the reference (§2.2) at its precision:

| Step | Precision | Stored |
|---|---|---|
| k_t = LayerNorm(W_k x_t), z_t = W_g x_t | FP32 LayerNorm, BF16 outputs | A per-lane ring of the 64 most recent positions' k and z (32 KiB per lane and layer): a pool reads its earlier tokens there and the call's own from its inputs; rollbacks of up to 60 positions stay exact |
| Pool key = Σ_i p_i ⊙ k when a pool completes (p_i cast to BF16) | BF16, as the reference computes it | BF16 pooled-key plane: 128 BF16 per pool = 64 B per token and layer |
| q_h = W_qb_idx c_q (BF16), w_h = W_w x · 32^−½ | BF16 linear outputs, FP32 weights | — |
| score_p = Σ_h w_h relu(q_h · key_p / √128) | FP32 accumulation over BF16 keys | — |
| Top-min(512, P) pools + tail | Exact radix select, lower pool id on ties | Pool ids for the attention |

Decode scans every complete pool (8 MB per layer and token at 128K context; 108.5 µs per layer at
1M context for 1 lane, 210.9 µs for 4 lanes on `infernix_mla_sparse_bench`, 2026-11-29). Wide
prompt calls (`width >= 8`) run a bit-exact 16-warp `indexer_score_wide_kernel` tiling 8 query
columns over 4 KV pages (64 pools) double-buffered with `cp.async.cg`, floor-wave sliced so
every tile shares L2 pooled keys without a tail wave (32K: 2.70 → 1.87 ms, 131K: 7.59 → 5.92 ms,
262K: 12.61 → 10.59 ms, 524K: 19.23 ms, 1M: 36.50 ms per layer at `width = 4,096`), and eager
prefill passes the chunk's actual `max_position` so short prompts never pay for a 512K–1M
`max_context`. Above 512K tokens, `exact_topk_select` spills its per-column bitmap into the
caller's workspace state so dynamic shared memory stays `<= 48 KiB` (2 CTAs/SM) at every context
length up to 1M and beyond. Pooled keys and selection never depend on `--kv-dtype`, so changing
the latent format never changes which tokens a query attends to.

### 7.4 KV formats

The latent is both key and value, so per-K/V split profiles do not apply. `--kv-dtype bf16` and
`int8` are built; the family refuses every other profile.

| `--kv-dtype` | Latent per token and layer | With the 64 B pooled key | 11 MLA layers: 128K / 262K tokens |
|---|---:|---:|---:|
| `bf16` | 1,024 B | 1,088 B | 1.6 / 3.2 GB |
| `int8` (INT8-G64, one FP16 scale per 64, the group codec of `kv_cache_append.h`) | 528 B | 592 B | 0.85 / 1.7 GB |

INT8-G64 cost (FP64 reference forward, `tools/glm5_next/reference.py --latent-codec`, 495 tokens):
mean KL 8.0e-3 from the FP64 oracle against 1.28e-2 for BF16 rounding alone, and BF16 with INT8
latents 1.30e-2; groups of 128, one scale per row and a Hadamard rotation measured within 0.001 of
it. Serving uses `int8`.

### 7.5 Long context

The device cache holds every served context: INT8 latents take 1.59 GiB per 262,144 tokens
(3.18 GiB per 524,288-token line; 6.36 GiB for a unified 1,048,576-token pool shared across
concurrent lanes via incremental KV reservation and pause/Replay). Up to 1,048,576 positions are
accepted from the device cache, with both `dsa_indexer` and `exact_topk_select` supporting 1M+.
The KV host tier is not built (§17.2).

## 8. Kimi Delta Attention

- **Mathematics:** the `kimi_delta_attention` Op (`src/ops/linear_attention/kimi_delta_attention/`,
  `include/infernix/ops/kimi_delta_attention.h`) is exactly this model's recurrence (§2.2), with
  the −5 lower bound and FP32 state, on recurrent and chunked routes qualified against an FP64
  oracle. The convolution is `causal_conv1d_silu_split` over the concatenated q|k|v channels.
- **Decode:** the recurrent route; a batch of lanes runs `kimi_delta_attention_batch_update`.
- **Prefill:** the chunked route.
- **Speculative verification:** a verify call runs every row's columns from its lane's state
  without writing it (`kimi_delta_attention_batch_verify`, the one-token arithmetic, so column j
  equals j + 1 decode steps bit for bit; `causal_conv1d_silu_from_states_split` for the
  convolution). The Program records, per KDA block and verify column, the convolution input and the
  recurrence's k, v, g and β (≈ 98 KB), and the commit folds each row's accepted prefix into its
  lane in place via the device-indexed `kimi_delta_attention_fold` and `causal_conv1d_commit_window`
  overloads, captured together with `drafter_->materialize` inside `context_graphs_[batch, W]` (one
  graph launch instead of 68 eager commit launches per round).
- **State per lane:** 136 MiB of recurrence plus 5 MB of convolution state; a BF16 state is
  rejected (§17.1).

## 9. Manifold-constrained hyper-connections

The `mhc` Op (`include/infernix/ops/mhc.h`) has three calls: `mhc_mix` (the mixer: norm, the 24
projections, gates, Sinkhorn, collapse), `mhc_update` (the residual update) and `mhc_update_mix`
(the update followed by the next block's mixer in one call, with the separate calls' bits). The
mixer stages double-buffered BF16 residuals and packed `fn` pairs, folds two columns at a time with
bit-exact dual-pair butterfly reductions, and sums chunk partials in strict ascending order
(`T = 4,096`: 652.9 → 368.6 µs per call, 1.77×, 1,421 GB/s, bit-exact, 2026-11-27), so a column's
bits depend only on that column.

Numerics:

- Mixing weights, Sinkhorn, pre, post and comb in FP32 (`fn` upcast from BF16); Sinkhorn is
  reproduced iteration for iteration, never iterated to convergence.
- Residual streams stay BF16. Flash-Next measured an FP32 residual as worse in perplexity
  (+0.030 nats; FN §17.7): the model expects the rounding it was trained with.
- The update computes `post_s · y + Σ_j comb[j][s] · R_j` in FP32 with post and comb in FP32 and
  rounds each output once. The reference forms it in BF16 (`bf16(post) · y + bf16(comb)ᵀ @ R`,
  §2.2); the engine's form is more precise, and the forward test bounds the whole model against the
  binary64 reference (§14.2).

## 10. Speculative decoding

### 10.1 The DFlash2 drafter

[incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (Apache-2.0,
accepted by the owner): `DFlash2DraftModel`, model type `qwen3`, 2.2 GiB BF16; 5 sliding-window
layers (window 2048), hidden 4096, intermediate 12288, 32 heads, 8 KV heads, head dimension 128,
rope theta 10000; `dflash_config`: block_size 8, conv_kernel_size 2, conv_group_size 16,
selector_rank 256, selector_top_k 16, mask_token_id 154856, target_layer_ids [5, 14, 24, 33, 42];
`fc.weight` [4096, 20480] (five 4096-wide target features); a candidate selector with predecessor
and successor codebooks [154880, 256].

It has the structure of Qwen3.8-Flash-Next's drafter ([dflash.md](dflash.md)), so the engine's
DFlash2 path serves it at hidden 4096 as a companion artifact (`glm5_3_flash_dflash2`, ≈ 1.26 GiB:
`q8_g32_fp16` projections with BF16 dynamic-conv kernel projections, selector, and norms). A target
layer's feature is the mean of the four mHC streams of its completed residual
(`ops::hyper_connection_stream_mean`), the Flash-Next convention; the measured acceptance (§10.3)
confirms it. The drafter stays resident in VRAM and never touches the expert tiers.

### 10.2 Draft policy

No trees. Both one-row and multi-row rounds (batch 2..4, capped by `kForkColumns = 8`; batch 5+
decode plainly) can draft under `--draft-tokens auto`, each gated by its own per-batch-size online
`RoundCostModel` (`batch_cost_[batch]`, `src/models/common/draft_length.h`):

- `--draft-tokens N` (1-7) verifies all N on one-row rounds, or with `--spec-min-p P` those before
  the first whose selector probability (the candidate selector's temperature-1 softmax at the
  drafted rank) is below P.
- `--draft-tokens auto` proposes up to 5 (`kDraftTokensAuto`) on one-row rounds and up to
  `min(kDraftTokensAuto, 8 / batch - 1)` on multi-row rounds (so `batch * (k + 1) <= 8`: batch 2
  verifies up to 3 shared drafts, batch 3–4 verify 1 shared draft, and batch 5+ decode plainly),
  choosing `k` that maximizes expected tokens / `T(k)` from the batch's `RoundCostModel`
  (`kDecay = 0.97`, separating plain `k = 0` EMA from `k >= 1` linear OLS with fixed verify/commit
  overhead bounded by `kMaxVerifyFx`, resetting on expert placement switches, RAM-tier rebuilds, and
  resident refills). Multi-row rounds fall back to plain decode automatically (`k = 0`) whenever
  measured per-batch verify cost exceeds the acceptance gain.

Greedy output equals plain decoding either way; a sampled row's verification is the same sparse
rejection sampling against the selector's laws on a prefix of its drafts.

Serving (`configs/GLM-5.3-Flash.toml`) drafts `auto` (§10.3; `--spec none` serves plain
decode).

### 10.3 Measurements

- **Per-batch online multi-row DFlash2 (`auto`):** on 2026-11-30 with the per-batch
  `RoundCostModel` (`infernix_glm5_next_engine_bench`, 6 lanes × 524K over 1M INT8 KV), multi-row
  speculation gained **+14% to +26%** aggregate decode on GSQ-Q4 (`vram=59%`, C=2..6) and **+1% to
  +15%** on NVFP4 (`vram=39%`, C=2..6) over plain multi-row decode, while falling back cleanly to
  plain decode whenever verify misses outweigh acceptance. Reclaiming unused multi-row DFlash2
  graph/staging allocations saved ~350 MiB of VRAM, bringing GSQ-Q4 `vram=59%,ram=41%` back under
  the 95 % cap (`92,512 MiB`). The drafter adds ~1.3 GiB of VRAM and ≤ 2 ms per round.
- **Why `--draft-tokens auto` replaced fixed lengths:** on fixed sweeps (`vram=42%`, 2026-11-24),
  fixed K = 4 and K = 5 lost to K = 3 because each verify column adds miss staging and CPU wait
  time even when draft confidence is low. With `auto` (0..5) and the online `RoundCostModel`
  (§10.2), one-request decode gains +28-30 % on NVFP4 (42.3 → 55.0 greedy / 54.1 T = 1.0) and
  +40-41 % on GSQ-Q4 (69.1 → 97.7 greedy / 96.4 T = 1.0; §1). Acceptance on essays sits around
  58-69 % across verified drafts (greedy chat continuations reach ≈ 5.3 of 7); the incoai drafter
  was trained on the official checkpoint, not the uncensored edit served here.

### 10.4 Fine-tuning the drafter on the served target

The incoai drafter was trained against the official checkpoint. `tools/drafter/` (`README.md`)
fine-tunes it on this engine's features of the served uncensored target: the target's own answers
through the public Engine (`infernix_glm5_next_drafter_generate`), each record's teacher-forced
tap features and final stream mean through the causal-scoring Program
(`infernix_glm5_next_drafter_capture`, `Program::enable_feature_capture`), then speculators'
`DFlash2DraftModel` objective warm-started from the incoai body. The capture is checked by the
target head's agreement with the next token on the target's own sampled answers (94-98 %), and an
untrained round trip reproduces the incoai tensors bit for bit.

A single-GPU overnight pilot (2026-11-26: 210 target answers / 298k tokens + 400 UltraChat
conversations / 458k tokens, weights 3 : 1, lr 3e-5) peaked in held-out teacher-forced accuracy at
step 400 (2.415 → 2.468 across positions 1-5) and then overfit (2.343 by step 3,993). At serving
decode it did not increase accepted tokens per round (2.85-2.87 vs incoai's 2.88), so serving
keeps the incoai drafter. Meaningful acceptance gains require tens of millions of on-policy tokens
(e.g. `github.com/Enntity/glm-flash-drafter` fine-tuned on ≈ 119M stored tokens and reported
115-122 % of incoai's speed on matching traffic, 87-95 % on public prompts; §17.2).

## 11. Prefill

The walk-span structure, the streamed expert ring, chunk sizing against the cache and the
no-promotions rule are the shared prefill design (MoE §7).

### 11.1 Walk spans

Consecutive streamed calls (at least 256 columns each) of one prompt form a span of up to 65,536
tokens (`kWalkMaxTokens = 65536`, matching `qwen4_exp`, dynamically bounded by `can_lend()` on
smaller GPUs; `program/prefill_walk.cpp`); chunk c's layer l runs what the chunk-major call c runs
there, so the bits equal the chunk-major prefill's (the Program test compares a 1,100-token prompt's
greedy tokens both ways). `--prefill-chunk` stays at `4096` (a 4096/8192/16384 sweep on 2026-11-30
confirmed that layer walks already amortize PCIe across chunks while 8192 costs ~85 VRAM experts for
a minor >=16K gain and slows 4K–8K prompts). The span's residual stream, mHC mix, post/comb weights, ids, positions
and per-chunk DFlash2 features live in a frame lease beside the ring; the Forward exposes
`begin_call`/`embed`/`step`/`finish`, which `run()` composes. Each `advance_prefill` enqueues about
one call's work of layers over every chunk (a beside-decode call's width while another lane
decodes) and synchronizes; other prefilling lanes wait, and other lanes' rounds land and promote
nothing while a span is active. Prefix taps due at an inner chunk end on the block grid are
captured in place (§12); only a due tap off the block grid ends the span.
`ProgramOptions::prefill_walk` turns walks off.

With the wide prefill expert routes (`WideA16::kA4Residual` on NVFP4, `WideA16::kGgmlBf16` on
GSQ-Q4), 16-warp `mla_sparse_attention`, double-buffered `mhc` and `MmaR128T128` Q8 dense
prefill (§1):

- **NVFP4 (`vram=40%,ram=60%`):** a single 4,096-token chunk (`pp4096`, 2.37k tok/s) is PCIe
  DMA-bound because every non-resident expert (~96 GiB) moves once for one chunk. Multi-chunk
  walks amortize each streamed expert copy across up to 8 chunks (32,768 tokens), reaching 5.75k
  tok/s at `pp16384` and 5.68k tok/s at `pp32768` (live 17.6K prompt beside three decodes: 5.68k).
  Under Nsight Systems (`pp16384`, 2026-11-28, 5.77k tok/s), the GPU is 99.6 % busy with 98.8 GB
  of PCIe H2D (`57.5 GB/s`) 100 % hidden behind compute (~281 TFLOPs BF16 dense, ~695 TFLOPs
  3-term FP4 MoE).
- **GSQ-Q4 (`vram=59%,ram=41%`):** smaller records and higher VRAM residency (~48 GiB streamed
  per pass) already keep `pp4096` near the compute envelope (4.48k tok/s), with `pp16384` /
  `pp32768` at 4.46k / 4.32k tok/s (live 17.6K: 4.40k). Under Nsight Systems (`pp16384`,
  2026-11-28, 4.29k tok/s), the GPU is 99.9 % busy with 48.8 GB of PCIe H2D (`57.4 GB/s`) 100 %
  hidden behind compute (~241 TFLOPs Q8 dense; `ggml-bf16-prefill` K-quant decode+MMA 54.8 % of
  wall).

Under a small RAM tier the walk loses its advantage over chunk-major: the stream's read slots are
an eighth of the tier's, so a layer's SSD-only experts beyond that share go to the fetch channel
once per chunk (`--expert-ram-mib 24576`: ≈ 74 s for a 7,741-token prompt, 2026-11-24). Both
serving splits leave zero SSD-only experts.

### 11.2 The streamed ring

A prefill chunk of at least 256 columns streams its non-resident experts by copy-engine DMA two
layers ahead of compute, the Flash-Next form (FN §13.3, MoE §7.1). The shared `offload::ExpertStream`
(`src/models/offload/expert_stream.{h,cpp}`, supporting per-layer record strides for GGUF banks,
one-pass tier-mode streaming, and gated copies) copies each MoE
layer's non-resident experts with a pinned host record, in ascending id, into half l % 2 of a ring
of frames the expert cache lends for the prompt; runs of adjacent records of one bank coalesce into
one copy, and a layer's copies enqueue as one `CopyBatch`. The MoE reads a streamed record like a
resident one (`MoeExpertSource::prefetched`). An expert beyond the ring's half, or without a host
copy, stages or fetches as before; within a walk span the tier's stream slots read SSD-only
experts too. `--prefill-expert-stream off` stages with the MoE's SM kernel as decode does (~31 %
slower on 10K-40K prompts on 2026-11-24 A/B checks, bits identical, and decode speed after the
prompt unchanged because the ring returns before decode).

### 11.3 Compute

| Part | Route |
|---|---|
| Dense GEMMs and head | BF16 tensor cores (the existing dense kernels), bit-identical to the decode route; shapes at H = 4,096 registered in `src/models/shapes.cpp` |
| Routed experts | `WideA16::kA4Residual` 3-term residual FP4 Tensor Core tiles on NVFP4 (all active non-CPU jobs at 64+ columns with in-place `h_rows` reuse, > 8-entry jobs at 9-63 columns); `WideA16::kGgmlBf16` BF16 tiles on GGUF (§3.3) |
| MLA, indexer | §7.2-§7.3 |
| KDA | chunked route |

The dense classes are BF16 already (the GGUF recipe binds its Q8_0 dense classes `A16Only`); wide
routed-expert prefill runs `WideA16::kA4Residual` (NVFP4) and `WideA16::kGgmlBf16` (GGUF)
unconditionally across all KV formats (§14).

### 11.4 Prefill beside decode

While another lane decodes, a prompt's calls are split to `--prefill-chunk-beside-decode` (default
1,024) and run between the decode rounds. Mixed rounds (a prefill call inside the decode round's
Forward) are not built (§17.2).

## 12. Prefix cache

The hybrid prefix cache binds via the shared contracts in
[Hybrid prefix cache §17–§18](hybrid-prefix-cache-spec.md#18-family-bindings); this section records
the family's specifics (`src/models/glm5_next/program/prefix/`):

- **KV blocks:** 64-token content-addressed blocks of MLA latents (BF16, or INT8-G64 with their
  scales) and their BF16 pooled keys. Pools start at the sequence start, so a block holds exactly 16
  complete pools and is self-contained.
- **State snapshots:** the KDA recurrence and convolutions, the indexer's raw key/gate rings
  (~141 MiB plain) plus the DFlash2 drafter's 40 MiB context ring (~181 MiB with DFlash2).
- **Taps on the chunk grid only.** The projection routes are chosen by call width, so a resume is
  exact only when its calls repeat the publishing run's call boundaries. Every tap lands on a
  multiple of the prefill chunk (which must be a multiple of 64): a tap splits nothing, and a resume
  from any tap replays the publishing run's call widths over the same restored state. The shared
  spec's finish endpoints are not published. An off-grid prompt-end capture holds the prefill
  transition's state with the target head's saved residual (`exact_only` `Endpoint`), so an exact
  repeat regenerates its first token with no prefill (exact under DFlash2: the drafter's ring is in
  the image, and its proposal reads only the ring), without superseding the chunk-grid tap the turn
  resumed from.
- **Centralized 3-tier cache (`src/models/common/prefix/tiered_cache.h`):** VRAM KV pages plus
  idle-lane GPU snapshot mirrors (zero extra VRAM; `EngineCore` binds non-`Boundary` hits in place,
  D2D-copies shared `Boundary` snapshots while keeping them hot, and steers unrelated queries to
  empty lanes) backed by pinned Host RAM (`--host-context-mib`) and/or a persistent Linux cuFile
  Disk tier (`--prefix-cache-disk DIR`, `--prefix-cache-disk-gib 64`). Passing
  `--host-context-mib auto` computes `lines * KV_bytes(max-context) + 4 * max-concurrency * snapshot_bytes`
  from the loaded model's exact KV slab and StateImage sizes (64 MiB step, no hardcoded GiB floor):
  1 full `max-context` line when all lanes fit in the KV pool, or 2–3 lines when
  `max-concurrency × max-context` exceeds `--kv-capacity` (`13.81 GiB` for 6 × 524K on a 1M INT8
  pool with DFlash2), clamped against half of spare Host RAM after RAM experts (failing fast if
  below one snapshot so smaller-RAM hosts do not spill experts to SSD; each GiB costs ≈ 78 RAM
  expert slots when RAM-constrained).
  `--host-context-mib 0` is allowed with `--prefix-cache-disk` (Disk-only write-through via VRAM
  staging). Save files (`--prefix-cache-file`), dedicated Device snapshot slots, packed Host state
  and tool-call holds are refused.
- **Prefix cost model:** uses GLM-calibrated per-chunk and per-token prefill estimates scaled by
  the live startup PCIe link probe (`measure_link()`) and non-resident expert bytes (updated on
  expert-placement switches), paired with the compiled RTX PRO 6000 transfer preset in
  `context_cost_defaults.cpp`.
- Mixed rounds are refused for a lane that publishes, for the call-grid reason.

Measured (`vram=42%,ram=58%`, chunk 1,024, `tests/models/glm5_next/test_prefix_real.cpp`): a
7,741-token prompt is one 8-call span with its seven inner taps captured in place, 5.4-6.4 s; a
prompt sharing its first 7,168 tokens resumes from the last tap in 2.2 s (573 computed); an exact
repeat computes nothing. The tokens equal the cold runs', with and without DFlash2. A hit avoids
both the prompt compute and a whole expert pass, so the cache is worth more here than on
Flash-Next.

## 13. Memory

### 13.1 VRAM

The sizing law, the spill guard and the monitor are the shared tier's (MoE §4.9). The token
embedding stays host-resident (pinned, one row read per token). `vram=100%` is refused: the bank
(159.4 GiB in frames) exceeds the card.

The serving splits' ledgers (§1, six lanes up to 524,288 tokens sharing a unified 1,048,576-token
INT8 KV pool with prefix cache, `--draft-tokens auto`, `--vision`, against the 92,993 MiB cap):

- **NVFP4 (`vram=39%,ram=61%`):** model 16.35 GiB (dense BF16, drafter, workspace after dead
  verify-graph reclamation), KV 6.36 GiB (unified 1M pool), expert cache 62.2 GiB (4,717 frames of
  13.5 MiB, plus staging slots); measured total GPU memory **91,492 MiB** (headroom 1,501 MiB;
  `vram=40%` reaches 93,156 MiB, +163 MiB over cap).
- **GSQ-Q4 (`vram=59%,ram=41%`):** model 10.18 GiB (dense Q8, drafter, workspace after dead
  verify-graph reclamation), KV 6.36 GiB (unified 1M pool), expert cache 69.3 GiB (7,098 frames
  across stride pools, +84 VRAM experts over prior `vram=58%`); measured total GPU memory
  **92,512 MiB** post-graph-capture (headroom 481 MiB under the 92,993 MiB cap).

KV pool size is fixed by `--kv-capacity` (default `max-concurrency × max-context`), and each extra
lane adds ≈ 185 MiB of state/rings plus graph reserve, so the VRAM share must be re-measured
whenever `--kv-capacity`, `--max-context`, or `--max-concurrency` changes. Each lane holds its KDA
state (141 MB).

### 13.2 Host RAM

The ledger's law and terms are the shared tier's (MoE §4.10). At the serving split the RAM tier
holds every expert outside VRAM (7,379 NVFP4 records ≈ 97.5 GiB; 5,082 GGUF records ≈ 64.7 GiB).
Beside it sit the pinned token embedding (1.18 GiB), the auto-sized prefix Host tier (13.81 GiB at
6 × 524K / 1M pool with DFlash2), the streamed vision tower (1.13 GB pinned) and the process; the rest of the
182 GiB stays with the OS, the page cache and other programs.

## 14. Numerics and qualification

`glm5_next` runs one production route across all KV formats, verified under the centralized
4-tier verification model ([model quality §6](model-quality.md#6-verification-and-correctness-model)):
Op FP64/exact oracles (T0), deterministic round replay and golden hashes (T1), in-process Engine
smoke and placement-switch bit-exactness (T2), and T3 serving checks. Narrow decode and
verification calls (`<= 8` columns, or `<= 8`-entry jobs up to 63 columns) run the exact
placement-invariant dp4a/CPU routes, so expert placement (VRAM, RAM, SSD) never alters output bits.
Wide prefill calls use two unconditional tensor-core routes:

- **`WideA16::kA4Residual` (NVFP4 artifact).** Wide expert calls encode BF16 activations into 3-term
  NVFP4 residuals and run native SM120 FP4 Tensor Core MMA tiles (`wide_expert.cuh` `ScheduleResidual`)
  at the 4096 × 2048 geometry with clamped SwiGLU (limit 10). Calls of 64 or more columns
  (`kA4ResidualAllJobsMinColumns`) route every active non-CPU job through it, skipping limb encoding
  and the narrow dp4a pass, and rewrite `h_rows` in place into `h_terms_plane` (`4096 B/row >=
  3456 B/row`, aliasing `x_token_terms` onto `h_rows`) for zero extra serving VRAM (`work peak
  1.16 GiB`); calls of 9-63 columns route jobs of more than 8 entries through it. Measured on
  2026-11-27 (mean KL excess -1.72e-4 against exact W4A16, top-1 excess -0.016 pts, PPL ratio
  0.99967, p99.9 ratio 0.992), lifting `pp16384` from 3.47k to 5.56k tok/s (+60.2 %; 5.75k /
  +65.6 % with the MLA and `mhc` prefill optimizations, §1) and `pp32768` from 3.40k to 5.41k
  tok/s (+59.1 %; 5.68k / +67.1 % with MLA and `mhc`, §1).
- **`WideA16::kGgmlBf16` (GGUF artifact, §3.3).** Calls of 64 or more columns run every active
  non-CPU expert job on BF16 tiles directly from BF16 x (skipping limb encoding and narrow dp4a),
  while calls of 9-63 columns route jobs of more than 8 entries to BF16 tiles. Measured on 2026-11-26
  (mean KL excess -1.4e-4, top-1 excess -0.06 pts, p99.9 ratio 0.98). One layer's expert call at
  4,096 tokens (288 experts, top-8, every record resident; `infernix_offloaded_moe_ggml_test
  --bench-glm 4096 bf16`, 2026-11-27) takes 9.51-12.59 ms (131.0-173.3 effective TOPS) against the
  exact tiles' 28.47-37.26 ms.

Under wide prefill routes a prompt's bits depend on its call widths (the chunk size, and the
1,024-token calls beside another lane's decode), while decode and verification remain bit-identical
across expert placements.

### 14.1 Op oracles

Each Op follows [op development](op-development.md#6-qualification): an independent naive
FP32/FP64 oracle, exact oracles for exact transforms, packed inputs decoded independently with
their stored scales, real model shapes.

| Op | Oracle and criteria |
|---|---|
| `offloaded_sparse_moe` W4A16 at (4096, 2048) | Bit-exact across GPU frame, GPU staging and CPU, n = 1..8 and the wide route, against an FP64 oracle that decodes the packed words with their stored scales; the record relayout round-trips the source tensors bit-exactly. `noaux_tc` routing exact against an FP64 sigmoid/bias/top-8 oracle on near-tie-free inputs, ties by lower id. Clamp boundaries |
| `mhc` | FP64 oracle of the reference formula including all 20 Sinkhorn rounds |
| `kimi_delta_attention` and its batch, verify and fold calls | FP64 oracle; the fold bit-exact against the committing form |
| `dsa_indexer` | FP64 pooling and scores; exact selection on near-tie-free fixtures; pool agreement on real activations |
| `mla_sparse_attention` | FP64 softmax attention over the latents of the selected set, absorbed and explicit forms, BF16 and INT8 latents |

### 14.2 Model-level checks

Per-block checks run on the model's own activations against an FP64 reference built from the
decoded real weights (`tools/glm5_next/block_check.py`); every block measured stays below 4.4e-3.
The offline reference forward (`tools/glm5_next/reference.py`, a qualification tool, not a product
route) runs the whole model teacher-forced, layer-major, streaming each layer's weights from the
disk once per pass.

The model amplifies BF16-sized differences: on the 15-token forward-test prompt the reference
rounded at BF16 boundaries and the binary64 one differ by up to 4.6e-2 in a block's residual and
0.22 in a position's logits, pick different routed sets at 26 % of the MoE positions, and differ in
argmax at two near-ties (MoE blocks 10 and 25 multiply an input difference by about ten). The real
forward test (`tests/models/glm5_next/test_forward_real.cpp`) therefore takes the binary64 run as
its oracle and the rounded run as the floor: within twice its deviation, the argmax one of the two
runs', routed sets equal about as often.

### 14.3 Engine and system tests

- T1 (`make t1 FAMILY=glm5_next`, [round-bench.md](round-bench.md)): rounds of 1x1, 2x1, 4x1 and
  1x4 at 1,024 tokens of context on the real artifact at the serving split, with logits and
  lane-state hashes in `bench/models/glm5_next/round_hashes.txt` and five replays per shape.
- T2 (`make t2 FAMILY=glm5_next`, `tests/models/glm5_next/test_smoke_real.cpp`): the Engine with
  the serving options; golden tokens reproduce across boots, with four in flight, after a tap resume
  and after a placement switch.
- Real tests (`tests/models/glm5_next/`): load, forward, program, engine, prefix, frontend,
  tokenizer, the vision tower, and vision through the Engine.
- A RAM-tier switch releases the old tier first when both do not fit (`ensure_tier`), and the fill
  reads the records again.

## 15. Frontend, vision and serving

### 15.1 Text

- **Tokenizer.** Byte-level BPE from `tokenizer.json`, with the GLM-4-family digit grouping
  (`\p{N}{1,3}`); other split patterns stay refused. Exact-oracle tests against Hugging Face
  `tokenizers`.
- **Template.** The GLM-5.3 Jinja template through the engine's template runtime: tools as a
  `<tools>` block; `reasoning_effort` low/high/max (default max) mapped from OpenAI
  `reasoning_effort` and the Anthropic thinking budget; `clear_thinking`.
- **Reasoning.** The generation prompt ends with the thinking opener, so every output starts in the
  thinking channel; requests that ask for no thinking get `reasoning_effort: low`, never an injected
  closing tag.
- **Tool calls.** The `glm` parser for the model's call form (string values raw, others JSON, typed
  by the tool's schema), its recovery modes and its constrained-decoding grammar; results render in
  the template's tool-response form in call order.
- **Serving.** `infernix-serve` serves the family with the expert-placement admin endpoint
  (MoE §4.8) and the prefix cache.

### 15.2 Vision

Behind `--vision`.

- **Processor** (`frontend/processor.cpp`). Glm5NextImageProcessor and Glm5NextVideoProcessor: the
  smart resize to whole 28-pixel merge blocks within `min_image_tokens` and `max_image_tokens`
  merged tokens (an image: 16 to 8,000; a whole video: 16 to 240,000, capped by
  `--vision-max-merged-tokens` and the prompt's vision budget), the content resized into that
  canvas without upscaling once the source alone holds the minimum, then zero padding right and
  bottom; torchvision's antialiased uint8 bicubic (ATen's int16 weights and their precision); the
  fused CLIP normalization in FP32 rounded to BF16; 14-pixel patches of 1,176 features in
  merge-block order, an image's frame duplicated. Video frames are sampled by GLM's rule
  (`sample_frames`: 2 fps, at most 2,048 frames, an odd count's last frame repeated), and each
  frame pair's tokens follow `<|begin_of_image|>` and precede `<|end_of_image|>` and the pair's
  time (`"%.1f seconds"`). An image's `<|image|>` repeats once per merged token; video frames use
  the same token id inside `<|begin_of_video|>` … `<|end_of_video|>`; token types are 1 for an
  image's tokens and 2 for a video's. Positions stay the token indices: GLM-5.3 has no multimodal
  rope. Media decoding is the shared decoder's.
- **Tower** (`execution/vision.cpp`): patch embedding, 24 blocks (RMSNorm, separate Q/K/V GEMMs
  with biases, per-head q/k RMSNorm, 2-D rope over (row, column) at head dimension 64, packed
  attention within one item, clamped SwiGLU MLP in 4,096-column tiles), the post norm, the 2 × 2
  downsample (its weight permuted at load to the merged column order) and the gated merger into the
  text width. One pass runs every item of a prompt layer-major; each image, and each frame pair of a
  video, is its own item, so an item's embeddings are the same alone or beside others.
- **Offload** (`--vision-offload auto|on|off`, auto on). Uses the shared vision weight stream over
  lent expert frames (MoE §4.5, `src/models/common/vision/`); only the blocks' joined gate/up biases
  (0.4 MB) stay resident in device memory.
- **Program** (`program/vision.cpp`). Binding plans the items whose tokens end past the reused
  prefix; when solo, the lane's first prefill call runs the whole pass into one token-ordered
  handoff (BF16 [hidden, tokens]) in lent expert frames (or an allocation when the residency lends
  none), and gives the pass's frames and weight staging back. When another lane is actively
  decoding, `vision_encode_step()` advances `VisionTowerPass` by `kVisionStagesBesideDecode = 4`
  stages per `advance_prefill()` call (yielding cleanly so decode rounds interleave between vision
  blocks, with mid-encode cancellation/release handled safely). Every call, chunk-major or in a
  walk span, scatters its columns of the handoff over the token embeddings before the stream
  expansion (`ForwardBatch::vision_embeddings`). The handoff returns after the prompt's last call.
  A resume inside an item encodes the item again and scatters only its remaining columns. Block
  keys carry each item's identity (content digest, grid, timing, placement), so the prefix cache
  shares a prefix only with the same media at the same place.
- **Qualification.** The processor equals the Hugging Face processor exactly on prompts, token
  types, grids and BF16 patches for PNG images (downscaled, upscaled, padded only, a 28 × 1,000
  strip, three images at once) and H.264 videos (8 to 30 fps, 1 to 7 s, an odd sampled count),
  through `tools/glm5_next/processor_reference.py` and the frontend real test. JPEG pixels differ by
  up to 3 levels in about 5 % of values, because FFmpeg's IDCT is not libjpeg's (the shared
  decoder's). The tower is qualified stage by stage against a binary64 reference
  (`tools/glm5_next/vision_reference.py`): it amplifies BF16 rounding chaotically in its middle
  blocks (two BF16 implementations land 7-25 % apart end to end), so each block and the merger,
  given the reference's own BF16 state, must stay within 1.25 × Transformers' BF16 error on the same
  input (measured 1.03-1.16 ×), and end to end within 2 × Transformers' error (0.10-0.23 against
  Transformers' 0.07-0.26). Through the Engine (`tests/models/glm5_next/test_vision_engine_real.cpp`):
  the examples' chart title, the image-and-video case `NIFER-9`, concurrent media requests equal
  alone, a resumed repeat and a resume inside an image equal their cold runs. The streamed pass
  gives the resident tower's bits, and an Engine with the tower in device memory gives the streamed
  Engine's tokens.
- **Cost.** Streamed (the default), the tower takes 1.13 GB of pinned RAM, and an encode lends
  370 MiB of staging (two layer slots and the 320 MiB merger) beside its handoff and pass. The pass
  over the four reference images took 411.0 ms streamed against 408.5 ms resident: the 1,075 MiB
  upload hides behind compute. Resident (`--vision-offload off`), the weights take 1.13 GB of VRAM,
  about 80 expert frames. An encode of 320-530 merged tokens took 96-149 ms on the GPU and 20 tokens
  22 ms (resident, after warm-up).

## 16. Configuration

The engine-wide expert-residency group (`--experts vram=…,ram=…[,ssd=…]` or counts,
`--expert-placement FILE`, `--expert-swap`, `--expert-ram-mib`, `--expert-state`; MoE §4.8) and the
sizing headrooms (`--vram-headroom-mib`, `--ram-headroom-mib`) are shared. This family's terms:

| Option | Default | Meaning |
|---|---|---|
| `--spec dflash2 --draft-model FILE --draft-tokens N|auto` | off | DFlash2, the only drafter; N in 1-7 or `auto` (calibrated 0-5, §10.2) |
| `--spec-min-p P` | 0 | Verify drafts only up to the first whose temperature-1 selector probability falls below P (§10.2) |
| `--kv-dtype bf16\|int8` | `bf16` | **Changes output**; every other profile is refused |
| `--max-context N` | the Engine's | Up to 1,048,576, from the device cache |
| `--kv-capacity N\|auto` | `auto` (`C × max-context`) | Explicit `N` sets a unified paged KV pool shared across lanes via incremental reservation and pause/Replay |
| `--prefill-chunk N`, `--prefill-chunk-beside-decode N` | 4,096, 1,024 | Chunking (§11) |
| `--prefill-expert-stream on\|off` | on | The streamed ring (§11.2) |
| `--host-context-mib N` | auto (1–3 lines, floor 2048 MiB) | The prefix Host tier (`0` allowed with `--prefix-cache-disk`) |
| `--prefix-cache-disk DIR`, `--prefix-cache-disk-gib N` | off, 64 | Persistent Linux cuFile SSD prefix tier |
| `--vision`, `--vision-offload auto\|on\|off`, `--vision-max-merged-tokens N` | off, auto (on) | Image and video prompts (§15.2) |
| `--route-trace FILE` | off | Write per-round expert routing trace for offline policy replay (`src/models/offload/route_trace.h`) |
| `--reasoning-effort low\|high\|max` | max | Template default; requests may override |

Refused at startup, each naming the reason: `--spec` other than `dflash2`, n-gram drafting
(`--ngram-draft-tokens`, `--ngram-archive-mib`, `--ngram-volume`), draft trees,
`--expert-tail-skip`, and for the
prefix cache save files (`--prefix-cache-file`), dedicated Device snapshot slots, packed Host state
and tool-call holds.

Converter: `--model DIR --recipe glm5_3_flash_nvfp4_orcarouter` (default NVFP4),
`glm5_3_flash_nvfp4_orcarouter_q8dense` (opt-in Q8-dense, §17.2), `--gguf PATH --recipe
glm5_3_flash_gcsa_gguf` (GGUF K-quant, §3.3); the DFlash2 companion with `--components dflash2
--source dflash2=PATH --recipe glm5_3_flash_dflash2`.

## 17. Rejected and not built

Each entry names the option and the reason or measurement that decided it. The rejections that
decided the shared machinery are in
[MoE offload design §10](moe-offload-design.md#10-rejected-and-not-built).

### 17.1 Rejected

| Option | Reason |
|---|---|
| Requantizing the artifact's weights at import | Changes the weights for no speed gain; a lighter format is a recipe decision, not an import transform |
| Any SSD cache, spill or swap file; memory-mapped experts | The artifact already holds the exact bytes (MoE §10.1); a mapped file's unbuffered reads measured a quarter of the unmapped rate on Flash-Next (FN §12.3) |
| Zero-copy SM reads of host experts | 10-14 GB/s against 24-27.6 staged (Flash-Next, MoE §5.2) |
| Expert deferral, dynamic top-k, low-bit miss copies, expert skipping in the default configuration | They change the model; top-k 6 was rejected on quality by ox-boost (§18). The family refuses `--expert-tail-skip`; an opt-in approximate mode is not built (§17.2) |
| Unconditional per-token promotions | Promoting every decode token without cost margins saturated PCIe and lost ≈ 25 % speed (30.7-31.7 vs 41.2-41.3 tok/s); replaced by LFRU-Blend cost-marginal landing + capped adaptive H2D admissions (§6.2, MoE §4.3-§4.4) |
| Drafting every round, or a fixed K ≥ 4 | Every-round drafting is slower than plain at two and four requests; fixed K = 4-5 are slower than K = 3 at one request (§10.3); `--draft-tokens auto` reaches K = 4-5 only when calibrated draft probabilities and `RoundCostModel` justify it (§10.2) |
| MTP drafting with the checkpoint's MTP layer | Public GLM-5.3-Flash MTP runs measured slower over PCIe-transferred misses because consecutive tokens share ≈ 1 of 8 experts per layer (§18). The layer stays in the artifact, not loaded |
| A BF16 KDA state | Saves ≈ 0.1 ms of a 14-24 ms decode round for a numerical change |
| Folding W_uk into W_qb or W_uv into W_o offline | Changes the stored weights and reads more bytes per token (50 M and 134 M parameters against 33 M and 75 M) |
| The staged wide prefill pass, and an expert-group pipelining design | Overlapped wide staging measured nondeterministic in Flash-Next (FN §13.4); the streamed ring (§11.2) replaced both |
| An SSD share in the serving split | Slower at serving settings when host RAM holds 100 % of non-VRAM experts (§6.1) |
| Multi-column (`kCols = 2, 4`) coalesced GGUF narrow `gate_up_kernel_ggml` | Regressed `1x4` and `4x1` decode by ≈ 1.1-1.2 ms due to SM occupancy drop (`4` vs `5-6` CTAs/SM) when 85-90 % of active jobs have `count == 1` |

### 17.2 Not built

Options that are not implemented or not yet adopted, distinguishing engineering deferrals from
open research/compute choices:

| Option | State and reason |
|---|---|
| **Q8-dense NVFP4 recipe** | Built (`glm5_3_flash_nvfp4_orcarouter_q8dense`, model 15.44 → 9.17 GiB, fitting `vram=44%`) and not served: even with embeddings, `lm_head`, routers, KDA control projections, `key_up`/`value_up` and the indexer kept in BF16, quantizing KDA q/k/v/o, MLA query/latent/output, dense MLPs and shared experts measured mean KL 0.0058, p99 0.066, top-1 97.3 % (PPL 3.1515 vs 3.1489; §1), above the 0.002 KL gate. Leaving KDA q/k/v/o in BF16 gives back 61 % of the dense bytes (4.68B of 7.66B params), leaving too little VRAM gain |
| **Custom RCO-GSQ / mixed K-quant from BF16 or `orcarouter` FP8** | **Open:** the shipped GGUF artifact (§3.3) uses GCSA's abliteration (no matched full-precision reference) and drops layers 39-44 to Q2_K. Quantizing from `zai-org/GLM-5.3-Flash-BF16` (598.5 GiB, after clean BF16 abliteration) or `orcarouter/GLM-5.3-Flash-Uncensored-FP8` at ~3.7-4.0 bpw (avoiding Q2_K) would yield a verified KL measurement and an allocation sized for 96 GB VRAM |
| **Large-scale DFlash2 drafter fine-tuning** | **Open:** the overnight 298k-token pilot overfit after step 400 (§10.4); fine-tuning on 20-100M on-policy tokens from `orcarouter` FP8 or the served artifact remains untried (`tools/drafter/README.md`) |
| **EXL3 3.05 bpw builds** (MikeRoz's and turboderp's) | Deferred on engineering cost: requires ≈ 7k lines of new trellis codec, E3A16 canonical arithmetic, GPU/CPU kernels and converter plumbing, whereas NVFP4 and GGUF K-quants reuse existing engine formats. External testing measured EXL3 3.05 bpw (122.3 GB) at mean KL 0.047 vs BF16 (§18); remains an option if codec cost is justified |
| **Further VRAM/RAM cache policies** (router-score / near-miss credit from ranks 9-16, hot-layer reservations, static hot set + adaptive remainder) | LFRU-Blend with cost-marginal landing, cold pre-demotion, adaptive H2D cap and steady landing frontier is shipped (§6.2, MoE §4.3). `--route-trace` IS supported (§16), so `tools/expert_cache_replay/replay.py` can evaluate further policies on recorded `glm5_next` traces |
| **Prefill read-ahead / prestage / CPU assist for single-chunk prompts** | Single-chunk NVFP4 `pp4096` (2.37k tok/s) is PCIe DMA-bound while 16K-32K walks (5.68-5.75k tok/s) amortize each expert copy across chunks (§11.1). Deeper prestage, last-layer tail pruning for non-final tokens, or CPU assist on least-routed experts could still lift 256-4,096-token prompts |
| **Mixed rounds** (prefill call inside decode round's Forward) | At current prefill speeds (4.4-5.7k tok/s), a 1,024-token beside-decode step takes ≈ 180-230 ms and a decode round ≈ 15-24 ms; unbuilt because mixed calls change call widths and break chunk-grid prefix-cache tap exactness (§12) |
| **A teacher-forced KL gate on frozen texts** (≥ 2,500 positions in the GLM template, including a block past 8K; mean KL ≤ 0.002, p99 ≤ 0.05, top-1 ≥ 99 %) | Defined but not run; current qualification is §14 and the quick-corpus KL check |
| **An opt-in approximate expert mode** (per-layer keep map or routing-weight skip threshold) | Not built: alters model output and would require opt-in flags and KL gates (external engines report +23-30 % decode at KL 0.018-0.022, §18) |
| **Multi-drive striped expert volumes, SSD lookahead, draft-informed SSD prefetch** | Designed for multi-NVMe machines with SSD-tiered experts; the production machine has one drive and serves 0 % on SSD |
| **KV host tier; `fp8`/`nvfp4`/rotated latents; FP8 indexer scan** | Device INT8 KV (6.36 GiB for a unified 1M-token pool across 6 × 524K lanes via incremental KV + pause/Replay, §13.1) and the 1M-capable BF16 wide indexer (§7.3) cover native context without extra precision loss; deferred unless smaller-card workloads need tighter KV compression |
| **Fused vision Q/K/V GEMMs; D64 2-D rope** | Not built; current streamed vision pass hides upload behind compute (411 ms for four images, §15.2) and steps incrementally beside active decode |
| **Per-kernel ncu budgets; RTX 5090 (32 GB, Windows) measurements** | Shared smaller-card tier supports RTX 5090, but this family has only been measured on RTX PRO 6000 Linux |

### 17.3 Out of scope

- n-gram drafting: the artifact carries no n-gram table, and copy proposals from a request's own
  history are left out (the frontend builds no n-gram sources).
- Multi-GPU, AMD GPUs, GPUs other than `sm_120a`.
- Any change to the routed experts' weights in the default configuration.

## 18. External evidence

Third-party GLM-5.3-Flash measurements (read 2026-10-10 to 10-12, not reproduced here) that
informed architectural trade-offs; shared offload evidence is in MoE §2 and §4-§8.

| Source | Key findings | Relevance to this family |
|---|---|---|
| **Project Maya** (`mw00/project-maya`, single GPU) | VRAM hit rate much flatter than Flash-Next (44-65 % at 10.8 %, 74-82 % at 31 %); aged/decayed LFU beat LRU by ≈ 10 pts (Belady 87 %); MTP lost on single GPU (consecutive tokens share ≈ 1 of 8 experts); 1 CPU thread per physical core + dynamic work claiming beat HT/static; mapped files slowed Windows direct I/O; INT8 latents lossless; `TRUNK_KEEP` skipping gave +23 % at KL 0.018 | Informed LFRU-Blend + dynamic CPU workers (MoE §4.3, §5.3), INT8 latents (§7.4), no MTP (§17.1), unmapped `O_DIRECT` reads; opt-in skipping remains unbuilt (§17.2) |
| **FreeToken / ox-boost** (RTX PRO 6000) | Router-score soft cache with near-miss credit beat LRU (38.1 → 33.7 misses/tok); hot resident layers +29 %; next-layer prefetch +8 % at P = 4, slower at P = 6-8; FP8 dense +28 %; MTP verify −13 % | Motivates testing near-miss credit via `--route-trace` replay (§17.2) and selective 8-bit dense (§17.2); naive next-layer router prefetch measured slower in this engine (MoE §10.3) |
| **strata-glm** (RTX 5090, 128 GB RAM) | Blanket int8-per-32 dense raised KL (0.0105 vs 0.0066 BF16 at 2.6K context); INT8 latents +0.002 KL; static hot set + LRU helped; skipping SSD experts < 3 % weight +30 % at KL 0.022; NVFP4 code entropy 3.97/4 bits (incompressible) | Consistent with blanket Q8-dense KL (§17.2) and INT8 latent choice (§7.4) |
| **ExLlamaV3 offload fork** (`adrienbrault`, 2× RTX 5090, EXL3 2.05 bpw) | 64.8 tok/s C1, 74-98 total C2-C4; CPU worker saturated host DDR5 (~61/63 GB/s) | Confirms host DRAM bandwidth bound for CPU expert execution |
| **Quant quality survey** (`alesha-pro` vs BF16; cards against own refs) | `alesha-pro` vs BF16: EXL3 3.05 bpw (122.3 GB) KL 0.047 / top-1 93.1 %, Maya-M IQ2_S/IQ3_XXS (116 GB) KL 0.093 / 90.7 %, EXL3 2.05 bpw (85 GB) KL 0.121. Cards (separate refs): `orcarouter` NVFP4 (191 GiB) KL 0.073 vs FP8 / 91.7 %; `pfeifferj` GSQ-RCO 3.5-bit (137 GB) KL 0.071 vs Q8_0 / MMLU-Pro −1.40 pp; REAP pruning KL ≥ 0.45 | Explains why pruning is rejected, why NVFP4 and 3.5-bit GSQ-RCO sit near parity in KL while differing in VRAM fit, and why EXL3 3.05 bpw stays a deferred codec option (§17.2) |

Why GLM-5.3-Flash misses more than Flash-Next at an equal VRAM fraction: 8 of 288 active experts
(2.8 % vs 10 of 512) combined with auxiliary-free router load balancing produces flatter expert
popularity (Flash-Next LFRU misses 1.4 % at 48.8 % VRAM vs ~10-24 % here).

`zai-org/GLM-5.3-Flash-BF16` (598.5 GiB) is the upstream BF16 release and
`zai-org/GLM-5.3-Flash` (305.8 GiB) is Z.ai's block-FP8 release;
`orcarouter/GLM-5.3-Flash-Uncensored-FP8` is the refusal-ablated block-FP8 checkpoint from which
`orcarouter/GLM-5.3-Flash-Uncensored-NVFP4` was quantized, and `RedHatAI/GLM-5.3-Flash-NVFP4`
(base model, same layout) imports through the same recipe.

## 19. Sources

- Model: [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (config,
  76,108-tensor index, template); Transformers `src/transformers/models/glm5_next/modeling_glm5_next.py`
  and `configuration_glm5_next.py`; GLM-5 report arXiv 2602.15763.
- Default artifact: [orcarouter/GLM-5.3-Flash-Uncensored-NVFP4](https://huggingface.co/orcarouter/GLM-5.3-Flash-Uncensored-NVFP4);
  [RedHatAI/GLM-5.3-Flash-NVFP4](https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4) (same layout);
  [orcarouter/GLM-5.3-Flash-Uncensored-FP8](https://huggingface.co/orcarouter/GLM-5.3-Flash-Uncensored-FP8)
  (the quantization source).
- GGUF K-quant artifact (§3.3): [GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF)
  (using the allocation of [pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF](https://huggingface.co/pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF);
  methods: GSQ arXiv 2604.18556, RCO arXiv 2605.00649).
- EXL3 builds: [MikeRoz/GLM-5.3-Flash-Uncensored-3.05bpw-h6-exl3](https://huggingface.co/MikeRoz/GLM-5.3-Flash-Uncensored-3.05bpw-h6-exl3)
  and [turboderp/GLM-5.3-Flash-exl3](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3).
- Drafter: [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2);
  SGLang PR sgl-project/sglang#36708 (the GLM DFlash2 feature capture).
- FreeToken: arXiv 2608.16157; `github.com/FlashML-org/FreeToken`; ports
  `github.com/anoane/02-glm53-flash-nvfp4-freetoken` and `github.com/Cerynitius/freetoken-ox-boost`.
- strata-glm: `github.com/sergqwer/strata-glm` (`README.md`, `docs/glm-port-plan.md`).
- Other engines: `github.com/adrienbrault/glm5.3-flash-2x-rtx5090`, KTransformers (SOSP'25),
  llama.cpp discussion #27149, `github.com/deepseek-ai/FlashMLA`, `github.com/deepseek-ai/DeepGEMM`.
- Papers: Kimi Linear arXiv 2510.26692; mHC arXiv 2512.24880; SP-MoE arXiv 2510.10302; MoE-SpeQ
  arXiv 2511.14102; Zhang, MoE expert caching arXiv 2608.07911.
- Project Maya: `github.com/mw00/project-maya` (`README.md`, `CHANGELOG.md`, `docs/SETTINGS.md`,
  `docs/GLM-KDA-GRAPHS.md`, `bench/results/PROGRESS.md`, `bench/results/2026-10-05-glm-single-gpu/`,
  `bench/results/2026-10-06-glm-spec/`).
- ninferpro: the [MoE offload design](moe-offload-design.md); the
  [Flash-Next design](qwen3_8-flash-next-design.md) and [guide](../qwen3_8-flash-next.md) (cited as
  FN §x).
