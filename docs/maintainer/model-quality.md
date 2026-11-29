# Model-Level Numerical Quality

Op qualification ([Op development](op-development.md#6-qualification)) proves each kernel against a
naive FP32/FP64 oracle. This reference covers the step after it: whether a whole model, run
through the public Engine, still produces the same output distribution, how to measure that
without being misled by noise, and the results recorded so far. It applies to every change that
alters arithmetic at model scale: kernels, fusions, routes, quantization and chunking.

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
weights run with 16-bit activations at the 4-bit sites (KL about 0.020): each run scatters around the 16-bit answer,
and the chunk size only picks the scatter. So:

- A perplexity difference under about 1 % between two NVFP4 builds or settings is noise unless it
  holds at several chunk sizes. Compare means over at least five or six chunk sizes, paired by
  chunk size, and report the spread.
- Prefer KL divergence to a fixed reference over perplexity: it measures the distance from the
  intended distribution, not whether noise happened to favour the corpus.
- The best reference for a given weight set is the same artifact with 16-bit activations
  (`EngineOptions::a16_activations`), scored in one pass with BF16 KV.
- Exact outputs (for example BF16 KV prefill, where no engine kernel differs from NInfer) must
  still match exactly; noise tolerance applies only to paths whose arithmetic changed.

## 2. Tools

| Tool | Measures |
|---|---|
| `infernix-perplexity --prefill-chunk N` | perplexity at a chosen prefill pass size ([guide](../perplexity.md)) |
| `infernix-perplexity --a16-activations --save-top-tokens FILE` | the 16-bit-activation reference distribution |
| `infernix-perplexity --kl-reference FILE` | KL divergence and top-1 agreement against a saved reference |
| `infernix_decode_quality_forced` | the decode route's log-probability of forced corpus tokens, paired position by position between builds ([benchmarks](../../bench/README.md#decode-quality)) |
| `infernix_decode_quality_gen` / `infernix_decode_quality_judge` | end-to-end greedy decode through the production speculative path, judged token by token against the 16-bit reference (Qwen3.8-Flash-Next: every expert bank W4A16) ([benchmarks](../../bench/README.md#decode-quality)) |
| `tools/quality/fast_path_gate.py` | the acceptance decisions of section 6 from the tools above |

Perplexity scoring runs prefill only; decode kernels, speculative verification and n-gram drafting
need the decode tools. The generator uses only Engine API that NInfer also has, so the
same source builds in an NInfer checkout for a like-for-like comparison.

## 3. Recorded results

Measured on 2026-10-05 on an RTX 5090 (CUDA 13.4, Windows), Infernix against NInfer (a pre-fork
study; nothing current runs those builds), official Qwen3.8-27B NVFP4 artifact unless stated. The
reference in these runs lifted only the 4-bit (MLP) sites to 16-bit activations; `a16_activations`
lifts the 8-bit sites too, so it is a stricter reference. The KL figures in sections 1, 3.1 and
7.1 are against the narrower one; the decode comparison (3.3) was repeated with
`a16_activations`.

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

`a16_activations` also lifts the 8-bit sites, so it is at least as slow as the last row.

### 3.2 Infernix against NInfer, prefill

Perplexity at six chunk sizes (512, 1024, 2048, 3584, 7168 and one 14,336-token pass), paired by
chunk size: BF16 KV identical at all six (2.33446 both); INT8 KV −0.12 % (Infernix lower at 5 of
6; t = −1.4, not significant); NVFP4 KV +0.02 % (spread 0.54 %, worst +0.89 % at 1024).
Infernix's INT8 and NVFP4 prompt-attention kernels are as accurate as NInfer's within this
resolution.

### 3.3 Infernix against NInfer, decode

32 corpus segments of 1,536 tokens, 384 greedy tokens each (12,288 tokens per build), DFlash2 with
7 drafts and the proposal head, INT8 KV, judged on each build's own prefixes by both the study's
reference (4-bit sites at 16 bits) and `a16_activations`. NInfer, Infernix and Infernix with
n-gram drafting (15 drafts, min match 12) agree with the reference at 0.9729-0.9764 with regret
0.0071-0.0087; the differences are a few tenths of a percent and change order between the two
references, so they are within noise. Builds share their first 54-68 generated tokens on average
before rounding noise makes them diverge; Infernix with and without n-gram drafting shares 267 of
384.

## 4. Qwen3.8-Flash-Next: NVFP4 artifact against the Unsloth UD-Q4_K_XL GGUF

This compares Infernix's Flash-Next artifact, which imports NVIDIA's NVFP4 checkpoint
(`nvidia/Qwen3.8-Flash-Next-NVFP4`) bit-exactly
([design §6.2](qwen3_8-flash-next-design.md#62-recipes)),
with `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-Q4_K_XL`. That GGUF is the file the Strata engine runs
on this machine. The quality figures were measured. The speed figures are **estimates, not
measurements**: no UD-Q4_K_XL support exists in Infernix.

### 4.1 Measured quality

Teacher-forced on identical token ids
([design §17.7](qwen3_8-flash-next-design.md#177-precision-boundaries-and-measured-quality)),
recorded 2026-10-07. Infernix ran recipe B (`e3be72cde`) with INT8 KV; Strata 0.1.40 ran UD-Q4_K_XL
with INT8 KV. The texts were 2,557 positions of code, a document and a chat transcript, all ≤ 1,024
tokens.

| | Perplexity (Infernix / Strata) | ΔNLL (Infernix − Strata) | Top-1 agreement | KL(Strata ‖ Infernix) mean / p99 |
|---|---:|---:|---:|---:|
| Code | 1.9050 / 1.8994 | +0.003 ± 0.013 | 95.7 % | 0.023 / 0.30 |
| Document | 9.7812 / 9.7209 | +0.006 ± 0.014 | 86.4 % | 0.052 / 0.59 |
| Chat | 3.4774 / 3.8520 | **−0.102 ± 0.023** | 90.7 % | 0.106 / 1.64 |
| All | 4.6635 / 4.8435 | **−0.038 ± 0.011** | | |

Infernix ties Strata on code and the document and is better on chat. Recipe B (8-bit dense) cost
+0.008 ± 0.010 nats against recipe A on an earlier checkpoint with the same BF16 dense weights;
recipe A was not converted from NVIDIA's checkpoint.

**This compares engines as well as weights.** Several of Strata's numerical choices differ from
Infernix's:
- It rounds 195 of the file's Q8_0 tensors to BF16 when it packs them: every hyper-connection
  up/down matrix, `output_hc_*` and the PLE value projection (`--compat-bf16`).
- It keeps an FP32 residual stream. In Infernix that measured +0.030 ± 0.009 nats worse.
- It quantizes expert activations to Q8_1.

How much of the chat gap comes from the weights alone has not been measured.

### 4.2 What the file contains

These facts come from the GGUF headers (4 shards, 111.3 GB).

| Tensor class | GGUF format | Infernix recipe B |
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
| Infernix recipe B + n-gram volume | 4.50 | 10.34 | 8.19 (4 KiB block padding) | 5.73 | 4.73 |
| Unsloth UD-Q4_K_XL | 5.10 | 8.90 | 4.50 | 5.03 | 5.25 |

## 5. Repeating the measurements

```bat
rem 16-bit reference, one pass per window
infernix-perplexity model.ninfer --text corpus.txt --context 14336 --stride 7168 --kv-dtype bf16 ^
  --prefill-chunk 14336 --a16-activations --save-top-tokens ref.top
rem a build or setting under test, at several chunk sizes
infernix-perplexity model.ninfer --text corpus.txt --context 14336 --stride 7168 --kv-dtype int8 ^
  --prefill-chunk 4096 --kl-reference ref.top
```

INT8, NVFP4, FP8 and K8V4 KV round the chunk down to whole 896-token prompt-attention waves, so
use a window that is a multiple of 896 (14,336 is 16 waves) to keep the one-pass reference one
pass. The decode-quality commands are in [the benchmark guide](../../bench/README.md#decode-quality).

## 6. Numerical acceptance policy and fast paths

This section is the policy for every change that alters model output. It fixes when a numerically
different route may ship, what it is measured against, how much it may cost, and how to test that.
`tools/quality/fast_path_gate.py` implements the decisions; its constants are the ones below.

### 6.1 The exact route and the fast paths

- **The exact route** is what runs with `--disable-fast-paths` (`EngineOptions::fast_paths`
  false). For a fixed artifact, Engine options (including the prefill chunk and the seed) and
  request, its output is bit-identical from run to run and **from release to release**. Where the
  artifact's formats support it (`LoadSummary::request_invariance_capable`: every decode
  projection registers a column-invariant route, today NVFP4 and FP8 dense text decoders with an
  FP8 or Q8 head, and every Qwen3.8-Flash-Next artifact) it is also **request-invariant**:
  concurrency, the other requests, lane
  assignment, prefix-cache
  contents and resource pressure do not change a request's output. Elsewhere its output also
  depends on the batch composition. Prompt and decode need not agree with each other, except in a
  **construction-exact** configuration (6.8, `FastPathSelection::construction_exact`), where every
  kernel the exact route runs takes its column-invariant route: a position's bits there do not
  depend on how the prompt and output were split into prefill calls, decode steps and
  verifications, so prefix-cache resumes at any position, coalescing and decode-state endpoints
  give the cold run's output without `free-cache-resume`. The schedule paths selected beside that
  route (`adaptive-speculation`, `free-cache-resume`, `preemption`) couple only timing there:
  their resumes, replays and mixed rounds keep the bits, so
  `FastPathSelection::request_invariant` stays set with them. An option
  whose effect depends on load (lossy Host-tier prefix state, whose use depends on eviction) is
  refused with `--disable-fast-paths` at startup, never silently overridden. A
  change that alters any exact-route output bit is a *numerics change*. It is allowed only to fix
  a defect or to improve precision, and only when the gates of 6.5, with the previous exact route
  in the default role and the new one in the fast role, show the new route's estimated excess is
  at most zero and its bound within budget (6.8 records each one). When the change also alters
  the reference route's arithmetic (a kernel the 16-bit reference runs too), each build's reference
  favours its own route, so the FP64 Op oracle decides which route is more precise, and the gate
  above runs against that route's reference. A precision fix whose Op error against the oracle is
  lower therefore runs the gate against the new route's reference, and the corpus NLL, which no
  reference enters, must not rise. Speed alone never justifies an exact-route numerics change: a faster route whose
  arithmetic differs is a fast path. The exact route is the quality
  reference's route, and every gate's default run is the exact route on the fast run's kernel set
  (6.2). Prompt attention there runs P×V in FP16 for every
  KV format; the 8-bit P×V forms of NVFP4, K8V4 and VQ2 KV are the prompt-pv8 fast path. The
  fast INT8 and NVFP4 prompt kernels, measured when adopted, remain part of the exact route.
- **The fast paths** (`infernix::FastPath`) are routes whose arithmetic differs from the exact
  route's. By default (no `--disable-fast-paths`) the Engine runs every fast path qualified for the
  loaded **configuration**, the kernels the artifact runs and its KV format. On Qwen3.5 that is the
  attention geometry, the activation class (the narrowest activation precision any text-decoder
  linear permits: 4, 8 or 16 bits), the KV format and whether the text MLP gate/up is groupwise Q4
  (the format q4-w4a8 runs on); on Qwen3.8-Flash-Next it is the dense kernel family of the GDN
  q/k/v/z projection (Q8, BF16, row FP8, NVFP4 or GGUF, every GGUF block format being one family),
  whether the routed experts take 4-bit activations, and the KV format. A configuration names
  kernels, never a checkpoint, so every artifact that runs the same kernels shares its paths. A path runs only
  in the configurations the registry (6.7) lists, so each configuration gets the fast paths that
  meet its own budget and no others; startup logs the selection (`fast paths | ...`) and
  `LoadSummary::fast_paths` reports it. A fast path stays deterministic for a fixed configuration
  and keeps every invariant the exact route guarantees: exact token constraints, sampling and
  speculative acceptance; Replay recovery and prefix-cache equivalence; masked-prefix and
  live-length invariance of attention; and whatever invariance an Op contract states. The
  request-coupling paths (6.7) give up request invariance, and only that. Only
  approximate arithmetic changes: reduction order, split schedules, private precision. A fast path
  never changes an exact codec, a stored representation, or the artifact.

A fast path is qualified for a configuration only when all three hold there:

1. **Op qualification.** Its kernels pass their suite's named criterion against the independent
   oracle over the full conformance domain ([Op development](op-development.md#6-qualification)).
   A fast path that changes an Op's arithmetic profile gets its own named criterion with a
   numerical derivation, under the same rules as any other route.
2. **Model-level acceptance, jointly.** The gates of 6.5 pass with the exact route in the default
   role and, in the fast role, the paths already qualified for the configuration **together with**
   the candidate, so paths that each fit the budget cannot add up past it. The prefill criteria
   apply when any selected path changes a prefill kernel, the decode criteria when one changes a
   decode, verification or drafting kernel; both when unsure.
3. **A resolved speedup** at the scope it claims, measured as any performance change
   ([Op development](op-development.md#7-performance-evidence), `bench/README.md`): alternating
   rounds, the gain ahead in every round. A fast path with no measured gain is removed.

Qualification evidence comes from a real artifact of the configuration; the quality tools'
`--fast-path NAME` options run a candidate before it is listed. The configurations, the kernels'
reach and the evidence are in [6.7](#67-fast-path-registry).

**Approval follows the kernels a path changes** (since 2026-10-18). A configuration is the set of
kernels an artifact runs, never a checkpoint: another training instance, derivative or conversion
that runs the same kernels on the same formats inherits every qualification without a gate (the
Swift and Uncensored NVFP4 Dense8 conversions take Dense8's). What a new configuration needs depends
on what the path changes:

1. **A kernel path** (one that changes a kernel's arithmetic: `q8-sliced-k`, `expert-a4-residual`,
   `prompt-pv8`, ...) passes its Op criterion against the oracle and one model-level gate (6.5) on
   one artifact that runs the kernel, jointly with the paths already qualified there. Its KV
   formats follow the rules below: every format when it changes attention or KV arithmetic, else
   the prefill gate on every format and decode on INT8 and on the lowest-floor format.
2. **A request-coupling path** (`adaptive-speculation`, `free-cache-resume`, `preemption`) adds no
   arithmetic of its own: it reshapes calls (where prefill splits and resumes, how many columns a
   verify round has, whether a token's state was computed by decode or by prefill). Its
   model-level gates on one reference artifact per KV format decide the shared kernels it reshapes
   (GDN, attention, KV). A configuration with other dense or expert kernels takes those verdicts
   when (a) each of its kernels passes its Op criterion, (b) the real-artifact equivalence tests
   pass on it with the candidate (`infernix_qwen4_exp_prefix_cache_real_test`,
   `infernix_qwen4_exp_preemption_real_test`; minutes), and (c) one decode gate on INT8 KV, the
   joint arm of 6.7 at 256 segments, bounds what its own decode and prefill kernels add where the
   path mixes their results. Its other KV formats take the reference artifact's per-format verdicts.
3. **A model-level gate is re-run only when a kernel's arithmetic changes**, or a path reaches a
   kernel no gate has covered; a new artifact of a covered configuration never needs one.
4. **Every registration needs a resolved speedup** (criterion 3 above), including one made by
   composition or by a coupling path's verdict: timed against the exact route on an artifact of
   the configuration (alternating runs, the gain ahead in every round), or taken from a similar
   configuration's timing when all of these hold:
   - (a) every kernel the path changes runs at the same shapes in both (the same matrix and
     attention dimensions and call widths), so a kernel faster at a shape is faster there too;
   - (b) the path adds no cost the two would pay differently (workspace taken from the expert
     cache or KV pool, more CUDA graphs, host work);
   - (c) the source configuration's gain is clear of its run-to-run spread with room to spare (a
     marginal gain shrinks where the rest of the model is slower, so it is timed again);
   - (d) for a request-coupling path, the gain has the same mechanism (prefill not repeated, MTP
     kept at two rows, requests admitted under a short pool).

   Each 6.7 entry names the configuration whose timing it takes. A kernel's gain at other shapes
   does not carry: `gdn-f16-accumulate` gained 0.24 % on the 27B and nothing on Flash-Next.

A path that changes no logit (`sampled-mtp-drafts`: drafts from the head's top tokens, verified by
rejection sampling) is decided by its distribution test once; it is registered on every
configuration whose drafter it runs on.

**Every KV format is gated** (since 2026-10-15): a path is registered only for formats it passed a
gate on, never for INT8 alone by inference. The minimum per format is the reduced protocol (prefill
on the quick corpus at two chunk sizes; decode over 256 segments, the references and exact runs
shared across candidates). A path that changes attention or KV arithmetic (`prompt-pv8`,
`decode-split64`, `batch-split-attention`, adaptive speculation's verify kernels,
`free-cache-resume`, Replay over quantized KV) runs every gate on every format.

**Paths that leave attention and the KV cache alone** (activation precision, linear-layer tiles,
GDN, the MLP) run the prefill gate on every format and the decode gate on INT8 and on the passing
format with the lowest floor, where the format's own noise hides the least of the path's excess.
The budgets are the same on every format, so a format whose joint prefill gate passed and whose
floor is higher takes the decode verdict of those two. The excess of one path is not the same on
every format, though: noise the format already carries absorbs part of it (two-term
`expert-a4-residual` showed KL 6.8e-3 against recipe C's exact route on BF16 KV, floor 0, and
7.8e-4 on INT8 KV), which is why its decode is measured where the floor is lowest.

**A failed gate** (owner, 2026-10-20) does not end a path in that configuration; what follows depends
on how it failed:
- A *near pass*: every failing bounded criterion's point estimate is within its budget (only the
  sample's uncertainty fails it), and every failing point criterion (the p99.9 KL ratio, the decode
  KL and NLL caps, a prompt bucket) is within 10 % of its cap. A decode gate of the reduced protocol
  that near-passes goes straight to the 1,024-segment run of the same path, whose verdict replaces
  the 256-segment one; no slower, more precise variant is tried before it decides.
- A *clear fail*, or a 1,024-segment run that fails: the next more precise variant of the path that
  keeps most of its speed (more residual terms, a narrower width range, the fast arithmetic only where
  its gain is measured, a more precise reduction) is implemented, gated with the same protocol and
  timed.

The 1,024-segment run computes only segments 256-1,023. Segments lie back to back from the corpus
start and cycle through the prompt lengths, so the first 256 segments of the 1,024 set are the 256
set: `infernix_decode_quality_forced --first-segment 256 --segments 768` computes the rest, with every
offset and prompt length as in the whole set, for the reference and both runs, and `fast_path_gate.py
concat-forced` joins each with its 256-segment file (it refuses parts whose headers differ or that
leave a gap), and the joined files are gated as one run. That is the run a fresh 1,024 set would
make: the reference is computed per segment in one pass, the exact route is request-invariant, and a
concurrent run's groups stay aligned because 256 is a multiple of every concurrency. Before the join
is relied on, the tool computing the extension's reference must reproduce segments 254-255 of the
256-segment reference bit for bit (a two-segment run from `--first-segment 254`); if it does not
(another build of the reference route), the reference and both runs compute the 1,024 set in one
piece. A run whose tool predates `--first-segment` also computes the 1,024 set in one piece, against
the joined reference.

**Flash-Next's forced-preemption arm judges `preemption` by its increment** (since 2026-10-16): the
default role is a fast run with the configuration's qualified paths alone, the fast role the same
run with `preemption` added, under the same conditions and budgets. Its workload (256 contiguous
segments of 8,200-token prompts, 6.7) cannot resolve a joint excess over the exact route: about 16
segments sit on near-ties that any arithmetic change moves by up to 0.25 TV, so the NLL point
estimate's standard error (about 1.6e-2) exceeds its 1.0e-2 cap. Two exact routes that differ only
in KV format (INT8 against BF16) fail it on NLL (1.19e-2), and the dense kernel paths qualified on
BF16 by their own protocol fail it alone (KL 1.31e-2, p99.9 ratio 1.76), while `preemption` on top
of them passes with room (TV bound 1.9e-4, p99.9 ratio 0.93). The corpus holds at most about 480
such segments, so a longer arm would mostly sample other text. The qualified paths keep their own
joint gates; this arm decides only what preemption adds.

### 6.2 What is measured

- **The reference** for an artifact is the same artifact with 16-bit activations in every linear
  (`--a16-activations`), BF16 KV, each window or sequence in one pass. It holds the weights fixed,
  so it measures what the route's arithmetic costs, not what the weight format costs.
- **The default role runs the fast run's kernel set.** Where the exact route runs
  column-invariant kernels (Qwen3.8-Flash-Next's construction-exact configurations,
  `LoadSummary::column_invariant_kernels`, which every run records), the reference is the exact
  route itself with BF16 KV: those kernels repeat its roundings at every position, and a
  width-routed fast route does not, so an excess over them would also count distance from those
  roundings. Where the fast run is width-routed, the default run there is the exact route on the
  width-routed kernels (`EngineOptions::width_routed_kernels`, the same arithmetic otherwise), and
  the excess measures only what the fast paths' arithmetic adds. Measured on recipe C with FP8 KV
  (2026-11-02, 1,024 forced decode segments): a run that changes only the kernel set (the ByWidth
  kernels, through `hc-sliced-k` alone) was 6.0e-4 TV further from the reference than the
  column-invariant exact route (z 4.5) and 2.2e-4 nearer to a reference on the ByWidth kernels
  (z -1.7). Free-running decode showed the same coupling more strongly: the column-invariant
  decode computes what a prefill-width call computes, so the prefill-pass judge shares its decode
  roundings, and the kernel set alone (`hc-sliced-k` beside `qsa-prepare-fused` and `preemption`)
  failed free-running regret against that exact route (8.8e-4, bound 1.66e-3 of 1.5e-3; 512
  segments) while it passed teacher-forced decode (TV bound 4.3e-4).
- **The kernel-switch control.** A width-routed kernel that loses precision would hide in a
  width-routed default role, which runs it too, and the column-invariant exact route never runs
  it. Wherever the default role is width-routed, the gate therefore also decides the switch
  itself, under the same budgets: the exact route on the column-invariant kernels against the
  exact route on the width-routed ones, in prefill and teacher-forced decode, scored against the
  reference and against a second reference on the width-routed kernels, each unit (6.4) averaged
  over both, so neither kernel set's shared roundings count. The average is conservative: the
  second reference runs prefill-width kernels, so it shares the width-routed decode's roundings
  less closely than the first shares the column-invariant decode's. Free-running decode has no
  such control, since both prefill-pass references share the column-invariant decode's roundings
  (the width-routed prefill tiles mostly are the invariant ones). The control's runs are all
  exact-route runs, which the cache shares (6.5), so it costs runs only when a kernel changes.
- **Cost, not difference.** Every route scatters around the reference, and two chunk sizes differ
  from each other by more than either differs from it (section 1 has the numbers). The direct
  divergence between two routes is mostly noise both carry. A fast path is therefore charged only
  for its **excess**: how much further from the reference it is than the exact route, in KL
  divergence and in top-1 disagreement.
- **The noise floor** of an artifact and KV format is the exact route's own divergence from the
  reference, averaged over the tested chunk sizes. It is the computation noise the configuration
  already carries: **activation quantization** (4-bit activations raise it most), **KV-cache
  quantization** (the reference keeps BF16 KV, so INT8, FP8 or NVFP4 KV each raise it) and
  rounding. A fast path's errors are computation errors of the same kind, so where activations or
  KV are already rounded coarsely at every layer, part of a slightly different kernel rounding is
  lost in that noise, and its measured excess is smaller there. The floor is reported, not used:
  since 2026-10-16 the budgets are the same for every configuration (6.3). Until then they were 10 %
  of the floor, which admitted nothing where the floor is 0 and judged one kernel differently per
  KV format.
- **Weight quantization is not part of the floor.** The reference keeps the artifact's own
  weights, so weight error is in neither route. It is a fixed change to the function the model
  computes, not noise in the computation: a model with 4-bit weights but 16-bit activations
  computes precisely, and nothing in it masks a kernel's extra rounding.
- **Prefill** is measured by `infernix-perplexity` (teacher-forced, every position of every window)
  at four chunk sizes, 896, 1,792, 3,584 and 7,168 tokens, with 14,336-token windows and a
  7,168-token stride over the full `ninfer-ppl-1m-v1` corpus (1.04 M scored tokens, 144 windows on
  Qwen3.8-27B). Three measures are paired window by window: KL divergence from the reference over
  its 64 most probable tokens plus one bucket for the rest (a lower bound that must resolve at least
  90 % of the reference's probability; 32 tokens resolve 95 % on Qwen3.8-27B), top-1 disagreement
  with the reference, and the corpus tokens' NLL (perplexity). NLL catches what truncated KL can
  miss, probability moved within the unsaved tail; in expectation it measures the same excess, but
  about ten times more noisily (6.4), so it is a gross cap rather than a bounded criterion.
- **Decode** is measured teacher-forced through the production decode route by
  `infernix_decode_quality_forced`: each of 1,024 segments prefills a corpus prompt (cycling through
  512, 2,048 and 8,192 tokens) and forces the next 64 corpus tokens one constrained step each
  (`TokenConstraint`). The segments lie back to back in the decode corpus `infernix-decode-v1`
  (`eval/corpora/decode-4m`: PG-19, WikiText-103 validation, Chinese Wikipedia and SGLang source,
  none of it in the prefill corpus), so no two share text. Every position has the same context in
  both routes, so the measures pair position by position (65,536 per route). The reference at
  those positions is the same 16-bit-activation, BF16-KV route, scored in one pass (`--reference`), and each forced step also
  reports the log-probabilities of the reference's 64 most probable tokens and its own largest one
  (`TokenConstraint::observe`). Decode therefore has the prefill measures (KL from the reference
  over its top 64 plus one bucket, top-1 disagreement, the forced tokens' NLL) and total variation
  over the same coarsening, which carries its distribution criterion (6.3). Its floor is the exact
  route's own decode divergence from the reference, measured in the same run; decode at one row uses
  16-bit activations where prefill uses the artifact's, so the decode floor can be lower.
  Free-running greedy decoding, judged on each route's own prefixes
  ([decode-quality pair](../../bench/README.md#decode-quality)), is an optional supplementary check:
  routes diverge after a few dozen tokens, which makes it far less sensitive. Its default role
  follows the fast run's kernel set like the others' (the bullet above).

### 6.3 Criteria

| Criterion | Statistic | Budget |
|---|---|---|
| Prefill mean KL excess | one-sided 95 % upper bound of the paired per-window excess KL(ref ‖ fast) − KL(ref ‖ default) | 1.5e-3 nats |
| Prefill top-1 disagreement excess | the same bound for disagreement with the reference's top token | 0.5 points |
| Prefill corpus NLL excess | the paired mean excess NLL of the corpus tokens (log of the perplexity ratio), a point estimate; its bound is reported | 3e-3 (twice the KL budget; +0.3 % perplexity) |
| Prefill tail | 99.9th-percentile KL, mean over chunk sizes, fast / default | at most 1.25, or a fast p99.9 KL of at most 0.05 |
| Prefill context buckets | each context-length bucket with at least 20,000 positions: excess mean KL | 3e-3 |
| Decode mean TV excess | one-sided 95 % upper bound of the paired per-segment excess total variation from the reference at the teacher-forced positions | 4e-3 |
| Decode top-1 disagreement excess | the same bound for disagreement with the reference's top token | 0.5 points |
| Decode KL and NLL excess | the paired mean excess KL and NLL of the forced positions, point estimates; their bounds are reported | each 1e-2 (their standard error is 2-4e-3 even over 1,024 segments) |
| Decode tail | 99.9th-percentile KL over the forced positions, fast / default | at most 1.25, or a fast p99.9 KL of at most 0.05 |
| Decode prompt lengths | each prompt length's excess mean total variation | 8e-3 (twice the TV budget) |
| Free-running decode (optional) | the same bound for the rate of generated tokens that are not the reference's top token, and for mean regret | 0.5 points; 1.5e-3 nats per token |

Each budget covers the excess of every fast path a configuration selects together (the gate is
joint, 6.1), and is the same for every artifact, activation class and KV format.

The bounded criteria carry the decision; the tail, bucket and prompt-length caps are point
estimates, like an Op criterion's gross pointwise cap, so damage confined to rare positions or long
contexts cannot hide in a mean. Decode has the prefill criteria at the forced positions, with its
own floor, except that total variation, not KL, carries the bounded distribution criterion. KL is
unbounded per position: the few positions whose most probable token flips under any rounding
change contribute several nats each, and they set its standard error so that no feasible decode
sample resolves a KL budget (6.4). Total variation counts each such position at most once and
still measures how much probability a fast path moves, the quantity recent work recommends for
estimating changed decisions (6.6); KL stays as a gross cap. Prefill keeps KL as its bounded
criterion: with about 250 times as many positions it resolves its budget. The decode gate first
bounded the forced tokens' NLL (until 2026-10-13), then their KL (2026-10-13); neither could resolve
a change that also alters the cached context (6.4, 6.7).

**Where the budgets come from** (adopted 2026-10-16). KL 1.5e-3 is about what llama.cpp's q8_0
costs against FP16 on Llama 3 8B (1.36e-3; 3.7e-4 on Llama 2 7B), a quarter of q6_K's (5.5e-3),
below the 2e-3 to 4e-3 that Helcig et al. call distribution-lossless, under the 4e-3 and 5.8e-3
Strata adopted for its non-exact defaults, and about a fifth of Fireworks' 7e-3 for a whole
high-quality quantized deployment (6.6); here it bounds all of a configuration's speed-ups together.
Top-1 0.5 points is a quarter of what q8_0 changes (2.3 % of tokens on Llama 3 8B). Decode total
variation 4e-3 is the KL budget at the decode excess ratio measured on recipe C (TV about 2.3 times
KL), rounded up. The prefill point caps are twice the bounded budgets. The decode KL and NLL caps
are 1e-2: their estimates' standard error is 2-4e-3 even over 1,024 segments (knife-edge
positions), and a gross cap must sit well above its own noise; at twice the KL budget, 3e-3, they
failed 27B K8V4 and VQ2 request-coupling arms whose total variation and top-1 bounds were at 0.25-0.28
of their budgets, so they were set to 1e-2 the same day, near the earlier caps (25 % of those decode
floors, 8-10e-3). As a gross cap, 1e-2 is about llama.cpp's q5_K_M cost against FP16 (1.08e-2 on
Llama 3 8B); decode's decision stays with the bounded TV and top-1 budgets, and no engine surveyed
in 6.6 bounds decode distribution change more tightly (SGLang's CI allows 0.05-0.08 absolute
log-probability error on top-5 tokens; vLLM and llama.cpp set no distribution bound). The tail passes at a fast p99.9 KL of
0.05 (a route at the KL budget: p99.9 / mean measured 48 in prefill and 21 in decode on recipe C),
so a configuration whose default tail is 0 (its exact route the reference itself) can pass.

The budgets replaced, on 2026-10-16, budgets of 10 % of each configuration's floor clamped to KL
1e-3 to 3e-3 (a day earlier 1e-4 to 3e-3), top-1 0.5 points (earlier 0.05 to 0.5), and decode TV
4e-3 to 5e-3 (earlier 1e-4 to 5e-3), with the point caps at 25 % of the floor. Every registered path
was re-scored from its saved runs (6.7); the change and its effect are listed there.

### 6.4 Statistical method

Scoring windows are independent (each starts from empty state) and so are decode segments; they are
the units. For each unit the gate sums both routes over the chunk sizes, then forms the
ratio estimator (total excess over total positions) and its cluster-robust standard error. A
criterion passes when the one-sided 95 % upper bound, estimate + 1.645 standard errors, is within
budget, with at least 30 units. In the kernel-switch control (6.2), which scores against two
references, each unit's totals are averaged over them before the estimator. This is a non-inferiority test: the fast path carries the burden of
proof, and noise widens the bound, never the budget. A fast path whose effect cannot be resolved
needs more units (a longer corpus or more segments), not a looser criterion. A fast path that leaves
a phase bit-identical passes that phase with a zero bound, and the gate reports it as identical.

**Validation on real runs** (2026-10-13, official Qwen3.8-27B NVFP4 artifact, the prefill
protocol of 6.2 at 896 and 3,584 tokens against INT8 KV's exact route, decided with
`compare-prefill`; budgets: KL 1.55e-3, top-1 0.43 points, corpus NLL cap 3.87e-3):

| Candidate | KL excess (95 % bound) | Top-1 excess, points (bound) | Corpus NLL excess | Decision |
|---|---|---|---|---|
| A/A: the exact route at 1,792 and 7,168 tokens (reordering only) | 2.6e-5 (3.1e-4) | 0.004 (0.037) | 1.7e-3 | pass |
| The same pairs reversed | −2.6e-5 (2.6e-4) | −0.004 (0.030) | −1.7e-3 | pass |
| FP8 KV | 7.5e-5 (6.3e-4) | 0.046 (0.086) | 2.2e-3 | pass |
| INT8 KV with 8-bit P×V | 4.7e-5 (3.7e-4) | 0.020 (0.051) | 1.8e-3 | pass |
| Control: NVFP4 KV posing as a fast path over INT8 KV (a known loss) | **2.31e-3 (2.82e-3)** | 0.379 (0.417) | 2.7e-3 | **fail** |

- **The A/A comparisons pass** with KL and top-1 bounds about a fifth of their budgets, so a pure
  reordering does not fail spuriously, and the gate resolves an effect of about 3e-4.
- **The NVFP4-KV control fails**, so a real loss of 15 % of the floor is caught. Controls test the gate, not a KV format: a user's KV format is in both routes and sets the floor (6.2), so NVFP4 KV is gated against its own exact route and only a fast path's extra error counts.
- **FP8 KV and 8-bit P×V really are cheap** on this 4-bit-activation artifact: their costs are
  0.5 % and 0.3 % of the floor, with bounds well inside the budget. They would be acceptable fast
  paths here, but not necessarily on an artifact with a lower floor.
- **Corpus NLL is a gross cap, not a bounded criterion.** The A/A moved it by 1.7e-3 (perplexity
  +0.17 %), with a bound of 3.7e-3, larger than the KL budget. A perturbation of the logits changes
  the observed token's NLL at first order but the excess KL from the reference only at second
  order, so the same quantity measured on corpus tokens is about ten times noisier.

**Decode validation** (2026-10-13, same artifact, INT8 KV, plain decode, 64 forced tokens per
segment against the reference's top 64, decided with `evaluate-decode` and `compare-decode`). The
current protocol: 1,024 segments of the decode corpus (6.2), with these floors:

- total variation 0.0243;
- KL 0.0341 (512-token prompts 0.0055, 2,048 0.0119, 8,192 0.0852);
- top-1 disagreement 2.27 %;
- reference top mass 0.956.

Budgets: TV 2.43e-3, top-1 0.227 points, KL and NLL caps 8.5e-3.

| Candidate | TV excess (95 % bound) | Top-1 excess, points (bound) | KL excess (bound) | Decision |
|---|---|---|---|---|
| A/A: the exact route at concurrency 2 (batched 16-bit decode: rounding only) | 5.5e-5 (1.45e-4) | −0.012 (0.039) | 1.9e-4 (1.57e-3) | pass |
| `decode-split64` with `prompt-pv8` | −1.8e-4 (3.01e-4) | −0.090 (0.017) | −4.6e-4 (3.27e-3) | pass |
| Control: NVFP4 KV posing as a fast path over INT8 KV (a known loss) | **5.21e-3** (5.68e-3) | **0.49** (0.61) | 2.4e-3 (6.65e-3) | **fail** (also the 512-token bucket) |

- **The variance sits in a few chaotic long-context segments.** Five 8,192-token segments of the
  Chinese Wikipedia and SGLang parts of the corpus carry about 90 % of the KL variance of every
  comparison, the A/A's included. In them, the whole segment moves by up to 1.8 nats per position
  between runs: the most probable token flips under any rounding change. The decode floor's
  99.9th-percentile KL is 10.8 nats (prefill 0.9).
- **More text alone did not help KL.** The four times larger sample did not narrow the KL
  standard errors: 2.27e-3 against 2.62e-3 for the pair, 8.4e-4 against 8.0e-4 for the A/A. Its
  long-context text is more chaotic than the prefill corpus's (twice the KL floor).
- **Total variation fixes the resolution without dropping data.** It is bounded by 1 per position,
  so a flipped position counts at most once; the mean stays a mean over every segment. Trimming
  segments is too blunt: it discards the segments where a fast path's damage could sit, and
  trimmed KL passed the control on these runs. Jensen-Shannon is bounded too, but it is dominated
  by the same flips.
- **A change confined to decode kernels** was already resolved by KL (`decode-split64` alone,
  under the earlier KL criterion: bound 6 % of the budget).

### 6.5 Testing compliance

`tools/quality/fast_path_gate.py` (Python 3.11, standard library only) runs the measurements,
reuses any run already present in its directory, and prints each criterion with its estimate, bound,
budget and result. Exit status 0 is a pass, 1 a failed criterion, 2 an unusable measurement. A run
directory's `gate.json` records the artifact and run settings it serves; another artifact or
workload needs a fresh `--out`, and another candidate set reuses the references and exact-route
runs once the runs that depend on the candidates are removed: the fast runs, and the default role
and control, which follow the fast run's kernel set (the gate names them). Every pair it decides must come from one
artifact, and a `preemption` candidate's decode run must have preempted.

References and exact-route runs depend only on the artifact, the corpus content and the settings
that shape them, never on the candidates: prefill context, stride, `--quick` and the n-gram volume,
and for a run its KV format, chunk size and route; decode segments, prompt lengths and the n-gram
volume, and for a run its mode, KV format, arm and route; a scored run also on its reference's
content. The gate shares them between run directories through `--cache DIR` (default
`profiles/quality/cache`, `none` disables it). The key holds the artifact's resolved path, size
and modification time, a SHA-256 of the corpus text (a manifest with its streams), and those
settings; a directory takes an existing entry by hard link (a copy across volumes), stores what it
computes, and prints which it did. The key cannot see the build, so before any reuse, of an entry
or of files already in the directory, the gate reruns a sample of the route and requires it bit
for bit: each stream's first window in prefill (`infernix-perplexity --max-windows 1`, one stream
per domain from a manifest), the first two segments of each prompt length in teacher-forced
decode, and the first four continuations of a generation. An entry that differs is recomputed and
replaced; files in the directory that differ are refused. A sample covers every chunk size and
prompt length its run uses but not every position, so after a change the sample may miss,
`--recompute` (with a fresh `--out`) recomputes every entry a directory uses. Only single-lane
decode runs are cached: the rounds of several lanes depend on their timing. Sharing changes no
measurement: every run directory observes the runs it would have computed. On recipe C with FP8 KV
(2026-11-03, the full protocol with 512 free-running segments) a first gate took 3 h 18 min and a
later one, whose exact-route runs all came from the cache, 60 min with the same verdicts bit for
bit.

```bat
rem Prefill: reference, then default and fast-path runs at four chunk sizes per KV format
py -3.11 -m tools.quality.fast_path_gate prefill model.ninfer ^
  --corpus eval/corpora/perplexity-1m/manifest.json --kv int8 bf16 --out profiles/quality/prefill
rem Decode: the reference at the forced positions, then default and fast-path teacher-forced decoding
rem (the decode corpus and 1,024 segments by default)
py -3.11 -m tools.quality.fast_path_gate decode model.ninfer --kv int8 --mode plain ^
  --out profiles/quality/decode-plain
rem Default route unchanged between two builds (perplexity runs, forced runs or generations)
py -3.11 -m tools.quality.fast_path_gate identical old-run new-run
```

The default run uses the exact route (`--disable-fast-paths`) on the fast run's kernel set (6.2,
with the kernel-switch control where that is the width-routed set); the fast run uses every path
already qualified for the configuration, plus each `--fast-path NAME` candidate, so a candidate is
always measured together with the paths it will run beside. Without a candidate the gate re-checks
the configuration's current selection. `--mode` selects the decode route a fast path touches:
`plain` (no speculation, single-column kernels), `dflash2` (DFlash2 with 7 drafts and the optimized
proposal head), `ngram` (DFlash2 with n-gram drafting), `mtp` (4 drafts) or `mtp-ngram` (MTP with n-gram copies, for models without DFlash2); `--free-running` adds the greedy
generations and the judge. The request-coupling paths act only between requests, so the decode
gate runs both routes under the same Engine conditions: `--concurrency N` (requests per round),
`--kv-tokens N` (a short KV pool, so the fast run preempts) and `--prefix-reuse --warm-tokens N`
(each segment resumes from a warm request's cache entry). A schedule path that widens prefill
steps is qualified with prefill `--fast-chunk N`: every fast run prefills at that width against
the default run at each `--chunk` (a separate `--out`).
`evaluate-prefill DIR`, `evaluate-decode DEFAULT.json FAST.json --reference REFERENCE.json` and
`evaluate-free-running judge.json` decide existing runs. `compare-prefill --base RUN... --candidate
RUN...` decides any two sets of runs scored against one reference, paired in order, and
`compare-decode --base A.json --candidate B.json --reference REFERENCE.json` two teacher-forced runs
that observed one reference (with `--second BASE CANDIDATE REFERENCE`, also the two that observed
the width-routed reference, averaged per segment): a numerics change to the exact route (6.1), or
a control. On
Qwen3.8-27B on an RTX 5090 the prefill gate takes 27 minutes per KV format (eight runs) after a
13-minute reference recorded once per artifact, and the decode gate 18 minutes per run after a
22-minute reference (60 minutes for a first gate; a later candidate reuses the reference and,
while the exact route is unchanged, its run).

The exact route needs no budget: `identical` compares two builds' perplexity runs window by window
(NLL, KL and top-1 agreement exactly), their teacher-forced decode runs position by position, or
their generations token by token. Run it at the production chunk size and KV format for any change
that could touch default arithmetic.

**Coverage.** Both Engine models score teacher-forced and have the 16-bit-activation reference.
Qwen3.8-Flash-Next's reference runs every dense linear A16 and every routed expert bank W4A16 (the
placement-invariant W4A16 arithmetic of its design §17.3), so its floor includes what the W4A4
experts' 4-bit activations cost; pass `--ngram-volume` to the gate when the volume is not
`<artifact>.ngram`. Its Engine scoring is checked against the Forward's own teacher-forced logits
(`infernix_qwen4_exp_score_real_test`): on 3,000 tokens the perplexity matches, top-1 agrees at
every position, and the RAM and SSD expert tiers give the same output. Its qualified paths are
the three request-coupling paths (every configuration), sampled MTP drafts, the three
Q8 dense-kernel paths (Dense8), FP16 GDN (IQ3_S and FP8) and recipe C's expert, FP8 pair,
compensated GDN, hyper-connection sliced-K and index-projection paths (6.7).

### 6.6 Calibration and comparison with other engines

**Floors measured on this machine** (RTX 5090, CUDA 13.4, 2026-10-12, full corpus and windows as
in 6.2; the budgets are the single ones of 6.3):

| Configuration | Floor: KL / top-1 disagreement |
|---|---|
| Qwen3.8-27B NVFP4 (official artifact: 4-bit MLP, 8-bit projection activations), INT8 KV | 0.0155 / 4.30 % (0.0151-0.0159 across the four chunk sizes) |
| The same, BF16 KV | 0.0153 / 4.29 % |
| The same, FP8 KV (896 and 3,584 tokens only) | 0.0155 / 4.34 % |
| The same, NVFP4 KV (896 and 3,584 tokens only) | 0.0178 / 4.67 % |
| Qwen3.8-Flash-Next NVFP4 (NVIDIA's checkpoint: W4A4 experts), INT8 KV, quick corpus (2026-10-13; 1,792 and 3,584 tokens gave identical windows) | 0.0320 / 6.30 % |
| Qwen3.8-Flash-Next recipe C (FP8 dense, W4A16 experts), quick corpus (2026-10-15): BF16 KV / INT8 KV | 0 / 0 % (the exact route is the reference) / 0.0061 / 2.75 % |
| Qwen3.8-27B Q6 (16-bit activations), BF16 KV, 256-token chunks against one pass (section 1, an earlier corpus) | about 0.002 / 0.9 % |

The floor is set mostly by activation precision: 16-bit activations give about an eighth of the
4-bit-activation artifact's. KV quantization adds to it: INT8 and FP8 KV add about 1 % to BF16
KV's on the 27B NVFP4 artifact, whose activations dominate, and NVFP4 KV adds 16 %.

A kernel's own formats do not fix its floor. Attention kernels are specific to their KV format but
run under any activation precision; linear kernels are specific to their weight and activation
formats but run with any KV format; norms, RoPE, the GDN layers and sampling serve every
configuration. The same fast path therefore meets a smaller budget where everything else is more
precise, and qualifying it on the highest-precision configuration its kernels run in usually covers
the others; the gate measures rather than assumes it, since 4-bit activations can amplify a small
change.

**How the budgets compare.** Published practice, surveyed on 2026-10-12, sorts into four levels:

| Level | Examples | Size |
|---|---|---|
| Task accuracy | MLPerf Inference (99 % of the FP16 reference's ROUGE or exact match, 99.9 % for one Llama-2-70B variant); NVIDIA's NVFP4 claims (about 1 point of FP8); Red Hat's quantization study (≥ 99 % recovery); TensorRT-LLM accuracy tests (3-point detectable effect on 0-100, α 0.05) | blind to kernel-level change: benchmark noise is 1-2 points |
| Whole-deployment distribution | Fireworks: generation KL < 7e-3 for a high-quality quantized deployment; Helcig et al. 2026: accuracy holds below KL 1e-2, "distribution-lossless" at acceptance ≥ 0.99 (about KL 2e-3 to 4e-3) | a whole quantization, not one kernel |
| Engine CI on non-bit-exact paths | vLLM: each side's token in the other's top-5 at the first divergence, GSM8K within 8 % (relative) of ground truth; SGLang: top-5 log-probabilities within 0.05 (prefill) and 0.06-0.08 (decode) of Hugging Face, GSM8K floors; llama.cpp: kernel NMSE 1e-7 to 2e-2 against the CPU backend, KL and perplexity reported for new quantizations with no threshold | catches gross errors, no distribution budget |
| Bit-exact | vLLM batch invariance, SGLang deterministic inference (opt-in, 20-60 % slower) | exact |

Strata keeps its default byte-identical to the last release and admits a numerics change by
comparing its KL against a reference path or the engine's run-to-run floor (KL about 6e-4 there),
with no fixed bound: its two non-exact defaults moved first-token or teacher-forced KL by a mean of
4e-3 and 5.8e-3 (top-1 agreement 97.7 %), and an experimental fast route at KL 6.3e-2 stayed opt-in.

**Choice of measure.** Compression studies use KL and top-1 "flips" as distribution measures
([Dutta et al. 2024](https://arxiv.org/abs/2407.09141)). More recent work finds that KL converts
into changed decisions only through its square root, with a factor that varies across models and
corpora, and recommends total variation for estimating how many decisions changed
([2610.00694](https://arxiv.org/html/2610.00694)); KL's unboundedness lets low-probability
mismatches dominate it ([2609.07664](https://arxiv.org/html/2609.07664v1)). llama.cpp reports
mean KL and "same top p" with per-token Gaussian standard errors, which ignore the correlation
within a sequence. The engine's units are whole windows and segments. Robust estimators of a
heavy-tailed mean exist (trimmed mean, median-of-means, Catoni;
[Lugosi and Mendelson's survey](https://paperswithcode.com/paper/mean-estimation-and-regression-under-heavy)).
For decode, a bounded measure keeps the estimand a plain mean and validated better (6.4).

The engine is stricter than each of these on what a change costs in fidelity to the reference: the
budgets of 6.3 bound all of a configuration's fast paths together, and the decision uses a 95 %
confidence bound rather than a point estimate. The measures differ in one respect: Strata compares
the two routes directly, and that direct divergence also contains rounding noise both routes
carry, while the engine charges only the excess distance from a fixed reference (6.2), so a
reordering-only change can differ from the exact route as much as two chunk sizes do (section 1)
while costing no measurable fidelity. No engine surveyed publishes a per-change KL budget for
kernel optimizations; the floor-relative budgets before 2026-10-16 and the single budgets since
are 6.3's history.

### 6.7 Fast-path registry

Each entry records what the fast path changes, where its kernels run, the configurations it is
qualified for, and the evidence that admitted it. The configurations are the ones
`models/qwen3_5/program/planning/fast_paths.cpp` lists (`kQualified`); a configuration not listed
runs the path's exact counterpart. Qwen3.8-Flash-Next has three of the request-coupling paths
below and its own kernel paths, among them `expert-a4-residual`
(`models/qwen4_exp/program/fast_paths.cpp` lists their configurations). Since 2026-10-18 a
registration follows the kernels (6.1, items 1-4): the entries name the gate and the timing each
configuration takes.

**Re-scored under the single budgets (2026-10-16).** Every saved gate run in `profiles/quality`
was decided again by `fast_path_gate.py` with the budgets of 6.3. Every registered configuration
still passes, and no failed candidate passes: the closest bounded criteria are Flash-Next Dense8's
kernel paths with BF16 KV (decode top-1 at 0.92) and 27B `prompt-pv8` with `decode-split64`
(decode top-1 0.84), and the failed `batched-a4-decode`, `batched-a8-decode` (spec top-1 at 1.11),
`q4-w4a8` and the rejected two-term A8 mixes still fail. The recipe C gates
(`expert-a4-residual`, `fp8-a8-pair`) are re-scored in their entries.

The configurations by the artifacts that have them: **NVFP4 27B** (24 heads, 4-bit activations:
the official, NVIDIA, quasar and uncensored Qwen3.8-27B NVFP4 artifacts), **groupwise 27B** (24
heads, 16-bit activations, Q4 gate/up), **35B-A3B** (16 heads, 16-bit activations); for
Qwen3.8-Flash-Next **Dense8** (Q8 dense, 4-bit experts: NVIDIA, uncensored and Swift NVFP4
Dense8), **IQ3_S** (GGUF dense, 16-bit experts: every GGUF import), **FP8** (BF16 dense, 16-bit
experts: the official FP8 import), **recipe A** (BF16 dense, 4-bit experts) and **recipe C** (FP8
dense, 16-bit experts). "Every format" is BF16, INT8, FP8, NVFP4, K8V4, VQ2 and K4V2 KV. The
groupwise 27B and the 35B-A3B cannot be request-invariant, so their request-coupling behaviours
always run and are not listed. The NVFP4 27B variants select identical paths (each startup's
`fast paths |` line, 2026-10-18).

| Fast path | Kernels run with | Qualified configurations |
|---|---|---|
| `decode-split64` | INT8 KV, 24 query heads | NVFP4 27B and groupwise 27B, INT8 KV |
| `prompt-pv8` | INT8 KV (fast prompt kernel), NVFP4 KV (fast kernel), K8V4, VQ2, K4V2 KV | NVFP4 27B, groupwise 27B and 35B-A3B, with INT8, NVFP4, K8V4, VQ2 or K4V2 KV |
| `batched-decode`, `batch-split-attention` | request-invariance-capable artifacts | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, VQ2, K4V2) |
| `batched-a8-decode`, `batched-a4-decode` | the same, with 8-bit (FP8) or 4-bit (NVFP4) activations | none (each fails, below) |
| `batched-a4-residual-decode` | the same, with 4-bit (NVFP4) MLP activations | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, VQ2, K4V2) |
| `batched-a8-residual-decode` | the same, with 8-bit (FP8) input-projection activations | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, VQ2, K4V2) |
| `adaptive-speculation` | the same, with speculative decoding | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, VQ2, K4V2) |
| `free-cache-resume` | the same, with the prefix cache | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, VQ2, K4V2) |
| `preemption` | request-invariance-capable artifacts | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, VQ2, K4V2) |
| Qwen3.8-Flash-Next: `adaptive-speculation` (MTP), `free-cache-resume`, `preemption` | every Flash-Next artifact | Dense8, IQ3_S, FP8, recipe A and recipe C, every format (recipe C since 2026-10-23, the TMA proxy fence closing its exact-route defect; below) |
| Qwen3.8-Flash-Next: `q8-sliced-k`, `gdn-conv-fused`, `qsa-prepare-fused` | Q8 dense weights (`qsa-prepare-fused`: every dense format, with BF16, INT8, FP8, NVFP4 or K8V4 KV) | Q8 dense, 4-bit experts, every KV format (`qsa-prepare-fused`: the five it serves; also recipe C with FP8 KV, below) |
| `fp8-a8-pair` | row-FP8 dense weights (recipe C) | FP8 dense, 16-bit experts, with FP8, NVFP4, K8V4, VQ2 or K4V2 KV (INT8 fails its decode tail, BF16 its prefill; below) |
| `q4-w4a8` | groupwise Q4 MLP gate/up | none (fails, below) |
| `idle-wide-prefill` | Qwen3.8-27B / Qwen3.6-35B-A3B generation engines | NVFP4 27B, groupwise 27B and 35B-A3B, every format |
| `adaptive-mtp` | Qwen3.8-27B / Qwen3.6-35B-A3B with MTP and `--draft-tokens auto` | NVFP4 27B and 35B-A3B, every format |
| Qwen3.8-Flash-Next: `expert-a4-residual` | artifacts with W4A16 experts (recipe C), expert calls of more than eight columns | FP8 dense, 16-bit expert activations, with INT8, FP8, NVFP4, K8V4, VQ2 or K4V2 KV (fails on BF16 KV, below) |
| Qwen3.8-Flash-Next: `sampled-mtp-drafts` | MTP rounds with a sampled request | every Flash-Next configuration, every format (distribution and greedy identity, below; no logit changes) |
| Qwen3.8-Flash-Next: `ggml-bf16-prefill` | GGUF dense projections in prefill calls of 32+ columns, GGUF expert calls of 14,336+ columns | IQ3_S with INT8, FP8, NVFP4, K8V4, VQ2 or K4V2 KV (fails on BF16 KV, below) |
| GLM-5.3-Flash: `ggml-bf16-prefill` | GGUF expert jobs in wide calls (all active non-CPU jobs at 64+ columns; > 8 entries at 9-63 columns) | the GSQ-Q4 GGUF artifact with INT8 KV (BF16 KV not gated) |
| GLM-5.3-Flash: `expert-a4-residual` | NVFP4 W4A16 expert jobs in wide calls (all active non-CPU jobs at 64+ columns with in-place residual plane reuse; > 8 entries at 9-63 columns) | the NVFP4 artifact with INT8 KV (BF16 KV not gated) |
| Qwen3.8-Flash-Next: `gdn-compensated` | GDN calls of 16+ tokens in the construction-exact configurations (recipe C with BF16, INT8 or FP8 KV) | recipe C with INT8 or FP8 KV (BF16 KV is the reference's own exact route, not gated; 6.8) |
| Qwen3.8-Flash-Next: `hc-sliced-k` | the Q8 hyper-connection mix ([324, 10240], [320, 10240]) of recipe C at 29-2,048 columns | recipe C with FP8 KV (INT8 fails its decode tail, below; other formats not gated) |
| Qwen3.8-Flash-Next: `bf16-index-mma` | the BF16 QSA index projection ([640, 2560]) of recipe C at 9 or more columns | recipe C with FP8 KV (other formats not gated) |
| `gdn-f16-accumulate` | chunked GDN calls (16+ tokens) of every Qwen3.5-family and Flash-Next artifact | NVFP4 27B, groupwise 27B and FP8, every format; IQ3_S, every format but BF16 (fails there, under `ggml-bf16-prefill`); not the 35B-A3B or Dense8 (no gain beyond spread, below) |

#### Per-path qualification notes

Full historical per-chunk gate transcripts remain in git history (prior to the 2026-11-29 doc
consolidation); this summary preserves every active gate verdict, boundary, and non-obvious failure:

- **Request-coupling paths (`batched-decode`, `batch-split-attention`, `batched-a4-residual-decode`,
  `batched-a8-residual-decode`, `adaptive-speculation`, `free-cache-resume`, `preemption`,
  `idle-wide-prefill`, `adaptive-mtp`).** Qualified across request-invariance-capable NVFP4/FP8
  configurations and Flash-Next recipes (Dense8, IQ3_S, FP8, recipe A, recipe C). Single-term
  `batched-a4-decode` and `batched-a8-decode` **failed** the decode gate (spec top-1 excess > 1.0)
  and are registered for no configuration; two-term residual variants (`batched-a4-residual-decode`,
  `batched-a8-residual-decode`) pass across all KV formats.
- **`decode-split64` & `prompt-pv8` (Qwen3.5/3.8-27B, 35B-A3B).** `decode-split64` passes INT8 KV
  decode attention on 24-head models; `prompt-pv8` (8-bit P×V) passes on INT8, NVFP4, K8V4, VQ2,
  and K4V2 KV.
- **`sampled-mtp-drafts` (Qwen3.8-Flash-Next).** Draws MTP drafts from top-4 draft logits for
  sampled requests; preserves exact target distribution and greedy identity across every format.
- **`gdn-f16-accumulate`.** FP16-accumulate chunked GDN passes on NVFP4 27B, groupwise 27B, FP8
  Flash-Next, and IQ3_S (except BF16 KV); omitted on 35B-A3B and Dense8 (no gain past noise).
- **`q8-sliced-k`, `gdn-conv-fused`, `qsa-prepare-fused` (Qwen3.8-Flash-Next).** Qualified on
  Dense8 across all supported KV formats; `qsa-prepare-fused` is also qualified on recipe C with
  FP8 KV (T1 −0.8 to −1.3 %; INT8 not gated).
- **`fp8-a8-pair` (Qwen3.8-Flash-Next recipe C).** Two E4M3 activation terms with power-of-two
  scales in FP8 dense projections. Qualified on FP8, NVFP4, K8V4, VQ2, and K4V2 KV (+5–6 % prefill
  at 32K–64K); **fails** INT8 KV decode tail and BF16 KV prefill.
- **`expert-a4-residual` (Qwen3.8-Flash-Next recipe C; GLM-5.3-Flash NVFP4).**
  - Flash-Next recipe C: 3-term NVFP4 residual activations on wide W4A16 expert calls (`> 8`
    columns); qualified on INT8, FP8, NVFP4, K8V4, VQ2, K4V2 KV (**fails** BF16 KV).
  - GLM-5.3-Flash NVFP4 (`4096 × 2048`, clamped SwiGLU limit 10, `columns >= 64` or `> 8` entries
    at 9–63 columns, qualified 2026-11-27 on INT8 KV): mean KL excess −1.72e-4 (bound −1.51e-5 of
    1.5e-3), top-1 excess −0.016 pts (bound +0.041 of 0.5), NLL excess −3.31e-4, p99.9 KL ratio
    0.992; `pp16384` +60.2 % (3,474 → 5,564 tok/s), `pp32768` +59.1 % (3,402 → 5,414 tok/s).
    Decode/verify (`<= 8` columns) keep exact A16 dp4a. BF16 KV not gated (stays off).
- **`ggml-bf16-prefill` (Qwen3.8-Flash-Next IQ3_S; GLM-5.3-Flash GSQ-Q4 GGUF).**
  - Flash-Next IQ3_S: BF16 tensor-core tiles on wide GGUF dense (`>= 32`) and expert (`>= 14,336`)
    calls; qualified on INT8, FP8, NVFP4, K8V4, VQ2, K4V2 KV (**fails** BF16 KV).
  - GLM-5.3-Flash GSQ-Q4 GGUF (qualified 2026-11-26 on INT8 KV, 60 windows / 1.01M positions):
    mean KL excess −1.4e-4 (bound 3.0e-5 of 1.5e-3), top-1 excess −0.06 pts, NLL excess −1.6e-4,
    p99.9 KL ratio 0.98. Decode/verify never wide; BF16 KV not gated (stays off).
- **`gdn-compensated`, `hc-sliced-k`, `bf16-index-mma` (Qwen3.8-Flash-Next recipe C).**
  - `gdn-compensated`: compensated hi/lo-pair chunked GDN prefill (`258 us` vs recurrent `666 us`
    at `T=2048`, 40× smaller state error than plain chunked); qualified on recipe C INT8 (1,024-seg
    decode p99.9 1.11) and FP8 KV (−4.2 to −5.8 % prefill time).
  - `hc-sliced-k`: sliced-K Q8 hyper-connection mix at 29–2,048 columns; qualified on FP8 KV
    (T1 6×6 −2.5 %, 8×8 −5.4 %; **fails** INT8 KV 256-seg decode tail 1.64).
  - `bf16-index-mma`: BF16 tensor-core QSA index projection (`>= 9` columns); qualified on FP8 KV
    (8 vs 33–74 us at 32–65 cols; INT8 not gated).
- **`q4-w4a8` (not qualified).** Int8 per-token activations on groupwise Q4 MLP gate/up gained
  +11.5 % prefill but **failed** every numerical criterion on INT8 and NVFP4 KV (KL excess
  4.2e-3/3.7e-3 vs 1.0e-4/3.5e-4 budget). Registered nowhere.

### 6.8 Exact-route numerics changes

Standing exact-route changes approved under §6.1:

- **Construction-exact exact route (recipe C with BF16/INT8/FP8 KV, `kConstructionExact`,
  2026-10-24).** Every projection, mixer, QSA attention, and MTP drafter call takes a
  column-invariant route and GDN prefill runs recurrent arithmetic (`GdnChunkArithmetic::Recurrent`),
  so any position's bits are invariant to prefill splits, decode steps, and verifications (verified
  byte-equal via `infernix_qwen4_exp_forward_real_test --split-equality`). Unregistered
  configurations keep their prior routes bit-for-bit.
- **Prefill head gather-before-mix (2026-10-23).** `Forward::finish` gathers logit columns before
  hyper-connection mixing when fewer than call width, matching `head_logits` bit-for-bit.
- **FP32 vocabulary-head logits (2026-11-04).** `qwen4_exp` and `glm5_next` read FP32 head logits
  by default (`--logits-dtype fp32|bf16`), eliminating BF16 near-tie collapses while lowering
  decode KL and regret at zero speed cost.
- **35B-A3B Q8 shared-expert prefill (`4f0bb18f`).** Applies FP16 group scales to FP32 partials
  and passes SiLU as a BF16 hi/lo pair, cutting Op L2 error 3–5× and lowering corpus NLL.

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

### 7.3 Fast-path variants that failed their gates

- **One-term A4 gate/up with "four over six" scales:** failed INT8 spec TV (1.14e-2 vs. 2.4e-3)
  and top-1 (+1.17 vs. 0.22); per-token scales could not fix the 4-bit grid floor.
- **Flash-Next `expert-a4-residual` 2+3 split (2026-10-17):** failed INT8 1,024-segment decode
  gate (p99.9 ratio 1.56, top-1 bound 5.66e-3).
- **`fp8-a8-pair` `max/448` scale pairs:** failed INT8 1,024-segment decode gate (p99.9 1.261, NLL
  excess 1.23e-2); replaced by power-of-two scales.
- **Alternative 32×64 / 32×128 two-term MMA and warp-specialized TMA tiles:** within run-to-run
  noise end to end.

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
