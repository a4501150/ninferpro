---
name: model-support
description: "Add support for a new model family or optimize an existing supported model in an inference engine: research, artifact, kernels, verification tiers, and profiling-driven tuning."
when_to_use: "Use when adding support for a new model family or optimizing an existing supported model in an inference engine repo."
argument-hint: "[optional focus, model, or family]"
user-invocable: true
---

This methodology was distilled from adding a new model family and optimizing supported models in a local inference engine. Adapt repository-specific commands and paths to the repository you are working in (read its AGENTS.md and build docs); the method itself is repository-independent.

# Model support: implementation and optimization methodology

This document records **how to add support for a model family and how to optimize an existing
supported model**, not what a particular model contains. Family mathematics, shapes, formats and
measurements belong in the family's own design document (see [docs/README.md](docs/README.md)); the
rules are in [AGENTS.md](AGENTS.md) and [Engine architecture](docs/maintainer/engine-architecture.md). Read
those first, then use this page as the working procedure and checklist.

## Choose the entry point

- **Adding new model support:** start at Section 0 and follow the full loop. Sections 1–4 establish
  the model contract (discovery, artifact, ops/kernels, family wiring), Section 5 verifies it, and
  Section 6 optimizes it.
- **Optimizing an existing supported model:** read Section 0 and the family's design document, then
  start at Section 6 (baseline, speed-of-light, profile, hypothesis, one change, re-verify,
  re-measure). Use Section 5 and its triage table for verification and diagnosis. Return to
  Sections 1–4 only when the change needs new artifact bytes, ops/kernels, or family wiring.

The method is a loop:

```text
frame deliverable + physics
  -> discover ground truth from primary sources (local checkpoint + web)
  -> write an executable spec / oracle
  -> artifact + converter (prove the bytes)
  -> ops and kernels (oracle first, then optimize from profiles)
  -> family wiring over shared cores
  -> verification ladder T0 -> T1 -> T2 -> T3
  -> measure against the speed of light
  -> profile -> one change -> re-verify -> re-measure -> repeat
  -> docs, handoff, commit
```

Do not skip a step because "the infra should already support it", and do not implement first and
measure later. Most of the cost of a weak implementation is avoidable rework from assuming the wrong
layout, the wrong math, or the wrong bottleneck.

## 0. Frame the deliverable and the physics

Before editing code:

1. **Write down the deliverable and completion conditions.** Which components are in scope for this
   milestone (text backbone, extra memory tables, drafter, vision, tool grammar, serving), which
   checkpoint/quantization variants, and which tiers must pass? The repository's product rules
   already require one production route, `int8` KV by default, the public Engine, and strict family
   registration.
2. **Audit what already exists.** Check `src/models/`, `src/ops/`, `tools/artifact/`,
   `tools/convert/`, `src/models/offload/`, `src/models/common/`, `src/runtime/`. Record what is
   reusable and what is genuinely missing. A useful reusable piece is a contract or primitive (mHC
   ops, offload tiers, prefix cache, BPE helpers); an incompatible one is not reusable just because
   it has a similar name.
3. **Do the bandwidth and capacity arithmetic before promising performance.**
   - Active expert bytes per token = `sum over layers (top_k * record_bytes)`; dense bytes per token
     = bytes of every dense weight the Forward reads; KV bytes/token = the model's actual cache
     representation (not the nominal BF16 size); state bytes for recurrent/drafter state.
   - Compare against measured machine limits, not vendor peaks. On the reference machine this repo
     records the VRAM read rate (`measure_device_read_bytes_per_second`), the PCIe H2D cap, host
     bandwidth, and NVMe rates in [MoE offload design](docs/maintainer/moe-offload-design.md#8-performance-method).
   - Compute the worst-case transfer floor (`bytes / measured_bandwidth`) and the VRAM/RAM/SSD
     residency split. This tells you whether decode will be bandwidth-bound, compute-bound, or
     host-bound, and how much placement matters. Do the same for a wide prefill chunk, where the
     offloaded expert set is streamed once per chunk pass and the optimization target is the marginal
     compute slope.
   - Record the baseline variant, public quality metric, and acceptance criteria before comparing
     recipes.
4. **Create the branch and a task list.** Use `feat/<family>`, `fix/<family>`, or
   `perf/<family>`, keep the task list
   current across compactions, and keep scratch notes out of commits.

## 1. Discover ground truth: local checkpoint plus primary web sources

Never implement a model's mathematics from memory or from a blog summary alone. Discover it.

### 1.1 Primary-source hierarchy

Use this order and resolve contradictions against a lower-priority source by checking the code or a
weight shape:

1. The official model repository's `config.json`, `modeling_*.py`, and `inference/*.py` reference
   implementation (including conversion/generation scripts and `tokenizer.json`,
   `tokenizer_config.json`, `chat_template.jinja`).
2. The official paper or technical report (architecture, state transitions, cache compression,
   speculative decoding).
3. The upstream implementation of a stored quantization/layout format and its tests (for example the
   format's GitHub kernel/format sources and test helpers).
4. Hardware/ISA documentation for the target instructions (PTX/CUDA programming guide, Blackwell
   architecture notes, CUTLASS documentation).
5. Third-party explainers only as a map to the primary sources; never as authority for a formula or
   tensor layout.

### 1.2 Web-research procedure

In this harness the browser tools are available through RunCode:

```js
const { web_search, web_fetch } = await import("mcp/agent-browser");
const urls = [
  "https://huggingface.co/<org>/<model>/raw/main/config.json",
  "https://huggingface.co/<org>/<model>/raw/main/inference/model.py",
];
const rs = await Promise.all(urls.map(u => web_fetch({ url: u, format: "raw", timeout: 45000 })));
```

Practical rules learned on this branch:

- Find the model card and repository tree first, then fetch **raw** config/reference files. Use the
  Hugging Face API tree endpoint or repository page to discover files, including companion
  components (drafters, vision towers, external tables) that are not listed in the top-level card.
- Fetch several primary files in parallel. Save or note the local artifact path returned by the
  fetcher; do not paste a 100 KB file into the conversation when a targeted excerpt and a saved file
  will do.
- Use `web_search` with targeted queries: official repo + `inference/model.py`, format name +
  upstream kernel filename, instruction/feature + architecture + docs, drafter name + paper/arXiv.
  Prefer `site:github.com/<org>` or `site:docs.nvidia.com` when searching for kernel references.
- Record the actual fetched URLs in the family design doc. Never write a URL from memory; URLs change
  and a guessed link is worse than no link.
- Convert fetched prose into a **compact executable spec**: formulas, tensor shapes, dtypes,
  per-layer schedules, state transitions, mask rules, tokenizer post-processing, special tokens.
  If a paragraph cannot be turned into a formula or a test, it is not yet understood.

### 1.3 Local checkpoint inspection

Inspect the actual checkpoint before trusting its README:

- Read `config.json` and the quantization metadata; list every shard from the safetensors index.
  Scan the complete tensor-name set, not just the names mentioned in the card: drafters and extra
  modules often live in the last shard under a prefix such as `mtp.*`.
- Record for each component: tensor names, logical shapes, stored dtype, quantized/direct type,
  byte counts and alignment. Compare recorded sizes with the arithmetic (e.g., `banks * experts *
  record_bytes`). Identify which tensors are missing from the quantized pack and must come from
  another source (external memory tables, base embedding, tokenizer resources).
- Check dtypes precisely. A previous implementation upcast checkpoint FP16 tensors to FP32 and lost
  the intended representation; only convert when the stored format/contract requires it, and prove
  the identity/rounding on the actual values.
- Note external volumes: alignment, header, record size, tail-page behavior, and whether the file
  system path/volume is separate from the `.infernix` artifact.

### 1.4 Build an executable reference

Extract the smallest Python/NumPy/FP64 implementation of each non-trivial formula from the official
reference code and run it on tiny shapes. Produce reference tensors and invariants for:

- normalization/RoPE (including YaRN, complex rotations, delayed state),
- attention/cache compression/indexer/candidate selection and masks,
- residual/hyper-connection state transitions,
- MoE routing/scoring/normalization/clamping,
- tokenizer normalization, regex splits, special-token encoding, chat template rendering,
- drafter proposal/verification/commit math.

These become the independent oracles used by the op tests. Do this before writing CUDA.

## 2. Artifact, formats and converter: prove the bytes

The `.infernix` v3 container is the only C++ product artifact. Formats and layouts are closed
registries mirrored in Python (`tools/artifact/formats.py`, `layouts.py`, `schema.py`,
`writer.py`) and C++ (`src/core/weight.h`, `src/core/weight_view.cpp`,
`src/artifact/formats.cpp`). Read [Artifact container](docs/maintainer/artifact-container.md),
[Numeric formats](docs/maintainer/tensor-formats.md), and [Storage layouts](docs/maintainer/storage-layouts.md).

Procedure:

1. **Decide representation first.** Keep weights in their stored representation when the model's
   contract and size require it; a direct BF16/FP16/FP32 format is right only when that is what the
   source stores and no quantized runtime is intended. Quantized experts must stay packed; do not
   dequantize a 159 GiB bank to make the first milestone easier.
2. **Add a format/layout only when needed.** Define exact geometry in both Python and C++ (bytes,
   plane offsets, alignment, record stride, expert-bank planes), then validate the geometry against
   the source checkpoint's byte counts. For expert banks, verify the bank stride is 4 KiB aligned
   and that `record_bytes <= record_stride`; state how padding bytes are filled/ignored.
3. **Import bit-exactly.** For a quantized format, write the encoded bytes through the converter's
   raw-byte import path (`TensorOutput.write_bytes` / `EncodedRows`) after checking the source
   values with an independent decode test. `import_encoded` only accepts the formats it knows; add
   a source adapter rather than silently converting through another method.
4. **Copy the closest family builder.** Add `tools/convert/<family>.py` and its recipe entry in
   `tools/convert/official_recipes.py`; handle combined in-place downloads, shard selection, and
   companion components (`--components ...`) as separate artifacts or volumes. Keep fixed config
   values strict (`_fixed`/`_positive` style): fail fast rather than fabricating defaults.
5. **Preserve resources.** Copy `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
   `generation_config.json` as the converter expects; record external table geometry in the
   artifact resources or companion volume header.
6. **Prove the artifact before runtime work:**
   - `python3 -m tools.artifact.inspect <artifact> --objects --bindings` (and `--json` for scripts);
   - compare every computed byte count, shard count and tensor count against the source;
   - decode sample weights with the independent Python oracle and compare to the direct tensors /
     expected values;
   - run converter unit tests and `tests/test_layering.py`.
   - For an external volume, test the unaligned tail page (a previous implementation assumed the
     whole volume was a multiple of the block size and failed on `short_read`).

Common artifact failures to look for: a component silently left out (drafts, vision, Engram),
FP16→FP32 silent upcast, wrong expert record stride or alignment, wrong quantization codebook
metadata, and an external volume opened with the wrong file size/alignment assumptions.

## 3. Ops and kernels: correctness first, then extract the hardware

### 3.1 Contracts and oracle discipline

Read [Op development](docs/maintainer/op-development.md) and the public headers in `include/infernix/ops/`.

- New model math lives in a model-independent Op under `src/ops/<name>/` with its public header in
  `include/infernix/ops/`. No model names, family branches or caller names in ops; model code uses
  public op contracts only. A family's `shapes/` files instantiate linear launch templates.
- Every Op gets an independent naive FP32/FP64 (or exact) oracle at real model shapes. Packed inputs
  are decoded independently with stored scales. Qualify the production route directly against the
  oracle, not against another kernel. Record the semantic cast/quantization boundaries in the test.
- CUDA separable compilation (RDC) is banned. Every `.cu` translation unit is self-contained; shared
  device helpers live in `.cuh` headers. No cross-TU `extern __device__`.
- Determinism is part of correctness: bit-exact GPU/CPU behavior (placement invariance), bit-exact
  batch-width behavior (batched decode invariance), and repeatable hashes. Avoid atomics or
  tie-breaking that depends on scheduling; use a fixed reduction/K-split tree and a canonical tie
  order (lower index wins).

### 3.2 Kernel implementation method

Start simple enough to be proven, then optimize the kernels the profile actually names.

1. **Extract the math from the reference.** Write down the exact quantization/dequantization
   equations, tile permutation, scale application, Hadamard/normalization order, and activation
   clamp/rounding boundaries. For a trellis/quantized format, port the upstream CPU/reference test
   first and verify the dequantized matrix against the source before writing a GPU GEMM.
2. **Choose the data flow from the layout.** Inspect how the stored tile maps to available matrix
   instructions. On sm_120a the usable Tensor Core path is warp-level `mma.sync` (`m16n8k16` for
   FP16/BF16, `m16n8k32` for FP8/FP4); `tcgen05`/TMEM is SM100-only. Check the repo's existing
   primitives in `src/ops/common/` (`mma.cuh`, `memory.cuh`, `canonical_math.h`, `pdl.cuh`) before
   inventing a new instruction wrapper. Verify instruction and layout claims against the CUDA/PTX
   documentation fetched for the task.
3. **Map the tile to registers directly where possible.** A weight tile can be decoded into MMA A
   fragments while activations occupy B fragments; one `m16n8k16` processes a 16×16 tile for up to
   eight tokens (the narrow path). Wide prefill uses larger CTA tiles (`BM×BN`), multiple MMA token
   groups, double-buffered `cp.async`, and adaptive group counts. Measure and check registers with
   `cuobjdump --dump-resource-usage`; keep `STACK`/`LOCAL` at zero in hot kernels (`make t0`
   includes the stack check, and its allow-list is an exception list, not a budget).
4. **Fill the machine and hide latency deterministically.** On the 188-SM reference GPU, size grids
   and Split-K so narrow decode launches enough CTAs to saturate memory (previous work tuned Split-K
   separately for dense linear and MoE; a value that wins at `1x1` can lose at `6x1`). Use
   launch bounds to control occupancy/register pressure. Use deterministic Split-K trees whose order
   does not depend on shape or placement when CPU/GPU bit-exactness is required.
5. **Fuse only what the profile says matters.** Fusing reduction + SwiGLU + output Hadamard, or
   Gate+Up input transforms, removes global round-trips and launch overhead; do not fuse blindly if
   it raises register pressure and spills. Use Programmatic Dependent Launch (PDL) to overlap
   dependent kernels, but verify occupancy: a consumer grid with hundreds of CTAs waiting behind a
   producer can park on SMs and starve concurrent resident work; serializing or limiting the
   consumer fixed such a stall on this branch.
6. **Manage workspaces explicitly.** Assume multiple streams can execute rows concurrently (resident
   and staged experts, fork stream). Index scratch buffers entry-outermost with a single max stride
   so every entry's workspace is disjoint across concurrent streams. Enforce kernel width/alignment
   contracts in a family helper (e.g., indexer widths are multiples of 4/8). Bit-pack large masks
   when the workspace is dominated by one byte-per-key structure, and keep a general fallback plus a
   fast path (e.g., per-byte when the block size divides 8).
7. **Never pass host pointers to device kernels.** Pass small structs by value or allocate a device
   copy; a raw host pointer in a kernel argument is an immediate correctness bug.
8. **Keep the hot path graph-compatible.** No per-layer `cudaStreamSynchronize`, no pageable stack
   vectors copied H2D, no host-dependent control flow inside a captured graph. Allocate and reserve
   all pages and workspace before capture.
9. **CPU expert engine is a measured choice, not a default.** CPU assist wins only when the CPU
   kernel is bandwidth-bound and cheap per byte (SIMD unpack + integer/FP SIMD MACs). Gather-heavy
   dequantization can be several times slower than PCIe + GPU on the same machine. Run the
   CPU-vs-PCIe advisor benchmark or a targeted measurement for the new format/geometry; set
   `cpu-expert-workers = 0` when GPU + PCIe is faster, and keep the CPU numerical path bit-exact
   with the GPU narrow path when it is enabled.
10. **Paged attention/cache math.** Verify the cache representation independently (packed native
    formats, page/slot mapping, score widths), handle empty visibility explicitly (a `visible == 0`
    path previously wrote `+inf` into block 0), preserve tie order in top-k/selection, and expose
    rollback-safe verify/commit primitives for speculative decoding (save state during verify,
    commit only accepted entries; never mutate committed rings mid-verify).

### 3.3 Kernel research shortcut

When a kernel problem is unfamiliar, spend one focused web round before coding:

- fetch the upstream format/kernel source and its Python reference tests;
- fetch the CUDA programming guide page for the instruction/feature (PDL, tensor cores, async copy);
- fetch the architecture notes/wiki for the exact instruction families supported on `sm_120a`;
- summarize only the constraints that change the design (register fragment mapping, tile shape,
  occupancy, dependency rules), then immediately validate with the oracle and a microbenchmark or
  T1 profile. Record the URL and the verified conclusion in the design doc.

## 4. Wire the family over shared cores

Copy the closest existing family directory and specialize it. `tests/test_layering.py` enforces the
canonical layout, shared-core composition, registration and verification tiers.

Required pieces (see `src/runtime/contract/model_family.h` and the family checklist in
[MoE offload design §9](docs/maintainer/moe-offload-design.md#9-adding-a-family)):

- `options.{h,cpp}`, `instance.{h,cpp}`, `config.{h,cpp}`, `model.h`, `weights.h`,
  `program/`, `execution/`, `shapes/`, `sources.cmake` (no split cmake files),
- registration in `src/models/CMakeLists.txt`, `src/models/registry.*`,
  `src/models/registry_engine.cpp`, `src/models/shapes.cpp`,
- `bench/models/<family>/` (round bench, engine bench, `tiers.mk`, hashes, cmake),
  `tests/models/<family>/` (smoke test + golden + cmake), converter module,
- `configs/<Model>.toml`.

### Frontend method

- Implement tokenizer behavior by differential testing against the checkpoint's Hugging Face
  `tokenizer.json` on real text: whitespace runs, indentation, code, punctuation, numbers, CJK,
  special tokens and every regex split stage. A missing negative lookahead or stage boundary causes
  subtle token mismatches.
- Render the chat template through the shared Jinja text engine where possible, then inspect exact
  output bytes with Python `repr`/hex or Unicode escapes. Terminal rendering can hide or strip
  angle-bracket special tokens and make you debug the wrong constant.
- Define reasoning markers, canonical reasoning-close serialization, line-break behavior, thinking
  control tokens, defaults (`enable_thinking`/template defaults), tool-call syntax/grammar/parser,
  and structured-output constraints explicitly. Make the constrained parser tolerant only at points
  the grammar allows (partial attributes/strings are a common bug); add unit tests for tool calls,
  JSON, thinking off/on and Anthropic/OpenAI request shapes.
- Wire `prepare`, `prepare_tokens`, `tokenize_text`, `count_tokens`, `media_cache_summary`,
  `sampling_defaults`, `make_output_session` per the contract and test token counting/prompt
  boundaries.

### Loader and binding

- Declare every parameter with name, shape, expected format and residency; the loader must verify
  every layer's bank kind, activation policy, strides and geometry as stored. Fail fast on mismatch.
- Model data owns immutable weights; Parameters are the native operands; Program owns mutable state,
  workspace, context stores and CUDA Graphs. Do not put device allocations in model construction or
  share mutable state between Programs.

### Program and shared cores

- Compose the shared cores the layering test requires: tiered prefix cache, constraint table,
  draft length, weight stream, expert placement runtime; plus the offload residency/tiers/CPU
  service/fetch channel for offloaded families.
- Run batched lanes through one graph; keep host work out of the round; implement incremental KV
  reservation, pause/Replay, finish/abort cleanup and memory summaries.
- **Lease and ring sizing order matters.** Size the prefill-walk lease and expert stream ring so the
  stream remains complete for every layer; lending the walk lease after sizing the stream lease can
  silently drop layers onto serial fallback copies. Submit SSD read-ahead without blocking; defer
  enqueue to the round boundaries.
- Equal-score eviction must be layer-balanced (pass the layer stride into cache lending) so long
  walks do not strip the first layers and stall.
- Prefix/state snapshots must include every mutable state the drafter/backbone needs (for example a
  speculative sliding-window ring), not only KV pages.
- `reserve_units` must be called before any code path touches a new logical KV page; bench and test
  harnesses that bypass the Engine must do the same, and Program decode/append paths should
  fail-fast on out-of-range physical page ids.
- Expert placement reporting/accounting must distinguish startup placement, live residents, tier
  shadows and lent frames. Preview checks must count the engine's pinned RAM tier as used.

### Instance

- Add `static_assert(runtime::ModelInstanceContract<...>)` in `instance.cpp`; compile-time
  contracts are the guard against missing stages.
- Build one device/host memory plan that sizes dense weights, KV pool, workspaces, expert frames,
  prefix cache and placement according to the measured laws; expose `capacity`,
  `kv_capacity_resolution`, memory summary and expert placement status/preview/switch.
- Prefix cost model: measure dynamic link/bandwidth terms at startup and on every placement switch;
  keep only architecture-specific slopes static; never let a heuristic gate correctness. Guard
  online round-cost observations on graph readiness so first-capture latency does not poison the
  adaptive draft policy.

## 5. Verification ladder and green loop

Use the tiers in [AGENTS.md](AGENTS.md) and [Decode profiling tiers](docs/maintainer/round-bench.md). During
bring-up, iterate at the lowest tier that can answer the question; a full server boot is for
promotion only.

1. **T0 (fastest):** targeted CTests first (`make t0 R=<regex>`), then the full suite when touching
   shared code. Run `tests/test_layering.py`, `py_compile` for converter changes, and
   `git diff --check`. Check `infernix_cuda_stack_check` (pass
   `--cuobjdump /usr/local/cuda-13.4/bin/cuobjdump` if the script cannot find it); fix spills in
   hot kernels rather than merely allow-listing them.
2. **T1:** implement `round_bench.cpp`, `tiers.mk`, and `round_hashes.txt`. Run
   `make t1 FAMILY=<family>`. Use `--determinism 5` / `make t1-record` to catch races; never record
   new hashes for a change meant to be bit-exact, and record new hashes with a stated reason for an
   intended numerical change. Use `PROFILE=1` and `METRICS=1` for kernel attribution, and `SWEEP=1`
   for context scaling and skewed lanes.
3. **T2:** real-artifact Engine smoke test through production options: golden greedy tokens,
   concurrent batched bit-exactness, thinking, tool/JSON, prefix resume, placement switch down and
   back bit-exact, drafter parity if present. Then `make t2-bench` and
   `make t2-bench PROFILE=1` for host-phase/GPU-idle attribution.
4. **T3:** promotion with `bench/t3/bench_infernix.py` on the server build. Report C=1 short and
   long-context, prefill, C=4/C=6 aggregate, acceptance rate, per-tier expert counts and process
   VRAM. Hold both locks for the boot, stop production first, use test ports, and read speeds from
   server `req#N done` log lines rather than client timing. Run `t3-frontier` only when policy
   behavior under live traffic is in scope.
5. **Quality comparisons:** for weight recipes, KV formats or numerical-path changes, use
   `infernix-perplexity` / paired KL and top-1 agreement per [Model quality](docs/maintainer/model-quality.md);
   treat small perplexity differences as noise unless they hold across chunk sizes.

### Triage table

| Symptom | Check first |
|---|---|
| Wrong text or logits | Tokenize/template differential first, then oracle each op along the route, then compare against the official reference implementation |
| Nondeterminism under replay/concurrency | Unallocated page or missing `reserve_units`, workspace overlap between concurrent streams, atomic/tie order, uninitialized vector/field in binding |
| Slow decode | Speed-of-light ratio; profile kernel list vs byte/FLOP floor; check for scalar/SIMT fallback, low CTA count, spills, and the routed format path |
| Slow prefill | Chunk size vs expert stream/reloads, extra fallback passes (lease/ring sizing), serial entry loops, synchronous I/O, low-occupancy SIMT GEMMs |
| Regression only at high concurrency | Speculative draft width vs MoE fork-column/staging limits, online cost-model warmup, placement hit rate, staging contention |
| Boot fails or clamps | Exact-fit rounding headroom, preview accounting, fixed config validation, resource paths |
| Strange timing spikes | Graph capture timing entering online cost model before executable ready; NVML/driver mismatch (verify CUDA itself with `cudaGetDeviceCount` rather than assuming the GPU is unusable) |

## 6. Measured optimization loop

Correctness first, then attribution, then one change at a time.

1. **Baseline and workload matrix.** Record hardware, CUDA version, artifact, placement, config and
   every relevant workload: T1 shapes (`1x1, 2x1, 4x1, 6x1`), prefill at short and long context,
   T2 engine bench, and T3 serving. Keep golden hashes. Both short prompts and long-context walks
   matter, and they have different limits.
2. **Compute the speed of light for each workload.** For decode, bytes the round must move over the
   measured device read rate (round bench prints dense/expert/KV/state bytes and `speed of light`);
   for offloaded experts also compute the PCIe transfer floor per round and per chunk. State whether
   the workload is at the wire limit (e.g., short prompt prefill streaming all non-resident experts
   once), bandwidth-bound, compute-bound, or host-bound. Do not optimize a workload already at 85–90%
   of its physical limit.
3. **Profile before choosing.** Use `make t1 PROFILE=1`, `make t2-bench PROFILE=1`, or a manual
   Nsight Systems capture with `--cuda-graph-trace=node` when graphs hide inner kernels (otherwise
   you see only graph launch nodes). Attribute wall time into: GPU busy kernels (time per kernel,
   call count, percent of wall, percent of DRAM bandwidth with `METRICS=1`), PCIe copies, host
   setup, host idle. For prefill walks also inspect stream overlaps: DMA should be hidden behind
   compute if the walk is compute-bound.
4. **Pick the highest-ROI hypothesis and state the expected delta.** Examples of hypotheses that
   actually paid off on this branch (keep the reasoning, not the exact constants):
   - scalar/SIMT GEMM or element loop on a hot path -> Tensor Core MMA with fused dequant/Hadamard;
   - small-N projection launches only a few CTAs -> deterministic Split-K and shape specialization;
   - wide FP32 projection below roofline -> multi-term BF16 decomposition on Tensor Cores, validated
     exactly against FP64;
   - fused epilogues/reductions remove launch overhead and global traffic, but raise register
     pressure -> verify with resource usage and profile;
   - wide tiles and larger prefill chunks amortize weight reads; adaptive MMA token groups beat a
     single group;
   - lease/ring sizing and layer-balanced eviction remove hidden serial fallback passes during
     walks; async `O_DIRECT` I/O hides host read time;
   - one-byte-per-key masks dominate workspace -> bit-pack with a fast path.
5. **Implement one change, re-verify, re-measure across all shapes.** Run the affected oracle tests
   and bit-exact T1 hashes first. Keep the change only if it wins on the full relevant matrix
   (including the largest batch and both decode and prefill where applicable). Record rejected
   experiments and their reason; do not silently leave a regression. Re-profile after acceptance
   because the bottleneck moves.
6. **Stop rule.** Stop when the remaining time is explained by the measured physical floors plus
   fixed launch/host overhead, or when the in-scope acceptance criteria are met. Report both
   favorable and unfavorable results, including rejected approaches and resource tradeoffs (VRAM
   frames lent, refill pauses, startup time).

### Adding speculative decoding

Add the drafter only after the target path is verified. Scan the checkpoint/reference for native
draft weights and read the paper/reference implementation. Steps that proved essential:

- export the drafter as a companion artifact or volume (do not reconvert the huge target);
- derive the feature-tap points, draft-blackout/attention mask (non-causal sliding window + block),
  Markov/transition head, confidence/acceptance math, and target verify/commit state semantics;
- write rollback-safe verify and commit primitives and include drafter state in prefix snapshots;
- cap verification width by the MoE fork column limit and staging slots; guard online cost-model
  updates on graph readiness;
- verify bit-exact greedy parity against `--spec none`, then stochastic acceptance and prefix
  resume, then measure C=1 and C=6; a drafter can improve C=1 while regressing C=6 if verification
  multiplies expert misses.

## 7. Docs, handoff, and commit

- Update the family design document with the derived architecture, formulas, formats, decisions,
  measured tables (hardware/toolchain/placement/workload), rejected experiments and open gaps.
- Link the family guide from [docs/README.md](docs/README.md); update `NOTICE` when the change is
  large enough to list; update `README.md`/configs for user-facing commands.
- Keep a handoff note current across context compactions: branch, commits, what is verified, what is
  unverified, known limitations, exact commands to continue. Do not commit handoff notes.
- Commit independent changes as they complete with Conventional Commit subjects and a body listing
  what is included. Do not rewrite pushed history; land on `main` only after the agreed checks pass.

## Appendix A: command and lock cheat sheet

```bash
# Build (one lock, memory cap; never nest a Makefile target inside the same lock)
flock ~/.cache/ninferpro/build.lock env CPATH=/usr/local/cuda-13.4/include \
  systemd-run --user --scope -q -p MemoryMax=48G \
  cmake --build build -j16 --target infernix-serve

# Tests / tiers (Makefile takes its own locks)
make t0 R='<regex>'
make t1 FAMILY=<family> [SHAPE=1x1,2x1,4x1,6x1] [ARGS="--determinism 5"]
make t1-record FAMILY=<family>
make t1 PROFILE=1 FAMILY=<family> SHAPE=1x1 [METRICS=1]
make t1 SWEEP=1 FAMILY=<family> CONTEXTS="1024 131072,1024"
make t2 FAMILY=<family>
make t2-bench FAMILY=<family> [ARGS="--repeat 5"]
make t2-bench PROFILE=1 FAMILY=<family>
make t3 FAMILY=<family> PLACEMENTS='vram=48%,ram=52%'
python3 -m tools.artifact.inspect <artifact> --objects --bindings
python3 tools/cuda_stack/check_cuda_stack.py check <binary> \
  --cuobjdump /usr/local/cuda-13.4/bin/cuobjdump
.venv-convert/bin/python -m pytest tests/test_layering.py tests/convert -q
.venv-convert/bin/python -m py_compile tools/convert/<family>.py
```

GPU work holds `flock ~/.cache/ninferpro/gpu.lock`; one model boot at a time. Stop production
before T1/T2/T3 and use ports 8400–8499 for test servers. Never use `pkill -f`/`pgrep -f`; track
PIDs and kill only what you started.

## Appendix B: research links used to build this method

These are examples of primary references fetched while writing this method; re-search when a
concrete question arises and record the URL used.

- DeepSeek model repository and reference inference code:
  `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214` and its `tree/main/inference`
  (`inference/model.py`, `kernel.py`, `engram.py`).
- DSpark speculative decoding paper: `https://arxiv.org/abs/2607.05147`.
- DeepSeek-V4.1 KV-compression paper: `https://arxiv.org/abs/2609.19969`.
- ExLlamaV3 repository and EXL3 format overview:
  `https://github.com/turboderp-org/exllamav3`,
  `https://deepwiki.com/turboderp-org/exllamav3/4-exl3-quantization-system` (and raw kernel
  sources under `exllamav3/exllamav3_ext/quant/`).
- CUDA Programmatic Dependent Launch:
  `https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html`.
- Blackwell Tensor Core instruction-family overview:
  `https://0xsero.github.io/blackwell-gpu-wiki/fundamentals/tensor-cores/`.

When reading a fetched page, ask: what constraint does this impose on the design, where is it
verified in a test or profile, and does it contradict a weight shape or config value?
