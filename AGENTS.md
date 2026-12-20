# AGENTS.md

These rules apply to the whole repository. `CLAUDE.md` imports this file; keep the rules here.

## This repository

ninferpro is the local inference engine for one machine and one owner. It starts as a single
commit from Infernix commit `accbd1e3` ([Wallawalla47/Infernix](https://github.com/Wallawalla47/Infernix);
`7dbe99a` before upstream rewrote its hashes on 2026-11-02, same tree);
`NOTICE` records the origin and the changes made here. Keep `LICENSE` and `NOTICE`, and update
`NOTICE` when a change is large enough to list.

- `main` is the only long-lived branch and the one production builds from. Feature work goes on
  short `feat/*` or `fix/*` branches (worktrees under `~/src/ninferpro-wt/` when parallel). Before
  it lands, squash the branch into one commit per independent change (usually one): the subject
  says what changed and the body lists what it includes. It then lands on `main` by fast-forward
  and is pushed to `origin`. A small self-contained change may be committed on `main` directly.
  Never rewrite `main` once pushed; a commit hash a doc or comment cites must stay reachable.
- ninferpro is now a standalone project and no longer syncs with upstream Infernix. Keep `LICENSE`
  and `NOTICE` provenance intact, and optimize or simplify architecture and build policies directly
  for this repository.
- Major additions over Infernix (full provenance in `NOTICE`; architecture in `docs/README.md`):
  - **Shared three-tier expert placement** (`src/models/offload/`, `docs/expert-placement.md`):
    VRAM/RAM/SSD placement (`--experts`, `--expert-placement`), live `POST /admin/expert-placement`
    switching, LFRU-Blend adaptive swapping, and client reserve policy in `infernix-monitor`.
  - **GLM-5.3-Flash (`glm5_next`, default)** (`docs/maintainer/glm5_3-flash-design.md`): KDA,
    sparse MLA + 1M pooled DSA indexer, mHC, NVFP4 / GGUF K-quant experts, online per-batch
    DFlash2 `auto`, incremental KV reservation with pause/Replay over a unified KV pool,
    centralized 3-tier prefix cache (`src/models/common/prefix/`: idle-lane GPU + pinned Host
    RAM + optional cuFile Disk), decode-beside-prefill pacing with 1-chunk walk & stepped vision,
    and `--vision` (`--vision-offload` via `src/models/common/vision/`).
  - **Qwen4 family (`qwen4`)** (`docs/maintainer/qwen3_8-flash-next-design.md`): covers
    Qwen3.8-Flash-Next (`Qwen4ExpForCausalLM`, recipe C / NVFP4 / IQ3_S / FP8) and Qwen4-35B-A3B
    (`Qwen4MoeForConditionalGeneration` / `Qwen4ForCausalLM`, weight-only Q8 + causal DFlash2),
    with a single production route and `int8` KV default, batched DFlash2 with online cost fit,
    mixed rounds (`--prefill-chunk-beside-decode`), fresh one-call tail tap, value-gated
    zero-token prompt-end resume, and optional cuFile Disk prefix tier (`--prefix-cache-disk`).
  - **DeepSeek-V4.1-Flash (`deepseek_v41`)** (`docs/deepseek-v4_1-flash.md`): EXL3 trellis (`mul1`)
    SM120a FP16 Tensor Core dense linears and per-format `offloaded_sparse_moe` backends (split into
    per-format `nvfp4`/`ggml`/`fp8`/`exl3` CUDA and CPU TUs plus `infernix_moe_cpu_vs_pcie_bench`),
    4-stream mHC, sliding-window + unified native-FP4 paged sparse latent attention and MXFP4 DSA
    indexer with bit-packed candidate mask (`6 × 524K` over 1M KV pool), `O_DIRECT` AIO Engram FP8
    volume, DSML tool calls, centralized 3-tier prefix cache with zero-token prompt-end resume,
    layer-major prefill walk over `ExpertStream`, and online per-batch DSpark speculative decoding
    (`--spec dspark`, 3-layer 3.0 bpw EXL3 companion drafter).
  - **Serving & platform fixes**: `--served-model-name` aliases, tool-call grammar preventing
    unquoted openers in reasoning/Markdown code, compile-time and test-enforced model-family
    structure (`src/runtime/contract/model_family.h`, `tests/test_layering.py`), and standalone
    Linux-only platform architecture (no Windows/WDDM/DXGI/unpinned host tiers or legacy
    `qwen3_5` family).

### Mechanism and policy

The engine provides mechanism; clients own policy. The engine places experts exactly where a
placement says, moves only the experts whose tier changes, reports what it did, and refuses or
reports a placement it cannot reach. It does not choose shares, react to other programs' memory
use, or keep headroom heuristics for the placement. Policies such as "leave 32 GB of VRAM and 24 GB
of RAM free" live in the client (`infernix-monitor` under `tools/monitor/`: the Gaming preset and
`infernix-monitor placement --gaming` / `--reserve-vram-gb`). Which expert sits in which tier inside
the client's counts is mechanism and stays in the engine.

## Objective and scope

Complete the user's explicit deliverable within the applicable product and external contracts.
Choose a coherent solution with functional and numerical correctness, clear ownership, strong
architecture, and maximum performance at the requested scope. Do not sacrifice these goals to
reduce the diff or implementation effort. Evaluate complexity, maintenance cost, and verification
risk as engineering tradeoffs, not reasons to retain a known inferior design.

Before substantial work, identify the deliverable and its completion conditions. Work is relevant
when it completes that deliverable, preserves an applicable contract, resolves a material
uncertainty, or checks a realistic regression. A necessary redesign is in scope; unrelated cleanup,
hardening, compatibility, and benchmark campaigns are not. Address incidental findings when they
block the outcome or are inseparable from the selected implementation.

For implementation tasks, record the user's requirements, promised work, affected implementations
and routes, and the quality dimensions to be evaluated before judging results. For comparative
claims, also identify the baseline, workloads, metrics, aggregation method, and acceptance criteria.
Keep this accounting current as the task develops. Explain justified changes and preserve the
earlier findings; never narrow the scope or change the criteria after seeing unfavorable results
to make the task appear successful. This accounting may live in the working conversation or
existing task artifacts; it does not require a new permanent planning document.

For analysis or design, deliver the explanation or design. For diagnosis, establish the cause and
supporting evidence; implement a fix when requested. For implementation, complete the selected
design across its affected implementations, callers, tests, tools, and active documentation.

Requests for analysis or proposals for review do not authorize applying them;
implementation authorization must cover that same scope.

The current product and architecture govern ordinary work. An explicit task may change them;
update the affected contracts and implementation together instead of treating the current design
as an immutable prohibition. Skills provide task-specific methods, not additional deliverables or
approval requirements beyond the user's instructions and the actual execution environment.

## Product and architecture

The engine (ninferpro's, built here as `infernix-*` binaries) is a from-scratch C++/CUDA inference
engine for maximum single-GPU performance. It implements the `qwen4` family (`Qwen4ExpForCausalLM`
for Qwen3.8-Flash-Next and `Qwen4ForCausalLM` / `Qwen4MoeForConditionalGeneration` for
Qwen4-35B-A3B), GLM-5.3-Flash (`glm5_next`, status in its design document's §1), and
DeepSeek-V4.1-Flash (`deepseek_v41`, `DeepseekV41ForCausalLM`) on the shared three-tier offload
tier. The implementation targets Linux and `sm_120a` exclusively. This repository runs and tunes on
one RTX PRO 6000 Blackwell (96 GB, PCIe Gen5 x16) under Linux, where placement decides VRAM vs host
RAM/SSD residency. Smaller-card offload paths (e.g. 32 GB Blackwell on Linux) must stay working
even though they are not measured here.

Generation uses one GPU, one resident model, one to eight resident execution lanes fixed at startup,
bounded FIFO ingress with finite bypass, resource-pressure preemption with Replay recovery,
one content-addressed prefix cache, and one compact decode batch per round (on Qwen3.8-Flash-Next the
round's prefill call can ride in its Forward: a mixed round).
Generation and offline CausalScoring use the same public `.infernix` Engine route. Delivered
capabilities and commands are documented in `README.md`, the product guides, and executable
`--help`. New mathematical architectures, execution platforms, large-scale continuous
batching, and priority/QoS require an explicit product change. Another training instance or mixture
of existing representations does not require a checkpoint-specific execution registration.

This is a local, single-owner project with trusted local models, generated artifacts, and
local workflow. Do not derive requirements from a different deployment or trust model.

Keep these ownership boundaries visible when selecting a design:

- The v3 container (`.infernix`, or `.ninfer` from NInfer) is the only C++ product artifact; CLI,
  serving, and inference benchmarks use the public Engine. The engine has no Python model-inference
  route or installed/exported C++ SDK.
- Core owns physical primitives and raw transfers; artifact owns generic framing and
  materialization; Ops own closed mathematical and state-transition implementations.
- Models own fixed mathematics, config interpretation, logical parameter binding, frontend
  semantics and finite execution composition. Immutable Model data owns selected weights and
  resources; native Parameters supply the actual operands to planning and Program execution.
  Program owns mutable state, workspace, context stores and CUDA Graphs. Programs share no mutable
  state or device allocation.
- Converter recipes choose sources, formats, packing and per-input activation permissions. The
  loader validates, uploads and binds the stored representation. Native preparation, resource
  queries and execution enforce actual Op support; there is no whole-artifact capability registry.
- Runtime owns common execution contracts and Engine publication policy; product/serving own input
  acquisition and protocol translation. Model code does not acquire media or own transport.
- Placement and family structure are strict (no exceptions; `src/runtime/contract/model_family.h`
  and `tests/test_layering.py` enforce both). Every family under `src/models/<family>/` exposes
  `options.{h,cpp}`, `instance.{h,cpp}`, `config.{h,cpp}`, `model.h`, `weights.h`, `program/`,
  `execution/`, and `shapes/`, satisfies `infernix::runtime::ModelInstanceContract`, and registers
  through `src/models/registry.*` and `src/models/shapes.cpp`. Family code lives only in
  `src/models/<family>/` and `tools/convert/<family>*.py`. Shared code (runtime, serve, product,
  core, artifact, text, media, ops, `include/`, `apps/`) never includes, names or branches on a
  family; it reaches one through `src/models/registry.*` (the artifact probe, `FamilyOptionRules`,
  `construct_engine_backend`), and `src/models/shapes.cpp` registers the families' per-format linear
  shape and `linear_group` composition tables. A family never includes another family;
  model-independent pieces every family uses unchanged live in `src/models/common/`, which names and
  includes no family, while shared Qwen frontend dialects, n-gram archive and vision pieces used by
  `qwen4` live in `src/models/qwen_common/`. Ops identifiers name no model, caller or
  speculative backend (`mtp_*` is an Op family name). Model code uses an Op's public contract,
  never `ops/kernel/`, `ops/launcher/` or `ops/common/` (a family's `shapes/` files instantiate the
  linear launch templates); tests and benchmarks never include `ops/kernel/` or `ops/launcher/`.
- CUDA separable compilation (RDC) is banned (`CUDA_SEPARABLE_COMPILATION OFF` everywhere). Every
  `.cu` translation unit must be self-contained (share device helpers and small tables in `.cuh`
  headers, never `extern __device__` or cross-TU device calls). Default target is `120a-real`
  (cubin-only, no redundant `compute_120a` PTX).

GLM-5.3-Flash (default), DeepSeek-V4.1-Flash, and Qwen3.8-Flash-Next are the models served today, and the structure must stay easy to extend to other
models at zero runtime cost. Prefer `int8` (`INT8-G64`) KV cache quantization for all serving
profiles, benchmarks, and new model families: it is more accurate than `fp8` (`FP8-row256`) at
minimal extra VRAM, while `infernix` and `infernix-serve` share one strict fail-fast configuration
core (`src/product/config/engine_config.{h,cpp}`) requiring explicit static values via `--config`
TOML or CLI flags (`--draft-tokens auto` is the only runtime-adaptive policy; C++
`EngineOptions::kv_cache` keeps `bf16` for in-process callers). A new model family gets its own directory under `src/models/<family>/`,
started by copying the closest existing family and then specialized: its own mathematics, binding,
Program, kernels and tuning. Duplicated code between families is acceptable and preferred over
shared abstractions that add indirection, branching or virtual dispatch on the hot path. Share code
only where the shared piece is already a zero-cost primitive (core, ops, runtime contracts), and
never make one family's fast path slower to accommodate another.

A planned product change: load Hugging Face safetensors (BF16, FP8, ModelOpt NVFP4, AWQ/GPTQ) and
GGUF (Q4_K, Q8_0 and similar block formats) directly, next to `.infernix`. Until it lands, design
for it: kernels take the weight format as a compile-time trait (tile load, scale handling, MMA
variant) around shared grouping and scheduling, so a new stored format adds a trait, not a new
kernel. The RowSplit families (`src/ops/linear/rowsplit/`: Q4/Q5/Q6 SIMT, MMA and sliced-K, and Q8
SIMT) and the FP8/NVFP4 A16 MMA and sliced-K kernels (`src/ops/linear/fp_a16/`) are built this way;
their traits keep each format's compiled code unchanged, so check a trait change against the PTX or
SASS of the instances it touches. A future loader maps each source format either to an existing
trait or, once at load time, to a native layout; it never repacks per request.

Detailed model/runtime responsibilities and source ownership are defined in
[Engine architecture](docs/maintainer/engine-architecture.md). Read the relevant boundary before
changing it. Prefer explicit implementations for supported architectures. Do not introduce generic model
graphs, family base classes, plugin discovery, string-driven execution, hidden device allocation,
runtime weight repacking, or placeholders for hypothetical targets without a product requirement.

## Change consistency

Project-owned APIs, CLIs, Python tools, fixtures, reports, formats, and documentation do not preserve
backward compatibility. When replacing behavior, remove superseded aliases, fallbacks, transition
branches, and their tests within the affected contract. Leave unrelated paths alone.

Advertised OpenAI and Anthropic protocol behavior is an external contract. Changes update the
affected schema tests and serving documentation together.

Keep stable requirements in their existing active reference. Temporary plans are useful only for
active work; remove them when completed or abandoned. Maintain one current authority rather than
parallel `final`, `v2`, or `new-design` documents.

## Verification and completion

Select evidence to support the changed behavior and material claims. Tests should protect supported
observable behavior, mathematical or state semantics, and realistic regressions, including plausible
boundary failures that have not occurred yet. Avoid tests that merely mirror implementation,
freeze private file/class organization, or increase coverage numbers.

For numerical changes, identify represented public inputs, the independent mathematical oracle,
semantic cast/quantization/state boundaries, output criteria, and relevant real model shapes. Each
floating-point Op uses a naive FP32/FP64 oracle; exact transforms/codecs use an exact oracle. Packed
inputs are independently decoded with their stored scales. Qualify production routes directly
against that oracle, not another kernel or plausible model output. Private arithmetic need not
reproduce unfused materializations unless an intermediate is an observable semantic boundary.
[Op development](docs/maintainer/op-development.md) defines the full qualification contract.
Every model family runs one production route unconditionally (no exact-vs-fast split or
per-configuration qualification registry) and prefers `int8` (`INT8-G64`) KV cache as the
production default. Correctness across all current and future families is established by T0 Op
FP32/FP64 or exact oracles, T1 deterministic replay and golden hashes, T2 Engine smoke with golden
tokens and bit-exact placement-switch invariance, and standalone `infernix-perplexity` checks when
comparing weight recipes or KV formats ([model quality](docs/maintainer/model-quality.md#6-verification-and-correctness-model)).
Shared architectural cores (single production route, `int8` KV over unified incremental KV pools,
3-tier MoE offload, centralized 3-tier prefix cache, vision streaming, online per-batch DFlash2)
are centralized in [Engine architecture](docs/maintainer/engine-architecture.md#12-shared-design-cores).

Measure performance at the claimed scope. An Op microbenchmark establishes an Op result, not an
end-to-end improvement. Use whole-inference profiling when an in-scope end-to-end attribution is
unresolved; use kernel profiling when an identified kernel question can change the decision. Reuse
applicable evidence and stop collecting once the relevant alternatives can be distinguished.

Choose the affected checks, rather than running this table as a checklist:

| Change | Typical evidence |
|---|---|
| Documentation | affected links/references and `git diff --check` |
| C++ runtime/API | affected build targets and behavioral tests |
| Python tooling | Python 3.11 `py_compile` and affected tests |
| Artifact framing/binding/conversion | affected contract tests; real artifact when semantics require it |
| CUDA mathematics | independent oracle at relevant shapes and route boundaries |
| Memory or lifetime | affected execution; sanitizer for a concrete lifetime question |
| Performance | measurement at the claimed scope; profiling only for unresolved attribution |
| Serving | affected schema tests and observable request/stream behavior |

Record the target, relevant hardware/toolchain, workload or command, and summarized result needed
to interpret a material claim. Hashes, clean worktrees, full command transcripts, raw report
inventories, and exact probabilistic outputs are not default requirements. Use exact comparison for
exact outputs, and appropriate numerical or behavioral criteria otherwise. State checks that could
not run and their implications.

### Iteration tiers

Iterate at the lowest tier that can answer the question; a full server boot is for promotion only.
Each tier is one command from the repository root (`Makefile`); every target takes the build lock,
the memory cap and the GPU lock itself. `FAMILY=<family>` (default `qwen4`) selects a model
family; what a family provides for the tiers, the speed-of-light model and the order of work for a
family's decode are in [Decode profiling tiers](docs/maintainer/round-bench.md).

| Tier | Command | What it establishes | Time |
|---|---|---|---|
| T0 | `make t0 [R=regex] [T0_JOBS=14] [T0_THREADS=6]` | unit, Op and contract tests: CTest without the `real` label (`T0_JOBS`/`T0_THREADS` separate test concurrency and per-test host oracle threads from compile `JOBS`) | ~7 min |
| T1 | `make t1 [SHAPE=1x1,6x1,1x4,6x2,6x3,6x2+1024]`, `make t1 PROFILE=1 [SHAPE=6x2] [METRICS=1]` | one generation round of each shape on the real artifact through the production Forward and its CUDA Graph (`bench/models/qwen4/round_bench.cpp`), and a mixed shape (`6x2+1024`: the round and a prefill chunk in one call): device time, commit time, the speed of light (bytes the round must move over the measured read rate), `--sections` per layer half, per-kernel table (with `METRICS=1` also the DRAM bandwidth each kernel leaves unused), and the logits and lane-state hashes against `bench/models/qwen4/round_hashes.txt`; every shape also replays 2 or more times from one state and fails on differing bits (`--determinism N`) | about 10 s |
| T1 sweep | `make t1 SWEEP=1 [CONTEXTS="1024 131072,1024"]` | the T1 round and its speed of light against context length, uniform and skewed (one long lane beside short ones); no hash check | a few minutes |
| T2 | `make t2`, `make t2-record` | start-up and correctness smoke test (`tests/models/qwen4/test_smoke_real.cpp`): the public Engine in process with production's options on the real artifacts (six concurrent requests, DFlash2 drafting, mixed rounds, prefix-cache resume, vision, and an expert-placement switch and back), then deterministic greedy tokens on the production route without the drafter against `tests/models/qwen4/smoke_golden.txt`, including prefix-cache resume and bit-exact placement-switch invariance | about a minute |
| T2 bench | `make t2-bench [ARGS="--repeat 5"]` | aggregate tok/s of six concurrent 256-token requests through the Engine in process (`bench/models/qwen4/engine_bench.cpp`): the DFlash2 policy, host work and the Forward together, without a server boot | about a minute |
| T2 step | `make t2-bench PROFILE=1` | one T2 bench set under Nsight Systems: each decode round split into the Engine thread's phases (the drafter's proposal and wait, the target's launch and wait), GPU idle time by what the host was doing, and GPU work by launch site | a few minutes |
| T3 | `make t3 ARGS=...` | promotion: `bench/t3/bench_infernix.py` against the server build; the only tier for policy behaviour that depends on live timing (the DFlash2 cost fit, placement swaps, scheduling) | many minutes |
| T3 frontier | `make t3-frontier [ARGS="--concurrency 1,4,8"]` | one boot, a concurrency sweep of production-shaped agentic traffic (`bench/agentic_ab`): total output tok/s against per-user decode speed, and the best point at an SLA (`bench/t3/bench_infernix_frontier.py`) | about 30 minutes at the defaults (five levels of 300 s) |

- Kernel and Forward work: T1 for every change. A change meant to keep the bits must pass `make t1`
  unchanged; an intended numerical change records new hashes with `make t1-record` in the same
  commit, and states why they changed. T1 leaves out the DFlash2 drafter, acceptance, sampling and
  host work; claim only Forward and commit time from it, and use `make t2-bench PROFILE=1` for the
  rest of a decode step.
- Op microbenchmarks (`build/bench/infernix_<op>_bench`) stay the tool for one Op's alternatives.
- T1 and T2 place every expert in VRAM, so they need the GPU production uses: stop production first.
  A T1 nondeterminism is a bug to fix, not noise; `--determinism N`, `--no-fork` and
  `--no-shared-stream` narrow which overlap it needs.
- T3 runs once a change is complete and its T0-T2 checks pass, before production is restarted on it.

## Reporting and completion

Selective reporting and evidence gaming are prohibited, even when every disclosed
statement is individually true. For every implementation task:

1. Cover the entire agreed deliverable, its completion status, and all affected or
   evaluated dimensions: behavior, numerical semantics, interfaces, architecture,
   performance, resources, and maintenance. Distinguish completed, incomplete, and
   unverified work; never describe an unmeasured aspect as unchanged.

2. Put favorable and unfavorable findings in the final reply itself, including
   regressions, costs, rejected approaches, failures subsequently fixed, unresolved
   issues, and verification gaps. Explain their disposition. Group repetition
   without hiding distinct problems or exceptions. Small or unexplained adverse
   results must remain visible; attachments cannot substitute for disclosure.

3. Make comparisons representative and comparable. State the baseline, workload,
   conditions, metrics, coverage, outcome distribution, worst changes, and exceptions.
   Distinguish new capability, fallback replacement, and improvement to an optimized
   implementation. Keep claims within the measured scope; neither a best case nor
   an average may stand in for the full results.

4. Apply the same evidence standard to gains and regressions. Label uncertainty;
   do not dismiss slowdowns as noise without evidence. Explain changes to scope,
   baselines, methods, or acceptance criteria and preserve earlier adverse findings.
   Never change these choices to manufacture a favorable conclusion.

5. Reuse sufficient evidence. Additional or repeated checks must satisfy required
   verification, replace invalidated evidence, or resolve a concrete question that
   could change implementation or acceptance. Once the deliverable and acceptance
   conditions are satisfied, stop and report. Report review checks existing work
   and findings; it must not become a new audit, sweep, or reporting-tool project.
   Disclose remaining uncertainty without silently making it a new requirement.
   Disclosure does not excuse unmet completion conditions.

## Reference navigation

Read the authority relevant to the current decision; this is not a mandatory reading list.

| Decision | Entry point |
|---|---|
| Product capabilities and exact commands | `README.md`, executable `--help`; `docs/cli.md`, `docs/serving.md`, `docs/expert-placement.md`, `docs/glm5_3-flash.md`, `docs/deepseek-v4_1-flash.md`, `docs/qwen3_8-flash-next.md`, `docs/perplexity.md` |
| Execution, model/runtime ownership, scheduling, transactions, graphs | `docs/maintainer/engine-architecture.md` |
| Scheduling, permits, preemption; prefix cache; physical KV | `docs/maintainer/resource-scheduling-and-context-cache.md`; `docs/maintainer/hybrid-prefix-cache-spec.md`; `docs/maintainer/paged-kv-cache.md` |
| Artifact, layout, codec, conversion, or model mathematics | model/artifact references and conversion guide linked from `docs/README.md` |
| Offloaded MoE families: expert residency, placement, RAM/SSD tiers, CPU expert engine | `docs/maintainer/moe-offload-design.md` |
| Op contracts, implementation ownership, numerical/performance qualification | `docs/maintainer/op-development.md` |
| Test/benchmark commands and published performance | `tests/README.md`, `bench/README.md`, `docs/performance.md` |
| In-tree C++ interface | `include/infernix/engine.h`, `include/infernix/types.h` |

[Documentation map](docs/README.md) routes to narrower authorities when needed.

## Local operations

The machine: Ubuntu 26.04, kernel 7.0, one RTX PRO 6000 Blackwell (SM120, 96 GB), an AMD Ryzen 9
9950X3D2 (16 cores, 32 threads, AVX-512), 192 GB of RAM (182 GiB usable), CUDA 13.4 at `/usr/local/cuda-13.4`, a Gen5 NVMe
(T710) holding the models.

- Builds: one `build/` directory, configured with the `dev` preset (the optimized release build
  plus tests and benchmarks; on Linux `INFERNIX_SHARED_LIBS=AUTO` links shared internal libraries
  under `build/lib/` with `CMAKE_LINK_DEPENDS_NO_SHARED=ON`, while `release` stays static), holds
  the production server and the tests. Export
  `CPATH=/usr/local/cuda-13.4/include` for the plain C++ test targets. Build only what the task
  needs (`--target infernix-serve`, or the affected tests). Wrap builds as
  `flock ~/.cache/ninferpro/build.lock systemd-run --user --scope -p MemoryMax=48G cmake --build
  build -j16 ...` (the `Makefile` targets default to 16 jobs — the machine's 16 cores — and a
  memory cap that scales with the job count; `JOBS=` and `MEM=` override): an unbounded nvcc build
  has run the host out of memory. Never wrap a `Makefile` target (`make t0`, `make t2`, ...) in an
  outer `flock` of the same lock — the target takes the build and GPU locks itself, and a double
  lock waits on itself forever. A compile job peaks near 1.75 GiB, but linking the debug-info
  binaries beside eight compiles outgrew a 24G cap (2026-11-14). While production serves, `JOBS=8`
  leaves half the cores to production's host threads.
  `build/` links with mold and compiles through ccache (`CMAKE_LINKER_TYPE=MOLD`,
  `CMAKE_{CXX,CUDA}_COMPILER_LAUNCHER=ccache`, set in its cache, not in the presets); a header
  that every CUDA file includes (`core/pdl.cuh`, `ops/common/*.cuh`) still recompiles about 180 of
  them (about 8 minutes at `-j8`). Its Python tests run with
  `.venv-convert/bin/python` (`Python3_EXECUTABLE`; it holds torch and jsonschema, the system
  interpreter has no torch).
- GPU: one model boot fits at a time. Hold `flock ~/.cache/ninferpro/gpu.lock` for any boot, and
  the build lock as well while measuring. Unload any active model (`build/apps/infernix-monitor unload`)
  before a test boot and reload afterwards if needed.
- Production: managed directly by `build/apps/infernix-monitor` (web UI on `127.0.0.1:8090`,
  `infernix-serve` on `0.0.0.0:8000`, detached with `--daemon`; pidfiles in `~/.cache/ninferpro/monitor.pid`
  and `logs/infernix/infernix-serve.pid`, dated server logs under `logs/infernix/` with `latest.log` symlink).
  Starts idle (0 VRAM); default profile is `configs/GLM-5.3-Flash.toml` (with `GLM-5.3-Flash-GSQ`,
  `DeepSeek-V4.1-Flash-2.5bpw`, and `Qwen3.8-Flash-Next` alongside it under `configs/`). Test servers use ports 8400-8499; port 8000 is production.
- Artifacts: `~/models/infernix/` (`README.local.md` records the conversion commands). Select them
  by explicit path, never glob order, modification time, or unqualified "latest". Source
  checkpoints live in `~/.cache/huggingface`.
- Device faults: the kernel log's Xid 31 line (`journalctl -k | grep Xid`) names the faulting
  engine (GRAPHICS: a kernel's load or store; CE: a copy) and the address. The server log's
  startup `device address map` line maps the address to its buffer; inside an expert frame pool,
  frame index = (address - base) / pitch. Host code builds with `-g` and device code with
  `-lineinfo`, so a core dump or backtrace resolves to source lines; production writes a GPU core
  dump of the faulting kernel beside its log (`logs/infernix/gpucore-*`, open with cuda-gdb's
  `target cudacore`).
- Processes: track PIDs. Never use `pkill -f` or `pgrep -f` (the pattern matches the calling shell),
  and every script that starts a server kills it before waiting on it.
- Python: the converter uses Python 3.11 from `.venv-convert/`; the system `python3` is 3.14.
  Install or upgrade dependencies only when the task needs it.

Benchmark with `bench/t3/bench_infernix.py`: one boot per binary, placements
switched at runtime, concurrent requests from a thread pool, short polls instead of fixed sleeps,
unique prompt prefixes so the prefix cache does not hide prefill, and every speed read from the
server's `req#N done` log lines rather than client timing. Report the per-tier expert counts and the
process VRAM (experts / KV / other) with every speed table.

Commit as work completes and push to `origin` once it is on `main`; do not wait to be asked. Use
Conventional Commit subjects with concise lowercase types such as `feat`, `fix`, `perf`, `bench`,
`test`, `build`, `refactor`, `docs`, or `chore`. Keep scratch notes (handoffs, plans) out of commits.
