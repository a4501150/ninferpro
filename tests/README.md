# Tests

The retained tests protect current `.ninfer`, numerical operator, model, runtime-transaction,
benchmark-report, and external protocol behavior. Op qualification and CUDA implementation rules
are defined in [Op development](../docs/maintainer/op-development.md); product execution and
ownership contracts are defined in [Engine architecture](../docs/maintainer/engine-architecture.md).

## Organization

- `artifact/` — v3 framing, directory/binding records, codecs, sharding, selected-object
  materialization and Python-writer/C++-reader interoperability;
- `convert/` — source interpretation, Qwen logical mapping, recipe overrides/sharing, optional
  components, resources, proposals and numerical conversion methods;
- `models/qwen_common/`, `models/qwen4/`, `models/glm5_next/`, `models/deepseek_v41/` — shared Qwen frontend/n-gram/tool
  suites and per-family config/binding, state/context stores, offload tier, prefix cache,
  workspace, speculative alignment, tool-call decoding, and opt-in real Engine integration;
- `ops/` — semantic Op qualification with independent mathematical or state-transition oracles;
  Linear and fused Linear suites are separated by their supported weight/activation paths;
- `runtime/` — scheduler fairness, cache resource policy, capacity and context-cost calculations;
- `bench/ttft/` — HTTP measurements, campaign orchestration and workload construction;
- root C++ tests — core storage, public API, serving protocols, logging, benchmark reports and
  causal-scoring evaluation;
- `test_serve_corpus.py` — agreement between the serving request-log schema and its measurement
  consumer.

Tests are grouped by observable risk, not by mirroring every source file or class.
`CMakeLists.txt` includes explicit registrations from `cmake/`, `artifact/`, `models/qwen_common/`,
`models/qwen4/`, `models/glm5_next/`, `models/deepseek_v41/`, and `ops/`. Registration helpers live in `cmake/InfernixTests.cmake`; included manifests keep
executables and CTest working directories under `build/tests/`.
`ops/op_tester.h` and `ops/op_check.h` own only reusable device/guard and comparison mechanics.
Concrete numerical criteria remain named by the semantic Op suite; there are no cross-Op tolerance
presets.

`ops/quantized_weight.h` is the common packed-weight fixture for Q4/Q5/Q6/Q8, FP8 and NVFP4 Op tests. It
owns deterministic payload generation, device `Weight` views, row views, and independent logical
weight decoding.

## Build and run

Select a Python environment with the dependencies for the tests first. The maintained environment
uses Python 3.11; CMake finds Python 3 without restricting its minor version.
`Python3_EXECUTABLE` selects the interpreter used by interop and frontend tests explicitly.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build -j
ctest --test-dir build -j 8 --output-on-failure
```

Alternatively, `cmake --preset dev` enables products, tests and benchmarks together.
After building, `ctest --preset dev` runs the same CTest suite with the same concurrency. See
[Build system](../docs/maintainer/build-system.md) for local interpreter presets.

The suite is safe to run concurrently on one GPU. `tests/CMakeLists.txt` applies two rules to
every registered entry after all registrations: an entry whose name contains `_real` (it loads a
real artifact and holds most of the device and its pinned host memory) gets `RUN_SERIAL`, the
`gpu;real` labels and skip code 77, and every entry without its own `TIMEOUT` gets one (900 s, or
3600 s for `_real` entries), so a hung wait fails its entry instead of stalling the run.
`ctest -LE real` runs everything else. Set `INFERNIX_TEST_THREADS=N` (as `make t0` does via
`T0_THREADS`) to cap per-test host oracle threads under parallel CTest (`0` or unset uses all
hardware threads); `infernix_offloaded_moe_layer_test` runs its correctness suite concurrently
(`--no-idle`) and isolates its `< 10 ms` idle-wake latency check into `RUN_SERIAL` entry
`infernix_offloaded_moe_layer_idle_test` (`--idle-only`). Tests that need a scratch file name it with
`unique_temp_path()` (`tests/test_temp_path.h`, the process id in the name), so concurrent runs from
other build trees or worktrees never share one. Assertions about elapsed time wait for the observed
event with a generous bound rather than assuming a fixed sleep is enough on a loaded machine.

The chat-template reference test uses Python Jinja2.

Run a focused target for a localized change:

```bash
cmake --build build --parallel --target infernix_sampling_test
ctest --test-dir build -R infernix_sampling_test --output-on-failure
```

Enable uniform floating-point error records when establishing or reviewing an Op criterion:

```bash
INFERNIX_OP_REPORT_STATS=1 \
  ctest --test-dir build -V -R '^infernix_(rmsnorm|softmax_attention)_test$'
```

Every participating comparison emits one `OP_ERROR_STATS` record containing the stable case label,
actual error, active limit, and error-to-limit ratio. The switch changes reporting only; the same
statistics still drive the normal verdict. Passing tests remain quiet without it.

`infernix_softmax_attention_test --causal-only` runs both D256 geometries and all five KV types;
`--kv-dtype bf16|int8|fp8|nvfp4|k8v4` selects the same complete causal suite for one type, and
`--non-causal-only` runs only the packed and context sections. CTest registers the latter as
`infernix_softmax_attention_test` and the causal suite as one entry per KV type
(`infernix_softmax_attention_<type>_test`, and `infernix_softmax_attention_wide_<type>_test` for
`--wide-only`), so `ctest -j` runs the KV types concurrently; together the entries run exactly the
cases of one unsharded invocation.

`infernix_gdn_replay_fold_test --wide-only` likewise splits into one CTest entry per width and layer
profile (`infernix_gdn_replay_fold_wide_w<width>_l<layers>_test`, from `--width 33|48|64 --layers
48|30`) plus `infernix_gdn_replay_fold_wide_batched_test` (`--batched`). All seven together peak at
about 17 GB of device memory on an RTX 5090.

The vector-quantized `vq2` and `k4v2` caches have their own suites. `infernix_kv_cache_vq_test`
compares every stored code, row scale, exact-window slot and tag with independent host encoders
(`kv_cache_vq_reference.h`), checks untouched bytes, and moves tree-compacted slots between state
slots. `infernix_vq_attention_test` checks both geometries and both formats against an FP64 oracle
of the per-query read rule (sinks and keys at most 768 positions before the query as exact INT8-G64
rows, every other key from its stored codes): grouped decode and verification widths, batched rows with partial valid columns, tree
masks, prompt chunks with key splits, cached-only calls, stale window slots, and the window a wide
call commits from staging. Each batch row's window lives in a different state slot from its KV table
row.
The suite covers prefill, decode/spec widths, batched prefixes, cache effects, and Graph replay and
updates with changing live lengths. Numerical cases include small, unit-RMS and RMS1.8 Q/K inputs.
The FP64 oracle retains internal Q quantization error; the INT8/FP8 compute budgets account for
that accepted approximation. The default invocation also runs packed and context attention.
Large causal reference calculations spread their query rows over the host threads while
preserving each output's FP64 accumulation order, and a batch case evaluates its requests'
references concurrently when they use distinct cache rows; small cases remain serial. Fixture
values are the serial mt19937 stream mapped in parallel, so they equal a serial fill exactly. Cache fixtures populate the reachable KV
prefix while reserving the full execution-envelope page table. The runner reports elapsed time
per KV type.

`infernix_qsa_test` checks Qwen3.8-Flash-Next's QSA at the real geometry against FP64 oracles:
index queries, pooled keys read back from the paged plane, the raw-key tails exactly (including
rewriting the last position of a block completed inside a call or a verification commit, as the
MTP drafter does), chunking invariance, block selection (exact, on a value grid where FP32 scores
are exact), and attention over decoded `bf16` and `int8` K/V across the dense/selected boundary.
`--part index|bf16|int8|fp8|nvfp4|k8v4|vq2|k4v2` runs one independent part (the index queries and
pooled keys, one scalar KV storage's attention and fused prepare, or one vector-quantized storage);
CTest registers one entry per part (`infernix_qsa_<part>_test`), and together they run every case
of one unsharded invocation.

`infernix_ple_test` checks the PLE n-gram injection Ops: `ple_embed` exactly (an E4M3 code times a
BF16 scale is exact in FP32, so each output is the FP64 product rounded once, every non-NaN code
included), and `ple_gate` and `ple_conv_inject` (residual update and history shift, in place, into
another slot, and with no destination) against the FP64 formula within one BF16 rounding.

`infernix_qsa_select_test` qualifies QSA block selection (`ops::detail::qsa_select`) against three
oracles: the one-CTA-per-column kernel it replaced, kept verbatim in the test (counts and selected
ids bitwise equal, FP32 scores bitwise equal where both keep them); the exact top-k of the
production kernel's own scores (equal scores to the lower block id, ids ascending); and an FP64
score oracle (FP32 scores within an accumulation bound, no unselected block above a selected one
beyond the bounds). Cases span 0.5K-131K blocks per column, both sides of the 512-block budget, 1-9
rows and widths up to 1,024 columns (groups of 128), index heads 1-4, ratios 4-128, exact,
zero-score and near ties, bins beyond the candidate buffer, and CUDA Graph replays with new
positions over garbage scratch.

Linear tests are independently runnable by weight and activation-compute profile:

```bash
cmake --build build --parallel --target \
  infernix_linear_q4_a16_test infernix_linear_q5_a16_test \
  infernix_linear_q6_a16_test infernix_linear_q8_a16_test
ctest --test-dir build -R '^infernix_linear_(q4|q5|q6|q8)_a16_test$' --output-on-failure
```

For a change confined to one Q8 geometry, use the same public conformance cases with
`./build/tests/infernix_linear_q8_a16_test --shape N K`. The default CTest invocation still covers
all registered Q8 geometries.

For a change confined to a newly supported BF16 geometry, use
`./build/tests/infernix_linear_bf16_a16_test --shape N K`. These cases use the common full-K FP64
oracle with exact BF16 weights, complete output checks for small N, route boundaries, changed-input
Graph replay, both public overloads, workspace domains, and preservation/guard checks. The small
control projections also cover terminal-K pulses and paired cancellation.

All Linear files use `ops/linear/linear_test_common.{h,cpp}` and the same
`ops/quantized_weight.h` fixture as the fused projection tests. The fixture produces the complete
packed GPU payload and exact-decodes the logical float rows used by the one
`cpu_linear_gemm_fp64()` reference. The reference performs naive double accumulation and never
reproduces a production route's activation quantization, staging, reduction tree, or BF16 output
rounding. Each activation compute path selects one centrally defined comparison tolerance for its
whole suite; private kernel, schedule, launcher, and T selection do not change it. Individual test
files call public `linear()` and contain no private selector, launcher, schedule, or kernel
assertions.

The Q8 suite includes `[2560,6144]`, `[6144,2560]`, `[10240,2560]`, `[12288,2560]`, and
`[16384,2560]`: full-output FP64 comparisons at T=1/4/8,
sampled-output checks at larger extents including 512/1024 and 129/1025, production boundaries,
changed-input Graph replay, both public overloads, permissive policies, input/weight preservation,
output guards, and valid/invalid workspace intervals.

The Linear, LinearAdd and LinearSwiGLU common `.cpp` implementations each compile once into a
test support library. Both those libraries and the Op test executables receive the oracle's
`-fno-fast-math` and `-ffp-contract=off` options on GNU/Clang C++ compilers.

Run the native Python suites with the project Python environment from the repository root
(`pytest.ini` lists them: `tests/artifact`, `tests/convert`, `tests/bench/ttft`, `tests/quality` and
the root `tests/test_*.py` files; it keeps collection out of `.claude/worktrees` and build trees):

```bash
python3 -m pytest
```

With `pytest-xdist` installed, `python3 -m pytest -n auto` runs them in parallel. The suites under
`tests/text` and `tests/models` drive built probe binaries and run through CTest.

The Python suites exercise conversion, encoded output and measurement tools without model inference.
The maintained environment uses Python 3.11 with the dependencies for those suites. C++ binding and Engine tests
cover consumption of their resulting representation.

Real-artifact tests are opt-in and carry the `real` label and `RUN_SERIAL` so CTest skips them
without their artifact environment variables and runs them alone when configured. Run directly
invoked GPU integration tests serially.

The Qwen4 (`qwen4`) artifact tests read `INFERNIX_QWEN4_ARTIFACT` (the first shard of a `.infernix`
artifact) and, when the n-gram volume or companion drafter is not beside it, `INFERNIX_QWEN4_NGRAM`
and `INFERNIX_QWEN4_DFLASH2`:

```bash
INFERNIX_QWEN4_ARTIFACT=$HOME/models/infernix/Qwen3.8-Flash-Next-recipeC-00001-of-00003.infernix \
INFERNIX_QWEN4_NGRAM=$HOME/models/infernix/Qwen3.8-Flash-Next-BF16.ngram \
  ctest --test-dir build -R "infernix_qwen4_.*real" --output-on-failure
```

They cover the forward pass against the FP64 reference (`infernix_qwen4_forward_real_test`),
workspace peak bounds (`infernix_qwen4_forward_work_peak_real_test`), causal scoring
(`infernix_qwen4_score_real_test`), the SSD tier's records (`infernix_qwen4_expert_store_real_test`),
the route trace (`infernix_qwen4_route_trace_real_test`), prefix-cache resume
(`infernix_qwen4_prefix_cache_real_test`), walk interleaving
(`infernix_qwen4_walk_interleave_real_test`), preemption and Replay recovery
(`infernix_qwen4_preemption_real_test`), sampled MTP drafts
(`infernix_qwen4_sampled_drafts_real_test`), companion DFlash2 drafting
(`infernix_qwen4_dflash2_real_test`), `/v1/decide` (`infernix_qwen4_decide_real_test`), and
recovery from a failed expert read (`infernix_qwen4_expert_fault_real_test`).

The GLM-5.3-Flash (`glm5_next`) artifact tests read `INFERNIX_GLM_ARTIFACT` (plus optional
`INFERNIX_GLM_DRAFT`, `INFERNIX_GLM_REFERENCE`, `INFERNIX_GLM_VISION_REFERENCE`, and
`GLM_TOKENIZER_RESOURCES`):

```bash
INFERNIX_GLM_ARTIFACT=$HOME/models/infernix/GLM-5.3-Flash-NVFP4.infernix \
  ctest --test-dir build -R "infernix_glm5_next_.*real" --output-on-failure
```

They cover load planning (`infernix_glm5_next_load_real_test`), forward and program validation
(`infernix_glm5_next_forward_real_test`, `infernix_glm5_next_program_real_test`), Engine greedy
generation, placement switching, DFlash2 drafting, and causal scoring
(`infernix_glm5_next_engine_real_test`), prefix-cache resume (`infernix_glm5_next_prefix_real_test`),
and multimodal vision (`infernix_glm5_next_vision_real_test`,
`infernix_glm5_next_vision_engine_real_test`).

The DeepSeek-V4.1-Flash (`deepseek_v41`) real-artifact smoke test
(`infernix_deepseek_v41_smoke_real_test`) reads `INFERNIX_DEEPSEEK_ARTIFACT` (plus optional
`INFERNIX_DEEPSEEK_ENGRAM` and `INFERNIX_DEEPSEEK_DRAFT`), checking concurrent greedy parity,
thinking mode, zero-token and chunk-grid prefix-cache resume, live placement-switch invariance,
golden tokens, and DSpark speculative parity. `infernix_deepseek_v41_tool_calls_test` runs in T0
without an artifact.

The multimodal wiring oracle (`infernix_qwen4_vision_oracle_real_test`) runs in two steps. The
CTest entry dumps the prepared media prompt's token ids, M-RoPE positions, Vision patches and patch
grid, plus the production route's first greedy tokens, into
`build/tests/vision_oracle_dump` (which it creates), checking only its own
invariants. The FP64 comparison itself is a separate step, `tools/flash_next/vision_oracle.py`,
which replays the same prompt through the independent FP64 reference; run it after the test exits
(the reference needs the host RAM the engine held):

```bash
INFERNIX_QWEN4_ARTIFACT=<path/to/modelopt-nvfp4.infernix> \
INFERNIX_QWEN4_NGRAM=$HOME/models/infernix/Qwen3.8-Flash-Next-BF16.ngram \
  ctest --test-dir build -R infernix_qwen4_vision_oracle_real_test --output-on-failure
.venv-convert/bin/python -m tools.flash_next.vision_oracle \
  --model <path/to/modelopt-checkpoint-with-bf16-ple> \
  --dump build/tests/vision_oracle_dump
```

The reference reads the checkpoint the artifact was converted from: the ModelOpt artifact's mixed
source directory (the ModelOpt experts with the BF16 PLE; the raw ModelOpt snapshot lacks its PLE
shards). The orcarouter export's packed expert layout is one the FP64 reference cannot read, so
the production artifact has no FP64 vision comparison of its own; both artifacts run the same
vision kernels.

Public-HTTP latency and output gaps are measured separately by the
[TTFT campaign](../tools/bench/ttft/README.md).

`python3 tests/models/qwen_common/test_tool_schema.py` checks the native Qwen grammar and decoder against
`jsonschema` (dependencies in `tests/text/requirements.txt`), including string pattern/Unicode-length
intersections. The JSON Schema oracle also covers finite-value filtering, reference/union siblings,
closed-object and positional-array intersections, draft-07 tuples, recursive conjunctions,
numeric endpoints and JSON publication rounding. HTTP parsing tests check schema-number precision
before protocol adapters serialize the schema.

`infernix_regex_choice_test` checks literal-set prefix masks and regex edge cases;
`python3 tests/text/test_regex_choice.py` compares regex membership with independent fullmatch semantics.
`infernix_grammar_test` and `infernix_json_schema_test` cover CPU language semantics.
`infernix_json_schema_oracle_test` compares supported schemas with the independent Python
`jsonschema` validator; install its dependency with
`python3 -m pip install -r tests/text/requirements.txt` in the selected test environment.
The sampling and speculative Op tests qualify masks against independent mathematical oracles.

The capability-evaluation coordinator has its own environment and unittest entry point:

```bash
PYTHONPATH=eval eval/.venv/bin/python -m unittest discover \
  -s eval/tests -p 'test_*.py'
```

Run the serving contract manually after starting a resident server in another terminal:

```bash
./build/apps/infernix-serve --config configs/Qwen3.8-Flash-Next.toml \
  --host 127.0.0.1 --port 18080 --vision
```

```bash
python3 -m tools.smoke.serve_contract \
  --base-url http://127.0.0.1:18080 --model qwen3.8-flash-next
```

This smoke check is intentionally not a CTest: it needs the real artifact, a supported GPU, and a
server process that remains alive while the client exercises OpenAI Responses/Chat, Anthropic,
state, streaming, and multimodal requests.

The thinking-preservation fixture starts and stops its own server, submits a fixed two-step tool
history, compares stripped and preserved closed-turn prompt lengths, and verifies compatible
prefix reuse, speculative execution, frontier bounds and Responses inheritance:

```bash
python3 tools/smoke/serve_thinking_preservation.py \
  --artifact out/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.infernix --backend mtp
```

The shared messages are in
[`fixtures/serve/qwen3_6_thinking_preservation.json`](fixtures/serve/qwen3_6_thinking_preservation.json).

## Start-up and correctness smoke test (T2)

`infernix_qwen4_smoke_real_test`, `infernix_glm5_next_smoke_real_test`, and
`infernix_deepseek_v41_smoke_real_test` start the public Engine in
process with production's options on the real artifacts and check start-up, concurrent speculative
generation (DFlash2 or DSpark), a prefix-cache resume, and an expert-placement switch, then
deterministic greedy tokens (without the drafter) against each family's `smoke_golden.txt` plus
placement-switch bit-exactness.
`make t2 [FAMILY=qwen4|glm5_next|deepseek_v41]` runs them with production's artifact paths; `make t2-record`
rewrites the golden tokens.

## What belongs here

A permanent test should protect one current risk, such as:

- exact artifact bytes, geometry, object binding, or conversion transform;
- a numerical operator contract with an independent oracle;
- model Frontend or Program frontier, prefix, MTP, or multimodal behavior;
- generated-token commit/stop/cancel consistency;
- public benchmark or OpenAI/Anthropic observable behavior;
- a reproduced supported bug.

Performance-only assertions belong in benchmarks and profiler review. Source scans,
implementation-shape assertions, trivial getters/configuration, retired command surfaces, and
broad additions without a concrete regression risk do not belong in the permanent suite.

## DFlash2 Engine integration

`infernix_qwen4_dflash2_real_test` (`INFERNIX_QWEN4_ARTIFACT`, `INFERNIX_QWEN4_DFLASH2`) and
`infernix_glm5_next_engine_real_test` (`INFERNIX_GLM_ARTIFACT`, `INFERNIX_GLM_DRAFT`) exercise
companion DFlash2 drafting through the public Engine, including greedy parity, concurrent requests,
prefix-cache resume, and sampling distribution checks. Individual Op suites remain the numerical and
state-transition oracle; Engine fixtures do not define bit parity across arbitrary floating-point
routes.
