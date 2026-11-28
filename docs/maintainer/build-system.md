# Build system

ninferpro builds from its source tree with CMake 3.28+ and C++/CUDA 20.
The supported architecture is `sm_120a` (`CMAKE_CUDA_ARCHITECTURES=120a-real` by default for
cubin-only fatbins; pass `120a` explicitly if embedded PTX is needed); CUDA 13.4 is the validated
development toolkit.
Product commands and prerequisites are in the
[README](../../README.md#build); test and measurement workflows live in
[tests](../../tests/README.md) and [benchmarks](../../bench/README.md).

## Configuration

The root `CMakeLists.txt` owns language/toolchain constraints, build options and top-level
composition. Architecture selection and validation happen before `project()` detects CUDA.
The default configuration is Release. Under Ninja, static builds serialize links through the
single-slot `infernix_link` pool; shared builds (`INFERNIX_SHARED_LIBS`) allow up to four
concurrent light links in `infernix_link` while serializing `infernix_ops` and
`infernix_model_runtime` in `infernix_heavy_link`. Compilation uses the build command's parallelism.

| Cache option | Default | Scope |
|---|---|---|
| `INFERNIX_BUILD_APPS` | ON | CLI, HTTP server and perplexity evaluator |
| `BUILD_TESTING` | OFF | C++ tests and registered Python interoperability tests |
| `INFERNIX_BUILD_BENCHMARKS` | OFF | Op, model, Engine and context-cost benchmarks |
| `INFERNIX_SHARED_LIBS` | AUTO | `AUTO` builds internal and vendored libraries as shared `.so` objects under `build/lib/` on Unix when tests or benchmarks are enabled (`CMAKE_POSITION_INDEPENDENT_CODE ON`, `CMAKE_LINK_DEPENDS_NO_SHARED ON`), and static archives for `release` and Windows; `ON`/`OFF` overrides (`ON` is unsupported on Windows) |

Apps or tests enable the internal product support components: media acquisition, prompt input,
logging and serving. This is one derived condition, not a separate user option. FFmpeg belongs
to model media decoding and remains required when apps are disabled. Curl and spdlog are needed
only for product support. A Python 3 interpreter is found when tests are configured. The larger Python
pytest suites and conversion/evaluation scripts run separately from CMake and CTest.

CUDA 13.4 and Python 3.11 describe the maintained environment, not configuration version gates.
CMake also discovers FFmpeg without imposing library version floors. Actual language/API support
is exercised by compilation and tests. The libcurl 7.85 minimum has a concrete API basis:
media acquisition uses `CURLOPT_PROTOCOLS_STR` and `CURLOPT_REDIR_PROTOCOLS_STR`, introduced in
[that release](https://curl.se/libcurl/c/CURLOPT_PROTOCOLS_STR.html).

The checked-in `CMakePresets.json` provides:

- `release`: Release product binaries, tests and benchmarks disabled;
- `dev`: Release products, tests and benchmarks enabled;
- matching build presets and a `dev` test preset with failure output enabled.

Both configure presets use `build/`. Switching between them explicitly resets all three build
options; it does not create independent build trees. Build with `cmake --build build -j`.
For a separate configuration, override the binary directory with `-B build-<name>` and use that
directory in subsequent build/test commands.

Keep machine paths in the ignored `CMakeUserPresets.json`. For example, replacing the interpreter
placeholder with the interpreter from the selected environment:

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "local",
      "inherits": "dev",
      "cacheVariables": {
        "Python3_EXECUTABLE": "/path/to/python3"
      }
    }
  ]
}
```

Configure that environment with `cmake --preset local`. Compiler paths may also be supplied here;
changing compilers requires a fresh build directory. There is no tools option, installed SDK,
package export or configure-time dependency download.

## Targets and dependencies

`cmake/Dependencies.cmake` discovers system CUDA, Threads, FFmpeg and conditional curl, and
exposes the repository-pinned JSON/HTTP headers and conditional spdlog library. External include
requirements follow their consuming targets. `cmake/InfernixTargets.cmake` provides private
project includes and the non-RDC CUDA archive policy.

`src/CMakeLists.txt` explicitly enters the component directories. Each component's
`CMakeLists.txt` owns its targets, dependency visibility and compile properties:

| Component | Targets |
|---|---|
| `core/` | `infernix_core` |
| `artifact/` | `infernix_artifact` |
| `text/` | `infernix_text`, including bundled utf8proc C source |
| `media/` | `infernix_media_decode` |
| `ops/` | `infernix_ops` |
| `models/` | `infernix_model_loading`, `infernix_model_runtime`, `infernix_offload` |
| `runtime/` | `infernix_runtime_support`, `infernix_engine` and its `infernix::engine` alias |
| `product/` | media acquisition, prompt input and logging libraries |
| `serve/` | `infernix_serve` |

Component declaration order is not the execution dependency graph: CMake resolves named target
links during generation. Model runtime can refer to the runtime support target declared later;
support links core, while Engine links model runtime. The ownership and dependency contracts are
defined by [Engine architecture](engine-architecture.md) and [Op development](op-development.md).

## Explicit source ownership

Small components list their sources directly. Larger components include local `sources.cmake`
manifests which use `target_sources(<owner> PRIVATE ...)`. Included manifests anchor file paths
with `CMAKE_CURRENT_LIST_DIR`; `include()` does not change `CMAKE_CURRENT_SOURCE_DIR`.

- Every implementation under `src/` has one target owner and one explicit registration.
- Ops register simple horizontal implementations in `basic_sources.cmake` and larger semantic
  families in their own manifests. A family also registers its files under `wrapper/`.
- Linear includes one manifest for each of BF16, FP8, NVFP4, Q4, Q5, Q6 and Q8 covering the shared
  launch templates, the general fallback and the dispatch. The tuned shape instantiations are
  family-owned: each family's one `shapes/sources.cmake` manifest lists every dtype's shape
  filenames and `<dtype>_shapes.cpp` extern tables — the `shapes/<dtype>/` directories hold only
  the translation units — and compiles them into `infernix_ops` (the launch templates live there);
  the format's dispatch declares the family tables and scans them.
- Models separate loading, instance, options, execution and Program source lists per family while
  retaining the distinct immutable-loading and mutable-runtime targets; the shared Qwen frontend
  (`qwen_common`) joins those same two targets, and the shared expert-offload tier (`offload/`)
  builds the host-only `infernix_offload`, linked PUBLIC by model loading and runtime.
  Checkpoints/recipes do not define additional compile owners.
- Runtime support compiles the shared, family-neutral engine sources directly, including the
  artifact-free option checks and defaults (`engine/engine_options.cpp`); the Engine library
  itself is `engine.cpp` plus `contract/sampling.cpp` only, and the family instances live in the
  model layer.
- New files require an explicit manifest edit. New families require an explicit parent include.
  There is no recursive glob, directory discovery or generated shape/dispatch registry.

Adding a source manifest does not require another library. Add a target only for a meaningful
dependency, reuse or compilation boundary. Shape semantics, supported domains and finite
dispatch remain in C++; CMake only selects translation units.

## CUDA compilation boundaries

CUDA separable compilation (RDC) is banned across the repository: `infernix_cuda_archive` sets
`CUDA_SEPARABLE_COMPILATION OFF` and `CUDA_RESOLVE_DEVICE_SYMBOLS OFF` on both `infernix_core` and
`infernix_ops`, and both retain `-lineinfo`.

- Every `.cu` translation unit must be self-contained: share device helpers via
  `__device__ __forceinline__` and small read-only tables via TU-local `static __device__`
  definitions in `.cuh` headers (never `extern __device__` or cross-TU device calls).
- Keeping RDC disabled eliminates the single-threaded `nvcc -dlink` bottleneck and `__nv_relfatbin`
  bloat, allows `ptxas` full whole-kernel register allocation, and preserves `setmaxnreg` register
  transfers for warp-specialized SM120a kernels directly inside `infernix_ops`.
- Default `CMAKE_CUDA_ARCHITECTURES=120a-real` emits `sm_120a` cubins without redundant
  `compute_120a` PTX (architecture-specific `120a` PTX cannot forward-JIT to another SM); pass
  `-DCMAKE_CUDA_ARCHITECTURES=120a` when embedded PTX is needed for inspection.

Source-list maintenance must preserve language, architecture, non-RDC compilation and numerical
compiler options. Splitting a manifest does not reduce kernel instantiation work or justify
combining shape translation units or enabling unity builds.

## Consumers and verification

`apps/CMakeLists.txt` explicitly defines the three product executables. Tests and benchmarks
include their domain registrations without creating new CMake subdirectories, preserving
`build/tests/`, `build/bench/` and CTest working directories. The helpers are local to those
consumers. Tests explicitly name their linked libraries; public-header and pure-host checks keep
their isolated include/link requirements.

Linear, LinearAdd and LinearSwiGLU reuse compiled test support libraries. Oracle options apply
to those libraries themselves as well as the test executables. Test variants, skip return codes,
interop commands and special linker options belong with the affected registrations.

For build-organization changes, compare configured target/source ownership, compile flags,
device links and CTest commands/properties; check the relevant option combinations, build the
affected targets and run their behavioral tests. A shape-source edit should rebuild its own
translation unit plus necessary downstream links. Build-time or inference-speed claims require
measurements at that scope.
