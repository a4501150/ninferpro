# ninferpro tools

`tools/` contains artifact conversion and inspection, benchmark orchestration, and serving smoke
checks. To download and run an existing artifact, start with the [project README](../README.md).
To build your own weights, use the [weight conversion guide](../docs/weight-conversion.md).

Run commands from the repository root with a Python environment containing the dependencies
for the selected tool. The maintained environment uses Python 3.11.

Python tools are independent of CMake; there is no `INFERNIX_BUILD_TOOLS` option. The C++ tool
(`monitor/`) is a CMake target of the apps.

## Task index

| Task | Location |
|---|---|
| Convert weights with an official or custom recipe | [`convert/`](convert/); [user guide](../docs/weight-conversion.md) |
| Inspect artifact metadata and objects | [`artifact/inspect.py`](artifact/inspect.py) |
| Run benchmark matrices | [`bench/`](bench/README.md) |
| Measure external Serve TTFT | [`bench/ttft/`](bench/ttft/README.md) |
| Exercise a resident HTTP server | [`smoke/serve_contract.py`](smoke/serve_contract.py) |
| Manage and monitor `infernix-serve`: live GPU/host telemetry, decode/prefill speed, expert placement and Gaming reserve preset, finished requests, logs, and native TOML-profile Load/Switch/Unload | C++ target `infernix-monitor` (built with the apps); [`monitor/`](monitor/README.md) |
| Exercise thinking preservation through a managed server | [`smoke/serve_thinking_preservation.py`](smoke/serve_thinking_preservation.py) |
| Check that no CUDA kernel's per-thread stack or local memory (register spills, local arrays) grew past the recorded allow-list; record a reviewed change | `python tools/cuda_stack/check_cuda_stack.py check\|update BINARY...`; [`cuda_stack/`](cuda_stack/check_cuda_stack.py); CTest `infernix_cuda_stack_check` |
| Profile a family's decode: per-kernel round time, round time against context, where a decode step's time goes | `make t1 PROFILE=1`, `make t1 SWEEP=1`, `make t2-bench PROFILE=1`; [`tiers/`](tiers/); [contract](../docs/maintainer/round-bench.md) |
| Measure the physical HBM read/copy ceiling | [`hbm_bandwidth_probe.cu`](hbm_bandwidth_probe.cu); [build command](#standalone-hbm-probe) |
| Replay Qwen3.8-Flash-Next routing traces through VRAM expert-cache policies (needs numpy) | `python -m tools.expert_cache_replay.replay TRACE_DIR`; [`expert_cache_replay/`](expert_cache_replay/replay.py) |
| Replay engine-captured route traces through the VRAM / RAM / SSD expert tiers: RAM policies, modes, priors, demotion allowance, prefill reserve, prompt seeding (`--prompt-seeds`; needs numpy) | `python tools/expert_cache_replay/host_tier.py TRACE [--validate]`; [`expert_cache_replay/host_tier.py`](expert_cache_replay/host_tier.py); traces from `infernix_qwen4_route_trace_real_test` or `infernix-serve --route-trace FILE` |
| Record Qwen3.8-Flash-Next checkpoint facts for design M0 (scale shapes, gate/up `input_scale` sharing, MTP and n-gram forms, bytes per class) | `python -m tools.flash_next.inspect_checkpoint CHECKPOINT [--json FILE]`; [`flash_next/`](flash_next/inspect_checkpoint.py) |
| Compare the Flash-Next A4 activation quantizer with ModelOpt's (runs ModelOpt's kernel when CUDA and `nvidia-modelopt` are present) | `python -m tools.flash_next.a4_reference [--activations FILE...]`; [`flash_next/`](flash_next/a4_reference.py) |
| Regenerate or check the VQ2 KV-cache codebook (needs numpy) | `python -m tools.kv_codebook.make_vq2_codebook [--check]`; [`kv_codebook/`](kv_codebook/make_vq2_codebook.py) |

## Standalone HBM probe

This maintainer probe has an explicit standalone CUDA build, independent of the CMake benchmark
targets. Build it with the project's CUDA toolkit and run it from the repository root:

```bash
mkdir -p build
nvcc -O3 -std=c++17 -arch=sm_120a tools/hbm_bandwidth_probe.cu \
  -o build/hbm_bandwidth_probe
./build/hbm_bandwidth_probe
```

## Artifact workflow

The common converter reads selected local sources and writes a `.infernix` (or `.ninfer`) artifact
plus its `.conversion.json` report. These examples include the optional weights used by the
official artifacts. The input paths are placeholders for local checkpoint checkouts:

```bash
python3 -m tools.convert \
  --model /path/to/GLM-5.3-Flash-Uncensored-NVFP4 \
  --recipe glm5_3_flash_nvfp4_orcarouter --components text,vision,mtp --proposal \
  --name glm-5.3-flash \
  --out out/GLM-5.3-Flash-Uncensored-NVFP4-Infernix.infernix

python3 -m tools.convert \
  --model /path/to/DeepSeek-V4.1-Flash-2.5bpw \
  --engram-dir /path/to/DeepSeek-V4.1-Flash-Engram \
  --recipe deepseek_v41_exl3 --components text --device cpu \
  --name deepseek-v4.1-flash-2.5bpw \
  --out out/DeepSeek-V4.1-Flash-2.5bpw.infernix

python3 -m tools.convert \
  --model /path/to/DeepSeek-V4.1-Flash-2.5bpw \
  --recipe deepseek_v41_dspark --components dspark --device cpu \
  --name deepseek-v4.1-flash-2.5bpw-dspark \
  --out out/DeepSeek-V4.1-Flash-2.5bpw.dspark.infernix

python3 -m tools.convert \
  --model /path/to/Qwen3.8-Flash-Next-Uncensored-NVFP4 \
  --recipe qwen3_8_flash_next_nvfp4_orcarouter --components text,vision,mtp --proposal \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --name qwen3.8-flash-next \
  --out out/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.infernix

python3 -m tools.convert \
  --model /path/to/Qwen4-35B-A3B \
  --recipe qwen4_35b_a3b_q8 --components text,vision,mtp --proposal \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --name qwen4-35b-a3b \
  --out out/Qwen4-35B-A3B-Q8-Infernix.infernix
```

Inspect a result:

```bash
python3 -m tools.artifact.inspect out/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.infernix --objects
```

Recipes, mixed sources, custom methods, resources and sharding are described in the
[conversion guide](../docs/weight-conversion.md). Numeric formats, layouts and framing are defined
by the references linked from the [documentation map](../docs/README.md).

## Benchmark orchestration

`tools/bench/run_infernix_bench_matrix.py` builds and runs the public-Engine benchmark matrix and
writes ignored local reports below `profiles/bench/`:

```bash
python3 tools/bench/run_infernix_bench_matrix.py --preset core --dry-run
python3 tools/bench/run_infernix_bench_matrix.py --preset core
```

See [`tools/bench/README.md`](bench/README.md) and [`bench/README.md`](../bench/README.md) for the
orchestrator and executable contracts.

For request-arrival latency, use the external TTFT benchmark harness. Its measurement
runner remains an external-only HTTP client; the separate controller owns Serve lifecycle and
artifacts. See [`tools/bench/ttft/README.md`](bench/ttft/README.md).

## Serving smoke

After starting `infernix-serve` in another terminal:

```bash
python3 -m tools.smoke.serve_contract \
  --base-url http://127.0.0.1:18080 \
  --model qwen3.8-flash-next
```

The client exercises OpenAI, Anthropic, streaming, usage, multimodal, and tool-call response
surfaces against the resident process.

For typed rewrite-checkpoint and thinking-history behavior, the managed smoke script launches a
real server and consumes the repository fixture:

```bash
python3 tools/smoke/serve_thinking_preservation.py \
  --artifact out/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.infernix --backend mtp
```
