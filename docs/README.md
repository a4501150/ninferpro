# ninferpro documentation

Start with the [project README](../README.md) to build ninferpro, convert an artifact, and run the
CLI, HTTP server, or `infernix-monitor`. The executable `--help` output is the exact source for
command-line spelling and defaults.

## User guides

### Shared guides

| Document | Purpose |
|---|---|
| [CLI](cli.md) | text, chat history, image/video input, sampling, speculation, and common runtime options |
| [HTTP serving](serving.md) | OpenAI Responses/Chat Completions, Anthropic Messages, streaming, token counting, auth, tool calls, metrics, and server options |
| [Expert placement](expert-placement.md) | shared three-tier VRAM/RAM/SSD placement (`--experts`, `--expert-placement`, `/admin/expert-placement`), RAM/SSD tiers, `--expert-stripe`, VRAM/RAM budgets, and `infernix-monitor` policy |
| [Weight conversion](weight-conversion.md) | official recipes, GGUF/safetensors sources, quantization methods, companion artifacts, and inspection |
| [N-gram copy proposals](ngram.md) | copy acceleration alongside MTP, DFlash, or DFlash2 at any concurrency |
| [Perplexity](perplexity.md) | fixed-corpus and custom-text causal perplexity and comparison rules |
| [Performance](performance.md) | RTX PRO 6000 T3 serving benchmarks (`make t3`, `make t3-frontier`) and workload definitions |
| [CLI examples](../examples/cli/) | committed text, multimodal, thinking, long-decode, and long-context inputs |

### Model guides

| Document | Purpose |
|---|---|
| [GLM-5.3-Flash](glm5_3-flash.md) | **default model**: NVFP4 and GSQ-Q4 GGUF conversion, 6 × 524K over 1M unified INT8 KV, centralized 3-tier prefix cache (GPU idle-lane + Host RAM + optional Disk), online multi-row DFlash2, vision, and T3/frontier performance |
| [DeepSeek-V4.1-Flash](deepseek-v4_1-flash.md) | EXL3 2.5 bpw trellis conversion + Engram FP8 volume + DSpark 3.0 bpw companion drafter, 6 × 524K over 1M unified native-FP4 KV, bit-packed DSA indexer mask, centralized 3-tier prefix cache, pure GPU + PCIe Gen5 staging, and T3 performance |
| [Qwen3.8-Flash-Next](qwen3_8-flash-next.md) | NVFP4 (recipes A–C), IQ3_S GGUF, and FP8 conversion; PLE n-gram volumes; YaRN; centralized 3-tier prefix cache with optional Disk tier; DFlash2/MTP |

## Repository-local guides

- [Benchmarks](../bench/README.md)
- [Tests](../tests/README.md)
- [Tools](../tools/README.md) and [`infernix-monitor`](../tools/monitor/README.md)
- [Capability evaluation](../eval/README.md)

## Maintainer references

Active references under [`maintainer/`](maintainer/) separate **shared mechanisms** from
**model-family specifications**. [Engine architecture](maintainer/engine-architecture.md) is the
top-level authority.

### Shared architecture, runtime, and ops

| Document | Responsibility |
|---|---|
| [Engine architecture](maintainer/engine-architecture.md) | model/config/weight ownership, loading-to-execution flow, requests, scheduling, transactions, and graphs |
| [Build system](maintainer/build-system.md) | CMake targets, explicit source ownership, CUDA non-RDC boundaries, presets, and developer configuration |
| [Artifact container](maintainer/artifact-container.md) | v3 directory, objects, logical bindings, Uses, resources, and file framing/sharding |
| [Numeric formats](maintainer/tensor-formats.md) | represented values, codes/scales, conversion arithmetic, and numerical interpretation |
| [Storage layouts](maintainer/storage-layouts.md) | packing, plane offsets, padding, encoded sizes, and view addressing |
| [Offloaded MoE design](maintainer/moe-offload-design.md) | shared offload tier: expert banks, VRAM residency (LFRU-Blend), frame leases (including shared vision weight streaming), RAM/SSD tiers, placement switching, CPU expert engine, and family checklist |
| [DFlash and DFlash2](maintainer/dflash.md) | shared drafter mathematics, dynamic convolution, candidate selector, context rings, calibrated auto length, and family geometry table |
| [DFlash2 tree verification](maintainer/tree-verification.md) | per-round lattice draft trees, exact tree acceptance, automatic tree widths, and path compaction |
| [Constrained decoding](maintainer/constrained-decoding.md) | GBNF/JSON/choice/regex, tool policies, masks, speculative transactions, and observations |
| [Resource scheduling and context cache](maintainer/resource-scheduling-and-context-cache.md) | incremental KV reservation, admission permits, preemption, and Replay recovery |
| [Hybrid prefix cache](maintainer/hybrid-prefix-cache-spec.md) | shared prefix tree, sparse snapshots, Device/Host/Disk copy states and eviction rules, tap planning, queue holds, and family binding summary |
| [Paged KV context store](maintainer/paged-kv-cache.md) | typed pools, pages, replicas, address spaces, reservations, and consumer views |
| [ReplaySSM GDN](maintainer/replayssm-gdn.md) | raw transition records and faithful commitment of verified state prefixes |
| [Op development](maintainer/op-development.md) | semantic boundaries, source ownership, FP32/FP64 oracle qualification, and performance evidence |
| [Model-level numerical quality](maintainer/model-quality.md) | rounding noise at model scale, centralized verification model (Op oracles, T1/T2, perplexity), and recorded quality comparisons |
| [Operational logging](maintainer/logging.md) | log ownership, presentation, severity, and data policy |
| [Decode profiling tiers](maintainer/round-bench.md) | per-family T1/T2 contract: round-bench options, speed-of-light byte model, and decode-step profiling |
| [Linear benchmark](maintainer/linear-benchmark.md) | pure Linear measurement, metrics, and suites |
| [Linear tuning and reports](maintainer/linear-tuning.md) | tuning ranges, dispatch tradeoffs, and performance report format |

### Model-family specifications

| Document | Responsibility |
|---|---|
| [GLM-5.3-Flash design](maintainer/glm5_3-flash-design.md) | `glm5_next` (`configs/GLM-5.3-Flash*.toml`): KDA, sparse MLA + 1M pooled DSA indexer, mHC, NVFP4/GGUF K-quant experts, online multi-row DFlash2 `auto`, incremental KV + pause/Replay, centralized 3-tier prefix cache (idle-lane GPU + Host RAM + optional Disk), stepped vision/prefill, and T3/frontier results |
| [Qwen4 family design](maintainer/qwen3_8-flash-next-design.md) | `qwen4` (`configs/Qwen3.8-Flash-Next.toml`, Qwen3.8-Flash-Next and Qwen4-35B-A3B): NVFP4 W4A4/W4A16, Q8 (`GGML_Q8_0`), IQ3_S GGUF, FP8 experts, PLE n-gram volume, QSA + YaRN, unified production route with INT8 KV, MTP/DFlash2 (including causal DFlash2), mixed rounds, Disk prefix tier, and vision |

[`model-cards/`](../model-cards/) holds versioned Hugging Face model card sources.
[`RESEARCH_NOTES.md`](../RESEARCH_NOTES.md) retains historical kernel-tuning provenance cited by
`src/models/*/shapes/*.cu`.
