# ninferpro

A standalone C++/CUDA inference engine for **GLM-5.3-Flash** (default) and **Qwen3.8-Flash-Next**
on one Blackwell GPU (`sm_120a`), with three-tier routed expert placement across VRAM, RAM, and
SSD. Derived from [Infernix](https://github.com/Wallawalla47/Infernix) (itself derived from
[NInfer](https://github.com/Neroued/ninfer)); see [Credits](#credits).

Tuned on one RTX PRO 6000 Blackwell (96 GB, PCIe Gen5 x16, Linux) while keeping smaller-card paths
working. Binaries keep their Infernix names (`infernix-serve`, `infernix-monitor`, `infernix`,
`infernix-perplexity`).

## Key capabilities

- **GLM-5.3-Flash (`glm5_next`, default)** ([guide](docs/glm5_3-flash.md),
  [design](docs/maintainer/glm5_3-flash-design.md)): Kimi Delta Attention (KDA), sparse MLA with a
  1M-capable pooled DSA indexer, mHC, NVFP4 W4A16 or GGUF K-quant (`Q4_K`/`Q3_K`/`Q2_K`) routed
  experts on the shared three-tier offload runtime, online per-batch DFlash2 drafting
  (`--draft-tokens auto`), incremental KV reservation with pause/Replay over a unified fixed KV
  pool (`6 × 524K` sharing a 1M-token INT8 pool), centralized 3-tier prefix cache (idle-lane GPU +
  auto-sized Host RAM + optional cuFile Disk), stepped beside-decode prefill/vision, and `--vision`
  image/video input.
- **Qwen3.8-Flash-Next (`qwen4_exp`)** ([guide](docs/qwen3_8-flash-next.md),
  [design](docs/maintainer/qwen3_8-flash-next-design.md)): NVFP4 (recipes A–C), IQ3_S GGUF, and
  FP8 checkpoints; PLE n-gram volumes; QSA with YaRN up to 1M; construction-exact recipe C;
  batched DFlash2 drafting with online cost fit; prefill beside decode (mixed rounds); shared
  centralized 3-tier prefix cache with optional cuFile Disk tier (`--prefix-cache-disk`); and
  `--vision`.
- **Shared three-tier expert placement** ([guide](docs/expert-placement.md),
  [design](docs/maintainer/moe-offload-design.md)): `--experts vram=...,ram=...[,ssd=...]` or
  `--expert-placement FILE`, live switching via `POST /admin/expert-placement` while requests keep
  running, adaptive LFRU-Blend swapping inside the requested counts, and client-side reserve
  policies in `infernix-monitor`.
- **Centralized 3-tier prefix cache & zero-token resume** ([spec](docs/maintainer/hybrid-prefix-cache-spec.md)):
  shared across `glm5_next` and `qwen4_exp` (`src/models/common/prefix/`), combining Tier 1 VRAM
  KV pages plus zero-extra-VRAM idle-lane GPU snapshot residency (preserving shared `Boundary`
  system prompts) with Tier 2 independently toggleable pinned Host RAM and persistent Linux cuFile
  SSD backing under GDSF eviction, chunk/ladder taps, tail snapshots, and value-gated prompt-end
  capture so exact repeats regenerate their first token with zero prefill.
- **Serving & tool calls** ([serving guide](docs/serving.md)): OpenAI Chat Completions, OpenAI
  Responses, Anthropic Messages, `--served-model-name` aliases, `--tolerant-tool-calls`, and
  grammar enforcement preventing unquoted tool openers inside reasoning or Markdown code blocks.

## Measured

RTX PRO 6000 Blackwell, Linux, `make t3` (`bench/t3/bench_infernix.py`) and `make t3-frontier`
(`bench/t3/bench_infernix_frontier.py`), live runtime switches in one boot, speeds from server logs
([Performance](docs/performance.md)):

- **GLM-5.3-Flash** (commit `a894e68a7`, 2026-12-02; DFlash2 `auto`, INT8 KV, 6 lanes × 524K over 1M unified KV pool, `--vision`;
  full four-split tables and agentic frontier in
  [GLM-5.3-Flash design §1](docs/maintainer/glm5_3-flash-design.md#1-status-and-measured-performance)):
  - NVFP4 `vram=39%,ram=61%` (89.4 GiB VRAM): 51 tok/s short C1, 45 tok/s at 30K, 5,820 tok/s 30K prefill, 64–65 tok/s C6 agg; agentic frontier (C1–C6): 79.5–84.5% cache hit, SLA pick C1 (37.8 med / 28.9 p10 tok/s/user, 36.4 total; peak 41.8 total at C4).
  - GSQ-Q4 `vram=59%,ram=41%` (90.4 GiB VRAM): 98 tok/s short C1, 91–93 tok/s at 30K, 4,560 tok/s 30K prefill, 151 tok/s C6 agg; agentic frontier (C1–C6): 78.9–84.1% cache hit, SLA pick C6 (45.4 med / 30.5 p10 tok/s/user, 85.2 total, 1.99 s p50 TTFT).
- **Qwen3.8-Flash-Next** (2026-12-02; orcarouter recipe C NVFP4, BF16 n-gram volume, DFlash2 `auto`, FP8 KV,
  6 lanes × 262K, `--vision`):

| Placement | VRAM / RAM / SSD experts | Process VRAM, GiB (experts / KV / other) | Process RAM | Decode, 1 req | Decode at 30K | Prefill, 30K | 6 reqs, total |
|---|---|---|---|---:|---:|---:|---:|
| `vram=100%` | 24,576 / 0 / 0 | 90.2 (63.3 / 19.3 / 7.6) | 11.3 GiB | 418 | 334 | 12,900 | 584 |
| `vram=65%,ram=15%,ssd=20%`\* | 15,974 / 3,658 / 4,944 | 68.1 (41.2 / 19.3 / 7.7) | 22.5 GiB | 211 | 211 | 9,860 | 409 |
| `vram=50%,ram=50%` | 12,288 / 12,213 / 75 | 58.7 (31.7 / 19.3 / 7.7) | 44.8 GiB | 280 | 249 | 8,070 | 477 |
| `vram=50%,ram=0%,ssd=50%` | 12,288 / 0 / 12,288 | 58.7 (31.7 / 19.3 / 7.7) | 28.0 GiB | 63 | 54 | 4,240 | 158 |

Switching back to `vram=100%` measured 429 / 346 / 12,800 / 588 (switches take 0.5–4.6 s).
\*Flagged `DISTURBED` by `bench_infernix.py`: after `prefill30k` sweeps cold SSD experts, measured
`short_C1` (211 tok/s) runs slower than the fresh post-switch warm pass (270 tok/s) at equal
acceptance. Agentic frontier (`vram=100%`, C1–C6, 120 s/level, 0 errors): 88.9–91.9% cache hit,
0.17–0.22 s p50 TTFT, SLA pick C4 (369.6 total tok/s at 182.5 med / 137.8 p10 tok/s/user; C1 352.9
med / 315.2 p10 tok/s/user; C2 327.7 total at 236.6 tok/s/user; C6 282.6 total at 193.4 med / 77.4
p10 tok/s/user).

## Build

Ubuntu with CUDA 13.4, CMake 3.28+, C++20 compiler, Ninja, `pkg-config`, FFmpeg, and libcurl:

```bash
sudo apt-get install -y build-essential cmake ninja-build pkg-config \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libcurl4-openssl-dev
export CPATH=/usr/local/cuda-13.4/include   # plain C++ test targets need CUDA headers
cmake --preset dev
cmake --build build -j8 --target infernix-serve   # just the server
cmake --build build -j8                           # everything, tests and benchmarks included
```

The `dev` preset builds optimized release code plus tests and benchmarks using shared internal
libraries (`INFERNIX_SHARED_LIBS=AUTO`), non-RDC CUDA, and cubin-only `sm_120a` (`120a-real`).
Cap memory on parallel nvcc builds (see [AGENTS.md](AGENTS.md#local-operations)).

## Models

Convert Hugging Face checkpoints with Python 3.11 (see [Weight conversion](docs/weight-conversion.md),
[GLM-5.3-Flash](docs/glm5_3-flash.md#convert), and [Qwen3.8-Flash-Next](docs/qwen3_8-flash-next.md#convert)):

```bash
# GLM-5.3-Flash NVFP4 (default profile) + DFlash2 drafter
python -m tools.convert --model <orcarouter GLM-5.3-Flash NVFP4 checkpoint> \
  --recipe glm5_3_flash_nvfp4_orcarouter --components text,vision --device cpu \
  --name GLM-5.3-Flash-Uncensored-NVFP4-Infernix \
  --out GLM-5.3-Flash-Uncensored-NVFP4-Infernix.infernix
python -m tools.convert --model <orcarouter GLM-5.3-Flash NVFP4 checkpoint> \
  --source dflash2=<GLM-5.3-Flash DFlash2 checkpoint> \
  --components dflash2 --recipe glm5_3_flash_dflash2 --device cpu \
  --name GLM-5.3-Flash-DFlash2-Infernix --out GLM-5.3-Flash-DFlash2-Infernix.infernix

# Qwen3.8-Flash-Next NVFP4 (recipe C) + BF16 n-gram volume + DFlash2 drafter
python -m tools.convert --model <orcarouter Qwen3.8-Flash-Next NVFP4 checkpoint> \
  --recipe qwen3_8_flash_next_nvfp4_orcarouter --components text,vision,mtp --proposal \
  --device cpu --name Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --out Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.infernix \
  --ngram-out Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix.ngram
python -m tools.flash_next.ngram_bf16 --model <orcarouter Qwen3.8-Flash-Next NVFP4 checkpoint> \
  --out Qwen3.8-Flash-Next-BF16.ngram
python -m tools.convert --model <orcarouter Qwen3.8-Flash-Next NVFP4 checkpoint> \
  --source dflash2=<incoai/Qwen3.8-Flash-Next-DFlash2 checkpoint> \
  --components dflash2 --recipe qwen3_8_flash_next_dflash2 --device cpu \
  --name Qwen3.8-Flash-Next-DFlash2-Infernix --out Qwen3.8-Flash-Next-DFlash2-Infernix.infernix
```

## Serve

Run `infernix-serve` with a checked-in profile under `configs/` (`GLM-5.3-Flash.toml`,
`GLM-5.3-Flash-GSQ.toml`, `Qwen3.8-Flash-Next.toml`), or manage it through `infernix-monitor`
(web UI on `http://127.0.0.1:8090`, model switching, full unload to 0 VRAM, reserve presets):

```bash
build/apps/infernix-serve --config configs/GLM-5.3-Flash.toml

build/apps/infernix-monitor --daemon          # starts idle (0 VRAM)
build/apps/infernix-monitor load              # loads default profile (GLM-5.3-Flash) on :8000
build/apps/infernix-monitor load GLM-5.3-Flash-GSQ
build/apps/infernix-monitor placement --gaming
build/apps/infernix-monitor unload            # 0 VRAM
```

## Expert placement

```bash
curl -s localhost:8000/admin/expert-placement
curl -s -X POST 'localhost:8000/admin/expert-placement?dry_run=1' -d '{"vram":"50%","ram":"50%"}'
curl -s -X POST localhost:8000/admin/expert-placement -d '{"vram":"50%","ram":"50%"}'
```

Full startup flags, runtime switch rules, SSD tier, and client reserve policy:
[Expert placement](docs/expert-placement.md) and [`infernix-monitor`](tools/monitor/README.md).

## Documentation

Start at the [documentation map](docs/README.md). Contributor and agent rules live in
[AGENTS.md](AGENTS.md).

## Credits

ninferpro starts from Infernix commit `accbd1e3` (formerly `7dbe99a`) by
[Wallawalla47](https://github.com/Wallawalla47), derived from
[NInfer](https://github.com/Neroued/ninfer) by [Neroued](https://github.com/Neroued) (which
credits [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors). [NOTICE](NOTICE)
records provenance and changes made here.

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). Third-party components keep
their own licenses ([third_party](third_party),
[third-party notices](packaging/windows/THIRD_PARTY_NOTICES.md)).
