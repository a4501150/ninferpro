# ninferpro

A standalone C++/CUDA inference engine for **GLM-5.3-Flash** (default), **DeepSeek-V4.1-Flash**,
and **Qwen3.8-Flash-Next** on one Blackwell GPU (`sm_120a`), with three-tier routed expert
placement across VRAM, RAM, and SSD. Derived from [Infernix](https://github.com/Wallawalla47/Infernix) (itself derived from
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
  pinned Host RAM + optional cuFile Disk), stepped beside-decode prefill/vision, and `--vision`
  image/video input.
- **DeepSeek-V4.1-Flash (`deepseek_v41`)** ([guide](docs/deepseek-v4_1-flash.md)): EXL3 (`mul1`
  trellis, 2.5 bpw) SM120a FP16 Tensor Core dense linears and 15,360 routed experts on the shared
  three-tier offload runtime, 4-stream mHC, sliding-window + unified native-FP4 paged sparse latent
  attention and MXFP4 DSA indexer with bit-packed candidate mask (`6 × 524K` sharing a 1M-token
  pool), external `O_DIRECT` AIO Engram FP8 volume, DSML tool calls, centralized 3-tier prefix
  cache with zero-token prompt-end resume, layer-major prefill walks, and online per-batch DSpark
  speculative decoding (`--spec dspark --draft-tokens auto`, 3.0 bpw EXL3 companion drafter).
- **Qwen4 family (`qwen4`) — Qwen3.8-Flash-Next and Qwen4-35B-A3B** ([guide](docs/qwen3_8-flash-next.md),
  [design](docs/maintainer/qwen3_8-flash-next-design.md)): Qwen3.8-Flash-Next (`Qwen4ExpForCausalLM`:
  NVFP4 recipes A–C, IQ3_S GGUF, FP8) and Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration` /
  `Qwen4ForCausalLM`: weight-only Q8 + causal DFlash2); PLE n-gram volumes; QSA with YaRN up to 1M;
  unified production route with preferred INT8 KV; batched DFlash2 drafting with online cost fit;
  prefill beside decode (mixed rounds); shared centralized 3-tier prefix cache with optional cuFile
  Disk tier (`--prefix-cache-disk`); and `--vision`.
- **Shared three-tier expert placement** ([guide](docs/expert-placement.md),
  [design](docs/maintainer/moe-offload-design.md)): `--experts vram=...,ram=...[,ssd=...]` or
  `--expert-placement FILE`, live switching via `POST /admin/expert-placement` while requests keep
  running, adaptive LFRU-Blend swapping inside the requested counts, and client-side reserve
  policies in `infernix-monitor`.
- **Centralized 3-tier prefix cache & zero-token resume** ([spec](docs/maintainer/hybrid-prefix-cache-spec.md)):
  shared across `glm5_next`, `deepseek_v41`, and `qwen4` (`src/models/common/prefix/`), combining Tier 1 VRAM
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

- **GLM-5.3-Flash** (commit `0b11c7275`, 2026-12-03; Ryzen 9 9950X3D2 UCLK 1:1, DFlash2 `auto`, INT8 KV, 6 lanes × 524K over 1M unified KV pool, `--vision`;
  full four-split tables and agentic frontier in
  [GLM-5.3-Flash design §1](docs/maintainer/glm5_3-flash-design.md#1-status-and-measured-performance)):
  - NVFP4 `vram=39%,ram=61%` (89.4 GiB VRAM): 50 tok/s short C1, 48 tok/s at 30K, 6,010 tok/s 30K prefill, 66 tok/s C6 agg; agentic frontier (C1–C6, 150 s/level, 0 errors): 80.0–82.3% cache hit, SLA pick C1 (40.9 med / 36.2 p10 tok/s/user, 37.2 total; peak 38.6 total at C2).
  - GSQ-Q4 `vram=59%,ram=41%` (90.3 GiB VRAM): 102–103 tok/s short C1, 96 tok/s at 30K, 4,560–4,570 tok/s 30K prefill, 152–155 tok/s C6 agg; agentic frontier (C1–C6, 150 s/level, 0 errors): 80.4–83.6% cache hit, SLA pick C1 (77.9 med / 59.2 p10 tok/s/user, 91.9 total; C6 45.1 med / 38.5 p10 tok/s/user, 79.0 total, 1.82 s p50 TTFT).
- **DeepSeek-V4.1-Flash** (EXL3 2.5 bpw + DSpark 3.0 bpw `auto`, `vram=48%,ram=52%`, 6 lanes × 524K over 1M native-FP4 KV pool, pure GPU + PCIe Gen5 staging, 2.69 GiB VRAM free; [guide](docs/deepseek-v4_1-flash.md#performance)):
  114 tok/s short C1, 119 tok/s at 30K, 4,020 tok/s 30K prefill, 159 tok/s C6 agg.
- **Qwen3.8-Flash-Next** (commit `0b11c7275`, 2026-12-03; orcarouter recipe C NVFP4, BF16 n-gram volume, DFlash2 `auto`, INT8 KV,
  6 lanes × 262K, `--vision`, zero disturbed rows):

| Placement | VRAM / RAM / SSD experts | Process VRAM, GiB (experts / KV / other) | Process RAM | Decode, 1 req | Decode at 30K | Prefill, 30K | 6 reqs, total |
|---|---|---|---|---:|---:|---:|---:|
| `vram=100%` | 24,576 / 0 / 0 | 90.6 (63.3 / 19.7 / 7.6) | 11.3 GiB | 440 | 346 | 12,900 | 605 |
| `vram=65%,ram=15%,ssd=20%` | 15,974 / 3,658 / 4,944 | 68.6 (41.2 / 19.7 / 7.7) | 22.5 GiB | 248 | 204 | 8,190 | 388 |
| `vram=50%,ram=50%` | 12,288 / 12,217 / 71 | 59.1 (31.7 / 19.7 / 7.7) | 44.8 GiB | 284 | 288 | 8,250 | 436 |
| `vram=50%,ram=0%,ssd=50%` | 12,288 / 1 / 12,287 | 59.1 (31.7 / 19.7 / 7.7) | 26.2 GiB | 63 | 68 | 4,280 | 157 |

Switching back to `vram=100%` measured 443 / 370 / 12,900 / 593 (switches take 0.5–4.1 s).
Agentic frontier (`vram=100%`, INT8 KV, C1–C6, 150 s/level, 0 errors): 89.1–90.5% cache hit,
0.15–0.20 s p50 TTFT, SLA pick C2 (317.3 total tok/s at 247.4 med / 204.0 p10 tok/s/user; C1 260.5
total at 359.7 med / 312.9 p10 tok/s/user; C4 316.4 total at 202.5 med / 137.2 p10 tok/s/user; C6
301.4 total at 213.0 med / 132.8 p10 tok/s/user).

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
[GLM-5.3-Flash](docs/glm5_3-flash.md#convert), [DeepSeek-V4.1-Flash](docs/deepseek-v4_1-flash.md#convert),
and [Qwen3.8-Flash-Next](docs/qwen3_8-flash-next.md#convert)):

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

# DeepSeek-V4.1-Flash EXL3 2.5 bpw + Engram volume + DSpark 3.0 bpw drafter
python -m tools.convert --model <Mia-AiLab DeepSeek-V4.1-Flash 2.5bpw EXL3 checkpoint> \
  --engram-dir <official DeepSeek-V4.1-Flash Engram shards dir> \
  --recipe deepseek_v41_exl3 --components text --device cpu \
  --name DeepSeek-V4.1-Flash-2.5bpw --out DeepSeek-V4.1-Flash-2.5bpw.infernix
python -m tools.convert --model <Mia-AiLab DeepSeek-V4.1-Flash 2.5bpw EXL3 checkpoint> \
  --recipe deepseek_v41_dspark --components dspark --device cpu \
  --name DeepSeek-V4.1-Flash-2.5bpw-DSpark --out DeepSeek-V4.1-Flash-2.5bpw.dspark.infernix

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
`GLM-5.3-Flash-GSQ.toml`, `DeepSeek-V4.1-Flash-2.5bpw.toml`, `Qwen3.8-Flash-Next.toml`), or manage it through `infernix-monitor`
(web UI on `http://127.0.0.1:8090`, model switching, full unload to 0 VRAM, reserve presets):

```bash
build/apps/infernix probe ~/models/infernix/GLM-5.3-Flash-Uncensored-NVFP4-Infernix.infernix \
  --draft-model ~/models/infernix/GLM-5.3-Flash-DFlash2-Infernix.infernix --out my-profile.toml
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
[third-party notices](third_party/THIRD_PARTY_NOTICES.md)).
