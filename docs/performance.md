# Serving performance

All published ninferpro serving measurements run on one RTX PRO 6000 Blackwell (96 GB, Linux,
PCIe Gen5 x16) through the live HTTP server (`make t3`, `bench/t3/bench_infernix.py`), switching
expert placements at runtime inside one server boot and reading speeds from the server's
`req#N done` log lines.

## GLM-5.3-Flash (default)

Both serving profiles (`configs/GLM-5.3-Flash.toml` NVFP4 and `configs/GLM-5.3-Flash-GSQ.toml`
GSQ-Q4 GGUF, 6 lanes × 524K over a 1M unified INT8 KV pool, DFlash2 `auto`, `--vision`) have full
four-placement live-switch T3 matrices and agentic frontier sweeps (`0b11c7275`, 2026-12-03, Ryzen
9 9950X3D2 UCLK 1:1) in
[GLM-5.3-Flash design §1](maintainer/glm5_3-flash-design.md#1-status-and-measured-performance)
(summarized in [GLM-5.3-Flash guide](glm5_3-flash.md#performance)). Reproduce with production
stopped:

```bash
make t3 FAMILY=glm5_next PLACEMENTS='vram=39%,ram=61%;vram=30%,ram=70%;vram=25%,ram=55%,ssd=20%;vram=39%,ram=61%'
make t3 FAMILY=glm5_next T3_CONFIG=configs/GLM-5.3-Flash-GSQ.toml \
  PLACEMENTS='vram=59%,ram=41%;vram=45%,ram=55%;vram=40%,ram=40%,ssd=20%;vram=59%,ram=41%'
```

## DeepSeek-V4.1-Flash

The EXL3 2.5 bpw serving profile (`configs/DeepSeek-V4.1-Flash-2.5bpw.toml`, `vram=48%,ram=52%`,
6 lanes × 524K over a 1M unified native-FP4 KV pool, DSpark 3.0 bpw `auto`, pure GPU + PCIe Gen5
staging) is summarized in [DeepSeek-V4.1-Flash guide](deepseek-v4_1-flash.md#performance)
(`short_C1` 114, `ctx30k_C1` 119, `prefill30k` 4,020, `C6_agg` 159 tok/s). Reproduce with
production stopped:

```bash
make t3 FAMILY=deepseek_v41
```

## Qwen3.8-Flash-Next

The four-placement live-switch table (`vram=100%`, `65/15/20`, `50/50`, `50/0/50`, return to
`100%`, DFlash2 `auto`, BF16 n-gram volume, INT8 KV, 6 lanes × 262K, `--vision`) and agentic
frontier summary live in [README.md](../README.md#measured). Reproduce with production stopped:

```bash
make t3 PLACEMENTS='vram=100%;vram=65%,ram=15%,ssd=20%;vram=50%,ram=50%;vram=50%,ram=0%,ssd=50%;vram=100%'
```

`bench/t3/bench_infernix.py` and `bench/t3/bench_infernix_frontier.py` forward the selected TOML
profile's `kv-capacity`, `vision`, and `chat-template` flags alongside `experts`, `kv-dtype`,
`max-context`, `max-concurrency`, and speculative settings.

## T3 benchmark workloads

`make t3` writes `<out>.md`, `<out>.json`, and the server log under `results/`. For each placement
it runs one warmup pass and one measured pass:

| Column | Workload |
|---|---|
| `short_C1` (Decode, 1 request) | One short chat prompt, 256 output tokens; decode tok/s |
| `ctx30k_C1` (Decode at 30K) | One ~29,000-token prompt, 256 output tokens; decode tok/s |
| `prefill30k` (Prefill, 30K) | One unique ~29,000-token prompt (random prefix to bypass prefix cache); prefill tok/s |
| `C6_agg` (6 requests, total) | Six concurrent short prompts, 256 output tokens each; aggregate output tok/s over wall time |

A row is flagged as disturbed if the measured short decode runs slower than the warm pass at equal
acceptance (for example, desktop activity on the same GPU). The closing return row verifies that
switching placements leaves no residual slowdown.

`make t3-frontier` sweeps concurrency over production-shaped agentic traffic (`bench/agentic_ab`)
in one server boot, plotting aggregate throughput against per-user decode speed into
`results/infernix_frontier_<commit>.*`.

## Related references

- [Iteration tiers](../AGENTS.md#iteration-tiers) and [Decode profiling tiers](maintainer/round-bench.md):
  lower-tier T0/T1/T2 measurements (Forward time, speed of light, in-process engine bench).
- [Engine and Op benchmarks](../bench/README.md): CLI product benchmark and Op microbenchmarks.
- [Perplexity](perplexity.md): offline causal-scoring evaluation.
- [Capability evaluation](../eval/README.md): task evaluation workflow.
