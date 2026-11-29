# Benchmarks

All benchmark executables build into `build/bench/` with the `dev` preset
(`cmake --preset dev`; see [Build system](../docs/maintainer/build-system.md)). Correctness lives
in the test suites; Op qualification rules live in
[Op development](../docs/maintainer/op-development.md).

## Benchmark suites

| Suite | Entry point | Scope |
|---|---|---|
| **T1 round bench** | `make t1 [FAMILY=glm5_next\|qwen4_exp]` (`infernix_<family>_round_bench`) | One production Forward + CUDA Graph per shape, device/commit time, speed of light, `--sections`, `--determinism`, Nsight Compute `--profile` ([contract](../docs/maintainer/round-bench.md)) |
| **T2 engine bench** | `make t2-bench [FAMILY=...]` (`infernix_<family>_engine_bench`) | Aggregate tok/s of concurrent requests through the in-process `Engine` (drafter policy + host + Forward); `PROFILE=1` splits decode phases via `tools/tiers/step.py` |
| **T3 serving matrix** | `make t3 [FAMILY=...]` (`bench/t3/bench_infernix.py`) | Live HTTP server across runtime-switched expert placements, speeds read from `req#N done` logs ([Performance](../docs/performance.md)) |
| **T3 frontier** | `make t3-frontier` (`bench/t3/bench_infernix_frontier.py`) | Concurrency sweep of production-shaped agentic traffic (`bench/agentic_ab/`), aggregate tok/s vs. per-user speed |
| **Agentic A/B** | [`agentic_ab/`](agentic_ab/README.md) | Closed-loop two-server A/B replay of interleaved agent sessions |
| **Serve TTFT / concurrency** | [`tools/bench/ttft/`](../tools/bench/ttft/README.md), [`tools/bench/`](../tools/bench/README.md) | Public-HTTP latency, streaming gaps, prefix reuse, preemption, concurrency sweeps |
| **CLI product bench** | `build/bench/infernix_bench` | Public `Engine::prepare_tokens()` + `Engine::generate()` (`pp{P}`, `tg{G}`, `pp{P}+tg{G}`) without prefix reuse |
| **Decode quality** | `infernix_decode_quality_{forced,gen,judge}` | Teacher-forced logprob/KL/top-1 and free-running decode quality against the 16-bit-activation BF16-KV reference ([model quality](../docs/maintainer/model-quality.md)) |
| **Context-cost calibration** | `infernix_context_cost_bench` | Offline D2H/H2D/D2D transfer and prefill coefficient fits (`--suite transfer\|prefill\|all`) |
| **Op microbenchmarks** | `build/bench/infernix_<op>_bench` | Public Op contracts in isolation (table below; run `--help` for exact flags) |

## Measurement hygiene

- Synthetic inputs use deterministic pseudorandom generators (`common/fixture_data.cuh`,
  `ops/quantized_weight.cuh`) outside timed regions; in-place Ops restore operands before every
  sample and evict L2 on cold runs.
- Any input copied to a non-blocking `DeviceContext` compute stream must use
  `cudaMemcpyAsync(..., stream)` or an explicit synchronize before launching kernels, never a bare
  pageable `cudaMemcpy` whose DMA may still be in flight.
- When profiling T1 rounds under Nsight Compute (`--profile`), pass
  `--clock-control none --cache-control none` so L2 flushes and base clocks do not distort
  in-graph bandwidth. Compare builds in alternating runs when measuring differences under 1 %.

## CLI product benchmark

`infernix_bench` slices exact token counts from `bench/fixtures/bench_corpus.ids` (default matrix
`pp512`, `tg128`), with prefix reuse disabled and raw unconstrained output unless a grammar/schema
constraint flag is passed. Run `build/bench/infernix_bench --help` for the full option list.

```bash
./build/bench/infernix_bench --weights <artifact.infernix> \
  -p 4096,16384 -n 128 -pg '4096,256' --kv-dtype int8 -r 3 --warmup 1
```

Key flags: `--concurrency 1..8`, `--spec mtp|dflash|dflash2 --draft-tokens N|auto --draft-model FILE`,
`--lm-head-draft`, `--spec-min-p P`, `--ngram-draft-tokens N`, `--kv-dtype`, `--prefill-chunk`,
`--rope-yarn-factor`, `--disable-fast-paths`, `--fast-path NAME`, `--profile-measured` (requires
one test and `-r 1` for Nsight Systems capture), `-o table|json|csv --output-file PATH` (JSON schema
v23; raw reports stay local under `profiles/bench`, `profiles/ncu`, `profiles/nsys`).

## Decode quality

- **`infernix_decode_quality_forced`**: teacher-forces consecutive corpus segments through the
  production decode path (`--mode plain|dflash2|ngram|mtp|mtp-ngram`, `--kv-dtype`,
  `--concurrency`, `--prefix-reuse`, `--kv-tokens`, `--disable-fast-paths`, `--fast-path NAME`).
  With `--reference` it writes the 16-bit-activation BF16-KV reference; with `--observe REF.json`
  it records per-step top-64 logprobs for `tools/quality/fast_path_gate.py`.
- **`infernix_decode_quality_gen` / `infernix_decode_quality_judge`**: free-running greedy decode
  across evenly spaced corpus segments, scored by the 16-bit-activation BF16-KV reference (or
  `--stored-activations`) on each build's own prefix.

```bash
./build/bench/infernix_decode_quality_forced model.infernix corpus.txt ref.json \
  --segments 256 --prompts 512,2048,8192 --kv-dtype bf16 --reference
./build/bench/infernix_decode_quality_forced model.infernix corpus.txt run.json \
  --segments 256 --prompts 512,2048,8192 --mode plain --kv-dtype int8 --observe ref.json
```

## Context-cost calibration

`infernix_context_cost_bench` fits transfer (`batch_ns`, `operation_ns`, `ns_per_byte`) and prefill
(`chunk_ns`, `token_ns`, `attention_pair_ns`, vision terms) presets consumed via
`--context-cost-presets FILE` (compiled defaults live in
`src/runtime/engine/context_cache/context_cost_defaults.cpp` and family `measurement.cpp`):

```bash
./build/bench/infernix_context_cost_bench --suite transfer \
  --json profiles/bench/context_cost_transfer.json --preset-out profiles/bench/context_cost_presets.json
```

## Op microbenchmarks

Every target below is registered in `bench/ops/benchmarks.cmake`; pass `--help` for exact flags and
shapes. Pure Linear tuning methodology and report format live in
[Linear benchmark](../docs/maintainer/linear-benchmark.md) and
[Linear tuning](../docs/maintainer/linear-tuning.md).

| Area | Executables (`build/bench/`) |
|---|---|
| **Linear & sweeps** | `infernix_linear_bench`, `infernix_bf16_sweep`, `infernix_q8_sweep`, `infernix_fp8_flash_next_sweep`, `infernix_projection_fp32_bench`, `infernix_linear_pair_bench`, `infernix_linear_topk_bench` |
| **Fused Linear+Add / SwiGLU** | `infernix_{bf16,fp8,nvfp4,q5,q8}_linear_add_bench`, `infernix_{fp8,nvfp4,q4,q8}_linear_swiglu_bench` |
| **Attention & KV** | `infernix_mla_sparse_bench`, `infernix_qsa_attention_bench`, `infernix_causal_softmax_attention_bench`, `infernix_context_softmax_attention_bench`, `infernix_sliding_window_attention_bench`, `infernix_packed_softmax_attention_bench`, `infernix_attn_input_proj_bench`, `infernix_kv_cache_append_bench`, `infernix_context_kv_materialize_bench` |
| **Linear attention (KDA / GDN)** | `infernix_kimi_delta_attention_bench`, `infernix_gated_delta_net_bench`, `infernix_gdn_replay_bench`, `infernix_gdn_input_proj_bench`, `infernix_gdn_input_proj_conv_snapshot_bench`, `infernix_gdn_gating_bench`, `infernix_gdn_gating_proj_bench`, `infernix_causal_conv1d_silu_bench` |
| **MoE & hyper-connections** | `infernix_offloaded_moe_wide_bench`, `infernix_resident_moe_bench`, `infernix_sparse_moe_bench`, `infernix_mhc_bench`, `infernix_hyper_connection_bench` |
| **Speculation & sampling** | `infernix_candidate_selector_bench`, `infernix_dynamic_grouped_conv_prepare_bench`, `infernix_linear_dynamic_grouped_conv_add_bench`, `infernix_mtp_pack_bench`, `infernix_proposal_remap_bench`, `infernix_prepare_masked_block_bench`, `infernix_prepare_ragged_prefix_bench`, `infernix_sampling_select_bench`, `infernix_argmax_bench` |
| **Norms, RoPE, vision & pointwise** | `infernix_rmsnorm_bench`, `infernix_rmsnorm_pack_tail_bench`, `infernix_rmsnorm_rope_bench`, `infernix_l2norm_bench`, `infernix_layer_norm_bench`, `infernix_rope_bench`, `infernix_position_bench`, `infernix_embedding_bench`, `infernix_vision_pos_embed_bench`, `infernix_scatter_bench`, `infernix_scatter_bf16_batch_bench`, `infernix_silu_mul_bench`, `infernix_sigmoid_mul_bench`, `infernix_residual_add_bench`, `infernix_gelu_bench`, `infernix_add_bias_bench`, `infernix_cast_bench` |
| **Model-specific benches** | `infernix_glm5_next_{round,engine}_bench`, `infernix_glm5_next_drafter_{generate,capture}`, `infernix_qwen4_exp_{round,engine}_bench`, `infernix_qwen3_5_{mtp,dflash}_round_bench` |
