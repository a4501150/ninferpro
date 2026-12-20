set(infernix_op_tests
  add_bias
  gelu
  silu_mul
  mhc
  residual_add
  sigmoid_mul
  rmsnorm
  rmsnorm_pack_tail
  gated_rmsnorm
  l2norm
  gated_delta_net
  kimi_delta_attention
  causal_conv1d_silu
  layer_norm
  embedding
  argmax
  gdn_gating
  rope
  vision_pos_embed
  sampling
  scalar
  cast
  prepare_ragged_prefix
  rows
  scatter
  scatter_bf16_batch
  target_logprobs
  top_logprobs
  token_constraint
  position
  ple)
foreach(op IN LISTS infernix_op_tests)
  infernix_add_op_test(infernix_${op}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${op}.cpp"
    LIBRARIES infernix_ops)
endforeach()

# GGUF expert banks through the layer route (frames, zero-copy, staged and forked misses) against the
# exact host expert, bit for bit.
infernix_add_op_test(infernix_offloaded_moe_ggml_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_ggml.cu"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_offloaded_moe_ggml_test PROPERTIES COST 50)
# Block-FP8 expert banks (Qwen's official FP8 experts) through the layer route and the CPU route
# against the exact host expert, bit for bit; that reference against a bignum sum.
infernix_add_op_test(infernix_offloaded_moe_fp8_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_fp8.cu"
  LIBRARIES infernix_ops)
# GGUF block projections against an independent exact oracle (every ggml format, K, width).
infernix_add_op_test(infernix_ggml_linear_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_linear.cpp"
  LIBRARIES infernix_ops)
infernix_add_op_test(infernix_linear_topk_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_topk.cu"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_candidate_selector_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_candidate_selector.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_softmax_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal_cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/plain_and_packed.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/context.cpp"
  LIBRARIES infernix_ops
  ARGS --non-causal-only)
# The causal cases, one entry per KV format: together they run exactly the cases of a run without
# --kv-dtype, and `ctest -j` can run them concurrently.
foreach(kv_dtype bf16 int8 fp8 nvfp4 k8v4)
  add_test(NAME infernix_softmax_attention_${kv_dtype}_test
    COMMAND infernix_softmax_attention_test --kv-dtype ${kv_dtype})
  set_tests_properties(infernix_softmax_attention_${kv_dtype}_test PROPERTIES SKIP_RETURN_CODE 77 COST 65)
endforeach()
set_tests_properties(infernix_softmax_attention_nvfp4_test PROPERTIES COST 120)
set_tests_properties(infernix_softmax_attention_k8v4_test PROPERTIES COST 100)

# Beyond the native 262,144 visible keys that --rope-yarn-factor opens (up to 1,048,576).
add_test(NAME infernix_softmax_attention_extended_test
  COMMAND infernix_softmax_attention_test --extended)
set_tests_properties(infernix_softmax_attention_extended_test PROPERTIES SKIP_RETURN_CODE 77 COST 25)

infernix_add_op_test(infernix_sliding_window_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sliding_window_attention.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_kv_cache_append_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_cache_append.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_kv_cache_vq_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_cache_vq.cu"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_vq_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vq_attention.cu"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_vq_attention_test PROPERTIES COST 20)

infernix_add_op_test(infernix_rmsnorm_rope_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rmsnorm_rope.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_context_kv_materialize_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_kv_materialize.cpp"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_context_kv_materialize_test PROPERTIES COST 80)

add_test(NAME infernix_kv_cache_append_nvfp4_test
  COMMAND infernix_kv_cache_append_test --nvfp4-only)

add_test(NAME infernix_kv_cache_append_k8v4_test
  COMMAND infernix_kv_cache_append_test --k8v4-only)

set_tests_properties(
  infernix_kv_cache_append_nvfp4_test
  infernix_kv_cache_append_k8v4_test
  PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_op_test(infernix_prepare_masked_block_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prepare_masked_block.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_mtp_pack_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_pack.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_mtp_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_round.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_speculative_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_round.cpp"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_speculative_round_test PROPERTIES COST 45)

infernix_add_op_test(infernix_speculative_tree_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_tree.cpp"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_speculative_tree_test PROPERTIES TIMEOUT 600)
add_test(NAME infernix_speculative_tree_fp32_test COMMAND infernix_speculative_tree_test --fp32-logits)
set_tests_properties(infernix_speculative_tree_fp32_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

infernix_add_op_test(infernix_attn_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attn_input_proj.cpp"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_attn_input_proj_test PROPERTIES COST 25)

infernix_add_op_test(infernix_attn_input_proj_fused_rmsnorm_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attn_input_proj_fused_rmsnorm.cpp"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_attn_input_proj_fused_rmsnorm_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_op_test(infernix_gdn_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_dynamic_grouped_conv_prepare_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_grouped_conv_prepare.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_linear_dynamic_grouped_conv_add_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_dynamic_grouped_conv_add.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_gdn_input_proj_conv_snapshot_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj_conv_snapshot.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_gdn_input_proj_conv_record_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj_conv_record.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_gated_delta_net_replay_record_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gated_delta_net_replay_record.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_gated_delta_net_replay_record_conv_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gated_delta_net_replay_record_conv.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_gdn_replay_records_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_replay_records.cpp"
  LIBRARIES infernix_ops)

infernix_add_op_test(infernix_gdn_replay_fold_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_replay_fold.cpp"
  LIBRARIES infernix_ops)

include("${CMAKE_CURRENT_LIST_DIR}/linear/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_add/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/tests.cmake")

foreach(kv_dtype bf16 int8 fp8 nvfp4 k8v4)
  add_test(NAME infernix_softmax_attention_wide_${kv_dtype}_test
    COMMAND infernix_softmax_attention_test --wide-only --kv-dtype ${kv_dtype})
  set_tests_properties(infernix_softmax_attention_wide_${kv_dtype}_test
    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800 COST 25)
endforeach()

foreach(mode IN ITEMS ngram-only onehot-distribution mtp-onehot mtp-distribution ngram-negative-penalties wide-accept wide-distribution)
  string(REPLACE "-" "_" test_suffix "${mode}")
  add_test(NAME infernix_speculative_${test_suffix}_test
    COMMAND infernix_speculative_round_test --${mode})
  set_tests_properties(infernix_speculative_${test_suffix}_test
    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)
endforeach()
set_tests_properties(infernix_speculative_wide_accept_test PROPERTIES TIMEOUT 600 COST 25)
# The acceptance suites on FP32 verification logits (every vocabulary head writes FP32).
add_test(NAME infernix_speculative_round_fp32_test COMMAND infernix_speculative_round_test --fp32-logits)
set_tests_properties(infernix_speculative_round_fp32_test PROPERTIES SKIP_RETURN_CODE 77 COST 50)
foreach(mode IN ITEMS ngram-only mtp-onehot onehot-distribution mtp-distribution)
  string(REPLACE "-" "_" test_suffix "${mode}")
  add_test(NAME infernix_speculative_${test_suffix}_fp32_test
    COMMAND infernix_speculative_round_test --fp32-logits --${mode})
  set_tests_properties(infernix_speculative_${test_suffix}_fp32_test
    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)
endforeach()
set_tests_properties(infernix_speculative_wide_distribution_test PROPERTIES TIMEOUT 900 RUN_SERIAL TRUE)

# The wide sweep, one entry per width and layer profile plus the batched cases: together they run
# exactly the cases of --wide-only, and `ctest -j` runs them concurrently.
foreach(width 33 48 64)
  foreach(layers 48 30)
    add_test(NAME infernix_gdn_replay_fold_wide_w${width}_l${layers}_test
      COMMAND infernix_gdn_replay_fold_test --wide-only --width ${width} --layers ${layers})
    set_tests_properties(infernix_gdn_replay_fold_wide_w${width}_l${layers}_test
      PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 COST 20)
  endforeach()
endforeach()
add_test(NAME infernix_gdn_replay_fold_wide_batched_test
  COMMAND infernix_gdn_replay_fold_test --wide-only --batched)
set_tests_properties(infernix_gdn_replay_fold_wide_batched_test
  PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 COST 20)

# hyper_connection_mix against the FP64 closed formula: fused Q8 route (T <= 16) and composed route.
infernix_add_op_test(infernix_hyper_connection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hyper_connection.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_hyper_connection_test PROPERTIES SKIP_RETURN_CODE 77)

# hyper_connection_stream_mean (DFlash2's target features) against the FP64 stream mean.
infernix_add_op_test(infernix_hyper_connection_stream_mean_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hyper_connection_stream_mean.cpp"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_hyper_connection_stream_mean_test PROPERTIES SKIP_RETURN_CODE 77)

# Canonical W4A4 arithmetic and the CPU expert engine; host-only, needs no GPU.
infernix_add_op_test(infernix_offloaded_moe_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_cpu.cpp"
  LIBRARIES infernix_offloaded_moe_cpu)

# Canonical W4A16 arithmetic and its CPU route (experts without activation scales); host-only.
infernix_add_op_test(infernix_offloaded_moe_a16_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_a16_cpu.cpp"
  LIBRARIES infernix_offloaded_moe_cpu)

# The CPU route of GGUF (ggml) expert banks against the exact expert, on every ISA; host-only.
infernix_add_op_test(infernix_offloaded_moe_ggml_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_ggml_cpu.cpp"
  LIBRARIES infernix_offloaded_moe_cpu)

# The CPU worker team: any worker count gives expert_forward's bits.
infernix_add_op_test(infernix_offloaded_moe_team_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_team.cpp"
  LIBRARIES infernix_offloaded_moe_cpu)

# The GPU narrow route against the golden hashes and the CPU engine, bit for bit.
infernix_add_op_test(infernix_offloaded_moe_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_cuda.cu"
  LIBRARIES infernix_ops)

# The layer route (routing, dispatch, staged or zero-copy misses) against the CPU engine.
# Speculative verification's state Ops against their committing forms, bit for bit.
infernix_add_op_test(infernix_speculative_state_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_state_ops.cu"
  LIBRARIES infernix_ops)

# QSA index queries, pooled keys and tails, selection and attention against FP64 oracles. One
# entry per independent part (infernix_qsa_<part>_test), so `ctest -j` runs them concurrently;
# together they run every case of the unsharded executable.
add_executable(infernix_qsa_test "${CMAKE_CURRENT_LIST_DIR}/test_qsa.cpp")
infernix_test_includes(infernix_qsa_test)
target_link_libraries(infernix_qsa_test PRIVATE infernix_ops)
infernix_op_oracle_options(infernix_qsa_test)
foreach(part index bf16 int8 fp8 nvfp4 k8v4 vq2 k4v2)
  add_test(NAME infernix_qsa_${part}_test COMMAND infernix_qsa_test --part ${part})
  set_tests_properties(infernix_qsa_${part}_test PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

# Sparse latent attention (append, absorbed projections, split attention with fused output
# projection) against FP64 oracles.
infernix_add_op_test(infernix_mla_sparse_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mla_sparse_attention.cpp"
  LIBRARIES infernix_ops)

# The pooled-key indexer of sparse latent attention (LayerNorm-fused update, pooled keys, exact
# top-pool selection) against FP64 oracles.
infernix_add_op_test(infernix_dsa_indexer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dsa_indexer.cpp"
  LIBRARIES infernix_ops)

# QSA block selection against the kernel it replaced (bit for bit), the exact top-k of its own
# scores and an FP64 oracle, also under CUDA Graph replay.
infernix_add_op_test(infernix_qsa_select_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_select.cu"
  LIBRARIES infernix_ops)

# The layer correctness cases run concurrently (`--no-idle`); only the idle-wake latency check
# (`--idle-only`, bounding idle CPU miss service wake-up to < 10 ms) needs RUN_SERIAL.
infernix_add_op_test(infernix_offloaded_moe_layer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_layer.cu"
  LIBRARIES infernix_ops
  ARGS --no-idle)
set_tests_properties(infernix_offloaded_moe_layer_test PROPERTIES COST 75)
add_test(NAME infernix_offloaded_moe_layer_idle_test
  COMMAND infernix_offloaded_moe_layer_test --idle-only)
set_tests_properties(infernix_offloaded_moe_layer_idle_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE ENVIRONMENT "INFERNIX_TEST_THREADS=0")

# The wide route (experts with more than eight columns) against its FP64 W4A4 oracle.
infernix_add_op_test(infernix_offloaded_moe_wide_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_wide.cu"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_offloaded_moe_wide_test PROPERTIES TIMEOUT 900)

# The second registered NVFP4 expert geometry (hidden 4096, intermediate 2048, SwiGLU clamp 10):
# CPU == GPU bits at the resident, zero-copy and staged routes, plus the noaux_tc routing oracle.
infernix_add_op_test(infernix_offloaded_moe_geometry_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_geometry.cu"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_offloaded_moe_geometry_test PROPERTIES TIMEOUT 900)

# Direct FP32 weight projection (narrow vec4 GEMV, wide 16x32 & 64x64 exact FP32 GEMM).
infernix_add_op_test(infernix_projection_fp32_direct_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_projection_fp32_direct.cpp"
  LIBRARIES infernix_ops)

# Complex tail RoPE (plain theta and YaRN ramp, forward/inverse, pass-by-value CUDA Graph replay).
infernix_add_op_test(infernix_complex_rope_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_complex_rope.cpp"
  LIBRARIES infernix_ops)

# Simulated block activation quantization (warp-level fast paths and generic fallback).
infernix_add_op_test(infernix_activation_quant_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_activation_quant.cpp"
  LIBRARIES infernix_ops)

# Projected mHC ops (warp-parallel Sinkhorn, fused collapse+RMSNorm, GPU one-hot init).
infernix_add_op_test(infernix_mhc_projected_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mhc_projected.cpp"
  LIBRARIES infernix_ops)

# Hashed embedding GPU MXFP8 dequant + single-pass vectorized gated residual update.
infernix_add_op_test(infernix_hashed_embedding_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hashed_embedding.cpp"
  LIBRARIES infernix_ops)

# Batched paged native-FP4 sparse latent attention, SM120a MXFP4 indexer, and compressor ops.
infernix_add_op_test(infernix_sparse_latent_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_latent_attention.cpp"
  LIBRARIES infernix_ops)

# Sequential first-order low-rank vocabulary transition head + confidence + top-16 sampler.
infernix_add_op_test(infernix_low_rank_transition_head_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_low_rank_transition_head.cpp"
  LIBRARIES infernix_ops)

# Offloaded EXL3 MoE: mul1 codebook exactness, SqrtSoftplus routing, CPU ISA & team bit-exactness,
# GPU narrow == CPU placement invariance, CUDA Graph replay, and SM120a Tensor Core wide prefill.
infernix_add_op_test(infernix_offloaded_moe_exl3_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_exl3.cu"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_offloaded_moe_exl3_test PROPERTIES TIMEOUT 900)
