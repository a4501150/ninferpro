# Qwen4Exp (Qwen3.8-Flash-Next): its own model architecture (docs/maintainer/qwen3_8-flash-next-design.md
# §7). Config, binding and loading join infernix_model_loading; execution and the Program join
# infernix_model_runtime.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/options.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/memory_plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/ngram_hash.cpp"
)

target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/calibrated_order.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/instance.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/forward.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/dflash2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/expert_stream.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/ngram_volume.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program_impl.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/binding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/decode.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/verify.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/mtp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/exec.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/placement.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/reports.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/kv_pool.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/fast_paths.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/rope_positions.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/vision_program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefill_walk.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/dflash2_program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/cpu_rates.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/constraint.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/score.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/vision_window.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/state_image.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/prefix_cache.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/disk_store.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/disk_tier.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/prefix_program.cpp"
)
