# The T1 round harness (AGENTS.md "Iteration tiers"): DeepSeek-V4.1 decode rounds of a chosen shape
# through the production Program over its expert placement, without the Engine or the server.
add_executable(infernix_deepseek_v41_round_bench
  "${CMAKE_CURRENT_LIST_DIR}/round_bench.cpp")
infernix_internal_includes(infernix_deepseek_v41_round_bench)
target_link_libraries(infernix_deepseek_v41_round_bench PRIVATE infernix_engine infernix_model_runtime infernix::json)

# Between T1 and T3: the public Engine with production's options in process (make t2-bench FAMILY=deepseek_v41).
add_executable(infernix_deepseek_v41_engine_bench
  "${CMAKE_CURRENT_LIST_DIR}/engine_bench.cpp")
infernix_internal_includes(infernix_deepseek_v41_engine_bench)
target_link_libraries(infernix_deepseek_v41_engine_bench PRIVATE infernix_engine)
