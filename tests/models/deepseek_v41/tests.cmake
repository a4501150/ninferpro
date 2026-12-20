infernix_add_test(infernix_deepseek_v41_tool_calls_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tool_calls.cpp"
  LIBRARIES infernix_model_runtime infernix_grammar)

# The T2 start-up and correctness smoke test (AGENTS.md "Iteration tiers"): the Engine with
# production's options on the real artifact and Engram volume, then greedy tokens against goldens.
infernix_add_test(infernix_deepseek_v41_smoke_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_smoke_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_deepseek_v41_smoke_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)
