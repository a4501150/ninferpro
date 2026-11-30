# The reasoning-loop guard's repeated-passage measure (CPU only).
infernix_add_test(infernix_models_reasoning_loop_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reasoning_loop.cpp"
  LIBRARIES infernix_model_runtime)

# Shared speculative draft-length policy (--draft-tokens auto): decile calibration, online round-cost
# fit, and single/multi-row expected tokens per round time.
infernix_add_test(infernix_models_draft_length_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draft_length.cpp"
  LIBRARIES infernix_model_runtime)

# Shared TokenConstraint compilation and packed device layout calculations (CPU only).
infernix_add_test(infernix_models_constraint_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_constraint_plan.cpp"
  LIBRARIES infernix_model_runtime)
