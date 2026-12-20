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

# Centralized 3-tier prefix cache: helpers, Tier 1 GPU idle-lane residency, RAM/Disk tiers.
infernix_add_test(infernix_models_prefix_tiered_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_tiered_cache.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_models_prefix_tiered_cache_test PROPERTIES
  LABELS "gpu" SKIP_RETURN_CODE 77)

# The centralized prefix cache Disk tier's journal, manifest and lock (cuFile on a temp dir).
infernix_add_test(infernix_models_prefix_disk_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_disk_store.cpp"
  LIBRARIES infernix_model_runtime)

# Centralized model-agnostic virtual execution schedule for native looped-core transformers (CPU only).
infernix_add_test(infernix_models_loop_schedule_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loop_schedule.cpp"
  LIBRARIES infernix_model_loading)

# Shared ChatTemplate linear-scaling and boundary regression checks across model dialects (CPU only).
infernix_add_test(infernix_models_chat_template_scaling_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_chat_template_scaling.cpp"
  LIBRARIES infernix_model_runtime infernix::json)

# Shared BpeTokenizer RegexSplits pre-tokenization boundary checks (CPU only).
infernix_add_test(infernix_models_bpe_regex_splits_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bpe_regex_splits.cpp"
  LIBRARIES infernix_model_runtime)
