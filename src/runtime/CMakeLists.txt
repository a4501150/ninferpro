add_library(infernix_runtime_support ${INFERNIX_LIB_TYPE}
  engine/context_cache/context_cost.cpp
  engine/context_cache/context_cost_defaults.cpp
  engine/cpu_offload_spec.cpp
  engine/engine_options.cpp
  engine/experts_spec.cpp
  engine/kv_capacity.cpp
  engine/public_types.cpp
  prefix_cache/block_hash.cpp
  prefix_cache/call_plan.cpp
  prefix_cache/prefix_index.cpp
  prefix_cache/prefix_index_disk.cpp
  prefix_cache/prefix_index_residency.cpp
  prefix_cache/prefix_index_snapshots.cpp
  prefix_cache/prefix_index_views.cpp
  prefix_cache/tap_planner.cpp
)
infernix_internal_includes(infernix_runtime_support)
target_link_libraries(infernix_runtime_support PUBLIC infernix_core PRIVATE infernix::json)

# Public Engine and common contracts; model execution and the family instances remain in the
# model layer (src/models/<family>/instance.cpp).
add_library(infernix_engine ${INFERNIX_LIB_TYPE}
  contract/sampling.cpp
  engine/engine.cpp
)
infernix_internal_includes(infernix_engine)
target_include_directories(infernix_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(infernix_engine
  PUBLIC
  infernix_runtime_support
  PRIVATE
  infernix_model_runtime
  infernix_artifact
  infernix_core
  infernix_ops
  infernix_text
  infernix_media_decode)
add_library(infernix::engine ALIAS infernix_engine)
