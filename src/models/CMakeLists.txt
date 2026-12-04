# Immutable loading and mutable execution have separate compile owners.
add_library(infernix_model_loading ${INFERNIX_LIB_TYPE} registry.cpp)
infernix_internal_includes(infernix_model_loading)
target_link_libraries(infernix_model_loading PUBLIC infernix_artifact infernix_text infernix_ops)

add_library(infernix_model_runtime ${INFERNIX_LIB_TYPE} registry_engine.cpp)
if(INFERNIX_USE_SHARED_LIBS)
  set_target_properties(infernix_model_runtime PROPERTIES JOB_POOL_LINK infernix_heavy_link)
endif()
infernix_internal_includes(infernix_model_runtime)
target_link_libraries(infernix_model_runtime
  PUBLIC infernix_model_loading infernix_ops infernix_runtime_support
  PRIVATE infernix_media_decode infernix_jinja infernix_grammar infernix_xgrammar)
target_include_directories(infernix_model_runtime PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(infernix_model_runtime SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)

# Uniform registration helper for every canonical model family: each family provides
# `<family>/sources.cmake` (loading + runtime TUs) and `<family>/shapes/sources.cmake`
# (tuned linear shapes compiled into infernix_ops).
function(infernix_add_model_family family)
  include("${CMAKE_CURRENT_LIST_DIR}/${family}/shapes/sources.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/${family}/sources.cmake")
endfunction()

include(common/sources.cmake)
include(offload/sources.cmake)
include(qwen_common/sources.cmake)

# Active canonical model families.
infernix_add_model_family(qwen4_exp)
infernix_add_model_family(glm5_next)

# Legacy qwen3_5 family (scheduled for removal after Qwen4-35B-A3B lands).
include(qwen3_5/shapes/sources.cmake)
include(qwen3_5/loading_sources.cmake)
include(qwen3_5/execution_sources.cmake)
include(qwen3_5/program_sources.cmake)
include(qwen3_5/instance_sources.cmake)

target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/shapes.cpp")
