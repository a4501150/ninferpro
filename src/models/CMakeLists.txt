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

# The families' tuned linear shapes compile into infernix_ops (the launch templates and RDC
# live there); each family owns and lists its own shape files, and shapes.cpp registers every
# family's tables with the linear dispatch.
include(qwen3_5/shapes/sources.cmake)
include(qwen4_exp/shapes/sources.cmake)
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/shapes.cpp")

include(qwen3_5/loading_sources.cmake)
include(qwen3_5/execution_sources.cmake)
include(qwen3_5/program_sources.cmake)
include(qwen3_5/instance_sources.cmake)
include(common/sources.cmake)
include(offload/sources.cmake)
include(qwen_common/sources.cmake)
include(qwen4_exp/program_sources.cmake)
include(glm5_next/shapes/sources.cmake)
include(glm5_next/sources.cmake)
