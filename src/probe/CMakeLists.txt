# Self-contained hardware probe and static profile recommender (libinfernix_probe.so).
# Shared by `infernix probe` and `infernix-monitor probe` without adding hooks to model registries.
add_library(infernix_probe ${INFERNIX_LIB_TYPE}
  hardware.cpp
  sizing.cpp
  probe.cpp
  cli.cpp
)
infernix_internal_includes(infernix_probe)
target_include_directories(infernix_probe
  PUBLIC "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src"
)
target_link_libraries(infernix_probe
  PUBLIC infernix_core infernix_product_config infernix::json
  PRIVATE infernix_model_runtime infernix_artifact infernix_cuda_runtime ${CMAKE_DL_LIBS}
)
