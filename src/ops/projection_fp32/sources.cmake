target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/projection_fp32.cu"
  "${CMAKE_CURRENT_LIST_DIR}/projection_fp32_mma.cu"
  "${CMAKE_CURRENT_LIST_DIR}/projection_fp32_direct.cu")
