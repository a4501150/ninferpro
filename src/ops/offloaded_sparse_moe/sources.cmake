# Host side of offloaded_sparse_moe (docs/maintainer/moe-offload-design.md §5; the canonical
# arithmetic is qwen3_8-flash-next-design.md §17.2's).
# A plain C++ archive: the CPU expert engine needs no CUDA, and its canonical arithmetic must be
# compiled without floating-point contraction or fast-math on every compiler.
add_library(infernix_offloaded_moe_cpu ${INFERNIX_LIB_TYPE}
  "${CMAKE_CURRENT_LIST_DIR}/cpu/w4a4_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/w4a16_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/ggml_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/fp8_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/exl3_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/expert_team.cpp")
infernix_internal_includes(infernix_offloaded_moe_cpu)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(infernix_offloaded_moe_cpu PRIVATE -ffp-contract=off -fno-fast-math)
elseif(MSVC)
  target_compile_options(infernix_offloaded_moe_cpu PRIVATE /fp:precise)
endif()
target_link_libraries(infernix_offloaded_moe_cpu PUBLIC Threads::Threads)
target_link_libraries(infernix_ops PUBLIC infernix_offloaded_moe_cpu)

# GPU narrow route (standalone test helper): canonical W4A4 arithmetic on device.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/narrow_expert.cu")
# Format-agnostic MoE layer core: routing, dispatch, staging, CPU/fetch transport, combine.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/moe_layer.cu")
# Per-format CUDA backends (self-contained TUs compiled in parallel; dispatched via ExpertBankKind).
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/nvfp4_expert.cu")
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/ggml_expert.cu")
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/fp8_expert.cu")
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/exl3_expert.cu")
# Workspace layout + NVFP4 wide route (block-scaled FP4 / exact A16 Tensor Cores).
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/wide_expert.cu")
# The host side of CPU-served misses: mapped channel buffers and the service thread.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cpu/miss_service.cpp")
# The host side of the SSD tier's fetch channel: mapped request/response words and the responder.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cpu/fetch_channel.cpp")
