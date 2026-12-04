add_library(infernix_core ${INFERNIX_LIB_TYPE}
  read_only_file_posix.cpp
  cufile_io.cpp
  arena.cu
  block_copy.cu
  copy_batch.cpp
  evictable_weight_pool.cu
  vmm_arena.cu
  device.cu
  direct_read_queue.cpp
  dram_probe.cu
  dtype.cpp
  host_memory.cpp
  host_worker_pool.cpp
  link_probe.cu
  vram_budget.cpp
  cyclic_kv_cache.cpp
  host_context_arena.cpp
  host_kv_arena.cpp
  paged_kv_cache.cpp
  linear_attention_state.cpp
  layout.cpp
  tensor.cpp
  weight_view.cpp
  decode_graph.cpp
  decode_graph_gate.cu
)
infernix_internal_includes(infernix_core)
infernix_cuda_archive(infernix_core)
target_link_libraries(infernix_core PUBLIC infernix_cuda_runtime CUDA::nvtx3 CUDA::cuda_driver Threads::Threads)
target_link_libraries(infernix_core PRIVATE CUDA::cuFile)
