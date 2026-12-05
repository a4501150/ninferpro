# Model-independent pieces shared across families: BPE tokenizer core and vision overlay layout
# join infernix_model_loading; constrained decoding table, prefix block keys, chat template driver,
# media cache, output session, reasoning-loop guard, tool-call decoder/contract/grammar, SHA-256,
# and vision weight streaming join infernix_model_runtime.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/frontend/bpe_tokenizer.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/digest.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/loop/gated_workspace_adapter.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/loop/safetensors.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/loop/schedule.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/overlay_layout.cpp"
)

target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/constraint_table.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/media_cache.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/reasoning_loop.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_call_decoder.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_contract.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_grammar.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prefix/block_keys.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prefix/disk_store.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prefix/tiered_cache.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prefix/tiered_disk.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/weight_stream.cpp"
)
