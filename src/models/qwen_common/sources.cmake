# The shared Qwen tier: frontend dialect glue, n-gram archive, and Vision pieces shared by Qwen3.5
# and Qwen4Exp (config, parameters, pass, and control). Vision config and resource parsing join
# infernix_model_loading; the frontend dialect, archive, and Vision execution join
# infernix_model_runtime.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/vision_config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/resources.cpp"
)

target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/ngram.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/processor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_call_parser.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_grammar.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/vision_control.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision_tower.cpp"
)
