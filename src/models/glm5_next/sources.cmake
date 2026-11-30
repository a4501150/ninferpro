# Glm5Next (GLM-5.3-Flash): config, binding, loading, option rules, and resource parsing join the
# loading tier; native parameters, Forward, Program, instance, and frontend dialect glue join the
# runtime tier.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/options.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/resources.cpp"
)

target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/instance.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/forward.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/dflash2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/state_image.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/prefix_cache.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/prefix_program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/construct.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/binding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/execution.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefill_walk.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/dflash2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/constraint.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/score.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/vision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/experts.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/encoding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/processor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_call_parser.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_grammar.cpp"
)

