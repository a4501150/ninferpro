infernix_add_test(infernix_ngram_proposer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_proposer.cpp")

infernix_add_test(infernix_ngram_archive_test SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/test_ngram_archive.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen_common/ngram.cpp")

infernix_add_test(infernix_qwen_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES infernix_engine infernix_model_runtime infernix_core infernix::json)

infernix_add_test(infernix_tool_call_parser_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../../test_tool_call_parser.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)

infernix_add_test(infernix_qwen_tool_constraints_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tool_constraints.cpp"
  LIBRARIES infernix_model_runtime infernix_grammar infernix::json)

add_test(NAME infernix_qwen_tool_schema_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "INFERNIX_TOOL_PROBE=$<TARGET_FILE:infernix_qwen_tool_constraints_test>"
    ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_tool_schema.py")

add_test(NAME infernix_qwen_chat_templates_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_chat_templates.py"
          $<TARGET_FILE:infernix_jinja_test>)
