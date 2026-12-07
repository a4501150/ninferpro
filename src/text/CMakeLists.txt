add_library(infernix_text ${INFERNIX_LIB_TYPE}
  unicode.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
)
infernix_internal_includes(infernix_text)
target_include_directories(infernix_text PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_compile_definitions(infernix_text PUBLIC UTF8PROC_STATIC)

# First-party Jinja template engine (originally adapted from llama.cpp; MIT + Unicode 17.0.0 data
# notices kept in src/text/jinja/LICENSE.llama and src/text/jinja/LICENSE.unicode).
add_library(infernix_jinja ${INFERNIX_LIB_TYPE}
  jinja.cpp
  jinja/json.cpp
  jinja/lexer.cpp
  jinja/parser.cpp
  jinja/runtime.cpp
  jinja/string.cpp
  jinja/unicode.cpp
  jinja/value.cpp
)
infernix_internal_includes(infernix_jinja)
target_include_directories(infernix_jinja PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(infernix_jinja PRIVATE infernix_text infernix::json)

add_library(infernix_grammar ${INFERNIX_LIB_TYPE} grammar.cpp json_schema.cpp schema_composition.cpp json_input.cpp)
infernix_internal_includes(infernix_grammar)
target_include_directories(infernix_grammar PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(infernix_grammar SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)
target_link_libraries(infernix_grammar PRIVATE infernix_xgrammar infernix_text infernix::json)
