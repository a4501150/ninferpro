add_library(infernix_media_acquire ${INFERNIX_LIB_TYPE}
  media_acquire/acquire.cpp
)
infernix_internal_includes(infernix_media_acquire)
target_link_libraries(infernix_media_acquire PRIVATE ${INFERNIX_CURL_TARGET})
if(WIN32)
  target_link_libraries(infernix_media_acquire PRIVATE ws2_32)
endif()

add_library(infernix_product_prompt_input ${INFERNIX_LIB_TYPE}
  prompt_input/prompt_input.cpp
)
infernix_internal_includes(infernix_product_prompt_input)
target_link_libraries(infernix_product_prompt_input PRIVATE infernix_media_acquire infernix::json)

# --config FILE and shared engine config core for infernix and infernix-serve.
add_library(infernix_product_config ${INFERNIX_LIB_TYPE}
  config/config_file.cpp
  config/engine_config.cpp
)
infernix_internal_includes(infernix_product_config)
target_link_libraries(infernix_product_config
  PUBLIC infernix_runtime_support infernix_product_logging
  PRIVATE infernix::toml
)

add_library(infernix_product_logging ${INFERNIX_LIB_TYPE}
  logging/logging.cpp
  logging/pretty_format.cpp
  logging/engine_diagnostics.cpp
  logging/startup_log.cpp
)
infernix_internal_includes(infernix_product_logging)
target_link_libraries(infernix_product_logging PUBLIC spdlog::spdlog PRIVATE infernix_media_decode)
