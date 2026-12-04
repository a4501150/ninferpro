add_library(infernix_media_decode ${INFERNIX_LIB_TYPE}
  decode/decode.cpp
)
infernix_internal_includes(infernix_media_decode)
target_link_libraries(infernix_media_decode PRIVATE ${INFERNIX_FFMPEG_TARGET})
