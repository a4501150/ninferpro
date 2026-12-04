find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)

# CUDA runtime is exposed as a single interface target so every component links the
# same shared runtime flavour.
add_library(infernix_cuda_runtime INTERFACE)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(infernix_cuda_runtime INTERFACE CUDA::cudart)

pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
  libavformat>=60 libavcodec>=60 libavutil>=58 libswscale>=7)
set(INFERNIX_FFMPEG_TARGET PkgConfig::FFMPEG)

# Repository-pinned header dependencies. No configure-time downloads.
add_library(infernix::json INTERFACE IMPORTED GLOBAL)
target_include_directories(infernix::json SYSTEM INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party)
add_library(infernix::toml INTERFACE IMPORTED GLOBAL)
target_include_directories(infernix::toml SYSTEM INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party/tomlplusplus)

# Source base for the custom-template frontend; consumers will link it explicitly.
add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)

# CPU grammar source base; consumers will link it explicitly.
add_subdirectory(third_party/xgrammar EXCLUDE_FROM_ALL)

if(INFERNIX_BUILD_PRODUCT_SUPPORT)
  # Media acquisition uses CURLOPT_PROTOCOLS_STR and CURLOPT_REDIR_PROTOCOLS_STR,
  # introduced in libcurl 7.85.
  pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
  set(INFERNIX_CURL_TARGET PkgConfig::LIBCURL)
  add_library(infernix::httplib INTERFACE IMPORTED GLOBAL)
  target_include_directories(infernix::httplib SYSTEM INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  add_subdirectory(third_party/spdlog)
endif()
