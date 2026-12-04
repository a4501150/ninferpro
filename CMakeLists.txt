cmake_minimum_required(VERSION 3.28)

# The current implementation is compiled only for sm_120a. Default to 120a-real (cubin only):
# compute_120a PTX is architecture-specific and cannot forward-JIT to any other SM, so embedding
# PTX alongside the sm_120a cubin only bloats .nv_fatbin. Pass 120a explicitly when PTX is needed.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120a-real CACHE STRING "CUDA architectures to build")
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "120a-real" AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "120a")
  message(FATAL_ERROR
    "Infernix supports only CMAKE_CUDA_ARCHITECTURES=120a-real (or 120a); got "
    "'${CMAKE_CUDA_ARCHITECTURES}'")
endif()

project(infernix LANGUAGES C CXX CUDA)

# --- Global settings ---------------------------------------------------------
option(INFERNIX_BUILD_APPS "Build the Infernix CLI, server and perplexity evaluator" ON)
option(BUILD_TESTING "Build Infernix tests" OFF)
option(INFERNIX_BUILD_BENCHMARKS "Build Infernix benchmarks" OFF)
set(INFERNIX_SHARED_LIBS "AUTO" CACHE STRING
  "Build internal libraries as shared objects (AUTO: ON when tests or benchmarks are enabled, OFF for release)")
set_property(CACHE INFERNIX_SHARED_LIBS PROPERTY STRINGS AUTO ON OFF)

string(TOUPPER "${INFERNIX_SHARED_LIBS}" _infernix_shared_mode)
if(_infernix_shared_mode STREQUAL "AUTO")
  if(BUILD_TESTING OR INFERNIX_BUILD_BENCHMARKS)
    set(INFERNIX_USE_SHARED_LIBS ON)
  else()
    set(INFERNIX_USE_SHARED_LIBS OFF)
  endif()
elseif(_infernix_shared_mode MATCHES "^(ON|TRUE|1)$")
  set(INFERNIX_USE_SHARED_LIBS ON)
elseif(_infernix_shared_mode MATCHES "^(OFF|FALSE|0)$")
  set(INFERNIX_USE_SHARED_LIBS OFF)
else()
  message(FATAL_ERROR "INFERNIX_SHARED_LIBS must be AUTO, ON, or OFF; got '${INFERNIX_SHARED_LIBS}'")
endif()

if(INFERNIX_USE_SHARED_LIBS)
  set(INFERNIX_LIB_TYPE SHARED)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
  # Editing an implementation inside a .so relinks only that library, not every downstream binary.
  set(CMAKE_LINK_DEPENDS_NO_SHARED ON)
else()
  set(INFERNIX_LIB_TYPE STATIC)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# Host debug info at full optimization (the code is the same; device code carries -lineinfo):
# a crash's core dump and backtrace resolve to source lines.
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-g> $<$<COMPILE_LANGUAGE:CUDA>:-g>)

if(CMAKE_GENERATOR MATCHES "Ninja")
  if(INFERNIX_USE_SHARED_LIBS)
    set_property(GLOBAL PROPERTY JOB_POOLS infernix_link=4 infernix_heavy_link=1)
  else()
    set_property(GLOBAL PROPERTY JOB_POOLS infernix_link=1 infernix_heavy_link=1)
  endif()
  set(CMAKE_JOB_POOL_LINK infernix_link)
endif()

# Tests also exercise product input, logging and protocol adapters.
set(INFERNIX_BUILD_PRODUCT_SUPPORT OFF)
if(INFERNIX_BUILD_APPS OR BUILD_TESTING)
  set(INFERNIX_BUILD_PRODUCT_SUPPORT ON)
endif()

include(cmake/Dependencies.cmake)
include(cmake/InfernixTargets.cmake)

# Apply warnings to project C++ sources only (after vendored third_party targets are declared,
# and keeping CUDA device compilation flags untouched).
add_compile_options(
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
  $<$<COMPILE_LANGUAGE:CXX>:-Wno-missing-field-initializers>)

# --- Subdirectories ----------------------------------------------------------
add_subdirectory(src)
if(INFERNIX_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
if(INFERNIX_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
