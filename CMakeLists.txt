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
  "Build internal libraries as shared objects on Unix (AUTO: ON when tests or benchmarks are enabled, OFF for release/Windows)")
set_property(CACHE INFERNIX_SHARED_LIBS PROPERTY STRINGS AUTO ON OFF)

string(TOUPPER "${INFERNIX_SHARED_LIBS}" _infernix_shared_mode)
if(_infernix_shared_mode STREQUAL "AUTO")
  if(NOT WIN32 AND (BUILD_TESTING OR INFERNIX_BUILD_BENCHMARKS))
    set(INFERNIX_USE_SHARED_LIBS ON)
  else()
    set(INFERNIX_USE_SHARED_LIBS OFF)
  endif()
elseif(_infernix_shared_mode MATCHES "^(ON|TRUE|1)$")
  if(WIN32)
    message(FATAL_ERROR "INFERNIX_SHARED_LIBS=ON is not supported on Windows/MSVC")
  endif()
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
# No C++20 modules: no dependency scan (MSBuild names its output by source file name, so a
# target's same-named sources, such as the five causal-cache plan.cpp, overwrite each other's).
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(MSVC)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
  # Sources are UTF-8. Without /utf-8 MSVC reads them in the system code page, and the bundled fmt
  # rejects any code page but UTF-8 (a stock English or German Windows uses 1252).
  add_compile_options(
    $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
  # CUDA's static runtime requests LIBCMT even when the application and vcpkg dependencies use
  # the project-wide /MD runtime. Keep one CRT in the final process.
  add_link_options($<HOST_LINK:/NODEFAULTLIB:LIBCMT>)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT MSVC)
  # Host debug info at full optimization (the code is the same; device code carries -lineinfo):
  # a crash's core dump and backtrace resolve to source lines.
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-g> $<$<COMPILE_LANGUAGE:CUDA>:-g>)
endif()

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

if(NOT MSVC)
  # Apply warnings to project C++ sources only (after vendored third_party targets are declared,
  # and keeping CUDA device compilation flags untouched).
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-missing-field-initializers>)
endif()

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
