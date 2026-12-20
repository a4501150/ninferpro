find_package(Python3 REQUIRED COMPONENTS Interpreter)

include(cmake/InfernixTests.cmake)
include(cmake/CoreTests.cmake)
include(artifact/tests.cmake)
include(cmake/RuntimeTests.cmake)
include(cmake/ProductTests.cmake)
include(cmake/BenchSupportTests.cmake)
include(models/offload/tests.cmake)
include(models/common/tests.cmake)
include(models/qwen_common/tests.cmake)
include(models/qwen4/tests.cmake)
include(models/glm5_next/tests.cmake)
include(models/deepseek_v41/tests.cmake)
include(ops/tests.cmake)

# Suite-wide scheduling rules, applied after every registration so new entries follow them:
# - an entry that loads a real artifact (name contains "_real") holds most of the device and its
#   pinned host memory, so it runs alone (RUN_SERIAL), labelled "gpu;real" (`ctest -LE real`
#   runs the rest) and skips (77) without its artifact;
# - every entry has a timeout, so a hung wait fails its entry instead of stalling the run.
get_property(infernix_registered_tests DIRECTORY PROPERTY TESTS)
foreach(test_name IN LISTS infernix_registered_tests)
  if(test_name MATCHES "_real")
    set_tests_properties(${test_name} PROPERTIES
      RUN_SERIAL TRUE LABELS "gpu;real" SKIP_RETURN_CODE 77)
  endif()
  get_test_property(${test_name} TIMEOUT test_timeout)
  if(NOT test_timeout)
    if(test_name MATCHES "_real")
      set_tests_properties(${test_name} PROPERTIES TIMEOUT 3600)
    else()
      set_tests_properties(${test_name} PROPERTIES TIMEOUT 900)
    endif()
  endif()
endforeach()
