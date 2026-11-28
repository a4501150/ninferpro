infernix_add_test(infernix_artifact_reader_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reader.cpp"
  LIBRARIES infernix_artifact)

infernix_add_test(infernix_artifact_materialization_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_materialization.cpp" "${CMAKE_CURRENT_LIST_DIR}/materialization_cuda_errors.cpp"
  LIBRARIES infernix_artifact)

if(NOT WIN32)
  # Export the test's CUDA runtime interposers so calls from both shared and static
  # infernix_artifact/infernix_core bind to them and forward via dlsym(RTLD_NEXT, ...).
  set_target_properties(infernix_artifact_materialization_test PROPERTIES ENABLE_EXPORTS ON)
  target_link_libraries(infernix_artifact_materialization_test PRIVATE ${CMAKE_DL_LIBS})
endif()

add_test(NAME infernix_artifact_writer_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/writer_interop.py"
    $<TARGET_FILE:infernix_artifact_materialization_test>)

set_tests_properties(
  infernix_artifact_writer_interop_test
  PROPERTIES SKIP_RETURN_CODE 77)

set_tests_properties(
  infernix_artifact_materialization_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Flash-Next expert banks and block-scaled FP8 written by Python and accepted by the C++ reader.
add_test(NAME infernix_artifact_flash_next_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/flash_next_interop.py"
    $<TARGET_FILE:infernix_artifact_reader_test>)
