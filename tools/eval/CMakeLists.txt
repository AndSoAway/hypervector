# Copyright (c) 2024 HyperVec Authors. All rights reserved.
#
# This source code is licensed under the Mulan Permissive Software License v2 (the "License") found in the
# LICENSE file in the root directory of this source tree.

add_library(hypervec_eval_support STATIC
  artifact_fingerprint.cpp
  index_format_identity.cpp
  json_value.cpp
  process_memory.cpp
  provenance.cpp)
# The eval/-prefixed include form and index_format_identity.cpp's use of the
# persistence registry headers both need paths beyond this directory.
target_include_directories(hypervec_eval_support
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
         "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(hypervec_eval_support PUBLIC hypervec)

# Hardware-accelerated SHA-256 for artifact fingerprints when OpenSSL is
# available; the built-in portable implementation is used otherwise.
find_package(OpenSSL QUIET)
if(OpenSSL_FOUND)
  target_compile_definitions(hypervec_eval_support PRIVATE
    HYPERVEC_EVAL_USE_OPENSSL=1)
  target_link_libraries(hypervec_eval_support PUBLIC OpenSSL::Crypto)
endif()

add_executable(hypervec_eval main.cpp)
target_link_libraries(hypervec_eval PRIVATE hypervec hypervec_eval_support)

add_executable(hypervec_dataset dataset_main.cpp)
target_link_libraries(hypervec_dataset PRIVATE hypervec)

add_executable(hypervec_ground_truth ground_truth_main.cpp)
target_link_libraries(hypervec_ground_truth PRIVATE hypervec
  hypervec_eval_support)

add_executable(hypervec_build index_build_main.cpp)
target_link_libraries(hypervec_build PRIVATE hypervec hypervec_eval_support)

add_executable(hypervec_compare compare_main.cpp compare_html.cpp)
target_link_libraries(hypervec_compare PRIVATE hypervec_eval_support)

foreach(target
    hypervec_eval
    hypervec_dataset
    hypervec_build
    hypervec_compare)
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
endforeach()

install(PROGRAMS convert_hdf5.py
  DESTINATION ${CMAKE_INSTALL_BINDIR}
  RENAME hypervec_convert_hdf5
)
install(PROGRAMS dual_process_runner.py
  DESTINATION ${CMAKE_INSTALL_BINDIR}
  RENAME hypervec_dual_process
)
install(PROGRAMS bench_sift1m.py
  DESTINATION ${CMAKE_INSTALL_BINDIR}
  RENAME hypervec_bench_sift1m
)

install(TARGETS
  hypervec_eval
  hypervec_dataset
  hypervec_ground_truth
  hypervec_build
  hypervec_compare
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(BUILD_TESTING)
  add_test(NAME HypervecEval.Help COMMAND hypervec_eval --help)
  add_test(NAME HypervecDataset.Help COMMAND hypervec_dataset --help)
  add_test(NAME HypervecGroundTruth.Help COMMAND hypervec_ground_truth --help)
  add_test(NAME HypervecBuild.Help COMMAND hypervec_build --help)
  add_test(NAME HypervecBuild.ListIndexes COMMAND hypervec_build --list-indexes)
  add_test(NAME HypervecCompare.Help COMMAND hypervec_compare --help)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME HypervecEval.Pipeline
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/test_eval_pipeline.py
              $<TARGET_FILE:hypervec_ground_truth>
              $<TARGET_FILE:hypervec_build>
              $<TARGET_FILE:hypervec_eval>
              $<TARGET_FILE:hypervec_compare>)
    add_test(NAME HypervecCompare.Functional
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/test_compare.py
              $<TARGET_FILE:hypervec_compare>)
    add_test(NAME HypervecDualProcess.Functional
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/test_dual_process_runner.py)
    add_test(NAME HypervecLifecycleLogging
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/test_lifecycle_logging.py
              $<TARGET_FILE:hypervec_ground_truth>
              $<TARGET_FILE:hypervec_build>
              $<TARGET_FILE:hypervec_eval>)
    add_test(NAME HypervecBenchSift1m.Help
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/bench_sift1m.py --help)
    add_test(NAME HypervecHdf5Converter
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/test_convert_hdf5.py
              ${CMAKE_CURRENT_SOURCE_DIR}/convert_hdf5.py)
  endif()
endif()
