# Copyright (c) 2024 HyperVec Authors. All rights reserved.
#
# This source code is licensed under the Mulan Permissive Software License v2 (the "License") found in the
# LICENSE file in the root directory of this source tree.

# HNSW-only test configuration

set(HYPERVEC_TEST_SRC
  test_index_nndescent.cpp
  test_nn_descent_builder.cpp
  test_index_nsg.cpp
  test_index_nsw.cpp
  test_nsg_builder.cpp
  test_nsw_builder.cpp
  test_index_hnsw_correctness.cpp
  test_hnsw_graph_storage.cpp
  test_graph_storage.cpp
  test_graph_searcher.cpp
  test_opq_lsh_integration.cpp
  test_index_lsh.cpp
  test_opq_matrix.cpp
  test_vector_transform.cpp
  test_index_pre_transform.cpp
  test_rabitq_quantizer.cpp
  test_ivfpq_batched_adc.cpp
  test_inverted_list_scanner.cpp
  test_index_ivf_rabitq.cpp
  test_index_ivf_correctness.cpp
  test_bm25.cpp
  test_text_to_sparse.cpp
  test_heap.cpp
  test_sparse_row.cpp
  test_term_dictionary.cpp
  test_sparse_inverted_index.cpp
  test_hnsw.cpp
  test_callback.cpp
  test_utils.cpp
  test_logger.cpp
  test_search_evaluator.cpp
  test_exact_ground_truth.cpp
  test_search_parameters_factory.cpp
  test_index_factory.cpp
  test_index_rerank.cpp
  test_index_build.cpp
  test_mmap.cpp
  test_factory_tools.cpp
  test_distances_simd.cpp
  test_distances_knn.cpp
  test_omp_threads.cpp
  test_partitioning.cpp
  test_simd_levels.cpp
  test_runtime_simd.cpp
  test_simdlib.cpp
  test_kmeans.cpp
  test_pq.cpp
  test_pq_lookup.cpp
  test_index_pq.cpp
  test_index_ivf_flat.cpp
  test_index_kdtree.cpp
  test_index_ivfpq.cpp
  test_index_hnsw_pq.cpp
  test_lvq.cpp
)

if(HYPERVEC_ENABLE_BM25_ANALYZER)
  list(APPEND HYPERVEC_TEST_SRC test_analyzer.cpp)
endif()

add_executable(hypervec_test ${HYPERVEC_TEST_SRC})

include(${CMAKE_SOURCE_DIR}/cmake/link_to_hypervec_lib.cmake)

link_to_hypervec_lib(hypervec_test)

include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG 58d77fa8070e8cec2dc1ed015d66b454c8d78850 # release-1.12.1
  OVERRIDE_FIND_PACKAGE)
set(BUILD_GMOCK CACHE BOOL OFF)
set(INSTALL_GTEST CACHE BOOL OFF)
FetchContent_MakeAvailable(googletest)

if(NOT EXISTS ${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/gtest-config.cmake
   AND NOT EXISTS ${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/GTestConfig.cmake)
  file(
    WRITE ${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/gtest-config.cmake
    [=[
include(CMakeFindDependencyMacro)
find_dependency(googletest)
if(NOT TARGET GTest::GTest)
  add_library(GTest::GTest INTERFACE IMPORTED)
  target_link_libraries(GTest::GTest INTERFACE GTest::gtest)
endif()
if(NOT TARGET GTest::Main)
  add_library(GTest::Main INTERFACE IMPORTED)
  target_link_libraries(GTest::Main INTERFACE GTest::gtest_main)
endif()
]=])
endif()

find_package(OpenMP REQUIRED)
find_package(GTest CONFIG REQUIRED)

set(OMP_LIB "")
if(MINGW)
  set(OMP_LIB "gomp")
endif()

target_link_libraries(hypervec_test PRIVATE
  OpenMP::OpenMP_CXX
  ${OMP_LIB}
  GTest::gtest_main
)

if(WIN32)
  target_compile_definitions(hypervec_test PRIVATE HYPERVEC_MAIN_LIB)
endif()

include(GoogleTest)
gtest_discover_tests(hypervec_test
  PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

if(HYPERVEC_OPT_LEVEL STREQUAL "dd")
  foreach(level NONE AVX2 INVALID AVX512 AVX512_SPR)
    add_test(NAME RuntimeSimdEnv.${level}
      COMMAND hypervec_test --gtest_filter=RuntimeSimd.Environment)
    set_tests_properties(RuntimeSimdEnv.${level} PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=1;HYPERVEC_SIMD_LEVEL=${level}")
  endforeach()
endif()
