# Copyright (c) 2024 HyperVec Authors. All rights reserved.
#
# This source code is licensed under the Mulan Permissive Software License v2 (the "License") found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.10)

project(hypervec VERSION 1.0.0)

# =============================================================================
# Minimal HNSW-only HyperVec Build Configuration
# =============================================================================

set(HYPERVEC_SRC
  eval/exact_ground_truth.cpp
  eval/search_evaluator.cpp
  eval/semantic_metric.cpp
  eval/vector_dataset.cpp
  index/index_factory.cpp
  index/search_parameters_factory.cpp
  index/refine/index_rerank.cpp
  index/refine/rerank_kernels.cpp
  index/graph/graph_searcher.cpp
  index/graph/graph_storage.cpp
  index/graph/graph_validation.cpp
  index/graph/neighbor_pruner.cpp
  index/graph/paged_graph_storage.cpp
  index/graph/vamana_builder.cpp
  index/diskann/diskann_searcher.cpp
  index/diskann/diskann_storage.cpp
  index/diskann/index_diskann.cpp
  persistence/page_cache.cpp
  persistence/random_access_io.cpp
  index/nndescent/index_nndescent.cpp
  index/nsg/index_nsg.cpp
  index/nsw/index_nsw.cpp
  index/graph/nn_descent_builder.cpp
  index/graph/nsg_builder.cpp
  index/graph/nsw_builder.cpp
  persistence/nndescent_io.cpp
  persistence/nsg_nsw_io.cpp
  index/hnsw/hnsw_graph_storage.cpp
  persistence/opq_lsh_io.cpp
  index/lsh/index_lsh.cpp
  index/opq/index_opq.cpp
  index/opq/opq_matrix.cpp
  index/opq/vector_transform.cpp
  index/pretransform/index_pre_transform.cpp
  quantization/quantizer.cpp
  quantization/rabitq/rabitq_quantizer.cpp
  quantization/rabitq/rabitq_kernels.cpp
  quantization/rabitq/index_ivf_rabitq.cpp
  quantization/pq/pq_quantizer_adapter.cpp
  quantization/lvq/lvq_quantizer_adapter.cpp
  index/ivf/inverted_list_scanner.cpp
  index/index.cpp
  index/ivf/index_ivf.cpp
  index/ivf/index_ivf_flat.cpp
  index/flat/index_flat.cpp
  index/flat/index_flat_codes.cpp
  index/kdtree/index_kdtree.cpp
  index/hnsw/index_hnsw.cpp
  index/hnsw/index_hnsw_pq.cpp
  index/hnsw/index_hnsw_lvq.cpp
  index/hnsw/hnsw.cpp
  index/hnsw/visited_table.cpp
  index/idmap/index_id_map.cpp
  index/refine/index_refine.cpp
  invlists/inverted_lists.cpp
  persistence/index_clone.cpp
  utils/common/interrupt_callback.cpp
  utils/common/buffer_list.cpp
  utils/common/range_search_result.cpp
  utils/log/exception.cpp
  utils/log/logger.cpp
  utils/config/runtime_config.cpp
  persistence/index_read.cpp
  persistence/index_write.cpp
  persistence/io.cpp
  persistence/mapped_io.cpp
  utils/structures/heap.cpp
  utils/structures/random.cpp
  utils/structures/sorting.cpp
  utils/structures/partitioning.cpp
  utils/structures/sparse_row.cpp
  utils/structures/term_dictionary.cpp
  utils/algo/kmeans/kmeans.cpp
  utils/algo/bm25/bm25.cpp
  utils/algo/bm25/inverted_index.cpp
  utils/algo/bm25/text_to_sparse.cpp
  quantization/pq/pq.cpp
  quantization/pq/pq_distance_computer.cpp
  quantization/pq/index_pq.cpp
  quantization/pq/index_ivfpq.cpp
  quantization/lvq/lvq.cpp
  quantization/lvq/lvq_distance_computer.cpp
  quantization/lvq/index_lvq.cpp
  quantization/lvq/index_ivflvq.cpp
  utils/utils.cpp
  utils/distances/distances.cpp
  utils/distances/distances_fused.cpp
  utils/distances/distances_simd.cpp
  utils/distances/extra_distances.cpp
  utils/selector/id_selector.cpp
  utils/simd/simd_levels.cpp
)

set(HYPERVEC_HEADERS
  include/eval/exact_ground_truth.h
  include/eval/search_evaluator.h
  include/eval/semantic_metric.h
  include/eval/vector_dataset.h
  include/index/index_factory.h
  include/index/search_parameters_factory.h
  include/index/refine/index_rerank.h
  include/index/refine/rerank_kernels.h
  include/index/graph/graph_searcher.h
  include/index/graph/graph_storage.h
  include/index/graph/graph_validation.h
  include/index/graph/neighbor_pruner.h
  include/index/graph/paged_graph_storage.h
  include/index/graph/vamana_builder.h
  include/index/graph/visited_table.h
  include/index/diskann/diskann_searcher.h
  include/index/diskann/diskann_storage.h
  include/index/diskann/index_diskann.h
  include/persistence/page_cache.h
  include/persistence/random_access_io.h
  include/index/nndescent/index_nndescent.h
  include/index/graph/nn_descent_builder.h
  include/index/hnsw/hnsw_graph_storage.h
  include/utils/structures/span.h
  include/index/lsh/index_lsh.h
  include/index/opq/index_opq.h
  include/index/opq/opq_matrix.h
  include/index/opq/vector_transform.h
  include/index/pretransform/index_pre_transform.h
  include/quantization/quantizer.h
  include/quantization/rabitq/rabitq_quantizer.h
  include/quantization/rabitq/rabitq_kernels.h
  include/quantization/rabitq/index_ivf_rabitq.h
  include/quantization/pq/pq_quantizer_adapter.h
  include/quantization/lvq/lvq_quantizer_adapter.h
  include/index/ivf/inverted_list_scanner.h
  include/index/index.h
  include/index/ivf/index_ivf.h
  include/index/ivf/index_ivf_flat.h
  include/utils/distances/metric_type.h
  include/utils/log/assert.h
  include/utils/log/exception.h
  include/utils/log/logger.h
  include/utils/config/runtime_config.h
  include/utils/common/platform_macros.h
  include/utils/distances/distance_computer.h
  include/utils/structures/maybe_owned_vector.h
  include/index/flat/index_flat.h
  include/index/flat/index_flat_codes.h
  include/index/kdtree/index_kdtree.h
  include/index/hnsw/index_hnsw.h
  include/index/nsg/index_nsg.h
  include/index/nsw/index_nsw.h
  include/index/graph/nsg_builder.h
  include/index/graph/nsw_builder.h
  include/index/hnsw/index_hnsw_pq.h
  include/index/hnsw/index_hnsw_lvq.h
  include/index/hnsw/hnsw.h
  include/index/hnsw/visited_table.h
  include/index/idmap/index_id_map.h
  include/persistence/index_clone.h
  include/utils/common/interrupt_callback.h
  include/utils/common/buffer_list.h
  include/utils/common/range_search_result.h
  include/persistence/io.h
  include/persistence/io_macros.h
  include/persistence/mapped_io.h
  include/utils/utils.h
  include/utils/structures/heap.h
  include/utils/structures/random.h
  include/utils/structures/sorting.h
  include/utils/structures/sparse_row.h
  include/utils/structures/term_dictionary.h
  include/utils/algo/kmeans/kmeans.h
  include/utils/algo/bm25/text_to_sparse.h
  include/utils/algo/sparse_vector/sparse_inverted_index.h
  include/utils/algo/bm25/analyzer.h
  include/utils/algo/bm25/bm25.h
  include/utils/algo/bm25/inverted_index.h
  include/quantization/pq/pq.h
  include/quantization/pq/pq_distance_computer.h
  include/quantization/pq/index_pq.h
  include/quantization/pq/index_ivfpq.h
  include/quantization/lvq/lvq.h
  include/quantization/lvq/lvq_distance_computer.h
  include/quantization/lvq/index_lvq.h
  include/quantization/lvq/index_ivflvq.h
  include/utils/distances/distances.h
  include/utils/simd/simd_levels.h
)

# Export HYPERVEC_HEADERS variable to parent scope.
set(HYPERVEC_HEADERS ${HYPERVEC_HEADERS} PARENT_SCOPE)

add_library(hypervec ${HYPERVEC_SRC})
add_library(hypervec::hypervec ALIAS hypervec)

if(HYPERVEC_OPT_LEVEL STREQUAL "dd")
  if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" OR
     NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    message(FATAL_ERROR "dd currently requires x86-64 and GCC or Clang; use generic")
  endif()
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-mavx2 -mfma" HYPERVEC_COMPILER_HAS_AVX2)
  if(NOT HYPERVEC_COMPILER_HAS_AVX2)
    message(FATAL_ERROR "dd requires compiler support for AVX2/FMA; use generic")
  endif()
  # Only kernel objects may contain optional ISA instructions. Neither callers
  # nor the dispatcher inherit AVX flags, including installed consumers.
  add_library(hypervec_avx2_kernels OBJECT
    utils/distances/distances_simd.cpp
    quantization/rabitq/rabitq_kernels.cpp
    index/refine/rerank_kernels.cpp)
  target_include_directories(hypervec_avx2_kernels PRIVATE
    include ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(hypervec_avx2_kernels PRIVATE -mavx2 -mfma)
  target_compile_definitions(hypervec_avx2_kernels PRIVATE
    HYPERVEC_ENABLE_DD COMPILE_SIMD_AVX2 THE_SIMD_LEVEL=SIMDLevel::AVX2)
  set_target_properties(hypervec_avx2_kernels PROPERTIES
    POSITION_INDEPENDENT_CODE ON INTERPROCEDURAL_OPTIMIZATION OFF)
  target_sources(hypervec PRIVATE $<TARGET_OBJECTS:hypervec_avx2_kernels>)
  # Inline template dispatch in public headers must agree with the core.
  target_compile_definitions(hypervec PUBLIC HYPERVEC_ENABLE_DD COMPILE_SIMD_AVX2)

  check_cxx_compiler_flag("-mavx512f -mavx512dq -mavx512bw -mavx512vl"
    HYPERVEC_COMPILER_HAS_AVX512)
  if(HYPERVEC_COMPILER_HAS_AVX512)
    add_library(hypervec_avx512_kernels OBJECT utils/distances/distances_simd.cpp)
    target_include_directories(hypervec_avx512_kernels PRIVATE
      include ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(hypervec_avx512_kernels PRIVATE
      -mavx2 -mfma -mavx512f -mavx512dq -mavx512bw -mavx512vl)
    target_compile_definitions(hypervec_avx512_kernels PRIVATE
      HYPERVEC_ENABLE_DD COMPILE_SIMD_AVX2 COMPILE_SIMD_AVX512
      HYPERVEC_FP32_AVX512_KERNELS THE_SIMD_LEVEL=SIMDLevel::AVX512)
    set_target_properties(hypervec_avx512_kernels PROPERTIES
      POSITION_INDEPENDENT_CODE ON INTERPROCEDURAL_OPTIMIZATION OFF)
    target_sources(hypervec PRIVATE $<TARGET_OBJECTS:hypervec_avx512_kernels>)
    target_compile_definitions(hypervec PUBLIC COMPILE_SIMD_AVX512)
  endif()
endif()

# ---------------------------------------------------------------------------
# cppjieba (Chinese segmentation, header-only + dict files)
#
# The analyzer is compiled only when HYPERVEC_ENABLE_BM25_ANALYZER is ON; the
# cppjieba headers themselves are vendored under third_party/cppjieba and never
# downloaded at configure time, so offline builds stay reproducible.
# ---------------------------------------------------------------------------
if(HYPERVEC_ENABLE_BM25_ANALYZER)
  target_sources(hypervec PRIVATE utils/algo/bm25/analyzer_cn.cpp)
  target_link_libraries(hypervec PRIVATE cppjieba_iface)
  # HYPERVEC_DEFAULT_DICT_DIR is baked from the install layout; callers can
  # override it at run time with the HYPERVEC_DICT_DIR environment variable.
  target_compile_definitions(hypervec
    PUBLIC HYPERVEC_ENABLE_BM25_ANALYZER
    PRIVATE HYPERVEC_DEFAULT_DICT_DIR="${HYPERVEC_BM25_DICT_INSTALL_DIR}")
endif()

target_include_directories(hypervec PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>)
target_include_directories(hypervec PRIVATE
  ${PROJECT_SOURCE_DIR})

set_target_properties(hypervec PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  WINDOWS_EXPORT_ALL_SYMBOLS ON
)

if(WIN32)
  target_compile_definitions(hypervec PRIVATE HYPERVEC_MAIN_LIB)
endif()

if(WIN32)
  set_target_properties(hypervec PROPERTIES LINK_FLAGS "-Wl,--export-all-symbols")
endif()

string(FIND "${CMAKE_CXX_FLAGS}" "FINTEGER" finteger_idx)
if (${finteger_idx} EQUAL -1)
  target_compile_definitions(hypervec PRIVATE FINTEGER=int)
endif()

find_package(OpenMP REQUIRED)
target_link_libraries(hypervec PUBLIC OpenMP::OpenMP_CXX)

find_package(BLAS REQUIRED)
target_link_libraries(hypervec PRIVATE ${BLAS_LIBRARIES})

find_package(LAPACK REQUIRED)
target_link_libraries(hypervec PRIVATE ${LAPACK_LIBRARIES})

install(TARGETS hypervec
  EXPORT hypervec-targets
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

foreach(header ${HYPERVEC_HEADERS})
  get_filename_component(dir ${header} DIRECTORY )
  install(FILES ${header}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/${dir}
  )
endforeach()

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  "${PROJECT_BINARY_DIR}/cmake/hypervec-config-version.cmake"
  VERSION ${CMAKE_PROJECT_VERSION}
  COMPATIBILITY AnyNewerVersion
)

configure_file(${CMAKE_SOURCE_DIR}/cmake/hypervec-config.cmake.in
  ${PROJECT_BINARY_DIR}/cmake/hypervec-config.cmake
  COPYONLY)
install(FILES ${PROJECT_BINARY_DIR}/cmake/hypervec-config.cmake
  ${PROJECT_BINARY_DIR}/cmake/hypervec-config-version.cmake
  DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/hypervec
)

install(EXPORT hypervec-targets
  DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/hypervec
)
