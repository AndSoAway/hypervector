# @lint-ignore-every LICENSELINT
# Copyright (c) 2024 HyperVec Authors. All rights reserved.
# All rights reserved.
#
# This source code is licensed under the Mulan Permissive Software License v2 (the License) found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.16.0 FATAL_ERROR)
if(CMAKE_VERSION VERSION_LESS 3.24.0)
  message(WARNING "CMake version ${CMAKE_VERSION} is less than 3.24.0. "
                  "Consider upgrading CMake to avoid potential issues.")
endif()

set(HYPERVEC_LANGUAGES CXX)

project(HYPERVEC
  VERSION 1.14.1
  DESCRIPTION "A library for efficient similarity search and clustering of dense vectors."
  HOMEPAGE_URL https://github.com/QY-Graph/hypervec
  LANGUAGES CXX)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)

set(HYPERVEC_OPT_LEVEL "generic" CACHE STRING
    "CPU optimization level: generic or dd (runtime AVX2/AVX512 with fallback)")
set_property(CACHE HYPERVEC_OPT_LEVEL PROPERTY STRINGS generic dd)
option(HYPERVEC_ENABLE_MKL "Enable MKL." OFF)
option(HYPERVEC_ENABLE_PYTHON "Build Python extension." OFF)
option(HYPERVEC_ENABLE_C_API "Build C API." OFF)
option(HYPERVEC_ENABLE_EXTRAS "Build extras like benchmarks and demos" OFF)
option(HYPERVEC_USE_LTO "Enable Link-Time optimization" OFF)
option(HYPERVEC_ENABLE_BM25_ANALYZER "Enable cppjieba-based Chinese analyzer" ON)
option(HYPERVEC_ENABLE_EVAL "Build the hypervec_eval command-line tools" OFF)

if(NOT HYPERVEC_OPT_LEVEL MATCHES "^(generic|dd)$")
  message(FATAL_ERROR
    "HYPERVEC_OPT_LEVEL='${HYPERVEC_OPT_LEVEL}' is unavailable. The current "
    "CMake build supports 'generic' and 'dd', not separate ISA libraries.")
endif()

if(HYPERVEC_ENABLE_BM25_ANALYZER)
  set(HYPERVEC_BM25_DICT_INSTALL_DIR
    "${CMAKE_INSTALL_FULL_DATAROOTDIR}/hypervec/dict")
  add_subdirectory(third_party/cppjieba)
endif()

add_subdirectory(src)

if(HYPERVEC_ENABLE_PYTHON)
  add_subdirectory(src/python)
endif()

# CTest must be included before subdirectories that register tests.
include(CTest)

if(HYPERVEC_ENABLE_EVAL)
  add_subdirectory(tools/eval)
endif()

if(HYPERVEC_ENABLE_EXTRAS)
  add_subdirectory(test/examples/cpp)
endif()
if(BUILD_TESTING)
  add_subdirectory(test/unit_tests)
  if(NOT HYPERVEC_UNIT_TESTS_ONLY)
    add_subdirectory(test/benchmarks)
  endif()
endif()
