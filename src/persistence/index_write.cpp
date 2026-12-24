/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 *
 * HNSW-only index write implementation
 */

#include <utils/log/assert.h>
#include <utils/log/logger.h>
#include <persistence/index_io.h>
#include <persistence/index_write_utils.h>
#include <persistence/io.h>
#include <persistence/io_macros.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace hypervec {

static void write_index_header(const Index& idx, IOWriter* f) {
  WRITE1(idx.d);
  WRITE1(idx.n_total);
  idx_t dummy = 1 << 20;
  WRITE1(dummy);
  WRITE1(dummy);
  WRITE1(idx.is_trained);
  int metric = (int)idx.metric_type;
  WRITE1(metric);
  if (idx.metric_type > 1) {
    WRITE1(idx.metric_arg);
  }
}

static void WriteIndexImpl(const Index* index, IOWriter* f, int io_flags) {
  (void)io_flags;
  uint32_t h = index->fourcc();
  WRITE1(h);
  write_index_header(*index, f);
  index->write_body(f);
}

void WriteIndex(const Index* index, IOWriter* f, int io_flags) {
  thread_local int log_depth = 0;
  const bool log_outermost = (log_depth == 0);
  ++log_depth;
  struct DepthReset {
    int* depth;
    ~DepthReset() { --*depth; }
  } depth_reset{&log_depth};
  const auto start = std::chrono::steady_clock::now();
  const std::string source =
      (f != nullptr && !f->name.empty()) ? f->name : std::string("-");
  std::string type_name = "-";
  try {
    HYPERVEC_THROW_IF_NOT_MSG(index != nullptr,
                              "WriteIndex: index must not be null");
    type_name = IndexTypeName(*index);
    WriteIndexImpl(index, f, io_flags);
    if (log_outermost) {
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start)
              .count();
      HYPERVEC_LOG_INFO(
          "event=index_save status=success type=%s path=%s dimension=%d "
          "vectors=%lld metric=%s io_flags=0x%x elapsed_ms=%.3f",
          type_name.c_str(), source.c_str(), index->d,
          static_cast<long long>(index->n_total),
          MetricTypeName(index->metric_type), io_flags, elapsed_ms);
    }
  } catch (const std::exception& error) {
    if (log_outermost) {
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start)
              .count();
      HYPERVEC_LOG_ERROR(
          "event=index_save status=failure type=%s path=%s io_flags=0x%x "
          "code=%s reason=%s elapsed_ms=%.3f",
          type_name.c_str(), source.c_str(), io_flags,
          ClassifyErrorCode(error.what()), error.what(), elapsed_ms);
    }
    throw;
  }
}

void write_ProductQuantizer(const ProductQuantizer* pq, IOWriter* f) {
  uint32_t h = fourcc("PqPq");
  WRITE1(h);
  write_pq(*pq, f);
}

void write_ProductQuantizer(const ProductQuantizer* pq, const char* fname) {
  std::unique_ptr<IOWriter> f(new FileIOWriter(fname));
  write_ProductQuantizer(pq, f.get());
}

void write_LocalVectorQuantizer(const LocalVectorQuantizer* lvq, IOWriter* f) {
  uint32_t h = fourcc("LvQq");
  WRITE1(h);
  write_lvq(*lvq, f);
}

void write_LocalVectorQuantizer(const LocalVectorQuantizer* lvq,
                                const char* fname) {
  std::unique_ptr<IOWriter> f(new FileIOWriter(fname));
  write_LocalVectorQuantizer(lvq, f.get());
}

void WriteIndex(const Index* index, FILE* f, int io_flags) {
  FileIOWriter writer(f);
  WriteIndex(index, &writer, io_flags);
}

void WriteIndex(const Index* index, const char* fname, int io_flags) {
  const auto start = std::chrono::steady_clock::now();
  std::unique_ptr<IOWriter> writer;
  try {
    writer = std::unique_ptr<IOWriter>(new FileIOWriter(fname));
  } catch (const std::exception& error) {
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start)
            .count();
    const std::string type_name =
        index != nullptr ? IndexTypeName(*index) : std::string("-");
    HYPERVEC_LOG_ERROR(
        "event=index_save status=failure type=%s path=%s io_flags=0x%x "
        "code=%s reason=%s elapsed_ms=%.3f",
        type_name.c_str(), fname != nullptr ? fname : "-", io_flags,
        ClassifyErrorCode(error.what()), error.what(), elapsed_ms);
    throw;
  }
  WriteIndex(index, writer.get(), io_flags);
}

}  // namespace hypervec
