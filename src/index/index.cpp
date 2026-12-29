/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

// -*- c++ -*-

#include <utils/distances/distance_computer.h>
#include <utils/log/exception.h>
#include <utils/log/logger.h>
#include <index/index.h>
#include <utils/common/range_search_result.h>
#include <utils/distances/distances.h>

#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <typeinfo>

#if defined(__GNUG__)
#include <cxxabi.h>
#endif

namespace hypervec {

Index::~Index() {
  HYPERVEC_LOG_INFO(
      "event=index_release status=success type=index dimension=%d vectors=%" PRId64
      " metric=%d",
      d, static_cast<int64_t>(n_total), static_cast<int>(metric_type));
}

std::string IndexTypeName(const Index& index) {
  const char* mangled = typeid(index).name();
#if defined(__GNUG__)
  int status = 0;
  std::unique_ptr<char, void (*)(void*)> demangled(
      abi::__cxa_demangle(mangled, nullptr, nullptr, &status), std::free);
  if (status == 0 && demangled != nullptr) {
    std::string name(demangled.get());
    constexpr const char* kNamespacePrefix = "hypervec::";
    if (name.rfind(kNamespacePrefix, 0) == 0) {
      name.erase(0, std::strlen(kNamespacePrefix));
    }
    return name;
  }
#endif
  return mangled;
}

void Index::Train(idx_t /*n*/, const float* /*x*/) {
  // does nothing by default
}

void Index::Train(idx_t n, const float* x, idx_t /*n_train_q*/,
                  const float* /*xq_train*/) {
  Train(n, x);
}

namespace {

double ElapsedMilliseconds(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

void ValidateBuildInputs(const Index& index, idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT_MSG(index.n_total == 0,
                            "Index::Build: index must be empty");
  HYPERVEC_THROW_IF_NOT_MSG(n > 0, "Index::Build: n must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(x != nullptr, "Index::Build: x must not be null");
}

void ValidateBuildResult(const Index& index, idx_t expected_total) {
  HYPERVEC_THROW_IF_NOT_MSG(
      index.is_trained,
      "Index::Build: Train returned without marking the index as trained");
  HYPERVEC_THROW_IF_NOT_FMT(
      index.n_total == expected_total,
      "Index::Build: Add produced an unexpected vector count (expected %" PRId64
      ", got %" PRId64 ")",
      static_cast<int64_t>(expected_total),
      static_cast<int64_t>(index.n_total));
}

}  // namespace

void Index::Build(idx_t n, const float* x) {
  const auto start = std::chrono::steady_clock::now();
  try {
    ValidateBuildInputs(*this, n, x);
    Train(n, x);
    HYPERVEC_THROW_IF_NOT_MSG(
        is_trained,
        "Index::Build: Train returned without marking the index as trained");
    Add(n, x);
    ValidateBuildResult(*this, n);
    HYPERVEC_LOG_INFO(
        "event=index_build status=success type=%s vectors=%" PRId64
        " dimension=%d elapsed_ms=%.3f",
        IndexTypeName(*this).c_str(), static_cast<int64_t>(n), d,
        ElapsedMilliseconds(start));
  } catch (const std::exception& error) {
    HYPERVEC_LOG_ERROR(
        "event=index_build status=failure type=%s vectors=%" PRId64
        " dimension=%d code=%s reason=%s elapsed_ms=%.3f",
        IndexTypeName(*this).c_str(), static_cast<int64_t>(n), d,
        ClassifyErrorCode(error.what()), error.what(),
        ElapsedMilliseconds(start));
    throw;
  }
}

void Index::Build(idx_t n, const float* x, idx_t n_train_q,
                  const float* xq_train) {
  const auto start = std::chrono::steady_clock::now();
  try {
    ValidateBuildInputs(*this, n, x);
    HYPERVEC_THROW_IF_NOT_MSG(
        n_train_q >= 0,
        "Index::Build: query training count must be non-negative");
    HYPERVEC_THROW_IF_NOT_MSG(
        n_train_q == 0 || xq_train != nullptr,
        "Index::Build: query training data must not be null");
    Train(n, x, n_train_q, xq_train);
    HYPERVEC_THROW_IF_NOT_MSG(
        is_trained,
        "Index::Build: Train returned without marking the index as trained");
    Add(n, x);
    ValidateBuildResult(*this, n);
    HYPERVEC_LOG_INFO(
        "event=index_build status=success type=%s vectors=%" PRId64
        " dimension=%d training_queries=%" PRId64 " elapsed_ms=%.3f",
        IndexTypeName(*this).c_str(), static_cast<int64_t>(n), d,
        static_cast<int64_t>(n_train_q), ElapsedMilliseconds(start));
  } catch (const std::exception& error) {
    HYPERVEC_LOG_ERROR(
        "event=index_build status=failure type=%s vectors=%" PRId64
        " dimension=%d training_queries=%" PRId64
        " code=%s reason=%s elapsed_ms=%.3f",
        IndexTypeName(*this).c_str(), static_cast<int64_t>(n), d,
        static_cast<int64_t>(n_train_q), ClassifyErrorCode(error.what()),
        error.what(), ElapsedMilliseconds(start));
    throw;
  }
}

void Index::RangeSearch(idx_t, const float*, float, RangeSearchResult*,
                         const SearchParameters* /*params*/) const {
  HYPERVEC_THROW_MSG("range Search not implemented");
}

void Index::Assign(idx_t n, const float* x, idx_t* labels, idx_t k) const {
  std::vector<float> distances(n * k);
  Search(n, x, k, distances.data(), labels);
}

void Index::AddWithIds(idx_t /*n*/, const float* /*x*/,
                         const idx_t* /*xids*/) {
  HYPERVEC_THROW_MSG("AddWithIds not implemented for this type of index");
}

size_t Index::RemoveIds(const IDSelector& /*sel*/) {
  HYPERVEC_THROW_MSG("RemoveIds not implemented for this type of index");
  return -1;
}

void Index::Reconstruct(idx_t, float*) const {
  HYPERVEC_THROW_MSG("Reconstruct not implemented for this type of index");
}

void Index::ReconstructBatch(idx_t n, const idx_t* keys, float* recons) const {
  std::mutex exception_mutex;
  std::string exception_string;
#pragma omp parallel for if (n > 1000)
  for (idx_t i = 0; i < n; i++) {
    try {
      Reconstruct(keys[i], &recons[i * d]);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lock(exception_mutex);
      exception_string = e.what();
    }
  }
  if (!exception_string.empty()) {
    HYPERVEC_THROW_MSG(exception_string.c_str());
  }
}

void Index::ReconstructN(idx_t i0, idx_t ni, float* recons) const {
#pragma omp parallel for if (ni > 1000)
  for (idx_t i = 0; i < ni; i++) {
    Reconstruct(i0 + i, recons + i * d);
  }
}

void Index::SearchAndReconstruct(idx_t n, const float* x, idx_t k,
                                   float* distances, idx_t* labels,
                                   float* recons,
                                   const SearchParameters* params) const {
  HYPERVEC_THROW_IF_NOT(k > 0);

  Search(n, x, k, distances, labels, params);
  for (idx_t i = 0; i < n; ++i) {
    for (idx_t j = 0; j < k; ++j) {
      idx_t ij = i * k + j;
      idx_t key = labels[ij];
      float* reconstructed = recons + ij * d;
      if (key < 0) {
        // Fill with NaNs
        memset(reconstructed, -1, sizeof(*reconstructed) * d);
      } else {
        Reconstruct(key, reconstructed);
      }
    }
  }
}

void Index::SearchSubset(idx_t /*n*/, const float* /*x*/, idx_t /*k_base*/,
                          const idx_t* /*base_labels*/, idx_t /*k*/,
                          float* /*distances*/, idx_t* /*labels*/) const {
  HYPERVEC_THROW_MSG("SearchSubset not implemented for this type of index");
}

void Index::Search1(const float*, ResultHandler&, SearchParameters*) const {
  HYPERVEC_THROW_MSG("Search1 not implemented for this type of index");
}

void Index::ComputeResidual(const float* x, float* residual, idx_t key) const {
  Reconstruct(key, residual);
  for (size_t i = 0; i < d; i++) {
    residual[i] = x[i] - residual[i];
  }
}

void Index::ComputeResidualN(idx_t n, const float* xs, float* residuals,
                               const idx_t* keys) const {
#pragma omp parallel for
  for (idx_t i = 0; i < n; ++i) {
    ComputeResidual(&xs[i * d], &residuals[i * d], keys[i]);
  }
}

size_t Index::SaCodeSize() const {
  HYPERVEC_THROW_MSG("standalone codec not implemented for this type of index");
}

void Index::SaEncode(idx_t, const float*, uint8_t*) const {
  HYPERVEC_THROW_MSG("standalone codec not implemented for this type of index");
}

void Index::SaDecode(idx_t, const uint8_t*, float*) const {
  HYPERVEC_THROW_MSG("standalone codec not implemented for this type of index");
}

void Index::AddSaCodes(idx_t, const uint8_t*, const idx_t*) {
  HYPERVEC_THROW_MSG("AddSaCodes not implemented for this type of index");
}

namespace {

// storage that explicitly reconstructs vectors before computing distances
struct GenericDistanceComputer : DistanceComputer {
  size_t d;
  const Index& storage;
  std::vector<float> buf;
  const float* q;

  explicit GenericDistanceComputer(const Index& storage) : storage(storage) {
    d = storage.d;
    buf.resize(d * 2);
  }

  float operator()(idx_t i) override {
    storage.Reconstruct(i, buf.data());
    return fvec_L2sqr(q, buf.data(), d);
  }

  float symmetric_dis(idx_t i, idx_t j) override {
    storage.Reconstruct(i, buf.data());
    storage.Reconstruct(j, buf.data() + d);
    return fvec_L2sqr(buf.data() + d, buf.data(), d);
  }

  void SetQuery(const float* x) override {
    q = x;
  }
};

}  // namespace

DistanceComputer* Index::GetDistanceComputer() const {
  if (metric_type == kMetricL2) {
    return new GenericDistanceComputer(*this);
  } else {
    HYPERVEC_THROW_MSG("GetDistanceComputer() not implemented");
  }
}

void Index::MergeFrom(Index& /* otherIndex */, idx_t /* add_id */) {
  HYPERVEC_THROW_MSG("MergeFrom() not implemented");
}

void Index::CheckCompatibleForMerge(const Index& /* otherIndex */) const {
  HYPERVEC_THROW_MSG("CheckCompatibleForMerge() not implemented");
}

}  // namespace hypervec
