/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <persistence/index_write_utils.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <index/ivf/inverted_list_scanner.h>
#include <invlists/inverted_lists.h>
#include <quantization/rabitq/index_ivf_rabitq.h>
#include <utils/log/assert.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace hypervec {
namespace {

float SquaredNorm(const float* vector, idx_t dimension, const char* operation) {
  double norm = 0.0;
  for (idx_t i = 0; i < dimension; ++i) {
    HYPERVEC_THROW_IF_NOT_FMT(std::isfinite(vector[i]),
                              "%s: non-finite value at offset %zu", operation,
                              static_cast<size_t>(i));
    norm += static_cast<double>(vector[i]) * vector[i];
  }
  HYPERVEC_THROW_IF_NOT_FMT(
      std::isfinite(norm) &&
          norm <= static_cast<double>((std::numeric_limits<float>::max)()),
      "%s: norm is not representable", operation);
  return static_cast<float>(norm);
}

void ValidateVectors(idx_t n, const float* vectors, idx_t dimension,
                     const char* operation) {
  HYPERVEC_THROW_IF_NOT_FMT(n >= 0, "%s: n must be non-negative", operation);
  HYPERVEC_THROW_IF_NOT_FMT(
      n == 0 || vectors != nullptr,
      "%s: vector input must not be null when n is positive", operation);
  mul_no_overflow(static_cast<size_t>(n), static_cast<size_t>(dimension),
                  "RaBitQ vector element count");
  for (idx_t row = 0; row < n; ++row) {
    SquaredNorm(vectors + row * dimension, dimension, operation);
  }
}

void EncodeResidualBatches(const RaBitQQuantizer& quantizer,
                           const std::vector<float>& centroids,
                           const idx_t* centroid_ids, idx_t count,
                           const float* vectors, uint8_t* codes) {
  constexpr idx_t kBatchSize = 256;
  if (count == 0) {
    return;
  }
  const idx_t dimension = quantizer.Dimension();
  const idx_t batch_capacity = std::min(count, kBatchSize);
  const size_t scratch_size = mul_no_overflow(
      static_cast<size_t>(batch_capacity), static_cast<size_t>(dimension),
      "IndexIVFRaBitQ residual batch");
  const idx_t batches = 1 + (count - 1) / kBatchSize;
  std::vector<std::exception_ptr> exceptions;
#ifdef _OPENMP
  const int threads =
      std::min({32, omp_get_max_threads(),
                static_cast<int>(std::min<idx_t>(batches, 32))});
#pragma omp parallel if (batches > 1) num_threads(threads)
#endif
  {
    std::vector<float> residuals(scratch_size);
#pragma omp for schedule(static)
    for (idx_t batch = 0; batch < batches; ++batch) {
      try {
        const idx_t begin = batch * kBatchSize;
        const idx_t batch_count = std::min(kBatchSize, count - begin);
        for (idx_t local = 0; local < batch_count; ++local) {
          const idx_t row = begin + local;
          const float* centroid =
              centroids.data() +
              centroid_ids[static_cast<size_t>(row)] * dimension;
          const float* vector = vectors + row * dimension;
          float* residual = residuals.data() + local * dimension;
          for (idx_t column = 0; column < dimension; ++column) {
            residual[column] = vector[column] - centroid[column];
          }
        }
        quantizer.Encode(
            batch_count, residuals.data(),
            codes + static_cast<size_t>(begin) * quantizer.CodeSize());
      } catch (...) {
#pragma omp critical
        exceptions.push_back(std::current_exception());
      }
    }
  }
  if (!exceptions.empty()) {
    std::rethrow_exception(exceptions.front());
  }
}

class RaBitQInvertedListScanner final : public InvertedListScanner {
 public:
  RaBitQInvertedListScanner(const RaBitQQuantizer& quantizer,
                            const std::vector<float>& coarse_centroids,
                            std::shared_ptr<const std::vector<float>>
                                rotated_centroids,
                            idx_t dimension, idx_t list_count,
                            bool by_residual_flag)
      : InvertedListScanner(kMetricL2, quantizer.CodeSize()),
        quantizer_(quantizer),
        coarse_centroids_(coarse_centroids),
        rotated_centroids_(std::move(rotated_centroids)),
        dimension_(dimension),
        list_count_(list_count),
        by_residual_(by_residual_flag),
        transformed_query_(quantizer.RotatedDimension()),
        residual_rotated_query_(quantizer.RotatedDimension()) {
    HYPERVEC_THROW_IF_NOT_MSG(
        dimension > 0 && quantizer.Dimension() == dimension,
        "RaBitQ scanner dimension does not match the quantizer");
    HYPERVEC_THROW_IF_NOT_MSG(list_count > 0,
                              "RaBitQ scanner list count must be positive");
    const size_t expected_centroid_count = mul_no_overflow(
        static_cast<size_t>(list_count), static_cast<size_t>(dimension),
        "RaBitQ scanner coarse centroid count");
    HYPERVEC_THROW_IF_NOT_MSG(
        coarse_centroids.size() == expected_centroid_count,
        "RaBitQ scanner coarse centroid table has an invalid size");
    HYPERVEC_THROW_IF_NOT_MSG(
        !by_residual_ ||
            (rotated_centroids_ != nullptr &&
             rotated_centroids_->size() ==
                 mul_no_overflow(static_cast<size_t>(list_count_),
                                 quantizer_.RotatedDimension(),
                                 "RaBitQ scanner rotated centroid count")),
        "RaBitQ scanner rotated centroid table has an invalid size");
  }

  void SetQuery(const float* query) override {
    HYPERVEC_THROW_IF_NOT_MSG(query != nullptr,
                              "RaBitQ scanner query must not be null");
    query_ = query;
    query_ready_ = false;
    if (by_residual_) {
      // Rotation is linear.  Transform q once per query and subtract the
      // cached R(c) in SetList instead of recomputing R(q-c) for every probe.
      quantizer_.Transform(query_, transformed_query_.data());
    } else {
      PrepareQuery(query_);
    }
  }

  void SetList(idx_t list_no, float coarse_distance) override {
    HYPERVEC_THROW_IF_NOT_MSG(
        query_ != nullptr,
        "RaBitQ scanner SetQuery must be called before SetList");
    HYPERVEC_THROW_IF_NOT_MSG(
        list_no >= 0 && list_no < list_count_,
        "RaBitQ scanner list id is outside the coarse centroid table");
    if (!by_residual_) {
      return;
    }

    HYPERVEC_THROW_IF_NOT_MSG(
        std::isfinite(coarse_distance) && coarse_distance >= 0.0F,
        "RaBitQ scanner coarse distance is invalid");
    // SearchPreassigned permits callers to omit Dq (passing nullptr, which
    // becomes 0.0F) and does not guarantee its accuracy. Recompute the
    // residual norm from the centroid so distances stay correct either way.
    const float* centroid =
        coarse_centroids_.data() + static_cast<size_t>(list_no) * dimension_;
    double residual_norm_squared = 0.0;
    for (idx_t i = 0; i < dimension_; ++i) {
      const double difference =
          static_cast<double>(query_[i]) - static_cast<double>(centroid[i]);
      HYPERVEC_THROW_IF_NOT_FMT(
          std::isfinite(difference),
          "RaBitQ scanner non-finite residual value at offset %zu",
          static_cast<size_t>(i));
      residual_norm_squared += difference * difference;
    }
    HYPERVEC_THROW_IF_NOT_MSG(
        std::isfinite(residual_norm_squared) &&
            residual_norm_squared <=
                static_cast<double>((std::numeric_limits<float>::max)()),
        "RaBitQ scanner residual norm is not representable");
    const size_t rotated_dimension = quantizer_.RotatedDimension();
    const float* rotated_centroid =
        rotated_centroids_->data() +
        static_cast<size_t>(list_no) * rotated_dimension;
    for (size_t i = 0; i < rotated_dimension; ++i) {
      residual_rotated_query_[i] =
          transformed_query_[i] - rotated_centroid[i];
    }
    query_norm_squared_ = static_cast<float>(residual_norm_squared);
    quantizer_.PrepareSimdQuery(residual_rotated_query_.data(), &simd_ctx_);
    query_ready_ = true;
  }

  float DistanceToCode(const uint8_t* code) const override {
    HYPERVEC_THROW_IF_NOT_MSG(
        query_ready_,
        "RaBitQ scanner SetQuery and SetList must be called before scanning");
    HYPERVEC_THROW_IF_NOT_MSG(code != nullptr,
                              "RaBitQ scanner code must not be null");
    return quantizer_.EstimateSquaredDistancePopcnt(query_norm_squared_, code,
                                                    simd_ctx_);
  }

  /* POPCOUNT v2 批量路径。popcount 是硬件 O(1) per word，无论编译器
   * 是否向量化均可达最优（x86→POPCNT / aarch64→VCNT 均原生）。*/
  void DistancesToCodes(const uint8_t* codes, size_t count,
                        float* distances) const override {
    HYPERVEC_THROW_IF_NOT_MSG(
        query_ready_,
        "RaBitQ scanner SetQuery and SetList must be called before scanning");
    const size_t cs = CodeSize();
    for (size_t c = 0; c < count; ++c) {
      distances[c] = quantizer_.EstimateSquaredDistancePopcnt(
          query_norm_squared_, codes + c * cs, simd_ctx_);
    }
  }

 private:
  void PrepareQuery(const float* query) {
    query_norm_squared_ =
        SquaredNorm(query, dimension_, "RaBitQ scanner query");
    quantizer_.Transform(query, transformed_query_.data());
    quantizer_.PrepareSimdQuery(transformed_query_.data(), &simd_ctx_);
    query_ready_ = true;
  }

  const RaBitQQuantizer& quantizer_;
  const std::vector<float>& coarse_centroids_;
  std::shared_ptr<const std::vector<float>> rotated_centroids_;
  idx_t dimension_;
  idx_t list_count_;
  bool by_residual_;
  const float* query_ = nullptr;
  std::vector<float> transformed_query_;
  std::vector<float> residual_rotated_query_;
  RaBitQQuantizer::SimdQueryContext simd_ctx_;
  float query_norm_squared_ = 0.0F;
  bool query_ready_ = false;
};

}  // namespace

IndexIVFRaBitQ::IndexIVFRaBitQ()
    : IndexIVF(0, 0, 0, kMetricL2), rabitq(nullptr) {}

IndexIVFRaBitQ::IndexIVFRaBitQ(idx_t d, idx_t nlist, uint64_t seed,
                               int rotation_rounds, MetricType metric)
    : IndexIVF(d, nlist, 0, metric),
      rabitq(std::make_unique<RaBitQQuantizer>(d, seed, rotation_rounds)) {
  HYPERVEC_THROW_IF_NOT_FMT(
      metric == kMetricL2,
      "IndexIVFRaBitQ: supports kMetricL2 only, got metric=%d",
      static_cast<int>(metric));
  auto* replacement =
      new ArrayInvertedLists(static_cast<size_t>(nlist), rabitq->CodeSize());
  delete invlists;
  invlists = replacement;
  own_invlists = true;
}


void IndexIVFRaBitQ::Train(idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT_MSG(
      n_total == 0,
      "IndexIVFRaBitQ::Train: reset the index before replacing trained state");
  HYPERVEC_THROW_IF_NOT_MSG(
      rabitq != nullptr, "IndexIVFRaBitQ::Train: quantizer must be configured");
  ValidateVectors(n, x, d, "IndexIVFRaBitQ::Train");
  std::vector<float> trained_centroids = TrainCoarseCentroids(n, x);
  centroids = std::move(trained_centroids);
  {
    std::lock_guard<std::mutex> lock(search_tables_mutex_);
    rotated_centroids_.reset();
  }
  is_trained = true;
}

void IndexIVFRaBitQ::EncodeVectors(idx_t n, const float* x,
                                   uint8_t* codes) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      rabitq != nullptr,
      "IndexIVFRaBitQ::EncodeVectors: quantizer must be configured");
  ValidateVectors(n, x, d, "IndexIVFRaBitQ::EncodeVectors");
  if (!by_residual) {
    rabitq->Encode(n, x, codes);
    return;
  }

  std::vector<float> coarse_distances(static_cast<size_t>(n));
  std::vector<idx_t> centroid_ids(static_cast<size_t>(n));
  FindNearestCentroids(n, x, 1, coarse_distances.data(), centroid_ids.data());
  EncodeResidualBatches(*rabitq, centroids, centroid_ids.data(), n, x, codes);
}

void IndexIVFRaBitQ::AddWithIds(idx_t n, const float* x, const idx_t* xids) {
  HYPERVEC_THROW_IF_NOT_MSG(is_trained,
                            "IndexIVFRaBitQ::AddWithIds: index is not trained");
  HYPERVEC_THROW_IF_NOT_MSG(
      n >= 0, "IndexIVFRaBitQ::AddWithIds: n must be non-negative");
  if (n == 0) {
    return;
  }
  HYPERVEC_THROW_IF_NOT_MSG(
      x != nullptr,
      "IndexIVFRaBitQ::AddWithIds: x must not be null when n is positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      rabitq != nullptr,
      "IndexIVFRaBitQ::AddWithIds: quantizer must be configured");
  ValidateVectors(n, x, d, "IndexIVFRaBitQ::AddWithIds");

  std::vector<float> coarse_distances(static_cast<size_t>(n));
  std::vector<idx_t> centroid_ids(static_cast<size_t>(n));
  FindNearestCentroids(n, x, 1, coarse_distances.data(), centroid_ids.data());
  const size_t code_bytes =
      mul_no_overflow(static_cast<size_t>(n), rabitq->CodeSize(),
                      "IndexIVFRaBitQ::AddWithIds code bytes");
  std::vector<uint8_t> codes(code_bytes);

  if (by_residual) {
    EncodeResidualBatches(*rabitq, centroids, centroid_ids.data(), n, x,
                          codes.data());
  } else {
    rabitq->Encode(n, x, codes.data());
  }
  AddEncodedVectors(n, centroid_ids.data(), codes.data(), xids);
}

void IndexIVFRaBitQ::Reconstruct(idx_t key, float* recons) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      rabitq != nullptr,
      "IndexIVFRaBitQ::Reconstruct: quantizer must be configured");
  HYPERVEC_THROW_IF_NOT_MSG(
      recons != nullptr,
      "IndexIVFRaBitQ::Reconstruct: output must not be null");
  for (size_t list_no = 0; list_no < static_cast<size_t>(nlist); ++list_no) {
    const size_t list_size = invlists->list_size(list_no);
    if (list_size == 0) {
      continue;
    }
    InvertedLists::ScopedIds ids(invlists, list_no);
    for (size_t offset = 0; offset < list_size; ++offset) {
      if (ids.get()[offset] != key) {
        continue;
      }
      InvertedLists::ScopedCodes codes(invlists, list_no);
      rabitq->Decode(1, codes.get() + offset * rabitq->CodeSize(), recons);
      if (by_residual) {
        const float* centroid = centroids.data() + list_no * d;
        for (idx_t column = 0; column < d; ++column) {
          recons[column] += centroid[column];
        }
      }
      return;
    }
  }
  HYPERVEC_THROW_FMT("IndexIVFRaBitQ::Reconstruct: key %" PRId64 " not found",
                     key);
}

std::shared_ptr<const std::vector<float>>
IndexIVFRaBitQ::GetRotatedCentroids() const {
  HYPERVEC_THROW_IF_NOT_MSG(
      rabitq != nullptr,
      "IndexIVFRaBitQ: quantizer is not configured");
  std::lock_guard<std::mutex> lock(search_tables_mutex_);
  if (!by_residual) {
    return nullptr;
  }
  if (!rotated_centroids_) {
    HYPERVEC_THROW_IF_NOT_MSG(
        centroids.size() ==
            static_cast<size_t>(nlist) * static_cast<size_t>(d),
        "IndexIVFRaBitQ: invalid centroid table");
    const size_t rotated_dimension = rabitq->RotatedDimension();
    auto table = std::make_shared<std::vector<float>>(
        mul_no_overflow(static_cast<size_t>(nlist), rotated_dimension,
                        "RaBitQ rotated centroids"));
    for (idx_t list = 0; list < nlist; ++list) {
      rabitq->Transform(
          centroids.data() + static_cast<size_t>(list) * d,
          table->data() + static_cast<size_t>(list) * rotated_dimension);
    }
    rotated_centroids_ = std::move(table);
  }
  return rotated_centroids_;
}

void IndexIVFRaBitQ::PrecomputeSearchTables() const {
  (void)GetRotatedCentroids();
}

InvertedListScannerPtr IndexIVFRaBitQ::CreateInvertedListScanner() const {
  auto rotated_centroids = GetRotatedCentroids();
  return std::make_unique<RaBitQInvertedListScanner>(
      *rabitq, centroids, std::move(rotated_centroids), d, nlist, by_residual);
}

static void ValidateIVFRaBitQForWrite(const Index& index) {
  const auto& ivf = static_cast<const IndexIVFRaBitQ&>(index);
  HYPERVEC_THROW_IF_NOT_MSG(
      ivf.is_trained && ivf.metric_type == kMetricL2 && ivf.rabitq != nullptr &&
          ivf.invlists != nullptr && ivf.rabitq->Dimension() == ivf.d &&
          ivf.invlists->code_size == ivf.rabitq->CodeSize(),
      "IndexIVFRaBitQ serialize: index metadata is inconsistent");
  HYPERVEC_THROW_IF_NOT_MSG(
      ivf.nlist > 0 && ivf.nprobe > 0,
      "IndexIVFRaBitQ serialize: nlist and nprobe must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      ivf.n_total >= 0 && static_cast<uint64_t>(ivf.n_total) <=
                              std::numeric_limits<size_t>::max(),
      "IndexIVFRaBitQ serialize: n_total does not fit in size_t");
  const size_t expected_total = static_cast<size_t>(ivf.n_total);
  const size_t centroid_count =
      mul_no_overflow(static_cast<size_t>(ivf.nlist),
                      static_cast<size_t>(ivf.d), "IndexIVFRaBitQ centroids");
  HYPERVEC_THROW_IF_NOT_MSG(
      ivf.centroids.size() == centroid_count,
      "IndexIVFRaBitQ serialize: centroid count is inconsistent");
  for (float centroid : ivf.centroids) {
    HYPERVEC_THROW_IF_NOT_MSG(
        std::isfinite(centroid),
        "IndexIVFRaBitQ serialize: centroids must be finite");
  }

  size_t stored_total = 0;
  for (size_t list_no = 0; list_no < static_cast<size_t>(ivf.nlist);
       ++list_no) {
    const size_t list_size = ivf.invlists->list_size(list_no);
    stored_total =
        add_no_overflow(stored_total, list_size, "IndexIVFRaBitQ entry count");
    if (list_size == 0) {
      continue;
    }
    InvertedLists::ScopedCodes codes(ivf.invlists, list_no);
    const size_t factor_offset = ivf.rabitq->BitBytes();
    for (size_t offset = 0; offset < list_size; ++offset) {
      const uint8_t* code = codes.get() + offset * ivf.rabitq->CodeSize();
      float norm_squared;
      float scale;
      std::memcpy(&norm_squared, code + factor_offset, sizeof(float));
      std::memcpy(&scale, code + factor_offset + sizeof(float), sizeof(float));
      HYPERVEC_THROW_IF_NOT_MSG(
          std::isfinite(norm_squared) && norm_squared >= 0.0F &&
              std::isfinite(scale) && scale >= 0.0F,
          "IndexIVFRaBitQ serialize: code factors are invalid");
    }
  }
  HYPERVEC_THROW_IF_NOT_MSG(
      stored_total == expected_total,
      "IndexIVFRaBitQ serialize: list entries do not match n_total");
}

uint32_t IndexIVFRaBitQ::fourcc() const { ValidateIVFRaBitQForWrite(*this); return hypervec::fourcc("IVRQ"); }
void IndexIVFRaBitQ::write_body(IOWriter* f) const {
  WRITE1(nlist);
  WRITE1(nprobe);
  WRITEVECTOR(centroids);
  const uint8_t residual = by_residual;
  WRITE1(residual);
  const uint64_t seed = rabitq->Seed();
  const int rounds = rabitq->RotationRounds();
  WRITE1(seed);
  WRITE1(rounds);
  for (size_t list = 0; list < static_cast<size_t>(nlist); ++list) {
    const size_t count = invlists->list_size(list);
    WRITE1(count);
    if (count == 0) continue;
    InvertedLists::ScopedIds ids(invlists, list);
    InvertedLists::ScopedCodes codes(invlists, list);
    WRITEANDCHECK(ids.get(), count);
    WRITEANDCHECK(codes.get(), count * rabitq->CodeSize());
  }
}
}  // namespace hypervec
