/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <gtest/gtest.h>
#include <index/flat/index_flat.h>
#include <utils/common/interrupt_callback.h>
#include <utils/distances/distances.h>
#include <utils/log/exception.h>
#include <utils/selector/id_selector.h>

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace {

std::vector<float> MakeData(size_t count, size_t dimension, int seed) {
  std::vector<float> data(count * dimension);
  for (size_t row = 0; row < count; ++row) {
    for (size_t column = 0; column < dimension; ++column) {
      data[row * dimension + column] =
          static_cast<float>((static_cast<int>(row * 17 + column * 31) + seed) %
                             23 - 11) *
          0.25F;
    }
  }
  return data;
}

class AlwaysInterrupt final : public hypervec::InterruptCallback {
 public:
  bool WantInterrupt() override { return true; }
};

}  // namespace

TEST(KnnDistances, EmptyReversedAndOutOfRangeSelectorsReturnNoHits) {
  constexpr size_t d = 4;
  constexpr size_t nx = 40;
  constexpr size_t ny = 32;
  constexpr size_t k = 3;
  const std::vector<float> x = MakeData(nx, d, 3);
  const std::vector<float> y = MakeData(ny, d, 7);
  const std::vector<std::pair<int64_t, int64_t>> ranges = {
      {10, 5},
      {10, 10},
      {static_cast<int64_t>(ny) + 5, static_cast<int64_t>(ny) + 10},
      {-10, -1}};
  for (const auto& range : ranges) {
    hypervec::IDSelectorRange selector(range.first, range.second);
    std::vector<float> vals(nx * k);
    std::vector<int64_t> ids(nx * k);
    hypervec::knn_L2sqr(x.data(), y.data(), d, nx, ny, k, vals.data(),
                        ids.data(), nullptr, &selector);
    for (int64_t id : ids) {
      EXPECT_EQ(id, -1);
    }
    std::fill(ids.begin(), ids.end(), 0);
    hypervec::knn_inner_product(x.data(), y.data(), d, nx, ny, k, vals.data(),
                                ids.data(), &selector);
    for (int64_t id : ids) {
      EXPECT_EQ(id, -1);
    }
  }
}

TEST(KnnDistances, RangeSelectorOffsetsPrecomputedL2Norms) {
  constexpr size_t d = 4;
  constexpr size_t nx = 40;
  constexpr size_t ny = 32;
  constexpr size_t k = 3;
  const std::vector<float> x = MakeData(nx, d, 11);
  const std::vector<float> y = MakeData(ny, d, 13);
  std::vector<float> y_norms(ny);
  hypervec::fvec_norms_L2sqr(y_norms.data(), y.data(), d, ny);
  hypervec::IDSelectorRange selector(10, 22);

  std::vector<float> vals_with_norms(nx * k);
  std::vector<int64_t> ids_with_norms(nx * k);
  hypervec::knn_L2sqr(x.data(), y.data(), d, nx, ny, k,
                      vals_with_norms.data(), ids_with_norms.data(),
                      y_norms.data(), &selector);

  std::vector<float> vals_without_norms(nx * k);
  std::vector<int64_t> ids_without_norms(nx * k);
  hypervec::knn_L2sqr(x.data(), y.data(), d, nx, ny, k,
                      vals_without_norms.data(), ids_without_norms.data(),
                      nullptr, &selector);

  EXPECT_EQ(ids_with_norms, ids_without_norms);
  for (size_t offset = 0; offset < vals_with_norms.size(); ++offset) {
    EXPECT_NEAR(vals_with_norms[offset], vals_without_norms[offset],
                1e-4F * (1.0F + std::abs(vals_without_norms[offset])));
  }
  for (int64_t id : ids_with_norms) {
    if (id >= 0) {
      EXPECT_GE(id, 10);
      EXPECT_LT(id, 22);
    }
  }
}

TEST(KnnDistances, SliceExceptionsPropagateToCaller) {
  constexpr size_t d = 4;
  constexpr size_t nx = 64;
  constexpr size_t ny = 16;
  constexpr size_t k = 2;
  const std::vector<float> x = MakeData(nx, d, 19);
  const std::vector<float> y = MakeData(ny, d, 23);
  std::vector<float> vals(nx * k);
  std::vector<int64_t> ids(nx * k);

  const int previous_threads = omp_get_max_threads();
  omp_set_num_threads(std::max(2, previous_threads));
  hypervec::InterruptCallback::instance =
      std::make_unique<AlwaysInterrupt>();
  EXPECT_THROW(hypervec::knn_L2sqr(x.data(), y.data(), d, nx, ny, k,
                                   vals.data(), ids.data(), nullptr, nullptr),
               hypervec::HypervecException);
  EXPECT_THROW(hypervec::knn_inner_product(x.data(), y.data(), d, nx, ny, k,
                                           vals.data(), ids.data(), nullptr),
               hypervec::HypervecException);
  hypervec::InterruptCallback::ClearInstance();
  omp_set_num_threads(previous_threads);
}

TEST(KnnDistances, SliceThresholdPathsAgree) {
  constexpr size_t d = 4;
  constexpr size_t nx = 319;
  constexpr size_t ny = 48;
  constexpr size_t k = 4;
  const std::vector<float> x = MakeData(nx, d, 29);
  const std::vector<float> y = MakeData(ny, d, 31);
  const int previous_threshold = hypervec::distance_compute_blas_threshold;
  const int previous_threads = omp_get_max_threads();
  hypervec::distance_compute_blas_threshold = 20;

  omp_set_num_threads(std::max(2, previous_threads));
  std::vector<float> mt_vals(nx * k);
  std::vector<int64_t> mt_ids(nx * k);
  hypervec::knn_L2sqr(x.data(), y.data(), d, nx, ny, k, mt_vals.data(),
                      mt_ids.data(), nullptr, nullptr);

  omp_set_num_threads(1);
  std::vector<float> st_vals(nx * k);
  std::vector<int64_t> st_ids(nx * k);
  hypervec::knn_L2sqr(x.data(), y.data(), d, nx, ny, k, st_vals.data(),
                      st_ids.data(), nullptr, nullptr);

  EXPECT_EQ(mt_ids, st_ids);
  for (size_t offset = 0; offset < mt_vals.size(); ++offset) {
    EXPECT_NEAR(mt_vals[offset], st_vals[offset],
                1e-3F * (1.0F + std::abs(st_vals[offset])));
  }
  hypervec::distance_compute_blas_threshold = previous_threshold;
  omp_set_num_threads(previous_threads);
}

TEST(IndexFlatL2Cache, DataMutationsInvalidateCachedNorms) {
  constexpr hypervec::idx_t d = 2;
  hypervec::IndexFlatL2 index(d);
  const std::vector<float> initial = {1.0F, 0.0F, -2.0F, 0.0F};
  index.Add(2, initial.data());
  index.SyncL2Norms();
  ASSERT_EQ(index.cached_l2norms.size(), 2U);

  const std::vector<float> extra = {0.0F, 3.0F};
  index.Add(1, extra.data());
  EXPECT_TRUE(index.cached_l2norms.empty());
  const std::vector<float> query = {0.0F, 0.0F};
  float distance = 0.0F;
  hypervec::idx_t label = -1;
  index.Search(1, query.data(), 1, &distance, &label);
  EXPECT_EQ(label, 0);
  EXPECT_FLOAT_EQ(distance, 1.0F);

  std::vector<uint8_t> raw(sizeof(float) * static_cast<size_t>(d));
  const std::vector<float> added_code = {4.0F, -1.0F};
  std::memcpy(raw.data(), added_code.data(), raw.size());
  index.AddSaCodes(1, raw.data(), nullptr);
  EXPECT_TRUE(index.cached_l2norms.empty());

  index.SyncL2Norms();
  hypervec::IDSelectorRange remove_first(0, 1);
  EXPECT_EQ(index.RemoveIds(remove_first), 1U);
  EXPECT_TRUE(index.cached_l2norms.empty());

  index.SyncL2Norms();
  hypervec::IndexFlatL2 other(d);
  const std::vector<float> other_data = {6.0F, 2.0F};
  other.Add(1, other_data.data());
  other.SyncL2Norms();
  index.MergeFrom(other);
  EXPECT_TRUE(index.cached_l2norms.empty());
  EXPECT_TRUE(other.cached_l2norms.empty());

  index.SyncL2Norms();
  std::vector<hypervec::idx_t> perm(
      static_cast<size_t>(index.n_total));
  for (size_t i = 0; i < perm.size(); ++i) {
    perm[i] = static_cast<hypervec::idx_t>(perm.size() - 1 - i);
  }
  index.PermuteEntries(perm.data());
  EXPECT_TRUE(index.cached_l2norms.empty());

  index.SyncL2Norms();
  index.Reset();
  EXPECT_TRUE(index.cached_l2norms.empty());
}
