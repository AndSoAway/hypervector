/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <gtest/gtest.h>
#include <index/flat/index_flat.h>
#include <invlists/inverted_lists.h>
#include <persistence/index_io.h>
#include <persistence/io.h>
#include <quantization/rabitq/index_ivf_rabitq.h>
#include <utils/common/range_search_result.h>
#include <utils/log/exception.h>
#include <utils/selector/id_selector.h>
#include <utils/structures/random.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace {

std::vector<float> RandomVectors(hypervec::idx_t count,
                                 hypervec::idx_t dimension, int64_t seed) {
  hypervec::RandomGenerator random(seed);
  std::vector<float> vectors(static_cast<size_t>(count * dimension));
  for (float& value : vectors) {
    value = 6.0F * random.rand_float() - 3.0F;
  }
  return vectors;
}

std::vector<float> SeparatedVectors(hypervec::idx_t count,
                                    hypervec::idx_t dimension) {
  std::vector<float> vectors(static_cast<size_t>(count * dimension), 0.0F);
  for (hypervec::idx_t row = 0; row < count; ++row) {
    vectors[static_cast<size_t>(row * dimension + row % dimension)] =
        5.0F + static_cast<float>(row / dimension);
  }
  return vectors;
}

void ExpectSortedValid(const std::vector<float>& distances,
                       const std::vector<hypervec::idx_t>& labels,
                       hypervec::idx_t query_count,
                       hypervec::idx_t neighbor_count,
                       hypervec::idx_t database_size) {
  for (hypervec::idx_t query = 0; query < query_count; ++query) {
    for (hypervec::idx_t rank = 0; rank < neighbor_count; ++rank) {
      const size_t offset = static_cast<size_t>(query * neighbor_count + rank);
      EXPECT_GE(labels[offset], 0);
      EXPECT_LT(labels[offset], database_size);
      EXPECT_TRUE(std::isfinite(distances[offset]));
      EXPECT_GE(distances[offset], 0.0F);
      if (rank > 0) {
        EXPECT_GE(distances[offset], distances[offset - 1]);
      }
    }
  }
}

float RecallAtK(const std::vector<hypervec::idx_t>& actual,
                const std::vector<hypervec::idx_t>& expected,
                hypervec::idx_t query_count, hypervec::idx_t neighbor_count) {
  size_t hits = 0;
  for (hypervec::idx_t query = 0; query < query_count; ++query) {
    for (hypervec::idx_t expected_rank = 0; expected_rank < neighbor_count;
         ++expected_rank) {
      const hypervec::idx_t expected_id =
          expected[static_cast<size_t>(query * neighbor_count + expected_rank)];
      for (hypervec::idx_t actual_rank = 0; actual_rank < neighbor_count;
           ++actual_rank) {
        if (actual[static_cast<size_t>(query * neighbor_count + actual_rank)] ==
            expected_id) {
          ++hits;
          break;
        }
      }
    }
  }
  return static_cast<float>(hits) /
         static_cast<float>(query_count * neighbor_count);
}

}  // namespace

TEST(IndexIVFRaBitQ, TrainAddAndSearchUsesCommonIvfPipeline) {
  constexpr hypervec::idx_t dimension = 16;
  constexpr hypervec::idx_t database_size = 256;
  constexpr hypervec::idx_t query_count = 8;
  constexpr hypervec::idx_t neighbor_count = 5;
  const std::vector<float> database =
      RandomVectors(database_size, dimension, 101);
  const std::vector<float> queries = RandomVectors(query_count, dimension, 202);

  hypervec::IndexIVFRaBitQ index(dimension, 8, 42, 3);
  EXPECT_FALSE(index.is_trained);
  index.Train(database_size, database.data());
  index.Add(database_size, database.data());
  EXPECT_TRUE(index.is_trained);
  EXPECT_EQ(index.n_total, database_size);
  ASSERT_NE(index.rabitq, nullptr);
  EXPECT_EQ(index.invlists->code_size, index.rabitq->CodeSize());

  hypervec::IVFSearchParameters parameters;
  parameters.nprobe = 4;
  std::vector<float> distances(
      static_cast<size_t>(query_count * neighbor_count));
  std::vector<hypervec::idx_t> labels(distances.size());
  index.Search(query_count, queries.data(), neighbor_count, distances.data(),
               labels.data(), &parameters);
  ExpectSortedValid(distances, labels, query_count, neighbor_count,
                    database_size);
}

TEST(IndexIVFRaBitQ, ResidualBatchesMatchSingleCodesAndStoredLists) {
  constexpr hypervec::idx_t dimension = 8;
  constexpr hypervec::idx_t count =
      513;  // Crosses two 256-row batch boundaries.
  const auto vectors = RandomVectors(count, dimension, 725);
  hypervec::IndexIVFRaBitQ index(dimension, 4, 1234, 3);
  index.Train(count, vectors.data());

  const size_t code_size = index.rabitq->CodeSize();
  std::vector<uint8_t> batch(static_cast<size_t>(count) * code_size);
  std::vector<uint8_t> individual(batch.size());
  index.EncodeVectors(count, vectors.data(), batch.data());
  for (hypervec::idx_t row = 0; row < count; ++row) {
    index.EncodeVectors(
        1, vectors.data() + row * dimension,
        individual.data() + static_cast<size_t>(row) * code_size);
  }
  EXPECT_EQ(batch, individual);

  index.Add(count, vectors.data());
  for (hypervec::idx_t list = 0; list < index.nlist; ++list) {
    hypervec::InvertedLists::ScopedCodes codes(index.invlists, list);
    hypervec::InvertedLists::ScopedIds ids(index.invlists, list);
    for (size_t offset = 0; offset < index.invlists->list_size(list);
         ++offset) {
      const auto row = static_cast<size_t>(ids.get()[offset]);
      EXPECT_EQ(std::memcmp(codes.get() + offset * code_size,
                            batch.data() + row * code_size, code_size),
                0);
    }
  }
}

TEST(IndexIVFRaBitQ, ExactRowsRemainNearestWithAllListsProbed) {
  constexpr hypervec::idx_t dimension = 32;
  constexpr hypervec::idx_t count = 24;
  const std::vector<float> vectors = SeparatedVectors(count, dimension);
  hypervec::IndexIVFRaBitQ index(dimension, 4, 9001, 3);
  index.Train(count, vectors.data());
  index.Add(count, vectors.data());

  hypervec::IVFSearchParameters parameters;
  parameters.nprobe = index.nlist;
  for (hypervec::idx_t expected = 0; expected < count; ++expected) {
    const float* query = vectors.data() + expected * dimension;
    float distance = -1.0F;
    hypervec::idx_t label = -1;
    index.Search(1, query, 1, &distance, &label, &parameters);
    EXPECT_EQ(label, expected);

    float centroid_distance = 0.0F;
    hypervec::idx_t centroid_id = -1;
    index.FindNearestCentroids(1, query, 1, &centroid_distance, &centroid_id);
    ASSERT_GE(centroid_id, 0);
    const float* centroid =
        index.centroids.data() + static_cast<size_t>(centroid_id) * dimension;
    std::vector<float> residual(static_cast<size_t>(dimension));
    double norm = 0.0;
    for (hypervec::idx_t i = 0; i < dimension; ++i) {
      residual[static_cast<size_t>(i)] = query[i] - centroid[i];
      norm += static_cast<double>(residual[static_cast<size_t>(i)]) *
              residual[static_cast<size_t>(i)];
    }
    std::vector<uint8_t> self_code(index.rabitq->CodeSize());
    index.EncodeVectors(1, query, self_code.data());
    // The scanner uses the cached-rotation path R(q) - R(c), which is
    // mathematically equal to R(q - c) but can round slightly differently.
    std::vector<float> rotated_query(index.rabitq->RotatedDimension());
    std::vector<float> rotated_centroid(index.rabitq->RotatedDimension());
    index.rabitq->Transform(query, rotated_query.data());
    index.rabitq->Transform(centroid, rotated_centroid.data());
    for (size_t i = 0; i < rotated_query.size(); ++i) {
      rotated_query[i] -= rotated_centroid[i];
    }
    hypervec::RaBitQQuantizer::SimdQueryContext ctx;
    index.rabitq->PrepareSimdQuery(rotated_query.data(), &ctx);
    const float direct = index.rabitq->EstimateSquaredDistancePopcnt(
        static_cast<float>(norm), self_code.data(), ctx);
    EXPECT_NEAR(distance, direct, 1e-4F * (1.0F + std::abs(direct)))
        << "row=" << expected << " centroid=" << centroid_id;
    float scale = 0.0F;
    std::memcpy(&scale,
                self_code.data() + index.rabitq->BitBytes() + sizeof(float),
                sizeof(scale));
    const double quantization_bound =
        static_cast<double>(scale) *
            static_cast<double>(index.rabitq->RotatedDimension()) *
            static_cast<double>(ctx.sq_delta) +
        1e-3 * (1.0 + norm);
    EXPECT_LE(distance, quantization_bound);
  }
}

TEST(IndexIVFRaBitQ, OneBitEstimatesRetainUsefulRecall) {
  constexpr hypervec::idx_t dimension = 64;
  constexpr hypervec::idx_t database_size = 512;
  constexpr hypervec::idx_t query_count = 32;
  constexpr hypervec::idx_t neighbor_count = 10;
  const std::vector<float> database =
      RandomVectors(database_size, dimension, 606);
  const std::vector<float> queries = RandomVectors(query_count, dimension, 707);

  hypervec::IndexFlatL2 exact(dimension);
  exact.Add(database_size, database.data());
  std::vector<float> exact_distances(
      static_cast<size_t>(query_count * neighbor_count));
  std::vector<hypervec::idx_t> exact_labels(exact_distances.size());
  exact.Search(query_count, queries.data(), neighbor_count,
               exact_distances.data(), exact_labels.data());

  hypervec::IndexIVFRaBitQ approximate(dimension, 16, 808, 3);
  approximate.Train(database_size, database.data());
  approximate.Add(database_size, database.data());
  hypervec::IVFSearchParameters parameters;
  parameters.nprobe = approximate.nlist;
  std::vector<float> approximate_distances(exact_distances.size());
  std::vector<hypervec::idx_t> approximate_labels(exact_distances.size());
  approximate.Search(query_count, queries.data(), neighbor_count,
                     approximate_distances.data(), approximate_labels.data(),
                     &parameters);

  EXPECT_GT(
      RecallAtK(approximate_labels, exact_labels, query_count, neighbor_count),
      0.20F);
}

TEST(IndexIVFRaBitQ, ScannerSupportsResidualRawRangeAndExternalIds) {
  constexpr hypervec::idx_t dimension = 16;
  constexpr hypervec::idx_t count = 64;
  constexpr hypervec::idx_t target = 11;
  const std::vector<float> vectors = RandomVectors(count, dimension, 303);
  std::vector<hypervec::idx_t> ids(static_cast<size_t>(count));
  for (hypervec::idx_t i = 0; i < count; ++i) {
    ids[static_cast<size_t>(i)] = 1000 + i;
  }

  for (const bool by_residual : {true, false}) {
    hypervec::IndexIVFRaBitQ index(dimension, 4, 77, 2);
    index.by_residual = by_residual;
    index.Train(count, vectors.data());
    index.AddWithIds(count, vectors.data(), ids.data());

    hypervec::IDSelectorRange selector(ids[target], ids[target] + 1);
    hypervec::IVFSearchParameters parameters;
    parameters.nprobe = index.nlist;
    parameters.sel = &selector;
    const float* query = vectors.data() + target * dimension;
    float distance = -1.0F;
    hypervec::idx_t label = -1;
    index.Search(1, query, 1, &distance, &label, &parameters);
    EXPECT_EQ(label, ids[target]) << by_residual;

    hypervec::RangeSearchResult result(1);
    index.RangeSearch(1, query, (std::numeric_limits<float>::infinity)(),
                      &result, &parameters);
    ASSERT_EQ(result.lims[1], 1U) << by_residual;
    EXPECT_EQ(result.labels[0], ids[target]) << by_residual;
    EXPECT_FLOAT_EQ(result.distances[0], distance) << by_residual;
  }
}

TEST(IndexIVFRaBitQ, ReconstructsAndSupportsRepeatedAdds) {
  constexpr hypervec::idx_t dimension = 16;
  const std::vector<float> vectors = RandomVectors(96, dimension, 404);
  hypervec::IndexIVFRaBitQ index(dimension, 4);
  index.Train(96, vectors.data());
  index.Add(48, vectors.data());
  index.Add(48, vectors.data() + 48 * dimension);
  EXPECT_EQ(index.n_total, 96);

  std::vector<float> reconstructed(static_cast<size_t>(dimension));
  index.Reconstruct(53, reconstructed.data());
  for (float value : reconstructed) {
    EXPECT_TRUE(std::isfinite(value));
  }
  EXPECT_THROW(index.Reconstruct(200, reconstructed.data()),
               hypervec::HypervecException);
}

TEST(IndexIVFRaBitQ, PersistenceRoundtripPreservesBothEncodingModes) {
  constexpr hypervec::idx_t dimension = 16;
  constexpr hypervec::idx_t count = 96;
  const std::vector<float> vectors = RandomVectors(count, dimension, 909);

  for (const bool by_residual : {true, false}) {
    hypervec::IndexIVFRaBitQ source(dimension, 8, 12345, 4);
    source.by_residual = by_residual;
    source.nprobe = 5;
    source.Train(count, vectors.data());
    source.Add(count, vectors.data());

    hypervec::IVFSearchParameters parameters;
    parameters.nprobe = source.nlist;
    std::vector<float> expected_distances(12);
    std::vector<hypervec::idx_t> expected_labels(12);
    source.Search(4, vectors.data(), 3, expected_distances.data(),
                  expected_labels.data(), &parameters);

    hypervec::VectorIOWriter writer;
    hypervec::WriteIndex(&source, &writer);
    hypervec::VectorIOReader reader;
    reader.data = writer.data;
    std::unique_ptr<hypervec::Index> restored_base =
        hypervec::ReadIndexUp(&reader);
    auto* restored =
        dynamic_cast<hypervec::IndexIVFRaBitQ*>(restored_base.get());
    ASSERT_NE(restored, nullptr);
    ASSERT_NE(restored->rabitq, nullptr);
    EXPECT_EQ(restored->d, source.d);
    EXPECT_EQ(restored->n_total, source.n_total);
    EXPECT_EQ(restored->nlist, source.nlist);
    EXPECT_EQ(restored->nprobe, source.nprobe);
    EXPECT_EQ(restored->centroids, source.centroids);
    EXPECT_EQ(restored->by_residual, source.by_residual);
    EXPECT_EQ(restored->rabitq->Seed(), source.rabitq->Seed());
    EXPECT_EQ(restored->rabitq->RotationRounds(),
              source.rabitq->RotationRounds());
    for (size_t list_no = 0; list_no < static_cast<size_t>(source.nlist);
         ++list_no) {
      EXPECT_EQ(restored->invlists->list_size(list_no),
                source.invlists->list_size(list_no));
    }

    std::vector<float> actual_distances(12);
    std::vector<hypervec::idx_t> actual_labels(12);
    restored->Search(4, vectors.data(), 3, actual_distances.data(),
                     actual_labels.data(), &parameters);
    EXPECT_EQ(actual_labels, expected_labels);
    EXPECT_EQ(actual_distances, expected_distances);
    restored->Add(1, vectors.data());
    EXPECT_EQ(restored->n_total, count + 1);
  }
}

TEST(IndexIVFRaBitQ, PersistenceRejectsCorruptedInMemoryFactors) {
  constexpr hypervec::idx_t dimension = 8;
  const std::vector<float> vectors = RandomVectors(32, dimension, 1001);
  hypervec::IndexIVFRaBitQ index(dimension, 2);
  index.Train(32, vectors.data());
  index.Add(32, vectors.data());

  auto* lists = dynamic_cast<hypervec::ArrayInvertedLists*>(index.invlists);
  ASSERT_NE(lists, nullptr);
  size_t populated_list = 0;
  while (populated_list < lists->nlist &&
         lists->list_size(populated_list) == 0) {
    ++populated_list;
  }
  ASSERT_LT(populated_list, lists->nlist);
  const float invalid_norm = (std::numeric_limits<float>::quiet_NaN)();
  std::memcpy(lists->codes[populated_list].data() + index.rabitq->BitBytes(),
              &invalid_norm, sizeof(float));

  hypervec::VectorIOWriter writer;
  EXPECT_THROW(hypervec::WriteIndex(&index, &writer),
               hypervec::HypervecException);
  EXPECT_TRUE(writer.data.empty());
}

TEST(IndexIVFRaBitQ, RejectsInvalidLifecycleWithoutMutation) {
  EXPECT_THROW(
      hypervec::IndexIVFRaBitQ(8, 2, 1, 3, hypervec::kMetricInnerProduct),
      hypervec::HypervecException);
  EXPECT_THROW(hypervec::IndexIVFRaBitQ(8, 2, 1, 0),
               hypervec::HypervecException);

  const std::vector<float> vectors = RandomVectors(32, 8, 505);
  hypervec::IndexIVFRaBitQ index(8, 2);
  EXPECT_THROW(index.Add(1, vectors.data()), hypervec::HypervecException);
  std::vector<float> invalid_training = vectors;
  invalid_training[3] = (std::numeric_limits<float>::quiet_NaN)();
  EXPECT_THROW(index.Train(32, invalid_training.data()),
               hypervec::HypervecException);
  EXPECT_FALSE(index.is_trained);
  index.Train(32, vectors.data());
  index.Add(2, vectors.data());
  const hypervec::idx_t original_total = index.n_total;
  std::vector<float> invalid(vectors.begin(), vectors.begin() + 8);
  invalid[3] = (std::numeric_limits<float>::quiet_NaN)();
  EXPECT_THROW(index.Add(1, invalid.data()), hypervec::HypervecException);
  EXPECT_THROW(index.Add(-1, vectors.data()), hypervec::HypervecException);
  EXPECT_EQ(index.n_total, original_total);
}

TEST(IndexIVFRaBitQ, RotatedCacheIsRebuiltAfterRetraining) {
  auto first = RandomVectors(128, 16, 501);
  auto second = RandomVectors(128, 16, 502);
  auto queries = RandomVectors(7, 16, 503);
  hypervec::IndexIVFRaBitQ reused(16, 4), fresh(16, 4);
  reused.Train(128, first.data());
  reused.PrecomputeSearchTables();
  reused.Train(128, second.data());
  fresh.Train(128, second.data());
  reused.Add(128, second.data());
  fresh.Add(128, second.data());
  reused.nprobe = fresh.nprobe = 4;
  std::vector<float> a(35), b(35);
  std::vector<hypervec::idx_t> ai(35), bi(35);
  reused.Search(7, queries.data(), 5, a.data(), ai.data());
  fresh.Search(7, queries.data(), 5, b.data(), bi.data());
  EXPECT_EQ(a, b);
  EXPECT_EQ(ai, bi);
}

TEST(IndexIVFRaBitQ, SearchPreassignedRecomputesResidualNormWithoutDq) {
  constexpr hypervec::idx_t dimension = 16;
  constexpr hypervec::idx_t count = 96;
  constexpr hypervec::idx_t query_count = 4;
  constexpr hypervec::idx_t neighbor_count = 5;
  const std::vector<float> database =
      RandomVectors(count, dimension, 1101);
  const std::vector<float> queries =
      RandomVectors(query_count, dimension, 1102);
  hypervec::IndexIVFRaBitQ index(dimension, 4, 1234, 3);
  index.Train(count, database.data());
  index.Add(count, database.data());

  const hypervec::idx_t nprobe = index.nlist;
  const size_t assignments =
      static_cast<size_t>(query_count * nprobe);
  std::vector<float> centroid_distances(assignments);
  std::vector<hypervec::idx_t> list_ids(assignments);
  index.FindNearestCentroids(query_count, queries.data(), nprobe,
                             centroid_distances.data(), list_ids.data());

  hypervec::IVFSearchParameters parameters;
  parameters.nprobe = nprobe;
  const size_t result_count =
      static_cast<size_t>(query_count * neighbor_count);
  std::vector<float> expected_distances(result_count);
  std::vector<hypervec::idx_t> expected_labels(result_count);
  index.Search(query_count, queries.data(), neighbor_count,
               expected_distances.data(), expected_labels.data(), &parameters);

  const std::vector<float> stale_distances(assignments, 123.0F);
  for (const float* coarse : {static_cast<const float*>(nullptr),
                              stale_distances.data()}) {
    std::vector<float> actual_distances(result_count);
    std::vector<hypervec::idx_t> actual_labels(result_count);
    index.SearchPreassigned(query_count, queries.data(), neighbor_count,
                            list_ids.data(), coarse, actual_distances.data(),
                            actual_labels.data(), nprobe, nullptr);
    EXPECT_EQ(actual_labels, expected_labels);
    for (size_t i = 0; i < result_count; ++i) {
      EXPECT_NEAR(actual_distances[i], expected_distances[i],
                  1e-4F * (1.0F + std::abs(expected_distances[i])));
    }
  }
}
