/* Copyright (c) 2024 HyperVec Authors. Licensed under Mulan PSL v2. */
#include <gtest/gtest.h>
#include <index/lsh/index_lsh.h>
#include <index/opq/index_opq.h>
#include <index/opq/opq_matrix.h>
#include <index/flat/index_flat.h>
#include <persistence/index_io.h>
#include <persistence/io.h>
#include <utils/selector/id_selector.h>
#include <utils/log/exception.h>
#include <cmath>
#include <vector>

TEST(OPQIntegration, RoutedSearchMatchesWrapperBeforeAndAfterReload) {
  constexpr hypervec::idx_t n = 256, d = 8, k = 5;
  std::vector<float> data(n * d);
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = std::sin(float(i) * 0.17f) + std::cos(float(i) * 0.31f);
  for (int bits : {2, 8}) {
    hypervec::OPQIndexOptions options;
    options.nlist = 4;
    options.m_pq = 4;
    options.nbits = bits;
    options.opq_iterations = 2;
    options.opq_training_rows = 16384;
    options.pq_parameters.niter = 3;
    options.pq_parameters.seed = 2026;
    options.pq_parameters.nredo = 2;
    options.pq_parameters.max_points_per_centroid = 64;
    hypervec::IndexOPQ source(d, options);
    ASSERT_NE(dynamic_cast<const hypervec::OPQMatrix*>(source.transform.get()),
              nullptr);
    ASSERT_NE(dynamic_cast<const hypervec::IndexIVFPQ*>(source.index.get()),
              nullptr);
    EXPECT_FALSE(source.Ivf().by_residual);
    EXPECT_EQ(source.Ivf().pq_parameters.niter, options.pq_parameters.niter);
    EXPECT_EQ(source.Ivf().pq_parameters.seed, options.pq_parameters.seed);
    EXPECT_EQ(source.Ivf().pq_parameters.nredo, options.pq_parameters.nredo);
    EXPECT_EQ(source.Ivf().pq_parameters.max_points_per_centroid,
              options.pq_parameters.max_points_per_centroid);
    source.Train(n, data.data());
    source.Add(n, data.data());

    hypervec::VectorIOWriter writer;
    hypervec::WriteIndex(&source, &writer);
    hypervec::VectorIOReader reader;
    reader.data = writer.data;
    auto loaded = hypervec::ReadIndexUp(&reader);
    auto* loaded_opq = dynamic_cast<hypervec::IndexOPQ*>(loaded.get());
    ASSERT_NE(loaded_opq, nullptr);
    const auto& loaded_options = loaded_opq->Options();
    EXPECT_EQ(loaded_options.nlist, options.nlist);
    EXPECT_EQ(loaded_options.m_pq, options.m_pq);
    EXPECT_EQ(loaded_options.nbits, options.nbits);
    EXPECT_EQ(loaded_options.opq_iterations, options.opq_iterations);
    EXPECT_EQ(loaded_options.opq_training_rows, options.opq_training_rows);
    EXPECT_EQ(loaded_options.pq_parameters.niter,
              options.pq_parameters.niter);
    EXPECT_EQ(loaded_options.pq_parameters.seed, options.pq_parameters.seed);
    EXPECT_EQ(loaded_options.pq_parameters.nredo, options.pq_parameters.nredo);
    EXPECT_EQ(loaded_options.pq_parameters.max_points_per_centroid,
              options.pq_parameters.max_points_per_centroid);
    EXPECT_EQ(loaded_opq->Ivf().pq_parameters.niter,
              options.pq_parameters.niter);
    EXPECT_EQ(loaded_opq->Ivf().pq_parameters.seed, options.pq_parameters.seed);
    EXPECT_EQ(loaded_opq->Ivf().pq_parameters.max_points_per_centroid,
              options.pq_parameters.max_points_per_centroid);
    EXPECT_EQ(loaded_opq->Rotation().parameters.max_training_rows,
              options.opq_training_rows);
    EXPECT_EQ(loaded_opq->Rotation()
                  .parameters.pq_parameters.max_points_per_centroid,
              options.pq_parameters.max_points_per_centroid);
    EXPECT_EQ(loaded_opq->fourcc(), hypervec::fourcc("IOPQ"));
    EXPECT_EQ(loaded->n_total, source.n_total);
    EXPECT_EQ(loaded->d, source.d);

    hypervec::IDSelectorRange selector(10, 220);
    hypervec::IVFSearchParameters params;
    params.nprobe = 4;
    for (const hypervec::IndexOPQ* index : {&source, loaded_opq}) {
      for (hypervec::idx_t queries : {1, 7}) {
        for (bool filtered : {false, true}) {
          params.sel = filtered ? &selector : nullptr;
          std::vector<float> expected(queries * k), actual(queries * k);
          std::vector<hypervec::idx_t> expected_ids(queries * k),
              actual_ids(queries * k);
          index->IndexPreTransform::Search(queries, data.data(), k,
                                           expected.data(), expected_ids.data(),
                                           &params);
          index->Search(queries, data.data(), k, actual.data(), actual_ids.data(),
                        &params);
          EXPECT_EQ(expected_ids, actual_ids);
          for (size_t i = 0; i < actual.size(); ++i)
            EXPECT_NEAR(expected[i], actual[i], 1e-4f);
        }
      }
    }
  }
}

TEST(OPQIntegration, TrainsEmbeddedPQWithConfiguredParameters) {
  constexpr hypervec::idx_t n = 128, d = 8, m = 4;
  constexpr int bits = 2;
  std::vector<float> data(static_cast<size_t>(n * d));
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = std::sin(static_cast<float>(i) * 0.17F) +
              std::cos(static_cast<float>(i) * 0.31F);
  }

  hypervec::OPQIndexOptions options;
  options.nlist = 4;
  options.m_pq = m;
  options.nbits = bits;
  options.opq_iterations = 1;
  options.pq_parameters.niter = 2;
  options.pq_parameters.seed = 4242;
  options.pq_parameters.nredo = 1;
  options.pq_parameters.max_points_per_centroid = 0;

  hypervec::IndexOPQ index(d, options);
  index.Train(n, data.data());

  const std::vector<float> rotated = index.Rotation().Apply(n, data.data());
  hypervec::ProductQuantizer expected(d, m, bits);
  expected.Train(n, rotated.data(), options.pq_parameters);
  hypervec::ProductQuantizer defaults(d, m, bits);
  defaults.Train(n, rotated.data(), hypervec::PQParameters{});
  ASSERT_EQ(expected.centroids.size(), defaults.centroids.size());
  EXPECT_NE(expected.centroids, defaults.centroids);
  const auto& actual = index.Ivf().pq.centroids;
  ASSERT_EQ(actual.size(), expected.centroids.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_NEAR(actual[i], expected.centroids[i], 1e-5F);
  }
}

TEST(LSHIntegration, ScoreFilterAndMultiHitPreserveExhaustiveResults) {
  constexpr hypervec::idx_t n = 128, d = 32, queries = 5, k = 7;
  std::vector<float> data(n * d);
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = std::sin(float(i) * 0.17f) + std::cos(float(i) * 0.31f);
  hypervec::LSHIndexOptions options;
  options.table_count = 4;
  options.bits_per_table = 1;
  options.probe_count = 2;
  hypervec::IndexLSH index(d, hypervec::kMetricInnerProduct, options);
  hypervec::IndexFlatIP exact(d);
  index.Add(n, data.data()); exact.Add(n, data.data());
  hypervec::IDSelectorRange selector(10, 100);
  hypervec::SearchParametersLSH params;
  params.sel = &selector;
  std::vector<float> expected(queries * k), actual(queries * k);
  std::vector<hypervec::idx_t> expected_ids(queries * k), actual_ids(queries * k);
  exact.Search(queries, data.data(), k, expected.data(), expected_ids.data(), &params);
  index.PrepareScoreFilter();
  for (bool filtered : {false, true}) {
    params.use_score_filter = filtered;
    for (size_t hits : {1, 2, 3, 4}) {
      params.min_table_hits = hits;
      index.Search(queries, data.data(), k, actual.data(), actual_ids.data(), &params);
      EXPECT_EQ(expected_ids, actual_ids);
      for (size_t i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(expected[i], actual[i], 1e-4f);
    }
  }
  params.min_table_hits = 5;
  EXPECT_THROW(index.Search(queries, data.data(), k, actual.data(), actual_ids.data(), &params),
               hypervec::HypervecException);
}
