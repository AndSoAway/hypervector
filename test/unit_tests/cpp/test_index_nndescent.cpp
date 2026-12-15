/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * ("the License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <gtest/gtest.h>
#include <omp.h>
#include <cmath>
#include <index/flat/index_flat.h>
#include <utils/selector/id_selector.h>
#include <index/graph/graph_validation.h>
#include <index/nndescent/index_nndescent.h>
#include <persistence/index_io.h>
#include <persistence/io.h>
#include <utils/log/exception.h>

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace {

void ExpectSameSearch(const hypervec::Index& expected,
                      const hypervec::Index& actual,
                      const std::vector<float>& queries, hypervec::idx_t k) {
  const hypervec::idx_t count =
      static_cast<hypervec::idx_t>(queries.size()) / expected.d;
  std::vector<float> expected_distances(static_cast<size_t>(count * k));
  std::vector<float> actual_distances(static_cast<size_t>(count * k));
  std::vector<hypervec::idx_t> expected_labels(static_cast<size_t>(count * k));
  std::vector<hypervec::idx_t> actual_labels(static_cast<size_t>(count * k));

  expected.Search(count, queries.data(), k, expected_distances.data(),
                  expected_labels.data());
  actual.Search(count, queries.data(), k, actual_distances.data(),
                actual_labels.data());

  EXPECT_EQ(actual_labels, expected_labels);
  ASSERT_EQ(actual_distances.size(), expected_distances.size());
  for (size_t result = 0; result < actual_distances.size(); ++result) {
    EXPECT_FLOAT_EQ(actual_distances[result], expected_distances[result]);
  }
}

}  // namespace

TEST(IndexNNDescent, PersistenceRoundtripPreservesStaticState) {
  hypervec::NNDescentIndexOptions options;
  options.max_degree = 4;
  options.ef_search = 3;
  options.check_relative_distance = false;
  options.nn_descent_iterations = 4;
  options.nn_descent_convergence_threshold = 0.125;
  options.random_seed = 123456789;
  options.build_threads = 4;
  options.graph_prune_alpha = 1.5F;
  options.graph_min_in_degree = 2;
  const std::vector<float> database = {
      1.0F, 0.0F, 0.0F, 2.0F, 2.0F, 1.0F, 3.0F, 4.0F, 1.0F, 3.0F, 6.0F, 2.0F,
  };
  const std::vector<float> queries = {1.0F, 1.0F, 2.0F, 0.5F};
  hypervec::IndexNNDescentFlat source(2, hypervec::kMetricL2, options);
  source.Build(static_cast<hypervec::idx_t>(database.size()) / 2,
               database.data());

  hypervec::VectorIOWriter writer;
  hypervec::WriteIndex(&source, &writer);
  hypervec::VectorIOReader reader;
  reader.data = writer.data;
  std::unique_ptr<hypervec::Index> restored_base =
      hypervec::ReadIndexUp(&reader);
  auto* restored =
      dynamic_cast<hypervec::IndexNNDescentFlat*>(restored_base.get());
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(restored->d, source.d);
  EXPECT_EQ(restored->n_total, source.n_total);
  EXPECT_EQ(restored->metric_type, source.metric_type);
  EXPECT_EQ(restored->EntryPoint(), source.EntryPoint());
  EXPECT_EQ(restored->Options().max_degree, options.max_degree);
  EXPECT_EQ(restored->Options().ef_search, options.ef_search);
  EXPECT_EQ(restored->Options().check_relative_distance,
            options.check_relative_distance);
  EXPECT_EQ(restored->Options().nn_descent_iterations,
            options.nn_descent_iterations);
  EXPECT_DOUBLE_EQ(restored->Options().nn_descent_convergence_threshold,
                   options.nn_descent_convergence_threshold);
  EXPECT_EQ(restored->Options().random_seed, options.random_seed);
  EXPECT_FLOAT_EQ(restored->Options().graph_prune_alpha,
                  options.graph_prune_alpha);
  EXPECT_EQ(restored->Options().graph_min_in_degree,
            options.graph_min_in_degree);
  EXPECT_EQ(restored->Options().build_threads, 1U);
  ASSERT_EQ(restored->Graph().NodeCount(), source.Graph().NodeCount());
  EXPECT_EQ(restored->Graph().MaxDegree(), source.Graph().MaxDegree());
  for (size_t node = 0; node < source.Graph().NodeCount(); ++node) {
    const auto source_neighbors =
        source.Graph().Neighbors(static_cast<hypervec::GraphId>(node));
    const auto restored_neighbors =
        restored->Graph().Neighbors(static_cast<hypervec::GraphId>(node));
    EXPECT_TRUE(std::equal(source_neighbors.begin(), source_neighbors.end(),
                           restored_neighbors.begin(),
                           restored_neighbors.end()));
  }
  const auto report = hypervec::ValidateGraph(restored->Graph(),
                                              restored->EntryPoint());
  EXPECT_TRUE(report.IsStructurallyValid());
  EXPECT_EQ(report.reachable_nodes, static_cast<size_t>(source.n_total));
  EXPECT_EQ(restored->BuildStats().iterations, 0U);
  ExpectSameSearch(source, *restored, queries, 3);
  EXPECT_THROW(restored->Add(1, database.data()), hypervec::HypervecException);
}

TEST(IndexNNDescent, PersistenceRoundtripPreservesEmptyLpState) {
  hypervec::IndexNNDescentFlat source(2, hypervec::kMetricLp,
                                      hypervec::NNDescentIndexOptions{},
                                      3.0F);

  hypervec::VectorIOWriter writer;
  hypervec::WriteIndex(&source, &writer);
  hypervec::VectorIOReader reader;
  reader.data = writer.data;
  std::unique_ptr<hypervec::Index> restored_base =
      hypervec::ReadIndexUp(&reader);
  auto* restored =
      dynamic_cast<hypervec::IndexNNDescentFlat*>(restored_base.get());
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(restored->n_total, 0);
  EXPECT_EQ(restored->EntryPoint(), hypervec::kInvalidGraphId);
  EXPECT_EQ(restored->Graph().NodeCount(), 0U);
  EXPECT_EQ(restored->metric_type, hypervec::kMetricLp);
  EXPECT_FLOAT_EQ(restored->metric_arg, 3.0F);

  const std::array<float, 4> database = {1.0F, 2.0F, 3.0F, 4.0F};
  restored->Build(2, database.data());
  EXPECT_EQ(restored->n_total, 2);
}

TEST(IndexNNDescent, BatchSearchIsIndependentOfOpenMPQueryScheduling) {
  constexpr hypervec::idx_t n = 32, d = 4, nq = 7, k = 5;
  std::vector<float> data(n * d);
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = std::sin(float(i) * 0.37f) + std::cos(float(i) * 0.13f);
  struct ThreadGuard {
    int previous = omp_get_max_threads();
    ~ThreadGuard() { omp_set_num_threads(previous); }
  } guard;
  for (auto metric : {hypervec::kMetricL2, hypervec::kMetricInnerProduct}) {
    hypervec::NNDescentIndexOptions options;
    options.max_degree = n - 1;
    options.nn_descent_iterations = 4;
    hypervec::IndexNNDescentFlat index(d, metric, options);
    index.Build(n, data.data());
    hypervec::IndexFlat exact(d, metric);
    exact.Add(n, data.data());
    hypervec::IDSelectorRange selector(5, 25);
    hypervec::SearchParametersNNDescent params;
    params.ef_search = n;
    params.check_relative_distance = false;
    for (bool filtered : {false, true}) {
      params.sel = filtered ? &selector : nullptr;
      std::vector<float> expected(nq * k), actual(nq * k);
      std::vector<hypervec::idx_t> expected_ids(nq * k), actual_ids(nq * k);
      exact.Search(nq, data.data(), k, expected.data(), expected_ids.data(), &params);
      for (int threads : {1, 2, 4}) {
        omp_set_num_threads(threads);
        index.Search(nq, data.data(), k, actual.data(), actual_ids.data(), &params);
        EXPECT_EQ(expected_ids, actual_ids);
        for (size_t i = 0; i < actual.size(); ++i)
          EXPECT_NEAR(expected[i], actual[i], 1e-5f);
      }
    }
  }
}
