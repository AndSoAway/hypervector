/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#pragma once

#include <index/graph/graph_storage.h>
#include <index/graph/nn_descent_builder.h>
#include <index/index.h>
#include <quantization/quantizer.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace hypervec {

struct SearchParametersNNDescent : SearchParameters {
  size_t ef_search = 16;
  bool check_relative_distance = true;

  ~SearchParametersNNDescent() override = default;
};

struct NNDescentIndexOptions {
  size_t max_degree = 32;
  size_t ef_search = 16;
  bool check_relative_distance = true;
  size_t nn_descent_iterations = 30;
  size_t build_threads = 1;
  double nn_descent_convergence_threshold = 0.001;
  uint64_t random_seed = 0x9E3779B97F4A7C15ULL;
  float graph_prune_alpha = 1.2F;
  size_t graph_min_in_degree = 1;
};

/** Standalone kNN-graph index built with NN-Descent and searched by graph
 * traversal. Build is batch-only (Add throws); Reset followed by Build
 * creates a replacement.
 */
class IndexNNDescent : public Index {
 public:
  IndexNNDescent(std::unique_ptr<Quantizer> quantizer,
                 NNDescentIndexOptions options = {}, float metric_arg = 0.0F);
  ~IndexNNDescent() override = default;

  IndexNNDescent(const IndexNNDescent&) = delete;
  IndexNNDescent& operator=(const IndexNNDescent&) = delete;

  void Train(idx_t n, const float* x) override;
  uint32_t fourcc() const override;
  void write_body(IOWriter* f) const override;
  void Build(idx_t n, const float* x);
  void Build(idx_t n, const float* x, idx_t n_train_q,
             const float* xq_train);
  void Add(idx_t n, const float* x) override;
  void Search(idx_t n, const float* x, idx_t k, float* distances, idx_t* labels,
              const SearchParameters* params = nullptr) const override;
  void Reset() override;
  void Reconstruct(idx_t key, float* recons) const override;
  DistanceComputer* GetDistanceComputer() const override;

  void RestoreState(InMemoryCodeStore code_store, MutableBoundedGraph graph,
                    GraphId entry_point);

  const NNDescentIndexOptions& Options() const noexcept { return options_; }
  const Quantizer& QuantizerModel() const noexcept { return *quantizer_; }
  const InMemoryCodeStore& CodeStore() const noexcept { return code_store_; }
  const GraphStorage& Graph() const noexcept { return graph_; }
  GraphId EntryPoint() const noexcept { return entry_point_; }
  const NNDescentStats& BuildStats() const noexcept { return build_stats_; }

 private:
  void ValidateAlignedState() const;

  NNDescentIndexOptions options_;
  std::unique_ptr<Quantizer> quantizer_;
  InMemoryCodeStore code_store_;
  MutableBoundedGraph graph_;
  GraphId entry_point_ = kInvalidGraphId;
  NNDescentStats build_stats_;
};

/** Lossless float32 NN-Descent index. */
class IndexNNDescentFlat final : public IndexNNDescent {
 public:
  uint32_t fourcc() const override;
  void write_body(IOWriter* f) const override;
  IndexNNDescentFlat(idx_t dimension, MetricType metric = kMetricL2,
                     NNDescentIndexOptions options = {},
                     float metric_arg = 0.0F);
};

}  // namespace hypervec
