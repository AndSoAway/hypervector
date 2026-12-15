/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <index/graph/graph_searcher.h>
#include <index/graph/visited_table.h>
#include <index/nndescent/index_nndescent.h>
#include <omp.h>
#include <utils/distances/distance_computer.h>
#include <utils/distances/extra_distances.h>
#include <utils/distances/metric_type.h>
#include <utils/log/assert.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <utils/structures/span.h>
#include <utility>
#include <vector>

namespace hypervec {
namespace {

std::unique_ptr<DistanceComputer> MakeTraversalDistance(
    const Quantizer& quantizer, EncodedVectorView store) {
  std::unique_ptr<DistanceComputer> distance =
      quantizer.CreateDistanceComputer(store);
  if (IsSimilarityMetric(quantizer.Metric())) {
    return std::make_unique<NegativeDistanceComputer>(distance.release());
  }
  return distance;
}

template <typename VectorDistanceType>
class RawBuildDistanceComputer final : public DistanceComputer {
 public:
  RawBuildDistanceComputer(const float* vectors, VectorDistanceType distance)
      : vectors_(vectors), distance_(std::move(distance)) {}

  void SetQuery(const float* query) override { query_ = query; }

  float operator()(idx_t index) override {
    return distance_(query_,
                     vectors_ + static_cast<size_t>(index) * distance_.d);
  }

  float symmetric_dis(idx_t lhs, idx_t rhs) override {
    return distance_(vectors_ + static_cast<size_t>(lhs) * distance_.d,
                     vectors_ + static_cast<size_t>(rhs) * distance_.d);
  }

 private:
  const float* vectors_;
  VectorDistanceType distance_;
  const float* query_ = nullptr;
};

std::unique_ptr<DistanceComputer> MakeBuildDistance(
    const Quantizer& quantizer, EncodedVectorView store, const float* vectors,
    float metric_arg) {
  if (dynamic_cast<const FlatQuantizer*>(&quantizer) == nullptr) {
    return MakeTraversalDistance(quantizer, store);
  }
  // Flat encoding is an exact copy of the input. During Build, read the
  // caller-owned float vectors directly instead of decoding two codes for
  // every pair. The persisted codes and search distance stay unchanged.
  std::unique_ptr<DistanceComputer> distance = with_VectorDistance(
      static_cast<size_t>(quantizer.Dimension()), quantizer.Metric(),
      metric_arg, [vectors](auto vd) -> std::unique_ptr<DistanceComputer> {
        return std::make_unique<RawBuildDistanceComputer<decltype(vd)>>(
            vectors, std::move(vd));
      });
  if (IsSimilarityMetric(quantizer.Metric())) {
    return std::make_unique<NegativeDistanceComputer>(distance.release());
  }
  return distance;
}

GraphId SelectEntryPoint(idx_t count, idx_t dimension, const float* data,
                         DistanceComputer* distance) {
  if (count == 0) {
    return kInvalidGraphId;
  }
  std::vector<double> sums(static_cast<size_t>(dimension), 0.0);
  for (idx_t node = 0; node < count; ++node) {
    for (idx_t component = 0; component < dimension; ++component) {
      sums[static_cast<size_t>(component)] +=
          data[static_cast<size_t>(node) * static_cast<size_t>(dimension) +
               static_cast<size_t>(component)];
    }
  }
  std::vector<float> centroid(static_cast<size_t>(dimension));
  for (idx_t component = 0; component < dimension; ++component) {
    centroid[static_cast<size_t>(component)] =
        static_cast<float>(sums[static_cast<size_t>(component)] /
                           static_cast<double>(count));
  }
  distance->SetQuery(centroid.data());
  GraphId best = kInvalidGraphId;
  float best_distance = (std::numeric_limits<float>::infinity)();
  for (idx_t node = 0; node < count; ++node) {
    const float candidate_distance = (*distance)(node);
    HYPERVEC_THROW_IF_NOT_MSG(
        !std::isnan(candidate_distance),
        "IndexNNDescent::Build: entry distance returned NaN");
    if (best == kInvalidGraphId || candidate_distance < best_distance ||
        (candidate_distance == best_distance && node < best)) {
      best = static_cast<GraphId>(node);
      best_distance = candidate_distance;
    }
  }
  return best;
}

float ExternalDistance(float traversal_distance, MetricType metric) {
  return IsSimilarityMetric(metric) ? -traversal_distance : traversal_distance;
}

// ODescent-style finalization (practices borrowed from vsag's hgraph
// ODescent builder). The directed kNN graph produced by NN-Descent is
// locally connected but not navigable: a node with no inbound edges is
// unreachable by greedy traversal, which is why searching the raw graph
// collapses. Merging reverse edges makes the graph bidirectional,
// alpha-scaled pruning keeps the surviving edges spread out (candidates
// whose merged neighborhood is at most min_in_degree wide are exempt, so
// weakly connected nodes stay reachable), and a final reverse-edge merge
// restores the symmetry pruning broke. The published graph supports plain
// greedy search without any dedicated search-side traversal.
void FinalizeNavigableGraph(
    MutableBoundedGraph& graph,
    const std::function<std::unique_ptr<DistanceComputer>()>& make_distance,
    size_t node_count, size_t max_degree, float alpha, size_t min_in_degree,
    size_t build_threads) {
  if (node_count < 2) {
    return;
  }
  min_in_degree = std::min(min_in_degree, node_count - 1);
  const size_t workers =
      std::min(std::max<size_t>(build_threads, 1), node_count);
  std::vector<std::unique_ptr<DistanceComputer>> distances(workers);
  for (std::unique_ptr<DistanceComputer>& worker_distance : distances) {
    worker_distance = make_distance();
  }

  std::vector<std::vector<GraphId>> reverse_map(node_count);
  const auto collect_reverse = [&graph, &reverse_map, node_count]() {
    for (auto& reverse : reverse_map) {
      reverse.clear();
    }
    for (size_t node = 0; node < node_count; ++node) {
      for (const GraphId neighbor :
           graph.Neighbors(static_cast<GraphId>(node))) {
        if (neighbor >= 0 && static_cast<size_t>(neighbor) != node) {
          reverse_map[static_cast<size_t>(neighbor)].push_back(
              static_cast<GraphId>(node));
        }
      }
    }
  };
  collect_reverse();

  // In the merged bidirectional candidate set every edge appears in both
  // endpoint lists, so a node's merged list length equals its in-degree.
  std::vector<uint32_t> merged_count(node_count);
#pragma omp parallel num_threads(static_cast<int>(workers))
  {
    std::vector<GraphId> ids;
#pragma omp for schedule(static)
    for (std::ptrdiff_t offset = 0;
         offset < static_cast<std::ptrdiff_t>(node_count); ++offset) {
      ids.clear();
      for (const GraphId neighbor :
           graph.Neighbors(static_cast<GraphId>(offset))) {
        if (neighbor >= 0 && static_cast<GraphId>(offset) != neighbor) {
          ids.push_back(neighbor);
        }
      }
      for (const GraphId reverse : reverse_map[static_cast<size_t>(offset)]) {
        ids.push_back(reverse);
      }
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      merged_count[static_cast<size_t>(offset)] =
          static_cast<uint32_t>(ids.size());
    }
  }

  std::exception_ptr error;
  std::mutex error_mutex;
#pragma omp parallel num_threads(static_cast<int>(workers))
  {
    const size_t worker = static_cast<size_t>(omp_get_thread_num());
    DistanceComputer& distance = *distances[worker];
    std::vector<std::pair<float, GraphId>> merged;
    std::vector<GraphId> forward_ids;
    std::vector<GraphId> output;
#pragma omp for schedule(dynamic)
    for (std::ptrdiff_t offset = 0;
         offset < static_cast<std::ptrdiff_t>(node_count); ++offset) {
      try {
        const GraphId node = static_cast<GraphId>(offset);
        merged.clear();
        forward_ids.clear();
        for (const GraphId neighbor : graph.Neighbors(node)) {
          if (neighbor >= 0 && neighbor != node) {
            merged.emplace_back(distance.symmetric_dis(offset, neighbor),
                                neighbor);
            forward_ids.push_back(neighbor);
          }
        }
        for (const GraphId reverse :
             reverse_map[static_cast<size_t>(offset)]) {
          if (std::find(forward_ids.begin(), forward_ids.end(), reverse) ==
              forward_ids.end()) {
            merged.emplace_back(distance.symmetric_dis(offset, reverse),
                                reverse);
          }
        }
        std::sort(merged.begin(), merged.end());
        merged.erase(
            std::unique(merged.begin(), merged.end(),
                        [](const std::pair<float, GraphId>& lhs,
                           const std::pair<float, GraphId>& rhs) {
                          return lhs.second == rhs.second;
                        }),
            merged.end());
        output.clear();
        for (const auto& [candidate_distance, candidate] : merged) {
          bool keep = true;
          if (merged_count[static_cast<size_t>(candidate)] > min_in_degree) {
            for (const GraphId selected : output) {
              if (alpha * distance.symmetric_dis(selected, candidate) <
                  candidate_distance) {
                keep = false;
                break;
              }
            }
          }
          if (keep) {
            output.push_back(candidate);
            if (output.size() == max_degree) {
              break;
            }
          }
        }
        graph.SetNeighbors(
            node, Span<const GraphId>(output.data(), output.size()));
      } catch (...) {
        const std::lock_guard<std::mutex> guard(error_mutex);
        if (!error) {
          error = std::current_exception();
        }
      }
    }
  }
  if (error) {
    std::rethrow_exception(error);
  }

  collect_reverse();
#pragma omp parallel num_threads(static_cast<int>(workers))
  {
    const size_t worker = static_cast<size_t>(omp_get_thread_num());
    DistanceComputer& distance = *distances[worker];
    std::vector<std::pair<float, GraphId>> merged;
    std::vector<GraphId> forward_ids;
    std::vector<GraphId> output;
#pragma omp for schedule(dynamic)
    for (std::ptrdiff_t offset = 0;
         offset < static_cast<std::ptrdiff_t>(node_count); ++offset) {
      try {
        const GraphId node = static_cast<GraphId>(offset);
        if (reverse_map[static_cast<size_t>(offset)].empty()) {
          continue;
        }
        merged.clear();
        forward_ids.clear();
        for (const GraphId neighbor : graph.Neighbors(node)) {
          merged.emplace_back(distance.symmetric_dis(offset, neighbor),
                              neighbor);
          forward_ids.push_back(neighbor);
        }
        for (const GraphId reverse :
             reverse_map[static_cast<size_t>(offset)]) {
          if (std::find(forward_ids.begin(), forward_ids.end(), reverse) ==
              forward_ids.end()) {
            merged.emplace_back(distance.symmetric_dis(offset, reverse),
                                reverse);
          }
        }
        std::sort(merged.begin(), merged.end());
        merged.erase(
            std::unique(merged.begin(), merged.end(),
                        [](const std::pair<float, GraphId>& lhs,
                           const std::pair<float, GraphId>& rhs) {
                          return lhs.second == rhs.second;
                        }),
            merged.end());
        if (merged.size() > max_degree) {
          merged.resize(max_degree);
        }
        output.clear();
        for (const auto& candidate : merged) {
          output.push_back(candidate.second);
        }
        graph.SetNeighbors(
            node, Span<const GraphId>(output.data(), output.size()));
      } catch (...) {
        const std::lock_guard<std::mutex> guard(error_mutex);
        if (!error) {
          error = std::current_exception();
        }
      }
    }
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

}  // namespace

IndexNNDescent::IndexNNDescent(std::unique_ptr<Quantizer> quantizer,
                               NNDescentIndexOptions options,
                               float metric_arg)
    : Index(),
      options_(std::move(options)),
      quantizer_(std::move(quantizer)),
      code_store_(quantizer_->CodeSize()),
      graph_(std::max<size_t>(options_.max_degree, 1)) {
  d = static_cast<int>(quantizer_->Dimension());
  metric_type = quantizer_->Metric();
  this->metric_arg = metric_arg;
  HYPERVEC_THROW_IF_NOT_MSG(options_.max_degree > 0,
                            "IndexNNDescent: max_degree must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(options_.nn_descent_iterations > 0,
                            "IndexNNDescent: iterations must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      options_.build_threads >= 1 &&
          options_.build_threads <=
              static_cast<size_t>(std::numeric_limits<int>::max()),
      "IndexNNDescent: build_threads must be in [1, INT_MAX]");
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(options_.graph_prune_alpha) &&
          options_.graph_prune_alpha >= 1.0F,
      "IndexNNDescent: graph_prune_alpha must be finite and >= 1");
  is_trained = quantizer_->IsTrained();
}


void IndexNNDescent::Train(idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT_MSG(
      n_total == 0,
      "IndexNNDescent::Train: a populated index cannot be retrained");
  quantizer_->Train(n, x);
  is_trained = quantizer_->IsTrained();
  HYPERVEC_THROW_IF_NOT_MSG(
      is_trained, "IndexNNDescent::Train: quantizer did not become trained");
}

void IndexNNDescent::Build(idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT_MSG(n_total == 0,
                            "IndexNNDescent::Build: index must be empty");
  HYPERVEC_THROW_IF_NOT_FMT(
      n > 0, "IndexNNDescent::Build: n must be positive, got %" PRId64,
      static_cast<int64_t>(n));
  HYPERVEC_THROW_IF_NOT_MSG(x != nullptr,
                            "IndexNNDescent::Build: x must not be null");
  constexpr idx_t kMaxNodeCount =
      static_cast<idx_t>((std::numeric_limits<GraphId>::max)()) + 1;
  HYPERVEC_THROW_IF_NOT_MSG(n <= kMaxNodeCount,
                            "IndexNNDescent::Build: vector count exceeds "
                            "GraphId capacity");
  if (!is_trained || !quantizer_->IsTrained()) {
    Train(n, x);
  }
  HYPERVEC_THROW_IF_NOT_MSG(is_trained && quantizer_->IsTrained(),
                            "IndexNNDescent::Build: quantizer is not trained");

  const size_t encoded_size =
      mul_no_overflow(static_cast<size_t>(n), quantizer_->CodeSize(),
                      "IndexNNDescent::Build encoded dataset size");
  std::vector<uint8_t> encoded(encoded_size);
  quantizer_->Encode(n, x, encoded.data());
  InMemoryCodeStore staged_store(quantizer_->CodeSize());
  staged_store.Append(n, encoded.data());

  NNDescentOptions builder_options;
  builder_options.max_degree = options_.max_degree;
  builder_options.max_iterations = options_.nn_descent_iterations;
  builder_options.convergence_threshold =
      options_.nn_descent_convergence_threshold;
  builder_options.random_seed = options_.random_seed;
  builder_options.build_threads = options_.build_threads;
  NNDescentBuilder builder(builder_options);

  auto make_distance = [this, &staged_store, x]()
      -> std::unique_ptr<DistanceComputer> {
    return MakeBuildDistance(*quantizer_, staged_store.View(), x, metric_arg);
  };
  std::unique_ptr<DistanceComputer> build_distance = make_distance();
  NNDescentStats staged_stats;
  MutableBoundedGraph staged_graph =
      builder.Build(*build_distance, static_cast<size_t>(n), &staged_stats,
                    make_distance);
  FinalizeNavigableGraph(staged_graph, make_distance, static_cast<size_t>(n),
                         options_.max_degree, options_.graph_prune_alpha,
                         options_.graph_min_in_degree, options_.build_threads);

  const GraphId staged_entry =
      SelectEntryPoint(n, d, x, build_distance.get());
  HYPERVEC_THROW_IF_NOT_MSG(staged_entry != kInvalidGraphId,
                            "IndexNNDescent::Build: failed to select entry "
                            "point");

  code_store_ = std::move(staged_store);
  graph_ = std::move(staged_graph);
  entry_point_ = staged_entry;
  build_stats_ = staged_stats;
  n_total = n;
  ValidateAlignedState();
}

void IndexNNDescent::Build(idx_t n, const float* x, idx_t n_train_q,
                             const float* xq_train) {
  HYPERVEC_THROW_IF_NOT_MSG(n_train_q >= 0,
                            "IndexNNDescent::Build: query training count must "
                            "be non-negative");
  HYPERVEC_THROW_IF_NOT_MSG(
      n_train_q == 0 || xq_train != nullptr,
      "IndexNNDescent::Build: query training data must not be null");
  Build(n, x);
}

void IndexNNDescent::Add(idx_t /*n*/, const float* /*x*/) {
  HYPERVEC_THROW_MSG(
      "IndexNNDescent::Add: incremental insertion is not supported; use "
      "Build");
}

void IndexNNDescent::Search(idx_t n, const float* x, idx_t k, float* distances,
                              idx_t* labels,
                              const SearchParameters* params) const {
  HYPERVEC_THROW_IF_NOT_FMT(
      n >= 0, "IndexNNDescent::Search: n must be non-negative, got %" PRId64,
      static_cast<int64_t>(n));
  HYPERVEC_THROW_IF_NOT_FMT(
      k > 0, "IndexNNDescent::Search: k must be positive, got %" PRId64,
      static_cast<int64_t>(k));
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || x != nullptr,
      "IndexNNDescent::Search: x must not be null when n is positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || distances != nullptr,
      "IndexNNDescent::Search: distances must not be null when n is "
      "positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || labels != nullptr,
      "IndexNNDescent::Search: labels must not be null when n is positive");
  ValidateAlignedState();
  if (n == 0) {
    return;
  }

  const bool similarity = IsSimilarityMetric(metric_type);
  const float padding = similarity
                            ? -(std::numeric_limits<float>::infinity)()
                            : (std::numeric_limits<float>::infinity)();
  const size_t output_size =
      mul_no_overflow(static_cast<size_t>(n), static_cast<size_t>(k),
                      "IndexNNDescent::Search output size");
  std::fill_n(distances, output_size, padding);
  std::fill_n(labels, output_size, static_cast<idx_t>(-1));
  if (n_total == 0) {
    return;
  }

  size_t ef_search = options_.ef_search;
  bool check_relative_distance = options_.check_relative_distance;
  if (const auto* nn_params =
          dynamic_cast<const SearchParametersNNDescent*>(params)) {
    ef_search = nn_params->ef_search;
    check_relative_distance = nn_params->check_relative_distance;
  }
  HYPERVEC_THROW_IF_NOT_MSG(ef_search > 0,
                            "IndexNNDescent::Search: ef_search must be "
                            "positive");
  ef_search = std::max(ef_search, static_cast<size_t>(k));

  const IDSelector* selector = params == nullptr ? nullptr : params->sel;
  const GraphSearchOptions search_options{
      ef_search, check_relative_distance, selector};

  // The finalized graph is bidirectional and diversity-pruned, so plain
  // greedy traversal from the navigation point reaches every node.
  const GraphId entry_entries[] = {entry_point_};

#pragma omp parallel
  {
    std::unique_ptr<DistanceComputer> distance =
        MakeTraversalDistance(*quantizer_, code_store_.View());
    const GraphSearcher searcher(graph_);
    VisitedTable visited(graph_.NodeCount(), false);

#pragma omp for schedule(dynamic)
    for (idx_t query = 0; query < n; ++query) {
      distance->SetQuery(x + static_cast<size_t>(query) * d);
      const std::vector<GraphSearchResult> results = searcher.Search(
          *distance, Span<const GraphId>(entry_entries, 1),
          search_options, &visited);
      const size_t result_count =
          std::min(results.size(), static_cast<size_t>(k));
      const size_t offset =
          static_cast<size_t>(query) * static_cast<size_t>(k);
      for (size_t r = 0; r < result_count; ++r) {
        distances[offset + r] =
            ExternalDistance(results[r].distance, metric_type);
        labels[offset + r] = results[r].id;
      }
    }
  }
}

void IndexNNDescent::Reset() {
  code_store_.Reset();
  graph_.Resize(0);
  entry_point_ = kInvalidGraphId;
  n_total = 0;
  build_stats_.Reset();
}

void IndexNNDescent::Reconstruct(idx_t key, float* recons) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      key >= 0 && key < n_total,
      "IndexNNDescent::Reconstruct: key is outside [0, n_total)");
  HYPERVEC_THROW_IF_NOT_MSG(recons != nullptr,
                            "IndexNNDescent::Reconstruct: output must not be "
                            "null");
  quantizer_->Decode(1, code_store_.Code(key), recons);
}

DistanceComputer* IndexNNDescent::GetDistanceComputer() const {
  return quantizer_->CreateDistanceComputer(code_store_.View()).release();
}

void IndexNNDescent::RestoreState(InMemoryCodeStore code_store,
                                    MutableBoundedGraph graph,
                                    GraphId entry_point) {
  n_total = code_store.Size();
  code_store_ = std::move(code_store);
  graph_ = std::move(graph);
  entry_point_ = entry_point;
  is_trained = true;
  ValidateAlignedState();
}

void IndexNNDescent::ValidateAlignedState() const {
  HYPERVEC_THROW_IF_NOT_FMT(
      static_cast<size_t>(n_total) == graph_.NodeCount(),
      "IndexNNDescent state: %lld vectors but %zu graph nodes",
      static_cast<long long>(n_total), graph_.NodeCount());
  HYPERVEC_THROW_IF_NOT_MSG(
      entry_point_ == kInvalidGraphId ||
          (entry_point_ >= 0 && entry_point_ < n_total),
      "IndexNNDescent state: entry point is outside the graph");
}

IndexNNDescentFlat::IndexNNDescentFlat(idx_t dimension, MetricType metric,
                                        NNDescentIndexOptions options,
                                        float metric_arg)
    : IndexNNDescent(std::make_unique<FlatQuantizer>(dimension, metric,
                                                     metric_arg),
                     std::move(options), metric_arg) {}

}  // namespace hypervec
