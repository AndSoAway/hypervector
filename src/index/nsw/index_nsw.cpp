/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <index/graph/graph_searcher.h>
#include <index/graph/graph_validation.h>
#include <index/graph/visited_table.h>
#include <index/nsw/index_nsw.h>
#include <omp.h>
#include <utils/distances/distance_computer.h>
#include <utils/distances/metric_type.h>
#include <utils/log/assert.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hypervec {
namespace {

size_t QuantizerCodeSize(const std::unique_ptr<Quantizer>& quantizer) {
  HYPERVEC_THROW_IF_NOT_MSG(quantizer != nullptr,
                            "IndexNSW: quantizer must not be null");
  return quantizer->CodeSize();
}

std::unique_ptr<DistanceComputer> MakeTraversalDistance(
    const Quantizer& quantizer, EncodedVectorView store) {
  std::unique_ptr<DistanceComputer> distance =
      quantizer.CreateDistanceComputer(store);
  if (IsSimilarityMetric(quantizer.Metric())) {
    return std::make_unique<NegativeDistanceComputer>(distance.release());
  }
  return distance;
}

float ExternalDistance(float traversal_distance, MetricType metric) {
  return IsSimilarityMetric(metric) ? -traversal_distance : traversal_distance;
}

std::unique_ptr<Quantizer> MakeFlat(idx_t dimension, MetricType metric,
                                    float metric_arg) {
  return std::make_unique<FlatQuantizer>(dimension, metric, metric_arg);
}

/** MutableGraphStorage proxy that snapshots the neighbor list of a pre-add
 * node on its first mutation, so a failed in-place Add can roll the graph
 * back without cloning the whole code store and adjacency — the per-batch
 * clone grows with n_total and dominates batched ingestion. */
class UndoCaptureGraph final : public MutableGraphStorage {
 public:
  UndoCaptureGraph(MutableGraphStorage& target, size_t prior_node_count)
      : target_(target), frontier_(prior_node_count) {}

  size_t NodeCount() const noexcept override { return target_.NodeCount(); }
  size_t MaxDegree() const noexcept override { return target_.MaxDegree(); }
  GraphNeighborList Neighbors(GraphId node) const override {
    return target_.Neighbors(node);
  }
  void Prefetch(GraphId node) const noexcept override {
    target_.Prefetch(node);
  }
  void Resize(size_t node_count) override { target_.Resize(node_count); }

  void SetNeighbors(GraphId node, GraphNeighborView neighbors) override {
    CaptureOnce(node);
    target_.SetNeighbors(node, neighbors);
  }

  /** Restore every captured prior-node neighbor list. */
  void Rollback() {
    for (auto& shard : captured_) {
      for (const auto& [node, snapshot] : shard) {
        target_.SetNeighbors(node, GraphNeighborView(snapshot));
      }
    }
  }

 private:
  void CaptureOnce(GraphId node) {
    if (node < 0 || static_cast<size_t>(node) >= frontier_) {
      return;  // Appended nodes are dropped by Resize on rollback.
    }
    const size_t shard = static_cast<size_t>(node) % kShards;
    std::lock_guard<std::mutex> guard(shard_mutexes_[shard]);
    auto& bucket = captured_[shard];
    if (bucket.find(node) == bucket.end()) {
      const GraphNeighborList current = target_.Neighbors(node);
      bucket.emplace(node,
                     std::vector<GraphId>(current.begin(), current.end()));
    }
  }

  static constexpr size_t kShards = 64;
  MutableGraphStorage& target_;
  size_t frontier_;
  std::array<std::mutex, kShards> shard_mutexes_;
  std::array<std::unordered_map<GraphId, std::vector<GraphId>>, kShards>
      captured_;
};

}  // namespace

IndexNSW::IndexNSW(std::unique_ptr<Quantizer> quantizer,
                   NSWIndexOptions options, float metric_arg)
    : Index(),
      options_(options),
      quantizer_(std::move(quantizer)),
      code_store_(QuantizerCodeSize(quantizer_)),
      graph_(options.max_degree),
      builder_(NSWBuildOptions{options.ef_construction,
                               options.check_relative_distance,
                               options.fill_to_max_degree}) {
  HYPERVEC_THROW_IF_NOT_FMT(
      quantizer_->Dimension() > 0 &&
          quantizer_->Dimension() <= std::numeric_limits<int>::max(),
      "IndexNSW: dimension must be in [1, %d]",
      std::numeric_limits<int>::max());
  HYPERVEC_THROW_IF_NOT_MSG(options_.ef_construction >= options_.max_degree,
                            "IndexNSW: ef_construction must cover max_degree");
  HYPERVEC_THROW_IF_NOT_MSG(options_.ef_search > 0,
                            "IndexNSW: ef_search must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      options_.build_threads > 0 &&
          options_.build_threads <=
              static_cast<size_t>((std::numeric_limits<int>::max)()),
      "IndexNSW: build_threads must be in [1, INT_MAX]");
  HYPERVEC_THROW_IF_NOT_MSG(
      quantizer_->Metric() != kMetricLp ||
          (std::isfinite(metric_arg) && metric_arg > 0.0F),
      "IndexNSW: kMetricLp requires a finite, positive metric_arg");

  d = static_cast<int>(quantizer_->Dimension());
  metric_type = quantizer_->Metric();
  this->metric_arg = metric_arg;
  is_trained = quantizer_->IsTrained();
}

void IndexNSW::SetBuildThreads(size_t count) {
  HYPERVEC_THROW_IF_NOT_MSG(
      count > 0 &&
          count <= static_cast<size_t>((std::numeric_limits<int>::max)()),
      "IndexNSW: build_threads must be in [1, INT_MAX]");
  options_.build_threads = count;
}

void IndexNSW::Train(idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT_MSG(
      n_total == 0, "IndexNSW::Train: a populated index cannot be retrained");
  quantizer_->Train(n, x);
  is_trained = quantizer_->IsTrained();
  HYPERVEC_THROW_IF_NOT_MSG(
      is_trained, "IndexNSW::Train: quantizer did not become trained");
}

void IndexNSW::Add(idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT_FMT(
      n >= 0, "IndexNSW::Add: n must be non-negative, got %" PRId64,
      static_cast<int64_t>(n));
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || x != nullptr,
      "IndexNSW::Add: x must not be null when n is positive");
  HYPERVEC_THROW_IF_NOT_MSG(is_trained && quantizer_->IsTrained(),
                            "IndexNSW::Add: call Train before Add");
  ValidateAlignedState();
  if (n == 0) {
    return;
  }

  constexpr idx_t kMaxNodeCount =
      static_cast<idx_t>((std::numeric_limits<GraphId>::max)()) + 1;
  HYPERVEC_THROW_IF_NOT_MSG(
      n_total <= kMaxNodeCount && n <= kMaxNodeCount - n_total,
      "IndexNSW::Add: vector count exceeds GraphId capacity");
  const idx_t new_total = n_total + n;
  const size_t old_node_count = graph_.NodeCount();

  const size_t encoded_size =
      mul_no_overflow(static_cast<size_t>(n), quantizer_->CodeSize(),
                      "IndexNSW::Add encoded batch size");
  std::vector<uint8_t> encoded(encoded_size);
  quantizer_->Encode(n, x, encoded.data());

  // In-place transactional append: prior neighbor lists are captured on
  // first mutation, so a failed batch rolls back through UndoCaptureGraph
  // plus graph/code-store truncation instead of cloning the whole index.
  code_store_.Append(n, encoded.data());
  UndoCaptureGraph undo_graph(graph_, old_node_count);
  GraphId next_entry_point = entry_point_;
  NSWBuildStats staged_stats;
  try {
    std::unique_ptr<DistanceComputer> distance =
        MakeTraversalDistance(*quantizer_, code_store_.View());

    idx_t first = n_total;
    const idx_t pending = new_total - n_total;
    // Avoid nested teams: when called from an existing parallel region the
    // serial path already owns the caller's thread and skips per-worker state.
    const bool parallel_enabled =
        options_.build_threads > 1 && pending > 1 && !omp_in_parallel();
    // Seed a navigable graph before concurrent workers read a fixed snapshot.
    const idx_t bootstrap_end =
        parallel_enabled
            ? std::min(new_total, std::max(n_total, idx_t{256}))
            : new_total;
    const auto append_serial = [&](idx_t node) {
      distance->SetQuery(x + static_cast<size_t>(node - n_total) * d);
      const NSWInsertionResult result = builder_.AddNode(
          *distance, undo_graph, next_entry_point, &staged_stats);
      HYPERVEC_THROW_IF_NOT_MSG(
          result.node_id == node,
          "IndexNSW::Add: graph and vector identifiers diverged");
      next_entry_point = result.entry_point;
    };
    for (idx_t node = first; node < bootstrap_end; ++node) {
      append_serial(node);
    }

    first = bootstrap_end;
    if (first < new_total) {
      const int workers = static_cast<int>(
          std::min<idx_t>(options_.build_threads, new_total - first));
      if (workers <= 1) {
        for (idx_t node = first; node < new_total; ++node) {
          append_serial(node);
        }
      } else {
        std::vector<std::unique_ptr<DistanceComputer>> distances;
        std::vector<NSWBuildStats> worker_stats(workers);
        distances.reserve(workers);
        for (int worker = 0; worker < workers; ++worker) {
          distances.push_back(
              MakeTraversalDistance(*quantizer_, code_store_.View()));
        }
        // Bound lock-table memory for large indexes; reciprocal updates are
        // serialized through a striped table selected by node ID.
        constexpr size_t kMaxNodeLockStripes = 4096;
        std::vector<std::mutex> node_locks(
            std::min(static_cast<size_t>(new_total), kMaxNodeLockStripes));
        constexpr idx_t kBatchSize = 256;
        for (idx_t begin = first; begin < new_total; begin += kBatchSize) {
          const idx_t end = std::min(new_total, begin + kBatchSize);
          undo_graph.Resize(static_cast<size_t>(end));
          std::vector<std::vector<GraphId>> proposals(end - begin);
          std::vector<std::unique_ptr<VisitedTable>> visited;
          visited.reserve(workers);
          for (int worker = 0; worker < workers; ++worker) {
            // Sparse visited sets avoid clearing a million entries per batch.
            visited.push_back(
                std::make_unique<VisitedTable>(undo_graph.NodeCount(), true));
          }
          std::exception_ptr error;
          std::mutex error_mutex;
          std::atomic<bool> failed{false};
#pragma omp parallel for num_threads(workers) schedule(dynamic, 4)
          for (idx_t node = begin; node < end; ++node) {
            if (failed.load(std::memory_order_relaxed)) {
              continue;
            }
            const int worker = omp_get_thread_num();
            try {
              distances[worker]->SetQuery(
                  x + static_cast<size_t>(node - n_total) * d);
              proposals[node - begin] = builder_.Propose(
                  *distances[worker], undo_graph, next_entry_point,
                  visited[worker].get(), &worker_stats[worker]);
            } catch (...) {
              std::lock_guard<std::mutex> lock(error_mutex);
              if (error == nullptr) {
                error = std::current_exception();
              }
              failed.store(true, std::memory_order_relaxed);
            }
          }
          if (error != nullptr) {
            std::rethrow_exception(error);
          }
          error = nullptr;
          failed.store(false, std::memory_order_relaxed);
#pragma omp parallel for num_threads(workers) schedule(dynamic, 4)
          for (idx_t node = begin; node < end; ++node) {
            if (failed.load(std::memory_order_relaxed)) {
              continue;
            }
            const int worker = omp_get_thread_num();
            try {
              builder_.CommitConcurrent(
                  *distances[worker], undo_graph, static_cast<GraphId>(node),
                  proposals[node - begin],
                  Span<std::mutex>(node_locks.data(), node_locks.size()),
                  &worker_stats[worker]);
            } catch (...) {
              std::lock_guard<std::mutex> lock(error_mutex);
              if (error == nullptr) {
                error = std::current_exception();
              }
              failed.store(true, std::memory_order_relaxed);
            }
          }
          if (error != nullptr) {
            std::rethrow_exception(error);
          }
        }
        for (const NSWBuildStats& stats : worker_stats) {
          staged_stats.Combine(stats);
        }
      }
    }
  } catch (...) {
    undo_graph.Rollback();
    graph_.Resize(old_node_count);
    code_store_.Truncate(n_total);
    throw;
  }

  entry_point_ = next_entry_point;
  n_total = new_total;
  build_stats_.Combine(staged_stats);
}

void IndexNSW::Search(idx_t n, const float* x, idx_t k, float* distances,
                      idx_t* labels, const SearchParameters* params) const {
  HYPERVEC_THROW_IF_NOT_FMT(
      n >= 0, "IndexNSW::Search: n must be non-negative, got %" PRId64,
      static_cast<int64_t>(n));
  HYPERVEC_THROW_IF_NOT_FMT(
      k > 0, "IndexNSW::Search: k must be positive, got %" PRId64,
      static_cast<int64_t>(k));
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || x != nullptr,
      "IndexNSW::Search: x must not be null when n is positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || distances != nullptr,
      "IndexNSW::Search: distances must not be null when n is positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || labels != nullptr,
      "IndexNSW::Search: labels must not be null when n is positive");
  ValidateAlignedState();
  if (n == 0) {
    return;
  }

  const bool similarity = IsSimilarityMetric(metric_type);
  const float padding = similarity ? -(std::numeric_limits<float>::infinity)()
                                   : (std::numeric_limits<float>::infinity)();
  const size_t output_size =
      mul_no_overflow(static_cast<size_t>(n), static_cast<size_t>(k),
                      "IndexNSW::Search output size");
  std::fill_n(distances, output_size, padding);
  std::fill_n(labels, output_size, static_cast<idx_t>(-1));
  if (n_total == 0) {
    return;
  }

  size_t ef_search = options_.ef_search;
  bool check_relative_distance = options_.check_relative_distance;
  if (const auto* nsw_params =
          dynamic_cast<const SearchParametersNSW*>(params)) {
    ef_search = nsw_params->ef_search;
    check_relative_distance = nsw_params->check_relative_distance;
  }
  HYPERVEC_THROW_IF_NOT_MSG(ef_search > 0,
                            "IndexNSW::Search: ef_search must be positive");
  ef_search = std::max(ef_search, static_cast<size_t>(k));

  const IDSelector* selector = params == nullptr ? nullptr : params->sel;
  // Queries are independent: every OpenMP thread owns its distance computer,
  // visited table and searcher view; result rows are disjoint and the graph
  // stays read-only, so parallelize when the caller enables more threads.
  std::exception_ptr search_error;
  std::mutex search_error_mutex;
#pragma omp parallel
  {
    std::unique_ptr<DistanceComputer> distance;
    std::unique_ptr<VisitedTable> visited;
    std::unique_ptr<GraphSearcher> searcher;
    bool ready = true;
    try {
      distance = MakeTraversalDistance(*quantizer_, code_store_.View());
      searcher = std::make_unique<GraphSearcher>(graph_);
      visited = std::make_unique<VisitedTable>(graph_.NodeCount(), false);
    } catch (...) {
      ready = false;
      std::lock_guard<std::mutex> lock(search_error_mutex);
      if (!search_error) {
        search_error = std::current_exception();
      }
    }
    const GraphId entry_points[] = {entry_point_};
#pragma omp for schedule(dynamic)
    for (idx_t query = 0; query < n; ++query) {
      if (!ready) {
        continue;
      }
      try {
        distance->SetQuery(x + static_cast<size_t>(query) * d);
        const std::vector<GraphSearchResult> results = searcher->Search(
            *distance, Span<const GraphId>(entry_points, 1),
            GraphSearchOptions{ef_search, check_relative_distance, selector},
            visited.get());
        const size_t result_count =
            std::min(results.size(), static_cast<size_t>(k));
        const size_t output_offset =
            static_cast<size_t>(query) * static_cast<size_t>(k);
        for (size_t result = 0; result < result_count; ++result) {
          distances[output_offset + result] =
              ExternalDistance(results[result].distance, metric_type);
          labels[output_offset + result] = results[result].id;
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(search_error_mutex);
        if (!search_error) {
          search_error = std::current_exception();
        }
      }
    }
  }
  if (search_error) {
    std::rethrow_exception(search_error);
  }
}

void IndexNSW::Reset() {
  code_store_.Reset();
  graph_.Resize(0);
  entry_point_ = kInvalidGraphId;
  n_total = 0;
  build_stats_.Reset();
}

void IndexNSW::Reconstruct(idx_t key, float* recons) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      key >= 0 && key < n_total,
      "IndexNSW::Reconstruct: key is outside [0, n_total)");
  HYPERVEC_THROW_IF_NOT_MSG(recons != nullptr,
                            "IndexNSW::Reconstruct: output must not be null");
  quantizer_->Decode(1, code_store_.Code(key), recons);
}

DistanceComputer* IndexNSW::GetDistanceComputer() const {
  return quantizer_->CreateDistanceComputer(code_store_.View()).release();
}

void IndexNSW::RestoreState(InMemoryCodeStore code_store,
                            MutableBoundedGraph graph, GraphId entry_point) {
  const idx_t restored_total = code_store.Size();
  HYPERVEC_THROW_IF_NOT_MSG(
      code_store.CodeSize() == quantizer_->CodeSize(),
      "IndexNSW::RestoreState: code size does not match the quantizer");
  HYPERVEC_THROW_IF_NOT_MSG(
      graph.MaxDegree() == options_.max_degree,
      "IndexNSW::RestoreState: graph max degree does not match the options");
  HYPERVEC_THROW_IF_NOT_MSG(
      graph.NodeCount() == static_cast<size_t>(restored_total),
      "IndexNSW::RestoreState: graph and code counts do not match");
  HYPERVEC_THROW_IF_NOT_MSG(
      (restored_total == 0 && entry_point == kInvalidGraphId) ||
          (restored_total > 0 && entry_point >= 0 &&
           entry_point < restored_total),
      "IndexNSW::RestoreState: entry point is inconsistent with the index");
  const GraphValidationReport report = ValidateGraph(graph, entry_point);
  HYPERVEC_THROW_IF_NOT_MSG(
      report.IsStructurallyValid(),
      "IndexNSW::RestoreState: graph structure is invalid");

  code_store_ = std::move(code_store);
  graph_ = std::move(graph);
  entry_point_ = entry_point;
  build_stats_.Reset();
  n_total = restored_total;
  ValidateAlignedState();
}

void IndexNSW::ValidateAlignedState() const {
  HYPERVEC_THROW_IF_NOT_MSG(
      n_total >= 0 && code_store_.Size() == n_total &&
          graph_.NodeCount() == static_cast<size_t>(n_total),
      "IndexNSW: code store, graph, and index counts are inconsistent");
  HYPERVEC_THROW_IF_NOT_MSG(
      (n_total == 0 && entry_point_ == kInvalidGraphId) ||
          (n_total > 0 && entry_point_ >= 0 && entry_point_ < n_total),
      "IndexNSW: entry point is inconsistent with the index size");
}

IndexNSWFlat::IndexNSWFlat(idx_t dimension, MetricType metric,
                           NSWIndexOptions options, float metric_arg)
    : IndexNSW(MakeFlat(dimension, metric, metric_arg), options, metric_arg) {}

}  // namespace hypervec
