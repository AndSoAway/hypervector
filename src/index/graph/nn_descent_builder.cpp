/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * ("the License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <index/graph/neighbor_pruner.h>
#include <index/graph/nn_descent_builder.h>
#include <index/graph/visited_table.h>
#include <omp.h>
#include <utils/log/assert.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <utility>
#include <vector>

namespace hypervec {
namespace {

struct TrackedNeighbor {
  GraphId id;
  float distance;
  bool old = false;
};

using NeighborList = std::vector<TrackedNeighbor>;
using SampleList = std::vector<NeighborCandidate>;

template <typename Neighbor>
bool CandidateOrder(const Neighbor& lhs, const Neighbor& rhs) noexcept {
  if (lhs.distance != rhs.distance) {
    return lhs.distance < rhs.distance;
  }
  return lhs.id < rhs.id;
}

void ValidateDistance(float distance) {
  HYPERVEC_THROW_IF_NOT_MSG(
      !std::isnan(distance),
      "NNDescentBuilder: distance computation returned NaN");
}

std::vector<GraphId> NeighborIds(const NeighborList& neighbors) {
  std::vector<GraphId> ids;
  ids.reserve(neighbors.size());
  for (const TrackedNeighbor& neighbor : neighbors) {
    ids.push_back(neighbor.id);
  }
  return ids;
}

void CompactSamples(SampleList* samples, size_t limit, NNDescentStats* stats) {
  std::sort(samples->begin(), samples->end(),
            CandidateOrder<NeighborCandidate>);
  samples->erase(std::unique(samples->begin(), samples->end(),
                             [](const auto& lhs, const auto& rhs) {
                               return lhs.id == rhs.id;
                             }),
                 samples->end());
  stats->peak_sampled_neighbors =
      std::max(stats->peak_sampled_neighbors, samples->size());
  if (samples->size() > limit) {
    stats->sampled_neighbors_trimmed += samples->size() - limit;
    samples->resize(limit);
  }
}

size_t SampleBounded(std::mt19937_64* random, size_t bound) {
  const uint64_t unsigned_bound = static_cast<uint64_t>(bound);
  const uint64_t rejection_threshold =
      (uint64_t{0} - unsigned_bound) % unsigned_bound;
  uint64_t sample = 0;
  do {
    sample = (*random)();
  } while (sample < rejection_threshold);
  return static_cast<size_t>(sample % unsigned_bound);
}

void SampleInitialCandidates(GraphId* initial, size_t node, size_t degree,
                             size_t node_count, std::mt19937_64* random,
                             VisitedTable* sampled) {
  size_t count = 0;
  sampled->set(node);
  if (degree == node_count - 1) {
    for (size_t candidate = 0; candidate < node_count; ++candidate) {
      if (candidate != node) {
        initial[count++] = static_cast<GraphId>(candidate);
      }
    }
  } else {
    while (count < degree) {
      const size_t candidate = SampleBounded(random, node_count);
      if (sampled->set(candidate)) {
        initial[count++] = static_cast<GraphId>(candidate);
      }
    }
  }
  sampled->advance();
}

// vsag ODescent-style per-iteration compaction: the join phase appends
// gated candidates without sorted maintenance, and this pass restores
// sorted, duplicate-free, bounded neighbor lists. It returns how many
// appended entries introduce neighbor ids that were absent before the
// iteration (the convergence progress metric) and refreshes the stale
// worst-distance bound that gates the next iteration's joins.
size_t CompactNeighborhood(NeighborList* neighbors, size_t boundary,
                          size_t degree, float* worst) {
  boundary = std::min(boundary, neighbors->size());
  if (boundary == neighbors->size()) {
    return 0;
  }
  size_t added = 0;
  for (size_t index = boundary; index < neighbors->size(); ++index) {
    const GraphId id = (*neighbors)[index].id;
    bool known = false;
    for (size_t prior = 0; prior < boundary; ++prior) {
      if ((*neighbors)[prior].id == id) {
        known = true;
        break;
      }
    }
    if (known) {
      continue;
    }
    bool repeated = false;
    for (size_t prior = boundary; prior < index; ++prior) {
      if ((*neighbors)[prior].id == id) {
        repeated = true;
        break;
      }
    }
    if (!repeated) {
      ++added;
    }
  }
  std::sort(neighbors->begin(), neighbors->end(),
            CandidateOrder<TrackedNeighbor>);
  neighbors->erase(std::unique(neighbors->begin(), neighbors->end(),
                               [](const TrackedNeighbor& lhs,
                                  const TrackedNeighbor& rhs) {
                                 return lhs.id == rhs.id;
                               }),
                   neighbors->end());
  if (neighbors->size() > degree) {
    neighbors->resize(degree);
  }
  *worst = neighbors->size() == degree
               ? neighbors->back().distance
               : (std::numeric_limits<float>::infinity)();
  return added;
}

// Each destination has an independent lock; never hold two locks at once.
// The graph may vary with scheduling, while the sequential path stays
// stable. Pairs are gated by the stale worst-distance bound (vsag ODescent
// practice): converged iterations append nowhere and therefore skip
// locking and insertion entirely.
bool RefineConcurrent(const std::vector<SampleList>& recent,
                      const std::vector<SampleList>& previous,
                      std::vector<NeighborList>* neighborhoods,
                      const std::vector<float>& worst,
                      size_t requested_threads,
                      const NNDescentBuilder::DistanceFactory& factory,
                      std::vector<std::mutex>* node_locks,
                      NNDescentStats* stats) {
  const size_t worker_count = std::min(requested_threads, recent.size());
  if (worker_count < 2) {
    return false;
  }
  HYPERVEC_THROW_IF_NOT_MSG(
      static_cast<bool>(factory),
      "NNDescentBuilder: parallel build requires a distance factory");
  std::vector<std::unique_ptr<DistanceComputer>> distances;
  distances.reserve(worker_count);
  for (size_t worker = 0; worker < worker_count; ++worker) {
    distances.push_back(factory());
    HYPERVEC_THROW_IF_NOT_MSG(
        distances.back() != nullptr,
        "NNDescentBuilder: distance factory returned null");
  }

  std::vector<size_t> worker_counts(worker_count, 0);
  std::exception_ptr error;
  std::mutex error_mutex;
  std::atomic<bool> failed{false};
#pragma omp parallel num_threads(static_cast<int>(worker_count))
  {
    const size_t worker = static_cast<size_t>(omp_get_thread_num());
    DistanceComputer& distance = *distances[worker];
    const auto join = [&](GraphId first, GraphId second) {
      if (first == second) {
        return;
      }
      const float value = distance.symmetric_dis(first, second);
      ValidateDistance(value);
      ++worker_counts[worker];
      if (value < worst[static_cast<size_t>(first)]) {
        std::lock_guard<std::mutex> lock(
            (*node_locks)[static_cast<size_t>(first)]);
        (*neighborhoods)[static_cast<size_t>(first)].push_back(
            {second, value, false});
      }
      if (value < worst[static_cast<size_t>(second)]) {
        std::lock_guard<std::mutex> lock(
            (*node_locks)[static_cast<size_t>(second)]);
        (*neighborhoods)[static_cast<size_t>(second)].push_back(
            {first, value, false});
      }
    };
#pragma omp for schedule(dynamic, 64)
    for (std::ptrdiff_t pivot = 0;
         pivot < static_cast<std::ptrdiff_t>(recent.size()); ++pivot) {
      if (failed.load()) {
        continue;
      }
      try {
        const SampleList& sampled_new = recent[static_cast<size_t>(pivot)];
        const SampleList& sampled_old = previous[static_cast<size_t>(pivot)];
        for (size_t lhs = 0; lhs < sampled_new.size(); ++lhs) {
          const GraphId first = sampled_new[lhs].id;
          for (size_t rhs = 0; rhs < lhs; ++rhs) {
            join(first, sampled_new[rhs].id);
          }
          for (const NeighborCandidate& old : sampled_old) {
            join(first, old.id);
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> guard(error_mutex);
        if (error == nullptr) {
          error = std::current_exception();
        }
        failed.store(true);
      }
    }
  }
  if (error != nullptr) {
    std::rethrow_exception(error);
  }
  for (size_t count : worker_counts) {
    stats->refinement_distance_computations += count;
  }
  return true;
}

}  // namespace

void NNDescentStats::Reset() noexcept { *this = {}; }

void NNDescentStats::Combine(const NNDescentStats& other) noexcept {
  iterations += other.iterations;
  initial_distance_computations += other.initial_distance_computations;
  refinement_distance_computations += other.refinement_distance_computations;
  neighbor_updates += other.neighbor_updates;
  sampled_old_neighbors += other.sampled_old_neighbors;
  sampled_new_neighbors += other.sampled_new_neighbors;
  sampled_neighbors_trimmed += other.sampled_neighbors_trimmed;
  peak_sampled_neighbors =
      std::max(peak_sampled_neighbors, other.peak_sampled_neighbors);
  converged = converged || other.converged;
}

NNDescentBuilder::NNDescentBuilder(NNDescentOptions options)
    : options_(options) {
  HYPERVEC_THROW_IF_NOT_MSG(options_.max_degree > 0,
                            "NNDescentBuilder: max_degree must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      options_.max_iterations > 0,
      "NNDescentBuilder: max_iterations must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(options_.convergence_threshold) &&
          options_.convergence_threshold >= 0.0 &&
          options_.convergence_threshold <= 1.0,
      "NNDescentBuilder: convergence_threshold must be in [0, 1]");
  HYPERVEC_THROW_IF_NOT_MSG(std::isfinite(options_.sample_rate) &&
                                options_.sample_rate > 0.0 &&
                                options_.sample_rate <= 1.0,
                            "NNDescentBuilder: sample_rate must be in (0, 1]");
  HYPERVEC_THROW_IF_NOT_MSG(
      options_.build_threads > 0 &&
          options_.build_threads <=
              static_cast<size_t>(std::numeric_limits<int>::max()),
      "NNDescentBuilder: build_threads must be in [1, INT_MAX]");
}

MutableBoundedGraph NNDescentBuilder::Build(DistanceComputer& distance,
                                            size_t node_count,
                                            NNDescentStats* stats) const {
  return Build(distance, node_count, stats, {});
}

MutableBoundedGraph NNDescentBuilder::Build(
    DistanceComputer& distance, size_t node_count, NNDescentStats* stats,
    const DistanceFactory& distance_factory) const {
  constexpr size_t kGraphCapacity =
      static_cast<size_t>((std::numeric_limits<GraphId>::max)()) + 1;
  HYPERVEC_THROW_IF_NOT_MSG(
      node_count <= kGraphCapacity,
      "NNDescentBuilder: node count exceeds GraphId capacity");

  MutableBoundedGraph graph(node_count, options_.max_degree);
  NNDescentStats local_stats;
  if (node_count <= 1) {
    local_stats.converged = true;
    if (stats != nullptr) {
      stats->Combine(local_stats);
    }
    return graph;
  }

  const size_t degree = std::min(options_.max_degree, node_count - 1);
  std::vector<NeighborList> neighborhoods(node_count);
  std::vector<float> worst(
      node_count, (std::numeric_limits<float>::infinity)());
  std::mt19937_64 random(options_.random_seed);
  VisitedTable sampled(node_count, false);

  const auto refresh_worst = [&worst, degree](size_t node,
                                              const NeighborList& neighbors) {
    worst[node] = neighbors.size() == degree
                      ? neighbors.back().distance
                      : (std::numeric_limits<float>::infinity)();
  };

  const size_t workers = std::min(options_.build_threads, node_count);
  if (workers == 1) {
    std::vector<GraphId> initial(degree);
    for (size_t node = 0; node < node_count; ++node) {
      SampleInitialCandidates(initial.data(), node, degree, node_count,
                              &random, &sampled);
      NeighborList& neighbors = neighborhoods[node];
      neighbors.reserve(degree);
      for (GraphId candidate : initial) {
        const float candidate_distance =
            distance.symmetric_dis(static_cast<GraphId>(node), candidate);
        ValidateDistance(candidate_distance);
        neighbors.push_back({candidate, candidate_distance, false});
        ++local_stats.initial_distance_computations;
      }
      std::sort(neighbors.begin(), neighbors.end(),
                CandidateOrder<TrackedNeighbor>);
      refresh_worst(node, neighbors);
    }
  } else {
    HYPERVEC_THROW_IF_NOT_MSG(
        static_cast<bool>(distance_factory),
        "NNDescentBuilder: parallel build requires a distance factory");
    std::vector<std::unique_ptr<DistanceComputer>> distances;
    distances.reserve(workers);
    for (size_t worker = 0; worker < workers; ++worker) {
      distances.push_back(distance_factory());
      HYPERVEC_THROW_IF_NOT_MSG(
          distances.back() != nullptr,
          "NNDescentBuilder: distance factory returned null");
    }
    constexpr size_t kInitialBlockBytes = 1024U * 1024U;
    const size_t block_size = std::min(
        node_count,
        std::max(size_t{1}, kInitialBlockBytes / sizeof(GraphId) / degree));
    std::vector<GraphId> initial(block_size * degree);
    for (size_t first = 0; first < node_count; first += block_size) {
      const auto count =
          static_cast<std::ptrdiff_t>(std::min(block_size, node_count - first));
      for (std::ptrdiff_t offset = 0; offset < count; ++offset) {
        SampleInitialCandidates(initial.data() + offset * degree,
                                first + static_cast<size_t>(offset), degree,
                                node_count, &random, &sampled);
      }
      std::exception_ptr error;
      std::mutex error_mutex;
#pragma omp parallel for num_threads(static_cast<int>(workers)) schedule(static)
      for (std::ptrdiff_t offset = 0; offset < count; ++offset) {
        try {
          const GraphId node = static_cast<GraphId>(first + offset);
          DistanceComputer& worker_distance =
              *distances[static_cast<size_t>(omp_get_thread_num())];
          NeighborList& neighbors = neighborhoods[static_cast<size_t>(node)];
          neighbors.reserve(degree);
          for (size_t candidate = 0; candidate < degree; ++candidate) {
            const float value = worker_distance.symmetric_dis(
                node,
                initial[static_cast<size_t>(offset) * degree + candidate]);
            ValidateDistance(value);
            neighbors.push_back(
                {initial[static_cast<size_t>(offset) * degree + candidate],
                 value, false});
          }
          std::sort(neighbors.begin(), neighbors.end(),
                    CandidateOrder<TrackedNeighbor>);
          refresh_worst(static_cast<size_t>(node), neighbors);
        } catch (...) {
          std::lock_guard<std::mutex> guard(error_mutex);
          if (error == nullptr) {
            error = std::current_exception();
          }
        }
      }
      if (error != nullptr) {
        std::rethrow_exception(error);
      }
    }
    local_stats.initial_distance_computations =
        mul_no_overflow(node_count, degree, "NNDescentBuilder initial pairs");
  }

  const size_t edge_slots =
      mul_no_overflow(node_count, degree, "NNDescentBuilder edge slots");
  const size_t sample_limit =
      mul_no_overflow(degree, size_t{2}, "NNDescentBuilder sample limit");
  std::vector<std::mutex> node_locks(workers > 1 ? node_count : 0);
  std::vector<SampleList> old_samples(node_count);
  std::vector<SampleList> new_samples(node_count);
  std::vector<size_t> boundaries(node_count);
  std::mt19937_64 sampling_random(options_.random_seed ^ 0xD1B54A32D192ED03ULL);
  std::bernoulli_distribution sample_edge(options_.sample_rate);
  for (size_t iteration = 0; iteration < options_.max_iterations; ++iteration) {
    for (auto& entry : old_samples) {
      entry.clear();
    }
    for (auto& entry : new_samples) {
      entry.clear();
    }
    if (workers > 1) {
      std::vector<std::mt19937_64> randoms;
      randoms.reserve(workers);
      for (size_t worker = 0; worker < workers; ++worker) {
        randoms.emplace_back(sampling_random());
      }
      std::vector<NNDescentStats> worker_stats(workers);
      std::exception_ptr error;
      std::mutex error_mutex;
      std::atomic<bool> failed{false};
#pragma omp parallel for num_threads(static_cast<int>(workers)) schedule(static)
      for (std::ptrdiff_t node = 0;
           node < static_cast<std::ptrdiff_t>(node_count); ++node) {
        if (failed.load()) {
          continue;
        }
        const size_t worker = static_cast<size_t>(omp_get_thread_num());
        try {
          for (TrackedNeighbor& neighbor :
               neighborhoods[static_cast<size_t>(node)]) {
            if (!sample_edge(randoms[worker])) {
              continue;
            }
            auto& samples = neighbor.old ? old_samples : new_samples;
            const NeighborCandidate forward{neighbor.id, neighbor.distance};
            const NeighborCandidate reverse{static_cast<GraphId>(node),
                                            neighbor.distance};
            {
              std::lock_guard<std::mutex> lock(
                  node_locks[static_cast<size_t>(node)]);
              samples[static_cast<size_t>(node)].push_back(forward);
            }
            {
              std::lock_guard<std::mutex> lock(
                  node_locks[static_cast<size_t>(neighbor.id)]);
              samples[static_cast<size_t>(neighbor.id)].push_back(reverse);
            }
            if (neighbor.old) {
              worker_stats[worker].sampled_old_neighbors += 2;
            } else {
              worker_stats[worker].sampled_new_neighbors += 2;
              neighbor.old = true;
            }
          }
        } catch (...) {
          std::lock_guard<std::mutex> guard(error_mutex);
          if (error == nullptr) {
            error = std::current_exception();
          }
          failed.store(true);
        }
      }
      if (error != nullptr) {
        std::rethrow_exception(error);
      }
      for (const auto& worker : worker_stats) {
        local_stats.Combine(worker);
      }
    } else {
      for (size_t node = 0; node < node_count; ++node) {
        for (TrackedNeighbor& neighbor : neighborhoods[node]) {
          if (!sample_edge(sampling_random)) {
            continue;
          }
          auto& samples = neighbor.old ? old_samples : new_samples;
          samples[node].push_back({neighbor.id, neighbor.distance});
          samples[static_cast<size_t>(neighbor.id)].push_back(
              {static_cast<GraphId>(node), neighbor.distance});
          if (neighbor.old) {
            local_stats.sampled_old_neighbors += 2;
          } else {
            local_stats.sampled_new_neighbors += 2;
            neighbor.old = true;
          }
        }
      }
    }

    if (workers > 1) {
      std::vector<NNDescentStats> worker_stats(workers);
#pragma omp parallel for num_threads(static_cast<int>(workers)) schedule(static)
      for (std::ptrdiff_t node = 0;
           node < static_cast<std::ptrdiff_t>(node_count); ++node) {
        NNDescentStats& worker_stats_entry =
            worker_stats[static_cast<size_t>(omp_get_thread_num())];
        CompactSamples(&old_samples[static_cast<size_t>(node)], sample_limit,
                       &worker_stats_entry);
        CompactSamples(&new_samples[static_cast<size_t>(node)], sample_limit,
                       &worker_stats_entry);
      }
      for (const auto& worker : worker_stats) {
        local_stats.Combine(worker);
      }
    } else {
      for (size_t node = 0; node < node_count; ++node) {
        CompactSamples(&old_samples[node], sample_limit, &local_stats);
        CompactSamples(&new_samples[node], sample_limit, &local_stats);
      }
    }

    // Snapshot list lengths so the compaction pass can count which
    // appended entries introduce unseen neighbors.
    for (size_t node = 0; node < node_count; ++node) {
      boundaries[node] = neighborhoods[node].size();
    }

    const bool parallel =
        options_.build_threads > 1 &&
        RefineConcurrent(new_samples, old_samples, &neighborhoods, worst,
                         options_.build_threads, distance_factory,
                         &node_locks, &local_stats);
    if (!parallel) {
      for (size_t pivot = 0; pivot < node_count; ++pivot) {
        const SampleList& sampled_new = new_samples[pivot];
        const SampleList& sampled_old = old_samples[pivot];
        for (size_t lhs = 0; lhs < sampled_new.size(); ++lhs) {
          const GraphId first = sampled_new[lhs].id;
          for (size_t rhs = 0; rhs < lhs; ++rhs) {
            const GraphId second = sampled_new[rhs].id;
            if (first == second) {
              continue;
            }
            const float value = distance.symmetric_dis(first, second);
            ValidateDistance(value);
            ++local_stats.refinement_distance_computations;
            if (value <
                worst[static_cast<size_t>(first)]) {
              neighborhoods[static_cast<size_t>(first)].push_back(
                  {second, value, false});
            }
            if (value < worst[static_cast<size_t>(second)]) {
              neighborhoods[static_cast<size_t>(second)].push_back(
                  {first, value, false});
            }
          }
          for (const NeighborCandidate& old : sampled_old) {
            const GraphId second = old.id;
            if (first == second) {
              continue;
            }
            const float value = distance.symmetric_dis(first, second);
            ValidateDistance(value);
            ++local_stats.refinement_distance_computations;
            if (value < worst[static_cast<size_t>(first)]) {
              neighborhoods[static_cast<size_t>(first)].push_back(
                  {second, value, false});
            }
            if (value < worst[static_cast<size_t>(second)]) {
              neighborhoods[static_cast<size_t>(second)].push_back(
                  {first, value, false});
            }
          }
        }
      }
    }

    size_t iteration_updates = 0;
#pragma omp parallel for reduction(+ : iteration_updates) \
    num_threads(static_cast<int>(workers > 1 ? workers : size_t{1})) \
    schedule(static)
    for (std::ptrdiff_t node = 0;
         node < static_cast<std::ptrdiff_t>(node_count); ++node) {
      iteration_updates += CompactNeighborhood(
          &neighborhoods[static_cast<size_t>(node)],
          boundaries[static_cast<size_t>(node)], degree,
          &worst[static_cast<size_t>(node)]);
    }

    ++local_stats.iterations;
    local_stats.neighbor_updates += iteration_updates;
    if (static_cast<double>(iteration_updates) <=
        options_.convergence_threshold * static_cast<double>(edge_slots)) {
      local_stats.converged = true;
      break;
    }
  }

  for (size_t node = 0; node < node_count; ++node) {
    const std::vector<GraphId> ids = NeighborIds(neighborhoods[node]);
    graph.SetNeighbors(static_cast<GraphId>(node), ids);
  }
  if (stats != nullptr) {
    stats->Combine(local_stats);
  }
  return graph;
}

}  // namespace hypervec
