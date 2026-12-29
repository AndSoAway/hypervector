/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the"License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <index/refine/index_rerank.h>
#include <index/refine/rerank_kernels.h>
#include <utils/distances/distances.h>
#include <utils/log/assert.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cinttypes>
#include <limits>
#include <utility>
#include <vector>

namespace hypervec {
namespace {

struct HeapEntry {
  float score;
  idx_t id;
};

/// Max-heap ordering for the L2 path: the heap root is the *worst* entry
/// kept so far (largest distance; ties resolve to the largest id, matching
/// the historical "smaller id wins on equal score" ranking).
inline bool L2Worse(const HeapEntry& a, const HeapEntry& b) {
  return a.score > b.score || (a.score == b.score && a.id > b.id);
}

inline bool L2WorseThanRoot(const HeapEntry* heap, size_t size,
                            const HeapEntry& entry) {
  return size == 0 || L2Worse(entry, heap[0]);
}

inline void SiftDownL2(HeapEntry* heap, size_t size, size_t pos) {
  while (true) {
    const size_t left = 2 * pos + 1;
    const size_t right = left + 1;
    size_t worst = pos;
    if (left < size && L2Worse(heap[left], heap[worst])) {
      worst = left;
    }
    if (right < size && L2Worse(heap[right], heap[worst])) {
      worst = right;
    }
    if (worst == pos) {
      return;
    }
    std::swap(heap[pos], heap[worst]);
    pos = worst;
  }
}

inline void SiftUpL2(HeapEntry* heap, size_t pos) {
  while (pos > 0) {
    const size_t parent = (pos - 1) / 2;
    if (!L2Worse(heap[pos], heap[parent])) {
      return;
    }
    std::swap(heap[pos], heap[parent]);
    pos = parent;
  }
}

/// Rerank one query row over `candidate_count` deduplicated candidates (L2
/// path with partial-distance pruning). Candidates arrive sorted by the
/// approximate distance, so the heap bound tightens early and late rows
/// mostly hit the first partial block before dropping out.
void RerankRowL2(const float* query, const idx_t* candidate_ids,
                 size_t candidate_count, const float* exact_vectors,
                 idx_t n_total, size_t d, size_t k, float* distances,
                 idx_t* labels, std::vector<HeapEntry>* heap,
                 std::vector<idx_t>* seen,
                 rerank_kernels::PartialL2sqrBoundedFn fn) {
  heap->clear();
  seen->clear();
  constexpr float infinite = (std::numeric_limits<float>::max)();
  for (size_t position = 0; position < candidate_count; ++position) {
    const idx_t id = candidate_ids[position];
    if (id < 0) {
      continue;
    }
    HYPERVEC_THROW_IF_NOT_MSG(id < n_total,
                              "IndexRerank: candidate ID exceeds base rows");
    bool duplicate = false;
    for (const idx_t seen_id : *seen) {
      if (seen_id == id) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) {
      continue;
    }
    seen->push_back(id);

    const float* base = exact_vectors + static_cast<size_t>(id) * d;
    const float bound = (heap->size() < k) ? infinite : (*heap)[0].score;
    HeapEntry entry{fn(query, base, d, bound), id};
    if (heap->size() < k) {
      heap->push_back(entry);
      SiftUpL2(heap->data(), heap->size() - 1);
    } else if (L2WorseThanRoot(heap->data(), heap->size(), entry)) {
      continue;  // pruned: partial sum already beyond the k-th best
    } else {
      (*heap)[0] = entry;
      SiftDownL2(heap->data(), heap->size(), 0);
    }
  }
  std::sort(heap->begin(), heap->end(),
            [](const HeapEntry& lhs, const HeapEntry& rhs) {
              return lhs.score == rhs.score ? lhs.id < rhs.id
                                            : lhs.score < rhs.score;
            });
  constexpr float padding = (std::numeric_limits<float>::infinity)();
  for (size_t position = 0; position < k; ++position) {
    if (position < heap->size()) {
      distances[position] = (*heap)[position].score;
      labels[position] = (*heap)[position].id;
    } else {
      distances[position] = padding;
      labels[position] = static_cast<idx_t>(-1);
    }
  }
}

/// Rerank one query row over the candidate list (inner-product path, no
/// early exit: signed per-dimension contributions admit no sound bound).
void RerankRowInnerProduct(const float* query, const idx_t* candidate_ids,
                           size_t candidate_count, const float* exact_vectors,
                           idx_t n_total, size_t d, size_t k, float* distances,
                           idx_t* labels,
                           std::vector<std::pair<float, idx_t>>* scores,
                           std::vector<idx_t>* seen) {
  scores->clear();
  seen->clear();
  for (size_t position = 0; position < candidate_count; ++position) {
    const idx_t id = candidate_ids[position];
    if (id < 0) {
      continue;
    }
    HYPERVEC_THROW_IF_NOT_MSG(id < n_total,
                              "IndexRerank: candidate ID exceeds base rows");
    bool duplicate = false;
    for (const idx_t seen_id : *seen) {
      if (seen_id == id) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) {
      continue;
    }
    seen->push_back(id);
    const float* base = exact_vectors + static_cast<size_t>(id) * d;
    scores->emplace_back(fvec_inner_product(query, base, d), id);
  }
  const auto closer = [](const std::pair<float, idx_t>& lhs,
                         const std::pair<float, idx_t>& rhs) {
    return lhs.first == rhs.first ? lhs.second < rhs.second
                                  : (lhs.first > rhs.first);
  };
  const size_t output_count = std::min(scores->size(), k);
  if (scores->size() > output_count) {
    std::nth_element(
        scores->begin(),
        scores->begin() + static_cast<std::ptrdiff_t>(output_count),
        scores->end(), closer);
  }
  std::sort(scores->begin(),
            scores->begin() + static_cast<std::ptrdiff_t>(output_count),
            closer);
  constexpr float padding = -(std::numeric_limits<float>::infinity)();
  for (size_t position = 0; position < k; ++position) {
    if (position < output_count) {
      distances[position] = (*scores)[position].first;
      labels[position] = (*scores)[position].second;
    } else {
      distances[position] = padding;
      labels[position] = static_cast<idx_t>(-1);
    }
  }
}

}  // namespace

IndexRerank::IndexRerank(const Index& candidates, const float* exact_vectors,
                         idx_t exact_count, idx_t candidate_count)
    : Index(candidates.d, candidates.metric_type),
      candidates_(candidates),
      exact_vectors_(exact_vectors),
      candidate_count_(candidate_count) {
  HYPERVEC_THROW_IF_NOT_MSG(
      candidates.metric_type == kMetricL2 ||
          candidates.metric_type == kMetricInnerProduct,
      "IndexRerank: only L2 and inner product are supported");
  HYPERVEC_THROW_IF_NOT_MSG(
      candidates.d > 0 && exact_vectors != nullptr &&
          exact_count == candidates.n_total && candidate_count > 0,
      "IndexRerank: invalid exact base or candidate count");
  n_total = exact_count;
  is_trained = candidates.is_trained;
  metric_arg = candidates.metric_arg;
}

void IndexRerank::Search(idx_t n, const float* x, idx_t k, float* distances,
                         idx_t* labels, const SearchParameters* params) const {
  HYPERVEC_THROW_IF_NOT_FMT(n >= 0 && k > 0 && k <= candidate_count_,
                            "IndexRerank: require n >= 0 and 0 < k <= %" PRId64,
                            static_cast<int64_t>(candidate_count_));
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || (x != nullptr && distances != nullptr && labels != nullptr),
      "IndexRerank: null search input or output");
  if (n == 0) {
    return;
  }
  HYPERVEC_THROW_IF_NOT_MSG(
      static_cast<size_t>(n) <= (std::numeric_limits<size_t>::max)() /
                                    static_cast<size_t>(candidate_count_),
      "IndexRerank: candidate buffer exceeds addressable memory");
  const size_t count = static_cast<size_t>(n) * candidate_count_;
  // Reused across query rows so the hot path allocates once per batch.
  std::vector<float> candidate_distances(count);
  std::vector<idx_t> candidate_ids(count);

  candidates_.Search(n, x, candidate_count_, candidate_distances.data(),
                     candidate_ids.data(), params);

  if (metric_type == kMetricL2) {
    const rerank_kernels::PartialL2sqrBoundedFn fn =
        rerank_kernels::ResolvePartialL2sqrBounded();
    // Per-row refine is embarrassingly parallel; a serial row loop makes the
    // single-core refine pass dominate the whole multi-thread batch.
#pragma omp parallel
    {
      std::vector<HeapEntry> heap;
      heap.reserve(std::min(static_cast<size_t>(k),
                            static_cast<size_t>(candidate_count_)));
      std::vector<idx_t> seen;
      seen.reserve(static_cast<size_t>(candidate_count_));
#pragma omp for schedule(dynamic, 4)
      for (idx_t row = 0; row < n; ++row) {
        RerankRowL2(
            x + static_cast<size_t>(row) * d,
            candidate_ids.data() + static_cast<size_t>(row) * candidate_count_,
            static_cast<size_t>(candidate_count_), exact_vectors_, n_total,
            static_cast<size_t>(d), static_cast<size_t>(k),
            distances + static_cast<size_t>(row) * k,
            labels + static_cast<size_t>(row) * k, &heap, &seen, fn);
      }
    }
  } else {
#pragma omp parallel
    {
      std::vector<std::pair<float, idx_t>> scores;
      scores.reserve(static_cast<size_t>(candidate_count_));
      std::vector<idx_t> seen;
      seen.reserve(static_cast<size_t>(candidate_count_));
#pragma omp for schedule(dynamic, 4)
      for (idx_t row = 0; row < n; ++row) {
        RerankRowInnerProduct(
            x + static_cast<size_t>(row) * d,
            candidate_ids.data() + static_cast<size_t>(row) * candidate_count_,
            static_cast<size_t>(candidate_count_), exact_vectors_, n_total,
            static_cast<size_t>(d), static_cast<size_t>(k),
            distances + static_cast<size_t>(row) * k,
            labels + static_cast<size_t>(row) * k, &scores, &seen);
      }
    }
  }
}

void IndexRerank::Add(idx_t, const float*) {
  HYPERVEC_THROW_MSG("IndexRerank: read-only view");
}

void IndexRerank::Reset() { HYPERVEC_THROW_MSG("IndexRerank: read-only view"); }

uint32_t IndexRerank::fourcc() const {
  HYPERVEC_THROW_MSG("IndexRerank: read-only view is not serializable");
}

void IndexRerank::write_body(IOWriter* /*f*/) const {
  HYPERVEC_THROW_MSG("IndexRerank: read-only view is not serializable");
}

}  // namespace hypervec
