/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <utils/log/assert.h>
#include <index/idmap/index_id_map.h>
#include <utils/common/range_search_result.h>
#include <utils/structures/heap.h>

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace hypervec {

/*****************************************************
 * IndexIDMap implementation
 *******************************************************/

IndexIDMap::IndexIDMap(Index* index) : Index(index->d, index->metric_type) {
  this->index = index;
  this->n_total = index->n_total;
  this->is_trained = index->is_trained;
  this->verbose = index->verbose;
}

IndexIDMap::~IndexIDMap() {
  if (own_fields) {
    delete index;
    index = nullptr;
  }
}

idx_t IndexIDMap::to_internal(idx_t id) const {
  auto it = id_map.find(id);
  if (it == id_map.end()) {
    return -1;
  }
  return it->second;
}

idx_t IndexIDMap::from_internal(idx_t id) const {
  if (id < 0 || id >= (idx_t)rev_map.size()) {
    return -1;
  }
  return rev_map[id];
}

void IndexIDMap::Train(idx_t n, const float* x) {
  index->Train(n, x);
  is_trained = index->is_trained;
}

void IndexIDMap::Train(idx_t n, const float* x, idx_t n_train_q,
                       const float* xq_train) {
  index->Train(n, x, n_train_q, xq_train);
  is_trained = index->is_trained;
}

void IndexIDMap::Build(idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT_MSG(n > 0, "IndexIDMap::Build: n must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(x != nullptr,
                            "IndexIDMap::Build: x must not be null");
  HYPERVEC_THROW_IF_NOT_MSG(n_total == 0,
                            "IndexIDMap::Build: index must be empty");
  index->Build(n, x);
  HYPERVEC_THROW_IF_NOT_FMT(
      index->n_total == n,
      "IndexIDMap::Build: underlying index built an unexpected number of "
      "vectors (expected %" PRId64 ", got %" PRId64 ")",
      static_cast<int64_t>(n), static_cast<int64_t>(index->n_total));
  id_map.clear();
  rev_map.clear();
  id_map.reserve(static_cast<size_t>(n));
  rev_map.reserve(static_cast<size_t>(n));
  for (idx_t i = 0; i < n; ++i) {
    id_map.emplace(i, i);
    rev_map.push_back(i);
  }
  n_total = index->n_total;
  is_trained = index->is_trained;
}

void IndexIDMap::Build(idx_t n, const float* x, idx_t n_train_q,
                       const float* xq_train) {
  HYPERVEC_THROW_IF_NOT_MSG(n > 0, "IndexIDMap::Build: n must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(x != nullptr,
                            "IndexIDMap::Build: x must not be null");
  HYPERVEC_THROW_IF_NOT_MSG(n_total == 0,
                            "IndexIDMap::Build: index must be empty");
  index->Build(n, x, n_train_q, xq_train);
  HYPERVEC_THROW_IF_NOT_FMT(
      index->n_total == n,
      "IndexIDMap::Build: underlying index built an unexpected number of "
      "vectors (expected %" PRId64 ", got %" PRId64 ")",
      static_cast<int64_t>(n), static_cast<int64_t>(index->n_total));
  id_map.clear();
  rev_map.clear();
  id_map.reserve(static_cast<size_t>(n));
  rev_map.reserve(static_cast<size_t>(n));
  for (idx_t i = 0; i < n; ++i) {
    id_map.emplace(i, i);
    rev_map.push_back(i);
  }
  n_total = index->n_total;
  is_trained = index->is_trained;
}

void IndexIDMap::Add(idx_t n, const float* x) {
  // Store original IDs
  std::vector<idx_t> ids(n);
  for (idx_t i = 0; i < n; i++) {
    ids[i] = index->n_total + i;
    id_map[ids[i]] = index->n_total + i;
    if (maintain_rev_map) {
      rev_map.push_back(ids[i]);
    }
  }
  index->Add(n, x);
  this->n_total = index->n_total;
}

void IndexIDMap::Search(idx_t n, const float* x, idx_t k, float* distances,
                        idx_t* labels, const SearchParameters* params) const {
  index->Search(n, x, k, distances, labels, params);
  // Translate labels
  for (idx_t i = 0; i < n * k; i++) {
    if (labels[i] >= 0) {
      labels[i] = from_internal(labels[i]);
    }
  }
}

void IndexIDMap::RangeSearch(idx_t n, const float* x, float radius,
                              RangeSearchResult* result,
                              const SearchParameters* params) const {
  index->RangeSearch(n, x, radius, result, params);
}

void IndexIDMap::Reset() {
  id_map.clear();
  rev_map.clear();
  index->Reset();
  this->n_total = 0;
}

void IndexIDMap::Reconstruct(idx_t key, float* recons) const {
  idx_t internal_key = to_internal(key);
  if (internal_key < 0) {
    HYPERVEC_THROW_MSG("key not found");
  }
  index->Reconstruct(internal_key, recons);
}

void IndexIDMap::check_consistency() const {
  if (id_map.size() != rev_map.size()) {
    HYPERVEC_THROW_MSG("inconsistency between id_map and rev_map");
  }
  for (auto& p : id_map) {
    if (rev_map[p.second] != p.first) {
      HYPERVEC_THROW_MSG("inconsistency in id_map / rev_map");
    }
  }
}

void IndexIDMap::MergeFrom(Index& otherIndex, idx_t add_id) {
  HYPERVEC_THROW_MSG("not implemented");
}

void IndexIDMap::construct_rev_map() {
  rev_map.resize(id_map.size());
  for (auto& p : id_map) {
    rev_map[p.second] = p.first;
  }
}

size_t IndexIDMap::RemoveIds(const IDSelector& sel) {
  HYPERVEC_THROW_MSG("not implemented");
  return 0;
}

uint32_t IndexIDMap::fourcc() const {
  HYPERVEC_THROW_MSG("unsupported index type for writing: IndexIDMap");
  return 0;
}

void IndexIDMap::write_body(IOWriter* f) const {
  (void)f;
  HYPERVEC_THROW_MSG("unsupported index type for writing: IndexIDMap");
}

}  // namespace hypervec
