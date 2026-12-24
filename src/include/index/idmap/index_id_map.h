/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#pragma once

#include <utils/selector/id_selector.h>
#include <index/index.h>

#include <unordered_map>
#include <vector>

namespace hypervec {

/** Index that translates Search results to ids */
struct IndexIDMap : Index {
  /// translates the IDs to internal ids
  std::unordered_map<idx_t, idx_t> id_map;

  /// Inverse map, from internal ids to ids
  std::vector<idx_t> rev_map;

  /// if the id Translator should be built
  bool maintain_rev_map = true;

  /// whether index is deleted by the destructor (matches factory ownership)
  bool own_fields = false;

  explicit IndexIDMap(Index* index);
  ~IndexIDMap() override;

  idx_t to_internal(idx_t id) const;

  idx_t from_internal(idx_t id) const;

  void Train(idx_t n, const float* x) override;

  void Train(idx_t n, const float* x, idx_t n_train_q,
             const float* xq_train) override;

  void Build(idx_t n, const float* x) override;

  void Build(idx_t n, const float* x, idx_t n_train_q,
             const float* xq_train) override;

  void Add(idx_t n, const float* x) override;

  void Search(idx_t n, const float* x, idx_t k, float* distances, idx_t* labels,
              const SearchParameters* params = nullptr) const override;

  void RangeSearch(idx_t n, const float* x, float radius,
                    RangeSearchResult* result,
                    const SearchParameters* params = nullptr) const override;

  void Reset() override;

  void Reconstruct(idx_t key, float* recons) const override;

  void check_consistency() const;

  void MergeFrom(Index& otherIndex, idx_t add_id);

  void construct_rev_map();

  size_t RemoveIds(const IDSelector& sel);

  template <class T>
  T* get_index() {
    return dynamic_cast<T*>(index);
  }

  /// Pointer to the underlying index
  Index* index;

  /// IndexIDMap is not serializable (matches pre-refactor WriteIndex, which
  /// had no IndexIDMap branch and fell through to "unsupported index type").
  uint32_t fourcc() const override;
  void write_body(IOWriter* f) const override;
};

}  // namespace hypervec
