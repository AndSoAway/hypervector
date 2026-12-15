/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

// -*- c++ -*-

#ifndef INDEX_KDTREE_H
#define INDEX_KDTREE_H

#include <index/index.h>
#include <utils/structures/random.h>

#include <cstdint>
#include <vector>

namespace hypervec {

/** A node of the KD-tree, stored in a flat array so the whole tree
 * serializes as a single POD vector.
 *
 * Internal nodes split the point set on component `split_dim` at value
 * `split_val`: points with x[split_dim] <= split_val go to `left`, the rest
 * to `right`. Leaf nodes have `split_dim == -1` and cover the contiguous
 * range [begin, end) of the `point_ids` array.
 */
struct KDNode {
  int32_t split_dim;  ///< split axis, or -1 for a leaf
  float split_val;    ///< split threshold (internal nodes only)
  idx_t left;         ///< child node index, or -1 (internal nodes only)
  idx_t right;        ///< child node index, or -1 (internal nodes only)
  idx_t begin;        ///< first index into point_ids (leaf nodes only)
  idx_t end;          ///< one past last index into point_ids (leaf nodes only)
};

/** Approximate k-NN index backed by FLANN-style randomized KD-trees.
 *
 * Stores the full vectors (like IndexFlat) plus `num_trees` independently
 * randomized KD-trees over them. Each tree picks its split axis at random
 * among the few highest-spread dimensions, so the trees disagree on where
 * they are "blind"; a single best-bin-first search shares one priority queue
 * across all trees and always expands the globally closest unexplored branch.
 * This recovers useful recall in high dimension, where a single exact KD-tree
 * degrades to an exhaustive scan.
 *
 * The search is approximate: it stops after examining at most `max_checks`
 * leaf nodes (see KDTreeSearchParameters), trading recall for speed. Only the
 * L2 metric is supported. Returned distances are squared L2.
 */
/** Search parameters for IndexKDTree.
 *
 * max_checks is the budget of leaf nodes examined per query, summed across all
 * trees (FLANN's "checks"): larger = higher recall, slower. max_checks <= 0
 * selects a built-in default proportional to num_trees.
 */
struct KDTreeSearchParameters : SearchParameters {
  int max_checks = 0;
};

struct IndexKDTree : Index {
  /// max number of points stored in a leaf node
  int leaf_size;

  /// number of independently randomized trees
  int num_trees;

  /// full dataset, row-major, size n_total * d
  std::vector<float> xb;

  /// per-tree node arrays; trees[t][0] is tree t's root once built
  std::vector<std::vector<KDNode>> trees;

  /// per-tree permutation of [0, n_total) grouping points by leaf
  std::vector<std::vector<idx_t>> tree_point_ids;

  /// whether `trees`/`tree_point_ids` are consistent with `xb`
  bool tree_built;

  /// RNG for randomized split-axis selection (fixed seed for reproducibility)
  RandomGenerator rng;

  explicit IndexKDTree(idx_t d,  ///< dimensionality of the input vectors
                       MetricType metric = kMetricL2, int leaf_size = 16,
                       int num_trees = 4);

  /// default ctor for deserialization
  IndexKDTree();

  /// Append n vectors; invalidates the tree. Call BuildTree() before Search.
  void Add(idx_t n, const float* x) override;

  /// (Re)build the KD-tree over the currently stored vectors.
  void BuildTree();

  void Search(idx_t n, const float* x, idx_t k, float* distances, idx_t* labels,
              const SearchParameters* params = nullptr) const override;

  void Reset() override;

  void Reconstruct(idx_t key, float* recons) const override;

  uint32_t fourcc() const override;
  void write_body(IOWriter* f) const override;
};

}  // namespace hypervec

#endif
