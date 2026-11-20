/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

// -*- c++ -*-

#include <index/kdtree/index_kdtree.h>

#include <omp.h>
#include <persistence/io.h>
#include <persistence/io_macros.h>
#include <utils/distances/distances.h>
#include <utils/log/assert.h>
#include <utils/structures/heap.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

namespace hypervec {

namespace {

// Number of highest-spread candidate dimensions a split axis is drawn from.
constexpr int kNumTopDims = 5;

// Default per-query leaf budget when max_checks <= 0, scaled by tree count.
constexpr int kDefaultChecksPerTree = 128;

}  // namespace

IndexKDTree::IndexKDTree(idx_t d, MetricType metric, int leaf_size,
                         int num_trees)
  : Index(d, metric),
    leaf_size(leaf_size),
    num_trees(num_trees),
    tree_built(false),
    rng(12345) {
  HYPERVEC_THROW_IF_NOT_MSG(metric == kMetricL2,
                            "IndexKDTree only supports the L2 metric");
  HYPERVEC_THROW_IF_NOT_MSG(leaf_size > 0, "leaf_size must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(num_trees > 0, "num_trees must be positive");
}

IndexKDTree::IndexKDTree()
  : Index(), leaf_size(16), num_trees(4), tree_built(false), rng(12345) {}

void IndexKDTree::Add(idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT(is_trained);
  if (n == 0) {
    return;
  }
  xb.insert(xb.end(), x, x + static_cast<size_t>(n) * d);
  n_total += n;
  tree_built = false;
}

void IndexKDTree::Reset() {
  xb.clear();
  trees.clear();
  tree_point_ids.clear();
  n_total = 0;
  tree_built = false;
}

void IndexKDTree::Reconstruct(idx_t key, float* recons) const {
  HYPERVEC_THROW_IF_NOT(key >= 0 && key < n_total);
  memcpy(recons, xb.data() + key * static_cast<size_t>(d),
         sizeof(float) * d);
}

namespace {

/** Recursively build the subtree covering point_ids[begin, end). Returns the
 * index of the created node in `nodes`. The split axis is chosen at random
 * among the `kNumTopDims` dimensions of greatest spread, which is what makes
 * the trees in the forest differ. */
idx_t BuildSubtree(std::vector<KDNode>& nodes, std::vector<idx_t>& point_ids,
                   const float* xb, int d, int leaf_size, RandomGenerator& rng,
                   idx_t begin, idx_t end) {
  const idx_t node_id = static_cast<idx_t>(nodes.size());
  nodes.emplace_back();

  auto make_leaf = [&]() -> idx_t {
    KDNode& node = nodes[node_id];
    node.split_dim = -1;
    node.split_val = 0.0f;
    node.left = -1;
    node.right = -1;
    node.begin = begin;
    node.end = end;
    return node_id;
  };

  if (end - begin <= leaf_size) {
    return make_leaf();
  }

  // Spread of each dimension over this range.
  std::vector<float> spread(d);
  for (int dim = 0; dim < d; dim++) {
    float lo = std::numeric_limits<float>::max();
    float hi = std::numeric_limits<float>::lowest();
    for (idx_t i = begin; i < end; i++) {
      const float v = xb[point_ids[i] * static_cast<size_t>(d) + dim];
      lo = std::min(lo, v);
      hi = std::max(hi, v);
    }
    spread[dim] = hi - lo;
  }

  // Degenerate range (all points identical) -> make it a leaf.
  float max_spread = -1.0f;
  for (int dim = 0; dim < d; dim++) {
    max_spread = std::max(max_spread, spread[dim]);
  }
  if (max_spread == 0.0f) {
    return make_leaf();
  }

  // Pick the split axis at random among the top-kNumTopDims spread dimensions.
  const int top_n = std::min(kNumTopDims, d);
  std::vector<int> dims(d);
  for (int i = 0; i < d; i++) {
    dims[i] = i;
  }
  std::partial_sort(dims.begin(), dims.begin() + top_n, dims.end(),
                    [&](int a, int b) { return spread[a] > spread[b]; });
  const int axis = dims[rng.rand_int(top_n)];

  // Partition point_ids[begin, end) around the median on `axis`.
  const idx_t mid = begin + (end - begin) / 2;
  std::nth_element(
    point_ids.begin() + begin, point_ids.begin() + mid,
    point_ids.begin() + end, [&](idx_t a, idx_t b) {
      return xb[a * static_cast<size_t>(d) + axis] <
             xb[b * static_cast<size_t>(d) + axis];
    });
  const float split_val = xb[point_ids[mid] * static_cast<size_t>(d) + axis];

  const idx_t left =
    BuildSubtree(nodes, point_ids, xb, d, leaf_size, rng, begin, mid);
  const idx_t right =
    BuildSubtree(nodes, point_ids, xb, d, leaf_size, rng, mid, end);

  KDNode& node = nodes[node_id];
  node.split_dim = axis;
  node.split_val = split_val;
  node.left = left;
  node.right = right;
  node.begin = 0;
  node.end = 0;
  return node_id;
}

}  // namespace

void IndexKDTree::BuildTree() {
  trees.assign(num_trees, {});
  tree_point_ids.assign(num_trees, {});

  // Each tree needs its own RNG stream so builds stay reproducible even when
  // the trees are built in parallel. Derive per-tree seeds from the member rng.
  std::vector<int64_t> seeds(num_trees);
  for (int t = 0; t < num_trees; t++) {
    seeds[t] = rng.rand_int64();
  }

  if (n_total > 0) {
#pragma omp parallel for if (num_trees > 1)
    for (int t = 0; t < num_trees; t++) {
      RandomGenerator tree_rng(seeds[t]);
      auto& pids = tree_point_ids[t];
      pids.resize(n_total);
      for (idx_t i = 0; i < n_total; i++) {
        pids[i] = i;
      }
      trees[t].reserve(2 * (static_cast<size_t>(n_total) / leaf_size + 1));
      BuildSubtree(trees[t], pids, xb.data(), d, leaf_size, tree_rng, 0,
                   n_total);
    }
  }
  tree_built = true;
}

namespace {

/** A branch deferred during best-bin-first descent: the min squared distance
 * from the query to the node's region, and which (tree, node) it points at.
 * Ordered so the smallest lower bound comes out of the priority queue first. */
struct Branch {
  float min_dist;
  int tree;
  idx_t node;
  bool operator>(const Branch& o) const { return min_dist > o.min_dist; }
};

/** Descend from (tree, node) to a leaf, pushing the far side of every split
 * onto `frontier` with its hyperplane lower bound. Scans the reached leaf into
 * the result heap, skipping points already examined via another tree
 * (`visited`). Returns having consumed exactly one leaf. */
void DescendToLeaf(
  const std::vector<std::vector<KDNode>>& trees,
  const std::vector<std::vector<idx_t>>& tree_point_ids, const float* xb,
  int d, idx_t k, const float* q, float* heap_val, idx_t* heap_ids, int tree,
  idx_t node_id, float min_dist, std::vector<uint8_t>& visited,
  std::priority_queue<Branch, std::vector<Branch>, std::greater<Branch>>&
    frontier) {
  const KDNode* nodes = trees[tree].data();
  const idx_t* point_ids = tree_point_ids[tree].data();
  const size_t dd = static_cast<size_t>(d);

  while (nodes[node_id].split_dim >= 0) {
    const KDNode& node = nodes[node_id];
    const float diff = q[node.split_dim] - node.split_val;
    idx_t near, far;
    if (diff <= 0.0f) {
      near = node.left;
      far = node.right;
    } else {
      near = node.right;
      far = node.left;
    }
    // The far region is at least the squared hyperplane distance away, on top
    // of whatever lower bound already applied to this node's region.
    frontier.push({min_dist + diff * diff, tree, far});
    node_id = near;
  }

  // Leaf: scan points into the result max-heap, four at a time for SIMD.
  // The trees overlap, so a point may appear in several of them; `visited`
  // guards against inserting the same id (and recomputing its distance) twice.
  const KDNode& leaf = nodes[node_id];
  idx_t i = leaf.begin;
  for (; i + 4 <= leaf.end; i += 4) {
    const idx_t id0 = point_ids[i], id1 = point_ids[i + 1],
                id2 = point_ids[i + 2], id3 = point_ids[i + 3];
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    fvec_L2sqr_batch_4(q, xb + id0 * dd, xb + id1 * dd, xb + id2 * dd,
                       xb + id3 * dd, dd, d0, d1, d2, d3);
    if (!visited[id0] && d0 < heap_val[0]) {
      maxheap_replace_top(static_cast<size_t>(k), heap_val, heap_ids, d0, id0);
    }
    if (!visited[id1] && d1 < heap_val[0]) {
      maxheap_replace_top(static_cast<size_t>(k), heap_val, heap_ids, d1, id1);
    }
    if (!visited[id2] && d2 < heap_val[0]) {
      maxheap_replace_top(static_cast<size_t>(k), heap_val, heap_ids, d2, id2);
    }
    if (!visited[id3] && d3 < heap_val[0]) {
      maxheap_replace_top(static_cast<size_t>(k), heap_val, heap_ids, d3, id3);
    }
    visited[id0] = visited[id1] = visited[id2] = visited[id3] = 1;
  }
  for (; i < leaf.end; i++) {
    const idx_t id = point_ids[i];
    if (visited[id]) {
      continue;
    }
    visited[id] = 1;
    const float dist = fvec_L2sqr(q, xb + id * dd, d);
    if (dist < heap_val[0]) {
      maxheap_replace_top(static_cast<size_t>(k), heap_val, heap_ids, dist, id);
    }
  }
}

}  // namespace

void IndexKDTree::Search(idx_t n, const float* x, idx_t k, float* distances,
                         idx_t* labels, const SearchParameters* params) const {
  HYPERVEC_THROW_IF_NOT(k > 0);
  HYPERVEC_THROW_IF_NOT_MSG(params == nullptr || params->sel == nullptr,
                            "IndexKDTree does not support an IDSelector");
  HYPERVEC_THROW_IF_NOT_MSG(
    tree_built, "IndexKDTree: call BuildTree() before Search");
  HYPERVEC_THROW_IF_NOT_MSG(metric_type == kMetricL2,
                            "IndexKDTree only supports the L2 metric");

  int max_checks = 0;
  if (const auto* kp = dynamic_cast<const KDTreeSearchParameters*>(params)) {
    max_checks = kp->max_checks;
  }
  if (max_checks <= 0) {
    max_checks = num_trees * kDefaultChecksPerTree;
  }

#pragma omp parallel for if (n > 1)
  for (idx_t i = 0; i < n; i++) {
    const float* q = x + i * static_cast<size_t>(d);
    float* heap_val = distances + i * k;
    idx_t* heap_ids = labels + i * k;

    maxheap_heapify(static_cast<size_t>(k), heap_val, heap_ids);

    if (n_total > 0) {
      std::priority_queue<Branch, std::vector<Branch>, std::greater<Branch>>
        frontier;
      // Seed the frontier with every tree's root.
      for (int t = 0; t < num_trees; t++) {
        frontier.push({0.0f, t, 0});
      }

      // Dedup points seen across overlapping trees, one flag per database id.
      std::vector<uint8_t> visited(static_cast<size_t>(n_total), 0);

      int checks = 0;
      while (!frontier.empty() && checks < max_checks) {
        const Branch b = frontier.top();
        frontier.pop();
        // Globally ordered: once the closest branch can't beat the k-th best,
        // nothing left can either.
        if (b.min_dist > heap_val[0]) {
          break;
        }
        DescendToLeaf(trees, tree_point_ids, xb.data(), d, k, q, heap_val,
                      heap_ids, b.tree, b.node, b.min_dist, visited, frontier);
        checks++;
      }
    }

    maxheap_reorder(static_cast<size_t>(k), heap_val, heap_ids);
  }
}

uint32_t IndexKDTree::fourcc() const {
  return hypervec::fourcc("IKDr");
}

void IndexKDTree::write_body(IOWriter* f) const {
  HYPERVEC_THROW_IF_NOT_MSG(
    tree_built,
    "IndexKDTree: build the trees (BuildTree) before serializing");
  int leaf_size_i = leaf_size;
  int num_trees_i = num_trees;
  WRITE1(leaf_size_i);
  WRITE1(num_trees_i);
  WRITEVECTOR(xb);
  for (int t = 0; t < num_trees; t++) {
    WRITEVECTOR(trees[t]);
    WRITEVECTOR(tree_point_ids[t]);
  }
}

}  // namespace hypervec
