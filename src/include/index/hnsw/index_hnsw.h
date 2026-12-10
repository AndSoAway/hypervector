/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

// -*- c++ -*-

#pragma once

#include <index/flat/index_flat.h>
#include <index/hnsw/hnsw.h>
#include <index/index.h>
#include <utils/utils.h>

#include <optional>
#include <memory>
#include <vector>

namespace hypervec {

struct IndexHNSW;
struct IndexPQ;
struct IndexScalarQuantizer;
class HnswL2Pruner;

/** The HNSW index is a normal random-access index with a HNSW
 * link structure built on top */

struct IndexHNSW : Index {
  typedef HNSW::storage_idx_t storage_idx_t;

  // the link structure
  HNSW hnsw;

  /** Build-only parallel insertion hint; not serialized. Zero uses the OpenMP thread count, preserving the existing parallel default. Searches must not overlap Add. */
  int build_threads = 0;

  /** Insert from the highest level bucket down, shuffled inside each bucket
   *  (faiss hnsw_add_vertices semantics, fixed seed). Upper layers stabilize
   *  before the level-0 bulk arrives and the dataset order cannot imprint a
   *  monotonic id flow on the graph. Not serialized; build-time only. */
  bool shuffled_insert_order = true;

  // the sequential storage
  bool own_fields = false;
  Index* storage = nullptr;

  // When set to false, level 0 in the knn graph is not initialized.
  // This option is used by IndexHNSWCagra during copy operations
  // as level 0 knn graph is copied over from the source index.
  bool init_level0 = true;

  // When set to true, all neighbors in level 0 are filled up
  // to the maximum size allowed (2 * M). This option is used by
  // IndexHNSWCagra to create a full base layer graph that is
  // used during copyFrom operations.
  bool keep_max_size_level0 = false;

  // Query-time visited-table policy. When unset, the shared VisitedTable
  // chooses automatically from the index size.
  std::optional<bool> use_visited_hashset;

  explicit IndexHNSW(int d = 0, int M = 32, MetricType metric = kMetricL2);
  explicit IndexHNSW(Index* storage, int M = 32);

  ~IndexHNSW() override;


  /** Transactional append for the built-in FlatCodes, PQ, and LVQ stores.
   *  Other storage implementations are rejected before mutation. */
  void Add(idx_t n, const float* x) override;

  /// Trains the storage if needed
  void Train(idx_t n, const float* x) override;
  uint32_t fourcc() const override;
  void write_body(IOWriter* f) const override;

  /// entry point for Search
  void Search(idx_t n, const float* x, idx_t k, float* distances, idx_t* labels,
              const SearchParameters* params = nullptr) const override;

  void RangeSearch(idx_t n, const float* x, float radius,
                   RangeSearchResult* result,
                   const SearchParameters* params = nullptr) const override;

  /** Search one vector with a custom result handler */
  void Search1(const float* x, ResultHandler& handler,
               SearchParameters* params = nullptr) const override;


  // Explicit approximate graph alternatives to the legacy exhaustive
  // storage-forwarding RangeSearch and Search1 methods.
  void RangeSearchGraph(idx_t n, const float* x, float radius,
                        RangeSearchResult* result,
                        const SearchParameters* params = nullptr) const;
  void Search1Graph(const float* x, ResultHandler& handler,
                    SearchParameters* params = nullptr) const;

  void Reconstruct(idx_t key, float* recons) const override;

  void Reset() override;

  /** Transactionally prune each level-0 neighbor list to at most size
   * entries. Higher graph levels are preserved. */
  void ShrinkLevel0Neighbors(int size);

  /** Perform Search only on level 0, given the starting points for
   * each vertex.
   *
   * @param nearest entry-point IDs, stored as n rows of nprobe IDs
   * @param nearest_d entry-point distances or similarities in public metric
   *                  direction, stored as n rows of nprobe values
   * @param search_type 1: perform one Search per entry point; 2: enqueue all
   *                    entry points for each query
   */
  void SearchLevel0(idx_t n, const float* x, idx_t k,
                    const storage_idx_t* nearest, const float* nearest_d,
                    float* distances, idx_t* labels, int nprobe = 1,
                    int search_type = 1,
                    const SearchParameters* params = nullptr) const;

  /** Replace level 0 from an external row-major k-NN graph. Distances use
   * public metric direction: smaller for distances, larger for similarities.
   * Existing upper levels are preserved and the update is transactional. */
  void InitLevel0FromKnngraph(int k, const float* distances,
                              const idx_t* labels);

  /** Transactionally add level-0 links for currently unlinked points by
   * searching from the corresponding entry points. Both arrays contain npt
   * internal IDs. */
  void InitLevel0FromEntryPoints(int npt, const storage_idx_t* points,
                                 const storage_idx_t* nearests);

  /** Transactionally reorder existing level-0 links from nearest to farthest.
   * Similarity metrics are ordered from highest to lowest similarity. */
  void ReorderLinks();

  /** Transactionally reconnect level-0 nodes with zero incoming degree.
   * Existing upper levels are preserved. */
  void LinkSingletons();

  virtual void PermuteEntries(const idx_t* perm);

  DistanceComputer* GetDistanceComputer() const override;

  // Optional read-side cache. Direct mutation of the backing vector storage
  // requires dropping the cache first.
  void PrepareL2Pruning();
  const HnswL2Pruner* GetL2Pruner() const { return l2_pruner_.get(); }

 protected:
  /** Append storage and graph state as one rollback-capable operation. */
  void AddImpl(idx_t n, const float* x, Index* construction_storage,
               Index* secondary_storage = nullptr);

  /** Permute the graph, encoded storage, and an optional build-time store as
   * one validated operation. */
  void PermuteEntriesImpl(const idx_t* perm, Index* secondary_storage);

 private:
  std::shared_ptr<const HnswL2Pruner> l2_pruner_;
};

/** Flat index topped with with a HNSW structure to access elements
 *  more efficiently.
 */

struct IndexHNSWFlat : IndexHNSW {
  IndexHNSWFlat();
  uint32_t fourcc() const override;
  void write_body(IOWriter* f) const override;
  IndexHNSWFlat(int d, int M, MetricType metric = kMetricL2);
};

}  // namespace hypervec
