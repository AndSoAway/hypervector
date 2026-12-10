/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#pragma once

#include <index/index.h>
#include <quantization/quantizer.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hypervec {
namespace lsh_detail {
struct ScoreFilter;
}

struct SearchParametersLSH : SearchParameters {
  static constexpr size_t kUseConfiguredCandidateLimit =
      (std::numeric_limits<size_t>::max)();

  /** Zero preserves the value configured on the index. */
  size_t probe_count = 0;
  /** Maximum exact evaluations; zero is unlimited, max preserves config. */
  size_t candidate_limit = kUseConfiguredCandidateLimit;
  /** Use a conservative 4-bit score bound before full inner products. */
  bool use_score_filter = false;
  /** Maximum additional mapped bytes for NUMA-local score-filter copies.
   * Linux binds complete, page-rounded copies to individual nodes. Nodes
   * that cannot accept a full copy use the shared filter. Zero disables copies.
   * Copies belong to the index until mutation. */
  size_t score_filter_replica_bytes = 0;
  /** Admit a candidate on its Nth distinct table hit (1..min(table_count, 255)).
   * The limit counts admitted, eligible IDs. Sparse queries may return fewer
   * than k IDs. A threshold of two uses two bits per vector per worker;
   * larger thresholds use one byte. For these multi-hit modes, a worker
   * lazily allocates one epoch byte per 64 IDs when reusing sparse blocks. */
  size_t min_table_hits = 1;

  ~SearchParametersLSH() override = default;
};

struct LSHIndexOptions {
  size_t table_count = 8;
  size_t bits_per_table = 16;
  /** Exact bucket plus query-adaptive one-bit probes. */
  size_t probe_count = 4;
  /** Maximum exact distance evaluations per query; zero means unlimited. */
  size_t candidate_limit = 0;
  uint64_t random_seed = 0x9E3779B97F4A7C15ULL;
};

/** Random-hyperplane LSH with exact inner-product reranking.
 *
 * Hash tables generate an angular-similarity candidate set. Original float32
 * vectors are retained through the FlatQuantizer so returned scores preserve
 * HyperVec's inner-product metric contract. Query-adaptive probes flip the
 * bits with the smallest projection margins first.
 */
class IndexLSH final : public Index {
 public:
  IndexLSH(idx_t dimension, MetricType metric = kMetricInnerProduct,
           LSHIndexOptions options = {});
  ~IndexLSH() override = default;

  uint32_t fourcc() const override;
  void write_body(IOWriter* f) const override;

  void Train(idx_t n, const float* x) override;
  void Add(idx_t n, const float* x) override;
  void Search(idx_t n, const float* x, idx_t k, float* distances, idx_t* labels,
              const SearchParameters* params = nullptr) const override;
  void Reset() override;
  void Reconstruct(idx_t key, float* recons) const override;
  DistanceComputer* GetDistanceComputer() const override;

  /** Restore validated encoded vectors and the persisted hash family. */
  void RestoreState(InMemoryCodeStore code_store,
                    std::vector<float> hyperplanes);

  const LSHIndexOptions& Options() const noexcept { return options_; }
  const std::vector<float>& Hyperplanes() const noexcept {
    return hyperplanes_;
  }
  const InMemoryCodeStore& CodeStore() const noexcept { return code_store_; }
  /** Prewarm the optional score filter before timed or concurrent queries. */
  void PrepareScoreFilter() const;
  /** Prewarm copies on the calling process's allowed Linux memory nodes.
   * Returns allocated replica bytes, or zero on a single node, on unsupported
   * platforms, or when the full set exceeds the budget. */
  size_t PrepareScoreFilterReplicas(size_t byte_budget) const;

 private:
  using Bucket = std::vector<idx_t>;
  using HashTable = std::unordered_map<uint64_t, Bucket>;

  void ValidateVector(const float* vector, const char* operation) const;
  uint64_t Signature(const float* vector, size_t table,
                     std::vector<std::pair<float, size_t>>* margins) const;
  uint64_t SignatureWithHyperplanes(
      const float* vector, size_t table, const std::vector<float>& hyperplanes,
      std::vector<std::pair<float, size_t>>* margins) const;
  std::vector<uint64_t> ProbeSignatures(const float* vector, size_t table,
                                        size_t probe_count) const;

  LSHIndexOptions options_;
  FlatQuantizer quantizer_;
  InMemoryCodeStore code_store_;
  std::vector<float> hyperplanes_;
  std::vector<HashTable> tables_;
  std::shared_ptr<lsh_detail::ScoreFilter> score_filter_;
};

}  // namespace hypervec
