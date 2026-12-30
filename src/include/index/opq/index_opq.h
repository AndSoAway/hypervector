/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#pragma once

#include <index/opq/opq_matrix.h>
#include <index/pretransform/index_pre_transform.h>
#include <quantization/pq/index_ivfpq.h>

#include <memory>

namespace hypervec {

/** Configuration for the standalone OPQ operator.
 *
 * The operator exposes OPQ rotation and PQ parameters only; the coarse
 * quantizer, inverted lists and nprobe routing are internal IVF details.
 */
struct OPQIndexOptions {
  idx_t nlist = 1024;
  idx_t m_pq = 8;
  int nbits = 8;
  int opq_iterations = 8;
  idx_t opq_training_rows = 16384;
  PQParameters pq_parameters;
};

/** Standalone OPQ index with an internal non-residual IVF-PQ structure.
 *
 * Vectors are rotated by a trained OPQMatrix before being encoded into an
 * IndexIVFPQ whose coarse quantizer/inverted lists are hidden from callers.
 * Search uses the routed OPQ scan internally; callers still pass
 * IVFSearchParameters to select nprobe and an optional ID selector.
 */
class IndexOPQ final : public IndexPreTransform {
 public:
  IndexOPQ(idx_t dimension, OPQIndexOptions options = {},
           MetricType metric = kMetricL2);

  /** Internal constructor used by persistence and tests. Takes ownership of
   * already trained/hydrated components and validates their consistency. */
  IndexOPQ(std::unique_ptr<OPQMatrix> rotation,
           std::unique_ptr<IndexIVFPQ> ivf, OPQIndexOptions options);

  ~IndexOPQ() override = default;

  uint32_t fourcc() const override;
  void write_body(IOWriter* f) const override;

  void Search(idx_t n, const float* x, idx_t k, float* distances, idx_t* labels,
              const SearchParameters* params = nullptr) const override;

  const OPQIndexOptions& Options() const noexcept { return options_; }
  const OPQMatrix& Rotation() const;
  const IndexIVFPQ& Ivf() const;

 private:
  void ValidateComponents() const;
  void ValidateReady() const;

  OPQIndexOptions options_;
};

}  // namespace hypervec
