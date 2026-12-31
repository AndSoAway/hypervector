/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#pragma once

#include <index/ivf/index_ivf.h>

namespace hypervec {

/** IVF index that stores raw float vectors (exact per-cell distance).
 *
 * code_size = d * sizeof(float).  Distances within each inverted list are
 * computed exactly using fvec_L2sqr / fvec_inner_product.  This is the
 * simplest IVF variant and serves as the base for quantized variants. */
struct IndexIVFFlat : IndexIVF {
  /** Opt-in batched scan; not serialized. Kept off by default because the
   * existing vectorized single-vector scan is faster on tested AVX2/AVX-512
   * builds. */
  bool use_batch4 = false;

  explicit IndexIVFFlat(idx_t d = 0, idx_t nlist = 0,
                        MetricType metric = kMetricL2);


  /** Encode: store raw floats as bytes (memcpy). */
  void EncodeVectors(idx_t n, const float* x, uint8_t* codes) const override;

  /** Reconstruct a vector by scanning all inverted lists for the given ID. */
  void Reconstruct(idx_t key, float* recons) const override;

  uint32_t fourcc() const override;
  void write_body(IOWriter* f) const override;

 protected:
  InvertedListScannerPtr CreateInvertedListScanner() const override;
};

}  // namespace hypervec
