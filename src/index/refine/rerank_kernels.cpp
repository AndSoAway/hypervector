/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

// Dual-TU compilation contract (mirrors quantization/rabitq/rabitq_kernels.cpp
// and utils/distances/distances_simd.cpp): the baseline library compiles this
// TU with the NONE specialization; dd x86 builds additionally compile it into
// hypervec_avx2_kernels with -mavx2, where the FP reductions pick up 256-bit
// vectors. Resolutions linked against the AVX2 instance only when the dd
// build provides it.

#include <index/refine/rerank_kernels.h>
#include <utils/common/platform_macros.h>

#ifndef THE_SIMD_LEVEL
#define THE_SIMD_LEVEL SIMDLevel::NONE
#define HYPERVEC_RERANK_BASELINE_TU 1
#else
#define HYPERVEC_RERANK_BASELINE_TU 0
#endif

namespace hypervec {
namespace rerank_kernels {
namespace {

#if HYPERVEC_RERANK_BASELINE_TU
PartialL2sqrBoundedFn SelectPartialL2sqrBounded() {
#if defined(__x86_64__) && defined(COMPILE_SIMD_AVX2)
  // dd build: the AVX2 specialization lives in hypervec_avx2_kernels.
  if (SIMDConfig::is_simd_level_available(SIMDLevel::AVX2)) {
    return &PartialL2sqrBounded<SIMDLevel::AVX2>;
  }
#endif
  return &PartialL2sqrBounded<SIMDLevel::NONE>;
}
#endif

}  // namespace

// Block size for the early-exit granularity: large enough to amortize the
// bound check, small enough to prune early on clearly losing candidates.
constexpr size_t kPartialBlock = 128;

// Baseline TU instantiates NONE, the dd -mavx2 kernels TU instantiates
// AVX2. Float reductions need associativity before the block loop
// vectorizes; the imprecise-math pragmas are the same lowering the autovec
// fvec_L2sqr<SL> family uses in distances_autovec-inl.h.
HYPERVEC_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <>
float PartialL2sqrBounded<THE_SIMD_LEVEL>(const float* x, const float* y,
                                          size_t d, float bound) {
  float acc = 0.0F;
  size_t i = 0;
  for (; i + kPartialBlock <= d; i += kPartialBlock) {
    float block = 0.0F;
    HYPERVEC_PRAGMA_IMPRECISE_LOOP
    for (size_t j = 0; j < kPartialBlock; ++j) {
      const float t = x[i + j] - y[i + j];
      block += t * t;
    }
    acc += block;
    if (acc > bound) {
      return acc;
    }
  }
  for (; i < d; ++i) {
    const float t = x[i] - y[i];
    acc += t * t;
  }
  return acc;
}
HYPERVEC_PRAGMA_IMPRECISE_FUNCTION_END

#if HYPERVEC_RERANK_BASELINE_TU
// Defined only in the baseline TU: the -mavx2 kernels TU compiles this
// source too and must not re-emit the (non-template) resolver symbol.
PartialL2sqrBoundedFn ResolvePartialL2sqrBounded() {
  static PartialL2sqrBoundedFn fn = SelectPartialL2sqrBounded();
  return fn;
}
#endif

}  // namespace rerank_kernels
}  // namespace hypervec
