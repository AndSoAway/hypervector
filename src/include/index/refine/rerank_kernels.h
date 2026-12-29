/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#pragma once

#include <utils/simd/simd_levels.h>

#include <cstddef>
#include <cstdint>

namespace hypervec {
namespace rerank_kernels {

using PartialL2sqrBoundedFn = float (*)(const float* x, const float* y,
                                        size_t d, float bound);

/** Squared L2 of a block-aligned prefix of (x - y), aborted once the
 * running sum strictly exceeds `bound` (used to skip candidates that
 * already lost against the current k-th best rerank distance).
 *
 * Per-SIMD-level implementation. The NONE specialization lives in the
 * baseline TU; dd x86 builds additionally compile this into the
 * hypervec_avx2_kernels TU where the block loops vectorize with AVX2
 * (FP reductions need associative-math pragmas; see rerank_kernels.cpp).
 * ARch64 (Kunpeng-920 / S5000C) needs no specialization: NEON floats are
 * baseline ISA and the baseline-TU pragma lowers the same code to NEON.
 */
template <SIMDLevel SL>
float PartialL2sqrBounded(const float* x, const float* y, size_t d,
                          float bound);

template <>
float PartialL2sqrBounded<SIMDLevel::NONE>(const float* x, const float* y,
                                           size_t d, float bound);

template <>
float PartialL2sqrBounded<SIMDLevel::AVX2>(const float* x, const float* y,
                                           size_t d, float bound);

/** Resolve once per scanner/search entry point: thread-safe, keeps the
 * indirection out of the per-candidate hot loop. */
PartialL2sqrBoundedFn ResolvePartialL2sqrBounded();

}  // namespace rerank_kernels
}  // namespace hypervec
