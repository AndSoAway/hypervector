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
namespace rabitq_kernels {

/** Popcount scan stats over one 1-bit RaBitQ sign code and the current
 * 4-bit scalar-quantized query planes.
 *
 * cross = Σ_k 2^k * popcount(sq_planes[k] AND code)
 * ones  = popcount(code) restricted to the bit_count valid payload bits.
 * Bits beyond bit_count inside the last byte/word are masked out.
 */
struct PopcntStats {
  uint64_t cross;
  uint64_t ones;
};

using PopcntStatsFn = PopcntStats (*)(const uint8_t* code,
                                      const uint8_t* sq_planes,
                                      size_t bit_bytes, size_t bit_count);

/** Per-SIMD-level implementation. The NONE specialization is defined by the
 * baseline TU, AVX2 by the -mavx2 kernels TU (dd builds), ARM_NEON by the
 * baseline TU on aarch64. Specializations must not be implicitly
 * instantiated: only declared specializations are linked. */
template <SIMDLevel SL>
PopcntStats PopcntStatsImpl(const uint8_t* code, const uint8_t* sq_planes,
                            size_t bit_bytes, size_t bit_count);

template <>
PopcntStats PopcntStatsImpl<SIMDLevel::NONE>(const uint8_t* code,
                                             const uint8_t* sq_planes,
                                             size_t bit_bytes,
                                             size_t bit_count);

template <>
PopcntStats PopcntStatsImpl<SIMDLevel::AVX2>(const uint8_t* code,
                                             const uint8_t* sq_planes,
                                             size_t bit_bytes,
                                             size_t bit_count);

template <>
PopcntStats PopcntStatsImpl<SIMDLevel::ARM_NEON>(const uint8_t* code,
                                                 const uint8_t* sq_planes,
                                                 size_t bit_bytes,
                                                 size_t bit_count);

/** Resolve the fastest PopcntStats scanner supported by this build and CPU.
 * Thread-safe; resolve once at scanner setup time and reuse the pointer in
 * the hot scan loop.
 *
 * Layout contract:
 *  - sq_planes: 4 consecutive planes, each ((bit_bytes + 7) / 8) uint64
 *    words. Padding bits beyond the rotated dimension are zero, which
 *    masks the code-side word overread so the factor section that follows
 *    the bit bytes of a RaBitQ code never contributes to the cross sum.
 *  - code: readable up to the end of the rounded-up bit word that covers
 *    bit_bytes (the RaBitQ code layout always provides the factor
 *    section right after the bit section, so the overread stays in
 *    bounds).
 */
PopcntStatsFn ResolvePopcntStats();

}  // namespace rabitq_kernels
}  // namespace hypervec
