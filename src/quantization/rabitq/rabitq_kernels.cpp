/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

// Dual-TU compilation contract (mirrors utils/distances/distances_simd.cpp):
// the baseline library compiles this TU generically; dd x86 builds additionally
// compile it into hypervec_avx2_kernels with -mavx2, where __builtin_popcountll
// lowers to the hardware POPCNT instruction instead of the SWAR fallback.

#include <quantization/rabitq/rabitq_kernels.h>
#include <utils/common/platform_macros.h>

#include <algorithm>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef THE_SIMD_LEVEL
#define THE_SIMD_LEVEL SIMDLevel::NONE
#define HYPERVEC_RABITQ_BASELINE_TU 1
#else
#define HYPERVEC_RABITQ_BASELINE_TU 0
#endif

namespace hypervec {
namespace rabitq_kernels {
namespace {

inline uint64_t LowBitsMask(size_t bits) {
  if (bits == 0) {
    return 0;
  }
  if (bits >= 64) {
    return ~uint64_t{0};
  }
  return (uint64_t{1} << bits) - 1;
}

inline uint64_t LoadU64(const uint8_t* ptr) {
  uint64_t value = 0;
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

// Word-parallel scan shared by the NONE and AVX2 specializations. In a TU
// compiled with -mavx2 every __builtin_popcountll below is one POPCNT
// instruction; without it GCC/Clang emit an inlined SWAR fold (~15 ALU ops).
// The tail word of the bit section may extend past bit_bytes into the factor
// area, so on the last (partial) word the code bytes are copied into a zero
// register and the padding-zero sq planes mask the excess bits. Bits beyond
// bit_count inside the final byte/word are masked from both counts.
inline PopcntStats PopcntStatsWords(const uint8_t* code,
                                    const uint8_t* sq_planes,
                                    size_t bit_bytes, size_t bit_count) {
  const size_t full_words = bit_bytes / 8;
  const size_t words = (bit_bytes + 7) / 8;
  const size_t valid_bits = std::min(bit_count, bit_bytes * 8);
  const uint8_t* p0 = sq_planes;
  const uint8_t* p1 = p0 + words * sizeof(uint64_t);
  const uint8_t* p2 = p0 + 2 * words * sizeof(uint64_t);
  const uint8_t* p3 = p0 + 3 * words * sizeof(uint64_t);

  uint64_t ones = 0;
  uint64_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
  const size_t full_valid_words = std::min(full_words, valid_bits / 64);
  size_t w = 0;
  for (; w < full_valid_words; ++w) {
    const size_t offset = w * sizeof(uint64_t);
    const uint64_t x = LoadU64(code + offset);
    ones += static_cast<uint64_t>(__builtin_popcountll(x));
    m0 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p0 + offset)));
    m1 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p1 + offset)));
    m2 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p2 + offset)));
    m3 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p3 + offset)));
  }
  for (; w < full_words; ++w) {
    const size_t offset = w * sizeof(uint64_t);
    const size_t bit_start = w * 64;
    const uint64_t mask =
        LowBitsMask(valid_bits > bit_start ? valid_bits - bit_start : 0);
    const uint64_t x = LoadU64(code + offset) & mask;
    ones += static_cast<uint64_t>(__builtin_popcountll(x));
    m0 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p0 + offset)));
    m1 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p1 + offset)));
    m2 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p2 + offset)));
    m3 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p3 + offset)));
  }
  if (full_words < words) {
    const size_t offset = full_words * sizeof(uint64_t);
    uint64_t x = 0;
    std::memcpy(&x, code + offset, bit_bytes - offset);
    const size_t bit_start = full_words * 64;
    x &= LowBitsMask(valid_bits > bit_start ? valid_bits - bit_start : 0);
    ones += static_cast<uint64_t>(__builtin_popcountll(x));
    m0 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p0 + offset)));
    m1 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p1 + offset)));
    m2 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p2 + offset)));
    m3 += static_cast<uint64_t>(__builtin_popcountll(x & LoadU64(p3 + offset)));
  }
  // Bit-plane weights are additive, not bitwise-OR: m_k can exceed 2^k, so
  // overlapping bit ranges must carry (OR would silently drop matches).
  return PopcntStats{m0 + (m1 << 1) + (m2 << 2) + (m3 << 3), ones};
}

#if HYPERVEC_RABITQ_BASELINE_TU
PopcntStatsFn SelectPopcntStats() {
#if defined(__x86_64__) && defined(COMPILE_SIMD_AVX2)
  // dd build: the AVX2 specialization lives in hypervec_avx2_kernels.
  if (SIMDConfig::is_simd_level_available(SIMDLevel::AVX2)) {
    return &PopcntStatsImpl<SIMDLevel::AVX2>;
  }
#elif defined(__ARM_NEON) || defined(__aarch64__)
  // aarch64: NEON and the scalar CNT instruction are baseline ISA.
  return &PopcntStatsImpl<SIMDLevel::ARM_NEON>;
#endif
  return &PopcntStatsImpl<SIMDLevel::NONE>;
}
#endif

}  // namespace

// Dual-TU specialization contract (mirrors utils/distances/distances_simd.cpp):
// the baseline TU instantiates NONE, the dd -mavx2 kernels TU instantiates
// AVX2. Neither TU re-emits the other's specialization, so the two strong
// symbols never collide at link time.
template <>
PopcntStats PopcntStatsImpl<THE_SIMD_LEVEL>(const uint8_t* code,
                                            const uint8_t* sq_planes,
                                            size_t bit_bytes,
                                            size_t bit_count) {
  return PopcntStatsWords(code, sq_planes, bit_bytes, bit_count);
}

#if defined(__ARM_NEON) || defined(__aarch64__)
template <>
PopcntStats PopcntStatsImpl<SIMDLevel::ARM_NEON>(const uint8_t* code,
                                                 const uint8_t* sq_planes,
                                                 size_t bit_bytes,
                                                 size_t bit_count) {
  // Interleaved single pass: load each 16B code block once, then AND+count
  // all four bit-planes plus the unmasked ones count in the same batch. The
  // per-plane u16 accumulators carry the u8->u16 pairwise reduction inside
  // the hot loop; the widening horizontal sums move to the loop tail. The
  // five independent dependency chains give ILP the serial per-plane scan
  // cannot. Per-lane u16 bound: 16 popcounts per block times at most 4095
  // blocks before saturation, far beyond any realistic dimension.
  const size_t plane_bytes = ((bit_bytes + 7) / 8) * 8;
  const size_t valid_bits = std::min(bit_count, bit_bytes * 8);
  const uint8_t* p0 = sq_planes;
  const uint8_t* p1 = sq_planes +     plane_bytes;
  const uint8_t* p2 = sq_planes + 2 * plane_bytes;
  const uint8_t* p3 = sq_planes + 3 * plane_bytes;

  uint16x8_t a0 = vdupq_n_u16(0);
  uint16x8_t a1 = vdupq_n_u16(0);
  uint16x8_t a2 = vdupq_n_u16(0);
  uint16x8_t a3 = vdupq_n_u16(0);
  uint16x8_t ao = vdupq_n_u16(0);

  size_t i = 0;
  // Full 16-byte blocks stay below bit_bytes and within valid_bits, so
  // every byte is valid.
  for (; i + 16 <= bit_bytes && (i + 16) * 8 <= valid_bits; i += 16) {
    const uint8x16_t x = vld1q_u8(code + i);
    ao = vaddq_u16(ao, vpaddlq_u8(vcntq_u8(x)));
    a0 = vaddq_u16(a0, vpaddlq_u8(vcntq_u8(vandq_u8(x, vld1q_u8(p0 + i)))));
    a1 = vaddq_u16(a1, vpaddlq_u8(vcntq_u8(vandq_u8(x, vld1q_u8(p1 + i)))));
    a2 = vaddq_u16(a2, vpaddlq_u8(vcntq_u8(vandq_u8(x, vld1q_u8(p2 + i)))));
    a3 = vaddq_u16(a3, vpaddlq_u8(vcntq_u8(vandq_u8(x, vld1q_u8(p3 + i)))));
  }

  uint64_t ones = static_cast<uint64_t>(vaddlvq_u16(ao));
  uint64_t m0 = static_cast<uint64_t>(vaddlvq_u16(a0));
  uint64_t m1 = static_cast<uint64_t>(vaddlvq_u16(a1));
  uint64_t m2 = static_cast<uint64_t>(vaddlvq_u16(a2));
  uint64_t m3 = static_cast<uint64_t>(vaddlvq_u16(a3));

  // Word tail: copies exactly the valid bytes, zero-extending both words,
  // so the cross sum and the ones count never leave the payload bits. The
  // padding-zero tail words of the sq planes mask any code-side overread;
  // bits beyond valid_bits in the final word are masked as well.
  for (; i < plane_bytes; i += 8) {
    const size_t valid = std::min(size_t{8}, bit_bytes - i);
    uint64_t x = 0, b = 0;
    std::memcpy(&x, code + i, valid);
    const size_t bit_start = i * 8;
    x &= LowBitsMask(valid_bits > bit_start ? valid_bits - bit_start : 0);
    ones += static_cast<uint64_t>(__builtin_popcountll(x));
    for (size_t k = 0; k < 4; ++k) {
      const uint8_t* pk = sq_planes + k * plane_bytes;
      std::memcpy(&b, pk + i, valid);
      const uint64_t pc =
          static_cast<uint64_t>(__builtin_popcountll(x & b));
      switch (k) {
        case 0: m0 += pc; break;
        case 1: m1 += pc; break;
        case 2: m2 += pc; break;
        default: m3 += pc; break;
      }
    }
  }
  // Same additive weighting as PopcntStatsWords: bit-plane weights carry.
  return PopcntStats{m0 + (m1 << 1) + (m2 << 2) + (m3 << 3), ones};
}
#endif

#if HYPERVEC_RABITQ_BASELINE_TU
// Defined only in the baseline TU: the -mavx2 kernels TU compiles this
// source too and must not re-emit the (non-template) resolver symbol.
PopcntStatsFn ResolvePopcntStats() {
  static PopcntStatsFn fn = SelectPopcntStats();
  return fn;
}
#endif

}  // namespace rabitq_kernels
}  // namespace hypervec
