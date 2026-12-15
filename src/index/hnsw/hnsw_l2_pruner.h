#pragma once

#if defined(__linux__) && \
    ((defined(__aarch64__) && defined(__ARM_NEON)) || \
      (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))))
#define HYPERVEC_HAVE_HNSW_L2_PRUNER 1

#if defined(__aarch64__)

#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#else
#include <immintrin.h>
#include <memory>
#include "hnsw_l2_avx2.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace hypervec {

// A read-only cache used to reject candidates before loading their FP32 rows.
// Candidates that can enter either heap are scored by the original kernel.
class HnswL2Kernel {
 public:
  static constexpr size_t kDimension = 1024;

  static bool Supported() {
#if defined(__aarch64__)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
    return __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vnni");
#endif
  }

  struct Quantization {
#if defined(__x86_64__)
    float scale = 0;
    float error = 0;
#else
    double scale = 0;
#endif
    int squared_norm = -1;
#if defined(__x86_64__)
    int sum = 0;
#endif
  };

  struct Query {
    alignas(16) int8_t codes[kDimension];
    Quantization quantization;
  };

  HnswL2Kernel(const float* source, size_t count)
      : source_(source),
        rows_(count),
        codes_(count * kDimension) {
#pragma omp parallel for schedule(static)
    for (size_t row = 0; row < count; ++row) {
      const size_t offset = row * kDimension;
      rows_[row] = Quantize(source + offset, codes_.data() + offset);
    }
  }

  bool Matches(const float* source, size_t count) const {
    return source == source_ && count == rows_.size();
  }

  static void PrepareQuery(const float* query, Query& prepared) {
    prepared.quantization = Quantize(query, prepared.codes);
#if defined(__x86_64__)
    // VNNI multiplies unsigned query bytes by signed database bytes.
    if (prepared.quantization.squared_norm >= 0) {
      for (int8_t& value : prepared.codes) {
        value ^= static_cast<int8_t>(-128);
      }
    }
#endif
  }

  void Prefetch(size_t row) const {
    __builtin_prefetch(&rows_[row]);
    const int8_t* code = codes_.data() + row * kDimension;
    __builtin_prefetch(code);
    __builtin_prefetch(code + 128);
    __builtin_prefetch(code + 256);
    __builtin_prefetch(code + 512);
  }

  bool Reject(size_t row, const Query& query, double radius) const {
    const auto& y = rows_[row];
    const auto& x = query.quantization;
    if (y.squared_norm < 0) {
      return false;
    }
    const double sx = x.scale;
    const double sy = y.scale;
    const double x_norm = x.squared_norm * sx * sx;
    const double y_norm = y.squared_norm * sy * sy;
    int dot = Dot(query.codes, codes_.data() + row * kDimension);
#if defined(__x86_64__)
    dot -= 128 * y.sum;
#endif
    const double distance = x_norm + y_norm - 2.0 * dot * sx * sy;
    // Each coordinate's error is <= 0.5001 * scale. The sum of the
    // query/row L2 errors bounds the perturbation by the triangle inequality.
#if defined(__x86_64__)
    const double inflated = radius + x.error + y.error;
#else
    const double inflated = radius + 16.01 * (x.scale + y.scale);
#endif
    return distance > inflated * inflated + 1e-12 * (x_norm + y_norm);
  }

 private:
#if defined(__x86_64__)
  __attribute__((target("avx512f,avx512bw,fma")))
#endif
  static Quantization Quantize(const float* source, int8_t* output) {
    float maximum = 0;
    for (size_t i = 0; i < kDimension; ++i) {
      const float value = std::abs(source[i]);
      if (!(value <= 1.0e15f)) {
        return {};
      }
      maximum = std::max(maximum, value);
    }
    const float scale = std::max(maximum / 127.0f, 1.0e-20f);
#if defined(__aarch64__)
    const float32x4_t inverse = vdupq_n_f32(1.0f / scale);
    int32x4_t norm = vdupq_n_s32(0);
    for (size_t i = 0; i < kDimension; i += 16) {
      const int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(source + i), inverse));
      const int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(source + i + 4), inverse));
      const int32x4_t c = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(source + i + 8), inverse));
      const int32x4_t d = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(source + i + 12), inverse));
      norm = vmlaq_s32(norm, a, a);
      norm = vmlaq_s32(norm, b, b);
      norm = vmlaq_s32(norm, c, c);
      norm = vmlaq_s32(norm, d, d);
      vst1q_s8(output + i, vcombine_s8(
          vmovn_s16(vcombine_s16(vmovn_s32(a), vmovn_s32(b))),
          vmovn_s16(vcombine_s16(vmovn_s32(c), vmovn_s32(d)))));
    }
    return {scale, vaddvq_s32(norm)};
#else
    const auto inverse = _mm512_set1_ps(1.0f / scale);
    auto norm = _mm512_setzero_si512();
    auto sum = _mm512_setzero_si512();
    auto error_sq = _mm512_setzero_ps();
    const auto scale_vector = _mm512_set1_ps(scale);
    for (size_t i = 0; i < kDimension; i += 16) {
      const auto original = _mm512_loadu_ps(source + i);
      const auto scaled = _mm512_mul_ps(original, inverse);
      const auto integers = _mm512_cvt_roundps_epi32(
          scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      norm = _mm512_add_epi32(norm, _mm512_mullo_epi32(integers, integers));
      sum = _mm512_add_epi32(sum, integers);
      const auto error = _mm512_fnmadd_ps(
          _mm512_cvtepi32_ps(integers), scale_vector, original);
      error_sq = _mm512_fmadd_ps(error, error, error_sq);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(output + i),
                       _mm512_cvtepi32_epi8(integers));
    }
    // Use the per-row residual with slack for FP32 accumulation and rounding.
    // Fall back to the coordinate-wise bound for very small scales.
    const float error = scale < 1.0e-18f
                            ? 16.01f * scale
                            : 1.001f * std::sqrt(_mm512_reduce_add_ps(error_sq))
                                  + 0.001f * scale;
    return {scale, error, _mm512_reduce_add_epi32(norm), _mm512_reduce_add_epi32(sum)};
#endif
  }

#if defined(__aarch64__)
  __attribute__((target("arch=armv8.2-a+dotprod")))
  static int Dot(const int8_t* x, const int8_t* y) {
    int32x4_t a = vdupq_n_s32(0);
    int32x4_t b = vdupq_n_s32(0);
    int32x4_t c = vdupq_n_s32(0);
    int32x4_t d = vdupq_n_s32(0);
    for (size_t i = 0; i < kDimension; i += 64) {
      a = vdotq_s32(a, vld1q_s8(x + i), vld1q_s8(y + i));
      b = vdotq_s32(b, vld1q_s8(x + i + 16), vld1q_s8(y + i + 16));
      c = vdotq_s32(c, vld1q_s8(x + i + 32), vld1q_s8(y + i + 32));
      d = vdotq_s32(d, vld1q_s8(x + i + 48), vld1q_s8(y + i + 48));
    }
    return vaddvq_s32(vaddq_s32(vaddq_s32(a, b), vaddq_s32(c, d)));
  }

#else
  __attribute__((target("avx512f,avx512bw,avx512vnni")))
  static int Dot(const int8_t* x, const int8_t* y) {
    auto a = _mm512_setzero_si512();
    auto b = _mm512_setzero_si512();
    auto c = _mm512_setzero_si512();
    auto d = _mm512_setzero_si512();
    for (size_t i = 0; i < kDimension; i += 256) {
      a = _mm512_dpbusd_epi32(a, _mm512_loadu_si512(x + i),
                            _mm512_loadu_si512(y + i));
      b = _mm512_dpbusd_epi32(b, _mm512_loadu_si512(x + i + 64),
                            _mm512_loadu_si512(y + i + 64));
      c = _mm512_dpbusd_epi32(c, _mm512_loadu_si512(x + i + 128),
                            _mm512_loadu_si512(y + i + 128));
      d = _mm512_dpbusd_epi32(d, _mm512_loadu_si512(x + i + 192),
                            _mm512_loadu_si512(y + i + 192));
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(
        _mm512_add_epi32(a, b), _mm512_add_epi32(c, d)));
  }
#endif

  const float* source_;
  std::vector<Quantization> rows_;
  std::vector<int8_t> codes_;
};

#if defined(__x86_64__)
class HnswL2Pruner {
 public:
  static constexpr size_t kDimension = HnswL2Kernel::kDimension;

  static bool Supported() {
    return HnswL2Kernel::Supported() || HnswL2Avx2::Supported();
  }

  struct Query {
    HnswL2Kernel::Query vnni;
    HnswL2Avx2::Query avx2;
    bool valid;
  };

  HnswL2Pruner(const float* source, size_t count) {
    if (HnswL2Kernel::Supported()) {
      vnni_ = std::make_unique<HnswL2Kernel>(source, count);
    } else {
      avx2_ = std::make_unique<HnswL2Avx2>(source, count);
    }
  }

  bool UsesVnni() const { return vnni_ != nullptr; }

  bool Matches(const float* source, size_t count) const {
    return vnni_ ? vnni_->Matches(source, count)
                 : avx2_->Matches(source, count);
  }

  void PrepareQuery(const float* source, Query& query) const {
    if (vnni_) {
      vnni_->PrepareQuery(source, query.vnni);
      query.valid = query.vnni.quantization.squared_norm >= 0;
    } else {
      avx2_->PrepareQuery(source, query.avx2);
      query.valid = query.avx2.quantization.squared_norm >= 0;
    }
  }

  bool Reject(size_t row, const Query& query, double radius) const {
    return vnni_ ? vnni_->Reject(row, query.vnni, radius)
                 : avx2_->Reject(row, query.avx2, radius);
  }

  void Prefetch(size_t row) const {
    if (vnni_) {
      vnni_->Prefetch(row);
    } else {
      avx2_->Prefetch(row);
    }
  }

  void PrefetchAvx2(size_t row) const { avx2_->Prefetch(row); }

 private:
  std::unique_ptr<HnswL2Kernel> vnni_;
  std::unique_ptr<HnswL2Avx2> avx2_;
};
#else
class HnswL2Pruner : public HnswL2Kernel {
 public:
  using HnswL2Kernel::HnswL2Kernel;
};
#endif

}  // namespace hypervec

#endif
