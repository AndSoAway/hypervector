#pragma once

#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__)

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace hypervec {

// The quantized data supplies a bound only. Candidates that can affect the
// traversal or result heap keep their original FP32 distances.
class HnswL2Avx2 {
 public:
  static constexpr size_t kDimension = 1024;

  static bool Supported() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  }

  struct Quantization {
    double scale = 0;
    double error = 0;
    int squared_norm = -1;
    int sum = 0;
  };

  struct Query {
    alignas(32) uint8_t codes[kDimension];
    Quantization quantization;
  };

  HnswL2Avx2(const float* source, size_t count)
      : source_(source),
        rows_(count),
        codes_(new uint8_t[count * kDimension]) {
#pragma omp parallel for schedule(static)
    for (size_t row = 0; row < count; ++row) {
      const size_t offset = row * kDimension;
      rows_[row] = Quantize<63, 0>(source + offset, codes_.get() + offset);
    }
  }

  bool Matches(const float* source, size_t count) const {
    return source == source_ && count == rows_.size();
  }

  static void PrepareQuery(const float* query, Query& prepared) {
    prepared.quantization = Quantize<127, 127>(query, prepared.codes);
  }

  void Prefetch(size_t row) const {
    __builtin_prefetch(&rows_[row]);
    const uint8_t* code = codes_.get() + row * kDimension;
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
    const double x_norm = x.squared_norm * x.scale * x.scale;
    const double y_norm = y.squared_norm * y.scale * y.scale;
    const int dot = Dot(query.codes, codes_.get() + row * kDimension)
                    - 127 * y.sum;
    const double distance = x_norm + y_norm - 2 * dot * x.scale * y.scale;
    const double inflated = radius + x.error + y.error;
    return distance > inflated * inflated + 1e-12 * (x_norm + y_norm);
  }

 private:
  template <int Limit, int Bias>
  __attribute__((target("avx2,fma")))
  static Quantization Quantize(const float* source, uint8_t* output) {
    float maximum = 0;
    for (size_t i = 0; i < kDimension; ++i) {
      const float value = std::abs(source[i]);
      if (!(value <= 1.0e15f)) {
        return {};
      }
      maximum = std::max(maximum, value);
    }
    const float scale = std::max(maximum / Limit, 1.0e-20f);
    const __m256 scale_v = _mm256_set1_ps(scale);
    const __m256 inverse = _mm256_set1_ps(1.0f / scale);
    __m256i norm = _mm256_setzero_si256();
    __m256i sum = _mm256_setzero_si256();
    __m256 error = _mm256_setzero_ps();
    for (size_t i = 0; i < kDimension; i += 8) {
      const __m256 value = _mm256_loadu_ps(source + i);
      const __m256i code = _mm256_cvtps_epi32(_mm256_round_ps(
          _mm256_mul_ps(value, inverse), _MM_FROUND_TO_NEAREST_INT |
                                             _MM_FROUND_NO_EXC));
      const __m256 residual =
          _mm256_fnmadd_ps(_mm256_cvtepi32_ps(code), scale_v, value);
      error = _mm256_fmadd_ps(residual, residual, error);
      norm = _mm256_add_epi32(norm, _mm256_mullo_epi32(code, code));
      sum = _mm256_add_epi32(sum, code);
      const __m256i biased = _mm256_add_epi32(code, _mm256_set1_epi32(Bias));
      __m128i packed = _mm_packs_epi32(_mm256_castsi256_si128(biased),
                                      _mm256_extracti128_si256(biased, 1));
      packed = Bias == 0 ? _mm_packs_epi16(packed, packed)
                         : _mm_packus_epi16(packed, packed);
      _mm_storel_epi64(reinterpret_cast<__m128i*>(output + i), packed);
    }
    float residuals[8];
    _mm256_storeu_ps(residuals, error);
    double error_squared = 0;
    for (float residual : residuals) {
      error_squared += residual;
    }
    // Inflate the FP32 residual norm for rounding and subnormal underflow.
    return {scale, 1.0001 * std::sqrt(error_squared) + 1.0e-17,
            Sum(norm), Sum(sum)};
  }

  __attribute__((target("avx2")))
  static int Sum(__m256i value) {
    int32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), value);
    int total = 0;
    for (int32_t lane : lanes) {
      total += lane;
    }
    return total;
  }

  __attribute__((target("avx2")))
  static __m256i Pair(const uint8_t* q, const uint8_t* v) {
    return _mm256_maddubs_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v)));
  }

  __attribute__((target("avx2")))
  static int Dot(const uint8_t* x, const uint8_t* y) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a = _mm256_setzero_si256();
    __m256i b = _mm256_setzero_si256();
    // Query codes are unsigned [0,254] and row codes are signed [-63,63].
    // Two products sum to at most 32004 in magnitude, before widening.
    for (size_t i = 0; i < kDimension; i += 64) {
      a = _mm256_add_epi32(a, _mm256_madd_epi16(Pair(x + i, y + i), ones));
      b = _mm256_add_epi32(
          b, _mm256_madd_epi16(Pair(x + i + 32, y + i + 32), ones));
    }
    return Sum(_mm256_add_epi32(a, b));
  }

  const float* source_;
  std::vector<Quantization> rows_;
  std::unique_ptr<uint8_t[]> codes_;
};

}  // namespace hypervec

#endif
