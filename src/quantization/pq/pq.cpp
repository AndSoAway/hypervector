/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <quantization/pq/pq.h>
#include <utils/algo/kmeans/kmeans.h>
#include <utils/distances/distances.h>
#include <utils/log/assert.h>
#include <utils/log/exception.h>
#include <utils/structures/heap.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace hypervec {

// ===========================================================================
// Anonymous helpers
// ===========================================================================

namespace {

/// Encode one vector into `code` using the encoder type chosen by the caller.
/// `scratch` must have room for ksub floats and is reused for each
/// fvec_L2sqr_ny_nearest call across the M subquantizers.
template <typename Encoder>
void EncodeOneT(const ProductQuantizer& pq, const float* x, Encoder& enc,
                float* scratch) {
  for (idx_t m = 0; m < pq.M; m++) {
    const size_t k = fvec_L2sqr_ny_nearest(
      scratch, x + m * pq.dsub, pq.GetCentroids(m, 0),
      static_cast<size_t>(pq.dsub), static_cast<size_t>(pq.ksub));
    enc.encode(static_cast<uint64_t>(k));
  }
}

/// Decode one packed code back into a d-dim float vector by concatenating
/// looked-up subcentroids.
template <typename Decoder>
void DecodeOneT(const ProductQuantizer& pq, Decoder& dec, float* x) {
  for (idx_t m = 0; m < pq.M; m++) {
    const idx_t k = static_cast<idx_t>(dec.decode());
    std::memcpy(x + m * pq.dsub, pq.GetCentroids(m, k),
                static_cast<size_t>(pq.dsub) * sizeof(float));
  }
}

/// Dispatch on nbits to one of the three encoder paths and encode a single
/// vector. Branching once outside the M loop keeps the inner loop tight.
void ComputeCodeImpl(const ProductQuantizer& pq, const float* x, uint8_t* code,
                     float* scratch) {
  if (pq.nbits == 8) {
    PQEncoder8 enc(code);
    EncodeOneT(pq, x, enc, scratch);
  } else if (pq.nbits == 16) {
    PQEncoder16 enc(code);
    EncodeOneT(pq, x, enc, scratch);
  } else {
    PQEncoderGeneric enc(code, pq.nbits);
    EncodeOneT(pq, x, enc, scratch);
  }
}

/// Dispatch on nbits and decode a single packed code.
void DecodeImpl(const ProductQuantizer& pq, const uint8_t* code, float* x) {
  if (pq.nbits == 8) {
    PQDecoder8 dec(code);
    DecodeOneT(pq, dec, x);
  } else if (pq.nbits == 16) {
    PQDecoder16 dec(code);
    DecodeOneT(pq, dec, x);
  } else {
    PQDecoderGeneric dec(code, pq.nbits);
    DecodeOneT(pq, dec, x);
  }
}

}  // namespace

// ===========================================================================
// Construction & validation
// ===========================================================================

ProductQuantizer::ProductQuantizer(idx_t d, idx_t M, int nbits)
  : d(d), M(M), nbits(nbits) {
  SetDerivedValues();
}

void ProductQuantizer::SetDerivedValues() {
  HYPERVEC_THROW_IF_NOT_FMT(M > 0, "ProductQuantizer: M must be > 0, got %ld",
                            static_cast<long>(M));
  HYPERVEC_THROW_IF_NOT_FMT(d > 0, "ProductQuantizer: d must be > 0, got %ld",
                            static_cast<long>(d));
  HYPERVEC_THROW_IF_NOT_FMT(
    d % M == 0,
    "ProductQuantizer: d (%ld) must be divisible by M (%ld)",
    static_cast<long>(d), static_cast<long>(M));
  HYPERVEC_THROW_IF_NOT_FMT(
    nbits >= 1 && nbits <= HYPERVEC_PQ_MAX_NBITS,
    "ProductQuantizer: nbits (%d) must be in [1, %d]", nbits,
    HYPERVEC_PQ_MAX_NBITS);

  dsub = d / M;
  ksub = static_cast<idx_t>(1) << nbits;
  code_size =
    (static_cast<size_t>(M) * static_cast<size_t>(nbits) + 7) / 8;
  centroids.resize(static_cast<size_t>(M) * ksub * dsub);
  // Note: is_trained is intentionally NOT reset here. Constructor sets it
  // false; Train() sets it true; deserialization sets it true after the
  // centroid table is loaded.
}

// ===========================================================================
// Training
// ===========================================================================

void ProductQuantizer::Train(idx_t n, const float* x,
                             const PQParameters& params) {
  HYPERVEC_THROW_IF_NOT_FMT(n >= ksub,
                            "ProductQuantizer::Train: need at least ksub=%ld "
                            "training vectors, got %ld "
                            "(consider lowering nbits or providing more data)",
                            static_cast<long>(ksub), static_cast<long>(n));
  HYPERVEC_THROW_IF_NOT_FMT(
      params.niter > 0, "ProductQuantizer::Train: niter must be > 0, got %d",
      params.niter);
  HYPERVEC_THROW_IF_NOT_FMT(
      params.nredo > 0, "ProductQuantizer::Train: nredo must be > 0, got %d",
      params.nredo);
  HYPERVEC_THROW_IF_NOT_FMT(
      params.max_points_per_centroid >= 0,
      "ProductQuantizer::Train: max_points_per_centroid must be non-negative, "
      "got %d",
      params.max_points_per_centroid);

  idx_t training_count = n;
  if (params.max_points_per_centroid > 0) {
    const size_t training_limit =
        mul_no_overflow(static_cast<size_t>(ksub),
                        static_cast<size_t>(params.max_points_per_centroid),
                        "ProductQuantizer training sample limit");
    HYPERVEC_THROW_IF_NOT_MSG(
        training_limit <=
            static_cast<size_t>((std::numeric_limits<idx_t>::max)()),
        "ProductQuantizer training sample limit exceeds idx_t");
    training_count = std::min(n, static_cast<idx_t>(training_limit));
  }
  const std::vector<idx_t> training_rows =
      training_count < n
          ? SampleKMeansTrainingRows(n, training_count, params.seed)
          : std::vector<idx_t>{};

  // Subquantizers are independent — train them in parallel. Each thread
  // needs its own sampled slice buffer to hold one subspace contiguously.
  // Do not create more workers than subquantizers: idle OpenMP workers would
  // still allocate the full scratch buffer.
  std::vector<std::pair<int, std::exception_ptr>> exceptions;
#ifdef _OPENMP
  const int max_threads = omp_get_max_threads();
  const int worker_count =
      static_cast<idx_t>(max_threads) < M ? max_threads : static_cast<int>(M);
#else
  const int worker_count = 1;
#endif

#pragma omp parallel num_threads(worker_count)
  {
    std::vector<float> xslice(static_cast<size_t>(training_count) * dsub);
    KMeansParameters kp;
    kp.niter = params.niter;
    kp.nredo = params.nredo;
    kp.verbose = params.verbose;
    kp.metric = kMetricL2;  // T1 scope: L2 only
    kp.max_points_per_centroid = 0;  // sampling already happened above

#pragma omp for
    for (idx_t m = 0; m < M; m++) {
      try {
        // Gather subvector m of every training vector into a contiguous
        // (n, dsub) matrix.
        for (idx_t i = 0; i < training_count; i++) {
          const idx_t source_row =
              training_rows.empty() ? i : training_rows[static_cast<size_t>(i)];
          std::memcpy(xslice.data() + i * dsub, x + source_row * d + m * dsub,
                      static_cast<size_t>(dsub) * sizeof(float));
        }

        // Independent seed per subquantizer keeps the training reproducible
        // while preventing the same starting permutation across all m.
        // Each worker needs its own parameters: mutating the shared kp.seed
        // races with other workers initializing their k-means runs.
        KMeansParameters subquantizer_parameters = kp;
        subquantizer_parameters.seed = params.seed + static_cast<int>(m);

        if (params.verbose) {
#ifdef _OPENMP
          // Verbose stderr from multiple threads gets interleaved; serialise.
#pragma omp critical
#endif
          {
            std::fprintf(stderr,
                         "PQ training subquantizer %ld/%ld (dsub=%ld, "
                         "ksub=%ld, training_n=%ld, input_n=%ld)\n",
                         static_cast<long>(m + 1), static_cast<long>(M),
                         static_cast<long>(dsub), static_cast<long>(ksub),
                         static_cast<long>(training_count),
                         static_cast<long>(n));
          }
        }

        RunKMeans(training_count, xslice.data(), dsub, ksub, GetCentroids(m, 0),
                  subquantizer_parameters);
      } catch (...) {
#pragma omp critical
        exceptions.emplace_back(static_cast<int>(m), std::current_exception());
      }
    }
  }

  handleExceptions(exceptions);
  is_trained = true;
}

// ===========================================================================
// Encode / Decode
// ===========================================================================

void ProductQuantizer::ComputeCode(const float* x, uint8_t* code) const {
  HYPERVEC_THROW_IF_NOT(is_trained);
  std::vector<float> scratch(static_cast<size_t>(ksub));
  ComputeCodeImpl(*this, x, code, scratch.data());
}

void ProductQuantizer::ComputeCodes(idx_t n, const float* x,
                                    uint8_t* codes) const {
  HYPERVEC_THROW_IF_NOT(is_trained);
  if (n == 0) {
    return;
  }

  std::vector<std::pair<int, std::exception_ptr>> exceptions;

#pragma omp parallel if (n > 1)
  {
    std::vector<float> scratch(static_cast<size_t>(ksub));

#pragma omp for
    for (idx_t i = 0; i < n; i++) {
      try {
        ComputeCodeImpl(*this, x + i * d, codes + i * code_size, scratch.data());
      } catch (...) {
#pragma omp critical
        exceptions.emplace_back(static_cast<int>(i), std::current_exception());
      }
    }
  }

  handleExceptions(exceptions);
}

void ProductQuantizer::Decode(const uint8_t* code, float* x) const {
  HYPERVEC_THROW_IF_NOT(is_trained);
  DecodeImpl(*this, code, x);
}

void ProductQuantizer::DecodeBatch(idx_t n, const uint8_t* codes,
                                   float* x) const {
  HYPERVEC_THROW_IF_NOT(is_trained);
#pragma omp parallel for if (n > 1)
  for (idx_t i = 0; i < n; i++) {
    DecodeImpl(*this, codes + i * code_size, x + i * d);
  }
}

// ===========================================================================
// ADC distance tables
// ===========================================================================

void ProductQuantizer::ComputeDistanceTable(const float* x,
                                            float* dis_table) const {
  HYPERVEC_THROW_IF_NOT(is_trained);
  // Per subquantizer m: dis_table[m*ksub..(m+1)*ksub) holds the L2² distances
  // from x's m-th subvector to all ksub centroids of subquantizer m.
  for (idx_t m = 0; m < M; m++) {
    fvec_L2sqr_ny(dis_table + m * ksub, x + m * dsub, GetCentroids(m, 0),
                  static_cast<size_t>(dsub), static_cast<size_t>(ksub));
  }
}

void ProductQuantizer::ComputeDistanceTables(idx_t nx, const float* x,
                                             float* dis_tables) const {
  HYPERVEC_THROW_IF_NOT(is_trained);
  const size_t table_sz = static_cast<size_t>(M) * ksub;
#pragma omp parallel for if (nx > 1)
  for (idx_t i = 0; i < nx; i++) {
    ComputeDistanceTable(x + i * d, dis_tables + i * table_sz);
  }
}

// ===========================================================================
// Brute-force PQ search (L2)
// ===========================================================================

namespace {

template <int Bits>
float ApplySpecializedTable(const ProductQuantizer& pq, const float* table,
                            const uint8_t* code) {
  constexpr size_t kStride = size_t{1} << Bits;
  const auto lookup = [&](size_t m) {
    size_t value;
    if constexpr (Bits == 4) {
      value = (code[m / 2] >> ((m % 2) * 4)) & 15U;
    } else if constexpr (Bits == 8) {
      value = code[m];
    } else {
      value = static_cast<size_t>(code[m * 2]) |
              (static_cast<size_t>(code[m * 2 + 1]) << 8);
    }
    return table[m * kStride + value];
  };
  // Independent accumulators shorten the reduction dependency chain without
  // changing the code layout or requiring gathers on scattered table entries.
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  size_t m = 0;
  const size_t count = static_cast<size_t>(pq.M);
  for (; m + 4 <= count; m += 4) {
    s0 += lookup(m);
    s1 += lookup(m + 1);
    s2 += lookup(m + 2);
    s3 += lookup(m + 3);
  }
  float sum = (s0 + s1) + (s2 + s3);
  for (; m < count; ++m) sum += lookup(m);
  return sum;
}

float ApplyGenericTable(const ProductQuantizer& pq, const float* dis_table,
                        const uint8_t* code) {
  float dis = 0.0f;
  PQDecoderGeneric dec(code, pq.nbits);
  for (idx_t m = 0; m < pq.M; m++) {
    const idx_t k = static_cast<idx_t>(dec.decode());
    dis += dis_table[m * pq.ksub + k];
  }
  return dis;
}

}  // namespace

#if defined(__x86_64__)
/// 8-lane AVX2 gather kernel for nbits==8 packed codes: identical LUT
/// semantics to the per-code kernel, only the summation order changes
/// (vertical per-lane adds instead of four serial accumulators).
[[gnu::target("avx2")]] size_t ApplyTableBatchAvx2(
    const float* table, const uint8_t* codes, size_t count, size_t code_size,
    size_t m_count, size_t ksub, float* out) {
  size_t base = 0;
  for (; base + 8 <= count; base += 8) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t m = 0; m < m_count; ++m) {
      alignas(32) uint32_t idx[8];
      for (size_t c = 0; c < 8; ++c) {
        idx[c] = codes[(base + c) * code_size + m];
      }
      const __m256i vi =
          _mm256_load_si256(reinterpret_cast<const __m256i*>(idx));
      const __m256 vals = _mm256_i32gather_ps(table + m * ksub, vi, 4);
      acc = _mm256_add_ps(acc, vals);
    }
    _mm256_storeu_ps(out + base, acc);
  }
  return base;
}

/// Subquantizer-lane kernel for nbits==8 codes with M >= 16. Each code row
/// loads once per 16-subquantizer block as one 128-bit load (code bytes stay
/// in registers while the block iterates), and gathers address the LUT with
/// lanes over subquantizers — four codes ride scalar lanes around the
/// gathers. The codes-as-lanes kernel above instead re-reads one strided
/// byte per code per subquantizer, which dominated the scan cost.
[[gnu::target("avx2")]] inline float HorizontalSumAvx2(const __m256 v) {
  const __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(v),
                               _mm256_extractf128_ps(v, 1));
  const __m128 v0 = _mm_shuffle_ps(v4, v4, _MM_SHUFFLE(0, 0, 3, 2));
  const __m128 v1 = _mm_add_ps(v4, v0);
  const __m128 v2 = _mm_shuffle_ps(v1, v1, _MM_SHUFFLE(0, 0, 0, 1));
  return _mm_cvtss_f32(_mm_add_ps(v1, v2));
}

[[gnu::target("avx2")]] size_t ApplyTableBatchSubqAvx2(
    const float* table, const uint8_t* codes, size_t count, size_t code_size,
    size_t m_count, size_t ksub, float* out) {
  const __m256i vksub = _mm256_set1_epi32(static_cast<int>(ksub));
  const __m256i lane_offsets = _mm256_mullo_epi32(
      _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), vksub);
  const size_t blocks = m_count / 16;
  const size_t leftover = m_count - blocks * 16;

  size_t base = 0;
  for (; base + 4 <= count; base += 4) {
    __m256 partial[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                         _mm256_setzero_ps(), _mm256_setzero_ps()};
    const float* tab = table;
    for (size_t block = 0; block < blocks; ++block) {
      const size_t m = block * 16;
      __m128i row[4];
      for (size_t j = 0; j < 4; ++j) {
        row[j] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
            codes + (base + j) * code_size + m));
      }
      for (size_t half = 0; half < 2; ++half) {
        for (size_t j = 0; j < 4; ++j) {
          const __m128i bytes =
              half == 0 ? row[j]
                       : _mm_unpackhi_epi64(row[j], _mm_setzero_si128());
          const __m256i idx = _mm256_add_epi32(_mm256_cvtepu8_epi32(bytes),
                                                lane_offsets);
          partial[j] = _mm256_add_ps(
              partial[j], _mm256_i32gather_ps(tab, idx, 4));
        }
        tab += ksub * 8;
      }
    }
    float acc[4];
    for (size_t j = 0; j < 4; ++j) {
      acc[j] = HorizontalSumAvx2(partial[j]);
    }
    if (leftover != 0) {
      const size_t m = blocks * 16;
      for (size_t j = 0; j < 4; ++j) {
        const uint8_t* row_bytes = codes + (base + j) * code_size + m;
        const float* tail_table = table + m * ksub;
        float sum = 0.0F;
        for (size_t u = 0; u < leftover; ++u) {
          sum += tail_table[u * ksub + row_bytes[u]];
        }
        acc[j] += sum;
      }
    }
    for (size_t j = 0; j < 4; ++j) {
      out[base + j] = acc[j];
    }
  }
  return base;
}
#endif  // __x86_64__

auto ProductQuantizer::GetDistanceKernel() const -> DistanceKernel {
  switch (nbits) {
    case 4:
      return ApplySpecializedTable<4>;
    case 8:
      return ApplySpecializedTable<8>;
    case 16:
      return ApplySpecializedTable<16>;
    default:
      return ApplyGenericTable;
  }
}

float ProductQuantizer::ApplyDistanceTable(const float* dis_table,
                                           const uint8_t* code) const {
  return GetDistanceKernel()(*this, dis_table, code);
}

void ProductQuantizer::ApplyDistanceTableBatch(const float* dis_table,
                                               const uint8_t* codes,
                                               size_t count,
                                               float* distances) const {
#if defined(__x86_64__)
  if (nbits == 8 && count >= 4 && __builtin_cpu_supports("avx2")) {
    size_t done = 0;
    if (static_cast<size_t>(M) >= 16) {
      // Subquantizer-lane kernel: one 128-bit row load per code per 16
      // subquantizers replaces the strided per-subquantizer byte staging.
      done = ApplyTableBatchSubqAvx2(dis_table, codes, count, code_size,
                                    static_cast<size_t>(M),
                                    static_cast<size_t>(ksub), distances);
    } else if (count >= 8) {
      done = ApplyTableBatchAvx2(dis_table, codes, count, code_size,
                                 static_cast<size_t>(M),
                                 static_cast<size_t>(ksub), distances);
    }
    for (size_t i = done; i < count; ++i) {
      distances[i] = ApplyDistanceTable(dis_table, codes + i * code_size);
    }
    return;
  }
#endif
  const DistanceKernel kernel = GetDistanceKernel();
  for (size_t i = 0; i < count; ++i) {
    distances[i] = kernel(*this, dis_table, codes + i * code_size);
  }
}

void ProductQuantizer::SearchL2(idx_t nx, const float* x, idx_t ncodes,
                                const uint8_t* codes, idx_t k,
                                float* distances, idx_t* labels) const {
  HYPERVEC_THROW_IF_NOT(is_trained);
  HYPERVEC_THROW_IF_NOT_MSG(
      nx >= 0, "ProductQuantizer::SearchL2: nx must be non-negative");
  HYPERVEC_THROW_IF_NOT_MSG(
      ncodes >= 0, "ProductQuantizer::SearchL2: ncodes must be non-negative");
  HYPERVEC_THROW_IF_NOT_MSG(k > 0,
                            "ProductQuantizer::SearchL2: k must be positive");
  (void)mul_no_overflow(static_cast<size_t>(nx), static_cast<size_t>(k),
                        "ProductQuantizer::SearchL2 output size");
  (void)mul_no_overflow(static_cast<size_t>(nx), static_cast<size_t>(d),
                        "ProductQuantizer::SearchL2 input size");
  (void)mul_no_overflow(static_cast<size_t>(ncodes), code_size,
                        "ProductQuantizer::SearchL2 code size");
  if (nx == 0) {
    return;
  }
  HYPERVEC_THROW_IF_NOT_MSG(x != nullptr,
                            "ProductQuantizer::SearchL2: x must not be null");
  HYPERVEC_THROW_IF_NOT_MSG(
      distances != nullptr,
      "ProductQuantizer::SearchL2: distances must not be null");
  HYPERVEC_THROW_IF_NOT_MSG(
      labels != nullptr, "ProductQuantizer::SearchL2: labels must not be null");
  HYPERVEC_THROW_IF_NOT_MSG(
      ncodes == 0 || codes != nullptr,
      "ProductQuantizer::SearchL2: codes must not be null when ncodes is "
      "positive");

  const size_t table_sz = static_cast<size_t>(M) * ksub;

  const auto distance_kernel = GetDistanceKernel();
#pragma omp parallel
  {
    std::vector<float> dis_table(table_sz);

#pragma omp for
    for (idx_t qi = 0; qi < nx; qi++) {
      ComputeDistanceTable(x + qi * d, dis_table.data());

      float* heap_dis = distances + qi * k;
      idx_t* heap_ids = labels + qi * k;
      heap_heapify<CMax<float, idx_t>>(k, heap_dis, heap_ids);

      float threshold = heap_dis[0];
      for (idx_t j = 0; j < ncodes; j++) {
        const float dis =
            distance_kernel(*this, dis_table.data(), codes + j * code_size);
        if (CMax<float, idx_t>::cmp(threshold, dis)) {
          heap_replace_top<CMax<float, idx_t>>(k, heap_dis, heap_ids, dis, j);
          threshold = heap_dis[0];
        }
      }

      heap_reorder<CMax<float, idx_t>>(k, heap_dis, heap_ids);
    }
  }
}

}  // namespace hypervec
