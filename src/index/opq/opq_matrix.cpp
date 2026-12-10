/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <omp.h>
#include <quantization/pq/index_ivfpq.h>
#include <index/opq/opq_matrix.h>
#include <utils/algo/kmeans/kmeans.h>
#include <utils/log/assert.h>
#include <utils/structures/heap.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include <utils/structures/random.h>

#if defined(__linux__)
#include <unistd.h>
#endif

#ifndef FINTEGER
#define FINTEGER int
#endif

extern "C" {

void sgesvd_(const char* jobu, const char* jobvt, const FINTEGER* m,
             const FINTEGER* n, float* a, const FINTEGER* lda, float* s,
             float* u, const FINTEGER* ldu, float* vt, const FINTEGER* ldvt,
             float* work, const FINTEGER* lwork, FINTEGER* info);
}

namespace hypervec {
namespace {
std::vector<idx_t> SampleOPQTrainingRows(idx_t count, idx_t sample_count,
                                            int seed) {
  HYPERVEC_THROW_IF_NOT_MSG(count >= 0,
                            "KMeans sample count must be non-negative");
  HYPERVEC_THROW_IF_NOT_MSG(sample_count >= 0 && sample_count <= count,
                            "KMeans sample size must be in [0, input count]");

  std::vector<idx_t> rows(static_cast<size_t>(sample_count));
  for (idx_t i = 0; i < sample_count; ++i) {
    rows[static_cast<size_t>(i)] = i;
  }

  RandomGenerator random(seed);
  for (idx_t i = sample_count; i < count; ++i) {
    const uint64_t position = static_cast<uint64_t>(random.rand_int64()) %
                              (static_cast<uint64_t>(i) + 1U);
    if (position < static_cast<uint64_t>(sample_count)) {
      rows[static_cast<size_t>(position)] = i;
    }
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}
using OPQDistanceKernel = float (*)(const ProductQuantizer&, const float*, const uint8_t*);
float ApplyOPQDistance(const ProductQuantizer& pq, const float* table, const uint8_t* code) {
  return pq.ApplyDistanceTable(table, code);
}

size_t CheckedElementCount(idx_t rows, idx_t columns, const char* context) {
  HYPERVEC_THROW_IF_NOT_FMT(rows >= 0, "%s: row count must be non-negative",
                            context);
  HYPERVEC_THROW_IF_NOT_FMT(columns > 0, "%s: dimension must be positive",
                            context);
  return mul_no_overflow(static_cast<size_t>(rows),
                         static_cast<size_t>(columns), context);
}

void ValidateTrainingInput(idx_t n, idx_t dimension, const float* x) {
  HYPERVEC_THROW_IF_NOT_MSG(n > 0, "OPQMatrix::Train: n must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(x != nullptr,
                            "OPQMatrix::Train: input must not be null");
  const size_t count = CheckedElementCount(n, dimension, "OPQ training data");
  for (size_t i = 0; i < count; ++i) {
    HYPERVEC_THROW_IF_NOT_FMT(
        std::isfinite(x[i]),
        "OPQMatrix::Train: input contains a non-finite value at offset %zu", i);
  }
}

std::vector<float> IdentityMatrix(idx_t dimension) {
  const size_t count =
      CheckedElementCount(dimension, dimension, "OPQ identity matrix");
  std::vector<float> identity(count, 0.0F);
  for (idx_t i = 0; i < dimension; ++i) {
    identity[i * dimension + i] = 1.0F;
  }
  return identity;
}

/** Solve min_R ||R*x - target|| with R constrained to be orthogonal.
 *
 * The target-original cross-covariance C is decomposed as U*S*V^T and the
 * minimizer is R = U*V^T. LAPACK receives C in column-major layout.
 */
std::vector<float> SolveOrthogonalProcrustes(idx_t n, idx_t dimension,
                                             const float* x,
                                             const float* target) {
  HYPERVEC_THROW_IF_NOT_MSG(
      dimension <= static_cast<idx_t>((std::numeric_limits<FINTEGER>::max)()),
      "OPQMatrix::Train: dimension exceeds the LAPACK integer range");
  const size_t matrix_size =
      CheckedElementCount(dimension, dimension, "OPQ covariance matrix");
  std::vector<float> covariance(matrix_size);
  const double scale = 1.0 / static_cast<double>(n);
#pragma omp parallel for if (n >= 256 && dimension >= 64) \
    num_threads(std::min(32, omp_get_max_threads())) schedule(static)
  for (idx_t row = 0; row < dimension; ++row) {
    for (idx_t column = 0; column < dimension; ++column) {
      double sum = 0.0;
      for (idx_t i = 0; i < n; ++i) {
        sum += static_cast<double>(target[i * dimension + row]) *
               x[i * dimension + column];
      }
      covariance[row + column * dimension] = static_cast<float>(sum * scale);
    }
  }

  const FINTEGER lapack_dimension = static_cast<FINTEGER>(dimension);
  const char all_vectors = 'A';
  std::vector<float> singular_values(static_cast<size_t>(dimension));
  std::vector<float> left(matrix_size);
  std::vector<float> right_transposed(matrix_size);
  float workspace_query = 0.0F;
  const FINTEGER query_size = -1;
  FINTEGER info = 0;
  std::vector<float> covariance_copy = covariance;
  sgesvd_(&all_vectors, &all_vectors, &lapack_dimension, &lapack_dimension,
          covariance_copy.data(), &lapack_dimension, singular_values.data(),
          left.data(), &lapack_dimension, right_transposed.data(),
          &lapack_dimension, &workspace_query, &query_size, &info);
  HYPERVEC_THROW_IF_NOT_FMT(
      info == 0,
      "OPQMatrix::Train: LAPACK workspace query failed with %" PRId64,
      static_cast<int64_t>(info));
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(workspace_query) && workspace_query >= 1.0F &&
          static_cast<double>(workspace_query) <=
              static_cast<double>((std::numeric_limits<FINTEGER>::max)()),
      "OPQMatrix::Train: LAPACK returned an invalid workspace size");

  const FINTEGER workspace_size =
      static_cast<FINTEGER>(std::ceil(workspace_query));
  std::vector<float> workspace(static_cast<size_t>(workspace_size));
  covariance_copy = covariance;
  info = 0;
  sgesvd_(&all_vectors, &all_vectors, &lapack_dimension, &lapack_dimension,
          covariance_copy.data(), &lapack_dimension, singular_values.data(),
          left.data(), &lapack_dimension, right_transposed.data(),
          &lapack_dimension, workspace.data(), &workspace_size, &info);
  HYPERVEC_THROW_IF_NOT_FMT(
      info == 0,
      "OPQMatrix::Train: LAPACK SVD failed to converge with %" PRId64,
      static_cast<int64_t>(info));

  std::vector<float> rotation(matrix_size);
  for (idx_t row = 0; row < dimension; ++row) {
    for (idx_t column = 0; column < dimension; ++column) {
      double value = 0.0;
      for (idx_t k = 0; k < dimension; ++k) {
        value += static_cast<double>(left[row + k * dimension]) *
                 right_transposed[k + column * dimension];
      }
      rotation[row * dimension + column] = static_cast<float>(value);
    }
  }
  return rotation;
}

}  // namespace

OPQMatrix::OPQMatrix(idx_t dimension, idx_t subquantizer_count, int nbits)
    : LinearTransform(dimension, dimension),
      subquantizer_count(subquantizer_count),
      nbits(nbits) {
  HYPERVEC_THROW_IF_NOT_MSG(subquantizer_count > 0,
                            "OPQMatrix: subquantizer_count must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      dimension % subquantizer_count == 0,
      "OPQMatrix: dimension must be divisible by subquantizer_count");
  HYPERVEC_THROW_IF_NOT_FMT(nbits >= 1 && nbits <= HYPERVEC_PQ_MAX_NBITS,
                            "OPQMatrix: nbits must be in [1, %d]",
                            HYPERVEC_PQ_MAX_NBITS);
  parameters.max_training_rows =
      std::max(parameters.max_training_rows, idx_t{1} << nbits);
}

bool OPQMatrix::RequiresTraining() const { return true; }

void OPQMatrix::Train(idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT_MSG(parameters.iterations > 0,
                            "OPQMatrix::Train: iterations must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      parameters.max_training_rows >= 0,
      "OPQMatrix::Train: max_training_rows must be non-negative");
  ValidateTrainingInput(n, d_in, x);

  const idx_t training_count = parameters.max_training_rows == 0
                                   ? n
                                   : std::min(n, parameters.max_training_rows);
  std::vector<float> sampled;
  if (training_count < n) {
    const auto rows = SampleOPQTrainingRows(n, training_count,
                                               parameters.pq_parameters.seed);
    sampled.resize(CheckedElementCount(training_count, d_in, "OPQ sample"));
    for (idx_t row = 0; row < training_count; ++row) {
      std::copy_n(x + rows[static_cast<size_t>(row)] * d_in, d_in,
                  sampled.data() + row * d_in);
    }
    x = sampled.data();
  }

  LinearTransform candidate(d_in, d_out);
  candidate.SetTransform(IdentityMatrix(d_in), {}, true);
  const size_t data_size =
      CheckedElementCount(training_count, d_in, "OPQ training data");
  std::vector<float> rotated(data_size);
  std::vector<float> reconstructed(data_size);

  for (int iteration = 0; iteration < parameters.iterations; ++iteration) {
    candidate.Apply(training_count, x, rotated.data());
    ProductQuantizer pq(d_in, subquantizer_count, nbits);
    pq.Train(training_count, rotated.data(), parameters.pq_parameters);

    const size_t code_count = mul_no_overflow(
        static_cast<size_t>(training_count), pq.code_size, "OPQ PQ codes");
    std::vector<uint8_t> codes(code_count);
    pq.ComputeCodes(training_count, rotated.data(), codes.data());
    pq.DecodeBatch(training_count, codes.data(), reconstructed.data());

    candidate.SetTransform(SolveOrthogonalProcrustes(training_count, d_in, x,
                                                     reconstructed.data()),
                           {}, true);
  }

  SetTransform(std::move(candidate.matrix), {}, true);
}

// OPQ-only search. Keep storage, training, routing and persistence in
// the existing types; none of these kernels changes a shared scanner ABI.
namespace {

template <size_t Rows>
void ApplyRows(const float* matrix, const float* x,
               size_t width, float* output) {
  double sums[Rows]{};
  for (size_t j = 0; j < width; ++j) {
    const double value = x[j];
    for (size_t r = 0; r < Rows; ++r) {
      sums[r] += static_cast<double>(matrix[r * width + j]) * value;
    }
  }
  for (size_t r = 0; r < Rows; ++r) output[r] = static_cast<float>(sums[r]);
}

// ADC makes one irregular read per subtable. A compact bound is useful when
// the full LUT no longer fits in the private first-level data cache.
// Some Linux/libc combinations report 0; the fallback only picks a kernel,
// never changes an ADC score or which postings are visited.
inline size_t ByteScanL1Budget() {
#if defined(_SC_LEVEL1_DCACHE_SIZE)
  static const long bytes = sysconf(_SC_LEVEL1_DCACHE_SIZE);
  if (bytes > 0) return static_cast<size_t>(bytes);
#endif
  return 64 * 1024;
}

// Leave headroom for codes, output and the other working data in the private L2.
inline size_t PrivateTableBudget() {
#if defined(_SC_LEVEL2_CACHE_SIZE)
  static const long l2_bytes = sysconf(_SC_LEVEL2_CACHE_SIZE);
  if (l2_bytes > 0) return static_cast<size_t>(l2_bytes) / 2;
#endif
  return 128 * 1024;
}

// Use each subtable for four consecutive rows before moving
// on. Keep the scalar kernel's accumulation order, including partial groups.
void ScanFourByteCodes(const float* table, const uint8_t* codes,
                       size_t m_count, float* out) {
  float sums[4][4]{};
  const size_t aligned = m_count - m_count % 4;
  for (size_t m = 0; m < aligned; m += 4) {
    for (size_t lane = 0; lane < 4; ++lane) {
      const float* subtable = table + (m + lane) * 256;
      for (size_t row = 0; row < 4; ++row) {
        sums[row][lane] += subtable[codes[row * m_count + m + lane]];
      }
    }
  }
  for (size_t row = 0; row < 4; ++row) {
    const auto& s = sums[row];
    float score = (s[0] + s[1]) + (s[2] + s[3]);
    for (size_t m = aligned; m < m_count; ++m) {
      score += table[m * 256 + codes[row * m_count + m]];
    }
    out[row] = score;
  }
}

// Reuse a small strip of the float lookup table across adjacent codes.
// Keep exactly the four sums and the tail order of ApplySpecializedTable<8>.
void ScanByteCodesTiled(const float* table, const uint8_t* codes,
                        size_t rows, size_t m_count, float* out) {
  constexpr size_t kRows = 64;
  constexpr size_t kStrip = 16;
  const size_t aligned = m_count - m_count % 4;
  for (size_t base = 0; base < rows; base += kRows) {
    const size_t count = std::min(kRows, rows - base);
    float sums[kRows][4]{};
    for (size_t start = 0; start < aligned; start += kStrip) {
      const size_t end = std::min(aligned, start + kStrip);
      for (size_t r = 0; r < count; ++r) {
        const uint8_t* code = codes + (base + r) * m_count;
        for (size_t m = start; m < end; m += 4) {
          for (size_t lane = 0; lane < 4; ++lane) {
            sums[r][lane] += table[(m + lane) * 256 + code[m + lane]];
          }
        }
      }
    }
    for (size_t r = 0; r < count; ++r) {
      const uint8_t* code = codes + (base + r) * m_count;
      float sum = (sums[r][0] + sums[r][1]) + (sums[r][2] + sums[r][3]);
      for (size_t m = aligned; m < m_count; ++m) sum += table[m * 256 + code[m]];
      out[base + r] = sum;
    }
  }
}

void ScanExactByteCodes(const ProductQuantizer& pq, const float* table,
                                   const uint8_t* codes, size_t rows,
                                   float* scores) {
  const auto m = static_cast<size_t>(pq.M);
  if (rows >= 64 && m > PrivateTableBudget() / (256 * sizeof(float))) {
    ScanByteCodesTiled(table, codes, rows, m, scores);
    return;
  }
  size_t i = 0;
  for (; rows - i >= 4; i += 4) {
    ScanFourByteCodes(table, codes + i * m, m, scores + i);
  }
  if (i == rows) return;
  const auto kernel = &ApplyOPQDistance;
  for (; i < rows; ++i) {
    scores[i] = kernel(pq, table, codes + i * m);
  }
}

// Only non-residual lists share the same table across all probes.
// One scanner belongs to exactly one caller or one batch worker.
class RoutedScan {
 public:
  explicit RoutedScan(const ProductQuantizer& pq)
      : pq_(pq), distance_kernel_(&ApplyOPQDistance),
        table_size_(mul_no_overflow(static_cast<size_t>(pq.M),
                                    static_cast<size_t>(pq.ksub), "OPQ LUT")),
        distance_table_(new float[table_size_]) {}

  void Query(const IndexIVFPQ& ivf, const float* x, const idx_t* lists,
             idx_t probes, const IDSelector* sel, idx_t k, float* distances,
             idx_t* labels) {
    using Heap = CMax<float, idx_t>;
    pq_.ComputeDistanceTable(x, distance_table_.get());
    byte_table_checked_ = false;
    warmup_codes_ = static_cast<size_t>(pq_.ksub);
    retry_threshold_ = std::numeric_limits<float>::infinity();
    heap_heapify<Heap>(k, distances, labels);
    for (idx_t p = 0; p < probes; ++p) {
      if (lists[p] < 0) continue;
      HYPERVEC_THROW_IF_NOT_MSG(lists[p] < ivf.nlist, "OPQ: invalid list id");
      const size_t list = static_cast<size_t>(lists[p]);
      const size_t count = ivf.invlists->list_size(list);
      if (!count) continue;
      InvertedLists::ScopedCodes codes(ivf.invlists, list);
      InvertedLists::ScopedIds ids(ivf.invlists, list);
      HYPERVEC_THROW_IF_NOT_MSG(codes.get() && ids.get(), "OPQ: missing list");
      mul_no_overflow(count, pq_.code_size, "OPQ list bytes");
      if (sel || pq_.nbits != 8) {
        for (size_t i = 0; i < count; ++i) {
          if (sel && !sel->IsMember(ids.get()[i])) continue;
          const float score = distance_kernel_(pq_, distance_table_.get(),
                                               codes.get() + i * pq_.code_size);
          if (Heap::cmp(distances[0], score)) {
            heap_replace_top<Heap>(k, distances, labels, score, ids.get()[i]);
          }
        }
        continue;
      }
      constexpr size_t kBlock = 64;
      float scores[kBlock];
      for (size_t i = 0; i < count;) {
        const size_t rows = std::min(kBlock, count - i);
        ScanRoutedBytes(codes.get() + i * pq_.code_size, rows, distances[0],
                        scores);
        // Commit in posting order. Ties keep the original heap semantics.
        float threshold = distances[0];
        for (size_t r = 0; r < rows; ++r) {
          if (Heap::cmp(threshold, scores[r])) {
            heap_replace_top<Heap>(k, distances, labels, scores[r],
                                   ids.get()[i + r]);
            threshold = distances[0];
          }
        }
        i += rows;
      }
    }
    heap_reorder<Heap>(k, distances, labels);
  }

 private:
  // Each byte is a lower bound in units of an exact power of two. Construct
  // the table lazily: small lists or the first (unbounded) heap do not need it.
  void PrepareByteTable() {
    byte_table_checked_ = true;
    byte_unit_ = 0;
    const float* table = distance_table_.get();
    float maximum = 0;
    for (size_t i = 0; i < table_size_; ++i) {
      if (!(table[i] >= 0 && std::isfinite(table[i]))) return;
      maximum = std::max(maximum, table[i]);
    }
    if (maximum == 0) return;
    const double unit = std::ldexp(1.0, std::ilogb(maximum) - 7);
    const double scale = 1.0 / unit;
    byte_table_.resize(table_size_);
    for (size_t i = 0; i < table_size_; ++i) {
      byte_table_[i] = static_cast<uint8_t>(double(table[i]) * scale);
    }
    byte_unit_ = unit;
  }

  // A downward-rounded integer LUT only rules out candidates; it never
  // supplies a returned distance. Include the worst-case FP32 accumulation
  // error (also when subnormals are flushed) before converting the cutoff.
  bool ByteCutoff(float threshold, size_t m, uint32_t* cutoff) {
    if (!byte_table_checked_) PrepareByteTable();
    if (byte_unit_ == 0) return false;
    const double ops = 2.0 * m;
    const double limit =
        (threshold + ops * std::numeric_limits<float>::min()) /
        ((1.0 - ops * std::numeric_limits<float>::epsilon()) * byte_unit_);
    if (!(limit >= 0 && limit < 255.0 * m)) return false;
    *cutoff = static_cast<uint32_t>(limit);
    return true;
  }

  void ScanRoutedBytes(const uint8_t* codes, size_t count, float threshold,
                       float* out) {
    const size_t m = static_cast<size_t>(pq_.M);
    auto exact = [&](const uint8_t* p, size_t n, float* o) {
      ScanExactByteCodes(pq_, distance_table_.get(), p, n, o);
    };
    if (warmup_codes_) {
      warmup_codes_ -= std::min(count, warmup_codes_);
      return exact(codes, count, out);
    }
    uint32_t cutoff;
    if (count < 4 || m > (1U << 16) ||
        table_size_ <= ByteScanL1Budget() / sizeof(float) ||
        !(threshold > 0 && threshold < retry_threshold_ &&
          threshold < std::numeric_limits<float>::max()) ||
        !ByteCutoff(threshold, m, &cutoff)) return exact(codes, count, out);

    size_t survivors = 0, i = 0;
    for (; count - i >= 4; i += 4) {
      uint32_t sums[4]{};
      const uint8_t* group = codes + i * m;
      for (size_t j = 0; j < m; ++j) {
        const uint8_t* lut = byte_table_.data() + j * 256;
        for (size_t r = 0; r < 4; ++r) sums[r] += lut[group[r * m + j]];
      }
      for (size_t r = 0; r < 4; ++r) {
        if (sums[r] <= cutoff) {
          ++survivors;
          out[i+r] = distance_kernel_(pq_, distance_table_.get(), group + r*m);
        } else {
          out[i+r] = std::numeric_limits<float>::infinity();
        }
      }
    }
    if (i != count) exact(codes + i*m, count-i, out+i);
    // If at least 3/4 also read the float LUT, the extra byte-LUT pass
    // no longer saves even table payload. Retry only after the heap tightens.
    if (survivors >= i - i/4) retry_threshold_ = threshold * 0.875f;
  }

  const ProductQuantizer& pq_;
  OPQDistanceKernel distance_kernel_;
  const size_t table_size_;
  std::unique_ptr<float[]> distance_table_;
  bool byte_table_checked_ = false;
  size_t warmup_codes_ = 0;
  float retry_threshold_ = 0;
  double byte_unit_ = 0;
  std::vector<uint8_t> byte_table_;
};

}  // namespace

std::unique_ptr<IndexPreTransform> MakeRoutedOPQ(idx_t dimension, idx_t m,
                                               int nbits, idx_t nlist) {
  HYPERVEC_THROW_IF_NOT_MSG(nlist > 0, "MakeRoutedOPQ: nlist must be positive");
  auto rotation = std::make_unique<OPQMatrix>(dimension, m, nbits);
  auto ivf = std::make_unique<IndexIVFPQ>(dimension, nlist, m, nbits, kMetricL2);
  ivf->by_residual = false;
  return std::make_unique<IndexPreTransform>(std::move(rotation), std::move(ivf));
}

void SearchOPQ(const Index& index, idx_t n, const float* queries, idx_t k,
               float* distances, idx_t* labels, const SearchParameters* params) {
  const auto* wrapper = dynamic_cast<const IndexPreTransform*>(&index);
  HYPERVEC_THROW_IF_NOT_MSG(wrapper && wrapper->index && wrapper->transform,
                            "SearchOPQ: expected a pre-transform index");
  const auto* rotation = dynamic_cast<const OPQMatrix*>(wrapper->transform.get());
  HYPERVEC_THROW_IF_NOT_MSG(rotation, "SearchOPQ: expected an OPQ rotation");
  const auto* ivf = dynamic_cast<const IndexIVFPQ*>(wrapper->index.get());
  if (!ivf || ivf->by_residual || ivf->metric_type != kMetricL2) {
    return index.Search(n, queries, k, distances, labels, params);
  }
  HYPERVEC_THROW_IF_NOT_MSG(
      index.is_trained && rotation->is_trained && ivf->is_trained &&
          ivf->pq.is_trained && index.n_total == ivf->n_total,
      "SearchOPQ: untrained or inconsistent components");
  HYPERVEC_THROW_IF_NOT_MSG(n >= 0 && k > 0, "SearchOPQ: invalid n or k");
  if (!n) return;
  HYPERVEC_THROW_IF_NOT_MSG(queries && distances && labels,
                            "SearchOPQ: null input or output");
  const auto& pq = ivf->pq;
  const idx_t d = index.d;
  HYPERVEC_THROW_IF_NOT_MSG(
      d > 0 && d == rotation->d_in && d == rotation->d_out && d == ivf->d &&
          rotation->matrix.size() == CheckedElementCount(d, d, "OPQ rotation") &&
          rotation->bias.empty() && pq.d == d && pq.M > 0 && d % pq.M == 0 &&
          pq.dsub == d / pq.M && pq.nbits > 0 && pq.nbits <= 16 &&
          pq.ksub == (idx_t{1} << pq.nbits) &&
          pq.centroids.size() == CheckedElementCount(d, pq.ksub, "OPQ codebook") &&
          ivf->nlist > 0 && ivf->invlists &&
          ivf->invlists->nlist == static_cast<size_t>(ivf->nlist) &&
          ivf->invlists->code_size == pq.code_size &&
          pq.code_size == (static_cast<uint64_t>(pq.M) * pq.nbits + 7) / 8,
      "SearchOPQ: inconsistent rotation, codebook or list storage");
  const auto* options = dynamic_cast<const IVFSearchParameters*>(params);
  const idx_t probes = std::min(ivf->nlist, options ? options->nprobe : ivf->nprobe);
  HYPERVEC_THROW_IF_NOT_MSG(probes > 0, "SearchOPQ: nprobe must be positive");
  const IDSelector* sel = params ? params->sel : nullptr;
  CheckedElementCount(n, k, "OPQ results");
  std::vector<float> rotated(CheckedElementCount(n, d, "OPQ queries"));
  if (n == 1) {
    const size_t width = static_cast<size_t>(d);
    size_t r = 0;
    for (; width - r >= 4; r += 4) {
      ApplyRows<4>(rotation->matrix.data() + r * width, queries,
                   width, rotated.data() + r);
    }
    for (; r < width; ++r) {
      ApplyRows<1>(rotation->matrix.data() + r * width, queries,
                   width, rotated.data() + r);
    }
  } else {
    rotation->Apply(n, queries, rotated.data());
  }
  const size_t assignments = CheckedElementCount(n, probes, "OPQ assignments");
  std::vector<float> coarse(assignments);
  std::vector<idx_t> lists(assignments);
  ivf->FindNearestCentroids(n, rotated.data(), probes, coarse.data(), lists.data());
  auto run = [&](RoutedScan& scan, size_t i) {
    scan.Query(*ivf, rotated.data() + i * d, lists.data() + i * probes,
               probes, sel, k, distances + i * k, labels + i * k);
  };
  if (n == 1) {
    RoutedScan scan(pq);
    return run(scan, 0);
  }
  // Allocate before starting workers. Exceptions during list access or a
  // user-supplied selector must be caught by the worker that raised them.
  const int threads = static_cast<int>(std::min<idx_t>(n, omp_get_max_threads()));
  std::vector<RoutedScan> scans;
  scans.reserve(threads);
  for (int t = 0; t < threads; ++t) scans.emplace_back(pq);
  std::atomic<bool> failed{false};
  std::exception_ptr failure;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
  for (idx_t i = 0; i < n; ++i) {
    if (failed.load(std::memory_order_relaxed)) continue;
    try {
      run(scans[omp_get_thread_num()], static_cast<size_t>(i));
    } catch (...) {
      if (!failed.exchange(true, std::memory_order_relaxed)) {
        failure = std::current_exception();
      }
    }
  }
  if (failure) std::rethrow_exception(failure);
}

}  // namespace hypervec
