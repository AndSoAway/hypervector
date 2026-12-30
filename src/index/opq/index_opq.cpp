/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <index/opq/index_opq.h>
#include <utils/log/assert.h>
#include <utils/structures/heap.h>

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace hypervec {
namespace {

using OPQDistanceKernel =
    float (*)(const ProductQuantizer&, const float*, const uint8_t*);

float ApplyOPQDistance(const ProductQuantizer& pq, const float* table,
                       const uint8_t* code) {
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

void ValidateOPQOptions(idx_t dimension, const OPQIndexOptions& options,
                        MetricType metric) {
  HYPERVEC_THROW_IF_NOT_MSG(metric == kMetricL2,
                            "IndexOPQ supports kMetricL2 only");
  HYPERVEC_THROW_IF_NOT_MSG(dimension > 0,
                            "IndexOPQ: dimension must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(options.nlist > 0,
                            "IndexOPQ: nlist must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(options.m_pq > 0,
                            "IndexOPQ: m_pq must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      dimension % options.m_pq == 0,
      "IndexOPQ: dimension must be divisible by m_pq");
  HYPERVEC_THROW_IF_NOT_FMT(
      options.nbits >= 1 && options.nbits <= HYPERVEC_PQ_MAX_NBITS,
      "IndexOPQ: nbits must be in [1, %d]", HYPERVEC_PQ_MAX_NBITS);
  HYPERVEC_THROW_IF_NOT_MSG(
      options.opq_iterations > 0,
      "IndexOPQ: opq_iterations must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      options.opq_training_rows >= 0,
      "IndexOPQ: opq_training_rows must be non-negative");
  HYPERVEC_THROW_IF_NOT_MSG(
      options.pq_parameters.niter > 0,
      "IndexOPQ: pq_parameters.niter must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      options.pq_parameters.nredo > 0,
      "IndexOPQ: pq_parameters.nredo must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      options.pq_parameters.max_points_per_centroid >= 0,
      "IndexOPQ: pq_parameters.max_points_per_centroid must be non-negative");
}

std::unique_ptr<OPQMatrix> MakeRotation(idx_t dimension,
                                        const OPQIndexOptions& options,
                                        MetricType metric) {
  ValidateOPQOptions(dimension, options, metric);
  auto rotation =
      std::make_unique<OPQMatrix>(dimension, options.m_pq, options.nbits);
  rotation->parameters.iterations = options.opq_iterations;
  rotation->parameters.max_training_rows = options.opq_training_rows;
  rotation->parameters.pq_parameters = options.pq_parameters;
  return rotation;
}

std::unique_ptr<IndexIVFPQ> MakeIVF(idx_t dimension,
                                    const OPQIndexOptions& options,
                                    MetricType metric) {
  ValidateOPQOptions(dimension, options, metric);
  auto ivf = std::make_unique<IndexIVFPQ>(
      dimension, options.nlist, options.m_pq, options.nbits, kMetricL2);
  ivf->pq_parameters = options.pq_parameters;
  // OPQ learns a rotation for raw vectors; the routed scan shares one PQ
  // table across all probed lists and therefore requires non-residual codes.
  ivf->by_residual = false;
  return ivf;
}

void ValidatePQParameters(const PQParameters& actual, const PQParameters& expected) {
  HYPERVEC_THROW_IF_NOT_MSG(
      actual.niter == expected.niter && actual.seed == expected.seed &&
          actual.nredo == expected.nredo &&
          actual.max_points_per_centroid == expected.max_points_per_centroid &&
          actual.verbose == expected.verbose,
      "IndexOPQ: PQ parameters do not match the operator options");
}

void ApplyRows(const float* matrix, const float* x, size_t width,
               float* output) {
  double sum = 0.0;
  for (size_t j = 0; j < width; ++j) {
    sum += static_cast<double>(matrix[j]) * x[j];
  }
  *output = static_cast<float>(sum);
}

template <size_t Rows>
void ApplyRows4(const float* matrix, const float* x, size_t width,
                float* output) {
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

// Use each subtable for four consecutive rows before moving on. Keep the
// scalar kernel's accumulation order, including partial groups.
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
      for (size_t m = aligned; m < m_count; ++m) {
        sum += table[m * 256 + code[m]];
      }
      out[base + r] = sum;
    }
  }
}

void ScanExactByteCodes(const ProductQuantizer& pq, const float* table,
                        const uint8_t* codes, size_t rows, float* scores) {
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
  for (; i < rows; ++i) {
    scores[i] = ApplyOPQDistance(pq, table, codes + i * m);
  }
}

// Only non-residual lists share the same table across all probes.
// One scanner belongs to exactly one caller or one batch worker.
class RoutedScan {
 public:
  explicit RoutedScan(const ProductQuantizer& pq)
      : pq_(pq),
        table_size_(mul_no_overflow(static_cast<size_t>(pq.M),
                                    static_cast<size_t>(pq.ksub),
                                    "OPQ LUT")),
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
          const float score = ApplyOPQDistance(
              pq_, distance_table_.get(), codes.get() + i * pq_.code_size);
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
        !ByteCutoff(threshold, m, &cutoff)) {
      exact(codes, count, out);
      return;
    }

    size_t survivors = 0;
    size_t i = 0;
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
          out[i + r] =
              ApplyOPQDistance(pq_, distance_table_.get(), group + r * m);
        } else {
          out[i + r] = std::numeric_limits<float>::infinity();
        }
      }
    }
    if (i != count) exact(codes + i * m, count - i, out + i);
    // If at least 3/4 also read the float LUT, the extra byte-LUT pass no
    // longer saves even table payload. Retry only after the heap tightens.
    if (survivors >= i - i / 4) retry_threshold_ = threshold * 0.875f;
  }

  const ProductQuantizer& pq_;
  const size_t table_size_;
  std::unique_ptr<float[]> distance_table_;
  bool byte_table_checked_ = false;
  size_t warmup_codes_ = 0;
  float retry_threshold_ = 0;
  double byte_unit_ = 0;
  std::vector<uint8_t> byte_table_;
};

void SearchIndexOPQ(const IndexOPQ& index, const OPQMatrix& rotation,
                    const IndexIVFPQ& ivf, idx_t n, const float* queries,
                    idx_t k, float* distances, idx_t* labels,
                    const SearchParameters* params) {
  HYPERVEC_THROW_IF_NOT_MSG(
      index.is_trained && rotation.is_trained && ivf.is_trained &&
          ivf.pq.is_trained && index.n_total == ivf.n_total,
      "IndexOPQ::Search: index is untrained or inconsistent");
  HYPERVEC_THROW_IF_NOT_MSG(
      !ivf.by_residual && ivf.metric_type == kMetricL2,
      "IndexOPQ::Search: internal IVF-PQ must be non-residual L2");
  HYPERVEC_THROW_IF_NOT_MSG(n >= 0 && k > 0, "IndexOPQ::Search: invalid n or k");
  if (!n) return;
  HYPERVEC_THROW_IF_NOT_MSG(queries != nullptr && distances != nullptr &&
                                labels != nullptr,
                            "IndexOPQ::Search: null input or output");
  const auto& pq = ivf.pq;
  const idx_t d = index.d;
  HYPERVEC_THROW_IF_NOT_MSG(
      d > 0 && d == rotation.d_in && d == rotation.d_out && d == ivf.d &&
          rotation.matrix.size() ==
              CheckedElementCount(d, d, "OPQ rotation") &&
          rotation.bias.empty() &&
          pq.d == d && pq.M > 0 && d % pq.M == 0 && pq.dsub == d / pq.M &&
          pq.nbits > 0 && pq.nbits <= 16 &&
          pq.ksub == (idx_t{1} << pq.nbits) &&
          pq.centroids.size() ==
              CheckedElementCount(d, pq.ksub, "OPQ codebook") &&
          ivf.nlist > 0 && ivf.invlists &&
          ivf.invlists->nlist == static_cast<size_t>(ivf.nlist) &&
          ivf.invlists->code_size == pq.code_size &&
          pq.code_size == (static_cast<uint64_t>(pq.M) * pq.nbits + 7) / 8,
      "IndexOPQ::Search: inconsistent rotation, codebook or list storage");
  const auto* options = dynamic_cast<const IVFSearchParameters*>(params);
  const idx_t probes =
      std::min(ivf.nlist, options ? options->nprobe : ivf.nprobe);
  HYPERVEC_THROW_IF_NOT_MSG(probes > 0,
                            "IndexOPQ::Search: nprobe must be positive");
  const IDSelector* sel = params ? params->sel : nullptr;
  CheckedElementCount(n, k, "OPQ results");
  std::vector<float> rotated(CheckedElementCount(n, d, "OPQ queries"));
  if (n == 1) {
    const size_t width = static_cast<size_t>(d);
    size_t r = 0;
    for (; width - r >= 4; r += 4) {
      ApplyRows4<4>(rotation.matrix.data() + r * width, queries, width,
                    rotated.data() + r);
    }
    for (; r < width; ++r) {
      ApplyRows(rotation.matrix.data() + r * width, queries, width,
                rotated.data() + r);
    }
  } else {
    rotation.Apply(n, queries, rotated.data());
  }
  const size_t assignments = CheckedElementCount(n, probes, "OPQ assignments");
  std::vector<float> coarse(assignments);
  std::vector<idx_t> lists(assignments);
  ivf.FindNearestCentroids(n, rotated.data(), probes, coarse.data(),
                           lists.data());
  auto run = [&](RoutedScan& scan, size_t i) {
    scan.Query(ivf, rotated.data() + i * d, lists.data() + i * probes, probes,
               sel, k, distances + i * k, labels + i * k);
  };
  if (n == 1) {
    RoutedScan scan(pq);
    run(scan, 0);
    return;
  }
  // Allocate before starting workers. Exceptions during list access or a
  // user-supplied selector must be caught by the worker that raised them.
  const int threads =
      static_cast<int>(std::min<idx_t>(n, omp_get_max_threads()));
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

}  // namespace

IndexOPQ::IndexOPQ(idx_t dimension, OPQIndexOptions options, MetricType metric)
    : IndexPreTransform(MakeRotation(dimension, options, metric),
                        MakeIVF(dimension, options, metric)),
      options_(std::move(options)) {
  ValidateComponents();
}

IndexOPQ::IndexOPQ(std::unique_ptr<OPQMatrix> rotation,
                   std::unique_ptr<IndexIVFPQ> ivf, OPQIndexOptions options)
    : IndexPreTransform(std::move(rotation), std::move(ivf)),
      options_(std::move(options)) {
  ValidateComponents();
}

const OPQMatrix& IndexOPQ::Rotation() const {
  const auto* rotation = dynamic_cast<const OPQMatrix*>(transform.get());
  HYPERVEC_THROW_IF_NOT_MSG(rotation != nullptr,
                            "IndexOPQ: missing OPQ rotation");
  return *rotation;
}

const IndexIVFPQ& IndexOPQ::Ivf() const {
  const auto* ivf = dynamic_cast<const IndexIVFPQ*>(index.get());
  HYPERVEC_THROW_IF_NOT_MSG(ivf != nullptr,
                            "IndexOPQ: missing internal IVF-PQ");
  return *ivf;
}

void IndexOPQ::ValidateComponents() const {
  HYPERVEC_THROW_IF_NOT_MSG(transform != nullptr && index != nullptr,
                            "IndexOPQ: missing internal components");
  const auto* rotation = dynamic_cast<const OPQMatrix*>(transform.get());
  const auto* ivf = dynamic_cast<const IndexIVFPQ*>(index.get());
  HYPERVEC_THROW_IF_NOT_MSG(
      rotation != nullptr && ivf != nullptr,
      "IndexOPQ: internal components must be OPQMatrix and IndexIVFPQ");
  ValidateOPQOptions(d, options_, metric_type);
  HYPERVEC_THROW_IF_NOT_MSG(
      metric_type == kMetricL2 && ivf->metric_type == kMetricL2,
      "IndexOPQ supports kMetricL2 only");
  HYPERVEC_THROW_IF_NOT_MSG(
      !ivf->by_residual,
      "IndexOPQ: internal IVF-PQ must be non-residual");
  HYPERVEC_THROW_IF_NOT_MSG(
      rotation->d_in == d && rotation->d_out == d && ivf->d == d,
      "IndexOPQ: internal component dimensions do not match");
  HYPERVEC_THROW_IF_NOT_MSG(
      ivf->nlist == options_.nlist,
      "IndexOPQ: internal IVF nlist does not match options");
  HYPERVEC_THROW_IF_NOT_MSG(
      rotation->subquantizer_count == options_.m_pq &&
          ivf->pq.M == options_.m_pq,
      "IndexOPQ: internal PQ subquantizer count does not match options");
  HYPERVEC_THROW_IF_NOT_MSG(
      rotation->nbits == options_.nbits && ivf->pq.nbits == options_.nbits,
      "IndexOPQ: internal PQ nbits does not match options");
  HYPERVEC_THROW_IF_NOT_MSG(
      rotation->parameters.iterations == options_.opq_iterations,
      "IndexOPQ: internal OPQ iterations do not match options");
  HYPERVEC_THROW_IF_NOT_MSG(
      rotation->parameters.max_training_rows == options_.opq_training_rows,
      "IndexOPQ: internal OPQ training rows do not match options");
  ValidatePQParameters(rotation->parameters.pq_parameters,
                       options_.pq_parameters);
  ValidatePQParameters(ivf->pq_parameters, options_.pq_parameters);
}

void IndexOPQ::ValidateReady() const {
  HYPERVEC_THROW_IF_NOT_MSG(
      is_trained && transform != nullptr && index != nullptr &&
          transform->is_trained && index->is_trained,
      "IndexOPQ: index is not trained");
  HYPERVEC_THROW_IF_NOT_MSG(
      n_total == index->n_total,
      "IndexOPQ: wrapper and inner vector counts are inconsistent");
  const auto* ivf = dynamic_cast<const IndexIVFPQ*>(index.get());
  HYPERVEC_THROW_IF_NOT_MSG(ivf != nullptr && ivf->pq.is_trained,
                            "IndexOPQ: internal PQ is not trained");
  ValidateComponents();
}

void IndexOPQ::Search(idx_t n, const float* x, idx_t k, float* distances,
                      idx_t* labels, const SearchParameters* params) const {
  ValidateReady();
  SearchIndexOPQ(*this, Rotation(), Ivf(), n, x, k, distances, labels, params);
}

}  // namespace hypervec
