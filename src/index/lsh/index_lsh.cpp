/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <index/lsh/index_lsh.h>
#include <quantization/quantizer.h>
#include <utils/distances/distance_computer.h>
#include <utils/log/assert.h>
#include <utils/selector/id_selector.h>
#include <utils/structures/aligned_table.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__linux__)
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define HYPERVEC_LSH_AVX2_KERNEL
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define HYPERVEC_LSH_NEON_KERNEL
#endif

namespace hypervec::lsh_detail {

// One instance per parallel region. All workers still encounter the omp for,
// even when one of them fails during workspace setup.
class ParallelError {
 public:
  template <class Work>
  void Run(Work&& work) noexcept {
    if (failed_.load(std::memory_order_relaxed)) return;
    try {
      work();
    } catch (...) {
      if (!failed_.exchange(true, std::memory_order_relaxed)) {
        first_ = std::current_exception();
      }
    }
  }

  // Only the caller reads first_, after the parallel region's implicit barrier.
  void Rethrow() const {
    if (first_) std::rethrow_exception(first_);
  }

 private:
  std::atomic<bool> failed_{false};
  std::exception_ptr first_;
};

struct QueryBound {
  // An empty result selects exact scoring before any index-wide preparation.
  static std::optional<float> EncodablePeak(const float* query, int dimension);
  QueryBound(const float* query, int dimension, int major_dimension, float peak);
  void UpperBounds(const uint8_t* rows, size_t stride, const idx_t* ids,
                   size_t count, double* upper) const;

  AlignedTableTightAlloc<int8_t> codes;
  float scale = 0, major;
  int64_t offset = 0;
  double norm = 0, error_norm = 0, roundoff;
};

struct ScoreFilter {
  static size_t RowBytes(size_t dimension);
  void Prepare(EncodedVectorView store);
  size_t PrepareReplicas(size_t byte_budget);
  const uint8_t* QueryRows(bool use_replicas) const;
  int major_dimension = 0;
  size_t stride = 0;
  AlignedTableTightAlloc<uint8_t> rows;

 private:
  // Publish only successful preparations. If preparation throws, the lock
  // unwinds and the next caller can rebuild before anyone reads the result.
  class Preparation {
   public:
    template <class Work>
    void Run(Work&& work) {
      if (ready_.load(std::memory_order_acquire)) return;
      std::lock_guard<std::mutex> lock(mutex_);
      if (ready_.load(std::memory_order_relaxed)) return;
      work();
      ready_.store(true, std::memory_order_release);
    }

   private:
    std::atomic<bool> ready_{false};
    std::mutex mutex_;
  };
  Preparation prepared_, topology_ready_, replicas_ready_;
  std::vector<unsigned> memory_nodes_;
  std::vector<std::shared_ptr<const uint8_t>> replicas_;
  size_t replica_bytes_ = 0;
  size_t allocated_replica_bytes_ = 0;
};

namespace {

constexpr float kMaxMagnitude = 1e12f;
constexpr size_t kBlock = 64;
struct RowStats {
  float scale, error_norm, reconstructed_norm, major;
};

size_t PaddedSize(size_t d) { return (d + kBlock - 1) / kBlock * kBlock; }

double QueryRoundoff(int d) {
  return 2.0 * d * std::numeric_limits<float>::epsilon();
}

float MaxOther(const float* x, size_t d, size_t major) {
  float peak = 0;
  for (size_t i = 0; i < d; ++i) {
    if (i != major) peak = std::max(peak, std::abs(x[i]));
  }
  return peak;
}

float Scale(float peak, int levels) {
  return std::max(peak / levels, std::numeric_limits<float>::min());
}

int Quantize(double value, float scale, int levels) {
  return std::clamp(static_cast<int>(std::nearbyint(value / scale)), -levels, levels);
}

double UpperNorm(double squares, size_t d) {
  return std::sqrt(squares) *
             (1.0 + 2 * std::numeric_limits<float>::epsilon() +
              2 * d * std::numeric_limits<double>::epsilon()) + 1e-30;
}

void Encode(const float* x, size_t d, size_t major, uint8_t* row) {
  RowStats stats{};
  const size_t packed_size = PaddedSize(d) / 2;
  const float peak = MaxOther(x, d, major);
  stats.major = x[major];
  // A zero scale selects the original exact distance on exceptional ranges.
  if (std::max(peak, std::abs(stats.major)) <= kMaxMagnitude) {
    if (d % kBlock) std::memset(row + packed_size - 32, 0, 32);
    stats.scale = Scale(peak, 7);
    double residual = 0, reconstructed = 0;
    for (size_t i = 0; i < d; ++i) {
      const double value = i == major ? 0.0 : x[i];
      const int code = Quantize(value, stats.scale, 7);
      const double decoded = double(stats.scale) * code;
      residual += (value - decoded) * (value - decoded);
      reconstructed += decoded * decoded;
      auto& byte = row[(i / kBlock) * 32 + i % 32];
      if (i % kBlock < 32) byte = static_cast<uint8_t>(code + 7);
      else byte |= static_cast<uint8_t>((code + 7) << 4);
    }
    stats.error_norm = static_cast<float>(UpperNorm(residual, d));
    stats.reconstructed_norm = static_cast<float>(UpperNorm(reconstructed, d));
  }
  std::memcpy(row + packed_size, &stats, sizeof(stats));
}

// All kernels consume the same 64-coordinate blocks, including a zero-padded
// final query block. A chunk's unsigned-code dot fits in signed 32 bits.
int DotScalar(const uint8_t* x, const int8_t* q, size_t n) {
  int sum = 0;
  for (size_t i = 0; i < n; i += kBlock) {
    for (size_t j = 0; j < 32; ++j) {
      const int b = x[i / 2 + j];
      sum += (b & 15) * q[i + j] + (b >> 4) * q[i + j + 32];
    }
  }
  return sum;
}

#ifdef HYPERVEC_LSH_AVX2_KERNEL
__attribute__((target("avx2"))) int DotAvx2(
    const uint8_t* x, const int8_t* q, size_t n) {
  const auto mask = _mm256_set1_epi8(15);
  const auto ones = _mm256_set1_epi16(1);
  auto sum = _mm256_setzero_si256();
#pragma GCC unroll 4
  for (size_t i = 0; i < n; i += kBlock) {
    const auto packed = _mm256_load_si256(reinterpret_cast<const __m256i*>(x + i / 2));
    const auto lo = _mm256_and_si256(packed, mask);
    const auto hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
    const auto* query = reinterpret_cast<const __m256i*>(q + i);
    const auto pair = _mm256_add_epi16(
        _mm256_maddubs_epi16(lo, _mm256_load_si256(query)),
        _mm256_maddubs_epi16(hi, _mm256_load_si256(query + 1)));
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pair, ones));
  }
  auto partial = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
  partial = _mm_hadd_epi32(partial, partial);
  return _mm_cvtsi128_si32(_mm_hadd_epi32(partial, partial));
}
#endif

#ifdef HYPERVEC_LSH_NEON_KERNEL
int32x4_t Dot16(int32x4_t sum, int8x16_t x, int8x16_t q) {
#ifdef __ARM_FEATURE_DOTPROD
  return vdotq_s32(sum, x, q);
#else
  sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(x), vget_low_s8(q)));
  return vpadalq_s16(sum, vmull_high_s8(x, q));
#endif
}
int DotNeon(const uint8_t* x, const int8_t* q, size_t n) {
  auto lo0 = vdupq_n_s32(0), hi0 = lo0, lo1 = lo0, hi1 = lo0;
  const auto mask = vdupq_n_u8(15);
  for (size_t i = 0; i < n; i += kBlock) {
    const auto a = vld1q_u8(x + i / 2);
    const auto b = vld1q_u8(x + i / 2 + 16);
    lo0 = Dot16(lo0, vreinterpretq_s8_u8(vandq_u8(a, mask)), vld1q_s8(q + i));
    lo1 = Dot16(lo1, vreinterpretq_s8_u8(vandq_u8(b, mask)), vld1q_s8(q + i + 16));
    hi0 = Dot16(hi0, vreinterpretq_s8_u8(vshrq_n_u8(a, 4)), vld1q_s8(q + i + 32));
    hi1 = Dot16(hi1, vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), vld1q_s8(q + i + 48));
  }
  return vaddvq_s32(vaddq_s32(vaddq_s32(lo0, hi0), vaddq_s32(lo1, hi1)));
}
#endif

}  // namespace

size_t ScoreFilter::RowBytes(size_t d) {
  // The packed codes and metadata of the next row both start on a SIMD boundary.
  return PaddedSize(d) / 2 + 32;
}

void ScoreFilter::Prepare(EncodedVectorView store) {
  prepared_.Run([&] {
    const size_t d = store.CodeSize() / sizeof(float);
    const idx_t count = store.Size();
    const idx_t samples = std::min<idx_t>(8192, count);
    std::vector<double> energy(d);
    std::vector<float> sample(d);
    for (idx_t i = 0; i < samples; ++i) {
      const idx_t id = i * (count / samples) + i * (count % samples) / samples;
      std::memcpy(sample.data(), store.Code(id), store.CodeSize());
      for (size_t j = 0; j < d; ++j) energy[j] += double(sample[j]) * sample[j];
    }
    major_dimension = static_cast<int>(std::max_element(energy.begin(), energy.end()) - energy.begin());
    stride = RowBytes(d);
    rows.resize(mul_no_overflow(static_cast<size_t>(count), stride, "LSH score filter storage"));
    ParallelError error;
#pragma omp parallel if (count >= 8192)
    {
      std::vector<float> x;
      error.Run([&] { x.resize(d); });
#pragma omp for schedule(static)
      for (idx_t i = 0; i < count; ++i) {
        error.Run([&] {
          std::memcpy(x.data(), store.Code(i), store.CodeSize());
          Encode(x.data(), d, major_dimension, rows.get() + size_t(i) * stride);
        });
      }
    }
    // Propagate a worker failure before publishing the completed filter.
    error.Rethrow();
  });
}

std::optional<float> QueryBound::EncodablePeak(const float* q, int d) {
  if (QueryRoundoff(d) >= 0.5) return std::nullopt;
  float peak = 0;
  for (int i = 0; i < d; ++i) peak = std::max(peak, std::abs(q[i]));
  if (peak > kMaxMagnitude) return std::nullopt;
  return peak;
}

QueryBound::QueryBound(const float* q, int d, int major_dimension, float peak)
    : codes(PaddedSize(d)), major(q[major_dimension]),
      roundoff(QueryRoundoff(d)) {
  // The major coordinate is scored separately and must not set the quantization scale.
  if (peak != 0 && std::abs(major) == peak) peak = MaxOther(q, d, major_dimension);
  std::fill(codes.get() + d, codes.get() + codes.size(), int8_t{0});
  scale = Scale(peak, 127);
  for (int i = 0; i < d; ++i) {
    const double value = i == major_dimension ? 0.0 : q[i];
    const int code = Quantize(value, scale, 127);
    codes[i] = static_cast<int8_t>(code);
    offset += 7 * code;
    const double error = value - double(scale) * code;
    error_norm += error * error;
    norm += value * value;
  }
  norm = UpperNorm(norm, d);
  error_norm = UpperNorm(error_norm, d);
}

namespace {
template <auto dot>
void BoundBatch(const QueryBound& q, const uint8_t* rows, size_t stride,
                const idx_t* ids, size_t count, double* upper) {
#if defined(__GNUC__) || defined(__clang__)
  for (size_t j = 0; j < count; ++j) {
    const uint8_t* row = rows + size_t(ids[j]) * stride;
    for (size_t offset = 0; offset < stride; offset += 64) __builtin_prefetch(row + offset, 0, 1);
  }
#endif
  for (size_t j = 0; j < count; ++j) {
    const uint8_t* row = rows + size_t(ids[j]) * stride;
    RowStats stats;
    std::memcpy(&stats, row + q.codes.size() / 2, sizeof(stats));
    if (stats.scale == 0) {
      upper[j] = std::numeric_limits<double>::infinity();
      continue;
    }
    int64_t total = -q.offset;
    constexpr size_t kChunk = 32768;
    for (size_t i = 0; i < q.codes.size(); i += kChunk) {
      total += dot(row + i / 2, q.codes.get() + i,
                   std::min(kChunk, q.codes.size() - i));
    }
    const double major_dot = double(q.major) * stats.major;
    const double approx = double(total) * q.scale * stats.scale + major_dot;
    // q*x - Q*X = q*(x-X) + (q-Q)*X on the quantized coordinates.
    const double magnitude = std::abs(major_dot) +
        q.norm * (stats.reconstructed_norm + stats.error_norm);
    const double slack = magnitude * q.roundoff + 1e-20;
    upper[j] = approx + q.norm * stats.error_norm +
               q.error_norm * stats.reconstructed_norm + slack;
  }
}
}  // namespace

void QueryBound::UpperBounds(const uint8_t* rows, size_t stride, const idx_t* ids,
                             size_t count, double* upper) const {
#ifdef HYPERVEC_LSH_AVX2_KERNEL
  if (__builtin_cpu_supports("avx2")) {
    return BoundBatch<DotAvx2>(*this, rows, stride, ids, count, upper);
  }
#elif defined(HYPERVEC_LSH_NEON_KERNEL)
  return BoundBatch<DotNeon>(*this, rows, stride, ids, count, upper);
#endif
  BoundBatch<DotScalar>(*this, rows, stride, ids, count, upper);
}

}  // namespace hypervec::lsh_detail

#if defined(SYS_mbind) && defined(SYS_getcpu)

namespace hypervec::lsh_detail {
namespace {

std::vector<unsigned> AllowedMemoryNodes() {
  std::ifstream status("/proc/thread-self/status");
  std::string key, mask;
  while (status >> key) {
    if (key == "Mems_allowed:") {
      status >> mask;
      break;
    }
    status.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }

  std::vector<unsigned> nodes;
  unsigned bit_offset = 0;
  for (auto it = mask.rbegin(); it != mask.rend(); ++it) {
    if (*it == ',') continue;
    const auto digit = std::string_view("0123456789abcdef").find(*it);
    if (digit == std::string_view::npos) return {};
    for (unsigned bit = 0; bit < 4; ++bit) {
      if (digit & (1U << bit)) nodes.push_back(bit_offset + bit);
    }
    bit_offset += 4;
  }
  return nodes;
}

std::shared_ptr<const uint8_t> CopyToNode(const uint8_t* src, size_t bytes,
                                          unsigned node) {
  const size_t word_bits = std::numeric_limits<unsigned long>::digits;
  const unsigned long maxnode = static_cast<unsigned long>(node) + 2;
  std::vector<unsigned long> mask((maxnode + word_bits - 1) / word_bits);
  mask[node / word_bits] = 1UL << (node % word_bits);
  void* addr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (addr == MAP_FAILED) {
    throw std::system_error(errno, std::generic_category(), "LSH replica mmap");
  }
  std::shared_ptr<uint8_t> dst(static_cast<uint8_t*>(addr), [bytes](uint8_t* p) {
    munmap(p, bytes);
  });
  // A first-touch fault under MPOL_BIND can invoke the node-local OOM killer.
  // Populate under a preferred policy first, then migrate the resident pages.
  if (syscall(SYS_mbind, addr, bytes, MPOL_PREFERRED, mask.data(), maxnode, 0) < 0) {
    throw std::system_error(errno, std::generic_category(), "LSH replica mbind");
  }
  constexpr size_t chunk = 1024 * 1024;
#pragma omp parallel for schedule(static) if(bytes > chunk)
  for (size_t i = 0; i < bytes; i += chunk) {
    std::memcpy(dst.get() + i, src + i, std::min(bytes - i, chunk));
  }
  if (syscall(SYS_mbind, addr, bytes, MPOL_BIND, mask.data(), maxnode,
              MPOL_MF_MOVE | MPOL_MF_STRICT) < 0) {
    const int error = errno;
    // This copy is optional. A node that cannot take all the pages uses the
    // shared filter; other nodes can still publish their local copies.
    if (error == EIO || error == ENOMEM || error == EACCES || error == EPERM) {
      return {};
    }
    throw std::system_error(error, std::generic_category(), "LSH replica migration");
  }
  return dst;
}
}  // namespace

size_t ScoreFilter::PrepareReplicas(size_t byte_budget) {
  topology_ready_.Run([&] {
    memory_nodes_ = AllowedMemoryNodes();
    const long page = sysconf(_SC_PAGESIZE);
    if (memory_nodes_.size() < 2 || page <= 0) return;
    const size_t pages = rows.size() / page + (rows.size() % page != 0);
    if (pages > std::numeric_limits<size_t>::max() / page / memory_nodes_.size()) return;
    replica_bytes_ = pages * page * memory_nodes_.size();
  });
  if (!replica_bytes_ || byte_budget < replica_bytes_) return 0;
  replicas_ready_.Run([&] {
    // Publish only after all nodes have been considered.
    decltype(replicas_) copies(memory_nodes_.back() + 1);
    size_t allocated = 0;
    const size_t bytes_per_node = replica_bytes_ / memory_nodes_.size();
    for (unsigned node : memory_nodes_) {
      copies[node] = CopyToNode(rows.get(), rows.size(), node);
      if (copies[node]) allocated += bytes_per_node;
    }
    replicas_ = std::move(copies);
    allocated_replica_bytes_ = allocated;
  });
  return allocated_replica_bytes_;
}

const uint8_t* ScoreFilter::QueryRows(bool use_replicas) const {
  unsigned node;
  if (use_replicas && syscall(SYS_getcpu, nullptr, &node, nullptr) == 0 &&
      node < replicas_.size() && replicas_[node]) {
    return replicas_[node].get();
  }
  return rows.get();
}
}  // namespace hypervec::lsh_detail

#else
namespace hypervec::lsh_detail {
size_t ScoreFilter::PrepareReplicas(size_t) { return 0; }
const uint8_t* ScoreFilter::QueryRows(bool) const { return rows.get(); }
}  // namespace hypervec::lsh_detail
#endif

namespace hypervec {
namespace {

uint64_t SplitMix64(uint64_t* state) noexcept {
  *state += 0x9E3779B97F4A7C15ULL;
  uint64_t value = *state;
  value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
  return value ^ (value >> 31U);
}

float SymmetricRandomWeight(uint64_t* state) noexcept {
  constexpr double kScale = 1.0 / static_cast<double>(uint64_t{1} << 53U);
  const double unit = static_cast<double>(SplitMix64(state) >> 11U) * kScale;
  return static_cast<float>(2.0 * unit - 1.0);
}

size_t ProjectionCount(idx_t dimension, const LSHIndexOptions& options) {
  const size_t table_bits = mul_no_overflow(
      options.table_count, options.bits_per_table, "IndexLSH hyperplane count");
  return mul_no_overflow(table_bits, static_cast<size_t>(dimension),
                         "IndexLSH hyperplane elements");
}

void ValidateOptions(const LSHIndexOptions& options) {
  HYPERVEC_THROW_IF_NOT_MSG(options.table_count > 0,
                            "IndexLSH: table_count must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      options.bits_per_table > 0 && options.bits_per_table <= 63,
      "IndexLSH: bits_per_table must be in [1, 63]");
  HYPERVEC_THROW_IF_NOT_MSG(
      options.probe_count > 0 &&
          options.probe_count <= options.bits_per_table + 1,
      "IndexLSH: probe_count must be in [1, bits_per_table + 1]");
}

struct SearchResult {
  float score;
  idx_t id;
};

bool BetterResult(const SearchResult& lhs, const SearchResult& rhs) noexcept {
  if (lhs.score != rhs.score) {
    return lhs.score > rhs.score;
  }
  return lhs.id < rhs.id;
}

// Each worker owns its visit state. An epoch tag covers 64 consecutive IDs.
class BucketVisits {
 public:
  BucketVisits(size_t n, bool batched, uint8_t required_hits)
      : size_(n),
        required_hits_(required_hits),
        pairs_(required_hits == 2 ? Blocks(n) : 0),
        counts_(required_hits > 2 ? n : 0),
        bits_(required_hits == 1 ? Blocks(n) : 0),
        epochs_(batched ? bits_.size() : 0),
        state_(epochs_.empty() ? State::Plain : State::Tagged) {}

  void NextQuery() {
    if (required_hits_ == 1) {
      AdvanceEpoch();
    } else {
      state_ = State::NeedsReset;
    }
  }

  // Return true when the caller has enough eligible candidates.
  template <class Admit>
  bool ScanBucket(const std::vector<idx_t>& ids, size_t table, Admit&& admit) {
    if (ids.empty()) return false;
    if (state_ == State::NeedsReset) {
      // No ID can qualify in the first bucket of a multi-hit query. If this
      // bucket alone covers most of the base, all of those IDs will be visited
      // even with a candidate limit of one. Use a sequential reset in that case.
      if (ids.size() > size_ / 2) {
        std::fill(pairs_.begin(), pairs_.end(), HitPair{});
        std::fill(counts_.begin(), counts_.end(), uint8_t{0});
        state_ = State::Plain;
      } else {
        if (epochs_.empty()) epochs_.resize(Blocks(size_));
        AdvanceEpoch();
        state_ = State::Tagged;
      }
    }
    if (state_ == State::Tagged) return Scan<true>(ids, admit);
    // Probes within a table are distinct. Before the Nth table, no ID can
    // reach N hits, so a clean workspace only needs to accumulate hits.
    if (table + 1 < required_hits_) {
      if (required_hits_ == 2) {
        for (const size_t id : ids) pairs_[id / 64].seen |= uint64_t{1} << (id % 64);
      } else {
        for (const size_t id : ids) ++counts_[id];
      }
      return false;
    }
    return Scan<false>(ids, admit);
  }

 private:
  enum class State { Plain, NeedsReset, Tagged };
  static size_t Blocks(size_t n) { return n / 64 + (n % 64 != 0); }

  void AdvanceEpoch() {
    if (++epoch_ == 0) {
      std::fill(epochs_.begin(), epochs_.end(), uint8_t{0});
      epoch_ = 1;
    }
  }

  bool FirstVisitToBlock(size_t block) {
    if (epochs_[block] == epoch_) return false;
    epochs_[block] = epoch_;
    return true;
  }

  template <bool tagged, class Admit>
  bool Scan(const std::vector<idx_t>& ids, Admit& admit) {
    if (required_hits_ == 2) {
      for (const size_t id : ids) {
        const size_t block = id / 64;
        const uint64_t mask = uint64_t{1} << (id % 64);
        auto& pair = pairs_[block];
        if (tagged && FirstVisitToBlock(block)) {
          pair = {mask, 0};
          continue;
        }
        const uint64_t first = pair.seen;
        pair.seen |= mask;
        const uint64_t newly_qualified = first & mask & ~pair.admitted;
        pair.admitted |= first & mask;
        if (newly_qualified && admit(id)) return true;
      }
    } else if (required_hits_ > 2) {
      for (const size_t id : ids) {
        const size_t block = id / 64;
        if (tagged && FirstVisitToBlock(block)) {
          const size_t first = block * 64;
          std::fill_n(counts_.data() + first,
                      std::min(size_t{64}, counts_.size() - first), uint8_t{0});
        }
        // Each encounter is a distinct table hit. Saturate after admission.
        auto& count = counts_[id];
        if (count < required_hits_ && ++count == required_hits_ && admit(id)) return true;
      }
    } else {
      for (const size_t id : ids) {
        const size_t block = id / 64;
        const uint64_t mask = uint64_t{1} << (id % 64);
        if (tagged && FirstVisitToBlock(block)) {
          bits_[block] = mask;
        } else {
          const uint64_t previous = bits_[block];
          bits_[block] = previous | mask;
          if (previous & mask) continue;
        }
        if (admit(id)) return true;
      }
    }
    return false;
  }

  struct HitPair {
    uint64_t seen = 0;
    uint64_t admitted = 0;
  };
  size_t size_;
  uint8_t required_hits_;
  std::vector<HitPair> pairs_;
  std::vector<uint8_t> counts_;
  std::vector<uint64_t> bits_;
  std::vector<uint8_t> epochs_;
  State state_;
  uint8_t epoch_ = 1;
};

}  // namespace

IndexLSH::IndexLSH(idx_t dimension, MetricType metric, LSHIndexOptions options)
    : Index(dimension, metric),
      options_(options),
      quantizer_(dimension, metric),
      code_store_(quantizer_.CodeSize()),
      score_filter_(std::make_shared<lsh_detail::ScoreFilter>()) {
  HYPERVEC_THROW_IF_NOT_FMT(
      dimension > 0 && dimension <= std::numeric_limits<int>::max(),
      "IndexLSH: dimension must be in [1, %d]",
      std::numeric_limits<int>::max());
  HYPERVEC_THROW_IF_NOT_MSG(
      metric == kMetricInnerProduct,
      "IndexLSH: random-hyperplane LSH supports kMetricInnerProduct only");
  ValidateOptions(options_);
  hyperplanes_.resize(ProjectionCount(dimension, options_));
  uint64_t random_state = options_.random_seed;
  for (float& weight : hyperplanes_) {
    weight = SymmetricRandomWeight(&random_state);
  }
  tables_.resize(options_.table_count);
  is_trained = true;
}


void IndexLSH::Train(idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT_FMT(
      n >= 0, "IndexLSH::Train: n must be non-negative, got %" PRId64,
      static_cast<int64_t>(n));
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || x != nullptr,
      "IndexLSH::Train: x must not be null when n is positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      n_total == 0, "IndexLSH::Train: a populated index cannot be retrained");
  is_trained = true;
}

void IndexLSH::ValidateVector(const float* vector,
                              const char* operation) const {
  HYPERVEC_THROW_IF_NOT_FMT(vector != nullptr, "%s: vector must not be null",
                            operation);
  for (int component = 0; component < d; ++component) {
    HYPERVEC_THROW_IF_NOT_FMT(std::isfinite(vector[component]),
                              "%s: vector components must be finite",
                              operation);
  }
}

uint64_t IndexLSH::Signature(
    const float* vector, size_t table,
    std::vector<std::pair<float, size_t>>* margins) const {
  return SignatureWithHyperplanes(vector, table, hyperplanes_, margins);
}

uint64_t IndexLSH::SignatureWithHyperplanes(
    const float* vector, size_t table, const std::vector<float>& hyperplanes,
    std::vector<std::pair<float, size_t>>* margins) const {
  uint64_t signature = 0;
  if (margins != nullptr) {
    margins->clear();
    margins->reserve(options_.bits_per_table);
  }
  const size_t table_offset = mul_no_overflow(
      mul_no_overflow(table, options_.bits_per_table,
                      "IndexLSH projection table offset"),
      static_cast<size_t>(d), "IndexLSH projection table offset");
  for (size_t bit = 0; bit < options_.bits_per_table; ++bit) {
    const float* hyperplane =
        hyperplanes.data() + table_offset + bit * static_cast<size_t>(d);
    double projection = 0.0;
    for (int component = 0; component < d; ++component) {
      projection += static_cast<double>(vector[component]) *
                    static_cast<double>(hyperplane[component]);
    }
    HYPERVEC_THROW_IF_NOT_MSG(std::isfinite(projection),
                              "IndexLSH: projection is not finite");
    if (projection >= 0.0) {
      signature |= uint64_t{1} << bit;
    }
    if (margins != nullptr) {
      margins->emplace_back(static_cast<float>(std::abs(projection)), bit);
    }
  }
  return signature;
}

std::vector<uint64_t> IndexLSH::ProbeSignatures(const float* vector,
                                                size_t table,
                                                size_t probe_count) const {
  std::vector<std::pair<float, size_t>> margins;
  const uint64_t exact = Signature(vector, table, &margins);
  std::sort(margins.begin(), margins.end(),
            [](const auto& lhs, const auto& rhs) {
              return lhs.first < rhs.first ||
                     (lhs.first == rhs.first && lhs.second < rhs.second);
            });
  std::vector<uint64_t> probes;
  probes.reserve(probe_count);
  probes.push_back(exact);
  for (size_t probe = 1; probe < probe_count; ++probe) {
    probes.push_back(exact ^ (uint64_t{1} << margins[probe - 1].second));
  }
  return probes;
}

void IndexLSH::Add(idx_t n, const float* x) {
  HYPERVEC_THROW_IF_NOT_FMT(
      n >= 0, "IndexLSH::Add: n must be non-negative, got %" PRId64,
      static_cast<int64_t>(n));
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || x != nullptr,
      "IndexLSH::Add: x must not be null when n is positive");
  HYPERVEC_THROW_IF_NOT_MSG(is_trained, "IndexLSH::Add: index is not trained");
  HYPERVEC_THROW_IF_NOT_MSG(
      n <= (std::numeric_limits<idx_t>::max)() - n_total,
      "IndexLSH::Add: vector count exceeds idx_t capacity");
  if (n == 0) {
    return;
  }

  const size_t table_count = options_.table_count;
  const size_t signature_count = mul_no_overflow(
      static_cast<size_t>(n), table_count, "IndexLSH staged signatures");
  std::vector<uint64_t> signatures(signature_count);
  {
    // Signature accumulation stays per-vector scalar-double so parallel chunks
    // reproduce the serial bit-exact bucket keys. Exceptions are captured per
    // thread and rethrown before any state is staged.
    std::exception_ptr parallel_error;
#pragma omp parallel if (n >= 8192)
    {
      std::exception_ptr thread_error;
#pragma omp for schedule(static)
      for (idx_t vector_index = 0; vector_index < n; ++vector_index) {
        if (thread_error) {
          continue;
        }
        try {
          const float* vector = x + static_cast<size_t>(vector_index) * d;
          ValidateVector(vector, "IndexLSH::Add");
          uint64_t* row = signatures.data() +
                          static_cast<size_t>(vector_index) * table_count;
          for (size_t table = 0; table < table_count; ++table) {
            row[table] = Signature(vector, table, nullptr);
          }
        } catch (...) {
          thread_error = std::current_exception();
        }
      }
#pragma omp critical
      {
        if (thread_error && !parallel_error) {
          parallel_error = thread_error;
        }
      }
    }
    if (parallel_error) {
      std::rethrow_exception(parallel_error);
    }
  }

  const size_t encoded_size =
      mul_no_overflow(static_cast<size_t>(n), quantizer_.CodeSize(),
                      "IndexLSH staged encoded vectors");
  std::vector<uint8_t> encoded(encoded_size);
  quantizer_.Encode(n, x, encoded.data());
  InMemoryCodeStore staged_store = code_store_;
  staged_store.Append(n, encoded.data());
  std::vector<HashTable> staged_tables = tables_;
  {
    // Each hash table owns an independent map, so insertion parallelizes
    // across tables without contention.
    std::exception_ptr parallel_error;
#pragma omp parallel if (table_count > 1)
    {
      std::exception_ptr thread_error;
#pragma omp for schedule(static)
      for (size_t table = 0; table < table_count; ++table) {
        if (thread_error) {
          continue;
        }
        try {
          HashTable& target = staged_tables[table];
          for (idx_t vector_index = 0; vector_index < n; ++vector_index) {
            const uint64_t signature =
                signatures[static_cast<size_t>(vector_index) * table_count +
                           table];
            target[signature].push_back(n_total + vector_index);
          }
        } catch (...) {
          thread_error = std::current_exception();
        }
      }
#pragma omp critical
      {
        if (thread_error && !parallel_error) {
          parallel_error = thread_error;
        }
      }
    }
    if (parallel_error) {
      std::rethrow_exception(parallel_error);
    }
  }

  score_filter_ = std::make_shared<lsh_detail::ScoreFilter>();
  code_store_ = std::move(staged_store);
  tables_ = std::move(staged_tables);
  n_total += n;
}

void IndexLSH::PrepareScoreFilter() const {
  if (n_total > 0 && lsh_detail::ScoreFilter::RowBytes(d) < code_store_.CodeSize()) {
    score_filter_->Prepare(code_store_.View());
  }
}

size_t IndexLSH::PrepareScoreFilterReplicas(size_t byte_budget) const {
  if (!byte_budget || !n_total || lsh_detail::ScoreFilter::RowBytes(d) >= code_store_.CodeSize()) {
    return 0;
  }
  PrepareScoreFilter();
  return score_filter_->PrepareReplicas(byte_budget);
}

void IndexLSH::Search(idx_t n, const float* x, idx_t k, float* distances,
                      idx_t* labels, const SearchParameters* params) const {
  HYPERVEC_THROW_IF_NOT_FMT(
      n >= 0, "IndexLSH::Search: n must be non-negative, got %" PRId64,
      static_cast<int64_t>(n));
  HYPERVEC_THROW_IF_NOT_FMT(
      k > 0, "IndexLSH::Search: k must be positive, got %" PRId64,
      static_cast<int64_t>(k));
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || x != nullptr,
      "IndexLSH::Search: x must not be null when n is positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || distances != nullptr,
      "IndexLSH::Search: distances must not be null when n is positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      n == 0 || labels != nullptr,
      "IndexLSH::Search: labels must not be null when n is positive");
  if (n == 0) {
    return;
  }

  size_t probe_count = options_.probe_count;
  size_t candidate_limit = options_.candidate_limit;
  size_t min_table_hits = 1;
  bool use_filter = false;
  size_t replica_budget = 0;
  if (const auto* lsh_params =
          dynamic_cast<const SearchParametersLSH*>(params)) {
    use_filter = lsh_params->use_score_filter &&
                 lsh_detail::ScoreFilter::RowBytes(d) < code_store_.CodeSize();
    replica_budget = lsh_params->score_filter_replica_bytes;
    min_table_hits = lsh_params->min_table_hits;
    if (lsh_params->probe_count != 0) {
      probe_count = lsh_params->probe_count;
    }
    if (lsh_params->candidate_limit !=
        SearchParametersLSH::kUseConfiguredCandidateLimit) {
      candidate_limit = lsh_params->candidate_limit;
    }
  }
  HYPERVEC_THROW_IF_NOT_MSG(
      probe_count > 0 && probe_count <= options_.bits_per_table + 1,
      "IndexLSH::Search: probe_count must be in [1, bits_per_table + 1]");

  HYPERVEC_THROW_IF_NOT_MSG(min_table_hits > 0 &&
      min_table_hits <= options_.table_count &&
      min_table_hits <= std::numeric_limits<uint8_t>::max(),
      "IndexLSH: min_table_hits must be in [1, min(table_count, 255)]");
  const size_t output_size =
      mul_no_overflow(static_cast<size_t>(n), static_cast<size_t>(k),
                      "IndexLSH::Search output size");
  for (idx_t i = 0; i < n; ++i) {
    ValidateVector(x + static_cast<size_t>(i) * d, "IndexLSH::Search");
  }
  std::fill_n(distances, output_size,
              -(std::numeric_limits<float>::infinity)());
  std::fill_n(labels, output_size, static_cast<idx_t>(-1));
  if (n_total == 0) {
    return;
  }

  const IDSelector* selector = params == nullptr ? nullptr : params->sel;
  const size_t base_size = static_cast<size_t>(n_total);
  const size_t max_candidates =
      candidate_limit == 0 ? base_size : std::min(candidate_limit, base_size);
  use_filter = use_filter && max_candidates > static_cast<size_t>(k);
  auto search_one = [&](idx_t query_index, DistanceComputer& distance,
                        BucketVisits& visited, const uint8_t*& filter_rows) {
    const float* query = x + static_cast<size_t>(query_index) * d;
    distance.SetQuery(query);
    std::vector<idx_t> candidates;
    if (candidate_limit != 0) {
      candidates.reserve(max_candidates);
    }
    bool limit_reached = false;
    for (size_t table = 0; table < options_.table_count && !limit_reached;
         ++table) {
      for (uint64_t signature : ProbeSignatures(query, table, probe_count)) {
        const auto bucket = tables_[table].find(signature);
        if (bucket == tables_[table].end()) {
          continue;
        }
        limit_reached = visited.ScanBucket(bucket->second, table, [&](idx_t candidate) {
          if (selector != nullptr && !selector->IsMember(candidate)) return false;
          candidates.push_back(candidate);
          return candidate_limit != 0 && candidates.size() >= candidate_limit;
        });
        if (limit_reached) {
          break;
        }
      }
    }

    // Bounded top-k heap: degenerate LSH buckets can hold hundreds of
    // thousands of candidates; a collect-then-sort pass costs O(c log c)
    // and a size-c allocation per query, while the heap costs O(c) with a
    // size-k working set. With BetterResult as the heap comparator the top
    // is the WORST member of the current top-k, which is the replacement
    // threshold (std heap semantics: comp(child, parent) true, i.e.
    // BetterResult(child, parent) like std::less for a max-heap keeps the
    // most extreme parent at the top).
    std::vector<SearchResult> heap;
    heap.reserve(std::min(static_cast<size_t>(k), candidates.size()));
    std::optional<lsh_detail::QueryBound> bound;
    if (use_filter && candidates.size() > static_cast<size_t>(k)) {
      if (const auto peak = lsh_detail::QueryBound::EncodablePeak(query, d)) {
        if (!filter_rows) {
          score_filter_->Prepare(code_store_.View());
          const bool use_replicas =
              replica_budget && score_filter_->PrepareReplicas(replica_budget) != 0;
          filter_rows = score_filter_->QueryRows(use_replicas);
        }
        bound.emplace(query, d, score_filter_->major_dimension, *peak);
      }
    }
    constexpr size_t window = 256;
    constexpr size_t group = 32;
    size_t pruned_without_prefetch = 0;
    size_t sampled = 0;
    size_t resume = 0;
    size_t pause = window;
    double upper[group];
    auto score = [&](idx_t candidate) {
      const SearchResult current{distance(candidate), candidate};
      if (heap.size() < static_cast<size_t>(k)) {
        heap.push_back(current);
        std::push_heap(heap.begin(), heap.end(), BetterResult);
      } else if (BetterResult(current, heap.front())) {
        std::pop_heap(heap.begin(), heap.end(), BetterResult);
        heap.back() = current;
        std::push_heap(heap.begin(), heap.end(), BetterResult);
      }
    };
    for (size_t i = 0; i < candidates.size();) {
      const size_t count = std::min(group, candidates.size() - i);
      if (sampled >= window) {
        if (pruned_without_prefetch * double(code_store_.CodeSize()) <=
            sampled * double(score_filter_->stride)) {
          // Re-sample later: the heap tightens and later buckets can have a
          // different score distribution. Cap the interval between samples.
          resume = i + std::min(pause, candidates.size() - i);
          pause = std::min(2 * pause, 16 * window);
        } else {
          pause = window;
        }
        pruned_without_prefetch = sampled = 0;
      }
      if (!bound || i < resume) {
        for (size_t j = 0; j < count; ++j) score(candidates[i + j]);
      } else {
        bound->UpperBounds(filter_rows, score_filter_->stride, candidates.data() + i, count, upper);
        sampled += count;
#if defined(__GNUC__) || defined(__clang__)
        const float prefetch_cutoff = heap.size() == static_cast<size_t>(k)
            ? heap.front().score : -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < count; ++j) {
          if (upper[j] >= prefetch_cutoff) {
            const auto* row = code_store_.Data() + size_t(candidates[i + j]) * code_store_.CodeSize();
            __builtin_prefetch(row, 0, 1);
          }
        }
#endif
        for (size_t j = 0; j < count; ++j) {
          if (heap.size() == static_cast<size_t>(k) && upper[j] < heap.front().score) {
#if defined(__GNUC__) || defined(__clang__)
            // Only credit a whole row when its prefetch was also avoided.
            pruned_without_prefetch += upper[j] < prefetch_cutoff;
#else
            ++pruned_without_prefetch;
#endif
            continue;
          }
          score(candidates[i + j]);
        }
      }
      i += count;
    }
    std::sort(heap.begin(), heap.end(), BetterResult);
    const size_t result_count =
        std::min(heap.size(), static_cast<size_t>(k));
    const size_t output_offset =
        static_cast<size_t>(query_index) * static_cast<size_t>(k);
    for (size_t result = 0; result < result_count; ++result) {
      distances[output_offset + result] = heap[result].score;
      labels[output_offset + result] = heap[result].id;
    }
  };

  lsh_detail::ParallelError error;
#ifdef _OPENMP
  const int workers = static_cast<int>(std::min<idx_t>(n, omp_get_max_threads()));
#pragma omp parallel num_threads(workers) if (workers > 1)
#endif
  {
    std::unique_ptr<DistanceComputer> distance;
    std::optional<BucketVisits> visited;
    const uint8_t* filter_rows = nullptr;

#pragma omp for schedule(dynamic)
    for (idx_t i = 0; i < n; ++i) {
      error.Run([&] {
        if (!visited) {
          distance = quantizer_.CreateDistanceComputer(code_store_.View());
          visited.emplace(static_cast<size_t>(n_total), n > 1,
                          static_cast<uint8_t>(min_table_hits));
        } else {
          visited->NextQuery();
        }
        search_one(i, *distance, *visited, filter_rows);
      });
    }
  }
  error.Rethrow();
}

void IndexLSH::Reset() {
  score_filter_ = std::make_shared<lsh_detail::ScoreFilter>();
  code_store_.Reset();
  tables_.clear();
  tables_.resize(options_.table_count);
  n_total = 0;
}

void IndexLSH::Reconstruct(idx_t key, float* recons) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      key >= 0 && key < n_total,
      "IndexLSH::Reconstruct: key is outside [0, n_total)");
  HYPERVEC_THROW_IF_NOT_MSG(recons != nullptr,
                            "IndexLSH::Reconstruct: output must not be null");
  quantizer_.Decode(1, code_store_.Code(key), recons);
}

DistanceComputer* IndexLSH::GetDistanceComputer() const {
  return quantizer_.CreateDistanceComputer(code_store_.View()).release();
}

void IndexLSH::RestoreState(InMemoryCodeStore code_store,
                            std::vector<float> hyperplanes) {
  HYPERVEC_THROW_IF_NOT_MSG(
      code_store.CodeSize() == quantizer_.CodeSize(),
      "IndexLSH::RestoreState: code size does not match the quantizer");
  const size_t expected_hyperplanes = ProjectionCount(d, options_);
  HYPERVEC_THROW_IF_NOT_FMT(
      hyperplanes.size() == expected_hyperplanes,
      "IndexLSH::RestoreState: expected %zu hyperplane values, got %zu",
      expected_hyperplanes, hyperplanes.size());
  for (float weight : hyperplanes) {
    HYPERVEC_THROW_IF_NOT_MSG(
        std::isfinite(weight),
        "IndexLSH::RestoreState: hyperplane values must be finite");
  }

  const idx_t restored_count = code_store.Size();
  const size_t table_count = options_.table_count;
  std::vector<HashTable> staged_tables(table_count);
  std::vector<uint64_t> signatures(mul_no_overflow(
      static_cast<size_t>(restored_count), table_count,
      "IndexLSH restored signature count"));
  {
    std::exception_ptr parallel_error;
#pragma omp parallel if (restored_count >= 8192)
    {
      std::exception_ptr thread_error;
      std::vector<float> decoded;
      try {
        decoded.resize(static_cast<size_t>(d));
      } catch (...) {
        thread_error = std::current_exception();
      }
#pragma omp for schedule(static)
      for (idx_t id = 0; id < restored_count; ++id) {
        if (thread_error) {
          continue;
        }
        try {
          quantizer_.Decode(1, code_store.Code(id), decoded.data());
          ValidateVector(decoded.data(), "IndexLSH::RestoreState");
          uint64_t* row =
              signatures.data() + static_cast<size_t>(id) * table_count;
          for (size_t table = 0; table < table_count; ++table) {
            row[table] = SignatureWithHyperplanes(decoded.data(), table,
                                                  hyperplanes, nullptr);
          }
        } catch (...) {
          thread_error = std::current_exception();
        }
      }
#pragma omp critical
      {
        if (thread_error && !parallel_error) {
          parallel_error = thread_error;
        }
      }
    }
    if (parallel_error) {
      std::rethrow_exception(parallel_error);
    }
  }
  {
    std::exception_ptr parallel_error;
#pragma omp parallel if (table_count > 1)
    {
      std::exception_ptr thread_error;
#pragma omp for schedule(static)
      for (size_t table = 0; table < table_count; ++table) {
        if (thread_error) {
          continue;
        }
        try {
          HashTable& target = staged_tables[table];
          for (idx_t id = 0; id < restored_count; ++id) {
            const uint64_t signature =
                signatures[static_cast<size_t>(id) * table_count + table];
            target[signature].push_back(id);
          }
        } catch (...) {
          thread_error = std::current_exception();
        }
      }
#pragma omp critical
      {
        if (thread_error && !parallel_error) {
          parallel_error = thread_error;
        }
      }
    }
    if (parallel_error) {
      std::rethrow_exception(parallel_error);
    }
  }

  const idx_t restored_total = code_store.Size();
  score_filter_ = std::make_shared<lsh_detail::ScoreFilter>();
  code_store_ = std::move(code_store);
  hyperplanes_ = std::move(hyperplanes);
  tables_ = std::move(staged_tables);
  n_total = restored_total;
}

}  // namespace hypervec
