/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <persistence/index_write_utils.h>
#include <index/ivf/index_ivf_flat.h>
#include <index/ivf/inverted_list_scanner.h>
#include <invlists/inverted_lists.h>
#include <quantization/quantizer.h>
#include <utils/distances/extra_distances.h>
#include <utils/distances/distances_dispatch.h>
#include <utils/log/assert.h>

#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>
#if defined(__x86_64__)
#include <cpuid.h>
#endif

namespace hypervec {
namespace {

template <typename VectorDistanceType>
class FlatInvertedListScanner final : public InvertedListScanner {
 public:
  FlatInvertedListScanner(MetricType metric, size_t code_size,
                          VectorDistanceType distance, bool use_batch4)
      : InvertedListScanner(metric, code_size),
        metric_(metric),
        use_batch4_(use_batch4),
        d_(code_size / sizeof(float)),
        distance_(std::move(distance)),
        decoded_(code_size / sizeof(float)) {
    HYPERVEC_THROW_IF_NOT_MSG(
        code_size % sizeof(float) == 0,
        "FlatInvertedListScanner: code size must contain complete floats");
  }

  void SetQuery(const float* query) override {
    HYPERVEC_THROW_IF_NOT_MSG(
        query != nullptr, "FlatInvertedListScanner: query must not be null");
    query_ = query;
  }

  void SetList(idx_t /*list_no*/, float /*coarse_distance*/) override {}

  float DistanceToCode(const uint8_t* code) const override {
    HYPERVEC_THROW_IF_NOT_MSG(
        query_ != nullptr,
        "FlatInvertedListScanner: SetQuery must be called before scanning");
    if (reinterpret_cast<uintptr_t>(code) % alignof(float) == 0) {
      return distance_(query_, reinterpret_cast<const float*>(code));
    }
    std::memcpy(decoded_.data(), code, CodeSize());
    return distance_(query_, decoded_.data());
  }

  void DistancesToCodes(const uint8_t* codes, size_t count,
                        float* distances) const override {
    HYPERVEC_THROW_IF_NOT_MSG(
        query_ != nullptr,
        "FlatInvertedListScanner: SetQuery must be called before scanning");
    if (!use_batch4_ || reinterpret_cast<uintptr_t>(codes) % alignof(float) != 0) {
      InvertedListScanner::DistancesToCodes(codes, count, distances);
      return;
    }

    const float* vectors = reinterpret_cast<const float*>(codes);
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
      const float* y0 = vectors + (i + 0) * d_;
      const float* y1 = vectors + (i + 1) * d_;
      const float* y2 = vectors + (i + 2) * d_;
      const float* y3 = vectors + (i + 3) * d_;
      if (metric_ == kMetricL2) {
        fvec_L2sqr_batch_4_dispatch(query_, y0, y1, y2, y3, d_,
                                    distances[i + 0], distances[i + 1],
                                    distances[i + 2], distances[i + 3]);
      } else {
        fvec_inner_product_batch_4_dispatch(
            query_, y0, y1, y2, y3, d_, distances[i + 0], distances[i + 1],
            distances[i + 2], distances[i + 3]);
      }
    }
    for (; i < count; ++i) {
      distances[i] = distance_(query_, vectors + i * d_);
    }
  }

 private:
  MetricType metric_;
  bool use_batch4_;
  size_t d_;
  VectorDistanceType distance_;
  mutable std::vector<float> decoded_;
  const float* query_ = nullptr;
};

}  // namespace

IndexIVFFlat::IndexIVFFlat(idx_t d, idx_t nlist, MetricType metric)
    : IndexIVF(d, nlist, static_cast<size_t>(d) * sizeof(float), metric) {
#if defined(__x86_64__)
  unsigned int a, b, c, e;
  if (__get_cpuid(0, &a, &b, &c, &e)) {
    char vendor[13] = {};
    std::memcpy(vendor, &b, 4);
    std::memcpy(vendor + 4, &e, 4);
    std::memcpy(vendor + 8, &c, 4);
    use_batch4 = std::strcmp(vendor, "GenuineIntel") == 0;
  }
#endif
  HYPERVEC_THROW_IF_NOT_FMT(
      metric == kMetricL2 || metric == kMetricInnerProduct,
      "IndexIVFFlat: supports kMetricL2 and kMetricInnerProduct only, got "
      "metric=%d",
      static_cast<int>(metric));
}


void IndexIVFFlat::EncodeVectors(idx_t n, const float* x,
                                 uint8_t* codes) const {
  const FlatQuantizer quantizer(d, metric_type, metric_arg);
  quantizer.Encode(n, x, codes);
}

InvertedListScannerPtr IndexIVFFlat::CreateInvertedListScanner() const {
  return with_VectorDistance(
      static_cast<size_t>(d), metric_type, metric_arg,
      [this](auto distance) -> InvertedListScannerPtr {
        using DistanceType = decltype(distance);
        return std::make_unique<FlatInvertedListScanner<DistanceType>>(
            metric_type, invlists->code_size, std::move(distance), use_batch4);
      });
}

void IndexIVFFlat::Reconstruct(idx_t key, float* recons) const {
  for (size_t list_no = 0; list_no < static_cast<size_t>(nlist); list_no++) {
    size_t list_sz = invlists->list_size(list_no);
    if (list_sz == 0) {
      continue;
    }
    InvertedLists::ScopedIds ids(invlists, list_no);
    const idx_t* id_ptr = ids.get();
    for (size_t j = 0; j < list_sz; j++) {
      if (id_ptr[j] == key) {
        InvertedLists::ScopedCodes codes(invlists, list_no);
        const FlatQuantizer quantizer(d, metric_type, metric_arg);
        quantizer.Decode(1, codes.get() + j * quantizer.CodeSize(), recons);
        return;
      }
    }
  }
  HYPERVEC_THROW_FMT("IndexIVFFlat::Reconstruct: key %" PRId64 " not found",
                     key);
}

uint32_t IndexIVFFlat::fourcc() const {
  return hypervec::fourcc("IVFf");
}

void IndexIVFFlat::write_body(IOWriter* f) const {
  WRITE1(nlist);
  WRITE1(nprobe);
  WRITEVECTOR(centroids);

  const size_t code_size = static_cast<size_t>(d) * sizeof(float);
  for (size_t list_no = 0; list_no < nlist; list_no++) {
    const size_t sz = invlists->list_size(list_no);
    WRITE1(sz);
    if (sz == 0) {
      continue;
    }
    InvertedLists::ScopedIds ids(invlists, list_no);
    InvertedLists::ScopedCodes codes(invlists, list_no);
    WRITEANDCHECK(ids.get(), sz);
    WRITEANDCHECK(codes.get(), sz * code_size);
  }
}

}  // namespace hypervec
