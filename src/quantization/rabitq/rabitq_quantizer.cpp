/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <quantization/rabitq/rabitq_quantizer.h>
#include <utils/log/assert.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace hypervec {
namespace {

size_t NextPowerOfTwo(idx_t dimension) {
  HYPERVEC_THROW_IF_NOT_MSG(dimension > 0,
                            "RaBitQQuantizer: dimension must be positive");
  HYPERVEC_THROW_IF_NOT_MSG(
      static_cast<uint64_t>(dimension) <=
          static_cast<uint64_t>((std::numeric_limits<size_t>::max)()),
      "RaBitQQuantizer: dimension does not fit in size_t");
  const size_t target = static_cast<size_t>(dimension);
  size_t result = 1;
  while (result < target) {
    HYPERVEC_THROW_IF_NOT_MSG(
        result <= (std::numeric_limits<size_t>::max)() / 2,
        "RaBitQQuantizer: padded dimension overflows size_t");
    result *= 2;
  }
  return result;
}

uint64_t SplitMix64(uint64_t* state) {
  *state += UINT64_C(0x9E3779B97F4A7C15);
  uint64_t value = *state;
  value = (value ^ (value >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
  value = (value ^ (value >> 27)) * UINT64_C(0x94D049BB133111EB);
  return value ^ (value >> 31);
}

void Hadamard(float* values, size_t size) {
  for (size_t half = 1; half < size; half *= 2) {
    const size_t span = half * 2;
    for (size_t begin = 0; begin < size; begin += span) {
      for (size_t offset = 0; offset < half; ++offset) {
        const float lhs = values[begin + offset];
        const float rhs = values[begin + half + offset];
        values[begin + offset] = lhs + rhs;
        values[begin + half + offset] = lhs - rhs;
      }
    }
  }
  const float scale = 1.0F / std::sqrt(static_cast<float>(size));
  for (size_t i = 0; i < size; ++i) {
    values[i] *= scale;
  }
}

float SquaredNorm(const float* vector, idx_t dimension, const char* operation) {
  double norm = 0.0;
  for (idx_t i = 0; i < dimension; ++i) {
    HYPERVEC_THROW_IF_NOT_FMT(std::isfinite(vector[i]),
                              "%s: non-finite value at offset %zu", operation,
                              static_cast<size_t>(i));
    norm += static_cast<double>(vector[i]) * vector[i];
  }
  HYPERVEC_THROW_IF_NOT_FMT(
      std::isfinite(norm) &&
          norm <= static_cast<double>((std::numeric_limits<float>::max)()),
      "%s: squared norm is not representable", operation);
  return static_cast<float>(norm);
}

class RaBitQDistanceComputer final : public DistanceComputer {
 public:
  RaBitQDistanceComputer(const RaBitQQuantizer& quantizer,
                         EncodedVectorView store)
      : quantizer_(quantizer),
        store_(store),
        rotated_query_(quantizer.RotatedDimension()),
        decoded_lhs_(static_cast<size_t>(quantizer.Dimension())),
        decoded_rhs_(static_cast<size_t>(quantizer.Dimension())) {}

  void SetQuery(const float* query) override {
    HYPERVEC_THROW_IF_NOT_MSG(query != nullptr,
                              "RaBitQQuantizer: query must not be null");
    query_norm_squared_ =
        SquaredNorm(query, quantizer_.Dimension(), "RaBitQ query");
    quantizer_.Transform(query, rotated_query_.data());
    quantizer_.PrepareDistanceLut(rotated_query_.data(), &distance_lut_);
    query_ready_ = true;
  }

  float operator()(idx_t index) override {
    HYPERVEC_THROW_IF_NOT_MSG(
        query_ready_,
        "RaBitQQuantizer: SetQuery must be called before distance evaluation");
    return quantizer_.EstimateSquaredDistanceWithLut(
        query_norm_squared_, store_.Code(index), distance_lut_);
  }

  float symmetric_dis(idx_t lhs, idx_t rhs) override {
    quantizer_.Decode(1, store_.Code(lhs), decoded_lhs_.data());
    quantizer_.Decode(1, store_.Code(rhs), decoded_rhs_.data());
    double distance = 0.0;
    for (idx_t i = 0; i < quantizer_.Dimension(); ++i) {
      const double difference =
          static_cast<double>(decoded_lhs_[static_cast<size_t>(i)]) -
          decoded_rhs_[static_cast<size_t>(i)];
      distance += difference * difference;
    }
    return static_cast<float>(distance);
  }

 private:
  const RaBitQQuantizer& quantizer_;
  EncodedVectorView store_;
  std::vector<float> rotated_query_;
  RaBitQQuantizer::DistanceLut distance_lut_;
  std::vector<float> decoded_lhs_;
  std::vector<float> decoded_rhs_;
  float query_norm_squared_ = 0.0F;
  bool query_ready_ = false;
};

}  // namespace

RaBitQQuantizer::RaBitQQuantizer(idx_t dimension, uint64_t seed,
                                 int rotation_rounds)
    : dimension_(dimension),
      rotated_dimension_(NextPowerOfTwo(dimension)),
      bit_bytes_((rotated_dimension_ + 7) / 8),
      code_size_(
          add_no_overflow(bit_bytes_, 2 * sizeof(float), "RaBitQ code size")),
      seed_(seed),
      rotation_rounds_(rotation_rounds) {
  HYPERVEC_THROW_IF_NOT_MSG(
      rotation_rounds > 0 && rotation_rounds <= 16,
      "RaBitQQuantizer: rotation_rounds must be in [1, 16]");
  const size_t sign_count =
      mul_no_overflow(static_cast<size_t>(rotation_rounds_), rotated_dimension_,
                      "RaBitQ rotation signs");
  rotation_signs_.resize(sign_count);
  uint64_t state = seed_;
  for (int8_t& sign : rotation_signs_) {
    sign = (SplitMix64(&state) & 1U) == 0 ? int8_t{-1} : int8_t{1};
  }
}

void RaBitQQuantizer::ApplyRotation(float* values) const {
  for (int round = 0; round < rotation_rounds_; ++round) {
    const int8_t* signs = rotation_signs_.data() +
                          static_cast<size_t>(round) * rotated_dimension_;
    for (size_t i = 0; i < rotated_dimension_; ++i) {
      values[i] *= signs[i];
    }
    Hadamard(values, rotated_dimension_);
  }
}

void RaBitQQuantizer::ApplyInverseRotation(std::vector<float>* values) const {
  for (int round = rotation_rounds_; round-- > 0;) {
    Hadamard(values->data(), rotated_dimension_);
    const int8_t* signs = rotation_signs_.data() +
                          static_cast<size_t>(round) * rotated_dimension_;
    for (size_t i = 0; i < rotated_dimension_; ++i) {
      (*values)[i] *= signs[i];
    }
  }
}

void RaBitQQuantizer::Transform(const float* vector, float* rotated) const {
  HYPERVEC_THROW_IF_NOT_MSG(vector != nullptr && rotated != nullptr,
                            "RaBitQQuantizer::Transform: buffers are null");
  SquaredNorm(vector, dimension_, "RaBitQQuantizer::Transform");
  std::memmove(rotated, vector,
               static_cast<size_t>(dimension_) * sizeof(float));
  std::fill(rotated + dimension_, rotated + rotated_dimension_, 0.0F);
  ApplyRotation(rotated);
}

void RaBitQQuantizer::InverseTransform(const float* rotated,
                                       float* vector) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      rotated != nullptr && vector != nullptr,
      "RaBitQQuantizer::InverseTransform: buffers are null");
  std::vector<float> values(rotated, rotated + rotated_dimension_);
  for (size_t i = 0; i < values.size(); ++i) {
    HYPERVEC_THROW_IF_NOT_FMT(
        std::isfinite(values[i]),
        "RaBitQQuantizer::InverseTransform: non-finite value at offset %zu", i);
  }
  ApplyInverseRotation(&values);
  std::copy(values.begin(), values.begin() + dimension_, vector);
}

float RaBitQQuantizer::ReadFactor(const uint8_t* code, size_t offset) const {
  float value;
  std::memcpy(&value, code + bit_bytes_ + offset, sizeof(value));
  return value;
}

void RaBitQQuantizer::WriteFactor(float value, size_t offset,
                                  uint8_t* code) const {
  std::memcpy(code + bit_bytes_ + offset, &value, sizeof(value));
}

void RaBitQQuantizer::TrainImpl(idx_t /*count*/, const float* /*vectors*/) {}

void RaBitQQuantizer::EncodeImpl(idx_t count, const float* vectors,
                                 uint8_t* codes) const {
  std::vector<float> rotated(rotated_dimension_);
  for (idx_t row = 0; row < count; ++row) {
    const float* vector = vectors + row * dimension_;
    uint8_t* code = codes + static_cast<size_t>(row) * code_size_;
    std::memset(code, 0, code_size_);
    const float norm_squared =
        SquaredNorm(vector, dimension_, "RaBitQQuantizer::Encode");
    // SquaredNorm above already validated the input; reuse the batch scratch
    // instead of allocating a padded vector and validating it again per row.
    std::copy(vector, vector + dimension_, rotated.begin());
    std::fill(rotated.begin() + dimension_, rotated.end(), 0.0F);
    ApplyRotation(rotated.data());

    double absolute_sum = 0.0;
    for (size_t i = 0; i < rotated_dimension_; ++i) {
      if (rotated[i] >= 0.0F) {
        code[i / 8] |= static_cast<uint8_t>(1U << (i % 8));
      }
      absolute_sum += std::abs(static_cast<double>(rotated[i]));
    }
    const float scale =
        norm_squared == 0.0F
            ? 0.0F
            : static_cast<float>(static_cast<double>(norm_squared) /
                                 absolute_sum);
    HYPERVEC_THROW_IF_NOT_MSG(
        std::isfinite(scale),
        "RaBitQQuantizer::Encode: correction factor is not finite");
    WriteFactor(norm_squared, 0, code);
    WriteFactor(scale, sizeof(float), code);
  }
}

void RaBitQQuantizer::DecodeImpl(idx_t count, const uint8_t* codes,
                                 float* vectors) const {
  std::vector<float> rotated(rotated_dimension_);
  const float inverse_root_dimension =
      1.0F / std::sqrt(static_cast<float>(rotated_dimension_));
  for (idx_t row = 0; row < count; ++row) {
    const uint8_t* code = codes + static_cast<size_t>(row) * code_size_;
    const float norm_squared = ReadFactor(code, 0);
    HYPERVEC_THROW_IF_NOT_MSG(
        std::isfinite(norm_squared) && norm_squared >= 0.0F,
        "RaBitQQuantizer::Decode: invalid squared norm");
    const float magnitude = std::sqrt(norm_squared) * inverse_root_dimension;
    for (size_t i = 0; i < rotated_dimension_; ++i) {
      const bool positive = (code[i / 8] & (1U << (i % 8))) != 0;
      rotated[i] = positive ? magnitude : -magnitude;
    }
    InverseTransform(rotated.data(), vectors + row * dimension_);
  }
}

float RaBitQQuantizer::EstimateSquaredDistance(const float* rotated_query,
                                               float query_norm_squared,
                                               const uint8_t* code) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      rotated_query != nullptr && code != nullptr,
      "RaBitQQuantizer::EstimateSquaredDistance: buffers are null");
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(query_norm_squared) && query_norm_squared >= 0.0F,
      "RaBitQQuantizer::EstimateSquaredDistance: invalid query norm");
  const float vector_norm_squared = ReadFactor(code, 0);
  const float scale = ReadFactor(code, sizeof(float));
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(vector_norm_squared) && vector_norm_squared >= 0.0F &&
          std::isfinite(scale) && scale >= 0.0F,
      "RaBitQQuantizer::EstimateSquaredDistance: invalid code factors");

  double signed_sum = 0.0;
  for (size_t i = 0; i < rotated_dimension_; ++i) {
    HYPERVEC_THROW_IF_NOT_FMT(
        std::isfinite(rotated_query[i]),
        "RaBitQQuantizer::EstimateSquaredDistance: non-finite query value at "
        "offset %zu",
        i);
    const bool positive = (code[i / 8] & (1U << (i % 8))) != 0;
    signed_sum += positive ? rotated_query[i] : -rotated_query[i];
  }
  const double estimated = static_cast<double>(query_norm_squared) +
                           vector_norm_squared -
                           2.0 * static_cast<double>(scale) * signed_sum;
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(estimated),
      "RaBitQQuantizer::EstimateSquaredDistance: estimate is not finite");
  return static_cast<float>(std::max(0.0, estimated));
}

void RaBitQQuantizer::PrepareDistanceLut(const float* rotated_query,
                                         DistanceLut* lut) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      rotated_query != nullptr && lut != nullptr,
      "RaBitQQuantizer::PrepareDistanceLut: buffers are null");
  lut->resize(bit_bytes_ * 2);
  for (size_t nibble = 0; nibble < lut->size(); ++nibble) {
    float values[4] = {};
    for (size_t bit = 0; bit < 4; ++bit) {
      const size_t offset = nibble * 4 + bit;
      if (offset < rotated_dimension_) {
        HYPERVEC_THROW_IF_NOT_FMT(std::isfinite(rotated_query[offset]),
                                  "RaBitQQuantizer::PrepareDistanceLut: "
                                  "non-finite query value at offset %zu",
                                  offset);
        values[bit] = rotated_query[offset];
      }
    }
    // Start at the all-negative sign pattern.  Flipping bit i adds 2*q[i].
    // This dependency tree produces all sixteen entries with 15 additions
    // instead of evaluating four signed terms for every entry.
    auto& out = (*lut)[nibble];
    const float twice0 = 2.0F * values[0];
    const float twice1 = 2.0F * values[1];
    const float twice2 = 2.0F * values[2];
    const float twice3 = 2.0F * values[3];
    out[0] = ((-values[0] - values[1]) - values[2]) - values[3];
    out[1] = out[0] + twice0;
    out[2] = out[0] + twice1;
    out[3] = out[2] + twice0;
    out[4] = out[0] + twice2;
    out[5] = out[4] + twice0;
    out[6] = out[4] + twice1;
    out[7] = out[6] + twice0;
    out[8] = out[0] + twice3;
    out[9] = out[8] + twice0;
    out[10] = out[8] + twice1;
    out[11] = out[10] + twice0;
    out[12] = out[8] + twice2;
    out[13] = out[12] + twice0;
    out[14] = out[12] + twice1;
    out[15] = out[14] + twice0;
  }
}

float RaBitQQuantizer::EstimateSquaredDistanceWithLut(
    float query_norm_squared, const uint8_t* code,
    const DistanceLut& lut) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      code != nullptr && lut.size() == bit_bytes_ * 2,
      "RaBitQQuantizer::EstimateSquaredDistanceWithLut: invalid buffers");
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(query_norm_squared) && query_norm_squared >= 0.0F,
      "RaBitQQuantizer::EstimateSquaredDistanceWithLut: invalid query norm");
  const float vector_norm_squared = ReadFactor(code, 0);
  const float scale = ReadFactor(code, sizeof(float));
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(vector_norm_squared) && vector_norm_squared >= 0.0F &&
          std::isfinite(scale) && scale >= 0.0F,
      "RaBitQQuantizer::EstimateSquaredDistanceWithLut: invalid code factors");
  const auto lookup = [&](size_t byte) {
    const uint8_t bits = code[byte];
    return lut[byte * 2][bits & 15U] + lut[byte * 2 + 1][bits >> 4];
  };
  // Break the serial lookup/add chain while using float accumulators for
  // signed sums and near-zero estimates. No ISA or code-layout dependency.
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  size_t byte = 0;
  for (; byte + 4 <= bit_bytes_; byte += 4) {
    s0 += lookup(byte);
    s1 += lookup(byte + 1);
    s2 += lookup(byte + 2);
    s3 += lookup(byte + 3);
  }
  float signed_sum = (s0 + s1) + (s2 + s3);
  for (; byte < bit_bytes_; ++byte) signed_sum += lookup(byte);
  const float estimated = query_norm_squared + vector_norm_squared -
                          2.0F * scale * signed_sum;
  HYPERVEC_THROW_IF_NOT_MSG(std::isfinite(estimated),
                            "RaBitQQuantizer::EstimateSquaredDistanceWithLut: "
                            "estimate is not finite");
  return std::max(0.0F, estimated);
}

void RaBitQQuantizer::EstimateSquaredDistancesWithLut(
    float query_norm_squared, const uint8_t* codes, size_t count,
    const DistanceLut& lut, float* distances) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      (count == 0 || (codes != nullptr && distances != nullptr)) &&
          lut.size() == bit_bytes_ * 2,
      "RaBitQQuantizer::EstimateSquaredDistancesWithLut: invalid buffers");
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(query_norm_squared) && query_norm_squared >= 0.0F,
      "RaBitQQuantizer::EstimateSquaredDistancesWithLut: invalid query norm");

#if defined(HYPERVEC_RABITQ_BATCH16)
  {
  size_t row = 0;
  for (; row + 16 <= count; row += 16) {
    const uint8_t* batch = codes + row * code_size_;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    float s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    float s8 = 0, s9 = 0, s10 = 0, s11 = 0;
    float s12 = 0, s13 = 0, s14 = 0, s15 = 0;
    for (size_t byte = 0; byte < bit_bytes_; ++byte) {
      const float* low = lut[byte * 2].data();
      const float* high = lut[byte * 2 + 1].data();
#define HYPERVEC_RABITQ_ACCUMULATE16(LANE, SUM)              \
  do {                                                        \
    const uint8_t bits = batch[(LANE) * code_size_ + byte];   \
    (SUM) += low[bits & 15U] + high[bits >> 4];               \
  } while (false)
      HYPERVEC_RABITQ_ACCUMULATE16(0, s0);
      HYPERVEC_RABITQ_ACCUMULATE16(1, s1);
      HYPERVEC_RABITQ_ACCUMULATE16(2, s2);
      HYPERVEC_RABITQ_ACCUMULATE16(3, s3);
      HYPERVEC_RABITQ_ACCUMULATE16(4, s4);
      HYPERVEC_RABITQ_ACCUMULATE16(5, s5);
      HYPERVEC_RABITQ_ACCUMULATE16(6, s6);
      HYPERVEC_RABITQ_ACCUMULATE16(7, s7);
      HYPERVEC_RABITQ_ACCUMULATE16(8, s8);
      HYPERVEC_RABITQ_ACCUMULATE16(9, s9);
      HYPERVEC_RABITQ_ACCUMULATE16(10, s10);
      HYPERVEC_RABITQ_ACCUMULATE16(11, s11);
      HYPERVEC_RABITQ_ACCUMULATE16(12, s12);
      HYPERVEC_RABITQ_ACCUMULATE16(13, s13);
      HYPERVEC_RABITQ_ACCUMULATE16(14, s14);
      HYPERVEC_RABITQ_ACCUMULATE16(15, s15);
#undef HYPERVEC_RABITQ_ACCUMULATE16
    }
    const float sums[16] = {s0,  s1,  s2,  s3,  s4,  s5,  s6,  s7,
                            s8,  s9,  s10, s11, s12, s13, s14, s15};
    for (size_t lane = 0; lane < 16; ++lane) {
      const uint8_t* code = batch + lane * code_size_;
      const float vector_norm_squared = ReadFactor(code, 0);
      const float scale = ReadFactor(code, sizeof(float));
      const float estimated = query_norm_squared + vector_norm_squared -
                              2.0F * scale * sums[lane];
      HYPERVEC_THROW_IF_NOT_MSG(
          std::isfinite(vector_norm_squared) && vector_norm_squared >= 0.0F &&
              std::isfinite(scale) && scale >= 0.0F && std::isfinite(estimated),
          "RaBitQQuantizer batch: invalid code factors or distance");
      distances[row + lane] = std::max(0.0F, estimated);
    }
  }
  for (; row < count; ++row) {
    distances[row] = EstimateSquaredDistanceWithLut(
        query_norm_squared, codes + row * code_size_, lut);
  }
  return;
  }
#elif defined(HYPERVEC_RABITQ_BATCH8)
  {
  // Eight independent codes hide scalar LUT latency while using only one
  // accumulator per code.  The LUT row addresses are shared across all eight
  // codes, reducing address-generation pressure on in-order ARM cores.
  size_t row = 0;
  for (; row + 8 <= count; row += 8) {
    const uint8_t* code0 = codes + (row + 0) * code_size_;
    const uint8_t* code1 = codes + (row + 1) * code_size_;
    const uint8_t* code2 = codes + (row + 2) * code_size_;
    const uint8_t* code3 = codes + (row + 3) * code_size_;
    const uint8_t* code4 = codes + (row + 4) * code_size_;
    const uint8_t* code5 = codes + (row + 5) * code_size_;
    const uint8_t* code6 = codes + (row + 6) * code_size_;
    const uint8_t* code7 = codes + (row + 7) * code_size_;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    float s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    for (size_t byte = 0; byte < bit_bytes_; ++byte) {
      const float* low = lut[byte * 2].data();
      const float* high = lut[byte * 2 + 1].data();
#define HYPERVEC_RABITQ_ACCUMULATE8(CODE, SUM)       \
  do {                                                \
    const uint8_t bits = (CODE)[byte];                \
    (SUM) += low[bits & 15U] + high[bits >> 4];       \
  } while (false)
      HYPERVEC_RABITQ_ACCUMULATE8(code0, s0);
      HYPERVEC_RABITQ_ACCUMULATE8(code1, s1);
      HYPERVEC_RABITQ_ACCUMULATE8(code2, s2);
      HYPERVEC_RABITQ_ACCUMULATE8(code3, s3);
      HYPERVEC_RABITQ_ACCUMULATE8(code4, s4);
      HYPERVEC_RABITQ_ACCUMULATE8(code5, s5);
      HYPERVEC_RABITQ_ACCUMULATE8(code6, s6);
      HYPERVEC_RABITQ_ACCUMULATE8(code7, s7);
#undef HYPERVEC_RABITQ_ACCUMULATE8
    }
    const float sums[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    const uint8_t* batch_codes[8] = {code0, code1, code2, code3,
                                     code4, code5, code6, code7};
    for (size_t lane = 0; lane < 8; ++lane) {
      const float vector_norm_squared = ReadFactor(batch_codes[lane], 0);
      const float scale = ReadFactor(batch_codes[lane], sizeof(float));
      const float estimated = query_norm_squared + vector_norm_squared -
                              2.0F * scale * sums[lane];
      HYPERVEC_THROW_IF_NOT_MSG(
          std::isfinite(vector_norm_squared) && vector_norm_squared >= 0.0F &&
              std::isfinite(scale) && scale >= 0.0F && std::isfinite(estimated),
          "RaBitQQuantizer batch: invalid code factors or distance");
      distances[row + lane] = std::max(0.0F, estimated);
    }
  }
  for (; row < count; ++row) {
    distances[row] = EstimateSquaredDistanceWithLut(
        query_norm_squared, codes + row * code_size_, lut);
  }
  return;
  }
#elif (defined(__aarch64__) && !defined(HYPERVEC_RABITQ_BATCH4)) || \
    defined(HYPERVEC_RABITQ_BATCH2)
  {
  // AArch64 has substantially fewer registers available to this scalar
  // table-lookup kernel after address state is accounted for. Four codes make
  // GCC spill the sixteen double accumulators; two codes retain latency
  // overlap without adding stack traffic.
  size_t row = 0;
  for (; row + 2 <= count; row += 2) {
    const uint8_t* code0 = codes + row * code_size_;
    const uint8_t* code1 = code0 + code_size_;
    float s00 = 0, s01 = 0, s02 = 0, s03 = 0;
    float s10 = 0, s11 = 0, s12 = 0, s13 = 0;
    size_t byte = 0;
    for (; byte + 4 <= bit_bytes_; byte += 4) {
#define HYPERVEC_RABITQ_ACCUMULATE_ARM(CODE, B, SUM)                 \
  do {                                                               \
    const uint8_t bits = (CODE)[(B)];                                 \
    (SUM) += lut[(B) * 2][bits & 15U] + lut[(B) * 2 + 1][bits >> 4]; \
  } while (false)
      HYPERVEC_RABITQ_ACCUMULATE_ARM(code0, byte, s00);
      HYPERVEC_RABITQ_ACCUMULATE_ARM(code1, byte, s10);
      HYPERVEC_RABITQ_ACCUMULATE_ARM(code0, byte + 1, s01);
      HYPERVEC_RABITQ_ACCUMULATE_ARM(code1, byte + 1, s11);
      HYPERVEC_RABITQ_ACCUMULATE_ARM(code0, byte + 2, s02);
      HYPERVEC_RABITQ_ACCUMULATE_ARM(code1, byte + 2, s12);
      HYPERVEC_RABITQ_ACCUMULATE_ARM(code0, byte + 3, s03);
      HYPERVEC_RABITQ_ACCUMULATE_ARM(code1, byte + 3, s13);
    }
    for (; byte < bit_bytes_; ++byte) {
      HYPERVEC_RABITQ_ACCUMULATE_ARM(code0, byte, s00);
      HYPERVEC_RABITQ_ACCUMULATE_ARM(code1, byte, s10);
    }
#undef HYPERVEC_RABITQ_ACCUMULATE_ARM
    const float sums[2] = {(s00 + s01) + (s02 + s03),
                           (s10 + s11) + (s12 + s13)};
    const uint8_t* batch_codes[2] = {code0, code1};
    for (size_t lane = 0; lane < 2; ++lane) {
      const float vector_norm_squared = ReadFactor(batch_codes[lane], 0);
      const float scale = ReadFactor(batch_codes[lane], sizeof(float));
      const float estimated = query_norm_squared + vector_norm_squared -
                              2.0F * scale * sums[lane];
      HYPERVEC_THROW_IF_NOT_MSG(
          std::isfinite(vector_norm_squared) && vector_norm_squared >= 0.0F &&
              std::isfinite(scale) && scale >= 0.0F && std::isfinite(estimated),
          "RaBitQQuantizer batch: invalid code factors or distance");
      distances[row + lane] = std::max(0.0F, estimated);
    }
  }
  for (; row < count; ++row) {
    distances[row] = EstimateSquaredDistanceWithLut(
        query_norm_squared, codes + row * code_size_, lut);
  }
  return;
  }
#endif

  // Four independent codes hide the dependent LUT-load/add latency without
  // requiring an ISA-specific gather. Keep the same four partial sums and
  // reduction order as the scalar kernel so rankings and recall are stable.
  size_t row = 0;
  for (; row + 4 <= count; row += 4) {
    const uint8_t* code0 = codes + (row + 0) * code_size_;
    const uint8_t* code1 = codes + (row + 1) * code_size_;
    const uint8_t* code2 = codes + (row + 2) * code_size_;
    const uint8_t* code3 = codes + (row + 3) * code_size_;
    float s00 = 0, s01 = 0, s02 = 0, s03 = 0;
    float s10 = 0, s11 = 0, s12 = 0, s13 = 0;
    float s20 = 0, s21 = 0, s22 = 0, s23 = 0;
    float s30 = 0, s31 = 0, s32 = 0, s33 = 0;
    size_t byte = 0;
    for (; byte + 4 <= bit_bytes_; byte += 4) {
#define HYPERVEC_RABITQ_ACCUMULATE(CODE, B, SUM)                     \
  do {                                                               \
    const uint8_t bits = (CODE)[(B)];                                 \
    (SUM) += lut[(B) * 2][bits & 15U] + lut[(B) * 2 + 1][bits >> 4]; \
  } while (false)
      HYPERVEC_RABITQ_ACCUMULATE(code0, byte, s00);
      HYPERVEC_RABITQ_ACCUMULATE(code1, byte, s10);
      HYPERVEC_RABITQ_ACCUMULATE(code2, byte, s20);
      HYPERVEC_RABITQ_ACCUMULATE(code3, byte, s30);
      HYPERVEC_RABITQ_ACCUMULATE(code0, byte + 1, s01);
      HYPERVEC_RABITQ_ACCUMULATE(code1, byte + 1, s11);
      HYPERVEC_RABITQ_ACCUMULATE(code2, byte + 1, s21);
      HYPERVEC_RABITQ_ACCUMULATE(code3, byte + 1, s31);
      HYPERVEC_RABITQ_ACCUMULATE(code0, byte + 2, s02);
      HYPERVEC_RABITQ_ACCUMULATE(code1, byte + 2, s12);
      HYPERVEC_RABITQ_ACCUMULATE(code2, byte + 2, s22);
      HYPERVEC_RABITQ_ACCUMULATE(code3, byte + 2, s32);
      HYPERVEC_RABITQ_ACCUMULATE(code0, byte + 3, s03);
      HYPERVEC_RABITQ_ACCUMULATE(code1, byte + 3, s13);
      HYPERVEC_RABITQ_ACCUMULATE(code2, byte + 3, s23);
      HYPERVEC_RABITQ_ACCUMULATE(code3, byte + 3, s33);
    }
    // Power-of-two padded dimensions make bit_bytes_ a multiple of four for
    // production dimensions, but retain a general tail for small test cases.
    for (; byte < bit_bytes_; ++byte) {
      HYPERVEC_RABITQ_ACCUMULATE(code0, byte, s00);
      HYPERVEC_RABITQ_ACCUMULATE(code1, byte, s10);
      HYPERVEC_RABITQ_ACCUMULATE(code2, byte, s20);
      HYPERVEC_RABITQ_ACCUMULATE(code3, byte, s30);
    }
#undef HYPERVEC_RABITQ_ACCUMULATE

    const float sums[4] = {(s00 + s01) + (s02 + s03),
                           (s10 + s11) + (s12 + s13),
                           (s20 + s21) + (s22 + s23),
                           (s30 + s31) + (s32 + s33)};
    const uint8_t* batch_codes[4] = {code0, code1, code2, code3};
    for (size_t lane = 0; lane < 4; ++lane) {
      const float vector_norm_squared = ReadFactor(batch_codes[lane], 0);
      const float scale = ReadFactor(batch_codes[lane], sizeof(float));
      const float estimated = query_norm_squared + vector_norm_squared -
                              2.0F * scale * sums[lane];
      HYPERVEC_THROW_IF_NOT_MSG(
          std::isfinite(vector_norm_squared) && vector_norm_squared >= 0.0F &&
              std::isfinite(scale) && scale >= 0.0F && std::isfinite(estimated),
          "RaBitQQuantizer batch: invalid code factors or distance");
      distances[row + lane] = std::max(0.0F, estimated);
    }
  }
  for (; row < count; ++row) {
    distances[row] = EstimateSquaredDistanceWithLut(
        query_norm_squared, codes + row * code_size_, lut);
  }
}

std::unique_ptr<DistanceComputer> RaBitQQuantizer::CreateDistanceComputerImpl(
    EncodedVectorView store) const {
  return std::make_unique<RaBitQDistanceComputer>(*this, std::move(store));
}

void RaBitQQuantizer::PrepareSimdQuery(const float* rotated_query,
                                       SimdQueryContext* ctx) const {
  HYPERVEC_THROW_IF_NOT_MSG(rotated_query != nullptr && ctx != nullptr,
                            "RaBitQQuantizer::PrepareSimdQuery: null pointer");

  // ==== POPCOUNT 路径 prepare：4-bit SQ 量化 + 位平面重排 ====
  // 契约（rabitq_kernels.h）：4 个平面 word 连续，每平面
  // (bit_bytes_+7)/8 个 uint64 words，尾 word 零填充以屏蔽码侧越界位。
  const size_t total_words = (bit_bytes_ + 7) / 8;

  float v_min = rotated_query[0], v_max = rotated_query[0];
  for (size_t i = 0; i < rotated_dimension_; ++i) {
    HYPERVEC_THROW_IF_NOT_FMT(
        std::isfinite(rotated_query[i]),
        "RaBitQQuantizer::PrepareSimdQuery: non-finite query value at "
        "offset %zu",
        i);
    v_min = (rotated_query[i] < v_min) ? rotated_query[i] : v_min;
    v_max = (rotated_query[i] > v_max) ? rotated_query[i] : v_max;
  }
  const float delta = (v_max - v_min) / 15.0F;
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(v_min) && std::isfinite(v_max) && std::isfinite(delta),
      "RaBitQQuantizer::PrepareSimdQuery: query range is not finite");
  const float inv_delta = (delta > 1e-12F) ? 1.0F / delta : 0.0F;
  ctx->sq_v_min = v_min;
  ctx->sq_delta = delta;

  // 第一遍：SQ 量化值平铺循环（round+clamp+求和，无内嵌位操作，
  // 标量管线友好；微基准 SQ 区间退化时 inv_delta=0 全部落 0 值）
  ctx->sq_vals.resize(rotated_dimension_);
  uint64_t sum = 0;
  for (size_t i = 0; i < rotated_dimension_; ++i) {
    int sq_val =
        static_cast<int>(std::round((rotated_query[i] - v_min) * inv_delta));
    sq_val = (sq_val < 0) ? 0 : (sq_val > 15 ? 15 : sq_val);
    ctx->sq_vals[i] = static_cast<uint8_t>(sq_val);
    sum += static_cast<uint64_t>(sq_val);
  }
  ctx->sq_sum = static_cast<float>(sum);

  // 第二遍：平面 scatter，外层平面内层维度（每平面 word 顺序本地化）
  ctx->sq_planes.resize(4 * total_words);
  std::fill(ctx->sq_planes.begin(), ctx->sq_planes.end(), 0);
  for (size_t k = 0; k < 4; ++k) {
    uint64_t* pk = ctx->sq_planes.data() + k * total_words;
    for (size_t i = 0; i < rotated_dimension_; ++i) {
      if ((ctx->sq_vals[i] >> k) & 1U) {
        const size_t byte = i / 8;
        const size_t word = byte / 8;
        const size_t shift = (byte % 8) * 8 + (i % 8);
        pk[word] |= (std::uint64_t{1} << shift);
      }
    }
  }
  ctx->popcnt_fn = rabitq_kernels::ResolvePopcntStats();
}

float RaBitQQuantizer::EstimateSquaredDistancePopcnt(
    float query_norm_squared, const uint8_t* code,
    const SimdQueryContext& ctx) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      code != nullptr,
      "RaBitQQuantizer::EstimateSquaredDistancePopcnt: null code");
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(query_norm_squared) && query_norm_squared >= 0.0F,
      "RaBitQQuantizer::EstimateSquaredDistancePopcnt: invalid query norm");
  const size_t expected_words = (bit_bytes_ + 7) / 8;
  HYPERVEC_THROW_IF_NOT_MSG(
      ctx.sq_planes.size() == 4 * expected_words &&
          std::isfinite(ctx.sq_v_min) && std::isfinite(ctx.sq_delta) &&
          ctx.sq_delta >= 0.0F && std::isfinite(ctx.sq_sum) &&
          ctx.sq_sum >= 0.0F,
      "RaBitQQuantizer::EstimateSquaredDistancePopcnt: invalid query "
      "context");
  const float vector_norm_squared = ReadFactor(code, 0);
  const float scale = ReadFactor(code, sizeof(float));
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(vector_norm_squared) && vector_norm_squared >= 0.0F &&
          std::isfinite(scale) && scale >= 0.0F,
      "RaBitQQuantizer::EstimateSquaredDistancePopcnt: invalid code "
      "factors");

  // ==== POPCOUNT 内核：4-bit SQ + AND + POPCNT（rabitq_kernels 分派）====
  // signed_sum = v_min*(2*ones - d) + delta*cross_sum，
  //   cross_sum = 2*cross - sum_sq，cross/ones 由分派内核一次性返回。
  const rabitq_kernels::PopcntStatsFn fn =
      ctx.popcnt_fn != nullptr ? ctx.popcnt_fn
                               : rabitq_kernels::ResolvePopcntStats();
  const rabitq_kernels::PopcntStats stats =
      fn(code, reinterpret_cast<const uint8_t*>(ctx.sq_planes.data()),
         bit_bytes_, rotated_dimension_);

  const double cross_sum =
      2.0 * static_cast<double>(stats.cross) - static_cast<double>(ctx.sq_sum);
  const double signed_sum =
      static_cast<double>(ctx.sq_v_min) *
          (2.0 * static_cast<double>(stats.ones) -
           static_cast<double>(rotated_dimension_)) +
      static_cast<double>(ctx.sq_delta) * cross_sum;
  const double estimated =
      static_cast<double>(query_norm_squared) + vector_norm_squared -
      2.0 * static_cast<double>(scale) * signed_sum;
  HYPERVEC_THROW_IF_NOT_MSG(
      std::isfinite(estimated),
      "RaBitQQuantizer::EstimateSquaredDistancePopcnt: estimate is not "
      "finite");
  return static_cast<float>(std::max(0.0, estimated));
}

}  // namespace hypervec
