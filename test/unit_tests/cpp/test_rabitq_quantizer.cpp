/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <gtest/gtest.h>
#include <quantization/rabitq/rabitq_quantizer.h>
#include <utils/log/exception.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace {

std::vector<float> MakeVectors(hypervec::idx_t count,
                               hypervec::idx_t dimension) {
  std::vector<float> vectors(static_cast<size_t>(count * dimension));
  for (hypervec::idx_t row = 0; row < count; ++row) {
    for (hypervec::idx_t column = 0; column < dimension; ++column) {
      vectors[static_cast<size_t>(row * dimension + column)] =
          static_cast<float>(((row + 3) * (column + 5) + column * column) % 31 -
                             15) /
          7.0F;
    }
  }
  return vectors;
}

float SquaredNorm(const float* vector, size_t dimension) {
  float norm = 0.0F;
  for (size_t i = 0; i < dimension; ++i) {
    norm += vector[i] * vector[i];
  }
  return norm;
}

TEST(RaBitQQuantizer, RotationRoundtripsPaddedDimensions) {
  hypervec::RaBitQQuantizer quantizer(6, 2026, 3);
  EXPECT_EQ(quantizer.RotatedDimension(), 8U);
  EXPECT_EQ(quantizer.BitBytes(), 1U);
  EXPECT_EQ(quantizer.CodeSize(), 1U + 2 * sizeof(float));
  EXPECT_FALSE(quantizer.NeedsTraining());
  EXPECT_TRUE(quantizer.IsTrained());

  const std::vector<float> vector = {1.0F, -2.0F, 3.0F, 4.0F, -5.0F, 6.0F};
  std::vector<float> rotated(quantizer.RotatedDimension());
  std::vector<float> restored(vector.size());
  quantizer.Transform(vector.data(), rotated.data());
  quantizer.InverseTransform(rotated.data(), restored.data());
  for (size_t i = 0; i < vector.size(); ++i) {
    EXPECT_NEAR(restored[i], vector[i], 2e-5F);
  }
  EXPECT_NEAR(SquaredNorm(rotated.data(), rotated.size()),
              SquaredNorm(vector.data(), vector.size()), 2e-4F);
}

TEST(RaBitQQuantizer, CodesAreDeterministicAndCompact) {
  constexpr hypervec::idx_t dimension = 64;
  const std::vector<float> vectors = MakeVectors(3, dimension);
  hypervec::RaBitQQuantizer first(dimension, 42, 3);
  hypervec::RaBitQQuantizer same(dimension, 42, 3);
  hypervec::RaBitQQuantizer different(dimension, 43, 3);
  EXPECT_EQ(first.CodeSize(), 16U);
  EXPECT_LT(first.CodeSize(), static_cast<size_t>(dimension) * sizeof(float));

  std::vector<uint8_t> first_codes(3 * first.CodeSize());
  std::vector<uint8_t> same_codes(first_codes.size());
  std::vector<uint8_t> different_codes(first_codes.size());
  first.Encode(3, vectors.data(), first_codes.data());
  same.Encode(3, vectors.data(), same_codes.data());
  different.Encode(3, vectors.data(), different_codes.data());
  EXPECT_EQ(first_codes, same_codes);
  EXPECT_NE(first_codes, different_codes);
}

TEST(RaBitQQuantizer, AsymmetricDistanceIsExactForSelfQueries) {
  constexpr hypervec::idx_t dimension = 32;
  constexpr hypervec::idx_t count = 8;
  const std::vector<float> vectors = MakeVectors(count, dimension);
  hypervec::RaBitQQuantizer quantizer(dimension, 1234, 3);
  std::vector<uint8_t> codes(static_cast<size_t>(count) * quantizer.CodeSize());
  quantizer.Encode(count, vectors.data(), codes.data());
  auto distance = quantizer.CreateDistanceComputer(
      hypervec::EncodedVectorView(codes.data(), count, quantizer.CodeSize()));

  for (hypervec::idx_t row = 0; row < count; ++row) {
    distance->SetQuery(vectors.data() + row * dimension);
    EXPECT_NEAR((*distance)(row), 0.0F, 2e-4F);
  }

  distance->SetQuery(vectors.data());
  EXPECT_THROW((*distance)(count), hypervec::HypervecException);
  const float lhs_rhs = distance->symmetric_dis(0, 1);
  const float rhs_lhs = distance->symmetric_dis(1, 0);
  EXPECT_GE(lhs_rhs, 0.0F);
  EXPECT_FLOAT_EQ(lhs_rhs, rhs_lhs);
}

TEST(RaBitQQuantizer, DecodePreservesNormForPowerOfTwoDimension) {
  constexpr hypervec::idx_t dimension = 16;
  const std::vector<float> vectors = MakeVectors(4, dimension);
  hypervec::RaBitQQuantizer quantizer(dimension);
  std::vector<uint8_t> codes(4 * quantizer.CodeSize());
  std::vector<float> decoded(vectors.size());
  quantizer.Encode(4, vectors.data(), codes.data());
  quantizer.Decode(4, codes.data(), decoded.data());

  for (size_t row = 0; row < 4; ++row) {
    EXPECT_NEAR(SquaredNorm(decoded.data() + row * dimension, dimension),
                SquaredNorm(vectors.data() + row * dimension, dimension),
                2e-4F);
  }
}

TEST(RaBitQQuantizer, PreservesNearestNeighborOnSeparatedFixture) {
  constexpr hypervec::idx_t dimension = 64;
  constexpr hypervec::idx_t count = 16;
  std::vector<float> vectors(static_cast<size_t>(count * dimension), 0.0F);
  for (hypervec::idx_t row = 0; row < count; ++row) {
    vectors[static_cast<size_t>(row * dimension + row)] = 4.0F;
  }
  hypervec::RaBitQQuantizer quantizer(dimension, 9001, 3);
  std::vector<uint8_t> codes(static_cast<size_t>(count) * quantizer.CodeSize());
  quantizer.Encode(count, vectors.data(), codes.data());
  auto distance = quantizer.CreateDistanceComputer(
      hypervec::EncodedVectorView(codes.data(), count, quantizer.CodeSize()));

  std::vector<float> query(static_cast<size_t>(dimension), 0.01F);
  for (hypervec::idx_t expected = 0; expected < count; ++expected) {
    query[static_cast<size_t>(expected)] += 4.0F;
    distance->SetQuery(query.data());
    hypervec::idx_t nearest = -1;
    float nearest_distance = (std::numeric_limits<float>::max)();
    for (hypervec::idx_t candidate = 0; candidate < count; ++candidate) {
      const float estimate = (*distance)(candidate);
      if (estimate < nearest_distance) {
        nearest_distance = estimate;
        nearest = candidate;
      }
    }
    EXPECT_EQ(nearest, expected);
    query[static_cast<size_t>(expected)] -= 4.0F;
  }
}

TEST(RaBitQQuantizer, PreparedLookupMatchesScalarEstimates) {
  for (hypervec::idx_t dimension :
       {1,  2,  3,  4,   5,   7,   8,   9,   15,  16,  17,  31,  32,  33,
        63, 64, 65, 127, 128, 129, 255, 256, 257, 300, 511, 512, 513, 1024}) {
    hypervec::RaBitQQuantizer quantizer(dimension, 2026, 3);
    const std::vector<float> vectors = MakeVectors(17, dimension);
    std::vector<uint8_t> codes(17 * quantizer.CodeSize());
    quantizer.Encode(17, vectors.data(), codes.data());
    for (hypervec::idx_t query = 0; query < 5; ++query) {
      std::vector<float> rotated(quantizer.RotatedDimension());
      const float* input = vectors.data() + query * dimension;
      quantizer.Transform(input, rotated.data());
      hypervec::RaBitQQuantizer::DistanceLut lut;
      quantizer.PrepareDistanceLut(rotated.data(), &lut);
      const float norm = SquaredNorm(input, static_cast<size_t>(dimension));
      for (size_t row = 0; row < 17; ++row) {
        const uint8_t* code = codes.data() + row * quantizer.CodeSize();
        EXPECT_NEAR(
            quantizer.EstimateSquaredDistance(rotated.data(), norm, code),
            quantizer.EstimateSquaredDistanceWithLut(norm, code, lut),
            0.0001F * (1.0F + norm))
            << "dimension=" << dimension << " row=" << row;
      }
    }
  }
}

TEST(RaBitQQuantizer, LookupMatchesSequentialSumWithUnalignedCodes) {
  for (hypervec::idx_t dimension : {1, 9, 17, 33, 65, 129, 300, 513}) {
    hypervec::RaBitQQuantizer quantizer(dimension);
    std::vector<float> rotated(quantizer.RotatedDimension());
    for (size_t i = 0; i < rotated.size(); ++i) {
      // Large opposing terms plus a small term exercise cancellation.
      rotated[i] = i % 3 == 0 ? 1024.0F : (i % 3 == 1 ? -1024.0F : 0.03125F);
    }
    hypervec::RaBitQQuantizer::DistanceLut lut;
    quantizer.PrepareDistanceLut(rotated.data(), &lut);
    for (size_t offset : {size_t{1}, size_t{3}}) {
      auto storage = std::make_unique<uint8_t[]>(offset + quantizer.CodeSize());
      uint8_t* code = storage.get() + offset;
      const float norm = 2.0F, scale = 0.25F, query_norm = 2048.0F;
      std::memcpy(code + quantizer.BitBytes(), &norm, sizeof(norm));
      std::memcpy(code + quantizer.BitBytes() + sizeof(float), &scale,
                  sizeof(scale));
      for (uint8_t pattern : {0x00, 0xff, 0x55, 0xaa, 0x1b}) {
        std::fill(code, code + quantizer.BitBytes(), pattern);
        double sum = 0;
        for (size_t byte = 0; byte < quantizer.BitBytes(); ++byte) {
          sum += lut[byte * 2][code[byte] & 15U];
          sum += lut[byte * 2 + 1][code[byte] >> 4];
        }
        const float expected = static_cast<float>(
            std::max(0.0, query_norm + norm - 2.0 * scale * sum));
        EXPECT_NEAR(
            quantizer.EstimateSquaredDistanceWithLut(query_norm, code, lut),
            expected, 1e-4F * (1.0F + std::abs(expected)))
            << "dimension=" << dimension << " pattern=" << int(pattern);
      }
    }
  }
}

TEST(RaBitQQuantizer, LookupKeepsInputAndFactorValidation) {
  hypervec::RaBitQQuantizer quantizer(300);
  std::vector<float> zero(quantizer.RotatedDimension(), 0.0F);
  std::vector<uint8_t> code(quantizer.CodeSize());
  quantizer.Encode(1, zero.data(), code.data());
  hypervec::RaBitQQuantizer::DistanceLut lut;
  quantizer.PrepareDistanceLut(zero.data(), &lut);
  EXPECT_FLOAT_EQ(quantizer.EstimateSquaredDistanceWithLut(0, code.data(), lut),
                  0);
  EXPECT_THROW(quantizer.EstimateSquaredDistanceWithLut(0, nullptr, lut),
               hypervec::HypervecException);
  EXPECT_THROW(quantizer.EstimateSquaredDistanceWithLut(0, code.data(), {}),
               hypervec::HypervecException);
  for (float invalid : {-1.0F, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_THROW(
        quantizer.EstimateSquaredDistanceWithLut(invalid, code.data(), lut),
        hypervec::HypervecException);
    for (size_t offset : {size_t{0}, sizeof(float)}) {
      auto invalid_code = code;
      std::memcpy(invalid_code.data() + quantizer.BitBytes() + offset, &invalid,
                  sizeof(invalid));
      EXPECT_THROW(
          quantizer.EstimateSquaredDistanceWithLut(0, invalid_code.data(), lut),
          hypervec::HypervecException);
    }
  }
  lut[0].fill(std::numeric_limits<float>::quiet_NaN());
  EXPECT_THROW(quantizer.EstimateSquaredDistanceWithLut(0, code.data(), lut),
               hypervec::HypervecException);
}

TEST(RaBitQQuantizer, DistanceComputerMatchesScalarAcrossQueries) {
  constexpr hypervec::idx_t dimension = 65;
  constexpr hypervec::idx_t count = 17;
  hypervec::RaBitQQuantizer quantizer(dimension, 2026, 3);
  const auto vectors = MakeVectors(count, dimension);
  std::vector<uint8_t> codes(static_cast<size_t>(count) * quantizer.CodeSize());
  quantizer.Encode(count, vectors.data(), codes.data());
  auto distance = quantizer.CreateDistanceComputer(
      hypervec::EncodedVectorView(codes.data(), count, quantizer.CodeSize()));

  for (hypervec::idx_t query = 0; query < 5; ++query) {
    const float* input = vectors.data() + query * dimension;
    std::vector<float> rotated(quantizer.RotatedDimension());
    quantizer.Transform(input, rotated.data());
    distance->SetQuery(input);
    for (hypervec::idx_t row = 0; row < count; ++row) {
      const float expected = quantizer.EstimateSquaredDistance(
          rotated.data(), SquaredNorm(input, dimension),
          codes.data() + static_cast<size_t>(row) * quantizer.CodeSize());
      EXPECT_NEAR((*distance)(row), expected,
                  0.0001F * (1.0F + SquaredNorm(input, dimension)));
    }
  }
}

TEST(RaBitQQuantizer, HandlesZeroVectorsAndRejectsInvalidState) {
  EXPECT_THROW(hypervec::RaBitQQuantizer(0), hypervec::HypervecException);
  EXPECT_THROW(hypervec::RaBitQQuantizer(4, 1, 0), hypervec::HypervecException);
  EXPECT_THROW(hypervec::RaBitQQuantizer(4, 1, 17),
               hypervec::HypervecException);

  hypervec::RaBitQQuantizer quantizer(4);
  const float zero[4] = {};
  std::vector<uint8_t> code(quantizer.CodeSize());
  float decoded[4] = {};
  quantizer.Encode(1, zero, code.data());
  quantizer.Decode(1, code.data(), decoded);
  for (float value : decoded) {
    EXPECT_FLOAT_EQ(value, 0.0F);
  }

  float invalid[4] = {0.0F, 1.0F, 2.0F,
                      (std::numeric_limits<float>::infinity)()};
  EXPECT_THROW(quantizer.Encode(1, invalid, code.data()),
               hypervec::HypervecException);
  EXPECT_THROW(quantizer.CreateDistanceComputer(hypervec::EncodedVectorView(
                   code.data(), 1, quantizer.CodeSize() + 1)),
               hypervec::HypervecException);

  const float nan = (std::numeric_limits<float>::quiet_NaN)();
  std::memcpy(code.data() + quantizer.BitBytes(), &nan, sizeof(nan));
  std::vector<float> rotated(quantizer.RotatedDimension());
  quantizer.Transform(zero, rotated.data());
  EXPECT_THROW(
      quantizer.EstimateSquaredDistance(rotated.data(), 0.0F, code.data()),
      hypervec::HypervecException);
}

TEST(RaBitQQuantizer, PopcntMatchesLutWithinQuantizationBound) {
  for (hypervec::idx_t dimension :
       {1,  2,  3,  4,   5,   7,   8,   9,   15,  16,  17,  31,  32,  33,
        63, 64, 65, 127, 128, 129, 300}) {
    hypervec::RaBitQQuantizer quantizer(dimension, 2026, 3);
    const std::vector<float> vectors = MakeVectors(17, dimension);
    std::vector<uint8_t> codes(17 * quantizer.CodeSize());
    quantizer.Encode(17, vectors.data(), codes.data());
    for (hypervec::idx_t query = 0; query < 5; ++query) {
      const float* input = vectors.data() + query * dimension;
      std::vector<float> rotated(quantizer.RotatedDimension());
      quantizer.Transform(input, rotated.data());
      const float norm = SquaredNorm(input, dimension);
      hypervec::RaBitQQuantizer::DistanceLut lut;
      quantizer.PrepareDistanceLut(rotated.data(), &lut);
      hypervec::RaBitQQuantizer::SimdQueryContext ctx;
      quantizer.PrepareSimdQuery(rotated.data(), &ctx);
      for (size_t row = 0; row < 17; ++row) {
        const uint8_t* code = codes.data() + row * quantizer.CodeSize();
        const float reference =
            quantizer.EstimateSquaredDistanceWithLut(norm, code, lut);
        const float scalar =
            quantizer.EstimateSquaredDistance(rotated.data(), norm, code);
        const float popcnt =
            quantizer.EstimateSquaredDistancePopcnt(norm, code, ctx);
        EXPECT_TRUE(std::isfinite(popcnt));
        float scale = 0.0F;
        std::memcpy(&scale, code + quantizer.BitBytes() + sizeof(float),
                    sizeof(scale));
        const double bound =
            static_cast<double>(scale) *
                static_cast<double>(quantizer.RotatedDimension()) *
                static_cast<double>(ctx.sq_delta) +
            1e-3 * (1.0 + static_cast<double>(norm));
        EXPECT_NEAR(popcnt, reference, bound)
            << "dimension=" << dimension << " row=" << row;
        EXPECT_NEAR(popcnt, scalar, bound)
            << "dimension=" << dimension << " row=" << row;
      }
    }
  }
}

TEST(RaBitQQuantizer, PopcntValidatesQueryContextAndCodeFactors) {
  hypervec::RaBitQQuantizer quantizer(16, 2026, 3);
  const std::vector<float> vectors = MakeVectors(1, 16);
  std::vector<uint8_t> code(quantizer.CodeSize());
  quantizer.Encode(1, vectors.data(), code.data());
  std::vector<float> rotated(quantizer.RotatedDimension());
  quantizer.Transform(vectors.data(), rotated.data());
  const float norm = SquaredNorm(vectors.data(), 16);
  hypervec::RaBitQQuantizer::SimdQueryContext ctx;
  quantizer.PrepareSimdQuery(rotated.data(), &ctx);

  EXPECT_THROW(quantizer.PrepareSimdQuery(nullptr, &ctx),
               hypervec::HypervecException);
  EXPECT_THROW(quantizer.PrepareSimdQuery(rotated.data(), nullptr),
               hypervec::HypervecException);
  for (float invalid : {std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
    auto bad_query = rotated;
    bad_query[0] = invalid;
    EXPECT_THROW(quantizer.PrepareSimdQuery(bad_query.data(), &ctx),
                 hypervec::HypervecException);
    bad_query = rotated;
    bad_query.back() = -invalid;
    EXPECT_THROW(quantizer.PrepareSimdQuery(bad_query.data(), &ctx),
                 hypervec::HypervecException);
  }

  EXPECT_THROW(quantizer.EstimateSquaredDistancePopcnt(norm, nullptr, ctx),
               hypervec::HypervecException);
  for (float invalid : {-1.0F, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_THROW(
        quantizer.EstimateSquaredDistancePopcnt(invalid, code.data(), ctx),
        hypervec::HypervecException);
    for (size_t offset : {size_t{0}, sizeof(float)}) {
      auto invalid_code = code;
      std::memcpy(invalid_code.data() + quantizer.BitBytes() + offset,
                  &invalid, sizeof(invalid));
      EXPECT_THROW(quantizer.EstimateSquaredDistancePopcnt(
                       norm, invalid_code.data(), ctx),
                   hypervec::HypervecException);
    }
  }

  auto bad_context = ctx;
  bad_context.sq_planes.pop_back();
  EXPECT_THROW(
      quantizer.EstimateSquaredDistancePopcnt(norm, code.data(), bad_context),
      hypervec::HypervecException);
  bad_context = ctx;
  bad_context.sq_planes.push_back(0);
  EXPECT_THROW(
      quantizer.EstimateSquaredDistancePopcnt(norm, code.data(), bad_context),
      hypervec::HypervecException);
  bad_context = ctx;
  bad_context.sq_delta = -1.0F;
  EXPECT_THROW(
      quantizer.EstimateSquaredDistancePopcnt(norm, code.data(), bad_context),
      hypervec::HypervecException);
  bad_context = ctx;
  bad_context.sq_sum = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(
      quantizer.EstimateSquaredDistancePopcnt(norm, code.data(), bad_context),
      hypervec::HypervecException);
}

TEST(RaBitQQuantizer, PopcntMasksPaddingBitsBeyondRotatedDimension) {
  for (hypervec::idx_t dimension : {1, 2, 4}) {
    hypervec::RaBitQQuantizer quantizer(dimension, 2026, 3);
    const std::vector<float> vectors = MakeVectors(1, dimension);
    std::vector<uint8_t> clean(quantizer.CodeSize());
    quantizer.Encode(1, vectors.data(), clean.data());
    std::vector<float> rotated(quantizer.RotatedDimension());
    quantizer.Transform(vectors.data(), rotated.data());
    const float norm = SquaredNorm(vectors.data(), dimension);
    hypervec::RaBitQQuantizer::SimdQueryContext ctx;
    quantizer.PrepareSimdQuery(rotated.data(), &ctx);
    const float expected =
        quantizer.EstimateSquaredDistancePopcnt(norm, clean.data(), ctx);

    std::vector<uint8_t> padded = clean;
    const size_t valid = quantizer.RotatedDimension();
    padded[quantizer.BitBytes() - 1] |=
        static_cast<uint8_t>(0xFFU << valid);
    const float polluted =
        quantizer.EstimateSquaredDistancePopcnt(norm, padded.data(), ctx);
    EXPECT_FLOAT_EQ(polluted, expected) << "dimension=" << dimension;
  }
}

TEST(RaBitQQuantizer, PopcntKernelsMaskTailBitsConsistently) {
  const uint8_t code = 0xFF;
  const uint64_t planes[4] = {0xFULL, 0xFULL, 0xFULL, 0xFULL};
  const auto* plane_bytes = reinterpret_cast<const uint8_t*>(planes);
  const auto scalar =
      hypervec::rabitq_kernels::PopcntStatsImpl<hypervec::SIMDLevel::NONE>(
          &code, plane_bytes, 1, 4);
  EXPECT_EQ(scalar.ones, 4U);
  EXPECT_EQ(scalar.cross, 60U);
#if defined(COMPILE_SIMD_AVX2) && defined(__x86_64__)
  const auto avx2 =
      hypervec::rabitq_kernels::PopcntStatsImpl<hypervec::SIMDLevel::AVX2>(
          &code, plane_bytes, 1, 4);
  EXPECT_EQ(avx2.ones, scalar.ones);
  EXPECT_EQ(avx2.cross, scalar.cross);
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
  const auto neon =
      hypervec::rabitq_kernels::PopcntStatsImpl<hypervec::SIMDLevel::ARM_NEON>(
          &code, plane_bytes, 1, 4);
  EXPECT_EQ(neon.ones, scalar.ones);
  EXPECT_EQ(neon.cross, scalar.cross);
#endif
}

TEST(RaBitQQuantizer, BatchDistancesMatchScalarWithUnalignedCodesAndTail) {
  for (hypervec::idx_t d : {6, 64, 512}) {
    hypervec::RaBitQQuantizer quantizer(d);
    auto base = MakeVectors(19, d);
    auto query = MakeVectors(1, d);
    std::vector<uint8_t> storage(19 * quantizer.CodeSize() + 1);
    auto* codes = storage.data() + 1;
    quantizer.Encode(19, base.data(), codes);
    std::vector<float> rotated(quantizer.RotatedDimension());
    quantizer.Transform(query.data(), rotated.data());
    hypervec::RaBitQQuantizer::DistanceLut lut;
    quantizer.PrepareDistanceLut(rotated.data(), &lut);
    const float norm = SquaredNorm(query.data(), d);
    std::vector<float> batch(19);
    quantizer.EstimateSquaredDistancesWithLut(norm, codes, 19, lut,
                                              batch.data());
    for (size_t i = 0; i < batch.size(); ++i) {
      const float scalar = quantizer.EstimateSquaredDistanceWithLut(
          norm, codes + i * quantizer.CodeSize(), lut);
      EXPECT_NEAR(batch[i], scalar, 1e-4F * std::max(1.0F, scalar));
    }
  }
}

TEST(RaBitQQuantizer, PopcntKernelsHandleUnalignedCodeAndPlanes) {
  constexpr size_t kBitBytes = 16;
  constexpr size_t kBitCount = 16;
  const uint64_t code_words[2] = {0x0123456789ABCDEFULL,
                                  0x0FEDCBA987654321ULL};
  const uint64_t planes[4 * 2] = {
      0x00FF00FF00FF00FFULL, 0x0F0F0F0F0F0F0F0FULL,
      0x1111222233334444ULL, 0x5555666677778888ULL,
      0xAAAAAAAA55555555ULL, 0xFFFF0000FFFF0000ULL,
      0x8000000000000001ULL, 0x123456789ABCDEF0ULL};
  const auto expected =
      hypervec::rabitq_kernels::PopcntStatsImpl<hypervec::SIMDLevel::NONE>(
          reinterpret_cast<const uint8_t*>(code_words),
          reinterpret_cast<const uint8_t*>(planes), kBitBytes, kBitCount);

  std::vector<uint8_t> code_storage(kBitBytes + 3, 0);
  std::vector<uint8_t> plane_storage(4 * kBitBytes + 3, 0);
  uint8_t* code = code_storage.data() + 1;
  uint8_t* plane_bytes = plane_storage.data() + 1;
  std::memcpy(code, code_words, kBitBytes);
  std::memcpy(plane_bytes, planes, 4 * kBitBytes);

  const auto scalar =
      hypervec::rabitq_kernels::PopcntStatsImpl<hypervec::SIMDLevel::NONE>(
          code, plane_bytes, kBitBytes, kBitCount);
  EXPECT_EQ(scalar.ones, expected.ones);
  EXPECT_EQ(scalar.cross, expected.cross);
#if defined(COMPILE_SIMD_AVX2) && defined(__x86_64__)
  const auto avx2 =
      hypervec::rabitq_kernels::PopcntStatsImpl<hypervec::SIMDLevel::AVX2>(
          code, plane_bytes, kBitBytes, kBitCount);
  EXPECT_EQ(avx2.ones, expected.ones);
  EXPECT_EQ(avx2.cross, expected.cross);
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
  const auto neon =
      hypervec::rabitq_kernels::PopcntStatsImpl<hypervec::SIMDLevel::ARM_NEON>(
          code, plane_bytes, kBitBytes, kBitCount);
  EXPECT_EQ(neon.ones, expected.ones);
  EXPECT_EQ(neon.cross, expected.cross);
#endif
}

}  // namespace
