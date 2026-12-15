#include <gtest/gtest.h>
#include <quantization/pq/pq.h>
#include <utils/structures/random.h>
#include <cmath>
#include <vector>

TEST(IVFPQBatchedADC, PackedCodesAndAVX2TailMatchScalarDistances) {
  constexpr hypervec::idx_t d = 32, count = 300, M = 16;
  hypervec::RandomGenerator rng(42);
  std::vector<float> vectors(count * d), query(d);
  for (float& value : vectors) value = rng.rand_float();
  for (float& value : query) value = rng.rand_float();
  for (int nbits : {4, 8}) {
    hypervec::ProductQuantizer pq(d, M, nbits);
    hypervec::PQParameters parameters;
    parameters.niter = 3;
    pq.Train(count, vectors.data(), parameters);
    std::vector<uint8_t> codes(count * pq.code_size);
    pq.ComputeCodes(count, vectors.data(), codes.data());
    std::vector<float> table(M * pq.ksub);
    pq.ComputeDistanceTable(query.data(), table.data());
    for (size_t size : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(17), size_t(299)}) {
      std::vector<float> actual(size + 1, -123.0F);
      pq.ApplyDistanceTableBatch(table.data(), codes.data(), size, actual.data());
      EXPECT_FLOAT_EQ(actual[size], -123.0F);
      for (size_t i = 0; i < size; ++i) {
        const float expected = pq.ApplyDistanceTable(table.data(), codes.data() + i * pq.code_size);
        EXPECT_NEAR(actual[i], expected, 1e-5F * std::max(1.0F, std::abs(expected)));
      }
    }
  }
}
