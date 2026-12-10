#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__)
namespace {

// Preserve the original scan's ordering, including selection of the
// rightmost entry on a tie. The caller handles a rightmost NaN.
__attribute__((target("avx2")))
int FindMinCandidate(const int32_t* ids, const float* distances, int right) {
  const __m256i tombstone = _mm256_set1_epi32(-1);
  const __m256 inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  __m256 lowest = _mm256_set1_ps(distances[right]);
  int i = 0;
  for (; i + 8 <= right; i += 8) {
    const auto id = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids + i));
    const auto distance = _mm256_loadu_ps(distances + i);
    const auto missing = _mm256_castsi256_ps(_mm256_cmpeq_epi32(id, tombstone));
    const auto active_dist = _mm256_blendv_ps(distance, inf, missing);
    lowest = _mm256_min_ps(active_dist, lowest);
  }
  float lanes[8];
  _mm256_storeu_ps(lanes, lowest);
  float minimum = distances[right];
  for (float lane : lanes) {
    minimum = std::min(lane, minimum);
  }
  int tail = -1;
  for (int j = right; j >= i; --j) {
    if (ids[j] != -1 &&
        (tail == -1 ? distances[j] <= minimum : distances[j] < minimum)) {
      tail = j;
      minimum = distances[j];
    }
  }
  if (tail != -1) {
    return tail;
  }
  const auto target = _mm256_set1_ps(minimum);
  for (int j = i - 8; j >= 0; j -= 8) {
    const auto id = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids + j));
    const auto distance = _mm256_loadu_ps(distances + j);
    const auto missing = _mm256_castsi256_ps(_mm256_cmpeq_epi32(id, tombstone));
    const auto match = _mm256_cmp_ps(distance, target, _CMP_EQ_OQ);
    const unsigned active = _mm256_movemask_ps(_mm256_andnot_ps(missing, match));
    if (active != 0) {
      return j + 31 - __builtin_clz(active);
    }
  }
  return right;
}

}  // namespace
#endif
