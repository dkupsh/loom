#include <stdint.h>

__attribute__((noinline)) void compaction(const uint32_t *restrict values,
                                          const uint32_t *restrict keep,
                                          uint32_t *restrict output) {
  uint32_t index = 0;
  for (unsigned i = 0; i < 1000; ++i)
    if (keep[i] % 1000u < 1u)
      output[index++] = values[i];
  output[1024] = index;
}

__attribute__((noinline)) void transformed_arm(const uint32_t *restrict values,
                                               const uint32_t *restrict keep,
                                               uint32_t *restrict output) {
  uint32_t index = 0;
  for (unsigned i = 0; i < 1000; ++i) {
    if (keep[i] % 1000u < 1u) {
      output[index] = values[i];
      index = ((index + 1u) ^ keep[i + 1000]) & 1023u;
    }
  }
  output[1024] = index;
}

__attribute__((noinline)) void
transformed_feedback(const uint32_t *restrict values,
                     const uint32_t *restrict keep, uint32_t *restrict output) {
  uint32_t index = 0;
  for (unsigned i = 0; i < 1000; ++i) {
    if (keep[i] % 1000u < 1u)
      output[index++] = values[i];
    index = (index ^ keep[i + 1000]) & 1023u;
  }
  output[1024] = index;
}

__attribute__((noinline)) void
unconditional_increment(const uint32_t *restrict values,
                        const uint32_t *restrict keep,
                        uint32_t *restrict output) {
  uint32_t index = 0;
  for (unsigned i = 0; i < 1000; ++i) {
    if (keep[i] % 1000u < 1u)
      output[index] = values[i];
    index += keep[i] % 1000u < 1u ? 1u : 1u;
  }
  output[1024] = index;
}

__attribute__((noinline)) void
transformed_accumulator(const uint32_t *restrict left,
                        const uint32_t *restrict right,
                        uint32_t *restrict output) {
  uint32_t sum = left[0];
  for (unsigned i = 0; i < 1024; ++i)
    sum = (sum + left[i] * right[i]) ^ right[i + 1024];
  output[0] = sum;
}
