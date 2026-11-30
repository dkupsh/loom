#ifndef LOOM_LEARNEDPOLICY_CATEGORICALFACTOR_H
#define LOOM_LEARNEDPOLICY_CATEGORICALFACTOR_H

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace loom::learned::detail {

/// Validates the entire factor before drawing. The caller supplies random
/// words from the restart's private generator.
template <typename DrawBits>
std::optional<std::int32_t>
sampleCategoricalFactor(const float *logits, std::int32_t count,
                        const bool *supported, DrawBits drawBits) {
  constexpr float masked = -std::numeric_limits<float>::infinity();
  float maximum = masked;
  for (std::int32_t i = 0; i < count; ++i) {
    if (supported && !supported[i]) {
      if (logits[i] != masked)
        return std::nullopt;
      continue;
    }
    if (!std::isfinite(logits[i]))
      return std::nullopt;
    if (logits[i] > maximum)
      maximum = logits[i];
  }
  if (maximum == masked)
    return std::nullopt;

  std::int32_t best = 0;
  double bestScore = -std::numeric_limits<double>::infinity();
  for (std::int32_t i = 0; i < count; ++i) {
    if (supported && !supported[i])
      continue;
    // The 52-bit bin midpoints are exactly representable and exclude both
    // endpoints, even when the generator returns all zeros or all ones.
    const double uniform =
        (static_cast<double>(drawBits() >> 12) + 0.5) * 0x1p-52;
    // Centering preserves the perturbation even for large, equal logits.
    const double score = (static_cast<double>(logits[i]) - maximum) -
                         std::log(-std::log(uniform));
    if (score > bestScore) {
      best = i;
      bestScore = score;
    }
  }
  return best;
}

} // namespace loom::learned::detail

#endif // LOOM_LEARNEDPOLICY_CATEGORICALFACTOR_H
