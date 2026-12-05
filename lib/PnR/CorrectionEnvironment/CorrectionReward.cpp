#include "CorrectionReward.h"

#include "CorrectionEnvironmentInternal.h"

#include "llvm/ADT/bit.h"
#include <cmath>
#include <limits>

namespace loom::pnr::correction_detail {
namespace {

using llvm::APInt;

constexpr int potentialBits = 21;
constexpr std::uint64_t potentialScale = UINT64_C(1) << potentialBits;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53);

APInt word(std::uint64_t value) { return APInt(64, value); }

APInt wide(dse::ObjectiveWideValue value) {
  const std::uint64_t words[] = {value.low, value.high};
  return APInt(128, words);
}

APInt add(const APInt &a, const APInt &b) {
  const unsigned width = std::max(a.getActiveBits(), b.getActiveBits()) + 1;
  return a.zextOrTrunc(width) + b.zextOrTrunc(width);
}

APInt multiply(const APInt &a, const APInt &b) {
  const unsigned width = std::max(1u, a.getActiveBits() + b.getActiveBits());
  return a.zextOrTrunc(width) * b.zextOrTrunc(width);
}

APInt shift(const APInt &value, unsigned bits) {
  if (value.isZero())
    return word(0);
  const unsigned width = std::max(1u, value.getActiveBits() + bits);
  return value.zextOrTrunc(width).shl(bits);
}

bool less(const APInt &a, const APInt &b) {
  const unsigned width =
      std::max(1u, std::max(a.getActiveBits(), b.getActiveBits()));
  return a.zextOrTrunc(width).ult(b.zextOrTrunc(width));
}

/// Integer division with the sole rounding decision, nearest with even ties.
std::uint64_t roundedQuotient(const APInt &a, const APInt &b) {
  const unsigned width = std::max(a.getActiveBits(), b.getActiveBits());
  APInt quotient, remainder;
  const auto denominator = b.zextOrTrunc(width);
  APInt::udivrem(a.zextOrTrunc(width), denominator, quotient, remainder);
  const auto complement = denominator - remainder;
  const auto rounded = quotient.getZExtValue();
  return rounded + (remainder.ugt(complement) ||
                    (remainder == complement && (rounded & 1)));
}

} // namespace

double CorrectionRational::binary64() const {
  constexpr std::uint64_t hiddenBit = UINT64_C(1) << 52;
  const auto sign = negative ? UINT64_C(1) << 63 : 0;
  if (numerator.isZero())
    return llvm::bit_cast<double>(sign);
  // The difference of bit lengths is at most one above floor(log2(n/d)).
  int64_t exponent = static_cast<int64_t>(numerator.getActiveBits()) -
                     denominator.getActiveBits();
  if (exponent < -1075)
    return llvm::bit_cast<double>(sign);
  if (exponent > 1024)
    return llvm::bit_cast<double>(sign | (UINT64_C(0x7ff) << 52));
  if (exponent < 0 ? less(shift(numerator, -exponent), denominator)
                   : less(numerator, shift(denominator, exponent)))
    --exponent;
  if (exponent < -1022) {
    // Rounding up to the implicit bit also gives the minimum normal encoding.
    const auto significand =
        roundedQuotient(shift(numerator, 1074), denominator);
    return llvm::bit_cast<double>(sign | significand);
  }

  const auto bits = 52 - exponent;
  auto significand = bits < 0
                         ? roundedQuotient(numerator, shift(denominator, -bits))
                         : roundedQuotient(shift(numerator, bits), denominator);
  if (significand == 2 * hiddenBit) {
    significand = hiddenBit;
    ++exponent;
  }
  if (exponent > 1023)
    return llvm::bit_cast<double>(sign | (UINT64_C(0x7ff) << 52));
  return llvm::bit_cast<double>(
      sign | (static_cast<std::uint64_t>(exponent + 1023) << 52) |
      (significand - hiddenBit));
}

llvm::Expected<CorrectionRational>
nestedSaturation(llvm::ArrayRef<dse::ObjectiveWideValue> values,
                 llvm::ArrayRef<dse::ObjectiveWideValue> anchors) {
  if (values.size() != anchors.size())
    return fail(CorrectionEnvironmentFailure::QualityAnchor,
                "reward tuple and anchor lengths differ");

  // Each denominator gains at most 260 bits per level, and numerator is
  // bounded by the denominator. Keep headroom for the affine reward and
  // normal/subnormal rounding shifts within APInt's unsigned width domain.
  constexpr unsigned maxLevels =
      (std::numeric_limits<unsigned>::max() - 2048) / 260;
  if (values.size() > maxLevels)
    return fail(CorrectionEnvironmentFailure::RewardCapacity,
                "reward tuple exceeds native exact-integer capacity");

  // Compose the exact affine intervals from the deepest level outwards.
  // The interval for d=v+a+1, b=a+1 maps x to b*(d+x)/(d*(d+1)).
  CorrectionRational result{word(1), word(1)};
  for (std::size_t i = values.size(); i > 0; --i) {
    const auto base = add(wide(anchors[i - 1]), word(1));
    const auto divisor = add(wide(values[i - 1]), base);
    if (i == values.size()) {
      result = {base, divisor};
      continue;
    }
    result.numerator = multiply(
        base, add(multiply(divisor, result.denominator), result.numerator));
    result.denominator =
        multiply(multiply(divisor, add(divisor, word(1))), result.denominator);
  }
  return result;
}

std::int32_t potential(std::uint64_t anchors, std::uint64_t unplaced,
                       const CorrectionViolationCounts &violations) {
  assert(anchors != 0);
  constexpr auto unrouted =
      static_cast<unsigned>(ResolvedPnrViolationKind::UnroutedObligation);
  constexpr auto overuse =
      static_cast<unsigned>(ResolvedPnrViolationKind::CapacityOveruse);
  APInt other = word(0);
  for (unsigned i = 0; i < violations.size(); ++i)
    if (i != unrouted && i != overuse)
      other = add(other, word(violations[i]));

  APInt numerator = word(0), denominator = word(1);
  const auto append = [&](const APInt &count, std::uint64_t weight) {
    const auto divisor = add(count, word(anchors));
    numerator = add(multiply(numerator, divisor),
                    multiply(denominator, multiply(word(weight), count)));
    denominator = multiply(denominator, divisor);
  };
  append(word(unplaced), 20);
  append(word(violations[unrouted]), 18);
  append(word(violations[overuse]), 15);
  append(other, 2);
  return -static_cast<std::int32_t>(roundedQuotient(
      shift(numerator, potentialBits), multiply(denominator, word(20))));
}

double shapingReward(std::int32_t previous, std::int32_t next) {
  return std::ldexp(static_cast<double>(next - previous), -potentialBits);
}

double endingReward(const CorrectionRational &saturation, bool feasible,
                    std::int32_t previous, std::uint64_t anchors,
                    std::uint64_t firstFeasibleStep) {
  assert(previous <= 0);
  const auto offset =
      static_cast<std::uint64_t>(-static_cast<std::int64_t>(previous));
  if (feasible) {
    const auto denominator = shift(saturation.denominator, potentialBits + 1);
    const auto numerator = add(
        multiply(saturation.denominator, word(2 * (potentialScale + offset))),
        shift(saturation.numerator, potentialBits));
    const auto speedNumerator = add(word(anchors), word(1));
    const auto speedDenominator =
        multiply(word(20), add(word(firstFeasibleStep), speedNumerator));
    return CorrectionRational{
        add(multiply(numerator, speedDenominator),
            multiply(speedNumerator, denominator)),
        multiply(denominator, speedDenominator)}
        .binary64();
  }
  const auto left = add(multiply(saturation.denominator, word(offset)),
                        shift(saturation.numerator, potentialBits));
  const auto right = shift(saturation.denominator, potentialBits + 1);
  const bool negative = less(left, right);
  const unsigned width = std::max(left.getActiveBits(), right.getActiveBits());
  const auto l = left.zextOrTrunc(width);
  const auto r = right.zextOrTrunc(width);
  return CorrectionRational{negative ? r - l : l - r,
                            shift(saturation.denominator, potentialBits),
                            negative}
      .binary64();
}

} // namespace loom::pnr::correction_detail
