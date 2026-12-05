#ifndef LOOM_PNR_CORRECTIONREWARD_H
#define LOOM_PNR_CORRECTIONREWARD_H

#include "PnR/CorrectionRoot.h"

#include "llvm/ADT/APInt.h"

namespace loom::pnr::correction_detail {

struct CorrectionRational final {
  llvm::APInt numerator;
  llvm::APInt denominator;
  bool negative = false;

  double binary64() const;
};

llvm::Expected<CorrectionRational>
nestedSaturation(llvm::ArrayRef<dse::ObjectiveWideValue> values,
                 llvm::ArrayRef<dse::ObjectiveWideValue> anchors);

/// The return value is in integral units of 2^-21.
std::int32_t potential(std::uint64_t anchors, std::uint64_t unplaced,
                       const CorrectionViolationCounts &violations);
double shapingReward(std::int32_t previous, std::int32_t next);
double endingReward(const CorrectionRational &saturation, bool feasible,
                    std::int32_t previous, std::uint64_t anchors,
                    std::uint64_t firstFeasibleStep);

} // namespace loom::pnr::correction_detail

#endif
