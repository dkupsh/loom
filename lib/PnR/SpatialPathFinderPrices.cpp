#include "PnR/SpatialRouteCostState.h"

#include "SpatialRouteCostStateInternal.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <utility>

using namespace loom::pnr;

using loom::pnr::detail::routeCostStateError;

llvm::Error SpatialRouteCostState::advancePathFinderIteration() {
  if (selectedLogicalNet_)
    return routeCostStateError(
        "cannot advance PathFinder while a logical net is selected");
  const auto freezePrices = [&]() -> llvm::Error {
    ++pressureSaturations_;
    return llvm::Error::success();
  };
  // The multiplicative schedule grows without bound. Once any staged price
  // stops being representable, the prices are frozen at their current values:
  // the negotiation then repeats its routes and terminates through the
  // ordinary no-progress accounting instead of failing arithmetically.
  const auto freezeOnPriceOverflow = [&](llvm::Error error) -> llvm::Error {
    bool overflowed = false;
    error = llvm::handleErrors(
        std::move(error),
        [&](std::unique_ptr<RoutingNegotiationError> failure) -> llvm::Error {
          if (failure->kind() !=
              RoutingNegotiationError::Kind::ArithmeticOverflow)
            return llvm::Error(std::move(failure));
          overflowed = true;
          return llvm::Error::success();
        });
    if (!overflowed)
      return error;
    llvm::consumeError(std::move(error));
    return freezePrices();
  };
  auto nextPressure =
      ceilMulDiv(presentPressure_, policy_.presentPressureGrowth.numerator,
                 policy_.presentPressureGrowth.denominator);
  if (!nextPressure)
    return nextPressure.takeError();

  beginUpdate();
  const FrozenSpatialRoutingGraph &routing = problem_->routing();
  for (PnrIndex capacity = 0; capacity < historyPressure_.size(); ++capacity) {
    auto nextHistory = pathFinderHistoryUpdate(historyPressure_[capacity],
                                               policy_.historyPressureIncrement,
                                               capacityOveruseCosts_[capacity]);
    if (!nextHistory)
      return nextHistory.takeError();
    stagedHistoryPressure_[capacity] = *nextHistory;

    const auto claims = routing.capacityRouteClaims().slice(
        routing.capacityRouteClaimOffsets()[capacity],
        routing.capacityRouteClaimOffsets()[capacity + 1] -
            routing.capacityRouteClaimOffsets()[capacity]);
    const bool presentCostChanged =
        *nextPressure != presentPressure_ &&
        llvm::any_of(claims, [&](PnrIndex claim) {
          return currentClaimOveruseCosts_[claim] != 0;
        });
    if (!presentCostChanged && *nextHistory == historyPressure_[capacity])
      continue;

    for (PnrIndex claim : claims) {
      for (PnrIndex traversal : routing.routeClaimTraversals().slice(
               routing.routeClaimTraversalOffsets()[claim],
               routing.routeClaimTraversalOffsets()[claim + 1] -
                   routing.routeClaimTraversalOffsets()[claim])) {
        if (!problem_->activeRouting().traversalIsActive(traversal))
          continue;
        if (traversalUpdateEpochs_[traversal] == updateEpoch_)
          continue;
        traversalUpdateEpochs_[traversal] = updateEpoch_;
        affectedTraversals_.push_back(traversal);
      }
    }
  }
  const auto domains = problem_->routing().tagContinuity().matchDomains();
  for (PnrIndex domain = 0; domain < domains.size(); ++domain) {
    auto nextResident = pathFinderHistoryUpdate(
        tagResidentHistoryPressure_[domain], policy_.historyPressureIncrement,
        tagResidentOveruseCosts_[domain]);
    if (!nextResident)
      return nextResident.takeError();
    // Every history channel accumulates Q-scaled overuse so one tag conflict
    // prices a full normalized unit, exactly like one unit of route overuse.
    auto conflictOveruse =
        normalizedRouteClaimCost(tagDomainConflictCounts_[domain], 1);
    if (!conflictOveruse)
      return conflictOveruse.takeError();
    const std::uint64_t encodingOveruse =
        std::max(tagEncodingPressureCosts_[domain], *conflictOveruse);
    auto nextEncoding = pathFinderHistoryUpdate(
        tagEncodingHistoryPressure_[domain], policy_.historyPressureIncrement,
        encodingOveruse);
    if (!nextEncoding)
      return nextEncoding.takeError();
    // Arc prices include one prospective row. A full resident domain's
    // current overuse is zero, but its marginal price still depends on
    // pressure.
    const bool residentMarginalOveruse =
        domains[domain].residentEntryCapacity &&
        workingTagDomainUsage_[domain] >=
            *domains[domain].residentEntryCapacity;
    const bool changed =
        *nextResident != tagResidentHistoryPressure_[domain] ||
        *nextEncoding != tagEncodingHistoryPressure_[domain] ||
        (*nextPressure != presentPressure_ &&
         (residentMarginalOveruse || tagEncodingPressureCosts_[domain] != 0));
    stagedTagResidentHistoryPressure_[domain] = *nextResident;
    stagedTagEncodingHistoryPressure_[domain] = *nextEncoding;
    if (!changed)
      continue;
    for (PnrIndex incidence = tagDomainArcOffsets_[domain];
         incidence < tagDomainArcOffsets_[domain + 1]; ++incidence) {
      const PnrIndex arc = tagDomainArcs_[incidence];
      if (arcUpdateEpochs_[arc] == updateEpoch_)
        continue;
      arcUpdateEpochs_[arc] = updateEpoch_;
      affectedTagArcs_.push_back(arc);
    }
  }

  for (PnrIndex traversal : affectedTraversals_)
    for (PnrIndex arc : problem_->routing().traversalArcs().slice(
             problem_->routing().traversalArcOffsets()[traversal],
             problem_->routing().traversalArcOffsets()[traversal + 1] -
                 problem_->routing().traversalArcOffsets()[traversal])) {
      if (!problem_->activeRouting().arcIsActive(arc))
        continue;
      if (arcUpdateEpochs_[arc] == updateEpoch_)
        continue;
      arcUpdateEpochs_[arc] = updateEpoch_;
      affectedTagArcs_.push_back(arc);
    }
  // Nothing is committed until every staged price is known representable and
  // within the summation headroom, so a saturating advance leaves the current
  // prices, pressures, and revisions exactly as they were.
  for (PnrIndex traversal : affectedTraversals_) {
    auto cost =
        computeTraversalCost(traversal, *nextPressure, stagedHistoryPressure_);
    if (!cost)
      return freezeOnPriceOverflow(cost.takeError());
    if (*cost > maxNegotiatedRouteCost)
      return freezePrices();
    stagedTraversalCosts_[traversal] = *cost;
  }
  for (PnrIndex arc : affectedTagArcs_) {
    auto cost = computeArcCost(arc, *nextPressure, stagedHistoryPressure_,
                               stagedTagResidentHistoryPressure_,
                               stagedTagEncodingHistoryPressure_);
    if (!cost)
      return freezeOnPriceOverflow(cost.takeError());
    if (*cost > maxNegotiatedRouteCost)
      return freezePrices();
    if (*cost < lowerBoundArcCosts_[arc])
      return routeCostStateError("staged route cost is below its lower bound");
    stagedArcCosts_[arc] = *cost;
  }

  const bool currentArcCostsChanged =
      llvm::any_of(affectedTagArcs_, [&](PnrIndex arc) {
        return currentArcCosts_[arc] != stagedArcCosts_[arc];
      });
  if (currentArcCostsChanged)
    if (llvm::Error error = currentArcCostRevisionOwner_.advance())
      return error;

  presentPressure_ = *nextPressure;
  llvm::copy(stagedHistoryPressure_, historyPressure_.begin());
  llvm::copy(stagedTagResidentHistoryPressure_,
             tagResidentHistoryPressure_.begin());
  llvm::copy(stagedTagEncodingHistoryPressure_,
             tagEncodingHistoryPressure_.begin());
  for (PnrIndex traversal : affectedTraversals_)
    currentTraversalCosts_[traversal] = stagedTraversalCosts_[traversal];
  for (PnrIndex arc : affectedTagArcs_)
    currentArcCosts_[arc] = stagedArcCosts_[arc];
  return currentArcCostsChanged ? currentArcCostRevisionOwner_.certify()
                                : llvm::Error::success();
}
