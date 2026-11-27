#include "PnR/SpatialRouteCostState.h"

#include "SpatialRouteCostStateInternal.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <limits>

using namespace loom::pnr;

using loom::pnr::detail::routeCostStateError;

namespace {

// Even a claim of one costs more than the cap above this pressure, if the
// pressure contributes to its price. Keep enough of the widened update to
// distinguish that case without risking overflow in the pressure itself.
constexpr PathFinderPressure overCapPressure =
    static_cast<PathFinderPressure>(maxNegotiatedRouteCost) * routeCostScale +
    1;

} // namespace

llvm::Error SpatialRouteCostState::advancePathFinderIteration() {
  if (selectedLogicalNet_)
    return routeCostStateError(
        "cannot advance PathFinder while a logical net is selected");
  const auto freezePrices = [&]() -> llvm::Error {
    ++pressureSaturations_;
    return llvm::Error::success();
  };
  // Policy coefficients were validated at construction. Stage history in
  // widened units because even a history exceeding uint64_t can price a
  // small normalized claim below the cap.
  const auto stageHistory = [&](PathFinderPressure history, RouteCost overuse) {
    const auto increment =
        static_cast<PathFinderPressure>(policy_.historyPressureIncrement) *
        overuse;
    return history + std::min(increment, overCapPressure - history);
  };
  const auto growth = policy_.presentPressureGrowth;
  const auto product =
      static_cast<PathFinderPressure>(presentPressure_) * growth.numerator;
  const auto nextPressure =
      product / growth.denominator + (product % growth.denominator != 0);

  beginUpdate();
  const FrozenSpatialRoutingGraph &routing = problem_->routing();
  for (PnrIndex capacity = 0; capacity < historyPressure_.size(); ++capacity) {
    const auto nextHistory = stageHistory(historyPressure_[capacity],
                                          capacityOveruseCosts_[capacity]);
    stagedHistoryPressure_[capacity] = nextHistory;

    const auto claims = routing.capacityRouteClaims().slice(
        routing.capacityRouteClaimOffsets()[capacity],
        routing.capacityRouteClaimOffsets()[capacity + 1] -
            routing.capacityRouteClaimOffsets()[capacity]);
    const bool presentCostChanged =
        nextPressure != presentPressure_ &&
        llvm::any_of(claims, [&](PnrIndex claim) {
          return currentClaimOveruseCosts_[claim] != 0;
        });
    if (!presentCostChanged && nextHistory == historyPressure_[capacity])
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
    const auto nextResident = stageHistory(tagResidentHistoryPressure_[domain],
                                           tagResidentOveruseCosts_[domain]);
    // Every history channel accumulates Q-scaled overuse so one tag conflict
    // prices a full normalized unit, exactly like one unit of route overuse.
    auto conflictOveruse =
        normalizedRouteClaimCost(tagDomainConflictCounts_[domain], 1);
    if (!conflictOveruse)
      return conflictOveruse.takeError();
    const std::uint64_t encodingOveruse =
        std::max(tagEncodingPressureCosts_[domain], *conflictOveruse);
    const auto nextEncoding =
        stageHistory(tagEncodingHistoryPressure_[domain], encodingOveruse);
    // Arc prices include one prospective row. A full resident domain's
    // current overuse is zero, but its marginal price still depends on
    // pressure.
    const bool residentMarginalOveruse =
        domains[domain].residentEntryCapacity &&
        workingTagDomainUsage_[domain] >=
            *domains[domain].residentEntryCapacity;
    const bool changed =
        nextResident != tagResidentHistoryPressure_[domain] ||
        nextEncoding != tagEncodingHistoryPressure_[domain] ||
        (nextPressure != presentPressure_ &&
         (residentMarginalOveruse || tagEncodingPressureCosts_[domain] != 0));
    stagedTagResidentHistoryPressure_[domain] = nextResident;
    stagedTagEncodingHistoryPressure_[domain] = nextEncoding;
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
        computeTraversalCost(traversal, nextPressure, stagedHistoryPressure_,
                             maxNegotiatedRouteCost);
    if (!cost)
      return cost.takeError();
    if (*cost > maxNegotiatedRouteCost)
      return freezePrices();
    stagedTraversalCosts_[traversal] = *cost;
  }
  for (PnrIndex arc : affectedTagArcs_) {
    auto cost = computeArcCost(arc, nextPressure, stagedHistoryPressure_,
                               stagedTagResidentHistoryPressure_,
                               stagedTagEncodingHistoryPressure_,
                               maxNegotiatedRouteCost);
    if (!cost)
      return cost.takeError();
    if (*cost > maxNegotiatedRouteCost)
      return freezePrices();
    if (*cost < lowerBoundArcCosts_[arc])
      return routeCostStateError("staged route cost is below its lower bound");
    stagedArcCosts_[arc] = *cost;
  }

  // A wide present update can still have no over-cap price, for example
  // when every affected claim has zero projected overuse. Preserve its
  // checked pressure-domain failure in that case.
  if (nextPressure > std::numeric_limits<std::uint64_t>::max())
    return ceilMulDiv(presentPressure_, growth.numerator, growth.denominator)
        .takeError();

  const bool currentArcCostsChanged =
      llvm::any_of(affectedTagArcs_, [&](PnrIndex arc) {
        return currentArcCosts_[arc] != stagedArcCosts_[arc];
      });
  if (currentArcCostsChanged)
    if (llvm::Error error = currentArcCostRevisionOwner_.advance())
      return error;

  presentPressure_ = static_cast<std::uint64_t>(nextPressure);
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

llvm::Error SpatialRouteCostState::recomputeCommittedCosts() {
  assert(!selectedLogicalNet_ && "committed routes have no selected net");
  for (PnrIndex traversal = 0; traversal < currentTraversalCosts_.size();
       ++traversal) {
    if (!problem_->activeRouting().traversalIsActive(traversal))
      continue;
    auto cost = computeTraversalCost(traversal, true, false);
    if (!cost)
      return cost.takeError();
    currentTraversalCosts_[traversal] = *cost;
  }
  return recomputeAllArcCosts(false);
}
