#include "EndpointLabelSearch.h"

#include "SpatialPhysicalTiming.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <limits>
#include <tuple>
#include <utility>

using namespace loom::pnr;
using namespace loom::pnr::endpoint_search;

llvm::Expected<EndpointRouteSearchResult>
EndpointRouteSearchScratch::searchTimingAware(
    const EndpointRouteSearchRequest &request) {
  const PnrIndex invalidLabel = getInvalidPnrIndex();
  advanceGeneration(timingStateLabelEpochs_, timingLabelGeneration_);
  timingLabels_.clear();
  timingHeap_.clear();
  bool costRangePruned = false;

  const auto key = [&](PnrIndex label) {
    const TimingSearchLabel &value = timingLabels_[label];
    // Labels retain the checked sum of distance and this query's fixed
    // heuristic. Derive the tie-breaker without another cached-row lookup.
    return std::make_tuple(value.priority, value.priority - value.distance,
                           value.endpoint, value.requirementMet,
                           value.arrivalQuanta, value.distance, label);
  };
  const auto heapWorse = [&](PnrIndex lhs, PnrIndex rhs) {
    return key(lhs) > key(rhs);
  };
  const auto push = [&](PnrIndex label) {
    timingHeap_.push_back(label);
    std::push_heap(timingHeap_.begin(), timingHeap_.end(), heapWorse);
  };
  const auto pop = [&]() {
    std::pop_heap(timingHeap_.begin(), timingHeap_.end(), heapWorse);
    const PnrIndex result = timingHeap_.back();
    timingHeap_.pop_back();
    return result;
  };
  const auto addLabel =
      [&](PnrIndex endpoint, bool requirementMet, std::uint64_t arrival,
          RouteCost distance, PnrIndex predecessorLabel,
          PnrIndex predecessorArc) -> llvm::Expected<std::optional<PnrIndex>> {
    const PnrIndex state = searchState(endpoint, requirementMet);
    if (state >= timingStateLabelHeads_.size())
      return invalid("physical timing search state is out of range");
    PnrIndex existingOrdinal =
        timingStateLabelEpochs_[state] == timingLabelGeneration_
            ? timingStateLabelHeads_[state]
            : invalidLabel;
    for (; existingOrdinal != invalidLabel;
         existingOrdinal = timingLabels_[existingOrdinal].nextStateLabel) {
      const TimingSearchLabel &existing = timingLabels_[existingOrdinal];
      if (existing.active && existing.arrivalQuanta <= arrival &&
          existing.distance <= distance)
        return std::optional<PnrIndex>();
    }
    existingOrdinal = timingStateLabelEpochs_[state] == timingLabelGeneration_
                          ? timingStateLabelHeads_[state]
                          : invalidLabel;
    for (; existingOrdinal != invalidLabel;
         existingOrdinal = timingLabels_[existingOrdinal].nextStateLabel) {
      TimingSearchLabel &existing = timingLabels_[existingOrdinal];
      if (existing.active && arrival <= existing.arrivalQuanta &&
          distance <= existing.distance)
        existing.active = false;
    }
    if (timingLabels_.size() >= std::numeric_limits<PnrIndex>::max())
      return overflow("physical timing label domain exceeds PnrIndex");
    const RouteCost lowerBound = queryForwardHeuristic(endpoint);
    if (lowerBound == routeCostInfinity)
      return std::optional<PnrIndex>();
    const auto priority = representableSum(distance, lowerBound);
    if (!priority) {
      costRangePruned = true;
      return std::optional<PnrIndex>();
    }
    const PnrIndex ordinal = static_cast<PnrIndex>(timingLabels_.size());
    const PnrIndex oldHead =
        timingStateLabelEpochs_[state] == timingLabelGeneration_
            ? timingStateLabelHeads_[state]
            : invalidLabel;
    timingLabels_.push_back({endpoint, predecessorLabel, predecessorArc,
                             oldHead, arrival, distance, *priority,
                             requirementMet, true});
    timingStateLabelHeads_[state] = ordinal;
    timingStateLabelEpochs_[state] = timingLabelGeneration_;
    push(ordinal);
    return std::optional<PnrIndex>(ordinal);
  };

  beginSourceGeneration();
  for (auto [ordinal, source] : llvm::enumerate(request.sourceEndpoints)) {
    sourceEpochs_[source] = sourceGeneration_;
    sourceReplicationGroups_[source] = request.sourceReplicationGroups[ordinal];
    const std::uint64_t sourceArrival =
        request.sourceTimingArrivalQuanta[ordinal];
    const std::uint64_t sourceExcess =
        sourceArrival > request.requiredTimingQuanta
            ? sourceArrival - request.requiredTimingQuanta
            : 0;
    auto initialCost = detail::physicalTimingDrivenNegativeSlackCost(
        sourceExcess, request.requiredTimingQuanta, request.timingCriticality);
    if (!initialCost)
      return initialCost.takeError();
    if (*initialCost == routeCostInfinity) {
      costRangePruned = true;
      continue;
    }
    auto inserted = addLabel(source, false, sourceArrival, *initialCost,
                             invalidLabel, invalidLabel);
    if (!inserted)
      return inserted.takeError();
  }

  PnrIndex bestTargetLabel = invalidLabel;
  RouteCost bestCost = routeCostInfinity;
  std::uint64_t bestTargetArrival = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t expansions = 0;
  while (!timingHeap_.empty()) {
    while (!timingHeap_.empty() && !timingLabels_[timingHeap_.front()].active)
      (void)pop();
    if (timingHeap_.empty())
      break;
    if (bestTargetLabel != invalidLabel) {
      const RouteCost nextLowerBound =
          timingLabels_[timingHeap_.front()].priority;
      if (nextLowerBound > bestCost)
        break;
    }
    if (expansions == request.endpointExpansionLimit)
      return failure(
          EndpointRouteSearchFailureKind::WorkLimit,
          "endpoint expansion limit reached before timing optimality proof");
    const PnrIndex labelOrdinal = pop();
    const TimingSearchLabel label = timingLabels_[labelOrdinal];
    if (!label.active)
      continue;
    if (llvm::Error error =
            workLedger_.plan(SpatialPnrWorkKind::EndpointExpansion))
      return std::move(error);
    if (endpointExpansionCount_ == std::numeric_limits<std::uint64_t>::max())
      return completeEndpointExpansionFailure(
          workLedger_,
          overflow("cumulative endpoint expansion count overflows u64"));
    ++expansions;
    ++endpointExpansionCount_;

    if (isTarget(label.endpoint) &&
        (!targetRequiresTraversal(label.endpoint) || label.requirementMet)) {
      const auto targetPosition =
          llvm::lower_bound(request.targetEndpoints, label.endpoint);
      if (targetPosition == request.targetEndpoints.end() ||
          *targetPosition != label.endpoint)
        return completeEndpointExpansionFailure(
            workLedger_,
            invalid("physical timing target has no request ordinal"));
      const std::size_t targetOrdinal =
          targetPosition - request.targetEndpoints.begin();
      const std::uint64_t terminalDelay =
          request.targetTimingDelayQuanta[targetOrdinal];
      if (terminalDelay >
          std::numeric_limits<std::uint64_t>::max() - label.arrivalQuanta)
        return completeEndpointExpansionFailure(
            workLedger_,
            overflow("physical timing target arrival exceeds u64"));
      const std::uint64_t terminalArrival = label.arrivalQuanta + terminalDelay;
      const std::uint64_t oldExcess =
          label.arrivalQuanta > request.requiredTimingQuanta
              ? label.arrivalQuanta - request.requiredTimingQuanta
              : 0;
      const std::uint64_t terminalExcess =
          terminalArrival > request.requiredTimingQuanta
              ? terminalArrival - request.requiredTimingQuanta
              : 0;
      auto terminalPenalty = detail::physicalTimingDrivenNegativeSlackCost(
          terminalExcess - oldExcess, request.requiredTimingQuanta,
          request.timingCriticality);
      if (!terminalPenalty)
        return completeEndpointExpansionFailure(workLedger_,
                                                terminalPenalty.takeError());
      const auto targetCost =
          representableSum(label.distance, *terminalPenalty);
      costRangePruned |= !targetCost;
      if (targetCost &&
          (*targetCost < bestCost ||
           (*targetCost == bestCost &&
            (bestTargetLabel == invalidLabel ||
             std::make_tuple(targetPreferenceRank(label.endpoint),
                             label.endpoint, terminalArrival, labelOrdinal) <
                 std::make_tuple(targetPreferenceRank(
                                     timingLabels_[bestTargetLabel].endpoint),
                                 timingLabels_[bestTargetLabel].endpoint,
                                 bestTargetArrival, bestTargetLabel))))) {
        bestTargetLabel = labelOrdinal;
        bestCost = *targetCost;
        bestTargetArrival = terminalArrival;
      }
      if (llvm::Error error =
              workLedger_.consume(SpatialPnrWorkKind::EndpointExpansion))
        return std::move(error);
      continue;
    }

    const PnrIndex begin = graph_.adjacencyOffsets[label.endpoint];
    const PnrIndex end = graph_.adjacencyOffsets[label.endpoint + 1];
    for (PnrIndex arc = begin; arc < end; ++arc) {
      if (!arcEligible(arc, request, true))
        continue;
      const PnrIndex successor = graph_.arcs[arc].target;
      if (request.forbidSourceReentry && successor != label.endpoint &&
          (isSource(successor) ||
           llvm::binary_search(request.excludedAttachmentEndpoints, successor)))
        continue;
      if (request.arcTimingDelayQuanta[arc] >
          std::numeric_limits<std::uint64_t>::max() - label.arrivalQuanta)
        return completeEndpointExpansionFailure(
            workLedger_, overflow("physical timing arrival exceeds u64"));
      const std::uint64_t reached =
          label.arrivalQuanta + request.arcTimingDelayQuanta[arc];
      const std::uint64_t oldExcess =
          label.arrivalQuanta > request.requiredTimingQuanta
              ? label.arrivalQuanta - request.requiredTimingQuanta
              : 0;
      const std::uint64_t newExcess =
          reached > request.requiredTimingQuanta
              ? reached - request.requiredTimingQuanta
              : 0;
      auto penalty = detail::physicalTimingDrivenNegativeSlackCost(
          newExcess - oldExcess, request.requiredTimingQuanta,
          request.timingCriticality);
      if (!penalty)
        return completeEndpointExpansionFailure(workLedger_,
                                                penalty.takeError());
      auto arcCost = searchArcCost(request, arc, true);
      if (!arcCost)
        return completeEndpointExpansionFailure(workLedger_,
                                                arcCost.takeError());
      auto distance = representableSum(label.distance, *arcCost);
      if (distance)
        distance = representableSum(*distance, *penalty);
      if (!distance) {
        costRangePruned = true;
        continue;
      }
      const PnrIndex traversal = graph_.arcs[arc].traversal;
      const bool selectsRequired =
          !request.requiredTraversalBits.empty() &&
          traversal / 64 < request.requiredTraversalBits.size() &&
          (request.requiredTraversalBits[traversal / 64] &
           (std::uint64_t{1} << (traversal % 64))) != 0;
      const std::uint64_t successorArrival =
          request.arcTimingRegisteredDestination[arc] ? 0 : reached;
      auto inserted =
          addLabel(successor, label.requirementMet || selectsRequired,
                   successorArrival, *distance, labelOrdinal, arc);
      if (!inserted)
        return completeEndpointExpansionFailure(workLedger_,
                                                inserted.takeError());
    }
    if (llvm::Error error =
            workLedger_.consume(SpatialPnrWorkKind::EndpointExpansion))
      return std::move(error);
  }

  if (bestTargetLabel == invalidLabel)
    return noTargetFailure(costRangePruned, "(timing-aware)");

  path_.clear();
  PnrIndex label = bestTargetLabel;
  while (timingLabels_[label].predecessorLabel != invalidLabel) {
    if (timingLabels_[label].predecessorArc == invalidLabel)
      return invalid("physical timing predecessor chain has no arc");
    path_.push_back(timingLabels_[label].predecessorArc);
    label = timingLabels_[label].predecessorLabel;
    if (label >= timingLabels_.size())
      return invalid("physical timing predecessor chain is out of range");
  }
  const PnrIndex source = timingLabels_[label].endpoint;
  if (!isSource(source))
    return invalid("physical timing predecessor chain has no source");
  std::reverse(path_.begin(), path_.end());
  return EndpointRouteSearchResult{
      source, timingLabels_[bestTargetLabel].endpoint, bestCost, path_};
}
