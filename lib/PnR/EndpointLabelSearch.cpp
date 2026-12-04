#include "EndpointLabelSearch.h"

#include "PnR/SpatialPnrProblem.h"

#include "SpatialPhysicalTiming.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/MathExtras.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <deque>
#include <limits>
#include <tuple>
#include <utility>

using namespace loom::pnr;
using namespace loom::pnr::endpoint_search;

template <typename Labels>
class EndpointRouteSearchScratch::CapacityLabelArena final {
public:
  struct Delta final {
    std::size_t claimOffset = 0;
    std::uint64_t claimHash = 0;
    std::uint32_t claimCount = 0;
    std::uint32_t endpointHash = 0;
  };

  CapacityLabelArena(const Labels &labels, EndpointRoutingGraphView graph,
                     const EndpointRouteCapacityView &capacity)
      : labels_(labels), graph_(graph), capacity_(capacity),
        expandedPath_(graph.endpointCount) {}

  static Delta sourceDelta(PnrIndex endpoint) {
    Delta delta;
    delta.endpointHash = llvm::hash_value(endpoint);
    return delta;
  }

  void push(Delta delta) { deltas_.push_back(delta); }

  bool containsEndpoint(PnrIndex endpoint) const {
    return expandedPath_.test(endpoint);
  }

  void beginExpansion(PnrIndex label) {
    if (expandedLabel_ != getInvalidPnrIndex())
      visitPath(ref(expandedLabel_), [&](LabelRef entry) {
        expandedPath_.reset(entry.label.endpoint);
      });
    const auto entry = ref(label);
    visitPath(entry,
              [&](LabelRef path) { expandedPath_.set(path.label.endpoint); });
    expandedLabel_ = label;
    collectClaims(entry, parentClaims_);
  }

  llvm::Expected<bool> extend(PnrIndex traversal) {
    branchClaims_ = parentClaims_;
    return capacity_.extend(traversal, branchClaims_);
  }

  Delta appendDelta(PnrIndex parent, PnrIndex endpoint) {
    const auto &ancestor = deltas_[parent];
    Delta delta{claims_.size(), ancestor.claimHash, 0,
                ancestor.endpointHash ^
                    static_cast<std::uint32_t>(llvm::hash_value(endpoint))};
    auto previous = parentClaims_.begin();
    for (const auto &claim : branchClaims_) {
      if (previous != parentClaims_.end() && *previous == claim) {
        ++previous;
        continue;
      }
      claims_.push_back(claim.ordinal);
      delta.claimHash ^=
          static_cast<std::uint64_t>(llvm::hash_value(claim.ordinal));
      ++delta.claimCount;
    }
    return delta;
  }

  void discard(Delta delta) { claims_.resize(delta.claimOffset); }

  int compare(PnrIndex lhs, PnrIndex rhs) {
    return compare(ref(lhs), ref(rhs));
  }

  int comparePaths(PnrIndex lhs, const TimingSearchLabel &rhs) {
    return comparePaths(labels_[lhs], rhs);
  }

  bool compatible(PnrIndex lhs, const TimingSearchLabel &rhs,
                  const Delta &delta) {
    const auto left = ref(lhs);
    if (left.delta.claimHash != delta.claimHash ||
        left.delta.endpointHash != delta.endpointHash)
      return false;
    // Extensions of the same prefix at this endpoint can differ only in
    // their new claim keys. Hash matches still need an exact comparison.
    if (left.label.predecessorLabel == rhs.predecessorLabel) {
      const auto first = claims_.begin() + left.delta.claimOffset;
      return left.delta.claimCount == delta.claimCount &&
             std::equal(first, first + left.delta.claimCount,
                        claims_.begin() + delta.claimOffset);
    }
    collectEndpoints(left, leftPath_);
    collectEndpoints({rhs, delta}, rightPath_);
    if (leftPath_ != rightPath_)
      return false;
    collectClaims(left, leftClaims_);
    collectClaims({rhs, delta}, rightClaims_);
    return leftClaims_ == rightClaims_;
  }

private:
  struct LabelRef final {
    const TimingSearchLabel &label;
    const Delta &delta;
  };

  LabelRef ref(PnrIndex ordinal) const {
    return {labels_[ordinal], deltas_[ordinal]};
  }

  template <typename Visit> void visitPath(LabelRef head, Visit visit) const {
    visit(head);
    for (PnrIndex parent = head.label.predecessorLabel;
         parent != getInvalidPnrIndex();
         parent = labels_[parent].predecessorLabel)
      visit(ref(parent));
  }

  void collectClaims(LabelRef head,
                     EndpointRouteCapacityView::Claims &claims) const {
    claims.clear();
    visitPath(head, [&](LabelRef entry) {
      for (std::size_t i = 0; i < entry.delta.claimCount; ++i) {
        const PnrIndex claim = claims_[entry.delta.claimOffset + i];
        claims.push_back({capacity_.claims[claim].capacityDimension,
                          capacity_.canonicalClaimRanks[claim], claim});
      }
    });
    llvm::sort(claims);
  }

  void collectEndpoints(LabelRef head, std::vector<PnrIndex> &path) const {
    path.clear();
    visitPath(head,
              [&](LabelRef entry) { path.push_back(entry.label.endpoint); });
    llvm::sort(path);
  }

  void collectTraversals(const TimingSearchLabel &head,
                         std::vector<PnrIndex> &path) const {
    path.clear();
    for (auto *label = &head; label->predecessorArc != getInvalidPnrIndex();
         label = &labels_[label->predecessorLabel])
      path.push_back(graph_.arcs[label->predecessorArc].traversal);
    std::reverse(path.begin(), path.end());
  }

  int comparePaths(const TimingSearchLabel &lhs, const TimingSearchLabel &rhs) {
    collectTraversals(lhs, leftPath_);
    collectTraversals(rhs, rightPath_);
    return (rightPath_ < leftPath_) - (leftPath_ < rightPath_);
  }

  int compare(LabelRef lhs, LabelRef rhs) {
    collectClaims(lhs, leftClaims_);
    collectClaims(rhs, rightClaims_);
    if (leftClaims_ < rightClaims_)
      return -1;
    if (rightClaims_ < leftClaims_)
      return 1;
    return comparePaths(lhs.label, rhs.label);
  }

  const Labels &labels_;
  EndpointRoutingGraphView graph_;
  const EndpointRouteCapacityView &capacity_;
  std::deque<Delta> deltas_;
  std::deque<PnrIndex> claims_;
  EndpointRouteCapacityView::Claims parentClaims_, branchClaims_, leftClaims_,
      rightClaims_;
  std::vector<PnrIndex> leftPath_, rightPath_;
  llvm::BitVector expandedPath_;
  PnrIndex expandedLabel_ = getInvalidPnrIndex();
};

llvm::Expected<EndpointRouteSearchResult>
EndpointRouteSearchScratch::searchTimingAware(
    const EndpointRouteSearchRequest &request) {
  if (!request.capacity)
    return searchTimingLabels(request, timingLabels_, timingHeap_);

  // Capacity search can produce many more labels than a timing-only query.
  // Keep its segmented storage local to the active query so idle routers do
  // not retain independent copies of its full high-water mark.
  std::deque<TimingSearchLabel> labels;
  std::deque<PnrIndex> heap;
  return searchTimingLabels(request, labels, heap);
}

template <typename Labels, typename Heap>
llvm::Expected<EndpointRouteSearchResult>
EndpointRouteSearchScratch::searchTimingLabels(
    const EndpointRouteSearchRequest &request, Labels &labels, Heap &heap) {
  const PnrIndex invalidLabel = getInvalidPnrIndex();
  advanceGeneration(timingStateLabelEpochs_, timingLabelGeneration_);
  labels.clear();
  heap.clear();
  bool costRangePruned = false;
  bool capacityRejected = false;
  std::optional<CapacityLabelArena<Labels>> capacityLabels;
  if (request.capacity)
    capacityLabels.emplace(labels, graph_, *request.capacity);

  const auto key = [&](PnrIndex label) {
    const TimingSearchLabel &value = labels[label];
    // Labels retain the checked sum of distance and this query's fixed
    // heuristic. Derive the tie-breaker without another cached-row lookup.
    return std::make_tuple(value.priority, value.priority - value.distance,
                           value.endpoint, value.requirementMet,
                           value.arrivalQuanta, value.distance);
  };
  const auto heapWorse = [&](PnrIndex lhs, PnrIndex rhs) {
    if (key(lhs) != key(rhs))
      return key(lhs) > key(rhs);
    if (request.capacity)
      if (const auto order = capacityLabels->compare(lhs, rhs); order != 0)
        return order > 0;
    return lhs > rhs;
  };
  const auto push = [&](PnrIndex label) {
    heap.push_back(label);
    std::push_heap(heap.begin(), heap.end(), heapWorse);
  };
  const auto pop = [&]() {
    std::pop_heap(heap.begin(), heap.end(), heapWorse);
    const PnrIndex result = heap.back();
    heap.pop_back();
    return result;
  };
  const auto addLabel = [&](PnrIndex endpoint, bool requirementMet,
                            std::uint64_t arrival, RouteCost distance,
                            PnrIndex predecessorLabel, PnrIndex predecessorArc,
                            typename CapacityLabelArena<Labels>::Delta delta)
      -> llvm::Expected<std::optional<PnrIndex>> {
    const PnrIndex state = searchState(endpoint, requirementMet);
    if (state >= timingStateLabelHeads_.size())
      return invalid("physical timing search state is out of range");
    const TimingSearchLabel proposed{endpoint,
                                     predecessorLabel,
                                     predecessorArc,
                                     invalidLabel,
                                     arrival,
                                     distance,
                                     0,
                                     requirementMet,
                                     true};
    PnrIndex existingOrdinal =
        timingStateLabelEpochs_[state] == timingLabelGeneration_
            ? timingStateLabelHeads_[state]
            : invalidLabel;
    for (; existingOrdinal != invalidLabel;
         existingOrdinal = labels[existingOrdinal].nextStateLabel) {
      const TimingSearchLabel &existing = labels[existingOrdinal];
      if (existing.active && existing.arrivalQuanta <= arrival &&
          existing.distance <= distance &&
          (!request.capacity ||
           (capacityLabels->compatible(existingOrdinal, proposed, delta) &&
            (existing.distance < distance ||
             capacityLabels->comparePaths(existingOrdinal, proposed) <= 0))))
        return std::optional<PnrIndex>();
    }
    existingOrdinal = timingStateLabelEpochs_[state] == timingLabelGeneration_
                          ? timingStateLabelHeads_[state]
                          : invalidLabel;
    for (; existingOrdinal != invalidLabel;
         existingOrdinal = labels[existingOrdinal].nextStateLabel) {
      TimingSearchLabel &existing = labels[existingOrdinal];
      if (existing.active && arrival <= existing.arrivalQuanta &&
          distance <= existing.distance &&
          (!request.capacity ||
           (capacityLabels->compatible(existingOrdinal, proposed, delta) &&
            (distance < existing.distance ||
             capacityLabels->comparePaths(existingOrdinal, proposed) > 0))))
        existing.active = false;
    }
    if (labels.size() >= std::numeric_limits<PnrIndex>::max())
      return overflow("physical timing label domain exceeds PnrIndex");
    const RouteCost lowerBound = queryForwardHeuristic(endpoint);
    if (lowerBound == routeCostInfinity)
      return std::optional<PnrIndex>();
    const auto priority = representableSum(distance, lowerBound);
    if (!priority) {
      costRangePruned = true;
      return std::optional<PnrIndex>();
    }
    const PnrIndex ordinal = static_cast<PnrIndex>(labels.size());
    const PnrIndex oldHead =
        timingStateLabelEpochs_[state] == timingLabelGeneration_
            ? timingStateLabelHeads_[state]
            : invalidLabel;
    labels.push_back({endpoint, predecessorLabel, predecessorArc, oldHead,
                      arrival, distance, *priority, requirementMet, true});
    if (request.capacity)
      capacityLabels->push(delta);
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
    typename CapacityLabelArena<Labels>::Delta delta;
    if (request.capacity)
      delta = CapacityLabelArena<Labels>::sourceDelta(source);
    auto inserted = addLabel(source, false, sourceArrival, *initialCost,
                             invalidLabel, invalidLabel, delta);
    if (!inserted)
      return inserted.takeError();
  }

  PnrIndex bestTargetLabel = invalidLabel;
  RouteCost bestCost = routeCostInfinity;
  std::uint64_t bestTargetArrival = std::numeric_limits<std::uint64_t>::max();
  const auto targetWorse = [&](PnrIndex candidate, std::uint64_t arrival) {
    if (bestTargetLabel == invalidLabel)
      return false;
    const auto keyFor = [&](PnrIndex ordinal, std::uint64_t terminalArrival) {
      const PnrIndex endpoint = labels[ordinal].endpoint;
      return std::make_tuple(targetPreferenceRank(endpoint), endpoint,
                             terminalArrival);
    };
    const auto bestKey = keyFor(bestTargetLabel, bestTargetArrival);
    const auto candidateKey = keyFor(candidate, arrival);
    if (bestKey != candidateKey)
      return bestKey < candidateKey;
    if (request.capacity)
      if (const auto order =
              capacityLabels->compare(bestTargetLabel, candidate);
          order != 0)
        return order < 0;
    return bestTargetLabel < candidate;
  };
  std::uint64_t expansions = 0;
  while (!heap.empty()) {
    while (!heap.empty() && !labels[heap.front()].active)
      (void)pop();
    if (heap.empty())
      break;
    if (bestTargetLabel != invalidLabel) {
      const RouteCost nextLowerBound = labels[heap.front()].priority;
      if (nextLowerBound > bestCost)
        break;
    }
    if (expansions == request.endpointExpansionLimit)
      return failure(
          EndpointRouteSearchFailureKind::WorkLimit,
          "endpoint expansion limit reached before timing optimality proof");
    const PnrIndex labelOrdinal = pop();
    const TimingSearchLabel label = labels[labelOrdinal];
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
      if (targetCost && (*targetCost < bestCost ||
                         (*targetCost == bestCost &&
                          !targetWorse(labelOrdinal, terminalArrival)))) {
        bestTargetLabel = labelOrdinal;
        bestCost = *targetCost;
        bestTargetArrival = terminalArrival;
      }
      if (llvm::Error error =
              workLedger_.consume(SpatialPnrWorkKind::EndpointExpansion))
        return std::move(error);
      continue;
    }

    if (request.capacity)
      capacityLabels->beginExpansion(labelOrdinal);
    const PnrIndex begin = graph_.adjacencyOffsets[label.endpoint];
    const PnrIndex end = graph_.adjacencyOffsets[label.endpoint + 1];
    for (PnrIndex arc = begin; arc < end; ++arc) {
      if (!arcEligible(arc, request, true))
        continue;
      const PnrIndex successor = graph_.arcs[arc].target;
      if ((request.capacity || request.forbidSourceReentry) &&
          successor != label.endpoint &&
          (isSource(successor) ||
           llvm::binary_search(request.excludedAttachmentEndpoints, successor)))
        continue;
      const PnrIndex traversal = graph_.arcs[arc].traversal;
      if (request.capacity) {
        if (capacityLabels->containsEndpoint(successor))
          continue;
        auto fits = capacityLabels->extend(traversal);
        if (!fits)
          return completeEndpointExpansionFailure(workLedger_,
                                                  fits.takeError());
        if (!*fits) {
          capacityRejected = true;
          continue;
        }
      }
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
      auto arcCost = searchArcCost(request, arc, !request.capacity);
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
      const bool selectsRequired =
          !request.requiredTraversalBits.empty() &&
          traversal / 64 < request.requiredTraversalBits.size() &&
          (request.requiredTraversalBits[traversal / 64] &
           (std::uint64_t{1} << (traversal % 64))) != 0;
      const std::uint64_t successorArrival =
          request.arcTimingRegisteredDestination[arc] ? 0 : reached;
      typename CapacityLabelArena<Labels>::Delta delta;
      if (request.capacity)
        delta = capacityLabels->appendDelta(labelOrdinal, successor);
      auto inserted =
          addLabel(successor, label.requirementMet || selectsRequired,
                   successorArrival, *distance, labelOrdinal, arc, delta);
      if (!inserted)
        return completeEndpointExpansionFailure(workLedger_,
                                                inserted.takeError());
      if (request.capacity && !*inserted)
        capacityLabels->discard(delta);
    }
    if (llvm::Error error =
            workLedger_.consume(SpatialPnrWorkKind::EndpointExpansion))
      return std::move(error);
  }

  if (bestTargetLabel == invalidLabel) {
    if (capacityRejected)
      return llvm::make_error<EndpointRouteSearchFailure>(
          costRangePruned || heuristicCostRangePruned()
              ? EndpointRouteSearchFailureKind::CostRangeExhausted
              : EndpointRouteSearchFailureKind::Unreachable,
          "endpoint route search rejected a residual-capacity extension",
          /*rejectedCapacityExtension=*/true);
    return noTargetFailure(costRangePruned, "(timing-aware)");
  }

  path_.clear();
  PnrIndex label = bestTargetLabel;
  while (labels[label].predecessorLabel != invalidLabel) {
    if (labels[label].predecessorArc == invalidLabel)
      return invalid("physical timing predecessor chain has no arc");
    path_.push_back(labels[label].predecessorArc);
    label = labels[label].predecessorLabel;
    if (label >= labels.size())
      return invalid("physical timing predecessor chain is out of range");
  }
  const PnrIndex source = labels[label].endpoint;
  if (!isSource(source))
    return invalid("physical timing predecessor chain has no source");
  std::reverse(path_.begin(), path_.end());
  return EndpointRouteSearchResult{source, labels[bestTargetLabel].endpoint,
                                   bestCost, path_};
}

std::optional<EndpointRouteSearchScratch::SequentialSearchStorage>
EndpointRouteSearchScratch::sequentialSearchStorageBound(
    EndpointRoutingGraphView graph,
    llvm::ArrayRef<FrozenSpatialTraversal> traversals,
    llvm::ArrayRef<std::uint8_t> activeTraversals, std::uint64_t claimCount,
    std::uint64_t endpointExpansionLimit) {
  std::uint64_t fanout = 0;
  std::uint64_t claimsPerExpansion = 0;
  for (std::size_t index = 1; index < graph.adjacencyOffsets.size(); ++index) {
    const auto begin = graph.adjacencyOffsets[index - 1];
    const auto end = graph.adjacencyOffsets[index];
    std::uint64_t activeArcs = 0;
    std::uint64_t claims = 0;
    for (const auto &arc : graph.arcs.slice(begin, end - begin)) {
      if (!activeTraversals[arc.traversal])
        continue;
      ++activeArcs;
      const auto next = llvm::checkedAddUnsigned(
          claims, std::uint64_t{traversals[arc.traversal].routeClaimCount});
      if (!next)
        return std::nullopt;
      claims = *next;
    }
    fanout = std::max(fanout, activeArcs);
    claimsPerExpansion = std::max(claimsPerExpansion, claims);
  }
  const auto successors =
      llvm::checkedMulUnsigned(endpointExpansionLimit, fanout);
  const auto labels =
      successors ? llvm::checkedAddUnsigned(std::uint64_t{graph.endpointCount},
                                            *successors)
                 : std::nullopt;
  const auto addedClaims =
      llvm::checkedMulUnsigned(endpointExpansionLimit, claimsPerExpansion);
  if (!labels || !addedClaims)
    return std::nullopt;

  // The deque values never move. Allow for partially occupied end blocks
  // and the overlapping index allocations when the block map grows.
  const auto dequeBytes =
      [](std::uint64_t count,
         std::uint64_t width) -> std::optional<std::uint64_t> {
    const auto blocks = llvm::divideCeil(count, 512 / width);
    const auto values = llvm::checkedMulUnsigned(count, width);
    const auto index =
        llvm::checkedMulUnsigned(blocks, std::uint64_t{8 * sizeof(void *)});
    auto total = values && index ? llvm::checkedAddUnsigned(*values, *index)
                                 : std::nullopt;
    return total ? llvm::checkedAddUnsigned(*total, UINT64_C(16384))
                 : std::nullopt;
  };
  const auto metadata = dequeBytes(
      *labels,
      sizeof(
          typename CapacityLabelArena<std::deque<TimingSearchLabel>>::Delta));
  const auto timing = dequeBytes(*labels, sizeof(TimingSearchLabel));
  const auto arena = dequeBytes(*addedClaims, sizeof(PnrIndex));
  const auto heap = dequeBytes(*labels, sizeof(PnrIndex));
  if (!metadata || !timing || !arena || !heap)
    return std::nullopt;
  auto labelBytes = llvm::checkedAddUnsigned(*metadata, *timing);
  const auto charge = [&](std::optional<std::uint64_t> bytes) {
    labelBytes = labelBytes && bytes
                     ? llvm::checkedAddUnsigned(*labelBytes, *bytes)
                     : std::nullopt;
  };
  charge(arena);
  // Four temporary claim views and two endpoint/traversal views can hold
  // their old and new vector buffers during growth.
  charge(llvm::checkedMulUnsigned(
      claimCount,
      std::uint64_t{12 * sizeof(EndpointRouteCapacityView::Claim)}));
  charge(llvm::checkedMulUnsigned(std::uint64_t{graph.endpointCount},
                                  std::uint64_t{6 * sizeof(PnrIndex)}));
  charge(llvm::checkedMulUnsigned(
      llvm::divideCeil(std::uint64_t{graph.endpointCount}, 64),
      std::uint64_t{sizeof(std::uint64_t)}));
  if (!labelBytes)
    return std::nullopt;
  return SequentialSearchStorage{*labelBytes, *heap};
}
