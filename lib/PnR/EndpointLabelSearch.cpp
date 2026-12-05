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
#include <type_traits>
#include <utility>

using namespace loom::pnr;
using namespace loom::pnr::endpoint_search;

class EndpointRouteSearchScratch::CompactTimingLabels final {
public:
  // A predecessor arc also identifies the endpoint of a non-source label.
  // The same word holds the two flags and a mask into that arc's frozen
  // traversal claim row. The heap and state-list links keep full ordinals.
  static constexpr unsigned indexBits = 22;
  static constexpr std::uint32_t indexMask = (1u << indexBits) - 1;
  static constexpr std::uint32_t requirementBit = 1u << 30;
  static constexpr std::uint32_t activeBit = 1u << 31;
  static constexpr PnrIndex maxClaimCount = 8;

  struct Record final {
    std::uint64_t arrival;
    RouteCost priority;
    std::uint32_t parent;
    std::uint32_t nextStateLabel;
    std::uint32_t arcOrSource;
    std::uint32_t fingerprint;
  };
  static_assert(sizeof(Record) == 32);

  static bool supports(EndpointRoutingGraphView graph,
                       llvm::ArrayRef<FrozenSpatialTraversal> traversals = {}) {
    return sizeof(PnrIndex) == sizeof(std::uint32_t) &&
           graph.endpointCount <= indexMask + 1 &&
           graph.arcs.size() <= indexMask + 1 &&
           llvm::all_of(traversals, [](const auto &traversal) {
             return traversal.routeClaimCount <= maxClaimCount;
           });
  }

  explicit CompactTimingLabels(EndpointRoutingGraphView graph)
      : graph_(graph) {}

  std::size_t size() const { return records_.size(); }
  void clear() { records_.clear(); }

  TimingSearchLabel operator[](PnrIndex ordinal) const {
    const Record &record = records_[ordinal];
    const auto location = record.arcOrSource & indexMask;
    const bool source = record.parent == getInvalidPnrIndex();
    return {source ? location : graph_.arcs[location].target,
            record.parent,
            source ? getInvalidPnrIndex() : location,
            record.nextStateLabel,
            record.arrival,
            0,
            record.priority,
            (record.arcOrSource & requirementBit) != 0,
            (record.arcOrSource & activeBit) != 0};
  }

  void push_back(const TimingSearchLabel &label) {
    const PnrIndex location = label.predecessorArc == getInvalidPnrIndex()
                                  ? label.endpoint
                                  : label.predecessorArc;
    const std::uint32_t flags =
        activeBit | (label.requirementMet ? requirementBit : 0);
    records_.push_back({label.arrivalQuanta, label.priority,
                        static_cast<std::uint32_t>(label.predecessorLabel),
                        static_cast<std::uint32_t>(label.nextStateLabel),
                        static_cast<std::uint32_t>(location) | flags, 0});
  }

  void deactivate(PnrIndex label) { records_[label].arcOrSource &= ~activeBit; }

  void setClaims(std::uint32_t fingerprint, std::uint8_t mask) {
    records_.back().fingerprint = fingerprint;
    records_.back().arcOrSource |= std::uint32_t{mask} << indexBits;
  }

  std::uint32_t fingerprint(PnrIndex label) const {
    return records_[label].fingerprint;
  }

  std::uint8_t claimMask(PnrIndex label) const {
    return static_cast<std::uint8_t>(records_[label].arcOrSource >> indexBits);
  }

private:
  EndpointRoutingGraphView graph_;
  std::deque<Record> records_;
};

template <typename Labels>
class EndpointRouteSearchScratch::CapacityLabelArena final {
public:
  static constexpr bool compact = std::is_same_v<Labels, CompactTimingLabels>;

  struct Delta final {
    std::size_t claimOffset = 0;
    PnrIndex claimCount = 0;
    std::uint32_t fingerprint = 0;
    std::uint8_t claimMask = 0;
  };

  CapacityLabelArena(Labels &labels, EndpointRoutingGraphView graph,
                     const EndpointRouteCapacityView &capacity)
      : labels_(labels), graph_(graph), capacity_(capacity),
        expandedPath_(graph.endpointCount) {}

  static Delta sourceDelta(PnrIndex endpoint) {
    Delta delta;
    delta.fingerprint = llvm::hash_value(endpoint);
    return delta;
  }

  void push(Delta delta) {
    if constexpr (compact)
      labels_.setClaims(delta.fingerprint, delta.claimMask);
    else
      deltas_.push_back(delta);
  }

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

  Delta appendDelta(PnrIndex parent, PnrIndex endpoint, PnrIndex traversal) {
    Delta delta;
    delta.claimOffset = claims_.size();
    delta.fingerprint = ref(parent).delta.fingerprint ^
                        static_cast<std::uint32_t>(llvm::hash_value(endpoint));
    auto previous = parentClaims_.begin();
    for (const auto &claim : branchClaims_) {
      if (previous != parentClaims_.end() && *previous == claim) {
        ++previous;
        continue;
      }
      if constexpr (compact) {
        const auto keys = traversalClaims(traversal);
        const auto key = llvm::find(keys, claim.ordinal);
        assert(key != keys.end());
        delta.claimMask |= 1u << (key - keys.begin());
      } else {
        claims_.push_back(claim.ordinal);
        ++delta.claimCount;
      }
      delta.fingerprint ^=
          static_cast<std::uint32_t>(llvm::hash_combine(claim.ordinal, true));
    }
    return delta;
  }

  void discard(Delta delta) {
    if constexpr (!compact)
      claims_.resize(delta.claimOffset);
  }

  int compare(PnrIndex lhs, PnrIndex rhs) {
    return compare(ref(lhs), ref(rhs));
  }

  int comparePaths(PnrIndex lhs, const TimingSearchLabel &rhs) {
    return comparePaths(labels_[lhs], rhs);
  }

  bool compatible(PnrIndex lhs, const TimingSearchLabel &rhs,
                  const Delta &delta) {
    const auto left = ref(lhs);
    if (left.delta.fingerprint != delta.fingerprint)
      return false;
    // Extensions of the same prefix at this endpoint can differ only in
    // their new claim keys. Hash matches still need an exact comparison.
    if (left.label.predecessorLabel == rhs.predecessorLabel) {
      if constexpr (compact) {
        if (left.label.predecessorArc == rhs.predecessorArc)
          return left.delta.claimMask == delta.claimMask;
      } else {
        const auto first = claims_.begin() + left.delta.claimOffset;
        return left.delta.claimCount == delta.claimCount &&
               std::equal(first, first + left.delta.claimCount,
                          claims_.begin() + delta.claimOffset);
      }
    } else {
      collectEndpoints(left, leftPath_);
      collectEndpoints({rhs, delta}, rightPath_);
      if (leftPath_ != rightPath_)
        return false;
    }
    collectClaims(left, leftClaims_);
    collectClaims({rhs, delta}, rightClaims_);
    return leftClaims_ == rightClaims_;
  }

private:
  struct LabelRef final {
    TimingSearchLabel label;
    Delta delta;
  };

  LabelRef ref(PnrIndex ordinal) const {
    if constexpr (compact) {
      Delta delta;
      delta.fingerprint = labels_.fingerprint(ordinal);
      delta.claimMask = labels_.claimMask(ordinal);
      return {labels_[ordinal], delta};
    } else {
      return {labels_[ordinal], deltas_[ordinal]};
    }
  }

  llvm::ArrayRef<PnrIndex> traversalClaims(PnrIndex traversal) const {
    const auto &row = capacity_.traversals[traversal];
    return capacity_.traversalClaimKeys.slice(row.routeClaimOffset,
                                              row.routeClaimCount);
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
      const auto append = [&](PnrIndex claim) {
        claims.push_back({capacity_.claims[claim].capacityDimension,
                          capacity_.canonicalClaimRanks[claim], claim});
      };
      if constexpr (compact) {
        if (!entry.delta.claimMask)
          return;
        const auto traversal =
            graph_.arcs[entry.label.predecessorArc].traversal;
        for (auto [bit, claim] : llvm::enumerate(traversalClaims(traversal)))
          if (entry.delta.claimMask & (1u << bit))
            append(claim);
      } else {
        for (std::size_t i = 0; i < entry.delta.claimCount; ++i)
          append(claims_[entry.delta.claimOffset + i]);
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
    for (auto label = head; label.predecessorArc != getInvalidPnrIndex();
         label = labels_[label.predecessorLabel])
      path.push_back(graph_.arcs[label.predecessorArc].traversal);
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

  Labels &labels_;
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
  if (!request.capacity && !queryLocalTiming_)
    return searchTimingLabels(request, timingLabels_, timingHeap_);

  // Sequential routing and its PathFinder queries can share the same peak
  // allowance. Their segmented storage is released before the query returns.
  std::deque<PnrIndex> heap;
  if (CompactTimingLabels::supports(
          graph_, request.capacity
                      ? request.capacity->traversals
                      : llvm::ArrayRef<FrozenSpatialTraversal>())) {
    CompactTimingLabels labels(graph_);
    return searchTimingLabels(request, labels, heap);
  }
  std::deque<TimingSearchLabel> labels;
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

  const auto labelDistance = [&](const TimingSearchLabel &label) {
    if constexpr (CapacityLabelArena<Labels>::compact)
      return label.priority - heuristic(label.endpoint);
    else
      return label.distance;
  };
  const auto key = [&](PnrIndex label) {
    const TimingSearchLabel &value = labels[label];
    // Keep the exact heuristic tie-breaker for both storage layouts.
    RouteCost lowerBound;
    if constexpr (CapacityLabelArena<Labels>::compact)
      lowerBound = heuristic(value.endpoint);
    else
      lowerBound = value.priority - value.distance;
    return std::make_tuple(value.priority, lowerBound, value.endpoint,
                           value.requirementMet, value.arrivalQuanta,
                           value.priority - lowerBound);
  };
  const auto heapWorse = [&](PnrIndex lhs, PnrIndex rhs) {
    const auto left = key(lhs);
    const auto right = key(rhs);
    if (left != right)
      return left > right;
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
      const auto existingDistance = labelDistance(existing);
      if (existing.active && existing.arrivalQuanta <= arrival &&
          existingDistance <= distance &&
          (!request.capacity ||
           (capacityLabels->compatible(existingOrdinal, proposed, delta) &&
            (existingDistance < distance ||
             capacityLabels->comparePaths(existingOrdinal, proposed) <= 0))))
        return std::optional<PnrIndex>();
    }
    existingOrdinal = timingStateLabelEpochs_[state] == timingLabelGeneration_
                          ? timingStateLabelHeads_[state]
                          : invalidLabel;
    for (; existingOrdinal != invalidLabel;
         existingOrdinal = labels[existingOrdinal].nextStateLabel) {
      const TimingSearchLabel &existing = labels[existingOrdinal];
      const auto existingDistance = labelDistance(existing);
      if (existing.active && arrival <= existing.arrivalQuanta &&
          distance <= existingDistance &&
          (!request.capacity ||
           (capacityLabels->compatible(existingOrdinal, proposed, delta) &&
            (distance < existingDistance ||
             capacityLabels->comparePaths(existingOrdinal, proposed) > 0)))) {
        if constexpr (CapacityLabelArena<Labels>::compact)
          labels.deactivate(existingOrdinal);
        else
          labels[existingOrdinal].active = false;
      }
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
    const RouteCost labelCost = labelDistance(label);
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
      const auto targetCost = representableSum(labelCost, *terminalPenalty);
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
      auto distance = representableSum(labelCost, *arcCost);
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
        delta = capacityLabels->appendDelta(labelOrdinal, successor, traversal);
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

namespace {

std::optional<std::uint64_t> dequeStorageBound(std::uint64_t count,
                                               std::uint64_t width) {
  // Values never move. Include partially occupied end blocks and overlapping
  // index allocations when the block map grows.
  const auto blocks = llvm::divideCeil(count, 512 / width);
  const auto values = llvm::checkedMulUnsigned(count, width);
  const auto index =
      llvm::checkedMulUnsigned(blocks, std::uint64_t{8 * sizeof(void *)});
  auto total = values && index ? llvm::checkedAddUnsigned(*values, *index)
                               : std::nullopt;
  return total ? llvm::checkedAddUnsigned(*total, UINT64_C(16384))
               : std::nullopt;
}

struct TimingSearchCounts final {
  std::uint64_t labels;
  std::uint64_t queued;
};

std::optional<TimingSearchCounts>
boundTimingSearchCounts(std::uint64_t sources, std::uint64_t fanout,
                        std::uint64_t expansionLimit) {
  const auto successors = llvm::checkedMulUnsigned(expansionLimit, fanout);
  if (!successors)
    return std::nullopt;
  const auto labels = llvm::checkedAddUnsigned(sources, *successors);
  // Each expansion removes one label before it can enqueue its successors.
  const auto queued = llvm::checkedAddUnsigned(
      sources, fanout ? *successors - expansionLimit : 0);
  if (!labels || !queued)
    return std::nullopt;
  return TimingSearchCounts{*labels, *queued};
}

} // namespace

std::optional<EndpointRouteSearchScratch::QueryLocalStorage>
EndpointRouteSearchScratch::retainedStorageBound(
    EndpointRoutingGraphView graph, std::uint64_t endpointExpansionLimit,
    llvm::ArrayRef<std::uint8_t> activeTraversals) {
  if (activeTraversals.size() != graph.traversalReplicationGroups.size())
    return std::nullopt;
  const auto fixed = retainedStorageBound(graph, 0);
  // The returned path outlives the query; each predecessor was expanded.
  // Its old and new vector buffers can coexist during growth.
  const auto path = llvm::checkedMulUnsigned(
      endpointExpansionLimit, std::uint64_t{3 * sizeof(PnrIndex)});
  if (!fixed || !path)
    return std::nullopt;
  const auto retained = llvm::checkedAddUnsigned(*fixed, *path);
  if (!retained)
    return std::nullopt;

  std::uint64_t fanout = 0;
  for (std::size_t row = 1; row < graph.adjacencyOffsets.size(); ++row) {
    const auto begin = graph.adjacencyOffsets[row - 1];
    const auto end = graph.adjacencyOffsets[row];
    fanout = std::max<std::uint64_t>(
        fanout, llvm::count_if(graph.arcs.slice(begin, end - begin),
                               [&](const EndpointRoutingArc &arc) {
                                 return activeTraversals[arc.traversal] != 0;
                               }));
  }
  const auto counts = boundTimingSearchCounts(graph.endpointCount, fanout,
                                              endpointExpansionLimit);
  if (!counts)
    return std::nullopt;
  const auto timingBytes = dequeStorageBound(
      counts->labels, CompactTimingLabels::supports(graph)
                          ? sizeof(CompactTimingLabels::Record)
                          : sizeof(TimingSearchLabel));
  const auto heapBytes = dequeStorageBound(counts->queued, sizeof(PnrIndex));
  if (!timingBytes || !heapBytes)
    return std::nullopt;
  const auto timingQuery = llvm::checkedAddUnsigned(*timingBytes, *heapBytes);
  if (!timingQuery)
    return std::nullopt;
  return QueryLocalStorage{*retained, *timingQuery};
}

std::optional<EndpointRouteSearchScratch::SequentialSearchStorage>
EndpointRouteSearchScratch::sequentialSearchStorageBound(
    EndpointRoutingGraphView graph,
    llvm::ArrayRef<FrozenSpatialTraversal> traversals,
    llvm::ArrayRef<std::uint8_t> activeTraversals, std::uint64_t claimCount,
    std::uint64_t endpointExpansionLimit) {
  const bool compact = CompactTimingLabels::supports(graph, traversals);
  std::uint64_t fanout = 0;
  std::uint64_t claimsPerExpansion = 0;
  for (std::size_t index = 1; index < graph.adjacencyOffsets.size(); ++index) {
    const auto begin = graph.adjacencyOffsets[index - 1];
    const auto end = graph.adjacencyOffsets[index];
    std::uint64_t activeArcs = 0;
    std::uint64_t claims = 0;
    for (const auto &arc : graph.arcs.slice(begin, end - begin)) {
      if (!activeTraversals[arc.traversal] || arc.target == index - 1)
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
  const auto counts = boundTimingSearchCounts(graph.endpointCount, fanout,
                                              endpointExpansionLimit);
  if (!counts)
    return std::nullopt;

  const auto timing = dequeStorageBound(
      counts->labels,
      compact ? sizeof(CompactTimingLabels::Record) : sizeof(TimingSearchLabel));
  const auto heap = dequeStorageBound(counts->queued, sizeof(PnrIndex));
  if (!timing || !heap)
    return std::nullopt;
  auto labelBytes = timing;
  const auto charge = [&](std::optional<std::uint64_t> bytes) {
    labelBytes = labelBytes && bytes
                     ? llvm::checkedAddUnsigned(*labelBytes, *bytes)
                     : std::nullopt;
  };
  if (!compact) {
    charge(dequeStorageBound(
        counts->labels,
        sizeof(CapacityLabelArena<std::deque<TimingSearchLabel>>::Delta)));
    const auto addedClaims =
        llvm::checkedMulUnsigned(endpointExpansionLimit, claimsPerExpansion);
    if (!addedClaims)
      return std::nullopt;
    charge(dequeStorageBound(*addedClaims, sizeof(PnrIndex)));
  }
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
