#include "SpatialCorrectionStorage.h"

#include "PnR/SpatialCorrection.h"
#include "SpatialBindingRelationModel.h"
#include "SpatialProgressIndex.h"
#include "SpatialRecurrenceTimingInternal.h"
#include "SpatialTagAssignmentState.h"

#include "llvm/Support/CheckedArithmetic.h"

#include <algorithm>
#include <initializer_list>

namespace loom::pnr::detail {
namespace {

class ByteBound final {
public:
  void add(std::uint64_t width,
           std::initializer_list<std::uint64_t> dimensions = {}) {
    std::optional<std::uint64_t> bytes = width;
    for (const auto count : dimensions) {
      if (!bytes)
        break;
      bytes = llvm::checkedMulUnsigned(*bytes, count);
    }
    total_ = total_ && bytes ? llvm::checkedAddUnsigned(*total_, *bytes)
                             : std::nullopt;
  }

  llvm::Expected<std::uint64_t> finish() const {
    if (!total_ || *total_ > std::numeric_limits<std::size_t>::max())
      return llvm::createStringError(std::errc::value_too_large,
                                     "correction storage bound overflows");
    return *total_;
  }

private:
  std::optional<std::uint64_t> total_ = 0;
};

struct Dimensions final {
  std::uint64_t compute;
  std::uint64_t memory;
  std::uint64_t anchors;
  std::uint64_t maximumDomain;
  std::uint64_t nets;
  std::uint64_t sinks;
  std::uint64_t endpoints;
  std::uint64_t traversals;
  std::uint64_t tagsPerTree;
  std::uint64_t tagDomains;
  std::uint64_t tagWords;
};

Dimensions dimensions(const FrozenSpatialPnrProblem &p) {
  const auto &model = p.bindingRelations();
  const auto &routing = p.routing();
  Dimensions result{model.computeDecisionCount(),
                    model.memoryDecisionCount(),
                    0,
                    0,
                    p.transfers().logicalNets().size(),
                    p.transfers().logicalNetSinks().size(),
                    routing.routingEndpoints().size(),
                    routing.traversals().size(),
                    0,
                    routing.tagContinuity().matchDomains().size(),
                    0};
  const auto addDomain = [&](std::uint64_t choices) {
    if (choices > 1) {
      ++result.anchors;
      result.maximumDomain = std::max(result.maximumDomain, choices);
    }
  };
  for (PnrIndex i = 0; i < result.compute; ++i)
    addDomain(model.computeChoices(i).size());
  for (PnrIndex i = 0; i < result.memory; ++i)
    addDomain(model.memoryChoices(i).size());
  // One continuity segment can start at each tagged tree node.
  for (const auto &endpoint : routing.routingEndpoints()) {
    const std::uint64_t width = endpoint.dataPath.tagWidthBits;
    result.tagsPerTree += width != 0;
    result.tagWords = std::max(result.tagWords, (width + 63) / 64);
  }
  return result;
}

llvm::Expected<std::uint64_t>
boundObservation(const FrozenSpatialPnrProblem &p,
                 const fabric::FabricArtifactView &fabric,
                 const Dimensions &d) {
  ByteBound occurrenceCount;
  occurrenceCount.add(fabric.moduleDomainMembers().size());
  occurrenceCount.add(fabric.peOccurrences().size());
  occurrenceCount.add(fabric.fuOccurrences().size());
  occurrenceCount.add(fabric.memoryOccurrences().size());
  occurrenceCount.add(fabric.switchOccurrences().size());
  occurrenceCount.add(fabric.fifoOccurrences().size());
  occurrenceCount.add(fabric.boundaryOccurrences().size());
  auto occurrences = occurrenceCount.finish();
  if (!occurrences)
    return occurrences.takeError();

  const std::uint64_t realizations = d.compute + d.memory;
  ByteBound nodeCount;
  nodeCount.add(*occurrences);
  nodeCount.add(d.traversals);
  nodeCount.add(realizations);
  nodeCount.add(d.nets);
  auto nodes = nodeCount.finish();
  if (!nodes)
    return nodes.takeError();

  // Native narrow columns plus one simultaneous module-input copy. The
  // dense bound includes columns even on blocks where their value is absent.
  constexpr std::uint64_t byteColumns = 4;
  constexpr std::uint64_t shortColumns = 2;
  constexpr std::uint64_t intColumns = 13;
  constexpr std::uint64_t nodeBytes =
      byteColumns + 2 * shortColumns + 4 * intColumns;
  constexpr std::uint64_t arcBytes = 2 * 4 + 1 + 2;
  ByteBound bytes;
  bytes.add(2 * nodeBytes, {*nodes});
  bytes.add(2 * 43 * sizeof(float));
  const auto bidirectionalArcs = [&](std::uint64_t count) {
    bytes.add(2 * 2 * arcBytes, {count});
  };
  bidirectionalArcs(p.routing().traversalEndpoints().size());
  bidirectionalArcs(fabric.fuOccurrences().size());
  bidirectionalArcs(d.nets);
  bidirectionalArcs(d.sinks);
  bidirectionalArcs(realizations);
  // RoutedOver and its inverse, with at most one edge per traversal and
  // two traversals for a local transfer.
  bytes.add(2 * 2 * arcBytes, {d.nets, std::max(d.traversals, UINT64_C(2))});
  bytes.add(1, {*occurrences, (realizations + 7) / 8});

  ByteBound computeValueUniverse;
  for (const auto &fu : fabric.fuOccurrences()) {
    const auto parent = fabric.parentPeOf(fu);
    if (!parent)
      return llvm::createStringError(std::errc::invalid_argument,
                                     "frozen FU has no parent PE");
    computeValueUniverse.add(
        std::max<std::uint64_t>(1, fabric.peResidentContextCount(*parent)));
  }
  auto computeValues = computeValueUniverse.finish();
  if (!computeValues)
    return computeValues.takeError();
  // Every exclusion comes from the cross product of one anchor with its
  // occurrence/context universe. Include memory rows conservatively.
  bytes.add(4 + 4 + 2, {d.compute, *computeValues});
  bytes.add(4 + 4 + 2, {d.memory, fabric.memoryOccurrences().size()});

  // One selected anchor's candidate set, one module-input copy, and both
  // output logit vectors. Feature construction needs forward/reverse
  // distances, their queues and a per-realization incidence mark.
  constexpr std::uint64_t candidateBytes = 4 + 2 + 11 * 4 + 1 + 1;
  bytes.add(2 * candidateBytes + sizeof(float), {d.maximumDomain});
  bytes.add(sizeof(float), {d.anchors});
  bytes.add(4 * sizeof(PnrIndex), {*nodes});
  bytes.add(sizeof(std::uint8_t), {realizations});
  return bytes.finish();
}

void addSelections(ByteBound &bytes, const FrozenSpatialPnrProblem &p,
                   const Dimensions &d) {
  bytes.add(sizeof(SpatialComputeBindingSelection), {d.compute});
  bytes.add(sizeof(SpatialMemoryBindingSelection), {d.memory});
  bytes.add(sizeof(PnrIndex), {p.ports().portDemands().size()});
  bytes.add(sizeof(PnrIndex), {p.ports().graphBoundaries().size()});
  bytes.add(sizeof(PnrIndex), {p.realizations().memoryActors().size()});
  bytes.add(sizeof(SpatialLogicalMemoryBindingSelection),
            {p.memory().logicalBindings().size()});
  bytes.add(sizeof(PnrIndex), {p.memory().rootedUses().size()});
  bytes.add(sizeof(PnrIndex), {p.memory().exposures().size()});
  bytes.add(sizeof(PnrIndex), {d.nets});
}

llvm::Expected<std::uint64_t>
boundRoutedSnapshot(const FrozenSpatialPnrProblem &p, const Dimensions &d) {
  ByteBound payload;
  addSelections(payload, p, d);
  payload.add(sizeof(PnrIndex), {d.nets});
  payload.add(sizeof(SpatialFullyRoutedSnapshot::SinkPath), {d.sinks});
  // Each source-to-sink path is stored independently. A path cannot visit
  // an endpoint twice, even if many sinks share the same long prefix.
  payload.add(sizeof(PnrIndex), {d.sinks, d.endpoints});
  payload.add(sizeof(std::size_t), {d.nets + 1});
  payload.add(sizeof(std::optional<llvm::APInt>), {d.nets, d.tagsPerTree});
  payload.add(sizeof(std::uint64_t), {d.nets, d.tagsPerTree, d.tagWords});
  auto bytes = payload.finish();
  if (!bytes)
    return bytes.takeError();
  ByteBound snapshot;
  snapshot.add(sizeof(SpatialFullyRoutedSnapshot));
  // The growing snapshot vectors can retain up to twice their logical size.
  snapshot.add(2, {*bytes});
  return snapshot.finish();
}

llvm::Expected<std::uint64_t>
boundCandidateCapture(const FrozenSpatialPnrProblem &p, const Dimensions &d) {
  ByteBound bytes;
  bytes.add(sizeof(SpatialCandidateState));
  addSelections(bytes, p, d);
  bytes.add(sizeof(PnrIndex), {p.bindingRelations().decisionCount()});
  bytes.add(2 * sizeof(PnrIndex),
            {p.capacity().resourceTimeEnvelopes().size()});
  bytes.add(sizeof(PnrIndex), {p.memory().serviceUseGroups().size()});
  bytes.add(sizeof(PnrIndex), {p.memory().exposureProviders().size()});
  // The maps have at most one distinct entry per rooted use or exposure.
  // DenseMap's minimum buckets are covered by the fixed 64-bucket term.
  constexpr auto memoryBucket =
      sizeof(std::pair<PnrIndex, PnrIndex>) + sizeof(PnrIndex);
  bytes.add(4 * memoryBucket, {p.memory().rootedUses().size()});
  bytes.add(4 * memoryBucket, {p.memory().exposures().size()});
  bytes.add(128 * memoryBucket);

  bytes.add(sizeof(RouteTreeState) + sizeof(RouteTreeStateHandle), {d.nets});
  // One node/free slot per endpoint. Lookup capacity is a power of two
  // holding the endpoint set below half occupancy, with minimum eight.
  bytes.add(sizeof(RouteTreeNode) + sizeof(PnrIndex), {d.nets, d.endpoints});
  bytes.add(sizeof(RouteTreeLookupEntry), {d.nets, 4 * d.endpoints + 8});
  bytes.add(4 * sizeof(PnrIndex), {d.sinks});
  bytes.add(2 * sizeof(std::uint64_t), {d.nets}); // route timing

  const auto &handshake = p.handshake();
  bytes.add(sizeof(HandshakeCandidateState));
  bytes.add(2 * sizeof(PnrIndex), {handshake.fragments().size()});
  bytes.add(sizeof(PnrIndex), {handshake.allTraversalGroups().size()});
  bytes.add(sizeof(PnrIndex), {d.traversals});
  bytes.add(8 * sizeof(PnrIndex) + 2 * sizeof(llvm::SmallVector<PnrIndex, 2>),
            {handshake.projectionNodeCount()});
  bytes.add(sizeof(FrozenSpatialHandshakeArc) + 8 * sizeof(PnrIndex) + 1,
            {handshake.projectionArcs().size()});
  bytes.add(sizeof(std::vector<PnrIndex>), {d.tagDomains});
  bytes.add(sizeof(PnrIndex), {d.tagDomains, handshake.fragments().size()});

  const std::uint64_t claims = p.routing().routeClaims().size();
  const std::uint64_t owners = p.progressIndex().finiteBufferOwners().size();
  constexpr auto countMap = sizeof(llvm::DenseMap<PnrIndex, PnrIndex>);
  constexpr auto countBucket = 2 * sizeof(PnrIndex);
  bytes.add(3 * (countMap + 64 * countBucket), {d.nets});
  bytes.add(4 * countBucket, {d.nets, d.traversals}); // traversal refcounts
  bytes.add(4 * countBucket + 1, {d.nets, claims});   // claim map and bits
  bytes.add(4 * countBucket + 1, {d.nets, owners});   // owner map and bits
  bytes.add(3 * sizeof(std::uint32_t), {d.traversals});
  bytes.add(sizeof(PnrIndex), {claims});
  bytes.add(sizeof(std::uint64_t), {p.resources().capacityDimensions().size()});
  bytes.add(sizeof(SpatialProgressNetCapacityProjection) +
                sizeof(std::uint64_t),
            {d.nets});
  bytes.add(sizeof(SpatialProgressOwnerCapacityUse), {d.nets, owners});
  bytes.add(8 * sizeof(std::uint64_t) + sizeof(PhysicalTagKeyedMap<PnrIndex>),
            {owners});
  // At most one queue-class contribution per sink path traversal. The
  // projection and its per-owner refcounts each retain a copy.
  if (d.tagsPerTree != 0)
    bytes.add(2 * (sizeof(llvm::APInt) + sizeof(PnrIndex) +
                   d.tagWords * sizeof(std::uint64_t)),
              {d.sinks, d.endpoints});

  bytes.add(sizeof(SpatialTagAssignmentStateStorage));
  bytes.add(sizeof(SpatialTagNetState), {d.nets});
  bytes.add(sizeof(PnrIndex), {d.nets, d.endpoints});
  bytes.add(2 * sizeof(PnrIndex), {d.nets, d.tagDomains + 1});
  bytes.add(sizeof(SpatialTagDomainOccupancy) +
                sizeof(std::vector<SpatialTagVertexRef>) +
                sizeof(std::vector<SpatialTagConflictPair>) + sizeof(PnrIndex),
            {d.tagDomains});
  if (d.tagsPerTree != 0) {
    const auto tagValue =
        sizeof(std::optional<llvm::APInt>) + d.tagWords * sizeof(std::uint64_t);
    bytes.add(sizeof(SpatialTagContinuitySegment) +
                  sizeof(SpatialTagVertexRef) +
                  sizeof(SpatialTagColoringComponentCache) +
                  sizeof(SpatialTagColoringVertexIdentity) +
                  sizeof(SpatialTagColoringVertex) + 8 * sizeof(PnrIndex) +
                  2 * tagValue,
              {d.nets, d.tagsPerTree});
    bytes.add(2 * sizeof(SpatialTagVertexRef) + 4 * sizeof(PnrIndex) +
                  sizeof(std::vector<SpatialTagVertexRef>) + tagValue,
              {d.nets, d.tagsPerTree, d.tagDomains});
    bytes.add(sizeof(SpatialTemporalSwitchSegmentDemand) +
                  sizeof(SpatialTemporalSwitchInputSignature) +
                  sizeof(fabric::FabricOrdinal) + sizeof(PnrIndex),
              {d.nets, d.endpoints});
    // Unique conflict pairs are retained by domain, globally, and in the
    // interference and coloring CSR. Each region is bounded by all pairs.
    bytes.add(sizeof(SpatialTagConflictPair),
              {d.tagDomains, d.nets, d.tagsPerTree, d.nets, d.tagsPerTree});
    bytes.add(sizeof(SpatialTagConflictPair) + 2 * sizeof(PnrIndex),
              {d.nets, d.tagsPerTree, d.nets, d.tagsPerTree});
    const auto &tagConstraints = p.constraints().shard(
        ::mapping::SpatialConstraintProjection::NetAssignedTagValues);
    for (const auto &net : p.transfers().logicalNets()) {
      const auto restriction = tagConstraints.restrictedDomain(
          loom::mapping::SpatialConstraintSubject{net.producer});
      if (!restriction)
        continue;
      for (const auto &value : *restriction) {
        const auto &interval =
            std::get<loom::mapping::SpatialConstraintUnsignedInterval>(value);
        bytes.add(
            sizeof(SpatialTagColoringInterval) +
                8 * ((std::uint64_t(interval.lower.getBitWidth()) + 63) / 64 +
                     (std::uint64_t(interval.upper.getBitWidth()) + 63) / 64),
            {d.tagsPerTree});
      }
    }
  }

  const auto &timing = p.recurrenceTiming();
  // Each selected feedback edge owns one witness. Its path through the
  // non-feedback DAG can share an arbitrarily long prefix with other
  // witnesses, so count the full path separately per feedback edge.
  bytes.add(sizeof(SpatialRecurrenceTimingWitness),
            {timing.feedbackEdges().size()});
  bytes.add(sizeof(SpatialRecurrenceTimingEdgeWitness),
            {timing.feedbackEdges().size(), timing.edges().size()});
  bytes.add(2 * sizeof(PnrIndex), {p.constraints().resolvedNoGoods().size()});
  bytes.add(sizeof(std::uint8_t),
            {p.constraints().resolvedNoGoodLiterals().size()});
  // The capture also owns the three frozen-domain PathFinder price histories.
  bytes.add(sizeof(PathFinderPressure),
            {p.resources().capacityDimensions().size()});
  bytes.add(2 * sizeof(PathFinderPressure), {d.tagDomains});
  auto payload = bytes.finish();
  if (!payload)
    return payload.takeError();
  ByteBound capture;
  // Clone copies logical vector sizes. This margin also covers growable
  // capacities, minimum map blocks, shared allocation headers and scalar
  // members of the nested owner records.
  capture.add(2, {*payload});
  return capture.finish();
}

} // namespace

llvm::Expected<SpatialCorrectionStorageBounds>
boundSpatialCorrectionStorage(const FrozenSpatialPnrProblem &problem,
                              const fabric::FabricArtifactView &fabric) {
  const auto d = dimensions(problem);
  auto observation = boundObservation(problem, fabric, d);
  if (!observation)
    return observation.takeError();
  auto snapshot = boundRoutedSnapshot(problem, d);
  if (!snapshot)
    return snapshot.takeError();
  auto capture = boundCandidateCapture(problem, d);
  if (!capture)
    return capture.takeError();
  auto steps = spatialCorrectionStepLimit(
      *problem.config().policy().search.correctionPolicy(), d.anchors);
  if (!steps)
    return steps.takeError();
  ByteBound trace;
  trace.add(2 * sizeof(SpatialCorrectionAction), {d.anchors ? *steps : 0});
  auto decisions = trace.finish();
  if (!decisions)
    return decisions.takeError();
  ByteBound worker;
  worker.add(sizeof(SpatialCorrectionRun));
  worker.add(2 * sizeof(SpatialCorrectionAnchor), {d.anchors});
  worker.add(2 * sizeof(SpatialMappingAction), {d.compute + d.memory});
  worker.add(*observation);
  worker.add(*decisions);
  // Two retained snapshots and one replacement. The capture, live
  // candidate and materialized handoff can coexist briefly during selection.
  worker.add(3, {*snapshot});
  worker.add(3, {*capture});
  auto total = worker.finish();
  if (!total)
    return total.takeError();
  return SpatialCorrectionStorageBounds{*observation, *decisions, *snapshot,
                                        *capture, *total};
}

} // namespace loom::pnr::detail
