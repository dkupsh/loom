#include "SpatialCorrectionStorage.h"

#include "SpatialPnrRestart.h"

#include "Observation/CorrectionObservationInternal.h"
#include "PnR/SpatialPnrStages.h"
#include "SpatialBindingRelationModel.h"
#include "SpatialMemoryConstraintModel.h"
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
                    p.transfers().logicalNets().size(),
                    p.transfers().logicalNetSinks().size(),
                    routing.routingEndpoints().size(),
                    routing.traversals().size(),
                    0,
                    routing.tagContinuity().matchDomains().size(),
                    0};
  // One continuity segment can start at each tagged tree node.
  for (const auto &endpoint : routing.routingEndpoints()) {
    const std::uint64_t width = endpoint.dataPath.tagWidthBits;
    result.tagsPerTree += width != 0;
    result.tagWords = std::max(result.tagWords, (width + 63) / 64);
  }
  return result;
}

template <typename Column>
constexpr std::size_t columnWidth() {
  return sizeof(typename Column::value_type);
}

llvm::Expected<std::uint64_t>
boundSharedObservation(const FrozenCorrectionObservation &layout) {
  ByteBound bytes;
  bytes.add(sizeof(FrozenCorrectionObservation) + 2 * sizeof(void *));
  const auto addColumn = [&](const auto &column) {
    using Column = std::decay_t<decltype(column)>;
    bytes.add(columnWidth<Column>(), {column.capacity()});
  };
  std::apply([&](const auto &...cols) { (addColumn(cols), ...); },
             layout.base.nodes.columns());
  const auto &arcs = layout.base.arcs;
  addColumn(arcs.source);
  addColumn(arcs.target);
  addColumn(arcs.kind);
  addColumn(arcs.attribute);
  addColumn(layout.base.classSupport);
  const auto &exclusions = layout.base.domainExclusions;
  addColumn(exclusions.anchor);
  addColumn(exclusions.occurrence);
  addColumn(exclusions.context);
  addColumn(layout.parentPe);
  addColumn(layout.computePlacementNodes);
  addColumn(layout.memoryPlacementNodes);
  return bytes.finish();
}

llvm::Expected<std::uint64_t>
boundObservation(const FrozenSpatialPnrProblem &problem, const Dimensions &d) {
  const auto &layout = problem.correctionObservation();
  const auto &base = layout.base;
  const auto nodes = base.nodes.kind.size();
  const auto arcs = layout.maximumArcs;
  const auto exclusions = base.domainExclusions.anchor.size();
  const auto domain = layout.maximumDomain;

  ByteBound bytes;
  bytes.add(sizeof(CorrectionObservation) + sizeof(CorrectionCandidateSet));
  // The worker copies static columns exactly.
  std::apply(
      [&](const auto &...cols) {
        (bytes.add(columnWidth<std::decay_t<decltype(cols)>>(), {nodes}), ...);
      },
      base.nodes.columns());
  constexpr auto arcWidth = 2 * sizeof(CorrectionNodeIndex) +
                            sizeof(std::int8_t) + sizeof(std::int16_t);
  // A growing vector may have its old and doubled allocations live during
  // append.
  bytes.add(3 * arcWidth, {arcs});
  bytes.add(sizeof(base.global));
  bytes.add(sizeof(std::uint8_t), {base.classSupport.size()});
  bytes.add(2 * sizeof(CorrectionNodeIndex) + sizeof(CorrectionContextOrdinal),
            {exclusions});

  // Candidate columns are reserved once at the anchor's exact domain size.
  constexpr auto candidateWidth =
      sizeof(CorrectionNodeIndex) + sizeof(CorrectionContextOrdinal) +
      columnWidth<decltype(CorrectionCandidateSet::features)>() +
      sizeof(std::int8_t) + sizeof(bool);
  bytes.add(candidateWidth, {domain});

  // Both adjacency lists own one vector per node and at most one node
  // index per directed arc in each list. Bound transient allocation growth
  // separately from the exact-sized parent and binding columns.
  using Index = CorrectionNodeIndex;
  using Context = CorrectionContextOrdinal;
  bytes.add(2 * sizeof(std::vector<Index>) +
                sizeof(Index) + sizeof(std::pair<Index, Context>),
            {nodes});
  bytes.add(6 * sizeof(Index), {arcs});
  bytes.add(3 * sizeof(std::pair<Index, Context>), {d.compute});
  // Each endpoint list contains at most one item per sink incidence before
  // deduplication. Distances, BFS queue and the reachable list are per node.
  bytes.add(6 * sizeof(Index), {d.sinks});
  bytes.add(7 * sizeof(Index), {nodes});
  bytes.add(3 * sizeof(Index), {arcs}); // adjoining links of the scored site
  bytes.add(3 * sizeof(PnrIndex), {std::max(d.endpoints, UINT64_C(2))});

  // The raw measure view uses the same exact operand-arrival projection as
  // the objective executor, with a separate short-lived scratch instance.
  const auto &arrival = problem.recurrenceTiming().operandArrivalGraph();
  bytes.add(sizeof(OperandArrivalScratch));
  bytes.add(sizeof(std::uint64_t), {arrival.vertexCount});
  bytes.add(sizeof(OperandArrivalScratch::Incoming), {arrival.maximumInputs});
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

enum class RouteStorage { Snapshot, FullPaths };

// The correction admission envelope predates compact branch attachments.
struct LegacyCorrectionSinkPath final {
  PnrIndex logicalNet;
  PnrIndex sink;
  PnrIndex endpoint;
  std::size_t pathOffset;
  std::size_t pathLength;
};

llvm::Expected<std::uint64_t>
boundRouteStorage(const FrozenSpatialPnrProblem &p, const Dimensions &d,
                  RouteStorage layout) {
  ByteBound payload;
  addSelections(payload, p, d);
  payload.add(sizeof(PnrIndex), {d.nets});
  if (layout == RouteStorage::Snapshot) {
    payload.add(sizeof(SpatialCandidateSnapshot::SinkPath), {d.sinks});
    // There is at most one incoming arc for each non-root endpoint in a
    // tree with a sink. Capture reserves this column once from the live trees.
    const auto trees = std::min(d.nets, d.sinks);
    payload.add(sizeof(PnrIndex),
                {trees, d.endpoints == 0 ? 0 : d.endpoints - 1});
    // One temporary endpoint mark per frozen endpoint during capture.
    payload.add(sizeof(PnrIndex), {d.endpoints});
  } else {
    payload.add(sizeof(LegacyCorrectionSinkPath), {d.sinks});
    payload.add(sizeof(PnrIndex), {d.sinks, d.endpoints});
  }
  payload.add(sizeof(std::size_t), {d.nets + 1});
  payload.add(sizeof(std::optional<llvm::APInt>), {d.nets, d.tagsPerTree});
  payload.add(sizeof(std::uint64_t), {d.nets, d.tagsPerTree, d.tagWords});
  auto bytes = payload.finish();
  if (!bytes)
    return bytes.takeError();
  ByteBound snapshot;
  snapshot.add(sizeof(SpatialCandidateSnapshot));
  if (layout == RouteStorage::Snapshot)
    snapshot.add(2 * sizeof(void *));
  // Compact capture reserves its columns once. The full-path bound includes
  // the original vector growth used for correction admission and route undo.
  snapshot.add(layout == RouteStorage::Snapshot ? 1 : 2, {*bytes});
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
                sizeof(SpatialTagDomainConflicts) + sizeof(PnrIndex),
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
    // Bound the packed domain conflicts, global pairs and both CSR indexes
    // by the full candidate pair inventory.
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

llvm::Expected<std::uint64_t>
boundRoutedSnapshot(const FrozenSpatialPnrProblem &problem) {
  return boundRouteStorage(problem, dimensions(problem),
                           RouteStorage::Snapshot);
}

llvm::Expected<SpatialCorrectionStorageBounds>
boundSpatialCorrectionStorage(const FrozenSpatialPnrProblem &problem) {
  const auto d = dimensions(problem);
  const auto &layout = problem.correctionObservation();
  const auto anchors = layout.anchors;
  auto sharedObservation = boundSharedObservation(layout);
  if (!sharedObservation)
    return sharedObservation.takeError();
  auto observation = boundObservation(problem, d);
  if (!observation)
    return observation.takeError();
  auto snapshot = boundRouteStorage(problem, d, RouteStorage::Snapshot);
  if (!snapshot)
    return snapshot.takeError();
  // Preserve the correction worker grant associated with the full-path
  // reservation while covering the compact snapshots it now retains.
  auto snapshotReservation =
      boundRouteStorage(problem, d, RouteStorage::FullPaths);
  if (!snapshotReservation)
    return snapshotReservation.takeError();
  auto capture = boundCandidateCapture(problem, d);
  if (!capture)
    return capture.takeError();
  auto steps = spatialCorrectionStepLimit(
      *problem.config().policy().search.correctionPolicy(), anchors);
  if (!steps)
    return steps.takeError();
  ByteBound trace;
  trace.add(2 * sizeof(SpatialCorrectionAction), {anchors ? *steps : 0});
  auto decisions = trace.finish();
  if (!decisions)
    return decisions.takeError();
  ByteBound worker;
  worker.add(sizeof(SpatialCorrectionRun));
  worker.add(2 * sizeof(SpatialCorrectionAnchor), {anchors});
  worker.add(2 * sizeof(SpatialMappingAction), {d.compute + d.memory});
  worker.add(*observation);
  worker.add(*decisions);
  // Two retained snapshots and one replacement. The capture, live
  // candidate and materialized handoff can coexist briefly during selection.
  worker.add(3, {std::max(*snapshot, *snapshotReservation)});
  worker.add(3, {*capture});
  auto total = worker.finish();
  if (!total)
    return total.takeError();
  return SpatialCorrectionStorageBounds{*sharedObservation,
                                        *observation,
                                        *decisions,
                                        *capture,
                                        *total,
                                        {layout.base.nodes.kind.size(),
                                         layout.maximumArcs, anchors,
                                         layout.maximumDomain}};
}

llvm::Expected<std::uint64_t>
boundSpatialCorrectionTraceStorage(const FrozenSpatialPnrProblem &problem) {
  const auto &search = problem.config().policy().search;
  const auto anchors = problem.correctionObservation().anchors;
  auto steps = spatialCorrectionStepLimit(*search.correctionPolicy(), anchors);
  if (!steps)
    return steps.takeError();

  ByteBound trace;
  const auto restarts = search.initializer.seedAttemptCount;
  // Fixed descriptor/root framing and encode/store buffers.
  trace.add(4096);
  trace.add(2 * sizeof(SpatialCorrectionTraceSlot), {restarts});
  trace.add(
      2 * sizeof(std::pair<std::uint64_t, SpatialCorrectionRestartTransitions>),
      {restarts});
  // One candidate reference and slot header per restart, including its
  // representation in the encoded trace and the store's framing.
  trace.add(512, {restarts});
  trace.add(sizeof(SpatialCorrectionTraceDecision),
            {restarts, anchors ? *steps : 0});
  // The writer grows geometrically. An internal failure instead renders
  // the decisions into a diagnostic.
  trace.add(std::max<std::uint64_t>(
                3 * maximumSpatialCorrectionTraceDecisionWireBytes(), 512),
            {restarts, anchors ? *steps : 0});
  return trace.finish();
}

llvm::Expected<std::uint64_t> boundSpatialCorrectionBuiltinScratch(
    const FrozenSpatialPnrProblem &problem,
    const SpatialCorrectionStorageBounds &correction) {
  const auto d = dimensions(problem);
  const auto &search = problem.config().policy().search;
  const auto &routing = problem.routing();
  const auto &relations = problem.bindingRelations().relations();
  const auto choices = relations.decisionChoiceOffsets();
  const auto &memory = problem.memory();
  const auto endpointSearch = EndpointRouteSearchScratch::retainedStorageBound(
      endpointRoutingGraphView(routing.topology()),
      d.sinks == 0 ? 0 : search.routing.endpointExpansionLimit);
  if (!endpointSearch)
    return llvm::createStringError(std::errc::value_too_large,
                                   "endpoint search storage bound overflows");

  ByteBound executor;
  executor.add(*endpointSearch);
  // Per-owner marks, staging arrays, and journals in the candidate
  // transaction, route-cost projection and PathFinder workspace.
  constexpr auto indexedRowBytes = 32 * sizeof(std::uint64_t);
  for (const auto count :
       {d.nets, d.sinks, d.endpoints, d.traversals, d.tagDomains,
        std::uint64_t(routing.routingArcs().size()),
        std::uint64_t(routing.routeClaims().size()),
        std::uint64_t(problem.resources().capacityDimensions().size()),
        std::uint64_t(problem.bindingRelations().decisionCount()),
        std::uint64_t(problem.constraints().resolvedNoGoodLiterals().size())})
    executor.add(indexedRowBytes, {count});
  executor.add(sizeof(RouteTreeTransactionScratch), {d.nets});
  // Minimum per-net tables and copies of route, tag, progress and handshake
  // data in transaction rollback, route-cost staging, and cold verification.
  executor.add(4, {correction.candidateCaptureBytes});
  // A negotiation probe can retain undo records from successive route-tree
  // replacements before the candidate transaction closes. The undo storage
  // is independent of the compact incumbent representation.
  auto routeUndo = boundRouteStorage(problem, d, RouteStorage::FullPaths);
  if (!routeUndo)
    return routeUndo.takeError();
  executor.add(8, {*routeUndo, search.routing.negotiationIterationLimit});
  executor.add(indexedRowBytes, {search.routing.noProgressTrendWindow});
  // Relation projection supports index each member's complete choice set.
  executor.add(indexedRowBytes, {choices.back()});
  for (const auto &relation : relations.relations()) {
    executor.add(indexedRowBytes, {relation.valueCapacityCount});
    for (const auto &member : relations.members(relation))
      executor.add(indexedRowBytes,
                   {choices[member.decision + 1] - choices[member.decision]});
  }
  auto actionExecutor = executor.finish();
  if (!actionExecutor)
    return actionExecutor.takeError();

  ByteBound worker;
  worker.add(sizeof(SpatialRestartTailScratch));
  // Closure and correction have distinct executors. The handoff restorer
  // can coexist with correction, but ends before the tail begins.
  const auto &repair = search.exactRepair;
  const bool exactRepair = repair.kind != ResolvedPnrExactRepairKind::Disabled;
  worker.add(exactRepair ? 3 : 2, {*actionExecutor});
  if (exactRepair) {
    worker.add(indexedRowBytes, {d.compute + d.memory});
    worker.add(indexedRowBytes, {choices.back()});
    worker.add(2 * sizeof(SpatialFixedTerminalCutCertificate),
               {repair.maxSolverCalls});
    worker.add(2 * sizeof(SpatialFixedTerminalCutNet),
               {repair.maxSolverCalls, d.nets});
  }

  // Local-transfer adoption retains its Action domain and option list while
  // running closure's executor. Transport choices include source-to-sink and
  // subtree Alternatives over the full frozen endpoint domain.
  constexpr auto actionRowBytes =
      4 * (sizeof(SpatialMappingAction) + sizeof(SpatialActionChoiceRange));
  worker.add(actionRowBytes, {d.nets, d.endpoints});
  worker.add(actionRowBytes, {d.sinks});
  worker.add(actionRowBytes, {choices.back()});
  worker.add(actionRowBytes, {problem.localTransfers().options().size()});
  worker.add(actionRowBytes,
             {problem.handshake().memoryOperationPlans().size()});
  worker.add(actionRowBytes,
             {memory.rootedUses().size(), memory.dispatchOptions().size()});
  worker.add(actionRowBytes,
             {memory.exposures().size(), memory.exposureOptions().size()});
  for (PnrIndex binding = 0; binding < memory.logicalBindings().size();
       ++binding) {
    auto count =
        problem.memoryConstraints().logicalBindingChoiceCapacity(binding);
    if (!count)
      return count.takeError();
    worker.add(actionRowBytes, {*count});
  }
  return worker.finish();
}

} // namespace loom::pnr::detail
