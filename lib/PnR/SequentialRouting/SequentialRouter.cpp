#include "PnR/SpatialPathFinderRouter.h"

#include "../SpatialCandidateStateInternal.h"
#include "../SpatialTagAssignmentState.h"
#include "PnR/SpatialCandidateState.h"
#include "PnR/SpatialCandidateTopologyPreference.h"
#include "PnR/SpatialPathFinderRouterInternal.h"
#include "PnR/SpatialRouteConstraintModel.h"
#include "SequentialRoutingFacts.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

using namespace loom::pnr;

namespace {
llvm::Error invalid(llvm::StringRef message) {
  return llvm::make_error<EndpointRouteSearchFailure>(
      EndpointRouteSearchFailureKind::Invalid, message.str());
}
} // namespace

bool loom::pnr::usesSequentialSpatialRouting(
    const ResolvedPnrSearchPolicy &search) {
  const auto *options = search.spatialAnnealingOptions();
  return options &&
         std::holds_alternative<SpatialSequentialRouting>(options->routing);
}

llvm::Expected<bool> SpatialMoveTransaction::unchangedRoutingIsClosed() const {
  if (llvm::Error error = ensureCollecting())
    return error;
  // Committed routes already agree with their terminals. A move with pending
  // changes goes through the sweep and the usual staged validation.
  return !hasPreparedSemanticChange() &&
         state_->unroutedObligationCount() == 0 &&
         state_->routeCapacityOveruse() == 0 &&
         state_->tagResidentCapacityOveruse() == 0 &&
         state_->tagUnassignedCount() == 0 && state_->tagConflictCount() == 0 &&
         state_->selectedHandshakeViolation() == 0;
}

llvm::Error SpatialPathFinderRouterScratch::routeSequentialToClosureInMove(
    SpatialMoveTransaction &move, const SpatialCandidateState &candidate,
    SpatialRouteCostState &costs, std::uint64_t endpointExpansionLimit) {
  if (preparedProblem_ != &candidate.problem() || !costs.isBoundTo(candidate) ||
      endpointExpansionLimit == 0)
    return invalid(
        "sequential closure inputs do not share the prepared domain");
  auto closed = move.unchangedRoutingIsClosed();
  if (!closed)
    return closed.takeError();
  if (*closed)
    return llvm::Error::success();

  std::vector<SpatialSequentialRouteRequest> requests;
  const auto nets = candidate.problem().transfers().logicalNets();
  requests.reserve(nets.size());
  for (PnrIndex net = 0; net < nets.size(); ++net) {
    if (candidate.usesRegisterFifo(net) || !candidate.sourceReady(net))
      continue;
    for (PnrIndex sink = 0; sink < nets[net].sinkCount; ++sink)
      if (candidate.sinkReady(net, sink)) {
        requests.push_back(
            {net, SpatialSequentialWholeNet{}, std::nullopt, {}});
        break;
      }
  }
  auto swept = routeSequentialInMove(move, candidate, costs, requests,
                                     endpointExpansionLimit);
  return swept.takeError();
}

llvm::Expected<RouteCost> SpatialPathFinderRouterScratch::routeSequentialInMove(
    SpatialMoveTransaction &move, const SpatialCandidateState &candidate,
    SpatialRouteCostState &costs,
    llvm::ArrayRef<SpatialSequentialRouteRequest> requests,
    std::uint64_t endpointExpansionLimit) {
  const auto sweep = [&]() -> llvm::Expected<RouteCost> {
    if (preparedProblem_ != &candidate.problem() ||
        !costs.isBoundTo(candidate) || endpointExpansionLimit == 0)
      return invalid(
          "sequential sweep inputs do not share the prepared domain");
    if (requests.empty())
      return RouteCost{0};
    std::vector<SpatialSequentialRouteRequest> ordered(requests.begin(),
                                                       requests.end());
    llvm::sort(ordered, [](const auto &lhs, const auto &rhs) {
      return lhs.logicalNet < rhs.logicalNet;
    });
    std::vector<PnrIndex> logicalNets;
    logicalNets.reserve(ordered.size());
    for (const auto &request : ordered) {
      if (request.logicalNet >=
              candidate.problem().transfers().logicalNets().size() ||
          (!logicalNets.empty() && logicalNets.back() == request.logicalNet))
        return invalid(
            "sequential sweep requires distinct frozen logical nets");
      logicalNets.push_back(request.logicalNet);
    }
    if (llvm::Error error = move.stageSequentialRoutingValidation(logicalNets))
      return error;

    std::vector<std::vector<PnrIndex>> rebuildSinks(ordered.size());
    for (auto [index, request] : llvm::enumerate(ordered))
      if (llvm::Error error = netRouter_.releaseSequentialRoute(
              move, candidate, request.logicalNet, request.scope,
              rebuildSinks[index]))
        return error;
    const auto committedUsage =
        candidate.endpointRouteCapacity(logicalNets.front()).usage;
    std::vector<std::uint64_t> usage(committedUsage.begin(),
                                     committedUsage.end());
    for (PnrIndex logicalNet : move.touchedRouteLogicalNets())
      if (llvm::Error error = netRouter_.reconcileSequentialCapacity(
              candidate, logicalNet, usage))
        return error;

    if (llvm::Error error = netRouter_.beginConstraintSweep(logicalNets))
      return error;
    RouteCost total = 0;
    for (auto [index, request] : llvm::enumerate(ordered)) {
      if (executionControl_.stopRequested())
        return llvm::make_error<SpatialPathFinderClosureFailure>(
            SpatialPathFinderClosureFailure::Kind::Interrupted,
            "sequential routing stopped between logical nets");
      auto cost = netRouter_.routeSequentialReleased(
          move, candidate, costs, request.logicalNet, rebuildSinks[index],
          usage, endpointExpansionLimit, request.cut,
          request.omittedTraversals);
      if (!cost)
        return cost.takeError();
      if (llvm::Error error =
              netRouter_.finishConstraintNet(request.logicalNet))
        return error;
      auto sum = accumulateRouteCost(total, *cost);
      if (!sum)
        return sum.takeError();
      total = *sum;
    }
    return total;
  };
  auto result = sweep();
  if (!result) {
    move.rollback();
    return detail::classifySequentialRouteFailure(result.takeError());
  }
  return result;
}

std::optional<std::uint64_t> loom::pnr::spatialSequentialRoutingScratchBound(
    const FrozenSpatialPnrProblem &problem,
    const SpatialAnnealingRouting &routing,
    std::uint64_t endpointExpansionLimit, std::uint64_t attachmentSolveBytes,
    std::uint64_t incumbentSnapshotBytes) {
  if (std::holds_alternative<SpatialPathFinderRouting>(routing))
    return 0;
  const auto &routingGraph = problem.routing();
  const auto graph = endpointRoutingGraphView(routingGraph.topology());
  const auto search = EndpointRouteSearchScratch::sequentialSearchStorageBound(
      graph, routingGraph.traversals(),
      problem.activeRouting().activeTraversals(),
      routingGraph.routeClaims().size(), endpointExpansionLimit);
  if (!search)
    return std::nullopt;
  const auto endpointStorage = EndpointRouteSearchScratch::retainedStorageBound(
      graph, endpointExpansionLimit,
      problem.activeRouting().activeTraversals());
  if (!endpointStorage)
    return std::nullopt;
  std::optional<std::uint64_t> total = 0;
  const auto charge = [&](std::optional<std::uint64_t> count,
                          std::uint64_t width) {
    const auto bytes =
        count ? llvm::checkedMulUnsigned(*count, width) : std::nullopt;
    total = total && bytes ? llvm::checkedAddUnsigned(*total, *bytes)
                           : std::nullopt;
  };

  const auto &resources = problem.resources();
  const auto &transfers = problem.transfers();
  const auto &constraints = problem.routeConstraints();
  const auto &continuity = routingGraph.tagContinuity();
  const std::uint64_t endpoints = graph.endpointCount;
  const std::uint64_t nets = transfers.logicalNets().size();
  const std::uint64_t sinks = transfers.logicalNetSinkBindings().size();
  const std::uint64_t traversals = routingGraph.traversals().size();
  const std::uint64_t claims = routingGraph.routeClaims().size();
  const std::uint64_t capacities = resources.capacityDimensions().size();
  const std::uint64_t states = resources.resourceStates().size();
  const std::uint64_t domains = continuity.matchDomains().size();
  const std::uint64_t relations = constraints.relations().size();

  charge(endpointStorage->retained, 1);
  charge(1, sizeof(SpatialPathFinderRouterScratch));
  // Prepared net, capacity, cut, pruning, timing, and continuity indexes.
  // The row widths include vector growth in each retained router.
  charge(endpoints, 320);
  charge(graph.arcs.size(), 48);
  charge(nets, 256);
  charge(sinks, 128);
  charge(domains, 80);
  charge(traversals, 32);
  charge(claims, 48);
  charge(capacities, 48);
  charge(states, 16);
  charge(relations, 32);
  charge(routingGraph.traversalResourceStates().size(), 8);
  if (!total)
    return std::nullopt;
  // The seed router leaves before annealing, and incumbent snapshots leave
  // before closure and repair can prepare their routers. The annealing
  // router stays live across the tail.
  auto retainedRouters = llvm::checkedMulUnsigned(*total, UINT64_C(3));
  const auto retainedIncumbents =
      llvm::checkedAddUnsigned(*total, incumbentSnapshotBytes);
  const auto &policy = problem.config().policy().search;
  const bool exactRepair =
      policy.exactRepair.kind != ResolvedPnrExactRepairKind::Disabled;
  // Only exact repair negotiates in a Sequential worker. Its router and
  // learned cuts remain prepared between probes.
  if (exactRepair) {
    if (policy.routing.noProgressTrendWindow >
        std::vector<std::uint8_t>().max_size())
      return std::nullopt;
    total = retainedRouters;
    charge(policy.routing.noProgressTrendWindow, sizeof(std::uint8_t));
    // A failed assignment can learn one certificate. Region expansion
    // copies the learned set into the dispatch owner before rebuilding the
    // model. Include vector growth and the certificate being copied.
    if (nets != 0 && capacities != 0) {
      const auto calls = policy.exactRepair.maxSolverCalls;
      charge(calls, 6 * sizeof(SpatialFixedTerminalCutCertificate));
      charge(llvm::checkedMulUnsigned(calls, nets),
             3 * sizeof(SpatialFixedTerminalCutNet));
      charge(nets, 3 * sizeof(SpatialFixedTerminalCutNet));
    }
    retainedRouters = total;
  }
  if (!retainedRouters || !retainedIncumbents)
    return std::nullopt;
  total = std::max(*retainedRouters, *retainedIncumbents);

  // One sweep owns the requests, sink lists, and provisional capacity.
  charge(nets, 2 * (sizeof(SpatialSequentialRouteRequest) +
                    sizeof(std::vector<PnrIndex>) + 3 * sizeof(PnrIndex)));
  charge(sinks, 3 * sizeof(PnrIndex));
  charge(capacities, sizeof(std::uint64_t));
  // Canonical claim ranks and the temporary sorted requester keys.
  charge(claims, 256);
  // Boundary stream validation has one map entry per selected split owner,
  // with an initial bucket allocation and room for rehashing.
  const auto boundaryStreams = constraints.boundaryStreamTraversals().size();
  if (boundaryStreams != 0) {
    charge(1, 4096);
    charge(boundaryStreams, 256);
  }
  charge(1, sizeof(detail::SequentialRoutingValidation));
  const auto shared = total;
  total = 0;

  // Route-relation members share one word row per net and projection. The
  // row width is defined by the corresponding frozen operand domain.
  const auto chargeRows = [&](std::uint64_t rows, std::uint64_t operands) {
    if (rows == 0)
      return;
    charge(rows, 80);
    charge(llvm::checkedMulUnsigned(rows, llvm::divideCeil(operands, 64)),
           sizeof(std::uint64_t));
  };
  const auto [traversalRows, stateRows] = constraints.sequentialFactRowCounts();
  chargeRows(traversalRows, traversals);
  chargeRows(stateRows, states);
  charge(relations, sizeof(detail::SequentialRouteConstraintFacts::Relation));

  // A tree can occupy a tagged endpoint at most once. Only endpoints with a
  // match-domain owner can contribute domain incidence or occupancy, and only
  // a tagged source or a boundary that emits a tag can start a segment.
  const auto taggedEndpoints = llvm::count_if(
      continuity.endpointMatchDomainOrdinals(),
      [](PnrIndex domain) { return domain != getInvalidPnrIndex(); });
  const auto boundaryOrigins =
      llvm::count_if(continuity.points(), [](const auto &point) {
        return point.outputTagWidthBits != 0;
      });
  const bool taggedSource =
      llvm::any_of(routingGraph.routingEndpoints(), [](const auto &endpoint) {
        return endpoint.dataPath.kind == ::fabric::DataPathKind::BitsTag;
      });
  charge(llvm::checkedMulUnsigned(
             nets, static_cast<std::uint64_t>(boundaryOrigins) + taggedSource),
         64);
  charge(domains, sizeof(detail::SequentialTagFacts::Domain));
  const auto tagIncidence =
      llvm::checkedMulUnsigned(nets, std::uint64_t(taggedEndpoints));
  charge(tagIncidence, 2 * (sizeof(detail::SequentialTagFacts::TaggedVertex) +
                            sizeof(PnrIndex)));

  // Each selected switch crosspoint contributes at most one output to one
  // signature and one demand. Count only endpoints that can be entered by
  // a Temporal switch crosspoint with a frozen tag match-domain owner.
  std::uint64_t switchEndpoints = 0;
  for (PnrIndex endpoint = 0; endpoint < graph.endpointCount; ++endpoint) {
    const auto begin = graph.reverseAdjacencyOffsets[endpoint];
    const auto end = graph.reverseAdjacencyOffsets[endpoint + 1];
    if (llvm::any_of(
            graph.reverseArcOrdinals.slice(begin, end - begin),
            [&](PnrIndex arc) {
              const auto domain =
                  continuity
                      .endpointMatchDomainOrdinals()[graph.arcSources[arc]];
              return domain != getInvalidPnrIndex() &&
                     std::holds_alternative<
                         ::loom::fabric::FabricSwitchTraversalPayload>(
                         routingGraph.traversals()[graph.arcs[arc].traversal]
                             .reference.payload);
            }))
      ++switchEndpoints;
  }
  const auto switchIncidence = llvm::checkedMulUnsigned(nets, switchEndpoints);
  charge(switchIncidence, sizeof(detail::SpatialTemporalSwitchInputSignature) +
                              sizeof(::loom::fabric::FabricOrdinal) +
                              sizeof(PnrIndex));

  const auto &handshake = problem.handshake();
  const std::uint64_t handshakeNodes = handshake.projectionNodeCount();
  const std::uint64_t handshakeArcs = handshake.projectionArcs().size();
  if (handshakeArcs != 0) {
    charge(handshakeNodes,
           2 * sizeof(detail::SequentialRoutingFacts::CyclicComponent));
    charge(handshakeArcs, 2 * sizeof(PnrIndex));
  }
  const auto snapshot = total;
  if (handshakeArcs != 0)
    chargeRows(nets, traversals);
  const auto baseline = total;

  // Capture and compare one staged snapshot after the last endpoint query
  // has released its label and heap blocks. The baseline snapshot spans
  // both operations and retains the sole set of contributor bitmaps.
  total = snapshot;
  charge(tagIncidence, sizeof(detail::SequentialTagFacts::TaggedVertex) +
                           sizeof(PnrIndex) + 3 * sizeof(void *));
  charge(domains, sizeof(std::vector<const void *>));
  // Grouped demands, signature views, and Fabric's flat row/member storage.
  charge(
      switchIncidence,
      3 * (sizeof(::loom::fabric::FabricTemporalSwitchRouteSignatureView) +
           sizeof(
               ::loom::fabric::FabricTemporalSwitchCandidateRouteDemandView) +
           sizeof(void *)) +
          128);
  if (handshakeArcs != 0) {
    // SCC adjacency, visitation, worklists, and transient vector growth.
    charge(handshakeNodes, 160);
    charge(handshakeArcs, 6 * sizeof(PnrIndex));
    // Selected switch fragment ordinals come from the live closure. The
    // witness scans one component at a time; its Fabric contention scratch
    // can grow with the exact crosspoint fragments of that component.
    charge(handshake.switchTraversalFragments().size(), 512);
    charge(
        handshake.switchContentionRelations().size(),
        128 + 3 * sizeof(
                      ::loom::fabric::FabricSwitchHandshakeContentionRelation));
    charge(traversals, sizeof(std::uint8_t));
  }
  charge(1, 4096);
  const auto validation = total;

  // Independent candidate verification materializes one handshake graph
  // after the query and staged comparison have released their workspaces.
  // Include both adjacency directions, the frozen-to-compact maps, and
  // topological and cycle witness worklists, allowing for vector growth.
  total = 0;
  charge(handshakeNodes, 6 * sizeof(llvm::SmallVector<PnrIndex, 2>) +
                             12 * sizeof(PnrIndex) +
                             3 * sizeof(std::pair<PnrIndex, std::size_t>) + 3);
  charge(handshakeArcs,
         3 * sizeof(FrozenSpatialHandshakeArc) + 16 * sizeof(PnrIndex) + 3);
  const auto verification = total;
  // Topology preference runs before the endpoint query or staged comparison.
  const auto topology =
      detail::SpatialCandidateTopologyPreference::scratchBound(problem);

  const auto tags = detail::spatialTagVerificationScratchBound(problem);
  const auto tagUpdate = detail::spatialTagUpdateStorageBound(problem);
  const auto candidate =
      detail::spatialCandidateVerificationScratchBound(problem);
  const auto searchPeak =
      llvm::checkedAddUnsigned(search->labels, search->heap);
  if (!shared || !baseline || !validation || !verification || !topology ||
      !searchPeak || !tags || !tagUpdate || !candidate)
    return std::nullopt;
  const auto staged = llvm::checkedAddUnsigned(*validation, tagUpdate->journal);
  if (!staged)
    return std::nullopt;
  // Scoped validation can run while both the replacement tag inventory and
  // the previous inventory journaled for rollback are live.
  const auto sweepClose =
      llvm::checkedAddUnsigned(*staged, tagUpdate->liveInventory);
  // Snapshot replay stages capacity-checked routes in a second candidate.
  // Its temporary journal is released before the replayed candidate returns.
  const auto replay = llvm::checkedAddUnsigned(
      std::max({*staged, *tags, *verification, *candidate}),
      tagUpdate->liveIndex);
  // Regional PathFinder keeps the route aggregates across the tag and
  // handshake projections. Only summaries and selected fragments carry
  // over from tentative tag reconstruction to the handshake graph.
  const auto handshakePeak =
      llvm::checkedAddUnsigned(tagUpdate->tentativeSummaries, *verification);
  const auto tentative =
      handshakePeak
          ? llvm::checkedAddUnsigned(
                std::max(tagUpdate->tentativeProjection, *handshakePeak),
                *candidate)
          : std::nullopt;
  std::optional<std::uint64_t> trialPeak = 0;
  if (exactRepair && handshakeArcs != 0) {
    const auto capture = detail::routedBranchCaptureBound(
        problem, policy.exactRepair.maxRegionDecisions);
    // A winner stays live through the next search and its projections.
    // A replacement capture holds both branch arrays and an endpoint mark
    // per frozen endpoint, after the search has released its arenas.
    total = 0;
    charge(capture, 2);
    charge(endpoints, sizeof(PnrIndex));
    const auto replacement = total;
    if (!replacement || !tentative || !capture)
      return std::nullopt;
    trialPeak = llvm::checkedAddUnsigned(
        *capture, std::max(endpointStorage->timingQuery, *tentative));
    if (trialPeak)
      trialPeak = std::max(*trialPeak, *replacement);
  }
  auto persistent = llvm::checkedAddUnsigned(*shared, *baseline);
  if (persistent)
    persistent = llvm::checkedAddUnsigned(*persistent, tagUpdate->liveIndex);
  if (persistent)
    persistent =
        llvm::checkedAddUnsigned(*persistent, tagUpdate->liveInventory);
  if (!sweepClose || !replay || !tentative || !persistent || !trialPeak)
    return std::nullopt;
  // Both endpoint label arenas belong to the active query.
  // The retained compact owner can overlap with a replacement, whose
  // construction is covered by the tentative workspace.
  return llvm::checkedAddUnsigned(
      *persistent, std::max({*searchPeak, *sweepClose, *replay, *tentative,
                             *topology, attachmentSolveBytes,
                             endpointStorage->timingQuery, *trialPeak}));
}
