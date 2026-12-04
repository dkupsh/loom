#include "PnR/SpatialPathFinderRouter.h"

#include "PnR/SpatialCandidateState.h"
#include "PnR/SpatialPathFinderRouterInternal.h"
#include "PnR/SpatialRouteConstraintModel.h"
#include "SequentialRoutingFacts.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"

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

llvm::Error SpatialPathFinderRouterScratch::routeSequentialToClosureInMove(
    SpatialMoveTransaction &move, const SpatialCandidateState &candidate,
    SpatialRouteCostState &costs, std::uint64_t endpointExpansionLimit) {
  if (preparedProblem_ != &candidate.problem() || !costs.isBoundTo(candidate) ||
      endpointExpansionLimit == 0)
    return invalid(
        "sequential closure inputs do not share the prepared domain");
  auto projection = move.projectCurrentRoutes();
  if (!projection)
    return detail::classifyRoutedRelationFailure(projection.takeError());
  const RoutingRegionState region{
      projection->unroutedObligationCount, projection->routeCapacityOveruse,
      projection->tagResidentCapacityOveruse, projection->tagUnassignedCount,
      projection->tagConflictCount};
  if (routingClosureSatisfied(*projection, region, false, false))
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
    std::uint64_t endpointExpansionLimit) {
  if (std::holds_alternative<SpatialPathFinderRouting>(routing))
    return 0;
  const auto graph = endpointRoutingGraphView(problem.routing().topology());
  const auto search = EndpointRouteSearchScratch::sequentialSearchStorageBound(
      graph, problem.routing().traversals(),
      problem.activeRouting().activeTraversals(),
      problem.routing().routeClaims().size(), endpointExpansionLimit);
  if (!search)
    return std::nullopt;
  auto total = llvm::checkedAddUnsigned(search->labels, search->heap);
  const auto charge = [&](std::optional<std::uint64_t> count,
                          std::uint64_t width) {
    if (!total || !count) {
      total.reset();
      return;
    }
    const auto bytes = llvm::checkedMulUnsigned(*count, width);
    total = bytes ? llvm::checkedAddUnsigned(*total, *bytes) : std::nullopt;
  };
  const auto &resources = problem.resources();
  const auto &transfers = problem.transfers();
  const std::uint64_t endpoints = graph.endpointCount;
  const std::uint64_t nets = transfers.logicalNets().size();
  const std::uint64_t sinks = transfers.logicalNetSinkBindings().size();
  const std::uint64_t domains =
      problem.routing().tagContinuity().matchDomains().size();
  const std::uint64_t traversals = problem.routing().traversals().size();
  const std::uint64_t claims = problem.routing().routeClaims().size();
  const std::uint64_t capacities = resources.capacityDimensions().size();
  const auto relations = problem.routeConstraints().relations();

  // The seed-local router is destroyed before annealing and final closure.
  // Their prepared workspaces can coexist. Sequential timing labels and the
  // heap belong to the currently active query and are charged above.
  charge(EndpointRouteSearchScratch::retainedStorageBound(graph, 0), 3);
  // Bound the net/router indexed buffers even when restart zero never
  // prepares an executor. These cover the seed router's prepared storage as
  // well as the two longer-lived routers.
  charge(3, sizeof(SpatialPathFinderRouterScratch));
  constexpr std::uint64_t routerRowBytes = 3 * 32 * sizeof(std::uint64_t);
  for (const auto count : {endpoints, nets, sinks, domains, traversals, claims,
                           capacities, std::uint64_t{graph.arcs.size()},
                           std::uint64_t{resources.resourceStates().size()},
                           std::uint64_t{relations.size()}})
    charge(count, routerRowBytes);

  charge(nets, 2 * (sizeof(SpatialSequentialRouteRequest) +
                    sizeof(std::vector<PnrIndex>) + 3 * sizeof(PnrIndex)));
  charge(sinks, 2 * sizeof(PnrIndex));
  charge(capacities, sizeof(std::uint64_t));
  charge(claims, 16 * sizeof(PnrIndex) + 256);
  const auto &handshake = problem.handshake();
  charge(handshake.projectionNodeCount(), 16 * sizeof(PnrIndex) + 128);
  charge(handshake.projectionArcs().size(), 12 * sizeof(PnrIndex) + 128);
  const auto vertices = llvm::checkedMulUnsigned(nets, endpoints);
  charge(vertices, 128);
  charge(domains, 128);
  if (!vertices)
    return std::nullopt;
  charge(llvm::checkedMulUnsigned(
             static_cast<std::uint64_t>(handshake.projectionArcs().size()),
             *vertices),
         4 * sizeof(std::pair<PnrIndex, PnrIndex>));
  const auto incidence = llvm::checkedMulUnsigned(*vertices, domains);
  charge(incidence, 128);
  // At most one conflicting pair per pair of continuity vertices per domain.
  const auto tagPairs = incidence
                            ? llvm::checkedMulUnsigned(*incidence, *vertices)
                            : std::nullopt;
  charge(tagPairs, 2 * (sizeof(detail::SequentialTagFacts::Conflict) +
                        8 * sizeof(void *)));
  const std::uint64_t operands =
      std::max(traversals, std::uint64_t{resources.resourceStates().size()});
  charge(llvm::checkedMulUnsigned(nets, operands), 128);
  for (const auto &relation : relations) {
    const auto pairs =
        llvm::checkedMulUnsigned(std::uint64_t{relation.memberCount},
                                 std::uint64_t{relation.memberCount});
    charge(pairs ? llvm::checkedMulUnsigned(*pairs, operands) : std::nullopt,
           2 * (sizeof(detail::SequentialRouteConstraintFact) +
                8 * sizeof(void *)));
  }
  return total;
}
