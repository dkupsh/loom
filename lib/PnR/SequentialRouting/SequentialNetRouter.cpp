#include "PnR/SpatialPathFinderRouter.h"

#include "PnR/SpatialCandidateState.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <limits>

using namespace loom::pnr;

namespace {
llvm::Error invalid(llvm::StringRef message) {
  return llvm::make_error<EndpointRouteSearchFailure>(
      EndpointRouteSearchFailureKind::Invalid, message.str());
}
} // namespace

llvm::Error SpatialNetRouterScratch::releaseSequentialRoute(
    SpatialMoveTransaction &move, const SpatialCandidateState &candidate,
    PnrIndex logicalNet, const SpatialSequentialRouteScope &scope,
    std::vector<PnrIndex> &sinks) {
  if (preparedProblem_ != &candidate.problem() ||
      logicalNet >= candidate.problem().transfers().logicalNets().size())
    return invalid("sequential release is outside the prepared net domain");
  if (!candidate.sourceReady(logicalNet) ||
      candidate.usesRegisterFifo(logicalNet))
    return invalid("sequential release requires an external route source");
  const auto &net = candidate.problem().transfers().logicalNets()[logicalNet];
  const RouteTreeState &tree = candidate.routeTree(logicalNet);
  sinks.clear();

  if (std::holds_alternative<SpatialSequentialWholeNet>(scope)) {
    for (PnrIndex sink = 0; sink < net.sinkCount; ++sink)
      if (candidate.sinkReady(logicalNet, sink))
        sinks.push_back(sink);
    if (sinks.empty())
      return invalid("sequential release found no ready sink");
    return move.ripUpWholeRoute(logicalNet);
  }
  if (!tree.isRouted())
    return invalid("partial sequential release requires a routed tree");
  if (const auto *selected = std::get_if<SpatialSequentialSingleSink>(&scope)) {
    const PnrIndex sink = selected->sinkObligation;
    if (sink >= net.sinkCount || !candidate.sinkReady(logicalNet, sink) ||
        !tree.sinkEndpoint(sink))
      return invalid("sequential release sink is not ready and routed");
    sinks.push_back(sink);
    return move.ripUpRouteSink(logicalNet, sink);
  }

  const PnrIndex root =
      std::get<SpatialSequentialRootedSubtree>(scope).rootEndpoint;
  if (llvm::Error error = markSubtree(tree, root))
    return error;
  for (PnrIndex sink = 0; sink < net.sinkCount; ++sink)
    if (const auto endpoint = tree.sinkEndpoint(sink);
        endpoint && endpointMarks_[*endpoint] == endpointMarkEpoch_)
      sinks.push_back(sink);
  if (sinks.empty())
    return invalid("sequential release subtree contains no sink");
  return move.ripUpRouteSubtree(logicalNet, root);
}

llvm::Error SpatialNetRouterScratch::reconcileSequentialCapacity(
    const SpatialCandidateState &candidate, PnrIndex logicalNet,
    llvm::MutableArrayRef<std::uint64_t> usage) {
  if (llvm::Error error = collectCurrentClaims(candidate.routeTree(logicalNet)))
    return error;
  if (const auto local = candidate.registerFifoTransfer(logicalNet);
      local != getInvalidPnrIndex()) {
    const auto &routing = candidate.problem().routing();
    const auto &option = candidate.problem().localTransfers().options()[local];
    for (PnrIndex traversal : {option.writeTraversal, option.readTraversal}) {
      const auto &selected = routing.traversals()[traversal];
      for (PnrIndex claim : routing.traversalClaimKeys().slice(
               selected.routeClaimOffset, selected.routeClaimCount))
        prospectiveClaimBits_[claim / 64] |= std::uint64_t{1} << (claim % 64);
    }
  }
  const auto original = candidate.logicalNetRouteClaimBits(logicalNet);
  const auto claims = candidate.problem().routing().routeClaims();
  for (auto [claim, demand] : llvm::enumerate(claims)) {
    const auto bit = std::uint64_t{1} << (claim % 64);
    const bool before = (original[claim / 64] & bit) != 0;
    const bool after = (prospectiveClaimBits_[claim / 64] & bit) != 0;
    if (before == after)
      continue;
    auto &used = usage[demand.capacityDimension];
    if (before) {
      if (demand.amount > used)
        return invalid("sequential capacity release underflows u64");
      used -= demand.amount;
    } else {
      if (demand.amount > std::numeric_limits<std::uint64_t>::max() - used)
        return invalid("sequential capacity reservation overflows u64");
      used += demand.amount;
    }
  }
  return llvm::Error::success();
}

llvm::Expected<RouteCost> SpatialNetRouterScratch::routeSequentialReleased(
    SpatialMoveTransaction &move, const SpatialCandidateState &candidate,
    SpatialRouteCostState &costs, PnrIndex logicalNet,
    llvm::ArrayRef<PnrIndex> sinks, llvm::MutableArrayRef<std::uint64_t> usage,
    std::uint64_t endpointExpansionLimit,
    std::optional<SpatialTraversalRouteCut> cut,
    llvm::ArrayRef<PnrIndex> omittedTraversals) {
  if (preparedProblem_ != &candidate.problem() ||
      logicalNet >= candidate.problem().transfers().logicalNets().size() ||
      !costs.isBoundTo(candidate) ||
      usage.size() !=
          candidate.problem().resources().capacityDimensions().size())
    return invalid("sequential route inputs do not share the prepared domain");
  const auto &net = candidate.problem().transfers().logicalNets()[logicalNet];
  std::fill(unresolvedSinks_.begin(), unresolvedSinks_.begin() + net.sinkCount,
            0);
  for (PnrIndex sink : sinks) {
    if (sink >= net.sinkCount || unresolvedSinks_[sink] ||
        !candidate.sinkReady(logicalNet, sink) ||
        candidate.routeTree(logicalNet).sinkEndpoint(sink))
      return invalid(
          "sequential route sink must be ready, unique, and released");
    unresolvedSinks_[sink] = 1;
  }
  if (candidate.routeTree(logicalNet).isUnrouted())
    if (llvm::Error error = move.bindRouteSource(
            logicalNet, candidate.logicalNetSourceEndpoint(logicalNet)))
      return error;
  auto cost =
      routeSelectedSinks(move, candidate, costs, logicalNet,
                         endpointExpansionLimit, cut, omittedTraversals, usage);
  if (!cost || !cut)
    return cost;
  auto retainedCut = internalRouteCutHolds(candidate, *cut);
  if (!retainedCut)
    return retainedCut.takeError();
  if (*retainedCut)
    return llvm::make_error<SpatialPathFinderClosureFailure>(
        SpatialPathFinderClosureFailure::Kind::NonClosure,
        "a retained route branch still selects the forbidden traversal");
  return cost;
}
