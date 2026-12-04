#include "SequentialRoutingFacts.h"

#include "PnR/SpatialCandidateState.h"
#include "PnR/SpatialPathFinderRouterInternal.h"
#include "PnR/SpatialRouteConstraintModel.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Errc.h"

#include <algorithm>

using namespace loom::pnr;
using namespace loom::pnr::detail;

namespace {
llvm::Error nonClosure(llvm::StringRef message) {
  return llvm::make_error<SpatialPathFinderClosureFailure>(
      SpatialPathFinderClosureFailure::Kind::NonClosure, message.str());
}

// Keep every cyclic component. A single witness can remain unchanged while
// the same move creates a second cycle elsewhere in the selected graph.
std::vector<SequentialRoutingFacts::CyclicComponent>
cyclicComponents(const HandshakeCandidateState &handshake) {
  if (handshake.acyclic())
    return {};
  const auto active = handshake.activeArcs();
  std::size_t nodeCount = 0;
  for (const auto &arc : active)
    nodeCount = std::max(
        nodeCount, std::size_t(std::max(arc.source, arc.destination)) + 1);
  std::vector<std::vector<PnrIndex>> successors(nodeCount),
      predecessors(nodeCount);
  for (const auto &arc : active) {
    successors[arc.source].push_back(arc.destination);
    predecessors[arc.destination].push_back(arc.source);
  }

  std::vector<std::uint8_t> visited(nodeCount);
  std::vector<PnrIndex> finishOrder;
  std::vector<std::pair<PnrIndex, std::size_t>> stack;
  for (PnrIndex root = 0; root < nodeCount; ++root) {
    if (visited[root])
      continue;
    visited[root] = 1;
    stack.emplace_back(root, 0);
    while (!stack.empty()) {
      auto &[node, edge] = stack.back();
      if (edge == successors[node].size()) {
        finishOrder.push_back(node);
        stack.pop_back();
        continue;
      }
      const PnrIndex next = successors[node][edge++];
      if (!visited[next]) {
        visited[next] = 1;
        stack.emplace_back(next, 0);
      }
    }
  }

  const PnrIndex invalid = getInvalidPnrIndex();
  std::vector<PnrIndex> component(nodeCount, invalid);
  std::vector<PnrIndex> worklist;
  std::vector<SequentialRoutingFacts::CyclicComponent> result;
  for (PnrIndex root : llvm::reverse(finishOrder)) {
    if (component[root] != invalid)
      continue;
    const PnrIndex ordinal = result.size();
    result.emplace_back();
    component[root] = ordinal;
    worklist.push_back(root);
    while (!worklist.empty()) {
      const PnrIndex node = worklist.back();
      worklist.pop_back();
      for (PnrIndex source : predecessors[node])
        if (component[source] == invalid) {
          component[source] = ordinal;
          worklist.push_back(source);
        }
    }
  }
  for (auto [arc, frozen] :
       llvm::zip_equal(active, handshake.activeFrozenArcOrdinals()))
    if (component[arc.source] == component[arc.destination])
      result[component[arc.source]].arcs.push_back(frozen);
  llvm::erase_if(result, [](const auto &group) { return group.arcs.empty(); });
  for (auto &group : result)
    llvm::sort(group.arcs);
  return result;
}
} // namespace

llvm::Error
loom::pnr::detail::classifySequentialRouteFailure(llvm::Error error) {
  return llvm::handleErrors(
      std::move(error),
      [](const ::loom::mapping::SplitBoundaryStreamConflict &failure) {
        return nonClosure(
            "sequential routing selected conflicting split boundary outputs");
      });
}

llvm::Expected<SequentialRoutingFacts>
SequentialRoutingFacts::capture(const SpatialCandidateState &candidate,
                                const SpatialTagAssignmentState &tags,
                                SpatialRouteConstraintScratch &constraints) {
  SequentialRoutingFacts result;
  if (llvm::Error error = tags.captureSequentialFacts(result.tags))
    return error;
  if (llvm::Error error = constraints.captureSequentialFacts(
          candidate, result.routeConstraints))
    return error;
  result.cyclicComponents = ::cyclicComponents(candidate.handshake());
  if (result.cyclicComponents.empty())
    return result;
  auto summary = tags.summarizeCurrentState(true);
  if (!summary)
    return summary.takeError();
  for (auto &group : result.cyclicComponents) {
    auto routes = selectedHandshakeCycleRouteTraversals(candidate, *summary,
                                                        group.arcs, {});
    if (!routes)
      return routes.takeError();
    for (const auto &route : *routes)
      group.routeTraversals.emplace_back(route.logicalNet, route.traversal);
  }
  return result;
}

llvm::Error SequentialRoutingFacts::rejectNewViolations(
    const SequentialRoutingFacts &staged,
    llvm::ArrayRef<PnrIndex> sweptNets) const {
  const auto swept = [&](PnrIndex net) {
    return llvm::binary_search(sweptNets, net);
  };
  for (auto [before, after] :
       llvm::zip_equal(tags.domains, staged.tags.domains)) {
    if (!llvm::any_of(before.logicalNets, swept) &&
        !llvm::any_of(after.logicalNets, swept))
      continue;
    const bool resident = after.residentOveruse > before.residentOveruse;
    const bool packed = after.packedRowOveruse > before.packedRowOveruse;
    if (resident && packed)
      return nonClosure("sequential routing increased tag-resident capacity "
                        "overuse and packed switch row overuse");
    if (resident)
      return nonClosure(
          "sequential routing increased tag-resident capacity overuse");
    if (packed)
      return nonClosure(
          "sequential routing increased packed switch row overuse");
  }
  for (const auto &vertex : staged.tags.unassigned)
    if (swept(vertex.logicalNet) && !tags.unassigned.count(vertex))
      return nonClosure(
          "sequential routing introduced an unassigned Physical Tag");
  for (const auto &conflict : staged.tags.conflicts)
    if ((swept(conflict.second.lhs.logicalNet) ||
         swept(conflict.second.rhs.logicalNet)) &&
        !tags.conflicts.count(conflict))
      return nonClosure(
          "sequential routing introduced a Physical Tag conflict");
  for (const auto &violation : staged.routeConstraints)
    if ((swept(std::get<2>(violation)) || swept(std::get<3>(violation))) &&
        !routeConstraints.count(violation))
      return nonClosure(
          "sequential routing introduced a route relation violation");
  for (const auto &group : staged.cyclicComponents) {
    const bool attributable =
        llvm::any_of(group.routeTraversals,
                     [&](const auto &route) { return swept(route.first); });
    if (!attributable)
      continue;
    for (PnrIndex arc : group.arcs)
      if (llvm::none_of(cyclicComponents, [&](const auto &before) {
            return llvm::binary_search(before.arcs, arc);
          }))
        return nonClosure(
            "sequential routing introduced a selected handshake cycle");
    for (const auto &route : group.routeTraversals)
      if (swept(route.first) &&
          llvm::none_of(cyclicComponents, [&](const auto &before) {
            return llvm::binary_search(before.routeTraversals, route);
          }))
        return nonClosure("sequential routing introduced a route on a selected "
                          "handshake cycle");
  }
  return llvm::Error::success();
}

llvm::Error SpatialMoveTransaction::captureSequentialRoutingBaseline() {
  if (llvm::Error error = ensureCollecting())
    return error;
  if (sequentialRouting_)
    return llvm::Error::success();
  if (!touchedRouteLogicalNets().empty() || !decisionChanges().empty() ||
      !physicalTagValueUpdates_.empty())
    return llvm::createStringError(
        llvm::errc::invalid_argument,
        "sequential routing baseline must precede candidate mutations");
  auto baseline = SequentialRoutingFacts::capture(
      *state_, state_->tagAssignments_, *scratch_->routeConstraintScratch_);
  if (!baseline)
    return baseline.takeError();
  sequentialRouting_ = std::make_unique<SequentialRoutingValidation>(
      SequentialRoutingValidation{std::move(*baseline), {}});
  return llvm::Error::success();
}

llvm::Error SpatialMoveTransaction::stageSequentialRoutingValidation(
    llvm::ArrayRef<PnrIndex> nets) {
  if (llvm::Error error = captureSequentialRoutingBaseline())
    return error;
  if (!sequentialRouting_->logicalNets.empty())
    return llvm::createStringError(
        llvm::errc::invalid_argument,
        "move already owns a sequential routing sweep");
  if (!llvm::is_sorted(nets) ||
      std::adjacent_find(nets.begin(), nets.end()) != nets.end() ||
      (!nets.empty() &&
       nets.back() >= state_->problem().transfers().logicalNets().size()))
    return llvm::createStringError(llvm::errc::invalid_argument,
                                   "sequential routing scope is not canonical");
  sequentialRouting_->logicalNets.assign(nets.begin(), nets.end());
  return llvm::Error::success();
}
