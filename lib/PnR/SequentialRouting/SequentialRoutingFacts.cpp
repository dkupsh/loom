#include "SequentialRoutingFacts.h"

#include "PnR/SpatialCandidateState.h"
#include "PnR/SpatialPathFinderRouterInternal.h"
#include "PnR/SpatialRouteConstraintModel.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Errc.h"
#include "llvm/Support/MathExtras.h"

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
                                SpatialRouteConstraintScratch &constraints,
                                llvm::ArrayRef<PnrIndex> sweptNets,
                                const SequentialRoutingFacts *baseline) {
  SequentialRoutingFacts result;
  if (llvm::Error error = tags.captureSequentialFacts(result.tags))
    return error;
  if (llvm::Error error = constraints.captureSequentialFacts(
          candidate, result.routeConstraints))
    return error;
  result.cyclicComponents = ::cyclicComponents(candidate.handshake());
  if (result.cyclicComponents.empty())
    return result;
  // The baseline sees the committed selection. Staged validation runs after
  // handshake close, when the same refcounts describe the staged routes.
  const auto &handshake = candidate.handshake();
  std::vector<PnrIndex> switchFragments;
  for (PnrIndex fragment : handshake.index().switchTraversalFragments())
    if (handshake.fragmentRefcount(fragment) != 0)
      switchFragments.push_back(fragment);
  for (const auto &relation : handshake.index().switchContentionRelations())
    if (handshake.fragmentRefcount(relation.fragment) != 0)
      switchFragments.push_back(relation.fragment);
  llvm::sort(switchFragments);
  switchFragments.erase(
      std::unique(switchFragments.begin(), switchFragments.end()),
      switchFragments.end());
  const auto traversalCount = candidate.problem().routing().traversals().size();
  const auto traversalWords = llvm::divideCeil(traversalCount, 64);
  for (auto &group : result.cyclicComponents)
    if (llvm::Error error = visitSelectedHandshakeCycleRouteTraversals(
            candidate, switchFragments, group.arcs, sweptNets,
            [&](PnrIndex net, PnrIndex traversal) {
              group.hasSelectedRoutes = true;
              const auto word = traversal / 64;
              const auto bit = UINT64_C(1) << (traversal % 64);
              if (baseline) {
                const auto &rows = baseline->cyclicRouteTraversals;
                const auto found = rows.find(net);
                group.introducesSelectedRoute |=
                    found == rows.end() || (found->second[word] & bit) == 0;
                return;
              }
              auto &bits = result.cyclicRouteTraversals
                               .try_emplace(net, traversalWords, 0)
                               .first->second;
              bits[word] |= bit;
            }))
      return error;
  return result;
}

bool SequentialTagFacts::Domain::conflict(const TaggedVertex &lhs,
                                          const TaggedVertex &rhs) {
  return lhs.vertex != rhs.vertex && lhs.tagGroup == rhs.tagGroup &&
         (!lhs.switchDemand || !compatibleSpatialTemporalSwitchDemands(
                                   *lhs.switchDemand, *rhs.switchDemand));
}

const SequentialTagFacts::TaggedVertex *
SequentialTagFacts::Domain::find(SpatialTagVertexRef vertex) const {
  const auto found = llvm::lower_bound(
      taggedVertices, vertex,
      [](const TaggedVertex &entry, auto key) { return entry.vertex < key; });
  return found != taggedVertices.end() && found->vertex == vertex ? &*found
                                                                  : nullptr;
}

bool SequentialRouteConstraintFacts::introducesViolation(
    const SequentialRouteConstraintFacts &staged,
    llvm::ArrayRef<PnrIndex> sweptNets) const {
  const auto row = [](const Rows &rows,
                      PnrIndex net) -> llvm::ArrayRef<std::uint64_t> {
    const auto found = rows.find(net);
    return found == rows.end() ? llvm::ArrayRef<std::uint64_t>()
                               : llvm::ArrayRef(found->second);
  };
  const auto word = [](llvm::ArrayRef<std::uint64_t> bits, std::size_t index) {
    return index < bits.size() ? bits[index] : UINT64_C(0);
  };
  const auto newDomainViolation = [&](const Rows &before, const Rows &after) {
    for (PnrIndex net : sweptNets)
      for (auto [index, bits] : llvm::enumerate(row(after, net)))
        if (bits & ~word(row(before, net), index))
          return true;
    return false;
  };
  if (newDomainViolation(traversals.domainViolations,
                         staged.traversals.domainViolations) ||
      newDomainViolation(resourceStates.domainViolations,
                         staged.resourceStates.domainViolations))
    return true;

  for (auto [before, after] : llvm::zip_equal(relations, staged.relations)) {
    const auto &oldRows = after.resourceStates ? resourceStates : traversals;
    const auto &newRows =
        after.resourceStates ? staged.resourceStates : staged.traversals;
    for (auto [index, leftNet] : llvm::enumerate(after.members))
      for (PnrIndex rightNet : after.members.drop_front(index + 1)) {
        if (!llvm::binary_search(sweptNets, leftNet) &&
            !llvm::binary_search(sweptNets, rightNet))
          continue;
        const auto left = row(newRows.operands, leftNet);
        const auto right = row(newRows.operands, rightNet);
        const auto oldLeft = before.members.empty()
                                 ? llvm::ArrayRef<std::uint64_t>()
                                 : row(oldRows.operands, leftNet);
        const auto oldRight = before.members.empty()
                                  ? llvm::ArrayRef<std::uint64_t>()
                                  : row(oldRows.operands, rightNet);
        for (auto [i, lhs] : llvm::enumerate(left)) {
          const auto rhs = right[i];
          const auto oldLhs = word(oldLeft, i);
          const auto oldRhs = word(oldRight, i);
          // Equal violations retain the direction of the asymmetric
          // difference, even when the same operand switches sides.
          const auto added = after.equal
                                 ? ((lhs & ~rhs) & ~(oldLhs & ~oldRhs)) |
                                       ((rhs & ~lhs) & ~(oldRhs & ~oldLhs))
                                 : (lhs & rhs) & ~(oldLhs & oldRhs);
          if (added != 0)
            return true;
        }
      }
  }
  return false;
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
  std::vector<const SequentialTagFacts::TaggedVertex *> tagged;
  for (auto [before, after] :
       llvm::zip_equal(tags.domains, staged.tags.domains)) {
    tagged.clear();
    for (const auto &entry : after.taggedVertices)
      tagged.push_back(&entry);
    llvm::sort(tagged, [](const auto *lhs, const auto *rhs) {
      return std::tie(lhs->tagGroup, lhs->vertex) <
             std::tie(rhs->tagGroup, rhs->vertex);
    });
    for (auto [index, lhs] : llvm::enumerate(tagged))
      for (const auto *rhs : llvm::ArrayRef(tagged).drop_front(index + 1)) {
        if (lhs->tagGroup != rhs->tagGroup)
          break;
        if ((!swept(lhs->vertex.logicalNet) &&
             !swept(rhs->vertex.logicalNet)) ||
            !SequentialTagFacts::Domain::conflict(*lhs, *rhs))
          continue;
        const auto *oldLhs = before.find(lhs->vertex);
        const auto *oldRhs = before.find(rhs->vertex);
        if (!oldLhs || !oldRhs ||
            !SequentialTagFacts::Domain::conflict(*oldLhs, *oldRhs))
          return nonClosure(
              "sequential routing introduced a Physical Tag conflict");
      }
  }
  if (routeConstraints.introducesViolation(staged.routeConstraints, sweptNets))
    return nonClosure(
        "sequential routing introduced a route relation violation");
  for (const auto &group : staged.cyclicComponents) {
    if (!group.hasSelectedRoutes)
      continue;
    for (PnrIndex arc : group.arcs)
      if (llvm::none_of(cyclicComponents, [&](const auto &before) {
            return llvm::binary_search(before.arcs, arc);
          }))
        return nonClosure(
            "sequential routing introduced a selected handshake cycle");
    if (group.introducesSelectedRoute)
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
