#include "PnR/SpatialActionExecutor.h"
#include "PnR/SpatialCandidateState.h"

#include "SpatialActionExecutorInternal.h"
#include "SpatialCandidateStateInternal.h"

using namespace loom::pnr;
using detail::candidateError;

llvm::Expected<SpatialFullyRoutedSnapshot>
SpatialCandidateState::snapshotFullyRouted() const {
  if (activeTransaction_)
    return candidateError("cannot snapshot an active candidate transaction");
  if (!isComplete() || unroutedObligationCount_ != 0)
    return candidateError("cannot snapshot an incompletely routed candidate");

  SpatialFullyRoutedSnapshot snapshot;
  snapshot.problem = problem_;
  snapshot.computeBindings = computeBindings_;
  snapshot.memoryBindings = memoryBindings_;
  snapshot.portAttachments = portAttachments_;
  snapshot.graphBoundaryAttachments = graphBoundaryAttachments_;
  snapshot.memoryOperationPlans = memoryOperationPlans_;
  snapshot.logicalMemoryBindings = logicalMemoryBindings_;
  snapshot.memoryUseDispatches = memoryUseDispatches_;
  snapshot.memoryExposureSelections = memoryExposureSelections_;
  snapshot.registerFifoTransfers = registerFifoTransfers_;

  const FrozenSpatialRoutingGraph &routing = problem_->routing();
  const auto arcs = routing.routingArcs();
  snapshot.routeSources.assign(routeTrees_.size(), getInvalidPnrIndex());
  snapshot.routeTagValueOffsets.reserve(routeTrees_.size() + 1);
  snapshot.routeTagValueOffsets.push_back(0);
  std::vector<PnrIndex> reversePath;
  for (PnrIndex logicalNet = 0; logicalNet != routeTrees_.size();
       ++logicalNet) {
    if (usesRegisterFifo(logicalNet)) {
      snapshot.routeTagValueOffsets.push_back(snapshot.routeTagValues.size());
      continue;
    }
    const RouteTreeState &sourceTree = routeTree(logicalNet);
    const auto source = sourceTree.sourceEndpoint();
    if (!source)
      return candidateError("fully routed snapshot lacks a route source");
    snapshot.routeSources[logicalNet] = *source;

    const PnrIndex sinkCount =
        problem_->transfers().logicalNets()[logicalNet].sinkCount;
    for (PnrIndex sink = 0; sink != sinkCount; ++sink) {
      const auto endpoint = sourceTree.sinkEndpoint(sink);
      if (!endpoint)
        return candidateError("fully routed snapshot lacks a route sink");

      auto slot = sourceTree.findNode(*endpoint);
      if (!slot)
        return candidateError(
            "fully routed snapshot sink is absent from its RouteTree");
      reversePath.clear();
      for (std::size_t depth = 0;; ++depth) {
        if (depth > sourceTree.nodeStorage().size())
          return candidateError("snapshot RouteTree contains a cycle");
        const RouteTreeNode &node = sourceTree.node(*slot);
        if (node.parentArc == getInvalidPnrIndex())
          break;
        if (node.parentArc >= arcs.size())
          return candidateError("snapshot RouteTree arc is out of range");
        reversePath.push_back(node.parentArc);
        slot = sourceTree.parentNodeSlot(*slot);
        if (!slot)
          return candidateError("snapshot RouteTree parent is absent");
      }
      snapshot.sinkPaths.push_back({logicalNet, sink, *endpoint,
                                    snapshot.arcPaths.size(),
                                    reversePath.size()});
      snapshot.arcPaths.insert(snapshot.arcPaths.end(), reversePath.rbegin(),
                               reversePath.rend());
    }
    const auto values = tagValues(logicalNet);
    snapshot.routeTagValues.insert(snapshot.routeTagValues.end(),
                                   values.begin(), values.end());
    snapshot.routeTagValueOffsets.push_back(snapshot.routeTagValues.size());
  }
  return snapshot;
}

llvm::Expected<SpatialCandidateStateHandle>
SpatialCandidateState::materializeFullyRouted(
    const SpatialFullyRoutedSnapshot &snapshot) {
  if (!snapshot.problem)
    return candidateError("fully routed snapshot has no problem owner");
  if (snapshot.routeTagValueOffsets.size() !=
          snapshot.problem->transfers().logicalNets().size() + 1 ||
      snapshot.routeTagValueOffsets.empty() ||
      snapshot.routeTagValueOffsets.front() != 0 ||
      snapshot.routeTagValueOffsets.back() != snapshot.routeTagValues.size())
    return candidateError("fully routed snapshot tag CSR is malformed");
  const SpatialCandidateInitialization initialization{
      snapshot.computeBindings,       snapshot.memoryBindings,
      snapshot.portAttachments,       snapshot.graphBoundaryAttachments,
      snapshot.memoryOperationPlans,  snapshot.logicalMemoryBindings,
      snapshot.memoryUseDispatches,   snapshot.memoryExposureSelections,
      snapshot.registerFifoTransfers,
  };
  auto cloned = create(snapshot.problem, initialization);
  if (!cloned)
    return cloned.takeError();

  SpatialCandidateScratch scratch;
  if (llvm::Error error = scratch.prepare(*snapshot.problem))
    return std::move(error);
  auto move = (*cloned)->beginMove(scratch);
  if (!move)
    return move.takeError();

  const auto arcs = snapshot.problem->routing().routingArcs();
  std::size_t nextSinkPath = 0;
  for (PnrIndex logicalNet = 0; logicalNet != snapshot.routeSources.size();
       ++logicalNet) {
    const PnrIndex source = snapshot.routeSources[logicalNet];
    if (source == getInvalidPnrIndex())
      continue;
    if (llvm::Error error = move->bindRouteSource(logicalNet, source))
      return std::move(error);

    for (; nextSinkPath != snapshot.sinkPaths.size() &&
           snapshot.sinkPaths[nextSinkPath].logicalNet == logicalNet;
         ++nextSinkPath) {
      const SpatialFullyRoutedSnapshot::SinkPath &record =
          snapshot.sinkPaths[nextSinkPath];
      if (llvm::Error error =
              move->bindRouteSink(logicalNet, record.sink, record.endpoint))
        return std::move(error);
      if (record.pathOffset > snapshot.arcPaths.size() ||
          record.pathLength > snapshot.arcPaths.size() - record.pathOffset)
        return candidateError("fully routed snapshot arc path is truncated");
      const llvm::ArrayRef<PnrIndex> forwardPath =
          llvm::ArrayRef<PnrIndex>(snapshot.arcPaths)
              .slice(record.pathOffset, record.pathLength);
      PnrIndex attachment = source;
      std::size_t pathBegin = 0;
      const RouteTreeState &targetTree = (*cloned)->routeTree(logicalNet);
      for (auto [index, arc] : llvm::enumerate(forwardPath)) {
        if (arc >= arcs.size())
          return candidateError("snapshot RouteTree arc is out of range");
        if (targetTree.findNode(arcs[arc].target)) {
          attachment = arcs[arc].target;
          pathBegin = index + 1;
        }
      }
      if (llvm::Error error = move->attachRoutePath(
              logicalNet, attachment, forwardPath.drop_front(pathBegin),
              record.sink))
        return std::move(error);
    }
  }
  if (nextSinkPath != snapshot.sinkPaths.size())
    return candidateError("fully routed snapshot sink is out of net order");

  if (llvm::Error error = move->commit())
    return std::move(error);

  auto tagMove = (*cloned)->beginMove(scratch);
  if (!tagMove)
    return tagMove.takeError();
  for (PnrIndex logicalNet = 0;
       logicalNet != snapshot.problem->transfers().logicalNets().size();
       ++logicalNet) {
    const std::size_t begin = snapshot.routeTagValueOffsets[logicalNet];
    const std::size_t end = snapshot.routeTagValueOffsets[logicalNet + 1];
    if (begin > end || end > snapshot.routeTagValues.size())
      return candidateError("fully routed snapshot tag slice is malformed");
    if (end - begin != (*cloned)->tagValues(logicalNet).size())
      return candidateError(
          "fully routed snapshot tag slice disagrees with its RouteTree");
    for (std::size_t local = 0; local != end - begin; ++local) {
      const auto &value = snapshot.routeTagValues[begin + local];
      if (!value)
        continue;
      if (llvm::Error error = tagMove->setPhysicalTagValue(
              logicalNet, static_cast<PnrIndex>(local), *value))
        return std::move(error);
    }
  }
  if (llvm::Error error = tagMove->commit())
    return std::move(error);
  if (llvm::Error error = (*cloned)->verify())
    return std::move(error);
  return std::move(*cloned);
}

llvm::Expected<SpatialCandidateStateHandle>
SpatialCandidateState::cloneFullyRouted() const {
  auto snapshot = snapshotFullyRouted();
  if (!snapshot)
    return snapshot.takeError();
  return materializeFullyRouted(*snapshot);
}

llvm::Expected<SpatialCandidateStateHandle>
SpatialCandidateState::cloneCommitted() const {
  if (activeTransaction_)
    return candidateError("cannot capture an active candidate move");
  auto clone = SpatialCandidateStateHandle(new SpatialCandidateState(*this));
  for (auto &route : clone->routeTrees_) {
    auto copied = route->cloneCommitted();
    if (!copied)
      return copied.takeError();
    route = std::move(*copied);
  }
  auto handshake = handshake_->cloneCommitted();
  if (!handshake)
    return handshake.takeError();
  clone->handshake_ = std::move(*handshake);
  return clone;
}

struct SpatialCandidateCapture::Storage final {
  SpatialCandidateStateHandle candidate;
  PathFinderPressure presentPressure = 0;
  std::vector<PathFinderPressure> routeHistory;
  std::vector<PathFinderPressure> residentTagHistory;
  std::vector<PathFinderPressure> encodingTagHistory;
  std::uint64_t pressureSaturations = 0;
  std::uint64_t endpointExpansions = 0;
  std::uint64_t endpointQueries = 0;
  std::uint64_t negotiationIterations = 0;
};

const FrozenSpatialPnrProblem *SpatialCandidateCapture::problem() const {
  return storage_ ? &storage_->candidate->problem() : nullptr;
}

llvm::Expected<SpatialCandidateCapture>
SpatialActionExecutorScratch::captureCandidate() const {
  if (!candidate_ || !routeCosts_ || activeProbe_ ||
      routeCosts_->selectedLogicalNet() ||
      routeCosts_->hasActiveTagProjectionDelta())
    return detail::executorError("capture requires an idle prepared executor");
  auto snapshot = candidate_->cloneCommitted();
  if (!snapshot)
    return snapshot.takeError();
  auto storage = std::make_shared<SpatialCandidateCapture::Storage>();
  storage->candidate = std::move(*snapshot);
  storage->presentPressure = routeCosts_->presentPressure_;
  storage->routeHistory = routeCosts_->historyPressure_;
  storage->residentTagHistory = routeCosts_->tagResidentHistoryPressure_;
  storage->encodingTagHistory = routeCosts_->tagEncodingHistoryPressure_;
  storage->pressureSaturations = routeCosts_->pressureSaturations_;
  storage->endpointExpansions = router_.endpointExpansionCount();
  storage->endpointQueries = router_.endpointQueryCount();
  storage->negotiationIterations = router_.negotiationIterationCount();
  return SpatialCandidateCapture(std::move(storage));
}

llvm::Expected<SpatialCandidateStateHandle>
SpatialActionExecutorScratch::restoreCandidate(
    const SpatialCandidateCapture &capture, SpatialPnrWorkLedgerView workLedger,
    ExecutionControlView executionControl) {
  if (!capture.storage_)
    return detail::executorError("candidate capture has no owner");
  const auto &saved = *capture.storage_;
  auto candidate = saved.candidate->cloneCommitted();
  if (!candidate)
    return candidate.takeError();
  if (llvm::Error error = prepare(**candidate, workLedger, executionControl))
    return std::move(error);

  routeCosts_->presentPressure_ = saved.presentPressure;
  routeCosts_->historyPressure_ = saved.routeHistory;
  routeCosts_->tagResidentHistoryPressure_ = saved.residentTagHistory;
  routeCosts_->tagEncodingHistoryPressure_ = saved.encodingTagHistory;
  routeCosts_->pressureSaturations_ = saved.pressureSaturations;
  if (llvm::Error error = routeCosts_->recomputeCommittedCosts()) {
    candidate_ = nullptr;
    routeCosts_.reset();
    return std::move(error);
  }
  router_.netRouter_.restoreRouteWork(saved.endpointExpansions,
                                      saved.endpointQueries);
  router_.negotiationIterationCount_ = saved.negotiationIterations;
  return candidate;
}
