#include "PnR/SpatialCandidateState.h"

#include "SpatialBindingRelationModel.h"
#include "SpatialCandidateStateInternal.h"
#include "SpatialMemoryCompatibility.h"
#include "SpatialMemoryConstraintModel.h"
#include "SpatialOperandPairingPressure.h"
#include "SpatialTagConstraintModel.h"

#include "llvm/ADT/STLExtras.h"

using namespace loom::pnr;

llvm::Expected<SpatialCandidateStateHandle>
SpatialCandidateState::createUnbound(FrozenSpatialPnrProblemHandle problem) {
  if (!problem)
    return detail::candidateError("FrozenSpatialPnrProblem owner is null");
  const auto &model = problem->bindingRelations();
  const PnrIndex invalid = getInvalidPnrIndex();
  std::vector<PnrIndex> choices(model.decisionCount(), invalid);
  std::vector<PnrIndex> released;
  for (PnrIndex decision = model.graphBoundaryDecisionOffset();
       decision < model.decisionCount(); ++decision)
    released.push_back(decision);
  detail::InitializerRelationSolver solver(model.relations());
  auto chosen = solver.solvePartialWithReleasedChoices(
      problem->config()
          .policy()
          .search.initializer.assignmentAttemptLimitPerSeed,
      choices, released, [&](PnrIndex relation) {
        return model.relationIsStructural(relation) &&
               model.relations().relations()[relation].kind !=
                   detail::InitializerRelationKind::Equal;
      });
  if (!chosen)
    return chosen.takeError();

  std::vector<PnrIndex> boundaries;
  for (PnrIndex boundary = 0; boundary < model.graphBoundaryDecisionCount();
       ++boundary)
    boundaries.push_back(model.graphBoundaryAttachmentChoices(
        boundary)[chosen->choices[model.graphBoundaryDecisionOffset() +
                                  boundary]]);

  const auto &realizations = problem->realizations();
  const auto &memory = problem->memory();
  std::vector<SpatialComputeBindingSelection> compute(
      realizations.computeRealizations().size());
  std::vector<SpatialMemoryBindingSelection> memories(
      realizations.memoryRealizations().size());
  std::vector<PnrIndex> ports(problem->ports().portDemands().size(), invalid);
  std::vector<PnrIndex> plans(realizations.memoryActors().size(), invalid);
  std::vector<SpatialLogicalMemoryBindingSelection> bindings(
      memory.logicalBindings().size());
  std::vector<PnrIndex> dispatches(memory.rootedUses().size(), invalid);
  std::vector<PnrIndex> exposures(memory.exposures().size(), invalid);
  std::vector<PnrIndex> boundaryBindings;
  const auto useOffsets = memory.bindingUseOffsets();
  for (PnrIndex binding = 0; binding < bindings.size(); ++binding)
    if (useOffsets[binding] == useOffsets[binding + 1])
      boundaryBindings.push_back(binding);
  if (!boundaryBindings.empty()) {
    const auto &constraints = problem->memoryConstraints();
    detail::SpatialMemoryConstraintScratch scratch;
    if (llvm::Error error = constraints.prepareScratch(scratch))
      return error;
    auto solved = constraints.solvePartialPlacement(
        bindings, boundaryBindings, boundaryBindings,
        problem->config()
            .policy()
            .search.initializer.assignmentAttemptLimitPerSeed,
        [&](PnrIndex, PnrIndex target) -> llvm::Expected<bool> {
          return llvm::any_of(memory.exposureOptions(),
                              [&](const auto &option) {
                                return detail::memoryExposureMatchesTarget(
                                    memory.bindingTargets()[target], option);
                              });
        },
        scratch);
    if (!solved)
      return solved.takeError();
    if (!*solved)
      return llvm::make_error<detail::InitializerRelationSolveFailure>(
          detail::InitializerRelationSolveFailureKind::FixedRootInfeasible,
          "boundary-only memory has no relation-closed allocation");
    llvm::copy(scratch.solution(), bindings.begin());
    for (PnrIndex ordinal = 0; ordinal < exposures.size(); ++ordinal) {
      const auto target =
          bindings[memory.exposures()[ordinal].logicalBinding].target;
      if (target == invalid)
        continue;
      for (auto [option, exposure] : llvm::enumerate(memory.exposureOptions()))
        if (detail::memoryExposureMatchesTarget(memory.bindingTargets()[target],
                                                exposure)) {
          exposures[ordinal] = static_cast<PnrIndex>(option);
          break;
        }
    }
  }
  return createImpl(std::move(problem),
                    {compute,
                     memories,
                     ports,
                     boundaries,
                     plans,
                     bindings,
                     dispatches,
                     exposures,
                     {}},
                    true);
}

std::size_t SpatialCandidateState::unplacedCount() const {
  if (!supportsUnbinding_)
    return 0;
  const auto unbound = [](const auto &binding) {
    return binding.placement == getInvalidPnrIndex();
  };
  return llvm::count_if(computeBindings_, unbound) +
         llvm::count_if(memoryBindings_, unbound);
}

bool SpatialCandidateState::terminalReady(
    FrozenSpatialTerminalBinding terminal) const {
  if (!supportsUnbinding_ ||
      terminal.kind == FrozenSpatialTerminalBindingKind::GraphBoundary)
    return true;
  const auto &demand = problem_->ports().portDemands()[terminal.index];
  return (demand.kind == FrozenSpatialPortDemandKind::Compute
              ? computeBinding(demand.realization).placement
              : memoryBinding(demand.realization).placement) !=
         getInvalidPnrIndex();
}

bool SpatialCandidateState::sourceReady(PnrIndex logicalNet) const {
  return terminalReady(
      problem_->transfers().logicalNetSourceBindings()[logicalNet]);
}

bool SpatialCandidateState::sinkReady(PnrIndex logicalNet,
                                      PnrIndex sink) const {
  const auto &transfers = problem_->transfers();
  const auto &net = transfers.logicalNets()[logicalNet];
  assert(sink < net.sinkCount);
  return sourceReady(logicalNet) &&
         terminalReady(
             transfers.logicalNetSinkBindings()[net.sinkOffset + sink]);
}

bool SpatialCandidateState::netFullyReady(PnrIndex logicalNet) const {
  if (!supportsUnbinding_)
    return true;
  const auto &transfers = problem_->transfers();
  const auto &net = transfers.logicalNets()[logicalNet];
  return sourceReady(logicalNet) &&
         llvm::all_of(transfers.logicalNetSinkBindings().slice(net.sinkOffset,
                                                               net.sinkCount),
                      [&](auto terminal) { return terminalReady(terminal); });
}

std::uint64_t SpatialCandidateState::countReadyUnroutedObligations() const {
  std::uint64_t count = 0;
  for (PnrIndex net = 0; net < routeTrees_.size(); ++net) {
    if (usesRegisterFifo(net))
      continue;
    const RouteTreeState &tree = routeTree(net);
    for (PnrIndex sink = 0; sink < tree.sinkObligationCount(); ++sink)
      count += sinkReady(net, sink) && !tree.sinkEndpoint(sink);
  }
  return count;
}

llvm::Error SpatialCandidateState::enableUnbinding() {
  if (activeTransaction_)
    return detail::candidateError("cannot enable unbinding during a move");
  supportsUnbinding_ = true;
  for (auto &route : routeTrees_)
    route->allowIncomplete_ = true;
  return llvm::Error::success();
}

std::vector<std::uint8_t>
SpatialCandidateState::tagRelationNetReadiness() const {
  std::vector<std::uint8_t> readiness;
  if (supportsUnbinding_ && problem_->tagConstraints().hasRelations()) {
    readiness.reserve(routeTrees_.size());
    for (PnrIndex net = 0; net < routeTrees_.size(); ++net)
      readiness.push_back(netFullyReady(net));
  }
  return readiness;
}

llvm::Expected<std::uint64_t>
SpatialCandidateState::measureReadyOperandIngressPressure() const {
  if (isComplete())
    return detail::measureSpatialOperandIngressPressure(
        *problem_, portAttachments_, registerFifoTransfers_);
  std::vector<PnrIndex> readyAttachments = portAttachments_;
  for (auto [demand, record] : llvm::enumerate(problem_->ports().portDemands()))
    if (!sourceReady(record.logicalNet))
      readyAttachments[demand] = getInvalidPnrIndex();
  return detail::measureSpatialOperandIngressPressure(
      *problem_, readyAttachments, registerFifoTransfers_);
}
