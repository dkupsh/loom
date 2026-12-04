#include "PnR/SpatialActionExecutor.h"

#include "SpatialActionExecutorInternal.h"
#include "SpatialBindingRelationModel.h"
#include "SpatialCandidateStateInternal.h"

#include "llvm/ADT/STLExtras.h"

using namespace loom::pnr;
using detail::executorError;
using detail::intrinsicTransitionFailure;
using detail::rangeContains;

llvm::Error SpatialActionExecutorScratch::applyComputeBinding(
    SpatialMoveTransaction &move, SpatialCandidateState &candidate,
    SpatialComputeBindingAction action) {
  if (action.realization >=
      candidate.problem().realizations().computeRealizations().size())
    return executorError("compute realization is out of range");
  const PnrIndex oldPlacement =
      candidate.computeBinding(action.realization).placement;
  const PnrIndex oldContext =
      candidate.computeBinding(action.realization).instructionContext;
  if (llvm::Error error = move.setComputeBinding(
          action.realization, action.placement, action.instructionContext))
    return error;
  if (oldPlacement != action.placement ||
      oldContext != action.instructionContext)
    markChangedBindingRoot(action.realization);
  if (oldPlacement == action.placement)
    return llvm::Error::success();

  const auto &problem = candidate.problem();
  const auto &ports = problem.ports();
  const auto offsets = ports.computeRealizationDemandOffsets();
  for (PnrIndex demand : ports.computeRealizationDemands().slice(
           offsets[action.realization],
           offsets[action.realization + 1] - offsets[action.realization])) {
    const FrozenSpatialPortDemand &record = ports.portDemands()[demand];
    if (llvm::Error error = markNet(record.logicalNet))
      return error;
  }
  return llvm::Error::success();
}

llvm::Error SpatialActionExecutorScratch::applyMemoryBinding(
    SpatialMoveTransaction &move, SpatialCandidateState &candidate,
    SpatialMemoryBindingAction action) {
  if (action.realization >=
      candidate.problem().realizations().memoryRealizations().size())
    return executorError("memory realization is out of range");
  const PnrIndex oldPlacement =
      candidate.memoryBinding(action.realization).placement;
  if (llvm::Error error =
          move.setMemoryBinding(action.realization, action.placement))
    return error;
  if (oldPlacement != action.placement)
    markChangedBindingRoot(
        candidate.problem().bindingRelations().computeDecisionCount() +
        action.realization);
  if (oldPlacement == action.placement)
    return llvm::Error::success();

  const auto &problem = candidate.problem();
  const auto &ports = problem.ports();
  const auto &realizations = problem.realizations();
  const FrozenSpatialMemoryRealization &owner =
      realizations.memoryRealizations()[action.realization];
  const auto demandOffsets = ports.memoryRealizationDemandOffsets();
  for (PnrIndex demand : ports.memoryRealizationDemands().slice(
           demandOffsets[action.realization],
           demandOffsets[action.realization + 1] -
               demandOffsets[action.realization])) {
    const FrozenSpatialPortDemand &record = ports.portDemands()[demand];
    if (llvm::Error error = markNet(record.logicalNet))
      return error;
  }

  const auto &handshake = problem.handshake();
  const auto &memory = problem.memory();
  const bool unbound = action.placement == getInvalidPnrIndex();
  const PnrIndex operationDomainOffset =
      unbound ? 0 : handshake.memoryPlacementDomainOffsets()[action.placement];
  for (PnrIndex localActor = 0; localActor < owner.actorCount; ++localActor) {
    const PnrIndex actor = owner.actorOffset + localActor;
    PnrIndex replacementPlan = getInvalidPnrIndex();
    if (!unbound) {
      const auto &planDomain =
          handshake
              .memoryOperationDomains()[operationDomainOffset + localActor];
      const PnrIndex currentPlan = candidate.memoryOperationPlan(actor);
      replacementPlan = rangeContains(planDomain.planOffset,
                                      planDomain.planCount, currentPlan)
                            ? currentPlan
                            : planDomain.planOffset;
    }
    if (llvm::Error error = move.setMemoryOperationPlan(actor, replacementPlan))
      return error;

    for (PnrIndex use = memory.actorUseOffsets()[actor];
         use < memory.actorUseOffsets()[actor + 1]; ++use) {
      if (memory.rootedUses()[use].logicalBinding) {
        markChangedLogicalMemoryBinding(
            *memory.rootedUses()[use].logicalBinding);
        if (candidate.supportsUnbinding())
          continue;
      }
      if (unbound) {
        if (llvm::Error error =
                move.setMemoryUseDispatch(use, getInvalidPnrIndex()))
          return error;
        continue;
      }
      auto dispatchDomain = candidate.memoryDispatchDomain(use);
      if (!dispatchDomain)
        return dispatchDomain.takeError();
      const PnrIndex currentDispatch = candidate.memoryUseDispatches_[use];
      const PnrIndex replacementDispatch =
          rangeContains((*dispatchDomain)->optionOffset,
                        (*dispatchDomain)->optionCount, currentDispatch)
              ? currentDispatch
              : (*dispatchDomain)->optionOffset;
      if (llvm::Error error =
              move.setMemoryUseDispatch(use, replacementDispatch))
        return error;
    }
  }
  return llvm::Error::success();
}

llvm::Error SpatialActionExecutorScratch::applyUnbinding(
    SpatialMoveTransaction &move, SpatialCandidateState &candidate,
    SpatialUnbindRealizationAction action) {
  if (!candidate.supportsUnbinding())
    return executorError("unbinding requires a correction candidate");
  const PnrIndex invalid = getInvalidPnrIndex();
  switch (action.kind) {
  case SpatialRealizationKind::Compute:
    return applyComputeBinding(move, candidate,
                               {action.realization, invalid, invalid});
  case SpatialRealizationKind::Memory:
    return applyMemoryBinding(move, candidate, {action.realization, invalid});
  }
  llvm_unreachable("unknown Spatial realization kind");
}

llvm::Expected<SpatialActionProbe>
SpatialActionExecutorScratch::probeAnnealingBindings(
    SpatialCandidateState &candidate,
    llvm::ArrayRef<SpatialMappingAction> actions) {
  if (!candidate.isComplete())
    return executorError(
        "annealing binding overlay requires a complete placement");
  if (llvm::Error error = validateCanonicalSpatialActionBatch(actions))
    return error;
  const auto &model = candidate.problem().bindingRelations();
  auto overlay = candidate.bindingRelationChoices_;
  llvm::SmallVector<PnrIndex> affectedRelations;
  for (const SpatialMappingAction &action : actions) {
    const auto *binding = std::get_if<SpatialRealizationBindingAction>(&action);
    if (!binding)
      return executorError(
          "annealing binding overlay contains a foreign Action");
    PnrIndex decision;
    std::optional<PnrIndex> localChoice;
    if (const auto *compute =
            std::get_if<SpatialComputeBindingAction>(binding)) {
      decision = compute->realization;
      if (decision >= model.computeDecisionCount())
        return executorError("compute binding anchor is out of range");
      localChoice = model.computeChoiceOrdinal(decision, compute->placement,
                                               compute->instructionContext);
    } else if (const auto *memory =
                   std::get_if<SpatialMemoryBindingAction>(binding)) {
      if (memory->realization >= model.memoryDecisionCount())
        return executorError("memory binding anchor is out of range");
      decision = model.computeDecisionCount() + memory->realization;
      localChoice =
          model.memoryChoiceOrdinal(memory->realization, memory->placement);
    } else {
      return executorError(
          "annealing binding overlay must bind each realization");
    }
    if (!localChoice)
      return intrinsicTransitionFailure(
          "annealing binding is outside its domain");
    if (*localChoice == overlay[decision])
      continue;
    overlay[decision] = *localChoice;
    for (PnrIndex relation : model.decisionRelations(decision))
      if (model.relationAppliesToRealization(relation))
        affectedRelations.push_back(relation);
  }
  llvm::sort(affectedRelations);
  affectedRelations.erase(
      std::unique(affectedRelations.begin(), affectedRelations.end()),
      affectedRelations.end());
  // Evaluate the complete overlay so every old claim has been released before
  // the new claims are compared against disjointness or capacity.
  for (PnrIndex relation : affectedRelations)
    if (!model.relationSatisfied(relation, overlay))
      return intrinsicTransitionFailure(
          "annealing batch violates a binding relation");
  return probeBatch(candidate, actions);
}

llvm::Error SpatialActionExecutorScratch::verifyRealizationOverlay(
    const SpatialCandidateState &candidate,
    llvm::ArrayRef<SpatialMappingAction> actions) const {
  if (llvm::Error error = validateCanonicalSpatialActionBatch(actions))
    return error;
  if (llvm::none_of(actions, [](const auto &action) {
        return std::holds_alternative<SpatialRealizationBindingAction>(action);
      }))
    return llvm::Error::success();
  const auto &model = candidate.problem().bindingRelations();
  std::vector<PnrIndex> choices(candidate.bindingRelationChoices_.begin(),
                                candidate.bindingRelationChoices_.begin() +
                                    model.portDecisionOffset());
  const auto memoryOffset = model.computeDecisionCount();
  for (const SpatialMappingAction &action : actions) {
    const auto *mutation =
        std::get_if<SpatialRealizationBindingAction>(&action);
    if (!mutation)
      continue;
    auto status = std::visit(
        [&](const auto &choice) -> llvm::Error {
          using Choice = std::decay_t<decltype(choice)>;
          if constexpr (std::is_same_v<Choice, SpatialComputeBindingAction>) {
            if (choice.realization >= memoryOffset)
              return executorError("compute binding anchor is out of range");
            const auto value =
                model.computeChoiceOrdinal(choice.realization, choice.placement,
                                           choice.instructionContext);
            if (!value)
              return intrinsicTransitionFailure(
                  "compute binding is outside its domain");
            choices[choice.realization] = *value;
          } else if constexpr (std::is_same_v<Choice,
                                              SpatialMemoryBindingAction>) {
            if (choice.realization >= model.memoryDecisionCount())
              return executorError("memory binding anchor is out of range");
            const auto value =
                model.memoryChoiceOrdinal(choice.realization, choice.placement);
            if (!value)
              return intrinsicTransitionFailure(
                  "memory binding is outside its domain");
            choices[memoryOffset + choice.realization] = *value;
          } else {
            const bool compute = choice.kind == SpatialRealizationKind::Compute;
            if (choice.realization >=
                (compute ? memoryOffset : model.memoryDecisionCount()))
              return executorError("unbinding anchor is out of range");
            const auto domainSize =
                compute ? model.computeChoices(choice.realization).size()
                        : model.memoryChoices(choice.realization).size();
            if (domainSize <= 1)
              return intrinsicTransitionFailure(
                  "fixed realization cannot be unbound");
            choices[(compute ? 0 : memoryOffset) + choice.realization] =
                getInvalidPnrIndex();
          }
          return llvm::Error::success();
        },
        *mutation);
    if (status)
      return status;
  }
  choices.resize(model.decisionCount(), getInvalidPnrIndex());
  const auto &relations = model.relations();
  for (PnrIndex relation = 0; relation < relations.relations().size();
       ++relation) {
    const auto &record = relations.relations()[relation];
    const auto members = relations.members(record);
    if (llvm::any_of(members, [&](const auto &member) {
          return member.decision >= model.portDecisionOffset();
        }))
      continue;
    const bool checkSubset =
        model.relationIsStructural(relation) &&
        record.kind != detail::InitializerRelationKind::Equal;
    if (!checkSubset && llvm::any_of(members, [&](const auto &member) {
          return choices[member.decision] == getInvalidPnrIndex();
        }))
      continue;
    if (!relations.relationSatisfied(relation, choices, true))
      return intrinsicTransitionFailure(
          "binding overlay violates a hard root relation");
  }
  return llvm::Error::success();
}

llvm::Error SpatialActionExecutorScratch::routeReadyNet(
    SpatialMoveTransaction &move, SpatialCandidateState &candidate,
    PnrIndex net, std::uint64_t endpointLimit, bool admitsUnrouted) {
  const auto &tree = candidate.routeTree(net);
  const bool explicitReroute =
      explicitNetDispositionMarks_[net] == dependencyEpoch_ &&
      pendingRouteKinds_[net] == PendingRouteKind::WholeNet;
  if (tree.isRouted() &&
      (explicitReroute ||
       tree.sourceEndpoint() != candidate.logicalNetSourceEndpoint(net))) {
    if (llvm::Error error = move.ripUpWholeRoute(net))
      return error;
  } else if (tree.isRouted()) {
    bool keptSink = false;
    for (PnrIndex sink = 0; sink < tree.sinkObligationCount(); ++sink) {
      const auto endpoint = tree.sinkEndpoint(sink);
      if (!endpoint)
        continue;
      if (candidate.sinkReady(net, sink) &&
          *endpoint == candidate.logicalNetSinkEndpoint(net, sink)) {
        keptSink = true;
      } else if (llvm::Error error = move.ripUpRouteSink(net, sink)) {
        return error;
      }
    }
    if (!keptSink)
      if (llvm::Error error = move.ripUpWholeRoute(net))
        return error;
  }

  auto &netRouter = router_.netRouter_;
  const auto syncClaims = [&]() -> llvm::Error {
    if (llvm::Error error = netRouter.collectCurrentClaims(tree))
      return error;
    if (llvm::Error error = routeCosts_->updateSelectedLogicalNetClaims(
            netRouter.prospectiveClaimBits_))
      return error;
    return netRouter.updateCurrentTagUses(tree, *routeCosts_);
  };
  for (PnrIndex sink = 0; sink < tree.sinkObligationCount(); ++sink) {
    if (!candidate.sinkReady(net, sink) || tree.sinkEndpoint(sink))
      continue;
    if (executionControl_.stopRequested())
      return llvm::make_error<SpatialActionTransitionFailure>(
          SpatialActionTransitionFailureKind::Interrupted,
          "Spatial routing interrupted before routing a sink");
    auto savepoint = move.saveRoutes();
    if (!savepoint)
      return savepoint.takeError();
    auto route = router_.routeSingleSinkInMove(move, candidate, *routeCosts_,
                                               net, sink, endpointLimit);
    if (route)
      continue;
    if (!admitsUnrouted)
      return route.takeError();
    if (llvm::Error failure =
            detail::consumeRetainableRouteFailure(route.takeError()))
      return failure;
    if (llvm::Error error = move.restoreRoutes(std::move(*savepoint)))
      return error;
  }
  return syncClaims();
}

std::optional<SpatialSequentialRouteRequest>
SpatialActionExecutorScratch::sequentialRouteRequest(
    const SpatialCandidateState &candidate, PnrIndex logicalNet) const {
  const PnrIndex anchor = pendingRouteAnchors_[logicalNet];
  switch (pendingRouteKinds_[logicalNet]) {
  case PendingRouteKind::SingleSink:
    return SpatialSequentialRouteRequest{
        logicalNet, SpatialSequentialSingleSink{anchor}, std::nullopt, {}};
  case PendingRouteKind::RootedSubtree:
    return SpatialSequentialRouteRequest{
        logicalNet, SpatialSequentialRootedSubtree{anchor}, std::nullopt, {}};
  case PendingRouteKind::WholeNet:
  case PendingRouteKind::MissingSinks:
    if (candidate.sourceReady(logicalNet)) {
      const auto &net =
          candidate.problem().transfers().logicalNets()[logicalNet];
      for (PnrIndex sink = 0; sink < net.sinkCount; ++sink)
        if (candidate.sinkReady(logicalNet, sink))
          return SpatialSequentialRouteRequest{
              logicalNet, SpatialSequentialWholeNet{}, std::nullopt, {}};
    }
    return std::nullopt;
  }
  llvm_unreachable("unknown pending routing scope");
}
