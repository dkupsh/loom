#include "PnR/SpatialCandidateState.h"

#include "SpatialBindingRelationModel.h"
#include "SpatialCandidateStateInternal.h"
#include "SpatialMemoryConstraintModel.h"
#include "SpatialOperandPairingPressure.h"
#include "SpatialPhysicalTiming.h"
#include "SpatialProgressAnalysis.h"
#include "SpatialProgressIndex.h"
#include "SpatialRecurrenceTimingInternal.h"
#include "SpatialRouteConstraintModel.h"
#include "SpatialSwitchHandshakeProjection.h"
#include "StaticSchedulePressure.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using namespace loom::pnr;

namespace {

using detail::attachmentTraversal;
using detail::candidateError;
using detail::computePlacementFragments;
using detail::localTransferFragments;
using detail::memoryPlanFragments;
using detail::rangeContains;

llvm::Error increment(PnrIndex &value, PnrIndex amount,
                      llvm::StringRef subject) {
  if (amount > std::numeric_limits<PnrIndex>::max() - value)
    return candidateError(subject + " count overflows PnrIndex");
  value += amount;
  return llvm::Error::success();
}

std::vector<llvm::ArrayRef<std::optional<llvm::APInt>>>
tagValueViews(const SpatialTagAssignmentState &assignments,
              std::size_t logicalNetCount) {
  std::vector<llvm::ArrayRef<std::optional<llvm::APInt>>> result;
  result.reserve(logicalNetCount);
  for (PnrIndex logicalNet = 0; logicalNet != logicalNetCount; ++logicalNet)
    result.push_back(assignments.values(logicalNet));
  return result;
}

llvm::Expected<HandshakeCandidateStateHandle> createInitialHandshakeState(
    const FrozenSpatialPnrProblemHandle &problem,
    llvm::ArrayRef<SpatialComputeBindingSelection> computeBindings,
    llvm::ArrayRef<PnrIndex> portAttachments,
    llvm::ArrayRef<PnrIndex> memoryOperationPlans,
    llvm::ArrayRef<PnrIndex> registerFifoTransfers) {
  std::vector<PnrIndex> selectedFragments;
  for (const SpatialComputeBindingSelection &binding : computeBindings)
    if (binding.placement != getInvalidPnrIndex())
      llvm::append_range(
          selectedFragments,
          computePlacementFragments(problem->handshake(), binding.placement));
  for (PnrIndex plan : memoryOperationPlans)
    if (plan != getInvalidPnrIndex())
      llvm::append_range(selectedFragments,
                         memoryPlanFragments(problem->handshake(), plan));

  std::vector<PnrIndex> traversalUses(problem->routing().traversals().size(),
                                      0);
  const auto addTraversalUse = [&](PnrIndex traversal) -> llvm::Error {
    if (traversal >= traversalUses.size())
      return candidateError("initial handshake traversal is out of range");
    return increment(traversalUses[traversal], 1, "handshake traversal");
  };
  for (PnrIndex option : portAttachments)
    if (std::optional<PnrIndex> traversal =
            attachmentTraversal(problem->ports(), option))
      if (llvm::Error error = addTraversalUse(*traversal))
        return std::move(error);
  for (PnrIndex option : registerFifoTransfers) {
    if (option == getInvalidPnrIndex())
      continue;
    if (option >= problem->localTransfers().options().size())
      return candidateError("initial register-FIFO transfer is out of range");
    const auto &transfer = problem->localTransfers().options()[option];
    llvm::append_range(selectedFragments,
                       localTransferFragments(problem->handshake(), option));
    if (llvm::Error error = addTraversalUse(transfer.writeTraversal))
      return std::move(error);
    if (llvm::Error error = addTraversalUse(transfer.readTraversal))
      return std::move(error);
  }
  auto handshakeOwner = std::shared_ptr<const FrozenSpatialHandshakeIndex>(
      problem, &problem->handshake());
  return HandshakeCandidateState::create(std::move(handshakeOwner),
                                         selectedFragments, traversalUses);
}

llvm::Expected<bool> projectHandshakeSelections(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<SpatialComputeBindingSelection> computeBindings,
    llvm::ArrayRef<PnrIndex> portAttachments,
    llvm::ArrayRef<PnrIndex> memoryOperationPlans,
    llvm::ArrayRef<PnrIndex> registerFifoTransfers,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<PnrIndex> switchFragments,
    HandshakeProjectionScratch &projectionScratch,
    std::vector<PnrIndex> *frozenCycleWitness) {
  std::vector<PnrIndex> selectedFragments;
  for (const SpatialComputeBindingSelection &binding : computeBindings)
    if (binding.placement != getInvalidPnrIndex())
      llvm::append_range(
          selectedFragments,
          computePlacementFragments(problem.handshake(), binding.placement));
  for (PnrIndex plan : memoryOperationPlans)
    if (plan != getInvalidPnrIndex())
      llvm::append_range(selectedFragments,
                         memoryPlanFragments(problem.handshake(), plan));

  std::vector<PnrIndex> traversalUses(problem.routing().traversals().size(), 0);
  const auto addTraversalUse = [&](PnrIndex traversal) -> llvm::Error {
    if (traversal >= traversalUses.size())
      return candidateError("projected handshake traversal is out of range");
    return increment(traversalUses[traversal], 1, "handshake traversal");
  };
  for (PnrIndex option : portAttachments)
    if (std::optional<PnrIndex> traversal =
            attachmentTraversal(problem.ports(), option))
      if (llvm::Error error = addTraversalUse(*traversal))
        return std::move(error);
  for (PnrIndex option : registerFifoTransfers) {
    if (option == getInvalidPnrIndex())
      continue;
    if (option >= problem.localTransfers().options().size())
      return candidateError("projected register-FIFO transfer is out of range");
    const auto &transfer = problem.localTransfers().options()[option];
    llvm::append_range(selectedFragments,
                       localTransferFragments(problem.handshake(), option));
    if (llvm::Error error = addTraversalUse(transfer.writeTraversal))
      return std::move(error);
    if (llvm::Error error = addTraversalUse(transfer.readTraversal))
      return std::move(error);
  }

  for (const RouteTreeState *route : routes) {
    if (!route || &route->routingGraph() != &problem.routing())
      return candidateError(
          "projected RouteTree does not belong to the frozen routing graph");
    for (const RouteTreeNode &node : route->nodeStorage()) {
      if (!node.isActive() || node.parentArc == getInvalidPnrIndex())
        continue;
      if (node.parentArc >= problem.routing().routingArcs().size())
        return candidateError("projected RouteTree arc is out of range");
      const PnrIndex traversal =
          problem.routing().routingArcs()[node.parentArc].traversal;
      if (traversal >= traversalUses.size())
        return candidateError("projected RouteTree traversal is out of range");
      if (llvm::Error error =
              increment(traversalUses[traversal], 1, "handshake traversal"))
        return std::move(error);
    }
  }
  llvm::append_range(selectedFragments, switchFragments);
  return projectionScratch.projectAcyclic(problem.handshake(),
                                          selectedFragments, traversalUses,
                                          frozenCycleWitness);
}

} // namespace

llvm::Expected<SpatialCandidateStateHandle>
SpatialCandidateState::create(FrozenSpatialPnrProblemHandle problem,
                              SpatialCandidateInitialization initialization) {
  return createImpl(std::move(problem), initialization, false);
}

llvm::Expected<SpatialCandidateStateHandle>
SpatialCandidateState::createImpl(FrozenSpatialPnrProblemHandle problem,
                                  SpatialCandidateInitialization initialization,
                                  bool supportsUnbinding) {
  if (!problem)
    return candidateError("FrozenSpatialPnrProblem owner is null");
  const auto &realizations = problem->realizations();
  const auto &ports = problem->ports();
  if (initialization.computeBindings.size() !=
          realizations.computeRealizations().size() ||
      initialization.memoryBindings.size() !=
          realizations.memoryRealizations().size() ||
      initialization.portAttachments.size() != ports.portDemands().size() ||
      initialization.graphBoundaryAttachments.size() !=
          ports.graphBoundaries().size() ||
      initialization.memoryOperationPlans.size() !=
          realizations.memoryActors().size() ||
      initialization.logicalMemoryBindings.size() !=
          problem->memory().logicalBindings().size() ||
      initialization.memoryUseDispatches.size() !=
          problem->memory().rootedUses().size() ||
      initialization.memoryExposureSelections.size() !=
          problem->memory().exposures().size() ||
      (!initialization.registerFifoTransfers.empty() &&
       initialization.registerFifoTransfers.size() !=
           problem->transfers().logicalNets().size()))
    return candidateError(
        "initialization dimensions do not match the frozen problem");

  std::vector<SpatialComputeBindingSelection> computeBindings(
      initialization.computeBindings.begin(),
      initialization.computeBindings.end());
  std::vector<SpatialMemoryBindingSelection> memoryBindings(
      initialization.memoryBindings.begin(),
      initialization.memoryBindings.end());
  std::vector<PnrIndex> portAttachments(initialization.portAttachments.begin(),
                                        initialization.portAttachments.end());
  std::vector<PnrIndex> graphBoundaryAttachments(
      initialization.graphBoundaryAttachments.begin(),
      initialization.graphBoundaryAttachments.end());
  const detail::SpatialBindingRelationModel &bindingRelations =
      problem->bindingRelations();
  std::vector<PnrIndex> bindingRelationChoices;
  bindingRelationChoices.reserve(bindingRelations.decisionCount());
  for (auto [realization, binding] : llvm::enumerate(computeBindings)) {
    if (supportsUnbinding && binding.placement == getInvalidPnrIndex()) {
      bindingRelationChoices.push_back(getInvalidPnrIndex());
      continue;
    }
    const auto choice = bindingRelations.computeChoiceOrdinal(
        static_cast<PnrIndex>(realization), binding.placement,
        binding.instructionContext);
    if (!choice)
      return candidateError(
          "compute binding has no frozen relation-domain choice");
    bindingRelationChoices.push_back(*choice);
  }
  for (auto [realization, binding] : llvm::enumerate(memoryBindings)) {
    if (supportsUnbinding && binding.placement == getInvalidPnrIndex()) {
      bindingRelationChoices.push_back(getInvalidPnrIndex());
      continue;
    }
    const auto choice = bindingRelations.memoryChoiceOrdinal(
        static_cast<PnrIndex>(realization), binding.placement);
    if (!choice)
      return candidateError(
          "memory binding has no frozen relation-domain choice");
    bindingRelationChoices.push_back(*choice);
  }
  for (auto [demand, attachment] : llvm::enumerate(portAttachments)) {
    if (supportsUnbinding && attachment == getInvalidPnrIndex()) {
      bindingRelationChoices.push_back(getInvalidPnrIndex());
      continue;
    }
    const auto choice = bindingRelations.portAttachmentChoiceOrdinal(
        static_cast<PnrIndex>(demand), attachment);
    if (!choice)
      return candidateError(
          "PortAttachment has no frozen relation-domain choice");
    bindingRelationChoices.push_back(*choice);
  }
  for (auto [boundary, attachment] :
       llvm::enumerate(graphBoundaryAttachments)) {
    const auto choice = bindingRelations.graphBoundaryAttachmentChoiceOrdinal(
        static_cast<PnrIndex>(boundary), attachment);
    if (!choice)
      return candidateError(
          "graph-boundary attachment has no frozen relation-domain choice");
    bindingRelationChoices.push_back(*choice);
  }
  std::vector<PnrIndex> memoryOperationPlans(
      initialization.memoryOperationPlans.begin(),
      initialization.memoryOperationPlans.end());
  std::vector<SpatialLogicalMemoryBindingSelection> logicalMemoryBindings(
      initialization.logicalMemoryBindings.begin(),
      initialization.logicalMemoryBindings.end());
  std::vector<PnrIndex> memoryUseDispatches(
      initialization.memoryUseDispatches.begin(),
      initialization.memoryUseDispatches.end());
  std::vector<PnrIndex> memoryExposureSelections(
      initialization.memoryExposureSelections.begin(),
      initialization.memoryExposureSelections.end());
  std::vector<PnrIndex> registerFifoTransfers(
      problem->transfers().logicalNets().size(), getInvalidPnrIndex());
  if (!initialization.registerFifoTransfers.empty())
    registerFifoTransfers.assign(initialization.registerFifoTransfers.begin(),
                                 initialization.registerFifoTransfers.end());

  auto handshake =
      createInitialHandshakeState(problem, computeBindings, portAttachments,
                                  memoryOperationPlans, registerFifoTransfers);
  if (!handshake)
    return handshake.takeError();

  auto routingOwner = std::shared_ptr<const FrozenSpatialRoutingGraph>(
      problem, &problem->routing());
  std::vector<RouteTreeStateHandle> routeTrees;
  routeTrees.reserve(problem->transfers().logicalNets().size());
  for (const FrozenSpatialLogicalNet &net :
       problem->transfers().logicalNets()) {
    auto routeTree =
        RouteTreeState::create(routingOwner, net.sinkCount, supportsUnbinding);
    if (!routeTree)
      return routeTree.takeError();
    routeTrees.push_back(std::move(*routeTree));
  }
  auto routeResources = SpatialRouteResourceState::create(*problem);
  if (!routeResources)
    return routeResources.takeError();
  for (PnrIndex logicalNet = 0; logicalNet < registerFifoTransfers.size();
       ++logicalNet) {
    const PnrIndex selected = registerFifoTransfers[logicalNet];
    if (selected == getInvalidPnrIndex())
      continue;
    if (selected >= problem->localTransfers().options().size())
      return candidateError("initial register-FIFO transfer is out of range");
    const auto &option = problem->localTransfers().options()[selected];
    if (llvm::Error error = routeResources->applyTraversalDelta(
            logicalNet, option.writeTraversal, 0, 1))
      return std::move(error);
    if (llvm::Error error = routeResources->applyTraversalDelta(
            logicalNet, option.readTraversal, 0, 1))
      return std::move(error);
  }
  auto tagAssignments = SpatialTagAssignmentState::create(*problem, routeTrees);
  if (!tagAssignments)
    return tagAssignments.takeError();
  std::uint64_t unroutedObligationCount = 0;
  for (auto [logicalNet, net] :
       llvm::enumerate(problem->transfers().logicalNets())) {
    if (registerFifoTransfers[logicalNet] != getInvalidPnrIndex())
      continue;
    if (net.sinkCount >
        std::numeric_limits<std::uint64_t>::max() - unroutedObligationCount)
      return candidateError("unrouted obligation count overflows u64");
    unroutedObligationCount += net.sinkCount;
  }

  std::vector<const RouteTreeState *> routePointers;
  routePointers.reserve(routeTrees.size());
  for (const RouteTreeStateHandle &route : routeTrees)
    routePointers.push_back(route.get());
  std::vector<std::uint64_t> logicalNetWorstArrivalDelayQuanta;
  std::vector<std::uint64_t> logicalNetNegativeSlackQuanta;
  auto physicalTiming = detail::projectSpatialPhysicalTiming(
      *problem, routePointers, registerFifoTransfers, portAttachments,
      graphBoundaryAttachments, &logicalNetWorstArrivalDelayQuanta,
      &logicalNetNegativeSlackQuanta);
  if (!physicalTiming)
    return physicalTiming.takeError();

  auto candidate = SpatialCandidateStateHandle(new SpatialCandidateState(
      std::move(problem), std::move(computeBindings), std::move(memoryBindings),
      std::move(bindingRelationChoices), std::move(portAttachments),
      std::move(graphBoundaryAttachments), std::move(memoryOperationPlans),
      std::move(logicalMemoryBindings), std::move(memoryUseDispatches),
      std::move(memoryExposureSelections), std::move(registerFifoTransfers),
      std::move(routeTrees), std::move(*handshake), std::move(*routeResources),
      std::move(*tagAssignments), unroutedObligationCount, 0, 0, 0,
      std::move(logicalNetWorstArrivalDelayQuanta),
      std::move(logicalNetNegativeSlackQuanta),
      physicalTiming->worstArrivalDelayQuanta,
      physicalTiming->totalNegativeSlackQuanta));
  candidate->supportsUnbinding_ = supportsUnbinding;
  // A partial candidate counts only obligations and operand ingress whose
  // terminals are ready, as every committed move maintains them. A complete
  // candidate's terminals are all ready.
  if (supportsUnbinding)
    candidate->unroutedObligationCount_ =
        candidate->countReadyUnroutedObligations();
  auto operandIngressPressure = candidate->measureReadyOperandIngressPressure();
  if (!operandIngressPressure)
    return operandIngressPressure.takeError();
  candidate->sharedOperandIngressPressure_ = *operandIngressPressure;
  for (PnrIndex index = 0; index < candidate->computeBindings_.size(); ++index)
    if (llvm::Error error = candidate->validateComputeBinding(index))
      return std::move(error);
  for (PnrIndex index = 0; index < candidate->memoryBindings_.size(); ++index)
    if (llvm::Error error = candidate->validateMemoryBinding(index))
      return std::move(error);
  for (PnrIndex index = 0; index < candidate->portAttachments_.size(); ++index)
    if (llvm::Error error = candidate->validatePortAttachment(index))
      return std::move(error);
  for (PnrIndex index = 0; index < candidate->graphBoundaryAttachments_.size();
       ++index)
    if (llvm::Error error = candidate->validateGraphBoundaryAttachment(index))
      return std::move(error);
  for (PnrIndex index = 0; index < candidate->memoryOperationPlans_.size();
       ++index)
    if (llvm::Error error = candidate->validateMemoryOperationPlan(index))
      return std::move(error);
  if (llvm::Error error = candidate->rebuildMemoryExposureUsage())
    return std::move(error);
  if (llvm::Error error = candidate->rebuildMemoryServiceUsage())
    return std::move(error);
  if (llvm::Error error = candidate->verifyMemorySelections())
    return std::move(error);
  if (llvm::Error error = candidate->rebuildResourceTimeEnvelopeSelections())
    return std::move(error);
  for (PnrIndex index = 0; index < candidate->routeTrees_.size(); ++index)
    if (llvm::Error error = candidate->validateLogicalNet(index))
      return std::move(error);
  if (llvm::Error error = candidate->verifyRegisterFifoTransfers())
    return std::move(error);
  auto capacityOveruse = candidate->recomputeAtomicCapacityOveruse();
  if (!capacityOveruse)
    return capacityOveruse.takeError();
  candidate->atomicCapacityOveruse_ = *capacityOveruse;
  auto schedulePressure = detail::measureStaticSchedulePressure(*candidate);
  if (!schedulePressure)
    return schedulePressure.takeError();
  candidate->staticSchedulePressure_ = *schedulePressure;
  auto recurrenceTiming =
      detail::projectSpatialRecurrenceTiming(*candidate, routePointers);
  if (!recurrenceTiming)
    return recurrenceTiming.takeError();
  candidate->recurrenceTiming_ = std::move(*recurrenceTiming);
  auto progressState = SpatialProgressState::create(*candidate);
  if (!progressState)
    return progressState.takeError();
  candidate->progressState_ = std::move(*progressState);
  if (llvm::Error error =
          candidate->rebuildRuntimeCounterexampleState(routePointers))
    return std::move(error);
  if (llvm::Error error = candidate->verify())
    return std::move(error);
  return candidate;
}

const SpatialComputeBindingSelection &
SpatialCandidateState::computeBinding(PnrIndex realization) const {
  assert(realization < computeBindings_.size());
  return computeBindings_[realization];
}

const SpatialMemoryBindingSelection &
SpatialCandidateState::memoryBinding(PnrIndex realization) const {
  assert(realization < memoryBindings_.size());
  return memoryBindings_[realization];
}

PnrIndex SpatialCandidateState::portAttachment(PnrIndex demand) const {
  assert(demand < portAttachments_.size());
  return portAttachments_[demand];
}

PnrIndex
SpatialCandidateState::graphBoundaryAttachment(PnrIndex boundary) const {
  assert(boundary < graphBoundaryAttachments_.size());
  return graphBoundaryAttachments_[boundary];
}

PnrIndex SpatialCandidateState::memoryOperationPlan(PnrIndex actor) const {
  assert(actor < memoryOperationPlans_.size());
  return memoryOperationPlans_[actor];
}

const SpatialLogicalMemoryBindingSelection &
SpatialCandidateState::logicalMemoryBinding(PnrIndex binding) const {
  assert(binding < logicalMemoryBindings_.size());
  return logicalMemoryBindings_[binding];
}

PnrIndex SpatialCandidateState::memoryUseDispatch(PnrIndex use) const {
  assert(use < memoryUseDispatches_.size());
  return memoryUseDispatches_[use];
}

PnrIndex
SpatialCandidateState::memoryExposureSelection(PnrIndex exposure) const {
  assert(exposure < memoryExposureSelections_.size());
  return memoryExposureSelections_[exposure];
}

PnrIndex
SpatialCandidateState::registerFifoTransfer(PnrIndex logicalNet) const {
  assert(logicalNet < registerFifoTransfers_.size());
  return registerFifoTransfers_[logicalNet];
}

llvm::Error
SpatialCandidateState::validateComputeBinding(PnrIndex realization) const {
  const auto realizations = problem_->realizations().computeRealizations();
  if (realization >= realizations.size())
    return candidateError("compute realization is out of range");
  const auto &record = realizations[realization];
  const auto binding = computeBindings_[realization];
  if (supportsUnbinding_ && binding.placement == getInvalidPnrIndex() &&
      binding.instructionContext == getInvalidPnrIndex())
    return llvm::Error::success();
  if (!rangeContains(record.placementOffset, record.placementCount,
                     binding.placement))
    return candidateError("compute binding selects a foreign placement domain");
  const auto &placement =
      problem_->realizations().computePlacements()[binding.placement];
  if (placement.realization != realization ||
      !rangeContains(placement.contextOffset, placement.contextCount,
                     binding.instructionContext))
    return candidateError(
        "compute binding selects a foreign instruction context");
  return llvm::Error::success();
}

llvm::Error
SpatialCandidateState::validateRegisterFifoTransfer(PnrIndex logicalNet) const {
  if (logicalNet >= registerFifoTransfers_.size() ||
      logicalNet >= problem_->localTransfers().domains().size())
    return candidateError("register-FIFO transfer net is out of range");
  const PnrIndex selected = registerFifoTransfers_[logicalNet];
  if (selected == getInvalidPnrIndex())
    return llvm::Error::success();
  const auto &domain = problem_->localTransfers().domains()[logicalNet];
  if (!rangeContains(domain.optionOffset, domain.optionCount, selected) ||
      selected >= problem_->localTransfers().options().size())
    return candidateError(
        "register-FIFO transfer selects an option outside its net domain");
  const auto &option = problem_->localTransfers().options()[selected];
  if (option.logicalNet != logicalNet ||
      option.producerRealization >= computeBindings_.size() ||
      option.consumerRealization >= computeBindings_.size() ||
      computeBindings_[option.producerRealization].placement !=
          option.producerPlacement ||
      computeBindings_[option.consumerRealization].placement !=
          option.consumerPlacement)
    return candidateError(
        "register-FIFO transfer disagrees with selected compute placements");
  if (problem_->routeConstraints().netHasConstraints(logicalNet))
    return candidateError(
        "register-FIFO transfer bypasses an explicit route constraint");
  return llvm::Error::success();
}

llvm::Error SpatialCandidateState::verifyRegisterFifoTransfers() const {
  using FifoKey =
      std::pair<::loom::fabric::FabricEntityId, ::loom::fabric::FabricOrdinal>;
  std::set<FifoKey> claimed;
  for (PnrIndex logicalNet = 0; logicalNet < registerFifoTransfers_.size();
       ++logicalNet) {
    if (llvm::Error error = validateRegisterFifoTransfer(logicalNet))
      return error;
    const PnrIndex selected = registerFifoTransfers_[logicalNet];
    if (selected == getInvalidPnrIndex())
      continue;
    if (!routeTrees_[logicalNet]->isUnrouted())
      return candidateError(
          "register-FIFO transfer also owns an external RouteTree");
    const auto &option = problem_->localTransfers().options()[selected];
    if (!claimed.emplace(option.pe.id(), option.registerFifo).second)
      return candidateError(
          "register-FIFO transfer resource has multiple owners");
  }
  return llvm::Error::success();
}

llvm::Error
SpatialCandidateState::validateMemoryBinding(PnrIndex realization) const {
  const auto realizations = problem_->realizations().memoryRealizations();
  if (realization >= realizations.size())
    return candidateError("memory realization is out of range");
  const auto &record = realizations[realization];
  const PnrIndex placement = memoryBindings_[realization].placement;
  if (supportsUnbinding_ && placement == getInvalidPnrIndex())
    return llvm::Error::success();
  if (!rangeContains(record.placementOffset, record.placementCount,
                     placement) ||
      problem_->realizations().memoryPlacements()[placement].realization !=
          realization)
    return candidateError("memory binding selects a foreign placement domain");
  return llvm::Error::success();
}

llvm::Error
SpatialCandidateState::validatePortAttachment(PnrIndex demand) const {
  const auto demands = problem_->ports().portDemands();
  if (demand >= demands.size())
    return candidateError("PortDemand is out of range");
  const auto &record = demands[demand];
  PnrIndex placement = getInvalidPnrIndex();
  PnrIndex placementOffset = 0;
  if (record.kind == FrozenSpatialPortDemandKind::Compute) {
    if (record.realization >= computeBindings_.size())
      return candidateError("compute PortDemand owner is out of range");
    placement = computeBindings_[record.realization].placement;
    placementOffset = problem_->realizations()
                          .computeRealizations()[record.realization]
                          .placementOffset;
  } else {
    if (record.realization >= memoryBindings_.size())
      return candidateError("memory PortDemand owner is out of range");
    placement = memoryBindings_[record.realization].placement;
    placementOffset = problem_->realizations()
                          .memoryRealizations()[record.realization]
                          .placementOffset;
  }
  if (supportsUnbinding_ && placement == getInvalidPnrIndex()) {
    if (portAttachments_[demand] != getInvalidPnrIndex())
      return candidateError("unbound realization retains an attachment");
    return llvm::Error::success();
  }
  if (placement < placementOffset ||
      placement - placementOffset >= record.placementDomainCount)
    return candidateError("PortDemand placement selection is out of range");
  const PnrIndex domainIndex =
      record.placementDomainOffset + placement - placementOffset;
  const auto &domain = problem_->ports().placementDomains()[domainIndex];
  const PnrIndex option = portAttachments_[demand];
  if (domain.placement != placement ||
      !rangeContains(domain.attachmentOptionOffset,
                     domain.attachmentOptionCount, option))
    return candidateError(
        "PortDemand selects an attachment outside its placement domain");
  return llvm::Error::success();
}

llvm::Error SpatialCandidateState::validateGraphBoundaryAttachment(
    PnrIndex boundary) const {
  const auto boundaries = problem_->ports().graphBoundaries();
  if (boundary >= boundaries.size())
    return candidateError("graph boundary is out of range");
  const auto &record = boundaries[boundary];
  if (!rangeContains(record.attachmentOptionOffset,
                     record.attachmentOptionCount,
                     graphBoundaryAttachments_[boundary]))
    return candidateError(
        "graph boundary selects an attachment outside its domain");
  return llvm::Error::success();
}

llvm::Error
SpatialCandidateState::validateMemoryOperationPlan(PnrIndex actor) const {
  const auto &realizations = problem_->realizations();
  if (actor >= realizations.memoryActors().size())
    return candidateError("memory actor is out of range");
  const PnrIndex owner = realizations.memoryActorRealizations()[actor];
  if (owner >= memoryBindings_.size())
    return candidateError("memory actor owner is out of range");
  const auto &realization = realizations.memoryRealizations()[owner];
  if (!rangeContains(realization.actorOffset, realization.actorCount, actor))
    return candidateError("memory actor owner projection is inconsistent");
  const PnrIndex placement = memoryBindings_[owner].placement;
  if (supportsUnbinding_ && placement == getInvalidPnrIndex()) {
    if (memoryOperationPlans_[actor] != getInvalidPnrIndex())
      return candidateError("unbound memory actor retains an operation plan");
    return llvm::Error::success();
  }
  const auto offsets = problem_->handshake().memoryPlacementDomainOffsets();
  if (placement + 1 >= offsets.size())
    return candidateError("memory placement has no operation-plan domain");
  const PnrIndex domainIndex =
      offsets[placement] + actor - realization.actorOffset;
  if (domainIndex >= problem_->handshake().memoryOperationDomains().size())
    return candidateError("memory operation-plan domain is out of range");
  const auto &domain =
      problem_->handshake().memoryOperationDomains()[domainIndex];
  if (domain.placement != placement || domain.actor != actor ||
      !rangeContains(domain.planOffset, domain.planCount,
                     memoryOperationPlans_[actor]))
    return candidateError(
        "memory actor selects a plan outside its placement domain");
  return llvm::Error::success();
}

PnrIndex SpatialCandidateState::terminalEndpoint(
    FrozenSpatialTerminalBinding binding) const {
  const PnrIndex option =
      binding.kind == FrozenSpatialTerminalBindingKind::PortDemand
          ? portAttachments_[binding.index]
          : graphBoundaryAttachments_[binding.index];
  return option == getInvalidPnrIndex()
             ? getInvalidPnrIndex()
             : problem_->ports().attachmentOptions()[option].endpoint;
}

std::uint32_t SpatialCandidateState::terminalPayloadWidth(
    FrozenSpatialTerminalBinding binding) const {
  return binding.kind == FrozenSpatialTerminalBindingKind::PortDemand
             ? problem_->ports().portDemands()[binding.index].payloadWidthBits
             : problem_->ports()
                   .graphBoundaries()[binding.index]
                   .payloadWidthBits;
}

PnrIndex
SpatialCandidateState::logicalNetSourceEndpoint(PnrIndex logicalNet) const {
  assert(logicalNet < problem_->transfers().logicalNets().size());
  return terminalEndpoint(
      problem_->transfers().logicalNetSourceBindings()[logicalNet]);
}

PnrIndex
SpatialCandidateState::logicalNetSinkEndpoint(PnrIndex logicalNet,
                                              PnrIndex sinkObligation) const {
  assert(logicalNet < problem_->transfers().logicalNets().size());
  const auto &net = problem_->transfers().logicalNets()[logicalNet];
  assert(sinkObligation < net.sinkCount);
  return terminalEndpoint(
      problem_->transfers()
          .logicalNetSinkBindings()[net.sinkOffset + sinkObligation]);
}

std::uint32_t
SpatialCandidateState::logicalNetPayloadWidth(PnrIndex logicalNet) const {
  assert(logicalNet < problem_->transfers().logicalNets().size());
  return problem_->transfers().logicalNets()[logicalNet].payloadWidthBits;
}

const RouteTreeState &
SpatialCandidateState::routeTree(PnrIndex logicalNet) const {
  assert(logicalNet < routeTrees_.size());
  return *routeTrees_[logicalNet];
}

llvm::Error SpatialCandidateState::rebuildRuntimeCounterexampleState(
    llvm::ArrayRef<const RouteTreeState *> routes) {
  const auto clauses = problem_->constraints().resolvedNoGoods();
  const auto literals = problem_->constraints().resolvedNoGoodLiterals();
  const auto tagValues = tagValueViews(tagAssignments_, routes.size());
  runtimeCounterexampleLiteralHolds_.assign(literals.size(), 0);
  runtimeCounterexampleClauseTrueCounts_.assign(clauses.size(), 0);
  runtimeCounterexampleClauseViolated_.assign(clauses.size(), 0);
  runtimeCounterexampleViolation_ = 0;
  for (PnrIndex clauseOrdinal = 0; clauseOrdinal < clauses.size();
       ++clauseOrdinal) {
    const FrozenNoGoodResolvedClause &clause = clauses[clauseOrdinal];
    if (clause.literalOffset > literals.size() ||
        clause.literalCount > literals.size() - clause.literalOffset)
      return candidateError(
          "runtime-counterexample clause literal range is invalid");
    PnrIndex trueCount = 0;
    for (PnrIndex local = 0; local < clause.literalCount; ++local) {
      const PnrIndex literalOrdinal = clause.literalOffset + local;
      auto holds = runtimeCounterexampleLiteralHolds(literals[literalOrdinal],
                                                     routes, tagValues);
      if (!holds)
        return holds.takeError();
      runtimeCounterexampleLiteralHolds_[literalOrdinal] = *holds;
      trueCount += *holds ? 1 : 0;
    }
    runtimeCounterexampleClauseTrueCounts_[clauseOrdinal] = trueCount;
    const bool violated = trueCount == clause.literalCount;
    runtimeCounterexampleClauseViolated_[clauseOrdinal] = violated;
    runtimeCounterexampleViolation_ += violated ? 1 : 0;
  }
  return llvm::Error::success();
}

llvm::Error SpatialCandidateState::refreshRuntimeCounterexampleState(
    llvm::ArrayRef<PnrIndex> affectedNets,
    llvm::ArrayRef<const RouteTreeState *> routes,
    SpatialCandidateScratch &scratch) {
  if (!scratch.runtimeCounterexampleClauseDeltas_.empty() ||
      !scratch.runtimeCounterexampleLiteralDeltas_.empty())
    return candidateError(
        "runtime-counterexample state was staged more than once");
  const auto clauses = problem_->constraints().resolvedNoGoods();
  const auto literals = problem_->constraints().resolvedNoGoodLiterals();
  scratch.runtimeCounterexampleAffectedClauses_.clear();
  for (PnrIndex logicalNet : affectedNets) {
    if (logicalNet >= problem_->transfers().logicalNets().size())
      return candidateError(
          "runtime-counterexample affected net is out of range");
    llvm::append_range(
        scratch.runtimeCounterexampleAffectedClauses_,
        problem_->constraints().resolvedNoGoodClausesForNet(logicalNet));
  }
  llvm::append_range(
      scratch.runtimeCounterexampleAffectedClauses_,
      problem_->constraints().resolvedMappingWideNoGoodClauses());
  llvm::sort(scratch.runtimeCounterexampleAffectedClauses_);
  scratch.runtimeCounterexampleAffectedClauses_.erase(
      std::unique(scratch.runtimeCounterexampleAffectedClauses_.begin(),
                  scratch.runtimeCounterexampleAffectedClauses_.end()),
      scratch.runtimeCounterexampleAffectedClauses_.end());
  const std::uint64_t initialViolation = runtimeCounterexampleViolation_;
  for (PnrIndex clauseOrdinal : scratch.runtimeCounterexampleAffectedClauses_) {
    if (clauseOrdinal >= clauses.size()) {
      rollbackRuntimeCounterexampleState(scratch, initialViolation);
      return candidateError(
          "runtime-counterexample affected clause is out of range");
    }
    const FrozenNoGoodResolvedClause &clause = clauses[clauseOrdinal];
    if (clause.literalOffset > literals.size() ||
        clause.literalCount > literals.size() - clause.literalOffset) {
      rollbackRuntimeCounterexampleState(scratch, initialViolation);
      return candidateError(
          "runtime-counterexample clause literal range is invalid");
    }
    scratch.runtimeCounterexampleClauseDeltas_.push_back(
        {clauseOrdinal, runtimeCounterexampleClauseTrueCounts_[clauseOrdinal],
         runtimeCounterexampleClauseViolated_[clauseOrdinal]});
    PnrIndex trueCount = 0;
    for (PnrIndex local = 0; local < clause.literalCount; ++local) {
      const PnrIndex literalOrdinal = clause.literalOffset + local;
      scratch.runtimeCounterexampleLiteralDeltas_.push_back(
          {literalOrdinal, runtimeCounterexampleLiteralHolds_[literalOrdinal]});
      auto holds = runtimeCounterexampleLiteralHolds(
          literals[literalOrdinal], routes, scratch.tagValueViews_);
      if (!holds) {
        llvm::Error error = holds.takeError();
        rollbackRuntimeCounterexampleState(scratch, initialViolation);
        return error;
      }
      runtimeCounterexampleLiteralHolds_[literalOrdinal] = *holds;
      trueCount += *holds ? 1 : 0;
    }
    const bool oldViolated =
        runtimeCounterexampleClauseViolated_[clauseOrdinal] != 0;
    const bool violated = trueCount == clause.literalCount;
    runtimeCounterexampleClauseTrueCounts_[clauseOrdinal] = trueCount;
    runtimeCounterexampleClauseViolated_[clauseOrdinal] = violated;
    if (!oldViolated && violated) {
      if (runtimeCounterexampleViolation_ ==
          std::numeric_limits<std::uint64_t>::max()) {
        rollbackRuntimeCounterexampleState(scratch, initialViolation);
        return candidateError(
            "runtime-counterexample violation count overflows u64");
      }
      ++runtimeCounterexampleViolation_;
    } else if (oldViolated && !violated) {
      if (runtimeCounterexampleViolation_ == 0) {
        rollbackRuntimeCounterexampleState(scratch, initialViolation);
        return candidateError(
            "runtime-counterexample violation count underflows");
      }
      --runtimeCounterexampleViolation_;
    }
  }
  return llvm::Error::success();
}

void SpatialCandidateState::rollbackRuntimeCounterexampleState(
    SpatialCandidateScratch &scratch, std::uint64_t initialViolation) noexcept {
  for (const auto &delta :
       llvm::reverse(scratch.runtimeCounterexampleLiteralDeltas_))
    runtimeCounterexampleLiteralHolds_[delta.literal] = delta.oldHolds;
  for (const auto &delta :
       llvm::reverse(scratch.runtimeCounterexampleClauseDeltas_)) {
    runtimeCounterexampleClauseTrueCounts_[delta.clause] = delta.oldTrueCount;
    runtimeCounterexampleClauseViolated_[delta.clause] = delta.oldViolated;
  }
  runtimeCounterexampleViolation_ = initialViolation;
  scratch.runtimeCounterexampleLiteralDeltas_.clear();
  scratch.runtimeCounterexampleClauseDeltas_.clear();
  scratch.runtimeCounterexampleAffectedClauses_.clear();
}

llvm::Expected<SpatialCandidateRouteProjection>
SpatialCandidateState::projectVerifiedRoutes(
    llvm::ArrayRef<const RouteTreeState *> routes,
    SpatialTagAssignmentSummary *tagSummary,
    HandshakeProjectionScratch &handshakeProjectionScratch,
    std::vector<PnrIndex> *frozenCycleWitness) const {
  if (routes.size() != routeTrees_.size())
    return candidateError("projected route count does not match the candidate");
  std::uint64_t unrouted = 0;
  bool routeTerminalsCompatible = true;
  const auto logicalNets = problem_->transfers().logicalNets();
  for (PnrIndex logicalNet = 0; logicalNet < routes.size(); ++logicalNet) {
    if (!routes[logicalNet] ||
        &routes[logicalNet]->routingGraph() != &problem_->routing())
      return candidateError(
          "projected RouteTree does not belong to the candidate");
    if (usesRegisterFifo(logicalNet)) {
      if (!routes[logicalNet]->isUnrouted())
        return candidateError(
            "projected register-FIFO net also has an external route");
      continue;
    }
    const RouteTreeState &route = *routes[logicalNet];
    if (route.isRouted())
      routeTerminalsCompatible &=
          route.sourceEndpoint() == logicalNetSourceEndpoint(logicalNet);
    for (PnrIndex sink = 0; sink < logicalNets[logicalNet].sinkCount; ++sink) {
      const auto endpoint = route.sinkEndpoint(sink);
      const bool ready = sinkReady(logicalNet, sink);
      if (endpoint)
        routeTerminalsCompatible &=
            ready && *endpoint == logicalNetSinkEndpoint(logicalNet, sink);
      else if (ready)
        ++unrouted;
    }
  }

  auto routeResources = SpatialRouteResourceState::projectVerifiedRoutes(
      *problem_, routes, registerFifoTransfers_);
  if (!routeResources)
    return routeResources.takeError();
  auto physicalTiming = detail::projectSpatialPhysicalTiming(
      *problem_, routes, registerFifoTransfers_, portAttachments_,
      graphBoundaryAttachments_);
  if (!physicalTiming)
    return physicalTiming.takeError();
  SpatialRecurrenceTimingProjection recurrenceTiming = recurrenceTiming_;
  if (problem_->objectiveProgram().selectsMeasure(
          MappingMeasureKind::RecurrenceMinimumInitiationIntervalCycles)) {
    auto projectedRecurrence =
        detail::projectSpatialRecurrenceTiming(*this, routes);
    if (!projectedRecurrence)
      return projectedRecurrence.takeError();
    recurrenceTiming = std::move(*projectedRecurrence);
  }
  SpatialTagAssignmentSummary tags;
  std::vector<PnrIndex> switchFragments;
  {
    // Keep the summary and selected switch fragments after releasing the
    // tentative continuity, demands, and occupancy.
    auto projectedTags = tagAssignments_.projectVerifiedRoutes(
        routes, tagRelationNetReadiness());
    if (!projectedTags)
      return projectedTags.takeError();
    auto summary =
        projectedTags->summarizeCurrentState(/*includeDomainDetails=*/true);
    if (!summary)
      return summary.takeError();
    tags = std::move(*summary);
    auto fragmentsByDomain =
        detail::deriveSpatialTemporalSwitchHandshakeFragmentsByDomain(
            *problem_, *projectedTags->storage_);
    if (!fragmentsByDomain)
      return fragmentsByDomain.takeError();
    for (const auto &fragments : *fragmentsByDomain)
      llvm::append_range(switchFragments, fragments);
  }
  llvm::sort(switchFragments);
  switchFragments.erase(
      std::unique(switchFragments.begin(), switchFragments.end()),
      switchFragments.end());
  auto handshakeAcyclic = projectHandshakeSelections(
      *problem_, computeBindings_, portAttachments_, memoryOperationPlans_,
      registerFifoTransfers_, routes, switchFragments, handshakeProjectionScratch,
      frozenCycleWitness);
  if (!handshakeAcyclic)
    return handshakeAcyclic.takeError();
  const SpatialTagAssignmentSummary &tagFacts = tagSummary ? *tagSummary : tags;
  if (tagSummary)
    *tagSummary = std::move(tags);
  std::uint64_t hardProgressViolation = 0;
  switch (problem_->progressBasis().kind) {
  case ::loom::mapping::MappingDataflowProgressBasisKind::Acyclic:
  case ::loom::mapping::MappingDataflowProgressBasisKind::InitializedFeedback: {
    hardProgressViolation = progressState_.hardProgressViolation();
    break;
  }
  case ::loom::mapping::MappingDataflowProgressBasisKind::Cyclic:
    return candidateError(
        "cyclic Dataflow basis requires a typed progress breaker");
  }

  std::vector<llvm::ArrayRef<std::optional<llvm::APInt>>> tagValues;
  tagValues.reserve(routes.size());
  for (PnrIndex net = 0; net < routes.size(); ++net) {
    const auto begin = tagFacts.netTagValueOffsets[net];
    const auto end = tagFacts.netTagValueOffsets[net + 1];
    tagValues.push_back(
        llvm::ArrayRef(tagFacts.netTagValues).slice(begin, end - begin));
  }
  auto noGoodViolation =
      countRuntimeCounterexampleViolations(routes, tagValues);
  if (!noGoodViolation)
    return noGoodViolation.takeError();

  return SpatialCandidateRouteProjection{
      unrouted,
      routeResources->totalCapacityOveruseRaw(),
      tagFacts.residentCapacityOveruse,
      tagFacts.unassignedCount,
      tagFacts.conflictCount,
      hardProgressViolation,
      progressState_.proofDebtWitnessCount(),
      progressState_.capacityShortfall(),
      progressState_.capacityObligationRouteAnchorCount(),
      *noGoodViolation,
      routeResources->totalSelectedTraversalClaim(),
      routeResources->routeReleaseLatencyCycles(),
      routeResources->routeMinimumInitiationIntervalCycles(),
      std::move(recurrenceTiming),
      routeResources->transportBitCycleDemand(),
      physicalTiming->worstArrivalDelayQuanta,
      physicalTiming->totalNegativeSlackQuanta,
      routeTerminalsCompatible,
      *handshakeAcyclic};
}

llvm::Expected<SpatialTagAssignmentSummary>
SpatialCandidateState::summarizeCurrentTagAssignments() const {
  return tagAssignments_.summarizeCurrentState(true);
}

bool SpatialCandidateState::registerFifoTransferContributesToHandshakeCycle(
    PnrIndex logicalNet) const {
  assert(logicalNet < registerFifoTransfers_.size());
  const PnrIndex option = registerFifoTransfers_[logicalNet];
  if (option == getInvalidPnrIndex() || handshake_->acyclic())
    return false;
  assert(option < problem_->localTransfers().options().size());
  const auto optionFragments =
      localTransferFragments(problem_->handshake(), option);
  for (PnrIndex arc : handshake_->cycleWitness())
    if (handshake_->activeArcContributedBy(arc, optionFragments))
      return true;
  return false;
}

PnrIndex SpatialCandidateState::selectedHandshakeRegisterFifoCut() const {
  if (handshake_->acyclic())
    return getInvalidPnrIndex();
  for (PnrIndex logicalNet = 0; logicalNet < registerFifoTransfers_.size();
       ++logicalNet)
    if (registerFifoTransferContributesToHandshakeCycle(logicalNet))
      return logicalNet;
  return getInvalidPnrIndex();
}

llvm::Expected<SpatialTagAssignmentDelta>
SpatialCandidateState::summarizeCurrentTagAssignmentDelta(
    llvm::ArrayRef<PnrIndex> logicalNets,
    llvm::ArrayRef<PnrIndex> changedDomains) const {
  return tagAssignments_.summarizeCurrentDelta(logicalNets, changedDomains);
}

llvm::Error
SpatialCandidateState::validateLogicalNet(PnrIndex logicalNet) const {
  if (logicalNet >= problem_->transfers().logicalNets().size())
    return candidateError("logical net is out of range");
  const auto &net = problem_->transfers().logicalNets()[logicalNet];
  const std::uint32_t payloadWidth = logicalNetPayloadWidth(logicalNet);
  for (PnrIndex sink = 0; sink < net.sinkCount; ++sink) {
    const auto binding =
        problem_->transfers().logicalNetSinkBindings()[net.sinkOffset + sink];
    if (terminalPayloadWidth(binding) != payloadWidth)
      return candidateError("logical-net terminal widths disagree");
  }

  const RouteTreeState &route = *routeTrees_[logicalNet];
  if (llvm::Error error = route.verify())
    return error;
  if (route.isUnrouted())
    return llvm::Error::success();
  if (route.sourceEndpoint() != logicalNetSourceEndpoint(logicalNet))
    return candidateError(
        "route source disagrees with its selected attachment");
  for (PnrIndex sink = 0; sink < net.sinkCount; ++sink)
    if ((!supportsUnbinding_ || route.sinkEndpoint(sink)) &&
        (!sinkReady(logicalNet, sink) ||
         route.sinkEndpoint(sink) != logicalNetSinkEndpoint(logicalNet, sink)))
      return candidateError(
          "route sink disagrees with its selected attachment");
  for (const RouteTreeNode &node : route.nodeStorage()) {
    if (!node.isActive() || node.parentArc == getInvalidPnrIndex())
      continue;
    if (node.parentArc >= problem_->routing().routingArcs().size() ||
        problem_->routing().routingArcs()[node.parentArc].payloadCapacityBits <
            payloadWidth)
      return candidateError("route traversal cannot carry its payload width");
  }
  return llvm::Error::success();
}

llvm::Error SpatialCandidateState::verifyHandshakeProjection() const {
  const auto &index = problem_->handshake();
  std::vector<PnrIndex> expectedFragments(index.fragments().size(), 0);
  std::vector<PnrIndex> expectedTraversals(
      index.traversalFragmentOffsets().size() - 1, 0);
  const auto addFragments =
      [&](llvm::ArrayRef<PnrIndex> fragments) -> llvm::Error {
    for (PnrIndex fragment : fragments) {
      if (fragment >= expectedFragments.size())
        return candidateError("handshake fragment projection is out of range");
      if (llvm::Error error =
              increment(expectedFragments[fragment], 1, "handshake fragment"))
        return error;
    }
    return llvm::Error::success();
  };

  if (llvm::Error error = addFragments(index.fixedFragments()))
    return error;
  for (const SpatialComputeBindingSelection &binding : computeBindings_)
    if (llvm::Error error =
            addFragments(computePlacementFragments(index, binding.placement)))
      return error;
  for (PnrIndex plan : memoryOperationPlans_)
    if (llvm::Error error = addFragments(memoryPlanFragments(index, plan)))
      return error;
  for (PnrIndex option : portAttachments_)
    if (std::optional<PnrIndex> traversal =
            attachmentTraversal(problem_->ports(), option))
      if (llvm::Error error = increment(expectedTraversals[*traversal], 1,
                                        "handshake traversal"))
        return error;
  for (PnrIndex option : registerFifoTransfers_) {
    if (option == getInvalidPnrIndex())
      continue;
    if (option >= problem_->localTransfers().options().size())
      return candidateError("register-FIFO handshake option is out of range");
    const auto &transfer = problem_->localTransfers().options()[option];
    if (llvm::Error error = addFragments(localTransferFragments(index, option)))
      return error;
    if (transfer.writeTraversal >= expectedTraversals.size() ||
        transfer.readTraversal >= expectedTraversals.size())
      return candidateError(
          "register-FIFO handshake traversal is out of range");
    if (llvm::Error error =
            increment(expectedTraversals[transfer.writeTraversal], 1,
                      "handshake traversal"))
      return error;
    if (llvm::Error error =
            increment(expectedTraversals[transfer.readTraversal], 1,
                      "handshake traversal"))
      return error;
  }
  for (const RouteTreeStateHandle &route : routeTrees_)
    for (const RouteTreeNode &node : route->nodeStorage()) {
      if (!node.isActive() || node.parentArc == getInvalidPnrIndex())
        continue;
      const PnrIndex traversal =
          problem_->routing().routingArcs()[node.parentArc].traversal;
      if (llvm::Error error = increment(expectedTraversals[traversal], 1,
                                        "handshake traversal"))
        return error;
    }

  const auto traversalOffsets = index.traversalFragmentOffsets();
  for (PnrIndex traversal = 0; traversal < expectedTraversals.size();
       ++traversal) {
    if (expectedTraversals[traversal] == 0)
      continue;
    if (llvm::Error error = addFragments(index.traversalFragments().slice(
            traversalOffsets[traversal],
            traversalOffsets[traversal + 1] - traversalOffsets[traversal])))
      return error;
  }
  for (const auto &group : index.allTraversalGroups()) {
    bool active = true;
    for (PnrIndex traversal : index.allTraversalGroupWitnesses().slice(
             group.witnessOffset, group.witnessCount))
      active &= expectedTraversals[traversal] != 0;
    if (active)
      if (llvm::Error error =
              addFragments(llvm::ArrayRef<PnrIndex>(&group.fragment, 1)))
        return error;
  }
  std::vector<const RouteTreeState *> rawRoutes;
  rawRoutes.reserve(routeTrees_.size());
  for (const RouteTreeStateHandle &route : routeTrees_)
    rawRoutes.push_back(route.get());
  const auto tagValues = tagValueViews(tagAssignments_, rawRoutes.size());
  auto switchFragments = detail::deriveSpatialTemporalSwitchHandshakeFragments(
      *problem_, rawRoutes, tagValues);
  if (!switchFragments)
    return switchFragments.takeError();
  if (llvm::Error error = addFragments(*switchFragments))
    return error;

  if (llvm::Error error = handshake_->verify())
    return error;
  for (PnrIndex fragment = 0; fragment < expectedFragments.size(); ++fragment)
    if (handshake_->fragmentRefcount(fragment) != expectedFragments[fragment])
      return candidateError(
          "selected handshake fragments diverge from candidate decisions");
  for (PnrIndex traversal = 0; traversal < expectedTraversals.size();
       ++traversal)
    if (handshake_->traversalRefcount(traversal) !=
        expectedTraversals[traversal])
      return candidateError(
          "selected handshake traversals diverge from candidate decisions");
  return llvm::Error::success();
}

llvm::Expected<std::uint64_t>
SpatialCandidateState::recomputeAtomicCapacityOveruse() const {
  const auto compute = problem_->capacity().computeInstructionContextOveruse();
  const auto memory = problem_->capacity().memoryOperationPlanOveruse();
  const auto dispatch = problem_->capacity().memoryDispatchOptionOveruse();
  const auto dispatchPatterns =
      problem_->capacity().memoryDispatchOptionPatterns();
  std::uint64_t total = 0;
  for (const SpatialComputeBindingSelection &binding : computeBindings_) {
    if (supportsUnbinding_ &&
        binding.instructionContext == getInvalidPnrIndex())
      continue;
    if (binding.instructionContext >= compute.size())
      return candidateError(
          "compute binding has no capacity-envelope projection");
    if (compute[binding.instructionContext] >
        std::numeric_limits<std::uint64_t>::max() - total)
      return candidateError("capacity overuse total overflows u64");
    total += compute[binding.instructionContext];
  }
  for (PnrIndex plan : memoryOperationPlans_) {
    if (supportsUnbinding_ && plan == getInvalidPnrIndex())
      continue;
    if (plan >= memory.size())
      return candidateError(
          "memory operation plan has no capacity-envelope projection");
    if (memory[plan] > std::numeric_limits<std::uint64_t>::max() - total)
      return candidateError("capacity overuse total overflows u64");
    total += memory[plan];
  }
  llvm::DenseSet<std::pair<PnrIndex, PnrIndex>> servicePatterns;
  servicePatterns.reserve(memoryUseDispatches_.size() * 2);
  for (PnrIndex use = 0; use < memoryUseDispatches_.size(); ++use) {
    const PnrIndex option = memoryUseDispatches_[use];
    if (supportsUnbinding_ && option == getInvalidPnrIndex())
      continue;
    if (option >= dispatch.size())
      return candidateError(
          "memory dispatch has no capacity-envelope projection");
    if (option >= dispatchPatterns.size())
      return candidateError("memory dispatch has no UsePattern projection");
    const PnrIndex pattern = dispatchPatterns[option];
    if (pattern == getInvalidPnrIndex())
      continue;
    if (use >= problem_->memory().rootedUseServiceGroups().size())
      return candidateError(
          "memory dispatch has no service-use group projection");
    const PnrIndex group = problem_->memory().rootedUseServiceGroups()[use];
    if (group == getInvalidPnrIndex())
      return candidateError(
          "memory service UsePattern has no owner-derived group");
    if (!servicePatterns.insert({group, pattern}).second)
      continue;
    if (dispatch[option] > std::numeric_limits<std::uint64_t>::max() - total)
      return candidateError("capacity overuse total overflows u64");
    total += dispatch[option];
  }
  llvm::DenseSet<std::pair<PnrIndex, PnrIndex>> providerBindings;
  providerBindings.reserve(memoryExposureSelections_.size() * 2);
  std::vector<std::uint64_t> providerCounts(
      problem_->memory().exposureProviders().size(), 0);
  for (PnrIndex exposure = 0; exposure < memoryExposureSelections_.size();
       ++exposure) {
    const PnrIndex option = memoryExposureSelections_[exposure];
    if (supportsUnbinding_ && option == getInvalidPnrIndex())
      continue;
    if (option >= problem_->memory().exposureOptions().size())
      return candidateError("memory exposure option is out of range");
    const PnrIndex provider =
        problem_->memory().exposureOptions()[option].provider;
    if (provider >= providerCounts.size())
      return candidateError("memory exposure provider is out of range");
    const auto key = std::make_pair(
        problem_->memory().exposures()[exposure].logicalBinding, provider);
    if (providerBindings.insert(key).second)
      ++providerCounts[provider];
  }
  for (PnrIndex provider = 0; provider < providerCounts.size(); ++provider) {
    const std::uint64_t capacity =
        problem_->memory().exposureProviders()[provider].maxExposedBindings;
    const std::uint64_t overuse = providerCounts[provider] > capacity
                                      ? providerCounts[provider] - capacity
                                      : 0;
    if (overuse > std::numeric_limits<std::uint64_t>::max() - total)
      return candidateError("capacity overuse total overflows u64");
    total += overuse;
  }
  return total;
}

std::uint64_t SpatialCandidateState::retainedRoutingStorageBytes() const {
  std::uint64_t bytes = 0;
  const auto add = [&](std::uint64_t amount) {
    bytes +=
        std::min(amount, std::numeric_limits<std::uint64_t>::max() - bytes);
  };
  const auto addVector = [&]<typename T>(const std::vector<T> &values) {
    add(values.capacity() * sizeof(T));
  };
  add(routeResources_.retainedStorageBytes());
  add(tagAssignments_.retainedStorageBytes());
  add(progressState_.retainedStorageBytes());
  add(handshake_->materializationStatistics().retainedBytes);
  addVector(routeTrees_);
  for (const auto &tree : routeTrees_) {
    add(sizeof(*tree));
    addVector(tree->sinkBindings_);
    addVector(tree->nodes_);
    addVector(tree->freeSlots_);
    addVector(tree->endpointSlots_);
  }
  addVector(switchHandshakeFragmentsByDomain_);
  for (const auto &fragments : switchHandshakeFragmentsByDomain_)
    addVector(fragments);
  return bytes;
}

llvm::Error SpatialCandidateState::verifyCachedState() const {
  if (activeTransaction_)
    return candidateError("cannot verify cached state during a move");
  if (!problem_ || !handshake_ ||
      computeBindings_.size() !=
          problem_->realizations().computeRealizations().size() ||
      memoryBindings_.size() !=
          problem_->realizations().memoryRealizations().size() ||
      bindingRelationChoices_.size() !=
          problem_->bindingRelations().decisionCount() ||
      portAttachments_.size() != problem_->ports().portDemands().size() ||
      graphBoundaryAttachments_.size() !=
          problem_->ports().graphBoundaries().size() ||
      memoryOperationPlans_.size() !=
          problem_->realizations().memoryActors().size() ||
      logicalMemoryBindings_.size() !=
          problem_->memory().logicalBindings().size() ||
      memoryUseDispatches_.size() != problem_->memory().rootedUses().size() ||
      memoryExposureSelections_.size() !=
          problem_->memory().exposures().size() ||
      registerFifoTransfers_.size() !=
          problem_->transfers().logicalNets().size() ||
      routeTrees_.size() != problem_->transfers().logicalNets().size() ||
      runtimeCounterexampleLiteralHolds_.size() !=
          problem_->constraints().resolvedNoGoodLiterals().size() ||
      runtimeCounterexampleClauseTrueCounts_.size() !=
          problem_->constraints().resolvedNoGoods().size() ||
      runtimeCounterexampleClauseViolated_.size() !=
          problem_->constraints().resolvedNoGoods().size())
    return candidateError("candidate shape does not match its frozen problem");
  std::uint64_t cachedCounterexampleViolations = 0;
  const auto noGoodClauses = problem_->constraints().resolvedNoGoods();
  for (PnrIndex clauseOrdinal = 0; clauseOrdinal < noGoodClauses.size();
       ++clauseOrdinal) {
    const FrozenNoGoodResolvedClause &clause = noGoodClauses[clauseOrdinal];
    if (clause.literalOffset > runtimeCounterexampleLiteralHolds_.size() ||
        clause.literalCount >
            runtimeCounterexampleLiteralHolds_.size() - clause.literalOffset)
      return candidateError(
          "cached runtime-counterexample clause range is invalid");
    PnrIndex trueCount = 0;
    for (std::uint8_t holds :
         llvm::ArrayRef(runtimeCounterexampleLiteralHolds_)
             .slice(clause.literalOffset, clause.literalCount))
      trueCount += holds != 0 ? 1 : 0;
    const bool violated = trueCount == clause.literalCount;
    if (runtimeCounterexampleClauseTrueCounts_[clauseOrdinal] != trueCount ||
        (runtimeCounterexampleClauseViolated_[clauseOrdinal] != 0) != violated)
      return candidateError(
          "runtime-counterexample clause cache is internally inconsistent");
    cachedCounterexampleViolations += violated ? 1 : 0;
  }
  if (cachedCounterexampleViolations != runtimeCounterexampleViolation_)
    return candidateError(
        "runtime-counterexample violation total is internally inconsistent");
  for (const RouteTreeStateHandle &route : routeTrees_) {
    if (!route || &route->routingGraph() != &problem_->routing())
      return candidateError("RouteTree is bound to a foreign routing graph");
    if (llvm::Error error = route->verify())
      return error;
  }
  if (llvm::Error error = handshake_->verifyCachedState())
    return error;
  if (&handshake_->index() != &problem_->handshake())
    return candidateError("handshake state is bound to a foreign problem");
  if (switchHandshakeFragmentsValid_) {
    auto fragmentsByDomain =
        detail::deriveSpatialTemporalSwitchHandshakeFragmentsByDomain(
            *problem_, *tagAssignments_.storage_);
    if (!fragmentsByDomain)
      return fragmentsByDomain.takeError();
    if (*fragmentsByDomain != switchHandshakeFragmentsByDomain_)
      return candidateError(
          "switch-handshake domain fragments diverged from their cold "
          "projection");
    std::vector<PnrIndex> flatFragments;
    for (const auto &fragments : *fragmentsByDomain)
      flatFragments.insert(flatFragments.end(), fragments.begin(),
                           fragments.end());
    llvm::sort(flatFragments);
    if (std::adjacent_find(flatFragments.begin(), flatFragments.end()) !=
        flatFragments.end())
      return candidateError(
          "switch handshake fragment belongs to multiple match domains");
  }
  return progressState_.verifyCachedState(*this);
}

std::optional<std::uint64_t>
loom::pnr::detail::spatialCandidateVerificationScratchBound(
    const FrozenSpatialPnrProblem &problem) {
  const auto &routing = problem.routing();
  const auto &progress = problem.progressIndex();
  const auto traversals = routing.traversals();
  const auto owners = progress.finiteBufferOwners();
  const auto nets = problem.transfers().logicalNets();
  const std::uint64_t claims = routing.routeClaims().size();
  const std::uint64_t endpoints = routing.routingEndpoints().size();
  const auto pathLimit = llvm::checkedAddUnsigned(endpoints, UINT64_C(1));
  if (!pathLimit)
    return std::nullopt;

  std::optional<std::uint64_t> bytes = 0;
  const auto charge = [&](std::optional<std::uint64_t> count,
                          std::uint64_t width) {
    const auto term =
        count ? llvm::checkedMulUnsigned(*count, width) : std::nullopt;
    bytes =
        bytes && term ? llvm::checkedAddUnsigned(*bytes, *term) : std::nullopt;
  };
  // Sparse row counts below include the minimum table and both bucket
  // allocations on growth. Each bucket carries two indexes and a used bit.
  constexpr std::uint64_t index = sizeof(PnrIndex);
  const auto chargeRefcounts = [&](std::uint64_t entries) {
    if (entries != 0) {
      charge(64, 2 * index + 1);
      charge(entries, 5 * (2 * index + 1));
    }
  };
  // Route verification keeps the frozen interval tables and the cross-net
  // aggregates, with one claim bit row and two reusable sparse rows.
  charge(traversals.size(),
         sizeof(std::uint32_t) + index + sizeof(std::uint64_t));
  charge(claims, index);
  charge(problem.resources().capacityDimensions().size(),
         sizeof(std::uint64_t));
  if (!nets.empty()) {
    charge(llvm::divideCeil(claims, 64), sizeof(std::uint64_t));
    const auto selected = std::min<std::uint64_t>(
        traversals.size(), std::max(endpoints, UINT64_C(2)));
    std::uint64_t maxClaimsPerTraversal = 0;
    for (const auto &traversal : traversals)
      maxClaimsPerTraversal = std::max<std::uint64_t>(
          maxClaimsPerTraversal, traversal.routeClaimCount);
    chargeRefcounts(selected);
    const auto selectedClaims =
        llvm::checkedMulUnsigned(selected, maxClaimsPerTraversal);
    chargeRefcounts(selectedClaims ? std::min(claims, *selectedClaims)
                                   : claims);
    charge(2, sizeof(llvm::DenseMap<PnrIndex, PnrIndex>));
  }
  const auto routeResources = bytes;

  std::uint64_t virtualTraversals = 0;
  for (PnrIndex owner : progress.traversalOwnerOrdinals())
    if (owner != getInvalidPnrIndex() &&
        progress.ownerQueueDisciplines()[owner] ==
            ::fabric::FifoQueueDiscipline::PerTagVirtualChannel)
      ++virtualTraversals;
  const auto virtualPerPath = std::min(*pathLimit, virtualTraversals);
  std::uint64_t maxSinks = 0;
  for (const auto &net : nets)
    maxSinks = std::max<std::uint64_t>(maxSinks, net.sinkCount);

  // Cached verification uses counters indexed by the live owner and queue
  // class ordinals. Each class has at least one originating channel mention.
  bytes = 0;
  charge(owners.size(),
         4 * sizeof(std::uint64_t) + sizeof(std::size_t) + index);
  charge(1, sizeof(std::size_t));
  charge(llvm::checkedMulUnsigned(
             std::uint64_t{problem.transfers().logicalNetSinkBindings().size()},
             virtualPerPath),
         index);
  const auto cachedProgress = bytes;

  // The cold traversal scan holds one owner-refcount row and one global
  // traversal count per traversal. Capacity proof input is rebuilt for one
  // net and one of its channels, including vector growth and wide tag words.
  bytes = 0;
  charge(traversals.size(), index);
  chargeRefcounts(std::min<std::uint64_t>(
      owners.size(),
      llvm::checkedAddUnsigned(endpoints, maxSinks).value_or(UINT64_MAX)));
  charge(owners.size(), 2 * sizeof(std::uint64_t) + 2);
  charge(owners.size(), 4 * sizeof(SpatialProgressOwnerCapacityUse) + 240);
  charge(*pathLimit, 4 * index + 1);
  if (virtualPerPath != 0) {
    std::uint64_t maxTagWidth = 0;
    for (const auto &endpoint : routing.routingEndpoints())
      if (endpoint.dataPath.kind == ::fabric::DataPathKind::BitsTag)
        maxTagWidth = std::max<std::uint64_t>(maxTagWidth,
                                              endpoint.dataPath.tagWidthBits);
    const auto tagBytes =
        llvm::divideCeil(maxTagWidth, 64) * sizeof(std::uint64_t);
    charge(llvm::checkedMulUnsigned(maxSinks, virtualPerPath),
           4 * (sizeof(llvm::APInt) + tagBytes));
    charge(virtualPerPath, 4 * (sizeof(llvm::APInt) + tagBytes));
  }
  charge(1, 4096);
  if (!routeResources || !cachedProgress || !bytes)
    return std::nullopt;
  return std::max({*routeResources, *cachedProgress, *bytes});
}

llvm::Error SpatialCandidateState::verify() const {
  if (llvm::Error error = verifyCachedState())
    return error;
  for (PnrIndex index = 0; index < computeBindings_.size(); ++index)
    if (llvm::Error error = validateComputeBinding(index))
      return error;
  for (PnrIndex index = 0; index < memoryBindings_.size(); ++index)
    if (llvm::Error error = validateMemoryBinding(index))
      return error;
  if (llvm::Error error = verifyBindingRelations())
    return error;
  for (PnrIndex index = 0; index < portAttachments_.size(); ++index)
    if (llvm::Error error = validatePortAttachment(index))
      return error;
  for (PnrIndex index = 0; index < graphBoundaryAttachments_.size(); ++index)
    if (llvm::Error error = validateGraphBoundaryAttachment(index))
      return error;
  for (PnrIndex index = 0; index < memoryOperationPlans_.size(); ++index)
    if (llvm::Error error = validateMemoryOperationPlan(index))
      return error;
  if (llvm::Error error = verifyMemorySelections())
    return error;
  if (llvm::Error error = problem_->memoryConstraints().verify(
          logicalMemoryBindings_, supportsUnbinding_))
    return error;
  if (llvm::Error error = verifyRegisterFifoTransfers())
    return error;
  for (PnrIndex index = 0; index < routeTrees_.size(); ++index)
    if (llvm::Error error = validateLogicalNet(index))
      return error;
  detail::SpatialRouteConstraintScratch routeConstraints;
  if (llvm::Error error = routeConstraints.prepare(*problem_))
    return error;
  if (llvm::Error error = routeConstraints.verifyAll(*this))
    return error;
  if (unroutedObligationCount_ != countReadyUnroutedObligations())
    return candidateError(
        "unrouted obligation count diverges from RouteTree state");
  auto expectedCapacityOveruse = recomputeAtomicCapacityOveruse();
  if (!expectedCapacityOveruse)
    return expectedCapacityOveruse.takeError();
  if (atomicCapacityOveruse_ != *expectedCapacityOveruse)
    return candidateError(
        "capacity overuse diverges from selected resource envelopes");
  auto expectedSchedulePressure = detail::measureStaticSchedulePressure(*this);
  if (!expectedSchedulePressure)
    return expectedSchedulePressure.takeError();
  if (staticSchedulePressure_ != *expectedSchedulePressure)
    return candidateError(
        "static schedule pressure diverges from selected bindings");
  auto expectedOperandIngressPressure = measureReadyOperandIngressPressure();
  if (!expectedOperandIngressPressure)
    return expectedOperandIngressPressure.takeError();
  if (sharedOperandIngressPressure_ != *expectedOperandIngressPressure)
    return candidateError(
        "shared operand ingress pressure diverges from selected attachments");
  if (llvm::Error error = verifyResourceTimeEnvelopeSelections())
    return error;
  if (llvm::Error error =
          routeResources_.verify(routeTrees_, registerFifoTransfers_))
    return error;
  if (llvm::Error error = progressState_.verify(*this))
    return error;
  std::vector<const RouteTreeState *> routes;
  routes.reserve(routeTrees_.size());
  for (const RouteTreeStateHandle &route : routeTrees_)
    routes.push_back(route.get());
  const auto noGoodClauses = problem_->constraints().resolvedNoGoods();
  const auto noGoodLiterals = problem_->constraints().resolvedNoGoodLiterals();
  const auto noGoodTagValues = tagValueViews(tagAssignments_, routes.size());
  std::uint64_t coldCounterexampleViolations = 0;
  for (PnrIndex clauseOrdinal = 0; clauseOrdinal < noGoodClauses.size();
       ++clauseOrdinal) {
    const FrozenNoGoodResolvedClause &clause = noGoodClauses[clauseOrdinal];
    PnrIndex trueCount = 0;
    for (PnrIndex local = 0; local < clause.literalCount; ++local) {
      const PnrIndex literalOrdinal = clause.literalOffset + local;
      auto holds = runtimeCounterexampleLiteralHolds(
          noGoodLiterals[literalOrdinal], routes, noGoodTagValues);
      if (!holds)
        return holds.takeError();
      if (runtimeCounterexampleLiteralHolds_[literalOrdinal] != *holds)
        return candidateError(
            "runtime-counterexample literal cache diverges from cold state");
      trueCount += *holds ? 1 : 0;
    }
    const bool violated = trueCount == clause.literalCount;
    if (runtimeCounterexampleClauseTrueCounts_[clauseOrdinal] != trueCount ||
        (runtimeCounterexampleClauseViolated_[clauseOrdinal] != 0) != violated)
      return candidateError(
          "runtime-counterexample clause cache diverges from cold state");
    coldCounterexampleViolations += violated ? 1 : 0;
  }
  if (coldCounterexampleViolations != runtimeCounterexampleViolation_)
    return candidateError(
        "runtime-counterexample violation cache diverges from cold state");
  std::vector<std::uint64_t> expectedNetWorstArrivals;
  std::vector<std::uint64_t> expectedNetNegativeSlacks;
  auto physicalTiming = detail::projectSpatialPhysicalTiming(
      *problem_, routes, registerFifoTransfers_, portAttachments_,
      graphBoundaryAttachments_, &expectedNetWorstArrivals,
      &expectedNetNegativeSlacks);
  if (!physicalTiming)
    return physicalTiming.takeError();
  if (expectedNetWorstArrivals != logicalNetWorstArrivalDelayQuanta_ ||
      expectedNetNegativeSlacks != logicalNetNegativeSlackQuanta_ ||
      physicalTiming->worstArrivalDelayQuanta !=
          worstRouteArrivalDelayQuanta_ ||
      physicalTiming->totalNegativeSlackQuanta !=
          totalRouteNegativeSlackQuanta_)
    return candidateError(
        "cached physical timing diverges from selected routes");
  if (problem_->objectiveProgram().selectsMeasure(
          MappingMeasureKind::RecurrenceMinimumInitiationIntervalCycles)) {
    auto recurrenceTiming =
        detail::projectSpatialRecurrenceTiming(*this, routes);
    if (!recurrenceTiming)
      return recurrenceTiming.takeError();
    if (!(*recurrenceTiming == recurrenceTiming_))
      return candidateError(
          "cached recurrence timing diverges from selected Mapping");
  }
  if (llvm::Error error = tagAssignments_.verify(routeTrees_))
    return error;
  return verifyHandshakeProjection();
}

llvm::Expected<SpatialMoveTransaction>
SpatialCandidateState::beginMove(SpatialCandidateScratch &scratch) & {
  if (activeTransaction_)
    return candidateError("candidate already has an active move");
  if (scratch.activeTransaction_)
    return candidateError("scratch already has an active move");
  if (scratch.preparedProblem_ != problem_.get())
    return candidateError(
        "scratch was prepared for a different frozen problem");
  if (scratch.computeJournalMarks_.size() != computeBindings_.size() ||
      scratch.memoryJournalMarks_.size() != memoryBindings_.size() ||
      scratch.portJournalMarks_.size() != portAttachments_.size() ||
      scratch.boundaryJournalMarks_.size() !=
          graphBoundaryAttachments_.size() ||
      scratch.memoryPlanJournalMarks_.size() != memoryOperationPlans_.size() ||
      scratch.logicalMemoryJournalMarks_.size() !=
          logicalMemoryBindings_.size() ||
      scratch.memoryDispatchJournalMarks_.size() !=
          memoryUseDispatches_.size() ||
      scratch.memoryExposureJournalMarks_.size() !=
          memoryExposureSelections_.size() ||
      scratch.routeTransactions_.size() != routeTrees_.size() ||
      scratch.progressTerminalActive_.size() != routeTrees_.size() ||
      scratch.traversalDeltaMarks_.size() !=
          problem_->routing().traversals().size() ||
      scratch.affectedBindingRelationMarks_.size() !=
          problem_->bindingRelations().relations().relations().size() ||
      !scratch.routeConstraintScratch_)
    return candidateError("scratch was not prepared for this candidate");

  scratch.beginTransaction();
  auto handshakeTransaction = handshake_->beginTransaction(
      scratch.handshakeScratch_, &scratch.handshakeProjectionScratch_);
  if (!handshakeTransaction)
    return handshakeTransaction.takeError();
  scratch.handshakeTransaction_.emplace(std::move(*handshakeTransaction));
  return SpatialMoveTransaction(shared_from_this(), scratch);
}
