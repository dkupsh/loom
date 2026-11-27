#include "PnR/SpatialCandidateState.h"

#include "SpatialBindingRelationModel.h"
#include "SpatialCandidateStateInternal.h"
#include "SpatialMemoryConstraintModel.h"
#include "SpatialOperandArrival.h"
#include "SpatialRecurrenceTimingInternal.h"
#include "SpatialRouteConstraintModel.h"
#include "SpatialSwitchHandshakeProjection.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace loom::pnr {
namespace {

using detail::candidateError;

template <typename T> std::size_t retainedBytes(const std::vector<T> &values) {
  return values.capacity() * sizeof(T);
}

void advanceEpoch(std::uint64_t &epoch,
                  llvm::ArrayRef<std::vector<std::uint64_t> *> marks) {
  if (++epoch != 0)
    return;
  for (std::vector<std::uint64_t> *values : marks)
    std::fill(values->begin(), values->end(), 0);
  epoch = 1;
}

} // namespace

SpatialCandidateScratch::~SpatialCandidateScratch() {
  if (activeTransaction_)
    activeTransaction_->rollback();
}

SpatialCandidateScratch::SpatialCandidateScratch() = default;

llvm::Error
SpatialCandidateScratch::prepare(const FrozenSpatialPnrProblem &problem) {
  if (activeTransaction_)
    return candidateError("cannot prepare scratch during a move");
  preparedProblem_ = nullptr;

  if (problem.objectiveProgram().selectsMeasure(
          MappingMeasureKind::OperandArrivalMismatchCycles)) {
    if (!operandArrivalScratch_)
      operandArrivalScratch_ =
          std::make_unique<detail::OperandArrivalScratch>();
    operandArrivalScratch_->prepare(
        problem.recurrenceTiming().operandArrivalGraph());
  } else {
    operandArrivalScratch_.reset();
  }

  const std::size_t netCount = problem.transfers().logicalNets().size();
  routeTransactions_.clear();
  routeTransactions_.reserve(netCount);
  routeScratch_.clear();
  routeScratch_.reserve(netCount);
  for (std::size_t net = 0; net < netCount; ++net) {
    routeTransactions_.emplace_back(std::nullopt);
    routeScratch_.push_back(std::make_unique<RouteTreeTransactionScratch>());
  }
  if (llvm::Error error = tagScratch_.prepare(problem))
    return error;
  if (detail::hasSpatialTemporalSwitchHandshakeDomain(problem)) {
    if (!switchProjectionScratch_)
      switchProjectionScratch_ =
          std::make_unique<detail::SpatialSwitchHandshakeProjectionScratch>();
    if (llvm::Error error = switchProjectionScratch_->prepare(problem))
      return error;
  }
  if (llvm::Error error = handshakeScratch_.prepare(problem.handshake()))
    return error;
  if (llvm::Error error =
          handshakeProjectionScratch_.prepare(problem.handshake()))
    return error;
  if (!routeConstraintScratch_)
    routeConstraintScratch_ =
        std::make_unique<detail::SpatialRouteConstraintScratch>();
  if (llvm::Error error = routeConstraintScratch_->prepare(problem))
    return error;
  if (!memoryConstraintScratch_)
    memoryConstraintScratch_ =
        std::make_unique<detail::SpatialMemoryConstraintScratch>();
  if (llvm::Error error =
          problem.memoryConstraints().prepareScratch(*memoryConstraintScratch_))
    return error;

  const auto &realizations = problem.realizations();
  const auto &ports = problem.ports();
  const std::size_t computeCount = realizations.computeRealizations().size();
  const std::size_t memoryCount = realizations.memoryRealizations().size();
  const std::size_t portCount = ports.portDemands().size();
  const std::size_t boundaryCount = ports.graphBoundaries().size();
  const std::size_t memoryPlanCount = realizations.memoryActors().size();
  const std::size_t logicalMemoryCount =
      problem.memory().logicalBindings().size();
  const std::size_t memoryDispatchCount = problem.memory().rootedUses().size();
  const std::size_t memoryServiceGroupCount =
      problem.memory().serviceUseGroups().size();
  const std::size_t memoryExposureCount = problem.memory().exposures().size();
  const std::size_t traversalCount = problem.routing().traversals().size();
  const std::size_t noGoodClauseCount =
      problem.constraints().resolvedNoGoods().size();
  const std::size_t noGoodLiteralCount =
      problem.constraints().resolvedNoGoodLiterals().size();
  const std::size_t tagDomainCount =
      problem.routing().tagContinuity().matchDomains().size();
  const std::size_t bindingRelationCount =
      problem.bindingRelations().relations().relations().size();

  computeJournalMarks_.assign(computeCount, 0);
  memoryJournalMarks_.assign(memoryCount, 0);
  portJournalMarks_.assign(portCount, 0);
  boundaryJournalMarks_.assign(boundaryCount, 0);
  memoryPlanJournalMarks_.assign(memoryPlanCount, 0);
  logicalMemoryJournalMarks_.assign(logicalMemoryCount, 0);
  memoryDispatchJournalMarks_.assign(memoryDispatchCount, 0);
  memoryExposureJournalMarks_.assign(memoryExposureCount, 0);
  registerFifoTransferJournalMarks_.assign(netCount, 0);
  decisionDeltas_.clear();
  decisionDeltas_.reserve(computeCount + memoryCount + portCount +
                          boundaryCount + memoryPlanCount + logicalMemoryCount +
                          memoryDispatchCount + memoryExposureCount + netCount);

  affectedComputeMarks_.assign(computeCount, 0);
  affectedMemoryMarks_.assign(memoryCount, 0);
  affectedPortMarks_.assign(portCount, 0);
  affectedBoundaryMarks_.assign(boundaryCount, 0);
  affectedMemoryPlanMarks_.assign(memoryPlanCount, 0);
  affectedLogicalMemoryMarks_.assign(logicalMemoryCount, 0);
  affectedMemoryDispatchMarks_.assign(memoryDispatchCount, 0);
  affectedMemoryServiceGroupMarks_.assign(memoryServiceGroupCount, 0);
  affectedMemoryExposureMarks_.assign(memoryExposureCount, 0);
  affectedNetMarks_.assign(netCount, 0);
  affectedBindingRelationMarks_.assign(bindingRelationCount, 0);
  affectedComputes_.reserve(computeCount);
  affectedMemories_.reserve(memoryCount);
  affectedPorts_.reserve(portCount);
  affectedBoundaries_.reserve(boundaryCount);
  affectedMemoryPlans_.reserve(memoryPlanCount);
  affectedLogicalMemories_.reserve(logicalMemoryCount);
  affectedMemoryDispatches_.reserve(memoryDispatchCount);
  affectedMemoryServiceGroups_.reserve(memoryServiceGroupCount);
  affectedMemoryExposures_.reserve(memoryExposureCount);
  affectedNets_.reserve(netCount);
  affectedBindingRelations_.reserve(bindingRelationCount);

  touchedRoutes_.reserve(netCount);
  routeViews_.reserve(netCount);
  tagValueViews_.reserve(netCount);
  physicalTimingChangedNets_.reserve(netCount);
  physicalTimingOldWorstArrivals_.reserve(netCount);
  physicalTimingOldNegativeSlacks_.reserve(netCount);
  physicalTimingRouteNodeArrivals_.reserve(
      problem.routing().routingEndpoints().size());
  physicalTimingRouteNodeWorklist_.reserve(
      problem.routing().routingEndpoints().size());
  tagProjectionLogicalNets_.clear();
  tagProjectionLogicalNets_.reserve(netCount);
  tagProjectionDomains_.clear();
  tagProjectionDomains_.reserve(tagDomainCount);
  changedSwitchHandshakeDomains_.clear();
  changedSwitchHandshakeDomains_.reserve(tagDomainCount);
  newSwitchHandshakeDomainFragments_.clear();
  newSwitchHandshakeDomainFragments_.resize(tagDomainCount);
  removedSwitchHandshakeFragments_.clear();
  addedSwitchHandshakeFragments_.clear();
  if (switchProjectionScratch_ &&
      detail::hasSpatialTemporalSwitchHandshakeDomain(problem))
    if (llvm::Error error = switchProjectionScratch_->prepareFragmentStorage(
            newSwitchHandshakeDomainFragments_,
            removedSwitchHandshakeFragments_, addedSwitchHandshakeFragments_))
      return error;
  traversalDeltaMarks_.assign(traversalCount, 0);
  traversalRemoved_.assign(traversalCount, 0);
  traversalAdded_.assign(traversalCount, 0);
  touchedTraversals_.reserve(traversalCount);
  progressRecordedRouteDeltaCounts_.assign(netCount, 0);
  progressRecordedRouteDeltaEpochs_.assign(netCount, 0);
  progressTerminalActive_.assign(netCount, 0);
  progressTraversalDeltas_.clear();
  progressTraversalDeltas_.reserve(traversalCount);
  progressDirtyNetMarks_.assign(netCount, 0);
  progressDirtyNets_.clear();
  progressDirtyNets_.reserve(netCount);
  progressDependencyJournalMarks_.assign(netCount, 0);
  progressDependencyDeltas_.clear();
  progressDependencyDeltas_.reserve(netCount);
  runtimeCounterexampleAffectedClauses_.clear();
  runtimeCounterexampleAffectedClauses_.reserve(noGoodClauseCount);
  runtimeCounterexampleLiteralDeltas_.clear();
  runtimeCounterexampleLiteralDeltas_.reserve(noGoodLiteralCount);
  runtimeCounterexampleClauseDeltas_.clear();
  runtimeCounterexampleClauseDeltas_.reserve(noGoodClauseCount);

  decisionEpoch_ = 0;
  affectedEpoch_ = 0;
  traversalEpoch_ = 0;
  progressRecordedRouteDeltaEpoch_ = 0;
  preparedProblem_ = &problem;
  resetTransaction();
  return llvm::Error::success();
}

std::size_t SpatialCandidateScratch::retainedStorageBytes() const {
  std::size_t bytes =
      retainedBytes(routeScratch_) + retainedBytes(routeTransactions_) +
      (operandArrivalScratch_
           ? sizeof(*operandArrivalScratch_) +
                 operandArrivalScratch_->retainedStorageBytes()
           : 0) +
      tagScratch_.retainedStorageBytes() +
      handshakeScratch_.retainedStorageBytes() +
      handshakeProjectionScratch_.retainedStorageBytes() +
      (switchProjectionScratch_
           ? switchProjectionScratch_->retainedStorageBytes()
           : 0) +
      (routeConstraintScratch_ ? routeConstraintScratch_->retainedStorageBytes()
                               : 0) +
      (memoryConstraintScratch_
           ? memoryConstraintScratch_->retainedStorageBytes()
           : 0);
  for (const auto &scratch : routeScratch_)
    bytes += scratch->retainedStorageBytes();
  bytes +=
      retainedBytes(computeJournalMarks_) + retainedBytes(memoryJournalMarks_) +
      retainedBytes(portJournalMarks_) + retainedBytes(boundaryJournalMarks_) +
      retainedBytes(memoryPlanJournalMarks_) +
      retainedBytes(logicalMemoryJournalMarks_) +
      retainedBytes(memoryDispatchJournalMarks_) +
      retainedBytes(memoryExposureJournalMarks_) +
      retainedBytes(registerFifoTransferJournalMarks_) +
      retainedBytes(decisionDeltas_) + retainedBytes(affectedComputeMarks_) +
      retainedBytes(affectedMemoryMarks_) + retainedBytes(affectedPortMarks_) +
      retainedBytes(affectedBoundaryMarks_) +
      retainedBytes(affectedMemoryPlanMarks_) +
      retainedBytes(affectedLogicalMemoryMarks_) +
      retainedBytes(affectedMemoryDispatchMarks_) +
      retainedBytes(affectedMemoryServiceGroupMarks_) +
      retainedBytes(affectedMemoryExposureMarks_) +
      retainedBytes(affectedNetMarks_) +
      retainedBytes(affectedBindingRelationMarks_) +
      retainedBytes(affectedComputes_) + retainedBytes(affectedMemories_) +
      retainedBytes(affectedPorts_) + retainedBytes(affectedBoundaries_) +
      retainedBytes(affectedMemoryPlans_) + retainedBytes(affectedNets_) +
      retainedBytes(affectedLogicalMemories_) +
      retainedBytes(affectedMemoryDispatches_) +
      retainedBytes(affectedMemoryServiceGroups_) +
      retainedBytes(affectedMemoryExposures_) +
      retainedBytes(affectedBindingRelations_) + retainedBytes(touchedRoutes_) +
      retainedBytes(routeViews_) + retainedBytes(tagValueViews_) +
      retainedBytes(physicalTimingChangedNets_) +
      retainedBytes(physicalTimingOldWorstArrivals_) +
      retainedBytes(physicalTimingOldNegativeSlacks_) +
      retainedBytes(physicalTimingRouteNodeArrivals_) +
      retainedBytes(physicalTimingRouteNodeWorklist_) +
      retainedBytes(tagProjectionLogicalNets_) +
      retainedBytes(tagProjectionDomains_) +
      retainedBytes(changedSwitchHandshakeDomains_) +
      retainedBytes(newSwitchHandshakeDomainFragments_) +
      retainedBytes(removedSwitchHandshakeFragments_) +
      retainedBytes(addedSwitchHandshakeFragments_) +
      retainedBytes(traversalDeltaMarks_) + retainedBytes(traversalRemoved_) +
      retainedBytes(traversalAdded_) + retainedBytes(touchedTraversals_) +
      retainedBytes(progressRecordedRouteDeltaCounts_) +
      retainedBytes(progressRecordedRouteDeltaEpochs_) +
      retainedBytes(progressTerminalActive_) +
      retainedBytes(progressTraversalDeltas_) +
      retainedBytes(progressDirtyNetMarks_) +
      retainedBytes(progressDirtyNets_) +
      retainedBytes(progressDependencyJournalMarks_) +
      retainedBytes(progressDependencyDeltas_) +
      retainedBytes(runtimeCounterexampleAffectedClauses_) +
      retainedBytes(runtimeCounterexampleLiteralDeltas_) +
      retainedBytes(runtimeCounterexampleClauseDeltas_);
  for (const auto &fragments : newSwitchHandshakeDomainFragments_)
    bytes += retainedBytes(fragments);
  return bytes;
}

void SpatialCandidateScratch::beginTransaction() {
  resetTransaction();
  advanceEpoch(decisionEpoch_,
               {&computeJournalMarks_, &memoryJournalMarks_, &portJournalMarks_,
                &boundaryJournalMarks_, &memoryPlanJournalMarks_,
                &logicalMemoryJournalMarks_, &memoryDispatchJournalMarks_,
                &memoryExposureJournalMarks_,
                &registerFifoTransferJournalMarks_,
                &progressDependencyJournalMarks_});
  advanceEpoch(
      affectedEpoch_,
      {&affectedComputeMarks_, &affectedMemoryMarks_, &affectedPortMarks_,
       &affectedBoundaryMarks_, &affectedMemoryPlanMarks_,
       &affectedLogicalMemoryMarks_, &affectedMemoryDispatchMarks_,
       &affectedMemoryServiceGroupMarks_, &affectedMemoryExposureMarks_,
       &affectedNetMarks_, &affectedBindingRelationMarks_});
  advanceEpoch(traversalEpoch_, {&traversalDeltaMarks_});
  advanceProgressRouteDeltaEpoch();
}

void SpatialCandidateScratch::advanceProgressRouteDeltaEpoch() {
  if (++progressRecordedRouteDeltaEpoch_ == 0) {
    std::fill(progressRecordedRouteDeltaEpochs_.begin(),
              progressRecordedRouteDeltaEpochs_.end(), 0);
    progressRecordedRouteDeltaEpoch_ = 1;
  }
}

void SpatialCandidateScratch::resetTransaction() {
  for (PnrIndex net : touchedRoutes_) {
    routeTransactions_[net].reset();
  }
  touchedRoutes_.clear();
  routeViews_.clear();
  tagValueViews_.clear();
  physicalTimingChangedNets_.clear();
  physicalTimingOldWorstArrivals_.clear();
  physicalTimingOldNegativeSlacks_.clear();
  tagProjectionLogicalNets_.clear();
  tagProjectionDomains_.clear();
  for (PnrIndex domain : changedSwitchHandshakeDomains_)
    newSwitchHandshakeDomainFragments_[domain].clear();
  changedSwitchHandshakeDomains_.clear();
  removedSwitchHandshakeFragments_.clear();
  addedSwitchHandshakeFragments_.clear();
  switchHandshakeBaselineCaptured_ = false;
  touchedTraversals_.clear();
  for (PnrIndex logicalNet : progressDirtyNets_)
    progressDirtyNetMarks_[logicalNet] = 0;
  progressDirtyNets_.clear();
  progressTraversalDeltas_.clear();
  progressDependencyDeltas_.clear();
  runtimeCounterexampleAffectedClauses_.clear();
  runtimeCounterexampleLiteralDeltas_.clear();
  runtimeCounterexampleClauseDeltas_.clear();
  decisionDeltas_.clear();
  affectedComputes_.clear();
  affectedMemories_.clear();
  affectedPorts_.clear();
  affectedBoundaries_.clear();
  affectedMemoryPlans_.clear();
  affectedLogicalMemories_.clear();
  affectedMemoryDispatches_.clear();
  affectedMemoryServiceGroups_.clear();
  affectedMemoryExposures_.clear();
  affectedNets_.clear();
  affectedBindingRelations_.clear();
  handshakeTransaction_.reset();
  resourceFullyAppliedRouteCount_ = 0;
  resourcePartiallyAppliedDeltaCount_ = 0;
}

} // namespace loom::pnr
