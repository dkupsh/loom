#include "PnR/SpatialActionExecutor.h"

#include "SpatialActionExecutorInternal.h"

#include "llvm/ADT/STLExtras.h"

#include <utility>

using namespace loom;
using namespace loom::pnr;
using loom::pnr::detail::executorError;

SpatialActionProbe::SpatialActionProbe(
    SpatialActionExecutorScratch &owner, SpatialMoveTransaction move,
    dse::ObjectiveVector objective,
    dse::ObjectiveSignedDifference energyDifference, bool negotiatedRouting,
    bool routeTagsSynchronized, bool semanticChange)
    : owner_(&owner), move_(std::move(move)), objective_(std::move(objective)),
      energyDifference_(energyDifference),
      negotiatedRouting_(negotiatedRouting),
      routeTagsSynchronized_(routeTagsSynchronized),
      semanticChange_(semanticChange) {}

SpatialActionProbe::SpatialActionProbe(SpatialActionProbe &&other) noexcept
    : owner_(other.owner_), move_(std::move(other.move_)),
      objective_(std::move(other.objective_)),
      energyDifference_(other.energyDifference_),
      negotiatedRouting_(other.negotiatedRouting_),
      routeTagsSynchronized_(other.routeTagsSynchronized_),
      semanticChange_(other.semanticChange_) {
  other.owner_ = nullptr;
}

SpatialActionProbe::~SpatialActionProbe() {
  if (owner_)
    llvm::cantFail(discard());
}

llvm::Error SpatialActionProbe::commit() {
  if (!owner_)
    return executorError("probe is no longer active");
  SpatialActionExecutorScratch *owner = owner_;
  owner->committedDecisionChanges_.clear();
  for (const SpatialCandidateScratch::DecisionDelta &delta :
       move_.decisionChanges())
    owner->committedDecisionChanges_.push_back({delta.kind, delta.index});
  owner->committedLogicalNetChanges_.assign(
      owner->routeCostLogicalNets_.begin(), owner->routeCostLogicalNets_.end());
  if (!owner->routeTagLogicalNets_.empty()) {
    auto &logicalNets = owner->committedLogicalNetChanges_;
    logicalNets.insert(logicalNets.end(), owner->routeTagLogicalNets_.begin(),
                       owner->routeTagLogicalNets_.end());
    llvm::sort(logicalNets);
    logicalNets.erase(std::unique(logicalNets.begin(), logicalNets.end()),
                      logicalNets.end());
  }
  owner->committedChangesValid_ = true;
  if (llvm::Error error = move_.commit())
    return error;
  llvm::Error synchronization =
      negotiatedRouting_ ? owner->routeCosts_->resetFromVerifiedCandidate()
                         : owner->routeCosts_->commitTagProjectionDelta();
  owner->currentObjective_ = objective_;
  owner->activeProbe_ = false;
  owner_ = nullptr;
  return synchronization;
}

llvm::Error SpatialActionProbe::discard() {
  if (!owner_)
    return executorError("probe is no longer active");
  SpatialActionExecutorScratch *owner = owner_;
  move_.rollback();
  llvm::Error synchronization =
      negotiatedRouting_ ? owner->routeCosts_->resetFromVerifiedCandidate()
                         : owner->routeCosts_->synchronizeCandidateTraversals(
                               owner->routeCostTraversals_);
  if (!synchronization && !negotiatedRouting_ && routeTagsSynchronized_)
    synchronization = owner->restoreCandidateTagDelta();
  owner->activeProbe_ = false;
  owner_ = nullptr;
  return synchronization;
}

llvm::Expected<SpatialActionResolution>
SpatialActionProbe::resolve(std::uint64_t temperature,
                            DeterministicPnrRandomStream &acceptanceStream) {
  if (!owner_)
    return executorError("probe is no longer active");
  if (!semanticChange_) {
    if (llvm::Error error = discard())
      return std::move(error);
    return SpatialActionResolution{false, std::move(objective_)};
  }
  auto accepted =
      acceptAnnealingDelta(energyDifference_, temperature, acceptanceStream);
  if (!accepted)
    return accepted.takeError();
  dse::ObjectiveVector resolved =
      *accepted ? objective_ : *owner_->currentObjective_;
  if (llvm::Error error = *accepted ? commit() : discard())
    return std::move(error);
  return SpatialActionResolution{*accepted, std::move(resolved)};
}

llvm::Expected<SpatialActionProbe>
SpatialActionExecutorScratch::finishProbe(SpatialCandidateState &candidate,
                                          SpatialMoveTransaction move,
                                          bool negotiatedRouting) {
  const bool semanticChange = move.hasSemanticChange();
  routeCostTraversals_.assign(move.touchedRouteTraversals().begin(),
                              move.touchedRouteTraversals().end());
  routeCostLogicalNets_.assign(move.touchedRouteLogicalNets().begin(),
                               move.touchedRouteLogicalNets().end());
  const bool routeTagsSynchronized =
      move.hasRouteTreeChange() || move.hasPhysicalTagValueChange();
  std::optional<SpatialTagAssignmentDelta> tagDelta;
  if (routeTagsSynchronized) {
    auto projected = move.summarizeCurrentTagAssignmentDelta();
    if (!projected)
      return restoreAfterFailure(move, projected.takeError(),
                                 negotiatedRouting);
    tagDelta = std::move(*projected);
    routeTagLogicalNets_ = tagDelta->logicalNets;
    routeTagDomains_ = tagDelta->domains;
  }
  if (llvm::Error error =
          routeCosts_->synchronizeCandidateTraversals(routeCostTraversals_))
    return restoreAfterFailure(move, std::move(error), negotiatedRouting);
  if (!semanticChange && !negotiatedRouting && !routeCostLogicalNets_.empty()) {
    auto tagDelta = move.summarizeCurrentTagAssignmentDelta();
    if (!tagDelta)
      return restoreAfterFailure(move, tagDelta.takeError(), false);
    if (llvm::Error error = routeCosts_->synchronizeTagProjection(
            *tagDelta, routeCostLogicalNets_))
      return restoreAfterFailure(move, std::move(error), false);
    if (llvm::Error error = routeCosts_->commitTagProjectionDelta())
      return restoreAfterFailure(move, std::move(error), false);
  } else if (routeTagsSynchronized) {
    if (llvm::Error error = routeCosts_->synchronizeTagProjection(
            *tagDelta, routeCostLogicalNets_))
      return restoreAfterFailure(move, std::move(error), negotiatedRouting);
  }

  dse::ObjectiveVector objective = *currentObjective_;
  dse::ObjectiveSignedDifference difference;
  if (semanticChange) {
    auto evaluated = candidate.problem().objectiveProgram().evaluate(
        candidate, candidateScratch_.operandArrivalScratch());
    if (!evaluated)
      return restoreAfterFailure(move, evaluated.takeError(),
                                 negotiatedRouting);
    objective = std::move(*evaluated);
    auto evaluatedDifference =
        candidate.problem().objectiveProgram().selectedEnergyDifference(
            objective, *currentObjective_);
    if (!evaluatedDifference)
      return restoreAfterFailure(move, evaluatedDifference.takeError(),
                                 negotiatedRouting);
    difference = *evaluatedDifference;
  }

  activeProbe_ = true;
  return SpatialActionProbe(*this, std::move(move), std::move(objective),
                            difference, negotiatedRouting,
                            routeTagsSynchronized, semanticChange);
}
