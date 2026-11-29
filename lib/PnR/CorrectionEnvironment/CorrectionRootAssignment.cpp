#include "CorrectionEnvironmentInternal.h"

#include "Observation/CorrectionObservationInternal.h"
#include "SpatialBindingRelationModel.h"

#include "llvm/ADT/STLExtras.h"

namespace loom::pnr::correction_detail {
namespace {

using Failure = CorrectionEnvironmentFailure;
using Owner = InternalSpatialPnrGenerationReason;

CorrectionComputeValueKey computeKey(const FrozenSpatialRealizationIndex &index,
                                     PnrIndex placement, PnrIndex context) {
  return {index.computePlacements()[placement].fu,
          index.computeInstructionContexts()[context]};
}

std::optional<ResolvedAssignmentBinding>
resolveBinding(const FrozenSpatialPnrProblem &problem,
               const CorrectionAssignmentBinding &binding) {
  const auto &index = problem.realizations();
  const auto &model = problem.bindingRelations();
  if (const auto *key = std::get_if<mapping::TechComputeRealizationRef>(
          &binding.realization)) {
    const auto *value = std::get_if<CorrectionComputeValueKey>(&binding.value);
    if (!value)
      return std::nullopt;
    const auto realizations = index.computeRealizations();
    auto found = llvm::find_if(realizations, [&](const auto &record) {
      return record.reference == *key;
    });
    if (found == realizations.end())
      return std::nullopt;
    const auto realization =
        static_cast<PnrIndex>(found - realizations.begin());
    const auto choices = model.computeChoices(realization);
    for (auto [ordinal, choice] : llvm::enumerate(choices))
      if (computeKey(index, choice.placement, choice.instructionContext) ==
          *value)
        return ResolvedAssignmentBinding{
            realization, static_cast<PnrIndex>(ordinal),
            static_cast<PnrIndex>(choices.size()),
            SpatialComputeBindingAction{realization, choice.placement,
                                        choice.instructionContext},
            binding};
    return std::nullopt;
  }

  const auto *value =
      std::get_if<fabric::FabricMemoryOccurrenceRef>(&binding.value);
  if (!value)
    return std::nullopt;
  const auto key =
      std::get<mapping::TechMemoryRealizationRef>(binding.realization);
  const auto realizations = index.memoryRealizations();
  auto found = llvm::find_if(realizations, [&](const auto &record) {
    return record.reference == key;
  });
  if (found == realizations.end())
    return std::nullopt;
  const auto realization = static_cast<PnrIndex>(found - realizations.begin());
  const auto choices = model.memoryChoices(realization);
  for (auto [ordinal, choice] : llvm::enumerate(choices))
    if (index.memoryPlacements()[choice.placement].memory == *value)
      return ResolvedAssignmentBinding{
          model.computeDecisionCount() + realization,
          static_cast<PnrIndex>(ordinal), static_cast<PnrIndex>(choices.size()),
          SpatialMemoryBindingAction{realization, choice.placement}, binding};
  return std::nullopt;
}

llvm::Error classifyProbe(llvm::Error error) {
  auto unhandled = llvm::handleErrors(
      std::move(error),
      [](const SpatialActionTransitionFailure &failure) -> llvm::Error {
        switch (failure.kind()) {
        case SpatialActionTransitionFailureKind::IntrinsicInvalid:
          return fail(Failure::AssignmentIntrinsicInvalid,
                      "assignment rejected by Search probe");
        case SpatialActionTransitionFailureKind::WorkLimit:
          return fail(Failure::AssignmentWorkLimit,
                      "assignment Search probe reached its work limit");
        case SpatialActionTransitionFailureKind::Interrupted:
          return llvm::make_error<CorrectionEnvironmentError>(
              Failure::OwnerInternal,
              "uncontrolled assignment probe was interrupted",
              Owner::Correction);
        }
        llvm_unreachable("unknown Spatial transition failure");
      });
  if (unhandled.isA<CorrectionEnvironmentError>())
    return unhandled;
  return ownerError(Owner::Correction, std::move(unhandled));
}

} // namespace

llvm::Expected<std::vector<ResolvedAssignmentBinding>>
resolveAssignment(const FrozenSpatialPnrProblem &problem,
                  const CorrectionAssignment &assignment) {
  std::vector<ResolvedAssignmentBinding> result;
  result.reserve(assignment.bindings.size());
  for (const auto &key : assignment.bindings) {
    auto binding = resolveBinding(problem, key);
    if (!binding)
      return fail(
          Failure::AssignmentKey,
          "assignment realization or its frozen value does not resolve");
    result.push_back(std::move(*binding));
  }
  llvm::sort(result, [](const auto &a, const auto &b) {
    return a.realization < b.realization;
  });
  if (std::adjacent_find(result.begin(), result.end(),
                         [](const auto &a, const auto &b) {
                           return a.realization == b.realization;
                         }) != result.end())
    return fail(Failure::DuplicateAssignmentKey,
                "assignment repeats a realization");
  return result;
}

llvm::Error
applyAssignment(SpatialCandidateState &candidate,
                SpatialActionExecutorScratch &executor,
                llvm::ArrayRef<ResolvedAssignmentBinding> bindings) {
  for (const auto &binding : bindings) {
    // A fixed key only validates its single already-bound domain value.
    if (binding.domainSize == 1)
      continue;
    const SpatialMappingAction action{binding.action};
    auto probe = executor.probe(candidate, action,
                                SpatialActionExecutionContext::Search);
    if (!probe)
      return classifyProbe(probe.takeError());
    if (probe->isSemanticNoop()) {
      if (auto error = probe->discard())
        return ownerError(Owner::Correction, std::move(error));
      return fail(Failure::AssignmentNoop,
                  "assignment probe did not bind the realization");
    }
    if (auto error = probe->commit())
      return ownerError(Owner::Correction, std::move(error));
  }
  return llvm::Error::success();
}

llvm::Expected<CorrectionViolationCounts>
projectViolations(const SpatialCandidateState &candidate) {
  CorrectionViolationCounts values{};
  for (const auto &descriptor : mappingViolationDescriptors()) {
    auto value = spatialMappingViolationValue(candidate, descriptor.kind);
    if (!value)
      return value.takeError();
    values[static_cast<std::size_t>(descriptor.kind)] = *value;
  }
  return values;
}

llvm::Expected<CorrectionRootFacts>
rootFacts(const SpatialCandidateState &candidate, std::size_t anchors,
          const RootWork &work) {
  const auto &problem = candidate.problem();
  const auto &frozen = problem.correctionObservation();
  const auto &index = problem.realizations();
  auto violations = projectViolations(candidate);
  if (!violations)
    return violations.takeError();
  CorrectionRootFacts facts{{},
                            anchors,
                            problem.transfers().logicalNets().size(),
                            candidate.unplacedCount(),
                            *violations,
                            0,
                            0,
                            {}};
  using Unit = PnrWorkUnit;
  using Kind = SpatialPnrWorkKind;
  const auto project = [&](Unit unit, Kind kind) {
    facts.consumedWork[static_cast<std::size_t>(unit)] =
        work.consumed[static_cast<std::size_t>(kind)];
  };
  project(Unit::SeedAttempt, Kind::SeedAttempt);
  project(Unit::AssignmentAttemptPerSeed, Kind::InitializerAssignment);
  project(Unit::EndpointExpansion, Kind::EndpointExpansion);
  project(Unit::NegotiationIteration, Kind::NegotiationIteration);
  project(Unit::ConsecutiveNoProgressIteration,
          Kind::ConsecutiveNoProgressIteration);
  project(Unit::NoProgressTrendTransition, Kind::NoProgressTrendTransition);
  project(Unit::CalibrationProposal, Kind::CalibrationProposal);
  project(Unit::TemperatureLevel, Kind::TemperatureLevel);
  project(Unit::ProposalPerLevelBase, Kind::AnnealingBaseProposal);
  project(Unit::ProposalPerMovableDecision, Kind::AnnealingMovableProposal);
  project(Unit::ExactRepairRegionDecision, Kind::ExactRepairRegionDecision);
  project(Unit::ExactRepairSolverCall, Kind::ExactRepairSolverCall);
  project(Unit::CorrectionStep, Kind::CorrectionStep);
  std::vector<bool> occupied(frozen.linkBegin, false);
  for (auto [ordinal, realization] :
       llvm::enumerate(index.computeRealizations())) {
    const auto binding = candidate.computeBinding(ordinal);
    if (binding.placement == getInvalidPnrIndex())
      continue;
    const auto occurrence = frozen.computePlacementNodes[binding.placement];
    occupied[frozen.parentPe[occurrence]] = true;
    facts.assignment.push_back(
        {realization.reference,
         computeKey(index, binding.placement, binding.instructionContext)});
  }
  for (auto [ordinal, realization] :
       llvm::enumerate(index.memoryRealizations())) {
    const auto binding = candidate.memoryBinding(ordinal);
    if (binding.placement == getInvalidPnrIndex())
      continue;
    occupied[frozen.memoryPlacementNodes[binding.placement]] = true;
    facts.assignment.push_back(
        {realization.reference,
         index.memoryPlacements()[binding.placement].memory});
  }
  for (std::size_t i = 0; i != occupied.size(); ++i) {
    const auto kind =
        static_cast<CorrectionNodeKind>(frozen.base.nodes.kind[i]);
    if (kind == CorrectionNodeKind::SpatialPe ||
        kind == CorrectionNodeKind::TemporalPe ||
        kind == CorrectionNodeKind::MemoryEngine) {
      ++facts.residentOccurrences;
      facts.occupiedResidentOccurrences += occupied[i];
    }
  }
  return facts;
}

} // namespace loom::pnr::correction_detail
