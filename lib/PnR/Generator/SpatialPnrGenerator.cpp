#include "PnR/SpatialPnrGenerator.h"

#include "Common/ArtifactLocalReference.h"
#include "Common/MappingDebugLog.h"
#include "Fabric/Identity/FabricRefText.h"
#include "LearnedPolicy/CorrectionPolicyContract.h"
#include "Mapping/Artifact/MappingProgressAnalysis.h"
#include "PnR/FabricTopologyQualityDiagnostic.h"
#include "PnR/FrozenConstraintIndex.h"
#include "PnR/MappingObjective.h"
#include "PnR/SpatialCanonicalSeed.h"
#include "PnR/SpatialMappingMaterializer.h"
#include "PnR/SpatialPnrStages.h"
#include "SpatialCorrectionStorage.h"
#include "SpatialPnrAccounting.h"
#include "SpatialPnrExecution.h"
#include "SpatialPnrReplay.h"
#include "SpatialPnrRestart.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace loom::pnr {
namespace {

using namespace detail;

std::optional<SpatialPnrExecutionAbort>
artifactAbort(const llvm::Error &error) {
  if (const auto kind = classifyArtifactError(error))
    return *kind == ArtifactErrorKind::StoreIO
               ? SpatialPnrExecutionAbort::ArtifactIO
               : SpatialPnrExecutionAbort::ArtifactIntegrity;
  return std::nullopt;
}

void projectSpatialWork(llvm::json::Object &fields,
                        const SpatialPnrGenerationAccounting &accounting) {
  fields["planned_seed_attempt_slots"] = accounting.plannedSeedAttemptSlots;
  fields["seed_attempt_slots"] = accounting.seedAttemptSlots;
  fields["prepared_seeds"] = accounting.preparedSeeds;
  fields["initializer_assignment_attempts"] =
      accounting.initializerAssignmentAttempts;
  fields["planned_initializer_assignment_attempts"] =
      accounting.plannedInitializerAssignmentAttempts;
  fields["planned_endpoint_expansion_slots"] =
      accounting.plannedEndpointExpansionSlots;
  fields["a_star_expansions"] = accounting.endpointExpansionSlots;
  fields["endpoint_expansion_slots"] = accounting.endpointExpansionSlots;
  fields["negotiation_iterations"] = accounting.negotiationIterationSlots;
  fields["planned_negotiation_iteration_slots"] =
      accounting.plannedNegotiationIterationSlots;
  fields["negotiation_iteration_slots"] = accounting.negotiationIterationSlots;
  fields["calibration_proposal_slots"] = accounting.calibrationProposalSlots;
  fields["planned_calibration_proposal_slots"] =
      accounting.plannedCalibrationProposalSlots;
  fields["planned_annealing_base_proposal_slots"] =
      accounting.plannedAnnealingBaseProposalSlots;
  fields["annealing_base_proposal_slots"] =
      accounting.annealingBaseProposalSlots;
  fields["planned_annealing_movable_proposal_slots"] =
      accounting.plannedAnnealingMovableProposalSlots;
  fields["annealing_movable_proposal_slots"] =
      accounting.annealingMovableProposalSlots;
  fields["annealing_accepted_actions"] = accounting.annealingAcceptedActions;
  fields["exact_repair_invocations"] = accounting.exactRepairInvocations;
  fields["exact_repair_region_decisions"] =
      accounting.exactRepairRegionDecisions;
  fields["planned_exact_repair_region_decisions"] =
      accounting.plannedExactRepairRegionDecisions;
  fields["planned_exact_repair_solver_calls"] =
      accounting.plannedExactRepairSolverCalls;
  fields["exact_repair_solver_calls"] = accounting.exactRepairSolverCalls;
  fields["planned_correction_steps"] = accounting.plannedCorrectionSteps;
  fields["correction_steps"] = accounting.correctionSteps;
  fields["planned_local_transfer_adoption_probes"] =
      accounting.plannedLocalTransferAdoptionProbes;
  fields["local_transfer_adoption_probes"] =
      accounting.localTransferAdoptionProbes;
  fields["adopted_local_transfers"] = accounting.adoptedLocalTransfers;
  fields["planned_final_closure_attempts"] =
      accounting.plannedFinalClosureAttempts;
  fields["final_closure_attempts"] = accounting.finalClosureAttempts;
  fields["finalized_restarts"] = accounting.finalizedRestarts;
  fields["publication_slots"] = accounting.publicationSlots;
}

void emitInvocationAccounting(const SpatialPnrGenerationAccounting &accounting,
                              mapping_debug::ClosureStatus closureStatus,
                              std::uint64_t candidatePublications) {
  mapping_debug::emit(
      mapping_debug::Level::Summary, mapping_debug::Stage::SpatialPnr,
      mapping_debug::Event::Statistics, [&](llvm::json::Object &fields) {
        fields["statistics_kind"] = "spatial_pnr_invocation";
        fields["closure_status"] =
            mapping_debug::closureStatusSpelling(closureStatus);
        fields["candidate_publications"] = candidatePublications;
        projectSpatialWork(fields, accounting);
      });
}

InternalSpatialPnrGeneration
internal(InternalSpatialPnrGenerationReason reason,
         const SpatialPnrGenerationAccounting &accounting,
         const llvm::Twine &diagnostic) {
  return {reason, accounting, diagnostic.str()};
}

InternalSpatialPnrGeneration
internal(InternalSpatialPnrGenerationReason reason,
         const SpatialPnrGenerationAccounting &accounting, llvm::Error error) {
  return internal(reason, accounting, llvm::toString(std::move(error)));
}

llvm::StringRef spelling(SpatialRestartDisposition disposition) {
  switch (disposition) {
  case SpatialRestartDisposition::Candidate:
    return "candidate";
  case SpatialRestartDisposition::ProgressRejected:
    return "progress_rejected";
  case SpatialRestartDisposition::ProvenInfeasible:
    return "proven_infeasible";
  case SpatialRestartDisposition::Incomplete:
    return "incomplete";
  case SpatialRestartDisposition::Interrupted:
    return "cancelled_or_timeout";
  case SpatialRestartDisposition::Internal:
    return "internal";
  case SpatialRestartDisposition::UnplacedRealizations:
    return "unplaced_realizations";
  case SpatialRestartDisposition::CorrectionTraceMismatch:
    return "correction_trace_mismatch";
  case SpatialRestartDisposition::Omitted:
    return "omitted";
  }
  llvm_unreachable("unknown Spatial restart disposition");
}

llvm::StringRef spelling(InternalSpatialPnrGenerationReason reason) {
  switch (reason) {
  case InternalSpatialPnrGenerationReason::FrozenModelConstruction:
    return "frozen_model_construction";
  case InternalSpatialPnrGenerationReason::SeedConstruction:
    return "seed_construction";
  case InternalSpatialPnrGenerationReason::Annealing:
    return "annealing";
  case InternalSpatialPnrGenerationReason::Correction:
    return "correction";
  case InternalSpatialPnrGenerationReason::ExactRepair:
    return "exact_repair";
  case InternalSpatialPnrGenerationReason::FinalClosure:
    return "final_closure";
  case InternalSpatialPnrGenerationReason::CandidateVerification:
    return "candidate_verification";
  case InternalSpatialPnrGenerationReason::CandidateFinalization:
    return "candidate_finalization";
  case InternalSpatialPnrGenerationReason::AccountingOverflow:
    return "accounting_overflow";
  case InternalSpatialPnrGenerationReason::ReplayMismatch:
    return "replay_mismatch";
  }
  llvm_unreachable("unknown Spatial restart termination owner");
}

void emitRestartFailure(std::uint32_t ordinal,
                        const SpatialRestartResult &restart, bool contributesToResult) {
  if (restart.disposition == SpatialRestartDisposition::Candidate ||
      restart.disposition == SpatialRestartDisposition::Omitted)
    return;
  mapping_debug::emit(
      mapping_debug::Level::Summary, mapping_debug::Stage::SpatialPnr,
      mapping_debug::Event::MappingFailure, [&](llvm::json::Object &fields) {
        fields["failure_scope"] = "restart";
        fields["restart_ordinal"] = ordinal;
        fields["contributes_to_result"] = contributesToResult;
        fields["closure_status"] = spelling(restart.disposition);
        fields["termination_owner"] =
            restart.disposition == SpatialRestartDisposition::Interrupted
                ? spatialPnrInterruptionStageSpelling(restart.interruptionStage)
                : spelling(restart.internalReason);
        fields["semantic_limit_reached"] = restart.semanticLimitReached;
        if (restart.terminationCause)
          fields["termination_cause"] =
              mapping_debug::closureStatusSpelling(*restart.terminationCause);
        fields["diagnostic"] = restart.diagnostic;
        fields["prepared_seeds"] = restart.accounting.preparedSeeds;
        fields["initializer_assignment_attempts"] =
            restart.accounting.initializerAssignmentAttempts;
        fields["endpoint_expansions"] =
            restart.accounting.endpointExpansionSlots;
        fields["negotiation_iterations"] =
            restart.accounting.negotiationIterationSlots;
        fields["annealing_accepted_actions"] =
            restart.accounting.annealingAcceptedActions;
        fields["exact_repair_invocations"] =
            restart.accounting.exactRepairInvocations;
        fields["exact_repair_region_decisions"] =
            restart.accounting.exactRepairRegionDecisions;
        fields["exact_repair_solver_calls"] =
            restart.accounting.exactRepairSolverCalls;
        fields["local_transfer_adoption_probes"] =
            restart.accounting.localTransferAdoptionProbes;
        fields["adopted_local_transfers"] =
            restart.accounting.adoptedLocalTransfers;
        fields["final_closure_attempts"] =
            restart.accounting.finalClosureAttempts;
      });
}

void preferPreparedRestart(const SpatialRestartResult &candidate,
                           const SpatialRestartResult *&selected) {
  if (!selected || (selected->accounting.preparedSeeds == 0 &&
                    candidate.accounting.preparedSeeds != 0))
    selected = &candidate;
}

llvm::Expected<std::optional<SpatialFifoCapacitySuggestion>>
projectFifoCapacityShortfall(const SpatialRestartResult *restart) {
  if (!restart || !restart->candidate)
    return std::optional<SpatialFifoCapacitySuggestion>();
  return projectSpatialFifoCapacitySuggestion(*restart->candidate);
}

llvm::Error
accumulateRestartAccounting(const SpatialPnrGenerationAccounting &source,
                            SpatialPnrGenerationAccounting &target) {
#define LOOM_ACCUMULATE_SPATIAL_FIELD(Field, Label)                            \
  if (llvm::Error error =                                                      \
          checkedSpatialPnrAdd(source.Field, target.Field, Label))             \
  return error
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedInitializerAssignmentAttempts,
                                "planned initializer assignment attempts");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedEndpointExpansionSlots,
                                "planned endpoint expansion slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedNegotiationIterationSlots,
                                "planned negotiation iteration slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedCalibrationProposalSlots,
                                "planned calibration proposal slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedAnnealingBaseProposalSlots,
                                "planned base annealing proposal slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedAnnealingMovableProposalSlots,
                                "planned movable annealing proposal slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedExactRepairRegionDecisions,
                                "planned exact repair region decisions");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedExactRepairSolverCalls,
                                "planned exact repair solver calls");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedCorrectionSteps,
                                "planned correction steps");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedLocalTransferAdoptionProbes,
                                "planned local transfer adoption probes");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedFinalClosureAttempts,
                                "planned final closure attempts");
  LOOM_ACCUMULATE_SPATIAL_FIELD(plannedSeedAttemptSlots,
                                "planned seed attempt slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(seedAttemptSlots, "seed attempt slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(preparedSeeds, "prepared seeds");
  LOOM_ACCUMULATE_SPATIAL_FIELD(initializerAssignmentAttempts,
                                "initializer assignment attempts");
  LOOM_ACCUMULATE_SPATIAL_FIELD(endpointExpansionSlots,
                                "endpoint expansion slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(negotiationIterationSlots,
                                "negotiation iteration slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(calibrationProposalSlots,
                                "calibration proposal slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(annealingBaseProposalSlots,
                                "base annealing proposal slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(annealingMovableProposalSlots,
                                "movable annealing proposal slots");
  LOOM_ACCUMULATE_SPATIAL_FIELD(annealingAcceptedActions,
                                "annealing accepted Actions");
  LOOM_ACCUMULATE_SPATIAL_FIELD(exactRepairInvocations,
                                "exact repair invocations");
  LOOM_ACCUMULATE_SPATIAL_FIELD(exactRepairRegionDecisions,
                                "exact repair region decisions");
  LOOM_ACCUMULATE_SPATIAL_FIELD(exactRepairSolverCalls,
                                "exact repair solver calls");
  LOOM_ACCUMULATE_SPATIAL_FIELD(correctionSteps, "correction steps");
  LOOM_ACCUMULATE_SPATIAL_FIELD(localTransferAdoptionProbes,
                                "local transfer adoption probes");
  LOOM_ACCUMULATE_SPATIAL_FIELD(adoptedLocalTransfers,
                                "adopted local transfers");
  LOOM_ACCUMULATE_SPATIAL_FIELD(finalClosureAttempts, "final closure attempts");
  LOOM_ACCUMULATE_SPATIAL_FIELD(finalizedRestarts, "finalized restarts");
  LOOM_ACCUMULATE_SPATIAL_FIELD(publicationSlots, "publication slots");
#undef LOOM_ACCUMULATE_SPATIAL_FIELD
  return llvm::Error::success();
}

SpatialRestartCandidateSummary
summarizeCandidate(const SpatialCandidateState &candidate) {
  SpatialRestartCandidateSummary summary;
  auto objective = candidate.problem().objectiveProgram().evaluate(candidate);
  if (objective)
    summary.objective = std::move(*objective);
  else
    llvm::consumeError(objective.takeError());
  std::array<std::optional<std::uint64_t>, resolvedPnrViolationKindCount>
      values{};
  for (std::uint32_t ordinal = 0; ordinal != resolvedPnrViolationKindCount;
       ++ordinal) {
    auto value = spatialMappingViolationValue(
        candidate, static_cast<ResolvedPnrViolationKind>(ordinal));
    if (value)
      values[ordinal] = *value;
    else
      llvm::consumeError(value.takeError());
  }
  summary.residual.violationValues = values;
  return summary;
}

SpatialPnrInterruptionSnapshot
projectInterruptionSnapshot(SpatialPnrInterruptionStage stage,
                            std::optional<std::uint32_t> restartOrdinal,
                            const SpatialPnrGenerationAccounting &accounting,
                            llvm::ArrayRef<SpatialRestartResult> restarts,
                            std::uint64_t retainedCandidates,
                            const ExecutionResourceTracker &resources,
                            const MappingObjectiveProgram *objectiveProgram) {
  std::optional<SpatialRestartCandidateSummary> best;
  for (const SpatialRestartResult &restart : restarts) {
    if (!restart.finalized && !restart.candidate)
      continue;
    SpatialRestartCandidateSummary summary =
        restart.finalized ? restart.finalized->summary
                          : summarizeCandidate(*restart.candidate);
    if (!summary.objective) {
      if (!best)
        best = std::move(summary);
      continue;
    }
    if (best && best->objective) {
      auto comparison = objectiveProgram->compareSelectedRank(
          *summary.objective, {}, *best->objective, {});
      if (!comparison) {
        llvm::consumeError(comparison.takeError());
        continue;
      }
      if (*comparison >= 0)
        continue;
    }
    best = std::move(summary);
  }

  SpatialPnrInterruptionSnapshot snapshot;
  snapshot.stage = stage;
  snapshot.frontier = {
      restartOrdinal,
      accounting.seedAttemptSlots,
      accounting.preparedSeeds,
      accounting.initializerAssignmentAttempts,
      accounting.endpointExpansionSlots,
      accounting.negotiationIterationSlots,
      accounting.calibrationProposalSlots,
      accounting.annealingBaseProposalSlots,
      accounting.annealingMovableProposalSlots,
      accounting.exactRepairSolverCalls,
      accounting.localTransferAdoptionProbes,
      accounting.finalClosureAttempts,
      accounting.finalizedRestarts,
      accounting.publicationSlots,
      accounting.correctionSteps,
  };
  if (best) {
    if (best->objective)
      snapshot.bestSelectedRank = std::vector<std::uint64_t>(
          best->objective->codes().begin(), best->objective->codes().end());
    snapshot.closureResidual = best->residual;
  }
  snapshot.closureResidual.retainedCandidates = retainedCandidates;
  snapshot.resources = resources.observe();
  return snapshot;
}

llvm::json::Object
interruptionPayload(const SpatialPnrInterruptionSnapshot &snapshot) {
  llvm::json::Object frontier;
  if (snapshot.frontier.restartOrdinal)
    frontier["restart_ordinal"] = *snapshot.frontier.restartOrdinal;
  else
    frontier["restart_ordinal"] = nullptr;
  frontier["seed_attempt_slots"] = snapshot.frontier.seedAttemptSlots;
  frontier["prepared_seeds"] = snapshot.frontier.preparedSeeds;
  frontier["initializer_assignment_attempts"] =
      snapshot.frontier.initializerAssignmentAttempts;
  frontier["endpoint_expansion_slots"] =
      snapshot.frontier.endpointExpansionSlots;
  frontier["negotiation_iteration_slots"] =
      snapshot.frontier.negotiationIterationSlots;
  frontier["calibration_proposal_slots"] =
      snapshot.frontier.calibrationProposalSlots;
  frontier["annealing_base_proposal_slots"] =
      snapshot.frontier.annealingBaseProposalSlots;
  frontier["annealing_movable_proposal_slots"] =
      snapshot.frontier.annealingMovableProposalSlots;
  frontier["exact_repair_solver_calls"] =
      snapshot.frontier.exactRepairSolverCalls;
  frontier["local_transfer_adoption_probes"] =
      snapshot.frontier.localTransferAdoptionProbes;
  frontier["final_closure_attempts"] = snapshot.frontier.finalClosureAttempts;
  frontier["finalized_restarts"] = snapshot.frontier.finalizedRestarts;
  frontier["publication_slots"] = snapshot.frontier.publicationSlots;
  frontier["correction_steps"] = snapshot.frontier.correctionSteps;

  llvm::json::Object residual;
  if (snapshot.closureResidual.violationValues) {
    llvm::json::Array values;
    for (const std::optional<std::uint64_t> &value :
         *snapshot.closureResidual.violationValues)
      if (value)
        values.push_back(*value);
      else
        values.push_back(nullptr);
    residual["violation_values"] = std::move(values);
  } else {
    residual["violation_values"] = nullptr;
  }
  residual["retained_candidates"] = snapshot.closureResidual.retainedCandidates;

  llvm::json::Array rank;
  if (snapshot.bestSelectedRank)
    for (std::uint64_t code : *snapshot.bestSelectedRank)
      rank.push_back(code);
  llvm::json::Object resourceValues;
  resourceValues["active_wall_time_ns"] =
      snapshot.resources.activeWallTimeNanoseconds;
  if (snapshot.resources.processCpuTimeDeltaNanoseconds)
    resourceValues["process_cpu_time_delta_ns"] =
        *snapshot.resources.processCpuTimeDeltaNanoseconds;
  else
    resourceValues["process_cpu_time_delta_ns"] = nullptr;
  resourceValues["resource_observation_scope"] = "process";
  resourceValues["allocated_memory_bytes"] =
      snapshot.resources.allocatedMemoryBytes;
  if (snapshot.resources.peakResidentMemoryBytes)
    resourceValues["peak_resident_memory_bytes"] =
        *snapshot.resources.peakResidentMemoryBytes;
  else
    resourceValues["peak_resident_memory_bytes"] = nullptr;

  llvm::json::Object payload;
  payload["stage"] = spatialPnrInterruptionStageSpelling(snapshot.stage);
  payload["frontier"] = std::move(frontier);
  payload["best_selected_rank"] = snapshot.bestSelectedRank
                                      ? llvm::json::Value(std::move(rank))
                                      : llvm::json::Value(nullptr);
  payload["closure_residual"] = std::move(residual);
  payload["resources"] = std::move(resourceValues);
  return payload;
}

SpatialPnrGenerationOutcome
interruptedOutcome(SpatialPnrInterruptionStage stage,
                   std::optional<std::uint32_t> restartOrdinal,
                   SpatialPnrGenerationAccounting accounting,
                   std::vector<ArtifactRootReference> candidates,
                   llvm::ArrayRef<SpatialRestartResult> restarts,
                   const ExecutionResourceTracker &resources,
                   const MappingObjectiveProgram *objectiveProgram = nullptr) {
  llvm::sort(candidates, artifactRootReferenceLess);
  candidates.erase(std::unique(candidates.begin(), candidates.end()),
                   candidates.end());
  SpatialPnrInterruptionSnapshot snapshot = projectInterruptionSnapshot(
      stage, restartOrdinal, accounting, restarts, candidates.size(), resources,
      objectiveProgram);
  mapping_debug::emit(
      mapping_debug::Level::Summary, mapping_debug::Stage::SpatialPnr,
      mapping_debug::Event::MappingFailure, [&](llvm::json::Object &fields) {
        fields["failure_scope"] = "invocation";
        fields["closure_status"] = "cancelled_or_timeout";
        fields["interruption"] = interruptionPayload(snapshot);
      });
  return InterruptedSpatialPnrGeneration{std::move(candidates), accounting,
                                         std::move(snapshot)};
}

} // namespace

llvm::StringRef
spatialPnrInterruptionStageSpelling(SpatialPnrInterruptionStage stage) {
  switch (stage) {
  case SpatialPnrInterruptionStage::InputAdmission:
    return "input_admission";
  case SpatialPnrInterruptionStage::FrozenModelConstruction:
    return "frozen_model_construction";
  case SpatialPnrInterruptionStage::SeedConstruction:
    return "seed_construction";
  case SpatialPnrInterruptionStage::Annealing:
    return "annealing";
  case SpatialPnrInterruptionStage::Correction:
    return "correction";
  case SpatialPnrInterruptionStage::ExactRepair:
    return "exact_repair";
  case SpatialPnrInterruptionStage::FinalClosure:
    return "final_closure";
  case SpatialPnrInterruptionStage::CandidateVerification:
    return "candidate_verification";
  case SpatialPnrInterruptionStage::CandidateFinalization:
    return "candidate_finalization";
  }
  llvm_unreachable("unknown Spatial PnR interruption stage");
}

namespace {

std::optional<SpatialCorrectionSlotStop>
classifySpatialCorrectionSlot(const SpatialRestartResult &restart,
                              bool contributesToResult) {
  using Disposition = SpatialRestartDisposition;
  if (restart.disposition == Disposition::Internal) {
    if (contributesToResult ||
        restart.internalReason ==
            InternalSpatialPnrGenerationReason::AccountingOverflow)
      return std::nullopt;
    return SpatialCorrectionSlotStop::SuffixFailed;
  }
  // The prefix closure can leave a verified candidate waiting for its
  // publication decision even though the restart tail already finished.
  if (restart.disposition == Disposition::Interrupted ||
      (!contributesToResult && restart.disposition == Disposition::Candidate))
    return SpatialCorrectionSlotStop::Interrupted;
  return SpatialCorrectionSlotStop::Completed;
}

struct SpatialCorrectionInvocationTrace final {
  std::optional<ArtifactRootReference> policyBundle;
  std::vector<SpatialCorrectionTraceSlot> slots;
  std::vector<std::pair<std::uint64_t, SpatialCorrectionRestartTransitions>>
      fatalSlots;
};

void appendCorrectionDecisions(
    llvm::raw_ostream &stream, std::uint64_t ordinal,
    llvm::ArrayRef<SpatialCorrectionTraceDecision> decisions) {
  if (decisions.empty())
    return;
  stream << "\nrestart " << ordinal << " correction decisions:";
  for (const auto &decision : decisions) {
    stream << " (";
    if (const auto *compute =
            std::get_if<SpatialCorrectionTraceComputeValue>(&decision.value)) {
      stream << "compute "
             << std::get<mapping::TechComputeRealizationRef>(decision.anchor)
                    .entity
             << " -> ";
      fabric::printFabricRef(stream, compute->occurrence);
      stream << ", ";
      fabric::printFabricRef(stream, compute->context);
    } else {
      stream
          << "memory "
          << std::get<mapping::TechMemoryRealizationRef>(decision.anchor).entity
          << " -> ";
      fabric::printFabricRef(
          stream, std::get<fabric::FabricMemoryOccurrenceRef>(decision.value));
    }
    stream << ')';
  }
}

SpatialPnrGenerationOutcome
finishSpatialCorrectionInvocation(const SpatialPnrGenerationInputs &inputs,
                                  SpatialPnrGenerationOutcome outcome,
                                  SpatialCorrectionInvocationTrace recorded) {
  if (!recorded.policyBundle)
    return outcome;
  if (auto *failure = std::get_if<InternalSpatialPnrGeneration>(&outcome)) {
    llvm::raw_string_ostream stream(failure->diagnostic);
    for (const auto &slot : recorded.slots)
      appendCorrectionDecisions(stream, slot.restartOrdinal, slot.decisions);
    for (const auto &[ordinal, transitions] : recorded.fatalSlots)
      appendCorrectionDecisions(stream, ordinal, transitions.decisions);
    return outcome;
  }
  auto traceOutcome = describeSpatialCorrectionTraceOutcome(outcome);
  if (!traceOutcome)
    return outcome;
  assert(recorded.fatalSlots.empty() &&
         "cannot publish an internal slot failure");
  return std::visit(
      [&](auto &result) -> SpatialPnrGenerationOutcome {
        if constexpr (std::is_same_v<std::decay_t<decltype(result)>,
                                     InvalidSpatialPnrGeneration> ||
                      std::is_same_v<std::decay_t<decltype(result)>,
                                     InternalSpatialPnrGeneration>) {
          llvm_unreachable("unpublishable trace outcome");
        } else {
          std::vector<ArtifactRootReference> candidates;
          if constexpr (std::is_same_v<std::decay_t<decltype(result)>,
                                       GeneratedSpatialMappings> ||
                        std::is_same_v<std::decay_t<decltype(result)>,
                                       InterruptedSpatialPnrGeneration>)
            candidates = result.candidates;
          SpatialCorrectionTrace trace{
              describeSpatialCorrectionTraceInvocation(inputs),
              std::move(*recorded.policyBundle), *traceOutcome,
              std::move(candidates), std::move(recorded.slots)};
          auto published = publishSpatialCorrectionTrace(trace, inputs.store);
          if (!published) {
            auto error = published.takeError();
            const bool artifactIO =
                classifyArtifactError(error) == ArtifactErrorKind::StoreIO;
            InternalSpatialPnrGeneration failure{
                InternalSpatialPnrGenerationReason::Correction,
                result.accounting, llvm::toString(std::move(error)),
                artifactIO ? std::optional{SpatialPnrExecutionAbort::ArtifactIO}
                           : std::nullopt};
            llvm::raw_string_ostream stream(failure.diagnostic);
            for (const auto &slot : trace.slots)
              appendCorrectionDecisions(stream, slot.restartOrdinal,
                                        slot.decisions);
            return failure;
          }
          result.correctionTrace = std::move(*published);
          return std::move(result);
        }
      },
      outcome);
}

llvm::Expected<evaluation::FinalizedModelParameterBundle>
admitSpatialCorrectionBundle(const SpatialCorrectionPolicyInput &input,
                             const ArtifactStore &store) {
  const auto &contract = learned::correctionPolicyContract().reference;
  if (const auto *blobs = std::get_if<std::reference_wrapper<const BlobStore>>(
          &input.parameters)) {
    auto root =
        evaluation::importModelParameterBundleRoot(input.reference, store);
    if (!root)
      return root.takeError();
    if (root->parameterContract() != contract)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "bundle contract is incompatible with learned correction");
    return evaluation::importModelParameterBundle(input.reference, store,
                                                  blobs->get());
  }
  using Adopted =
      std::reference_wrapper<const evaluation::FinalizedModelParameterBundle>;
  const auto &bundle = std::get<Adopted>(input.parameters).get();
  if (bundle.reference() != input.reference ||
      bundle.bundle().parameterContract() != contract)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "adopted policy does not bind the exact correction bundle reference "
        "and contract");
  return bundle;
}

SpatialPnrGenerationOutcome spatialCorrectionBundleFailure(llvm::Error error) {
  const bool artifactIO =
      classifyArtifactError(error) == ArtifactErrorKind::StoreIO;
  bool unsupported = false;
  bool internal = artifactIO;
  llvm::visitErrors(error, [&](const llvm::ErrorInfoBase &native) {
    const auto code = native.convertToErrorCode();
    unsupported |= code == std::errc::not_supported;
    internal |= code == std::errc::io_error;
  });
  auto diagnostic = llvm::toString(std::move(error));
  if (internal)
    return InternalSpatialPnrGeneration{
        InternalSpatialPnrGenerationReason::Correction,
        {},
        std::move(diagnostic),
        artifactIO ? std::optional{SpatialPnrExecutionAbort::ArtifactIO}
                   : std::nullopt};
  if (unsupported)
    return UnsupportedSpatialPnrGeneration{
        UnsupportedSpatialPnrGenerationReason::SlotSearchCapability,
        {},
        std::move(diagnostic)};
  return InvalidSpatialPnrGeneration{
      InvalidSpatialPnrGenerationReason::FrozenInput,
      {},
      std::move(diagnostic)};
}

SpatialPnrGenerationOutcome
runSpatialMappingInvocation(const SpatialPnrGenerationInputs &inputs,
                            llvm::ThreadPoolInterface *invocationWorkers,
                            SpatialCorrectionInvocationTrace &trace,
                            SpatialPnrReplayPublications &publications) {
  const ExecutionResourceTracker resources;
  SpatialPnrGenerationAccounting accounting;
  if (inputs.maximumCandidatePublications &&
      *inputs.maximumCandidatePublications == 0)
    return InvalidSpatialPnrGeneration{
        InvalidSpatialPnrGenerationReason::FrozenInput, accounting,
        "maximum candidate publications must be positive"};
  if (inputs.candidateWorkerCount == 0)
    return InvalidSpatialPnrGeneration{
        InvalidSpatialPnrGenerationReason::FrozenInput, accounting,
        "candidate worker count must be positive"};
  ExecutionResourceBudget executionBudget = inputs.executionBudget;
  if (executionBudget.cpuCores && *executionBudget.cpuCores == 0)
    executionBudget.cpuCores.reset();
  if (executionBudget.memoryBytes && *executionBudget.memoryBytes == 0)
    executionBudget.memoryBytes.reset();
  if (inputs.executionControl.stopRequested())
    return interruptedOutcome(SpatialPnrInterruptionStage::InputAdmission,
                              std::nullopt, accounting, {}, {}, resources);
  if (inputs.replayExpectation)
    if (auto failure = checkSpatialPnrReplayInvocation(inputs))
      return std::move(*failure);

  const auto &search = inputs.config.policy().search;
  const auto *policy = search.correctionPolicy();
  const auto *correction = inputs.correction;
  const bool hasBundle = correction && correction->policyBundle;
  const auto *replayReference =
      correction && correction->replay ? &*correction->replay : nullptr;
  const auto invalidInput = [&](std::string diagnostic) {
    return InvalidSpatialPnrGeneration{
        InvalidSpatialPnrGenerationReason::FrozenInput, accounting,
        std::move(diagnostic)};
  };
  if (policy && hasBundle == (replayReference != nullptr))
    return invalidInput("learned correction requires one policy bundle or "
                        "correction trace");
  if (!policy && (hasBundle || replayReference))
    return invalidInput("correction inputs require learned correction");
  std::uint64_t sharedPolicyBytes = 0;
  std::optional<evaluation::FinalizedModelParameterBundle> adoptedPolicy;
  std::optional<SpatialCorrectionTrace> replay;
  std::uint64_t replayInputStepLimit = 0;
  const learned::ScriptedPolicy *scorer = nullptr;
  if (policy) {
    if (inputs.preparedCanonicalSeed)
      return invalidInput("correction does not accept a transferred seed");
    auto limit = spatialCorrectionInputStepLimit(*policy, inputs.techMapping);
    if (!limit)
      return invalidInput(llvm::toString(limit.takeError()));
    if (replayReference) {
      auto imported = admitSpatialCorrectionReplay(*replayReference, inputs);
      if (inputs.executionControl.stopRequested()) {
        if (!imported)
          llvm::consumeError(imported.takeError());
        return interruptedOutcome(SpatialPnrInterruptionStage::InputAdmission,
                                  std::nullopt, accounting, {}, {}, resources);
      }
      if (!imported)
        return invalidInput(llvm::toString(imported.takeError()));
      replay.emplace(std::move(*imported));
      replayInputStepLimit = *limit;
    } else {
      auto bundle =
          admitSpatialCorrectionBundle(*correction->policyBundle, inputs.store);
      if (!bundle)
        return spatialCorrectionBundleFailure(bundle.takeError());
      adoptedPolicy.emplace(std::move(*bundle));
      const auto *parameters =
          adoptedPolicy->parametersIf<learned::AdoptedCorrectionPolicy>();
      if (!parameters)
        return invalidInput("bundle has no adopted correction policy");
      scorer = &parameters->scorer();
      trace.policyBundle = correction->policyBundle->reference;
    }
  }

  const auto mismatch = [&](std::string diagnostic) {
    return InvalidSpatialPnrGeneration{
        InvalidSpatialPnrGenerationReason::CorrectionTraceMismatch, accounting,
        std::move(diagnostic)};
  };
  const auto finish =
      [&](SpatialPnrGenerationOutcome outcome) -> SpatialPnrGenerationOutcome {
    if (!replay)
      return outcome;
    llvm::ArrayRef<ArtifactRootReference> candidates;
    if (const auto *generated = std::get_if<GeneratedSpatialMappings>(&outcome))
      candidates = generated->candidates;
    if (const auto *stopped =
            std::get_if<InterruptedSpatialPnrGeneration>(&outcome))
      candidates = stopped->candidates;
    if (!(describeSpatialCorrectionTraceOutcome(outcome) ==
          std::optional{replay->outcome}) ||
        candidates != llvm::ArrayRef(replay->candidates))
      return internal(InternalSpatialPnrGenerationReason::Correction,
                      accounting,
                      "replayed correction produced a different outcome or "
                      "finalized candidate set");
    return outcome;
  };
  const bool recordedInterruption =
      replay && std::holds_alternative<SpatialCorrectionTraceInterrupted>(
                    replay->outcome);
  const auto beforeRestartsInterrupted = [&] {
    return interruptedOutcome(
        SpatialPnrInterruptionStage::FrozenModelConstruction, std::nullopt,
        accounting, {}, {}, resources);
  };
  auto preflight = freezeSpatialPnrRestarts(inputs);
  if (std::holds_alternative<SpatialPnrInterruptionStage>(preflight) ||
      ((replay || inputs.replayExpectation) &&
       inputs.executionControl.stopRequested()))
    return beforeRestartsInterrupted();
  const auto endBeforeRestarts =
      [&](SpatialPnrGenerationOutcome outcome) -> SpatialPnrGenerationOutcome {
    if (!replay)
      return outcome;
    if (!describeSpatialCorrectionTraceOutcome(outcome))
      return outcome; // Frozen input validation or an owner failure.
    if (!replay->slots.empty())
      return mismatch("recorded slots did not reach restart processing");
    if (recordedInterruption)
      return finish(beforeRestartsInterrupted());
    return finish(std::move(outcome));
  };
  if (auto *failure = std::get_if<SpatialPnrGenerationOutcome>(&preflight))
    return endBeforeRestarts(std::move(*failure));

  const auto &prepared = std::get<SpatialPnrPreparedProblem>(preflight);
  const auto &problem = prepared.problem;
  const FabricDerivedContextBundle *derivedContexts =
      prepared.ownedContexts ? &*prepared.ownedContexts
                             : inputs.derivedContexts;
  std::vector<std::optional<SpatialRecordedCorrectionSlot>> replaySlots;
  if (replay) {
    if (replay->slots.empty() && recordedInterruption)
      return finish(beforeRestartsInterrupted());
    if (!replay->slots.empty()) {
      auto resolved = resolveSpatialCorrectionReplay(*replay, *problem,
                                                     replayInputStepLimit);
      if (inputs.executionControl.stopRequested()) {
        if (!resolved)
          llvm::consumeError(resolved.takeError());
        return beforeRestartsInterrupted();
      }
      if (!resolved)
        return mismatch(llvm::toString(resolved.takeError()));
      replaySlots = std::move(*resolved);
    }
  }
  auto preRestartFailure = checkSpatialPnrPreRestart(*problem, inputs);
  if ((replay || inputs.replayExpectation) &&
      inputs.executionControl.stopRequested())
    return beforeRestartsInterrupted();
  if (preRestartFailure)
    return endBeforeRestarts(std::move(*preRestartFailure));
  if (replay && replay->slots.empty())
    return mismatch("slotless trace reached restart processing");

  const std::uint32_t restartCount =
      inputs.config.policy().search.initializer.seedAttemptCount;
  const std::uint32_t executableRestartCount =
      replay ? llvm::count_if(replaySlots,
                              [](const auto &slot) { return slot.has_value(); })
             : restartCount;
  const bool firstVerifiedCandidate =
      inputs.config.policy().search.completionGoal ==
      ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  if (inputs.preparedCanonicalSeed) {
    const SpatialPathFinderSeedHandoff &handoff = *inputs.preparedCanonicalSeed;
    if (firstVerifiedCandidate || handoff.attemptOrdinal != 0 ||
        !handoff.problemCacheKey ||
        *handoff.problemCacheKey != problem->cacheKey() ||
        (handoff.seed.has_value() == handoff.failure.has_value()))
      return InvalidSpatialPnrGeneration{
          InvalidSpatialPnrGenerationReason::FrozenInput, accounting,
          "prepared Spatial seed handoff is incompatible with the selected "
          "completion goal or ordinal"};
    if (handoff.seed &&
        (!handoff.seed->candidate ||
         handoff.seed->attemptOrdinal != handoff.attemptOrdinal ||
         handoff.seed->candidate->problem().cacheKey() != problem->cacheKey()))
      return InvalidSpatialPnrGeneration{
          InvalidSpatialPnrGenerationReason::FrozenInput, accounting,
          "prepared Spatial seed handoff does not bind the exact frozen "
          "problem"};
  }
  auto optionScratchBytes =
      detail::boundSpatialAnnealingOptionScratch(*problem);
  if (!optionScratchBytes)
    return internal(InternalSpatialPnrGenerationReason::AccountingOverflow,
                    accounting, optionScratchBytes.takeError());

  std::uint64_t correctionScratchBytes = 0;
  std::uint64_t workerScratchReservationBytes = *optionScratchBytes;
  std::uint64_t sharedCorrectionBytes = 0;
  std::uint64_t samplingSeed = 0;
  if (policy && executableRestartCount != 0) {
    auto bound = detail::boundSpatialCorrectionStorage(*problem);
    if (!bound)
      return invalidInput(llvm::toString(bound.takeError()));
    correctionScratchBytes = bound->workerBytes;
    sharedCorrectionBytes = bound->sharedObservationBytes;
    if (scorer) {
      const auto inference =
          learned::boundCorrectionInference(*scorer, bound->inferenceShape);
      if (!inference)
        return invalidInput(
            "correction inference memory reservation overflows");
      auto workerBytes = llvm::checkedAddUnsigned(correctionScratchBytes,
                                                  inference->workerBytes);
      if (!workerBytes)
        return invalidInput("correction worker memory reservation overflows");
      correctionScratchBytes = *workerBytes;
      sharedPolicyBytes = inference->sharedBytes;
      auto traceBytes = detail::boundSpatialCorrectionTraceStorage(*problem);
      if (!traceBytes)
        return invalidInput(llvm::toString(traceBytes.takeError()));
      auto sharedCorrection =
          llvm::checkedAddUnsigned(sharedCorrectionBytes, *traceBytes);
      if (!sharedCorrection)
        return invalidInput("shared correction memory reservation overflows");
      sharedCorrectionBytes = *sharedCorrection;
    }
    const auto sharedProblemBytes = llvm::checkedAddUnsigned(
        problem->statistics().context.retainedBytes, sharedCorrectionBytes);
    const auto sharedBytes =
        sharedProblemBytes
            ? llvm::checkedAddUnsigned(sharedPolicyBytes, *sharedProblemBytes)
            : std::nullopt;
    if (!sharedBytes)
      return invalidInput("shared correction memory reservation overflows");
    workerScratchReservationBytes = correctionScratchBytes;
    if (scorer || (replay && executionBudget.memoryBytes &&
                   (restartCount == 1 || !replaySlots.front()))) {
      auto builtin =
          detail::boundSpatialCorrectionBuiltinScratch(*problem, *bound);
      if (!builtin)
        return invalidInput(llvm::toString(builtin.takeError()));
      const auto workerReservation =
          llvm::checkedAddUnsigned(correctionScratchBytes, *builtin);
      const auto minimum =
          workerReservation
              ? llvm::checkedAddUnsigned(*sharedBytes, *workerReservation)
              : std::nullopt;
      if (!minimum)
        return invalidInput(
            "correction invocation memory reservation overflows");
      workerScratchReservationBytes = *workerReservation;
      if (scorer && executionBudget.memoryBytes &&
          *executionBudget.memoryBytes < *minimum)
        return InternalSpatialPnrGeneration{
            InternalSpatialPnrGenerationReason::Correction, accounting,
            "execution memory budget cannot admit one correction worker",
            SpatialPnrExecutionAbort::ResourceExhausted};
      if (scorer && bound->inferenceShape.anchors != 0) {
        const auto seed = learned::correctionSamplingSeed();
        if (!seed)
          return InternalSpatialPnrGeneration{
              InternalSpatialPnrGenerationReason::Correction, accounting,
              "cannot initialize the correction sampling seed"};
        const auto problemSeed =
            llvm::support::endian::read64be(problem->cacheKey().bytes().data());
        samplingSeed =
            *seed ^ inputs.config.policy().determinism.masterSeed ^ problemSeed;
      }
    }
  }
  const FrozenSpatialPnrProblemHandle &frozenProblem = problem;
  std::vector<SpatialRestartResult> restartResults(restartCount);
  publications.prepare(restartCount);
  const auto finalizeRestart = [&](SpatialRestartResult &restart,
                                   std::uint32_t ordinal,
                                   std::uint64_t *admittedPublications) {
    if (restart.disposition != SpatialRestartDisposition::Candidate)
      return;
    if (inputs.executionControl.stopRequested()) {
      restart.disposition = SpatialRestartDisposition::Interrupted;
      restart.interruptionStage =
          SpatialPnrInterruptionStage::CandidateFinalization;
      restart.diagnostic = "execution control requested stop";
      return;
    }
    const auto failFinalization = [&](llvm::Error error) {
      restart.disposition = SpatialRestartDisposition::Internal;
      restart.internalReason =
          InternalSpatialPnrGenerationReason::CandidateFinalization;
      restart.abort = artifactAbort(error);
      restart.diagnostic = llvm::toString(std::move(error));
    };
    // Finalization owns the capped slot even if progress admission declines
    // the finalized Artifact or publication later deduplicates it.
    ++restart.accounting.publicationSlots;
    if (admittedPublications)
      ++*admittedPublications;
    auto finalized = finalizeSpatialMappingCandidate(
        *restart.candidate, inputs.dataflow, inputs.techMapping, inputs.fabric,
        inputs.constraints, inputs.store, &derivedContexts->handshakeContext());
    if (!finalized)
      return failFinalization(finalized.takeError());
    ++restart.accounting.finalizedRestarts;
    const auto &progress = finalized->view().progressClosure();
    if (progress.kind !=
        ::loom::mapping::MappingProgressClosureKind::ProvenNoClosedWaitSet) {
      restart.disposition = SpatialRestartDisposition::ProgressRejected;
      restart.diagnostic =
          "proof_not_established: " +
          ::loom::mapping::mappingProgressClosureReasonSpelling(
              progress.reason)
              .str();
      return;
    }
    restart.finalized.emplace(SpatialFinalizedRestart{
        finalized->reference(), summarizeCandidate(*restart.candidate)});
    publications.notify(ordinal, restart.finalized->reference,
                        restart.finalized->summary.objective);
    restart.candidate.reset();
  };
  std::atomic_uint32_t resultPrefixEnd{restartCount};
  bool resultPrefixClosed = false;
  struct RestartExecutionControl final {
    ExecutionControlView invocation;
    const std::atomic_uint32_t &resultPrefixEnd;
    std::uint32_t ordinal;
  };
  std::vector<std::uint8_t> completedRestarts(restartCount);
  if (replay) {
    for (std::uint32_t ordinal = 0; ordinal < restartCount; ++ordinal) {
      if (!replaySlots[ordinal]) {
        // Skipped ordinals are already terminal for ordered publication.
        restartResults[ordinal].disposition =
            SpatialRestartDisposition::Omitted;
        completedRestarts[ordinal] = 1;
      }
    }
  }
  std::mutex publicationMutex;
  std::uint32_t nextPublicationOrdinal = 0;
  std::uint64_t admittedPublications = 0;
  const auto runRestart = [&](std::uint32_t attempt) {
    const SpatialRecordedCorrectionSlot *recorded = nullptr;
    if (replay) {
      if (!replaySlots[attempt])
        return;
      recorded = &*replaySlots[attempt];
    }
    SpatialPathFinderSeedHandoffHandle handoff;
    if (attempt == 0)
      handoff = inputs.preparedCanonicalSeed;
    const RestartExecutionControl restartControl{
        inputs.executionControl, resultPrefixEnd, attempt};
    const ExecutionControlView control =
        firstVerifiedCandidate && !replay
            ? ExecutionControlView{
                  &restartControl,
                  [](const void *context) {
                    const auto &control =
                        *static_cast<const RestartExecutionControl *>(context);
                    return control.invocation.stopRequested() ||
                           control.ordinal >= control.resultPrefixEnd.load(
                                                  std::memory_order_acquire);
                  },
                  [](const void *context) {
                    return static_cast<const RestartExecutionControl *>(context)
                        ->invocation.remainingTime();
                  }}
            : inputs.executionControl;
    SpatialRestartResult result =
        policy ? runSpatialCorrectionRestart(frozenProblem, attempt,
                                             *correction, recorded, scorer,
                                             samplingSeed, control)
               : runSpatialRestart(frozenProblem, attempt, control,
                                   std::move(handoff));
    if (!firstVerifiedCandidate && !inputs.maximumCandidatePublications) {
      finalizeRestart(result, attempt, nullptr);
      restartResults[attempt] = std::move(result);
      return;
    }
    // Publication and FirstVerified selection admit only an ordinal prefix.
    // Later completed slots retain their actual work until the prefix closes.
    std::lock_guard<std::mutex> lock(publicationMutex);
    restartResults[attempt] = std::move(result);
    completedRestarts[attempt] = 1;
    while (nextPublicationOrdinal < resultPrefixEnd.load() &&
           completedRestarts[nextPublicationOrdinal]) {
      const std::uint32_t ordinal = nextPublicationOrdinal++;
      SpatialRestartResult &ready = restartResults[ordinal];
      if (!inputs.maximumCandidatePublications ||
          admittedPublications < *inputs.maximumCandidatePublications)
        finalizeRestart(ready, ordinal, &admittedPublications);
      if (firstVerifiedCandidate &&
          (ready.finalized ||
           ready.disposition == SpatialRestartDisposition::ProvenInfeasible)) {
        resultPrefixClosed = true;
        resultPrefixEnd.store(nextPublicationOrdinal, std::memory_order_release);
      }
    }
  };
  const bool calibrateWorkerMemory =
      !scorer && executionBudget.memoryBytes && restartCount > 1 &&
      (!replay || replaySlots.front().has_value());
  std::uint32_t firstPendingRestart = 0;
  const auto reserveWithBuiltinScratch = [&](std::uint64_t builtinBytes) {
    const auto reserved =
        llvm::checkedAddUnsigned(builtinBytes, correctionScratchBytes);
    return reserved ? llvm::checkedAddUnsigned(*reserved, *optionScratchBytes)
                    : std::nullopt;
  };
  if (calibrateWorkerMemory) {
    runRestart(0);
    // The option allowance covers allocations outside the retained scratch,
    // even when restart zero returns before preparing its search or tail.
    const auto &restart = restartResults.front();
    const auto builtinBytes = policy ? restart.workerScratchRetainedBytes
                                     : restart.workerScratchReservationBytes;
    const auto reserved = reserveWithBuiltinScratch(builtinBytes);
    if (!reserved)
      return internal(InternalSpatialPnrGenerationReason::AccountingOverflow,
                      accounting,
                      "Spatial worker scratch reservation overflows u64");
    workerScratchReservationBytes = *reserved;
    firstPendingRestart = 1;
  }
  detail::SpatialPnrWorkerAllocation workerAllocation =
      detail::resolveWorkerAllocation(
          inputs.candidateWorkerCount, restartCount, problem->statistics(),
          workerScratchReservationBytes, executionBudget, calibrateWorkerMemory,
          sharedPolicyBytes, sharedCorrectionBytes);
  if (calibrateWorkerMemory && !replay)
    workerAllocation.actualWorkerCount =
        std::max(1U, std::min(workerAllocation.actualWorkerCount,
                              resultPrefixEnd.load() - firstPendingRestart));
  if (replay)
    workerAllocation.actualWorkerCount =
        std::min(workerAllocation.actualWorkerCount,
                 std::max(1U, executableRestartCount - firstPendingRestart));
  const std::uint32_t workerCount = workerAllocation.actualWorkerCount;
  workerAllocation.serialPrefix =
      firstVerifiedCandidate && !replay && workerCount == 1;
  workerAllocation.correctionScratchReservationBytes = correctionScratchBytes;
  auto emitExecutionStatisticsOnExit = llvm::scope_exit([&] {
    detail::emitInvocationExecutionStatistics(
        workerAllocation, problem->statistics(), executionBudget, resources,
        inputs.preparedCanonicalSeed != nullptr, invocationWorkers != nullptr);
  });

  const auto keepStartingRestarts = [&] {
    return (!scorer && !replay && !inputs.replayExpectation &&
            !search.spatialAnnealingOptions()) ||
           !inputs.executionControl.stopRequested();
  };
  if (executableRestartCount == 0) {
    firstPendingRestart = restartCount;
  } else if (workerCount == 1) {
    while (firstPendingRestart <
               (replay ? restartCount : resultPrefixEnd.load()) &&
           keepStartingRestarts())
      runRestart(firstPendingRestart++);
  } else {
    std::optional<llvm::DefaultThreadPool> ownedWorkers;
    if (!invocationWorkers)
      ownedWorkers.emplace(llvm::heavyweight_hardware_concurrency(
          static_cast<unsigned>(workerCount)));
    llvm::ThreadPoolTaskGroup restarts(invocationWorkers ? *invocationWorkers
                                                         : *ownedWorkers);
    if (firstVerifiedCandidate && !replay) {
      // A wave bounds both active workers and completed unselected state.
      while (firstPendingRestart < resultPrefixEnd.load() &&
             !inputs.executionControl.stopRequested()) {
        const std::uint32_t waveEnd = firstPendingRestart +
            std::min(workerCount, restartCount - firstPendingRestart);
        for (; firstPendingRestart != waveEnd; ++firstPendingRestart)
          restarts.async(runRestart, firstPendingRestart);
        restarts.wait();
      }
    } else {
      std::atomic_uint64_t nextRestart{firstPendingRestart};
      for (std::uint32_t worker = 0; worker != workerCount; ++worker)
        restarts.async([&] {
          while (keepStartingRestarts()) {
            const std::uint64_t attempt =
                nextRestart.fetch_add(1, std::memory_order_relaxed);
            if (attempt >= restartCount)
              break;
            runRestart(static_cast<std::uint32_t>(attempt));
          }
        });
      // Waiting runs child work in the borrowed pool without an idle parent.
      restarts.wait();
      firstPendingRestart =
          std::min<std::uint64_t>(restartCount, nextRestart.load());
    }
  }
  restartResults.resize(firstPendingRestart);
  const std::uint32_t resultRestartCount =
      std::min(firstPendingRestart, resultPrefixEnd.load());
  llvm::MutableArrayRef<SpatialRestartResult> resultRestarts(
      restartResults.data(), resultRestartCount);
  if (firstVerifiedCandidate) {
    const auto startedCount =
        [](llvm::ArrayRef<SpatialRestartResult> restarts) {
          return llvm::count_if(restarts,
                                [](const SpatialRestartResult &restart) {
                                  return restart.disposition !=
                                         SpatialRestartDisposition::Omitted;
                                });
        };
    const auto started = startedCount(restartResults);
    const auto prefix = startedCount(resultRestarts);
    mapping_debug::emit(
        mapping_debug::Level::Summary, mapping_debug::Stage::SpatialPnr,
        mapping_debug::Event::Statistics, [&](llvm::json::Object &fields) {
          fields["statistics_kind"] = "spatial_first_verified_prefix";
          fields["result_prefix_restart_count"] = prefix;
          fields["started_restart_count"] = started;
          fields["speculative_suffix_restart_count"] = started - prefix;
        });
  }
  for (const SpatialRestartResult &restart : restartResults)
    workerAllocation.maximumObservedWorkerScratchBytes =
        std::max(workerAllocation.maximumObservedWorkerScratchBytes,
                 restart.workerScratchRetainedBytes);
  if (!scorer && !executionBudget.memoryBytes) {
    const auto reserved = reserveWithBuiltinScratch(
        workerAllocation.maximumObservedWorkerScratchBytes);
    if (!reserved)
      return internal(InternalSpatialPnrGenerationReason::AccountingOverflow,
                      accounting,
                      "Spatial worker scratch reservation overflows u64");
    workerAllocation.workerScratchReservationBytes = *reserved;
  }

  std::vector<ArtifactRootReference> candidates;
  bool semanticLimitReached = false;
  bool proofNotEstablished = false;
  std::string staticProgressDiagnostic;
  const SpatialRestartResult *incompleteRepresentative = nullptr;
  const SpatialRestartResult *semanticLimitRepresentative = nullptr;
  const SpatialRestartResult *interruptedRepresentative = nullptr;
  std::optional<std::uint32_t> interruptedOrdinal;
  std::optional<SpatialPnrGenerationAccounting> formalAccounting;
  llvm::Error accountingErrors = llvm::Error::success();
  for (const auto indexedRestart : llvm::enumerate(restartResults)) {
    // Preserve the canonical work before adding any speculative suffix rows.
    if (indexedRestart.index() == resultRestartCount)
      formalAccounting = accounting;
    SpatialRestartResult &restart = indexedRestart.value();
    if (restart.disposition == SpatialRestartDisposition::Omitted)
      continue;
    accountingErrors = llvm::joinErrors(
        std::move(accountingErrors),
        accumulateRestartAccounting(restart.accounting, accounting));
    const bool requireClosedWork =
        restart.disposition != SpatialRestartDisposition::Interrupted &&
        restart.disposition != SpatialRestartDisposition::Internal;
    accountingErrors = llvm::joinErrors(
        std::move(accountingErrors),
        verifySpatialPnrWorkAccounting(restart.accounting, requireClosedWork));
    const bool contributesToResult = indexedRestart.index() < resultRestartCount;
    if (restart.correctionTransitions) {
      auto &transitions = *restart.correctionTransitions;
      auto stop = classifySpatialCorrectionSlot(restart, contributesToResult);
      if (stop)
        trace.slots.push_back({indexedRestart.index(),
                               std::move(transitions.decisions),
                               transitions.ending, *stop});
      else
        trace.fatalSlots.emplace_back(indexedRestart.index(),
                                      std::move(transitions));
    }
    emitSpatialCorrectionRestart(
        static_cast<std::uint32_t>(indexedRestart.index()), restart,
        spelling(restart.disposition),
        restart.disposition == SpatialRestartDisposition::Interrupted
            ? spatialPnrInterruptionStageSpelling(restart.interruptionStage)
            : spelling(restart.internalReason));
    if (policy)
      mapping_debug::emit(
          mapping_debug::Level::Summary, mapping_debug::Stage::SpatialPnr,
          mapping_debug::Event::Statistics, [&](llvm::json::Object &fields) {
            fields["statistics_kind"] = "spatial_correction_work";
            fields["restart_ordinal"] = indexedRestart.index();
            projectSpatialWork(fields, restart.accounting);
          });
    emitRestartFailure(static_cast<std::uint32_t>(indexedRestart.index()),
                       restart, contributesToResult);
    if ((contributesToResult || replay) &&
        restart.disposition == SpatialRestartDisposition::Interrupted &&
        (!interruptedRepresentative ||
         (interruptedRepresentative->accounting.preparedSeeds == 0 &&
          restart.accounting.preparedSeeds != 0))) {
      interruptedRepresentative = &restart;
      interruptedOrdinal = static_cast<std::uint32_t>(indexedRestart.index());
    }
  }

  for (const auto &restart : resultRestarts) {
    if (restart.abort) {
      llvm::consumeError(std::move(accountingErrors));
      return InternalSpatialPnrGeneration{restart.internalReason, accounting,
                                          restart.diagnostic, restart.abort};
    }
  }
  if (accountingErrors)
    return internal(InternalSpatialPnrGenerationReason::AccountingOverflow,
                    accounting, std::move(accountingErrors));

  for (const SpatialRestartResult &restart : restartResults)
    if (restart.disposition == SpatialRestartDisposition::Internal &&
        restart.internalReason ==
            InternalSpatialPnrGenerationReason::AccountingOverflow)
      return internal(restart.internalReason, accounting, restart.diagnostic);

  const auto replayInterrupted = [&]() -> SpatialPnrGenerationOutcome {
    std::vector<ArtifactRootReference> published;
    for (const auto &restart : resultRestarts)
      if (restart.finalized)
        published.push_back(restart.finalized->reference);
    return interruptedOutcome(
        interruptedRepresentative
            ? interruptedRepresentative->interruptionStage
            : SpatialPnrInterruptionStage::CandidateFinalization,
        interruptedOrdinal, accounting, std::move(published), resultRestarts,
        resources, &frozenProblem->objectiveProgram());
  };
  if ((replay || inputs.replayExpectation) &&
      (interruptedRepresentative || inputs.executionControl.stopRequested()))
    return replayInterrupted();

  for (const SpatialRestartResult &restart : restartResults)
    if (restart.disposition ==
        SpatialRestartDisposition::CorrectionTraceMismatch)
      return InvalidSpatialPnrGeneration{
          InvalidSpatialPnrGenerationReason::CorrectionTraceMismatch,
          accounting, restart.diagnostic};

  if (!trace.fatalSlots.empty()) {
    const auto &restart = restartResults[trace.fatalSlots.front().first];
    return internal(restart.internalReason, accounting, restart.diagnostic);
  }

  if (replay) {
    for (const auto &restart : restartResults)
      if (restart.disposition == SpatialRestartDisposition::Internal)
        return InternalSpatialPnrGeneration{restart.internalReason, accounting,
                                            restart.diagnostic, restart.abort};
    if (firstVerifiedCandidate) {
      const std::uint32_t prefixEnd = resultPrefixEnd.load();
      for (const auto &slot : replay->slots) {
        if (slot.stop == SpatialCorrectionSlotStop::SuffixFailed &&
            (!resultPrefixClosed || slot.restartOrdinal < prefixEnd))
          return mismatch(
              "recorded suffix failure is within the result prefix");
        if (slot.stop == SpatialCorrectionSlotStop::Completed &&
            slot.restartOrdinal >= prefixEnd &&
            restartResults[slot.restartOrdinal].disposition ==
                SpatialRestartDisposition::Candidate)
          return mismatch("recorded suffix candidate never received a "
                          "publication decision");
      }
      if (!recordedInterruption &&
          llvm::any_of(llvm::ArrayRef(replaySlots).take_front(prefixEnd),
                       [](const auto &slot) { return !slot; }))
        return mismatch("recorded result prefix is missing a Completed slot");
    }
  }

  const bool hasCandidateRestart =
      llvm::any_of(restartResults, [](const SpatialRestartResult &restart) {
        return restart.disposition == SpatialRestartDisposition::Candidate ||
               restart.disposition ==
                   SpatialRestartDisposition::ProgressRejected;
      });
  if (hasCandidateRestart &&
      llvm::any_of(restartResults, [](const SpatialRestartResult &restart) {
        return restart.disposition == SpatialRestartDisposition::ProvenInfeasible;
      }))
    return internal(
        InternalSpatialPnrGenerationReason::CandidateVerification, accounting,
        "one restart proved global infeasibility while another produced "
        "a verified candidate");
  if (recordedInterruption)
    return finish(replayInterrupted());

  std::optional<mapping_debug::ClosureStatus> terminationCause;
  for (SpatialRestartResult &restart : resultRestarts) {
    if (restart.terminationCause)
      terminationCause = restart.terminationCause;
    switch (restart.disposition) {
    case SpatialRestartDisposition::Candidate:
      semanticLimitReached |= restart.semanticLimitReached;
      if (restart.finalized)
        candidates.push_back(restart.finalized->reference);
      continue;
    case SpatialRestartDisposition::ProgressRejected:
      proofNotEstablished = true;
      if (staticProgressDiagnostic.empty())
        staticProgressDiagnostic = restart.diagnostic;
      continue;
    case SpatialRestartDisposition::ProvenInfeasible: {
      emitInvocationAccounting(
          accounting, mapping_debug::ClosureStatus::ProvenInfeasible, 0);
      const bool hasGraphBoundaryHall =
          restart.graphBoundaryEndpointHall.has_value();
      return finish(ProvenInfeasibleSpatialMapping{
          accounting, std::move(restart.diagnostic),
          std::move(restart.graphBoundaryEndpointHall),
          hasGraphBoundaryHall
              ? SpatialPnrInfeasibilityProofKind::GraphBoundaryEndpointHall
              : SpatialPnrInfeasibilityProofKind::InitializerRelation,
          std::nullopt, formalAccounting});
    }
    case SpatialRestartDisposition::Incomplete:
    case SpatialRestartDisposition::UnplacedRealizations:
      semanticLimitReached |= restart.semanticLimitReached;
      proofNotEstablished |= !restart.semanticLimitReached;
      preferPreparedRestart(restart, incompleteRepresentative);
      if (restart.semanticLimitReached)
        preferPreparedRestart(restart, semanticLimitRepresentative);
      continue;
    case SpatialRestartDisposition::Interrupted:
    case SpatialRestartDisposition::Omitted:
      continue;
    case SpatialRestartDisposition::CorrectionTraceMismatch:
      llvm_unreachable("correction trace mismatch already reduced");
    case SpatialRestartDisposition::Internal:
      return internal(restart.internalReason, accounting, restart.diagnostic);
    }
  }

  if (interruptedRepresentative || inputs.executionControl.stopRequested())
    return interruptedOutcome(
        interruptedRepresentative
            ? interruptedRepresentative->interruptionStage
            : SpatialPnrInterruptionStage::CandidateFinalization,
        interruptedOrdinal, accounting, std::move(candidates), resultRestarts,
        resources, &frozenProblem->objectiveProgram());

  if (!candidates.empty()) {
    llvm::sort(candidates, artifactRootReferenceLess);
    candidates.erase(std::unique(candidates.begin(), candidates.end()),
                     candidates.end());
    // A published candidate completes the FirstVerified goal even when an
    // earlier restart could not establish progress. Those restart diagnostics
    // remain recorded, but do not invalidate the independently verified result.
    if (firstVerifiedCandidate) {
      proofNotEstablished = false;
      semanticLimitReached = true;
    }
    const mapping_debug::ClosureStatus closureStatus =
        proofNotEstablished ? mapping_debug::ClosureStatus::ProofNotEstablished
        : semanticLimitReached
            ? mapping_debug::ClosureStatus::SemanticLimitReached
            : mapping_debug::ClosureStatus::Closed;
    emitInvocationAccounting(accounting, closureStatus, candidates.size());
    return finish(GeneratedSpatialMappings{
        std::move(candidates),
        proofNotEstablished ? PnrGenerationTermination::ProofNotEstablished
        : semanticLimitReached
            ? PnrGenerationTermination::SemanticLimitReached
            : PnrGenerationTermination::FixedAttemptsCompleted,
        accounting, std::nullopt, terminationCause, formalAccounting});
  }
  if (llvm::none_of(resultRestarts,
                    [](const SpatialRestartResult &restart) {
                      return restart.accounting.preparedSeeds != 0;
                    }) &&
      !semanticLimitReached) {
    emitInvocationAccounting(
        accounting, mapping_debug::ClosureStatus::ProofNotEstablished, 0);
    return finish(IncompleteSpatialPnrGeneration{
        IncompleteSpatialPnrGenerationReason::NoPreparedSeed, accounting,
        !incompleteRepresentative
            ? "no fixed initializer slot produced a prepared Spatial candidate"
            : incompleteRepresentative->diagnostic});
  }
  const SpatialRestartResult *representative = semanticLimitReached
                                                   ? semanticLimitRepresentative
                                                   : incompleteRepresentative;
  auto fifoCapacityShortfall =
      projectFifoCapacityShortfall(incompleteRepresentative);
  if (!fifoCapacityShortfall)
    return internal(InternalSpatialPnrGenerationReason::CandidateVerification,
                    accounting, fifoCapacityShortfall.takeError());
  emitInvocationAccounting(
      accounting,
      proofNotEstablished ? mapping_debug::ClosureStatus::ProofNotEstablished
      : semanticLimitReached
          ? mapping_debug::ClosureStatus::SemanticLimitReached
          : mapping_debug::ClosureStatus::ProofNotEstablished,
      0);
  return finish(IncompleteSpatialPnrGeneration{
      proofNotEstablished
          ? IncompleteSpatialPnrGenerationReason::ProofNotEstablished
      : semanticLimitReached
          ? IncompleteSpatialPnrGenerationReason::SemanticLimitReached
          : IncompleteSpatialPnrGenerationReason::ProofNotEstablished,
      accounting,
      !staticProgressDiagnostic.empty() ? std::move(staticProgressDiagnostic)
      : !representative
          ? "no fixed restart reached independent final verification"
          : representative->diagnostic,
      std::move(*fifoCapacityShortfall), std::nullopt, terminationCause});
}

SpatialPnrGenerationOutcome
generateSpatialMappingsImpl(const SpatialPnrGenerationInputs &inputs,
                            llvm::ThreadPoolInterface *workers) {
  SpatialCorrectionInvocationTrace trace;
  SpatialPnrReplayPublications publications(inputs);
  auto outcome =
      runSpatialMappingInvocation(inputs, workers, trace, publications);
  if (inputs.replayExpectation)
    return finishSpatialPnrReplay(inputs.replayExpectation->result,
                                  std::move(outcome), publications);
  return finishSpatialCorrectionInvocation(inputs, std::move(outcome),
                                           std::move(trace));
}

} // namespace

SpatialPnrGenerationOutcome
generateSpatialMappings(const SpatialPnrGenerationInputs &inputs) {
  return generateSpatialMappingsImpl(inputs, nullptr);
}

SpatialPnrGenerationOutcome
generateSpatialMappings(const SpatialPnrGenerationInputs &inputs,
                        llvm::ThreadPoolInterface &workers) {
  return generateSpatialMappingsImpl(inputs, &workers);
}

} // namespace loom::pnr
