#include "PnR/SpatialPnrGenerator.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <type_traits>

namespace nb = nanobind;

namespace loomml {
namespace {
using namespace loom::pnr;

template <typename Outcome>
nb::class_<Outcome> bindOutcome(nb::module_ &module, const char *name) {
  auto cls = nb::class_<Outcome>(module, name)
                 .def_ro("accounting", &Outcome::accounting);
  if constexpr (!std::is_same_v<Outcome, InvalidSpatialPnrGeneration> &&
                !std::is_same_v<Outcome, InternalSpatialPnrGeneration>)
    cls.def_ro("correction_trace", &Outcome::correctionTrace);
  return cls;
}

template <typename Outcome>
auto bindFailure(nb::module_ &module, const char *name) {
  auto cls = bindOutcome<Outcome>(module, name);
  cls.def_ro("reason", &Outcome::reason)
      .def_ro("diagnostic", &Outcome::diagnostic);
  return cls;
}

void bindInterruption(nb::module_ &module) {
  using Stage = SpatialPnrInterruptionStage;
  nb::enum_<Stage>(module, "SpatialPnrInterruptionStage")
      .value("InputAdmission", Stage::InputAdmission)
      .value("FrozenModelConstruction", Stage::FrozenModelConstruction)
      .value("SeedConstruction", Stage::SeedConstruction)
      .value("Correction", Stage::Correction)
      .value("Annealing", Stage::Annealing)
      .value("ExactRepair", Stage::ExactRepair)
      .value("FinalClosure", Stage::FinalClosure)
      .value("CandidateVerification", Stage::CandidateVerification)
      .value("CandidateFinalization", Stage::CandidateFinalization);
  using Frontier = SpatialPnrSearchFrontier;
  nb::class_<Frontier>(module, "SpatialPnrSearchFrontier")
      .def_ro("restart_ordinal", &Frontier::restartOrdinal)
      .def_ro("seed_attempt_slots", &Frontier::seedAttemptSlots)
      .def_ro("prepared_seeds", &Frontier::preparedSeeds)
      .def_ro("initializer_assignment_attempts",
              &Frontier::initializerAssignmentAttempts)
      .def_ro("endpoint_expansion_slots", &Frontier::endpointExpansionSlots)
      .def_ro("negotiation_iteration_slots",
              &Frontier::negotiationIterationSlots)
      .def_ro("calibration_proposal_slots", &Frontier::calibrationProposalSlots)
      .def_ro("annealing_base_proposal_slots",
              &Frontier::annealingBaseProposalSlots)
      .def_ro("annealing_movable_proposal_slots",
              &Frontier::annealingMovableProposalSlots)
      .def_ro("exact_repair_solver_calls", &Frontier::exactRepairSolverCalls)
      .def_ro("local_transfer_adoption_probes",
              &Frontier::localTransferAdoptionProbes)
      .def_ro("final_closure_attempts", &Frontier::finalClosureAttempts)
      .def_ro("finalized_restarts", &Frontier::finalizedRestarts)
      .def_ro("publication_slots", &Frontier::publicationSlots)
      .def_ro("correction_steps", &Frontier::correctionSteps);
  using Residual = SpatialPnrClosureResidual;
  nb::class_<Residual>(module, "SpatialPnrClosureResidual")
      .def_ro("violation_values", &Residual::violationValues)
      .def_ro("retained_candidates", &Residual::retainedCandidates);
  using Resources = loom::ExecutionResourceStatistics;
  nb::class_<Resources>(module, "SpatialPnrResourceStatistics")
      .def_ro("active_wall_time_ns", &Resources::activeWallTimeNanoseconds)
      .def_ro("allocated_memory_bytes", &Resources::allocatedMemoryBytes)
      .def_ro("current_resident_memory_bytes",
              &Resources::currentResidentMemoryBytes)
      .def_ro("peak_resident_memory_bytes", &Resources::peakResidentMemoryBytes)
      .def_ro("process_cpu_time_delta_ns",
              &Resources::processCpuTimeDeltaNanoseconds);
  using Snapshot = SpatialPnrInterruptionSnapshot;
  nb::class_<Snapshot>(module, "SpatialPnrInterruptionSnapshot")
      .def_ro("stage", &Snapshot::stage)
      .def_ro("frontier", &Snapshot::frontier)
      .def_ro("best_selected_rank", &Snapshot::bestSelectedRank)
      .def_ro("closure_residual", &Snapshot::closureResidual)
      .def_ro("resources", &Snapshot::resources);
  bindOutcome<InterruptedSpatialPnrGeneration>(module, "SpatialPnrInterrupted")
      .def_ro("candidates", &InterruptedSpatialPnrGeneration::candidates)
      .def_ro("snapshot", &InterruptedSpatialPnrGeneration::snapshot);
}
} // namespace

void bindSpatialPnrOutcomes(nb::module_ &module) {
  using Work = SpatialPnrGenerationAccounting;
  nb::class_<Work>(module, "SpatialPnrAccounting")
      .def_ro("planned_seed_attempt_slots", &Work::plannedSeedAttemptSlots)
      .def_ro("planned_initializer_assignment_attempts",
              &Work::plannedInitializerAssignmentAttempts)
      .def_ro("planned_endpoint_expansion_slots",
              &Work::plannedEndpointExpansionSlots)
      .def_ro("planned_negotiation_iteration_slots",
              &Work::plannedNegotiationIterationSlots)
      .def_ro("planned_calibration_proposal_slots",
              &Work::plannedCalibrationProposalSlots)
      .def_ro("planned_annealing_base_proposal_slots",
              &Work::plannedAnnealingBaseProposalSlots)
      .def_ro("planned_annealing_movable_proposal_slots",
              &Work::plannedAnnealingMovableProposalSlots)
      .def_ro("planned_exact_repair_region_decisions",
              &Work::plannedExactRepairRegionDecisions)
      .def_ro("planned_exact_repair_solver_calls",
              &Work::plannedExactRepairSolverCalls)
      .def_ro("planned_correction_steps", &Work::plannedCorrectionSteps)
      .def_ro("planned_local_transfer_adoption_probes",
              &Work::plannedLocalTransferAdoptionProbes)
      .def_ro("planned_final_closure_attempts",
              &Work::plannedFinalClosureAttempts)
      .def_ro("seed_attempt_slots", &Work::seedAttemptSlots)
      .def_ro("prepared_seeds", &Work::preparedSeeds)
      .def_ro("initializer_assignment_attempts",
              &Work::initializerAssignmentAttempts)
      .def_ro("endpoint_expansion_slots", &Work::endpointExpansionSlots)
      .def_ro("negotiation_iteration_slots", &Work::negotiationIterationSlots)
      .def_ro("calibration_proposal_slots", &Work::calibrationProposalSlots)
      .def_ro("annealing_base_proposal_slots",
              &Work::annealingBaseProposalSlots)
      .def_ro("annealing_movable_proposal_slots",
              &Work::annealingMovableProposalSlots)
      .def_ro("annealing_accepted_actions", &Work::annealingAcceptedActions)
      .def_ro("exact_repair_invocations", &Work::exactRepairInvocations)
      .def_ro("exact_repair_region_decisions",
              &Work::exactRepairRegionDecisions)
      .def_ro("exact_repair_solver_calls", &Work::exactRepairSolverCalls)
      .def_ro("correction_steps", &Work::correctionSteps)
      .def_ro("local_transfer_adoption_probes",
              &Work::localTransferAdoptionProbes)
      .def_ro("adopted_local_transfers", &Work::adoptedLocalTransfers)
      .def_ro("final_closure_attempts", &Work::finalClosureAttempts)
      .def_ro("finalized_restarts", &Work::finalizedRestarts)
      .def_ro("publication_slots", &Work::publicationSlots);
  using Cause = loom::mapping_debug::ClosureStatus;
  constexpr auto budgetCause = Cause::RouteExpansionBudgetExhausted;
  nb::enum_<Cause>(module, "SpatialPnrClosureStatus")
      .value(loom::mapping_debug::closureStatusSpelling(budgetCause).data(),
             budgetCause);
  using Termination = PnrGenerationTermination;
  nb::enum_<Termination>(module, "SpatialPnrTermination")
      .value("FixedAttemptsCompleted", Termination::FixedAttemptsCompleted)
      .value("SemanticLimitReached", Termination::SemanticLimitReached)
      .value("ProofNotEstablished", Termination::ProofNotEstablished);
  bindOutcome<GeneratedSpatialMappings>(module, "SpatialPnrGenerated")
      .def_ro("candidates", &GeneratedSpatialMappings::candidates)
      .def_ro("termination", &GeneratedSpatialMappings::termination)
      .def_ro("termination_cause", &GeneratedSpatialMappings::terminationCause);
  bindOutcome<ProvenInfeasibleSpatialMapping>(module,
                                              "SpatialPnrProvenInfeasible")
      .def_ro("diagnostic", &ProvenInfeasibleSpatialMapping::diagnostic)
      .def_ro("proof_kind", &ProvenInfeasibleSpatialMapping::proofKind);
  bindInterruption(module);
  bindFailure<IncompleteSpatialPnrGeneration>(module, "SpatialPnrIncomplete")
      .def_ro("termination_cause",
              &IncompleteSpatialPnrGeneration::terminationCause);
  bindFailure<UnsupportedSpatialPnrGeneration>(module, "SpatialPnrUnsupported");
  bindFailure<InvalidSpatialPnrGeneration>(module, "SpatialPnrInvalid");
  using Abort = SpatialPnrExecutionAbort;
  nb::enum_<Abort>(module, "SpatialPnrExecutionAbort")
      .value("ResourceExhausted", Abort::ResourceExhausted)
      .value("ArtifactIO", Abort::ArtifactIO)
      .value("ArtifactIntegrity", Abort::ArtifactIntegrity);
  using Internal = InternalSpatialPnrGeneration;
  bindOutcome<Internal>(module, "SpatialPnrInternalError")
      .def_ro("reason", &Internal::reason)
      .def_ro("diagnostic", &Internal::diagnostic)
      .def_ro("abort", &Internal::abort);
}

} // namespace loomml
