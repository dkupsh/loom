#include "PnR/SpatialPnrGenerator.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace loomml {
namespace {
using namespace loom::pnr;

template <typename Outcome>
nb::class_<Outcome> bindOutcome(nb::module_ &module, const char *name) {
  return nb::class_<Outcome>(module, name)
      .def_ro("accounting", &Outcome::accounting);
}

template <typename Outcome>
void bindFailure(nb::module_ &module, const char *name) {
  bindOutcome<Outcome>(module, name)
      .def_ro("reason", &Outcome::reason)
      .def_ro("diagnostic", &Outcome::diagnostic);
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
  using Termination = PnrGenerationTermination;
  nb::enum_<Termination>(module, "SpatialPnrTermination")
      .value("FixedAttemptsCompleted", Termination::FixedAttemptsCompleted)
      .value("SemanticLimitReached", Termination::SemanticLimitReached)
      .value("ProofNotEstablished", Termination::ProofNotEstablished);
  bindOutcome<GeneratedSpatialMappings>(module, "SpatialPnrGenerated")
      .def_ro("candidates", &GeneratedSpatialMappings::candidates)
      .def_ro("termination", &GeneratedSpatialMappings::termination);
  bindOutcome<ProvenInfeasibleSpatialMapping>(module,
                                              "SpatialPnrProvenInfeasible")
      .def_ro("diagnostic", &ProvenInfeasibleSpatialMapping::diagnostic)
      .def_ro("proof_kind", &ProvenInfeasibleSpatialMapping::proofKind);
  bindOutcome<InterruptedSpatialPnrGeneration>(module, "SpatialPnrInterrupted")
      .def_ro("candidates", &InterruptedSpatialPnrGeneration::candidates);
  bindFailure<IncompleteSpatialPnrGeneration>(module, "SpatialPnrIncomplete");
  bindFailure<UnsupportedSpatialPnrGeneration>(module, "SpatialPnrUnsupported");
  bindFailure<InvalidSpatialPnrGeneration>(module, "SpatialPnrInvalid");
  bindFailure<InternalSpatialPnrGeneration>(module, "SpatialPnrInternalError");
}

} // namespace loomml
