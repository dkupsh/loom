#include "PnR/SpatialPnrGenerator.h"

#include <array>
#include <system_error>
#include <utility>

namespace loom::pnr {

llvm::Error
verifySpatialPnrWorkAccounting(const SpatialPnrGenerationAccounting &accounting,
                               bool requireClosedWork) {
  const std::array<std::pair<std::uint64_t, std::uint64_t>, 12> counters = {{
      {accounting.plannedSeedAttemptSlots, accounting.seedAttemptSlots},
      {accounting.plannedInitializerAssignmentAttempts,
       accounting.initializerAssignmentAttempts},
      {accounting.plannedEndpointExpansionSlots,
       accounting.endpointExpansionSlots},
      {accounting.plannedNegotiationIterationSlots,
       accounting.negotiationIterationSlots},
      {accounting.plannedCalibrationProposalSlots,
       accounting.calibrationProposalSlots},
      {accounting.plannedAnnealingBaseProposalSlots,
       accounting.annealingBaseProposalSlots},
      {accounting.plannedAnnealingMovableProposalSlots,
       accounting.annealingMovableProposalSlots},
      {accounting.plannedExactRepairRegionDecisions,
       accounting.exactRepairRegionDecisions},
      {accounting.plannedExactRepairSolverCalls,
       accounting.exactRepairSolverCalls},
      {accounting.plannedCorrectionSteps, accounting.correctionSteps},
      {accounting.plannedLocalTransferAdoptionProbes,
       accounting.localTransferAdoptionProbes},
      {accounting.plannedFinalClosureAttempts, accounting.finalClosureAttempts},
  }};
  for (const auto [planned, consumed] : counters) {
    if (consumed > planned)
      return llvm::createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Spatial PnR consumed work exceeds planned work");
    if (requireClosedWork && planned != consumed)
      return llvm::createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Spatial PnR completed with admitted work still live");
  }
  return llvm::Error::success();
}

} // namespace loom::pnr
