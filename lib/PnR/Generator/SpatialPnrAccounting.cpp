#include "SpatialPnrAccounting.h"

#include "PnR/SpatialPnrGenerator.h"

#include <array>
#include <system_error>
#include <utility>

namespace loom::pnr {

llvm::Error detail::checkedSpatialPnrAdd(std::uint64_t amount,
                                         std::uint64_t &target,
                                         llvm::StringRef subject) {
  if (amount > std::numeric_limits<std::uint64_t>::max() - target)
    return llvm::createStringError(
        std::make_error_code(std::errc::value_too_large),
        "Spatial PnR accounting overflow: " + subject);
  target += amount;
  return llvm::Error::success();
}

SpatialPnrWorkLedgerView
detail::canonicalSpatialWorkLedger(SpatialPnrGenerationAccounting &accounting) {
  std::array<SpatialPnrWorkCounterRef, spatialPnrWorkKindCount> counters{};
  const auto bind = [&](SpatialPnrWorkKind kind, std::uint64_t &planned,
                        std::uint64_t &consumed) {
    counters[static_cast<std::size_t>(kind)] = {&planned, &consumed};
  };
  bind(SpatialPnrWorkKind::SeedAttempt, accounting.plannedSeedAttemptSlots,
       accounting.seedAttemptSlots);
  bind(SpatialPnrWorkKind::InitializerAssignment,
       accounting.plannedInitializerAssignmentAttempts,
       accounting.initializerAssignmentAttempts);
  bind(SpatialPnrWorkKind::EndpointExpansion,
       accounting.plannedEndpointExpansionSlots,
       accounting.endpointExpansionSlots);
  bind(SpatialPnrWorkKind::NegotiationIteration,
       accounting.plannedNegotiationIterationSlots,
       accounting.negotiationIterationSlots);
  bind(SpatialPnrWorkKind::CalibrationProposal,
       accounting.plannedCalibrationProposalSlots,
       accounting.calibrationProposalSlots);
  bind(SpatialPnrWorkKind::AnnealingBaseProposal,
       accounting.plannedAnnealingBaseProposalSlots,
       accounting.annealingBaseProposalSlots);
  bind(SpatialPnrWorkKind::AnnealingMovableProposal,
       accounting.plannedAnnealingMovableProposalSlots,
       accounting.annealingMovableProposalSlots);
  bind(SpatialPnrWorkKind::ExactRepairRegionDecision,
       accounting.plannedExactRepairRegionDecisions,
       accounting.exactRepairRegionDecisions);
  bind(SpatialPnrWorkKind::ExactRepairSolverCall,
       accounting.plannedExactRepairSolverCalls,
       accounting.exactRepairSolverCalls);
  bind(SpatialPnrWorkKind::CorrectionStep, accounting.plannedCorrectionSteps,
       accounting.correctionSteps);
  bind(SpatialPnrWorkKind::LocalTransferAdoptionProbe,
       accounting.plannedLocalTransferAdoptionProbes,
       accounting.localTransferAdoptionProbes);
  bind(SpatialPnrWorkKind::FinalClosureAttempt,
       accounting.plannedFinalClosureAttempts, accounting.finalClosureAttempts);
  return SpatialPnrWorkLedgerView(counters);
}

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
