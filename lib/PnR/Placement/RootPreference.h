#ifndef LOOM_PNR_PLACEMENT_ROOTPREFERENCE_H
#define LOOM_PNR_PLACEMENT_ROOTPREFERENCE_H

#include "../InitializerRelationSolver.h"

#include "llvm/ADT/StringRef.h"

namespace loom::pnr {
class FrozenSpatialPnrProblem;

namespace detail {

llvm::Error initializerError(const llvm::Twine &message);

struct PreferredRootAssignment final {
  std::vector<PnrIndex> choices;
  std::uint64_t changedComputeRoots = 0;
  std::uint64_t selectedTemporalComputeRoots = 0;
  std::uint64_t maximumContextSelections = 0;
  std::uint64_t maximumComputeOccurrenceSelections = 0;
  std::uint64_t distinctComputeOccurrences = 0;
  std::uint64_t changedMemoryRoots = 0;
  std::uint64_t selectedTemporalMemoryRoots = 0;
  std::uint64_t maximumMemorySelections = 0;
  std::uint64_t distinctMemoryOccurrences = 0;
  std::uint64_t topologyScoredRoots = 0;
  std::uint64_t topologyBoundaryAnchorIncidences = 0;
  std::uint64_t topologyHopSum = 0;
  std::uint64_t topologyUnreachableSelections = 0;
  std::uint64_t topologyRefinedComputeRoots = 0;
  std::uint64_t topologyRefinementHopSum = 0;
  std::uint64_t topologyRefinementUnreachableSelections = 0;
  std::uint64_t changedPortAttachments = 0;
  std::uint64_t changedGraphBoundaryAttachments = 0;
  std::uint64_t pairingScoredPortAttachments = 0;
  std::uint64_t preferredSharedOperandIngressPressure = 0;
  std::uint64_t structurallyAdjustedRootPreferences = 0;
  std::uint64_t localTransferRefinedComputeRoots = 0;
  std::uint64_t maximumEndpointSelections = 0;
  bool applied = false;
  llvm::StringRef status = "unchanged";
};

llvm::Expected<PreferredRootAssignment> preferScheduleAwareRootPlacements(
    const FrozenSpatialPnrProblem &problem, std::uint32_t attemptOrdinal,
    detail::InitializerRelationSolver &solver,
    detail::InitializerRelationSolveResult baseline,
    std::uint64_t assignmentLimit, std::uint64_t &assignmentAttempts,
    bool fixedPlacement, ExecutionControlView executionControl);

} // namespace detail
} // namespace loom::pnr

#endif // LOOM_PNR_PLACEMENT_ROOTPREFERENCE_H
