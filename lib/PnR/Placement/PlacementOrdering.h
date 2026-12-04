#ifndef LOOM_PNR_PLACEMENT_PLACEMENTORDERING_H
#define LOOM_PNR_PLACEMENT_PLACEMENTORDERING_H

#include "../InitializerRelationSolver.h"

#include "Common/ResolvedPnrPolicy.h"

namespace loom::pnr {
class FrozenSpatialPnrProblem;

namespace detail {

std::optional<std::uint64_t>
spatialInitialPlacementScratchBound(const FrozenSpatialPnrProblem &problem,
                                    const SpatialInitialPlacement &placement);

llvm::Error addForcePlacementScore(std::uint64_t &score, std::uint64_t amount);

llvm::Expected<std::vector<std::vector<PnrIndex>>> orderInitialPlacements(
    const FrozenSpatialPnrProblem &problem,
    const SpatialInitialPlacement &placement, bool diversifyForce,
    DeterministicPnrRandomStream &stream, std::uint64_t assignmentLimit,
    std::uint64_t &assignmentAttempts, SpatialPnrWorkLedgerView ledger,
    ExecutionControlView executionControl);

} // namespace detail
} // namespace loom::pnr

#endif // LOOM_PNR_PLACEMENT_PLACEMENTORDERING_H
