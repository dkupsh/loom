#ifndef LOOM_LIB_PNR_SPATIALCORRECTIONINTERNAL_H
#define LOOM_LIB_PNR_SPATIALCORRECTIONINTERNAL_H

#include "PnR/SpatialCorrection.h"

namespace loom::pnr::detail {

std::vector<SpatialCorrectionAnchor>
spatialCorrectionAnchors(const FrozenSpatialPnrProblem &problem);

struct SpatialCorrectionMutation final {
  SpatialCorrectionResolution resolution;
  std::vector<SpatialMappingAction> actions;
};

SpatialCorrectionMutation
resolveSpatialCorrectionMutation(const SpatialCorrectionRun &run,
                                 SpatialCorrectionAction action);

void emitSpatialCorrectionStep(
    std::uint32_t restart, std::uint64_t step, SpatialCorrectionAction action,
    SpatialCorrectionAnchor anchor,
    std::optional<SpatialCorrectionResolution> resolution,
    SpatialCorrectionProbeOutcome outcome,
    dse::ObjectiveSignedDifference energyDifference);

} // namespace loom::pnr::detail

#endif // LOOM_LIB_PNR_SPATIALCORRECTIONINTERNAL_H
