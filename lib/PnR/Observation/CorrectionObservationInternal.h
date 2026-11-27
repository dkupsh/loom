#ifndef LOOM_PNR_CORRECTIONOBSERVATIONINTERNAL_H
#define LOOM_PNR_CORRECTIONOBSERVATIONINTERNAL_H

#include "PnR/CorrectionObservation.h"

namespace loom::pnr::detail {

struct FrozenCorrectionObservation final {
  std::optional<CorrectionObservationFailure> failure;
  CorrectionObservation base;
  std::vector<CorrectionNodeIndex> parentPe;
  std::vector<CorrectionNodeIndex> computePlacementNodes;
  std::vector<CorrectionNodeIndex> memoryPlacementNodes;
  std::size_t linkBegin = 0;
  std::size_t computeBegin = 0;
  std::size_t memoryBegin = 0;
  std::size_t netBegin = 0;
  std::size_t maximumArcs = 0;
  std::size_t maximumDomain = 0;
  std::size_t anchors = 0;
};

llvm::Expected<std::shared_ptr<const FrozenCorrectionObservation>>
freezeCorrectionObservation(
    const FrozenSpatialPnrProblem &problem,
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const ::loom::mapping::TechMappingView &techMapping,
    const ::loom::fabric::FabricArtifactView &fabric);

using CorrectionMeasures = std::array<std::uint64_t, mappingMeasureKindCount>;
llvm::Expected<CorrectionMeasures>
projectCorrectionMeasures(const SpatialCandidateState &candidate);

} // namespace loom::pnr::detail

#endif
