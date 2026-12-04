#ifndef LOOM_PNR_PLACEMENT_PLACEMENTDISTANCE_H
#define LOOM_PNR_PLACEMENT_PLACEMENTDISTANCE_H

#include "PnR/SpatialPnrProblem.h"

#include <optional>
#include <vector>

namespace loom::pnr::detail {

std::optional<std::uint32_t>
spatialMovementDistance(const SpatialAnnealingAlgorithm *algorithm);

bool usesSpatialPlacementDistance(
    const ResolvedSpatialAnnealingOptions *options);

/// One worker-local projection of the frozen physical topology. Distance
/// rows are materialized only for the occurrence origins that get queried.
class SpatialPlacementDistance final {
public:
  static llvm::Expected<SpatialPlacementDistance>
  create(const FrozenSpatialPnrProblem &problem);

  PnrIndex computeVertex(PnrIndex placement) const {
    return computeVertices_[placement];
  }
  PnrIndex memoryVertex(PnrIndex placement) const {
    return memoryVertices_[placement];
  }
  std::size_t vertexCount() const { return neighbors_.size(); }

  std::optional<PnrIndex> hops(PnrIndex from, PnrIndex to);
  bool within(PnrIndex from, PnrIndex to, std::uint32_t maximumDistance);

private:
  std::vector<PnrIndex> computeVertices_;
  std::vector<PnrIndex> memoryVertices_;
  std::vector<std::vector<PnrIndex>> neighbors_;
  std::vector<std::vector<PnrIndex>> distances_;
  std::vector<PnrIndex> frontier_;
};

/// Checked reservation for the projection and all lazily materializable rows.
llvm::Expected<std::size_t>
spatialPlacementDistanceScratchBytes(const FrozenSpatialPnrProblem &problem);

} // namespace loom::pnr::detail

#endif // LOOM_PNR_PLACEMENT_PLACEMENTDISTANCE_H
