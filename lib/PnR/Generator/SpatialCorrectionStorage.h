#ifndef LOOM_PNR_GENERATOR_SPATIALCORRECTIONSTORAGE_H
#define LOOM_PNR_GENERATOR_SPATIALCORRECTIONSTORAGE_H

#include "PnR/SpatialPnrProblem.h"

namespace loom::pnr::detail {

struct SpatialCorrectionStorageBounds final {
  std::uint64_t sharedObservationBytes;
  std::uint64_t observationAndInferenceBytes;
  std::uint64_t decisionsBytes;
  std::uint64_t routedSnapshotBytes;
  std::uint64_t candidateCaptureBytes;
  std::uint64_t workerBytes;
};

llvm::Expected<SpatialCorrectionStorageBounds>
boundSpatialCorrectionStorage(const FrozenSpatialPnrProblem &problem);

} // namespace loom::pnr::detail

#endif // LOOM_PNR_GENERATOR_SPATIALCORRECTIONSTORAGE_H
