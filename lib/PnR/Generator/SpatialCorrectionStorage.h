#ifndef LOOM_PNR_GENERATOR_SPATIALCORRECTIONSTORAGE_H
#define LOOM_PNR_GENERATOR_SPATIALCORRECTIONSTORAGE_H

#include "LearnedPolicy/ScriptedPolicy.h"
#include "PnR/SpatialPnrProblem.h"

namespace loom::pnr::detail {

struct SpatialCorrectionStorageBounds final {
  std::uint64_t sharedObservationBytes;
  std::uint64_t observationBytes;
  std::uint64_t decisionsBytes;
  std::uint64_t candidateCaptureBytes;
  std::uint64_t workerBytes;
  learned::CorrectionInferenceShape inferenceShape;
};

llvm::Expected<SpatialCorrectionStorageBounds>
boundSpatialCorrectionStorage(const FrozenSpatialPnrProblem &problem);

llvm::Expected<std::uint64_t>
boundRoutedSnapshot(const FrozenSpatialPnrProblem &problem);

llvm::Expected<std::uint64_t>
boundSpatialCorrectionTraceStorage(const FrozenSpatialPnrProblem &problem);

llvm::Expected<std::uint64_t> boundSpatialCorrectionBuiltinScratch(
    const FrozenSpatialPnrProblem &problem,
    const SpatialCorrectionStorageBounds &correction);

} // namespace loom::pnr::detail

#endif // LOOM_PNR_GENERATOR_SPATIALCORRECTIONSTORAGE_H
