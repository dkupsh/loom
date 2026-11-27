#ifndef LOOM_PNR_GENERATOR_SPATIALPNRRESTART_H
#define LOOM_PNR_GENERATOR_SPATIALPNRRESTART_H

#include "PnR/SpatialPnrGenerator.h"

namespace loom::pnr::detail {

enum class SpatialRestartDisposition : std::uint8_t {
  Candidate,
  ProgressRejected,
  ProvenInfeasible,
  Incomplete,
  Interrupted,
  Internal,
};

struct SpatialRestartCandidateSummary final {
  std::optional<dse::ObjectiveVector> objective;
  SpatialPnrClosureResidual residual;
};

struct SpatialFinalizedRestart final {
  ArtifactRootReference reference;
  SpatialRestartCandidateSummary summary;
};

struct SpatialRestartResult final {
  SpatialRestartDisposition disposition = SpatialRestartDisposition::Internal;
  SpatialPnrGenerationAccounting accounting;
  SpatialCandidateStateHandle candidate;
  bool semanticLimitReached = false;
  InternalSpatialPnrGenerationReason internalReason =
      InternalSpatialPnrGenerationReason::SeedConstruction;
  std::string diagnostic{};
  SpatialPnrInterruptionStage interruptionStage =
      SpatialPnrInterruptionStage::SeedConstruction;
  std::optional<SpatialGraphBoundaryEndpointHallDeficit>
      graphBoundaryEndpointHall = std::nullopt;
  std::uint64_t workerScratchRetainedBytes = 0;
  std::optional<SpatialFinalizedRestart> finalized = std::nullopt;
};

SpatialRestartResult
runSpatialRestart(const FrozenSpatialPnrProblemHandle &problem,
                  std::uint32_t attempt, ExecutionControlView executionControl,
                  SpatialPathFinderSeedHandoffHandle preparedSeedHandoff);

} // namespace loom::pnr::detail

#endif // LOOM_PNR_GENERATOR_SPATIALPNRRESTART_H
