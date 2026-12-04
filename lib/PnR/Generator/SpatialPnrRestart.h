#ifndef LOOM_PNR_GENERATOR_SPATIALPNRRESTART_H
#define LOOM_PNR_GENERATOR_SPATIALPNRRESTART_H

#include "Common/MappingDebugLog.h"
#include "PnR/SpatialCorrectionTrace.h"
#include "PnR/SpatialPnrGenerator.h"

namespace loom::learned {
class ScriptedPolicy;
}

namespace loom::pnr::detail {

enum class SpatialRestartSeedFailureKind : std::uint8_t {
  ProvenInfeasible,
  SemanticLimit,
  Rejected,
  Internal,
  Interrupted,
};

/// Classifies the ordinary seed owner's typed outcome without a restart tail.
std::pair<SpatialRestartSeedFailureKind, std::string>
classifySpatialRestartSeedFailure(llvm::Error error);

enum class SpatialRestartDisposition : std::uint8_t {
  Candidate,
  ProgressRejected,
  ProvenInfeasible,
  Incomplete,
  Interrupted,
  Internal,
  UnplacedRealizations,
  CorrectionTraceMismatch,
  Omitted,
};

struct SpatialRestartCandidateSummary final {
  std::optional<dse::ObjectiveVector> objective;
  SpatialPnrClosureResidual residual;
};

struct SpatialFinalizedRestart final {
  ArtifactRootReference reference;
  SpatialRestartCandidateSummary summary;
};

struct SpatialCorrectionRestartSummary final {
  SpatialCorrectionStatistics run;
  std::optional<SpatialCorrectionHandoffKind> handoff;
  std::optional<dse::ObjectiveVector> handoffObjective;
};

struct SpatialCorrectionRestartTransitions final {
  std::vector<SpatialCorrectionTraceDecision> decisions;
  std::optional<SpatialCorrectionEnding> ending;
};

struct SpatialRecordedCorrectionSlot final {
  std::vector<SpatialCorrectionAction> decisions;
  std::optional<SpatialCorrectionEnding> ending;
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
  std::optional<SpatialCorrectionRestartSummary> correction = std::nullopt;
  std::optional<std::uint64_t> unplacedRealizations = std::nullopt;
  std::optional<SpatialPnrExecutionAbort> abort = std::nullopt;
  std::uint64_t workerScratchReservationBytes = 0;
  std::optional<SpatialCorrectionRestartTransitions> correctionTransitions =
      std::nullopt;
  /// The typed budget stop, including when a verified fallback was kept.
  std::optional<mapping_debug::ClosureStatus> terminationCause = std::nullopt;
};

SpatialRestartResult
runSpatialRestart(const FrozenSpatialPnrProblemHandle &problem,
                  std::uint32_t attempt, ExecutionControlView executionControl,
                  SpatialPathFinderSeedHandoffHandle preparedSeedHandoff);

SpatialRestartResult runSpatialCorrectionRestart(
    const FrozenSpatialPnrProblemHandle &problem, std::uint32_t attempt,
    const SpatialPnrCorrectionInputs &inputs,
    const SpatialRecordedCorrectionSlot *recorded,
    const learned::ScriptedPolicy *scorer, std::uint64_t samplingSeed,
    ExecutionControlView control);

llvm::Expected<SpatialCorrectionTrace>
admitSpatialCorrectionReplay(const ArtifactRootReference &reference,
                             const SpatialPnrGenerationInputs &inputs);

/// Resolves every recorded decision in the frozen domains. Only Completed
/// slots supply executable decisions, indexed by configured restart ordinal.
llvm::Expected<std::vector<std::optional<SpatialRecordedCorrectionSlot>>>
resolveSpatialCorrectionReplay(const SpatialCorrectionTrace &trace,
                               const FrozenSpatialPnrProblem &problem,
                               std::uint64_t inputStepLimit);

std::size_t maximumSpatialCorrectionTraceDecisionWireBytes();

/// Publishes the invocation reducer's one terminal trace.
llvm::Expected<ArtifactRootReference>
publishSpatialCorrectionTrace(const SpatialCorrectionTrace &trace,
                              const ArtifactStore &store);

void emitSpatialCorrectionRestart(std::uint32_t attempt,
                                  const SpatialRestartResult &result,
                                  llvm::StringRef slotResult,
                                  llvm::StringRef slotOwner);

} // namespace loom::pnr::detail

#endif // LOOM_PNR_GENERATOR_SPATIALPNRRESTART_H
