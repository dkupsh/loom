#ifndef LOOM_PNR_SPATIALPNRSTAGES_H
#define LOOM_PNR_SPATIALPNRSTAGES_H

#include "Common/MappingDebugLog.h"
#include "PnR/SpatialExactRepair.h"
#include "PnR/SpatialGlobalRoutingClosure.h"
#include "PnR/SpatialLocalTransferAdoption.h"
#include "PnR/SpatialPnrGenerator.h"

namespace loom::pnr {

struct SpatialPnrPreparedProblem final {
  FrozenSpatialPnrProblemHandle problem;
  std::optional<FabricDerivedContextBundle> ownedContexts;
};

using SpatialPnrPreRestartResult =
    std::variant<SpatialPnrPreparedProblem, SpatialPnrGenerationOutcome,
                 SpatialPnrInterruptionStage>;

/// Freezes the exact problem and preserves an early proof or admission outcome.
SpatialPnrPreRestartResult
freezeSpatialPnrRestarts(const SpatialPnrGenerationInputs &inputs);

/// Checks the selected correction observation, repair capability, and the
/// Dataflow progress basis in that order.
std::optional<SpatialPnrGenerationOutcome>
checkSpatialPnrPreRestart(const FrozenSpatialPnrProblem &problem,
                          const SpatialPnrGenerationInputs &inputs);

SpatialPnrPreRestartResult
prepareSpatialPnrRestarts(const SpatialPnrGenerationInputs &inputs);

enum class SpatialSlotHandoff : std::uint8_t {
  Ordinary,
  RepairReady,
};

struct SpatialRestartTailResult final {
  enum class Kind : std::uint8_t {
    Candidate,
    Incomplete,
    Interrupted,
    Internal
  };

  Kind kind = Kind::Candidate;
  bool semanticLimitReached = false;
  InternalSpatialPnrGenerationReason owner =
      InternalSpatialPnrGenerationReason::CandidateVerification;
  std::string diagnostic;
  SpatialPnrInterruptionStage interruptionStage =
      SpatialPnrInterruptionStage::FinalClosure;
  /// The typed budget stop, including when a verified fallback was kept.
  std::optional<mapping_debug::ClosureStatus> terminationCause = std::nullopt;
};

/// Diagnostic observations of one restart tail. The route-expansion count is
/// a reported copy of the tail's restart-wide budget total.
struct SpatialRestartTailTiming final {
  std::uint64_t exactRepairNanoseconds = 0;
  std::uint64_t exactRepairThreadCpuNanoseconds = 0;
  std::uint64_t exactRepairRouteExpansions = 0;
  std::uint64_t exactRepairReplayExpansions = 0;
  std::uint64_t finalClosureNanoseconds = 0;
  std::uint64_t verificationNanoseconds = 0;
};

/// Finishes a slot search's handoff in place. The caller owns the candidate
/// and prior slot accounting. A successful result is ready for independent
/// Mapping finalization and invocation-level progress admission.
class SpatialRestartTailScratch final {
public:
  SpatialRestartTailResult run(SpatialCandidateState &candidate,
                               std::uint32_t restartOrdinal,
                               SpatialSlotHandoff handoff,
                               SpatialPnrGenerationAccounting &accounting,
                               ExecutionControlView executionControl = {},
                               SpatialRestartTailTiming *timing = nullptr);

  std::size_t retainedStorageBytes() const;

private:
  SpatialLocalTransferAdoptionScratch localTransferAdoption_;
  SpatialExactRepairScratch repair_;
  SpatialGlobalRoutingClosureScratch closure_;
};

} // namespace loom::pnr

#endif // LOOM_PNR_SPATIALPNRSTAGES_H
