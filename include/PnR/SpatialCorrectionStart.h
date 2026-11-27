#ifndef LOOM_PNR_SPATIALCORRECTIONSTART_H
#define LOOM_PNR_SPATIALCORRECTIONSTART_H

#include "PnR/SpatialActionExecutor.h"

namespace loom::pnr {

enum class SpatialCorrectionStartKind : std::uint8_t {
  Ready,
  UnplacedRealizations,
  Interrupted,
};

struct SpatialCorrectionStartResult final {
  SpatialCorrectionStartKind kind;
  SpatialCandidateStateHandle candidate;
  bool semanticLimitReached = false;
};

/// Builds the canonical fixed-binding start using the caller's restart work
/// ledger. The executor remains prepared for the returned candidate.
llvm::Expected<SpatialCorrectionStartResult>
createSpatialCorrectionStart(FrozenSpatialPnrProblemHandle problem,
                             SpatialActionExecutorScratch &executor,
                             SpatialPnrWorkLedgerView workLedger = {},
                             ExecutionControlView executionControl = {});

} // namespace loom::pnr

#endif // LOOM_PNR_SPATIALCORRECTIONSTART_H
