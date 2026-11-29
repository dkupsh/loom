#ifndef LOOM_PNR_SPATIALANNEALINGSEARCH_H
#define LOOM_PNR_SPATIALANNEALINGSEARCH_H

#include "Common/ExecutionControl.h"
#include "PnR/SpatialActionDomain.h"
#include "PnR/SpatialActionExecutor.h"
#include "PnR/SpatialPnrWorkLedger.h"

#include "DSE/Objective.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace loom::pnr {

inline constexpr llvm::StringLiteral spatialAnnealingDescriptor =
    "loom.spatial_pnr.annealing 2.0";

struct SpatialPathFinderSeed;

class SpatialAnnealingScratchExhausted final
    : public llvm::ErrorInfo<SpatialAnnealingScratchExhausted> {
public:
  static char ID;
  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;
};

struct SpatialAnnealingStatistics final {
  bool interrupted = false;
  bool exactClosureReached = false;
  bool completionGoalReached = false;
  bool repairReadyHandoff = false;
  std::uint64_t initialTemperature = 0;
  std::uint64_t plannedCalibrationProposalSlots = 0;
  std::uint64_t calibrationProposalSlots = 0;
  std::uint64_t calibrationProbeCount = 0;
  std::uint64_t calibrationTransitionFailureCount = 0;
  std::uint64_t temperatureLevelCount = 0;
  std::uint64_t minimumTemperatureLevelCount = 0;
  std::uint64_t annealingProposalSlots = 0;
  std::uint64_t plannedAnnealingBaseProposalSlots = 0;
  std::uint64_t annealingBaseProposalSlots = 0;
  std::uint64_t plannedAnnealingMovableProposalSlots = 0;
  std::uint64_t annealingMovableProposalSlots = 0;
  std::uint64_t annealingProbeCount = 0;
  std::uint64_t acceptedActionCount = 0;
  std::uint64_t acceptedWorseningActionCount = 0;
  std::uint64_t rejectedActionCount = 0;
  std::uint64_t semanticNoopActionCount = 0;
  std::uint64_t cachedInactiveActionCount = 0;
  std::uint64_t annealingTransitionFailureCount = 0;
  std::uint64_t incumbentSnapshotCount = 0;
  std::uint64_t endpointExpansions = 0;
  std::uint64_t negotiationIterations = 0;
  bool bestSelectedRankIncumbentRestored = false;
  bool bestFeasibleIncumbentRestored = false;

  friend bool operator==(const SpatialAnnealingStatistics &lhs,
                         const SpatialAnnealingStatistics &rhs) {
    return lhs.interrupted == rhs.interrupted &&
           lhs.exactClosureReached == rhs.exactClosureReached &&
           lhs.completionGoalReached == rhs.completionGoalReached &&
           lhs.repairReadyHandoff == rhs.repairReadyHandoff &&
           lhs.initialTemperature == rhs.initialTemperature &&
           lhs.plannedCalibrationProposalSlots ==
               rhs.plannedCalibrationProposalSlots &&
           lhs.calibrationProposalSlots == rhs.calibrationProposalSlots &&
           lhs.calibrationProbeCount == rhs.calibrationProbeCount &&
           lhs.calibrationTransitionFailureCount ==
               rhs.calibrationTransitionFailureCount &&
           lhs.temperatureLevelCount == rhs.temperatureLevelCount &&
           lhs.minimumTemperatureLevelCount ==
               rhs.minimumTemperatureLevelCount &&
           lhs.annealingProposalSlots == rhs.annealingProposalSlots &&
           lhs.plannedAnnealingBaseProposalSlots ==
               rhs.plannedAnnealingBaseProposalSlots &&
           lhs.annealingBaseProposalSlots == rhs.annealingBaseProposalSlots &&
           lhs.plannedAnnealingMovableProposalSlots ==
               rhs.plannedAnnealingMovableProposalSlots &&
           lhs.annealingMovableProposalSlots ==
               rhs.annealingMovableProposalSlots &&
           lhs.annealingProbeCount == rhs.annealingProbeCount &&
           lhs.acceptedActionCount == rhs.acceptedActionCount &&
           lhs.acceptedWorseningActionCount ==
               rhs.acceptedWorseningActionCount &&
           lhs.rejectedActionCount == rhs.rejectedActionCount &&
           lhs.semanticNoopActionCount == rhs.semanticNoopActionCount &&
           lhs.cachedInactiveActionCount == rhs.cachedInactiveActionCount &&
           lhs.annealingTransitionFailureCount ==
               rhs.annealingTransitionFailureCount &&
           lhs.incumbentSnapshotCount == rhs.incumbentSnapshotCount &&
           lhs.endpointExpansions == rhs.endpointExpansions &&
           lhs.negotiationIterations == rhs.negotiationIterations &&
           lhs.bestSelectedRankIncumbentRestored ==
               rhs.bestSelectedRankIncumbentRestored &&
           lhs.bestFeasibleIncumbentRestored ==
               rhs.bestFeasibleIncumbentRestored;
  }
};

/// Reusable worker-local orchestration for one fixed Spatial restart. The
/// candidate remains the sole mutable owner; this scratch retains only Action
/// domains, transition machinery, and calibration samples.
class SpatialAnnealingSearchScratch final {
public:
  /// Returns the reservation for an admissible calibration proposal count.
  static std::optional<std::size_t>
  calibrationReservationBytes(const ResolvedPnrAnnealingPolicy &policy);

  llvm::Expected<SpatialAnnealingStatistics>
  run(SpatialCandidateStateHandle &candidate, std::uint64_t seedAttemptOrdinal,
      ExecutionControlView executionControl = {},
      SpatialPnrWorkLedgerView workLedger = {});

  llvm::Expected<SpatialAnnealingStatistics>
  run(SpatialPathFinderSeed &seed, ExecutionControlView executionControl = {},
      SpatialPnrWorkLedgerView workLedger = {});

  /// Runs this slot stage on an exact frozen candidate using an independently
  /// admitted Annealing record. The problem owns all other policies.
  llvm::Expected<SpatialAnnealingStatistics>
  run(SpatialCandidateStateHandle &candidate, std::uint64_t seedAttemptOrdinal,
      const ResolvedPnrAnnealingSearch &annealingSearch,
      ExecutionControlView executionControl = {},
      SpatialPnrWorkLedgerView workLedger = {}) noexcept;

  std::size_t retainedStorageBytes() const;
  std::size_t
  reservedStorageBytes(const ResolvedPnrAnnealingPolicy &policy) const;

private:
  /// Classifies one Action probe failure. A missing kind means the failure
  /// was not a transition failure; an Interrupted kind ends the search as an
  /// interrupted result rather than a transition failure.
  llvm::Expected<std::optional<SpatialActionTransitionFailureKind>>
  consumeTransitionFailure(llvm::Error failure);

  SpatialActionDomainScratch actionDomain_;
  SpatialActionExecutorScratch actionExecutor_;
  std::vector<dse::ObjectiveWideValue> positiveCalibrationDeltas_;
  std::vector<SpatialActionKey> inactiveActionKeys_;
};

} // namespace loom::pnr

#endif // LOOM_PNR_SPATIALANNEALINGSEARCH_H
