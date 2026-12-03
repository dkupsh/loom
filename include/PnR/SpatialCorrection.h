#ifndef LOOM_PNR_SPATIALCORRECTION_H
#define LOOM_PNR_SPATIALCORRECTION_H

#include "PnR/SpatialCorrectionStart.h"

#include "llvm/ADT/STLFunctionalExtras.h"

#include <functional>

namespace loom {
class BlobStore;
namespace evaluation {
class FinalizedModelParameterBundle;
}
} // namespace loom

namespace loom::pnr {

inline constexpr llvm::StringLiteral spatialCorrectionDescriptor =
    "loom.spatial_pnr.correction 2.3";

struct SpatialCorrectionAnchor final {
  SpatialRealizationKind kind;
  PnrIndex realization;

  friend bool operator==(SpatialCorrectionAnchor lhs,
                         SpatialCorrectionAnchor rhs) {
    return lhs.kind == rhs.kind && lhs.realization == rhs.realization;
  }
};

/// The two canonical ordinals shared by the environment, sampler and replay.
struct SpatialCorrectionAction final {
  PnrIndex anchor;
  PnrIndex value;

  friend bool operator==(SpatialCorrectionAction lhs,
                         SpatialCorrectionAction rhs) {
    return lhs.anchor == rhs.anchor && lhs.value == rhs.value;
  }
};

enum class SpatialCorrectionResolution : std::uint8_t {
  Move,
  Exchange,
  Displace,
  Refusal,
};

enum class SpatialCorrectionProbeOutcome : std::uint8_t {
  NotProbed,
  Committed,
  IntrinsicInvalid,
  WorkLimit,
  Interrupted,
  Internal,
};

enum class SpatialCorrectionEnding : std::uint8_t {
  NoAnchors = 0,
  StepLimitReached = 1,
  NoProgressLimitReached = 2,
  FirstFeasible = 3,
};

enum class SpatialCorrectionHandoffKind : std::uint8_t {
  Feasible,
  Routed,
  Complete,
};

struct SpatialCorrectionStep final {
  SpatialCorrectionResolution resolution;
  SpatialCorrectionProbeOutcome outcome;
  dse::ObjectiveSignedDifference energyDifference;
  bool improving = false;
};

class SpatialUnsupportedCorrectionAction final
    : public llvm::ErrorInfo<SpatialUnsupportedCorrectionAction> {
public:
  static char ID;

  explicit SpatialUnsupportedCorrectionAction(SpatialCorrectionAction action)
      : action_(action) {}

  SpatialCorrectionAction action() const { return action_; }
  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

private:
  SpatialCorrectionAction action_;
};

struct SpatialCorrectionStatistics final {
  std::optional<SpatialCorrectionEnding> ending;
  std::uint64_t committed = 0;
  std::uint64_t refused = 0;
  std::uint64_t moves = 0;
  std::uint64_t exchanges = 0;
  std::uint64_t displacements = 0;
  std::uint64_t unplaced = 0;
  std::optional<dse::ObjectiveVector> startObjective;
};

struct SpatialCorrectionHandoff final {
  SpatialCorrectionHandoffKind kind;
  SpatialCandidateStateHandle candidate;
  dse::ObjectiveVector objective;
};

/// Both admission (realization count) and a run (anchor count) use this owner.
llvm::Expected<std::uint64_t>
spatialCorrectionStepLimit(const ResolvedPnrCorrectionPolicy &policy,
                           std::uint64_t count);

/// The ending a correction step reaches after `steps` decisions of
/// `stepLimit`, the last `nonImprovingSteps` of them not improving, given
/// whether the step committed while a feasible incumbent is retained. The
/// search must select learned correction.
std::optional<SpatialCorrectionEnding>
spatialCorrectionStepEnding(const ResolvedPnrSearchPolicy &search,
                            std::uint64_t steps, std::uint64_t stepLimit,
                            std::uint64_t nonImprovingSteps,
                            bool committedFeasible);

/// The fewest steps after which a run over `anchors` anchors can end under
/// spatialCorrectionStepEnding, from the thresholds that rule compares.
llvm::Expected<std::uint64_t>
spatialCorrectionShortestRun(const ResolvedPnrSearchPolicy &search,
                             std::uint64_t anchors);

/// Provider input admission bounds this work before the first freeze.
llvm::Expected<std::uint64_t>
spatialCorrectionInputStepLimit(const ResolvedPnrCorrectionPolicy &policy,
                               const mapping::TechMappingView &techMapping);

/// One restart's correction state. Stage callers pass a completed decoded
/// action to step(), or use run() to invoke a decoder at the scoring boundary.
class SpatialCorrectionRun final {
public:
  explicit SpatialCorrectionRun(std::uint32_t restartOrdinal)
      : restartOrdinal_(restartOrdinal) {}

  llvm::Expected<SpatialCorrectionStartKind>
  start(FrozenSpatialPnrProblemHandle problem, SpatialPnrWorkLedgerView work,
        ExecutionControlView control = {});
  /// Begins a fresh run from the environment's captured root.
  llvm::Error start(const SpatialCandidateCapture &root,
                    SpatialPnrWorkLedgerView work = {},
                    ExecutionControlView control = {});
  llvm::Expected<SpatialCorrectionStep> step(SpatialCorrectionAction action);

  using DecisionSource =
      llvm::function_ref<llvm::Expected<SpatialCorrectionAction>(
          const SpatialCorrectionRun &)>;
  llvm::Error run(DecisionSource decode);

  const SpatialCandidateState &candidate() const { return *candidate_; }
  const dse::ObjectiveVector &objective() const {
    return executor_.currentObjective();
  }
  llvm::ArrayRef<SpatialCorrectionAnchor> anchors() const { return anchors_; }
  PnrIndex domainSize(SpatialCorrectionAnchor anchor) const;
  std::optional<PnrIndex> currentValue(SpatialCorrectionAnchor anchor) const;
  SpatialRealizationBindingAction binding(SpatialCorrectionAction action) const;
  bool supports(SpatialCorrectionAction action) const;
  const std::array<std::uint64_t, mappingMeasureKindCount> &
  startMeasures() const { return startMeasures_; }
  std::uint64_t stepLimit() const { return stepLimit_; }
  std::uint64_t nonImprovingSteps() const { return nonImprovingSteps_; }
  bool hasFeasibleIncumbent() const { return feasible_.has_value(); }
  bool hasCompleteIncumbent() const { return complete_.has_value(); }
  std::size_t retainedExecutorBytes() const {
    return executor_.retainedStorageBytes();
  }
  bool interrupted() const { return interrupted_; }
  bool startSemanticLimitReached() const { return startSemanticLimitReached_; }
  const SpatialCorrectionStatistics &statistics() const { return statistics_; }
  llvm::ArrayRef<SpatialCorrectionAction> decisions() const {
    return decisions_;
  }

  llvm::Expected<SpatialCandidateCapture> captureCandidate() const {
    return executor_.captureCandidate();
  }
  llvm::Expected<std::optional<SpatialCorrectionHandoff>> handoff();

private:
  struct RoutedIncumbent final {
    std::shared_ptr<const SpatialFullyRoutedSnapshot> snapshot;
    dse::ObjectiveVector objective;
  };
  struct CompleteIncumbent final {
    SpatialCandidateCapture capture;
    dse::ObjectiveVector objective;
  };

  llvm::Error begin();
  llvm::Error retainIncumbents();
  llvm::Expected<bool> recordImprovement();
  llvm::Expected<SpatialCorrectionStep>
  apply(SpatialCorrectionAction action,
        std::optional<SpatialCorrectionResolution> &resolution);

  SpatialCandidateStateHandle candidate_;
  SpatialActionExecutorScratch executor_;
  std::vector<SpatialCorrectionAnchor> anchors_;
  std::vector<SpatialCorrectionAction> decisions_;
  SpatialCorrectionStatistics statistics_;
  std::optional<RoutedIncumbent> feasible_;
  std::optional<RoutedIncumbent> routed_;
  std::optional<CompleteIncumbent> complete_;
  std::optional<dse::ObjectiveVector> bestObjective_;
  std::array<std::uint64_t, mappingMeasureKindCount> startMeasures_{};
  std::uint64_t fewestUnplaced_ = 0;
  std::uint64_t stepLimit_ = 0;
  std::uint64_t nonImprovingSteps_ = 0;
  std::uint32_t restartOrdinal_;
  SpatialPnrWorkLedgerView work_;
  ExecutionControlView control_;
  bool started_ = false;
  bool interrupted_ = false;
  bool startSemanticLimitReached_ = false;
};

struct SpatialCorrectionPolicyInput final {
  ArtifactRootReference reference;
  /// The ordinary invocation imports against a Blob Store. A DSE invocation
  /// hands over the already adopted bundle bound to the same reference.
  std::variant<
      std::reference_wrapper<const BlobStore>,
      std::reference_wrapper<const evaluation::FinalizedModelParameterBundle>>
      parameters;
};

struct SpatialPnrCorrectionInputs final {
  std::optional<SpatialCorrectionPolicyInput> policyBundle;
  /// Exact SpatialCorrectionTrace input, mutually exclusive with policyBundle.
  std::optional<ArtifactRootReference> replay;
  /// Called with completed transitions even when this slot was interrupted.
  /// This observer runs before the reducer determines the slot's stop class.
  /// Durable trace publication belongs to the invocation.
  llvm::function_ref<void(std::uint32_t,
                          llvm::ArrayRef<SpatialCorrectionAction>,
                          std::optional<SpatialCorrectionEnding>)>
      record;
};

} // namespace loom::pnr

#endif // LOOM_PNR_SPATIALCORRECTION_H
