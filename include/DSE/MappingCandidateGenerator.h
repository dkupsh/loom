#ifndef LOOM_DSE_MAPPINGCANDIDATEGENERATOR_H
#define LOOM_DSE_MAPPINGCANDIDATEGENERATOR_H

#include "DSE/CandidateGenerator.h"
#include "PnR/SpatialCorrection.h"
#include "PnR/SpatialPnrGenerator.h"

#include <array>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace loom::dse {

inline constexpr CandidateGeneratorKind spatialPnrCandidateGeneratorKind(0);

inline constexpr std::array<CandidateGeneratorWorkUnitDescriptor, 9>
    pnrCandidateGeneratorWorkUnits = {{
        {CandidateGeneratorWorkUnitRef(0), "seed_attempt"},
        {CandidateGeneratorWorkUnitRef(1), "assignment_attempt_per_seed"},
        {CandidateGeneratorWorkUnitRef(2), "endpoint_expansion"},
        {CandidateGeneratorWorkUnitRef(3), "negotiation_iteration"},
        {CandidateGeneratorWorkUnitRef(4), "calibration_proposal"},
        {CandidateGeneratorWorkUnitRef(5), "proposal_per_level_base"},
        {CandidateGeneratorWorkUnitRef(6), "proposal_per_movable_decision"},
        {CandidateGeneratorWorkUnitRef(7), "exact_repair_region_decision"},
        {CandidateGeneratorWorkUnitRef(8), "exact_repair_solver_call"},
    }};

/// The kind 0 descriptor of one registry. The staged shape adds the
/// `policy_bundle` slot and a `SpatialCorrectionTrace` output.
const CandidateGeneratorDescriptor &spatialPnrCandidateGeneratorDescriptor(
    CandidateGeneratorRegistry registry = CandidateGeneratorRegistry::Public);
/// Registers both registry shapes of kind 0.
llvm::Error registerSpatialPnrCandidateGenerator();

/// The `policy_bundle: ZeroOrOne loom.model_parameter_bundle 1.0` input slot
/// of the staged Spatial generators, contracted to the Mapping-provider
/// policy of learned correction.
CandidateGeneratorInputSlotDescriptor
spatialPolicyBundleInputSlot(CandidateGeneratorInputSlotRef slot);

/// The staged Spatial generators publish every SpatialCorrectionTrace of
/// their Spatial invocations on this Complete output slot.
inline constexpr CandidateGeneratorOutputSlotRef
    spatialCorrectionTraceOutputSlot(1);
CandidateGeneratorOutputSlotDescriptor
spatialCorrectionTraceOutputSlotDescriptor(PlanValueCardinality cardinality);

/// The bundle cardinality rule of Spatial Input Admission against the
/// resolved Spatial PnR config view, over the bound `policy_bundle` count:
/// exactly one under LearnedCorrection and none otherwise. A violation is
/// CandidateGeneratorInvalidInput naming that slot.
llvm::Error checkSpatialPolicyBundleCardinality(
    const ::loom::pnr::ResolvedPnrConfigView &config, std::size_t boundCount,
    CandidateGeneratorInputSlotRef slot);

/// The descriptor callback's check of the adopted `policy_bundle` under
/// checkSpatialPolicyBundleCardinality. Returns the adopted bundle that every
/// Spatial invocation receives, or none under Annealing.
llvm::Expected<std::optional<::loom::pnr::SpatialCorrectionPolicyInput>>
admitSpatialPolicyBundle(
    const ::loom::pnr::ResolvedPnrConfigView &config,
    llvm::ArrayRef<evaluation::FinalizedModelParameterBundle> adopted,
    CandidateGeneratorInputSlotRef slot);

/// The correction trace one Spatial invocation published, if any.
std::optional<ArtifactRootReference> spatialCorrectionTraceOf(
    const ::loom::pnr::SpatialPnrGenerationOutcome &outcome);

/// Binds the trace output slot and the mechanical lineage of each trace.
void bindSpatialCorrectionTraceOutput(
    std::vector<ArtifactRootReference> traces,
    std::vector<CandidateGeneratorOutputBinding> &outputs,
    std::vector<CandidateGeneratorLineageEdge> &lineage);

/// A staged Spatial generator's lineage replay ended in the Spatial owner's
/// replay classification: Invalid, with reason `CorrectionTraceMismatch` when
/// the recorded traces are not a record of the replayed invocation;
/// InternalError when matching decisions yield another result; or
/// Interrupted when the replay's own execution control stopped it, which
/// leaves the record unverified.
class SpatialCorrectionReplayFailure final
    : public llvm::ErrorInfo<SpatialCorrectionReplayFailure> {
public:
  static char ID;
  using Outcome = std::variant<::loom::pnr::InvalidSpatialPnrGeneration,
                               ::loom::pnr::InternalSpatialPnrGeneration,
                               ::loom::pnr::InterruptedSpatialPnrGeneration>;

  explicit SpatialCorrectionReplayFailure(Outcome outcome)
      : outcome_(std::move(outcome)) {}

  const Outcome &outcome() const { return outcome_; }
  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

private:
  Outcome outcome_;
};

/// The `CorrectionTraceMismatch` replay failure.
llvm::Error spatialCorrectionTraceMismatch(std::string diagnostic);

/// The recorded SpatialCorrectionTraces of one staged invocation, indexed by
/// the TechMapping root each recorded Spatial invocation ran.
struct RecordedSpatialCorrectionTraces final {
  std::vector<std::pair<ArtifactRootReference, ArtifactRootReference>>
      byTechMapping;
  /// The record is interrupted: a Spatial invocation without a trace was
  /// interrupted before its trace existed.
  bool interrupted = false;
  /// The record is ExecutionFailed: the first Spatial invocation without a
  /// trace ended in an InternalError, which publishes no trace.
  bool failed = false;
  /// Replay reproduces the recorded work exactly when the record is neither
  /// interrupted nor failed and every recorded slot is `Completed`: an
  /// InternalError, Interrupted, or SuffixFailed slot is not executed again.
  bool reproducesWork = false;

  std::optional<ArtifactRootReference>
  find(const ArtifactRootReference &techMapping) const;
};

/// Strictly imports the recorded trace output of a staged invocation bound to
/// `policyBundle`. A trace that fails import is the Spatial owner's Invalid
/// trace admission; a trace naming another bundle, or two traces for one
/// TechMapping, is `CorrectionTraceMismatch`.
llvm::Expected<RecordedSpatialCorrectionTraces>
importRecordedSpatialCorrectionTraces(
    const CandidateGeneratorProviderResult &recorded,
    const ArtifactRootReference &policyBundle, const ArtifactStore &store);

/// Whether a staged Spatial record carries replayable decisions, decided by
/// what it holds: the view selects LearnedCorrection and the record holds a
/// trace or an output. A record holding neither, such as an InternalError or
/// an interruption during Spatial Input Admission, and every Annealing
/// record, is recovered cold.
bool replayableSpatialRecord(const ::loom::pnr::ResolvedPnrConfigView &config,
                             const CandidateGeneratorProviderResult &recorded);

/// Requires a replayed staged Spatial result to reproduce its record. A
/// replay its own execution control stopped is the Interrupted failure. The
/// replay must have run exactly the recorded traces, or the record is a
/// `CorrectionTraceMismatch`. The outcome class and incomplete reason, every
/// output slot, and, when `traces.reproducesWork`, the work summary must
/// match, or the replay is an InternalError.
llvm::Error requireSpatialReplayReproducesRecord(
    const CandidateGeneratorProviderResult &replayed,
    const CandidateGeneratorProviderResult &recorded,
    const RecordedSpatialCorrectionTraces &traces,
    const CandidateGeneratorInvocationView &invocation);

/// Binds the input slots of the selected registry shape. A policy bundle
/// needs a shape that declares `policy_bundle`.
llvm::Expected<std::vector<CandidateGeneratorInputBinding>>
bindSpatialPnrCandidateGeneratorInputs(
    const ArtifactRootReference &dataflow,
    const ArtifactRootReference &techMapping,
    const ArtifactRootReference &fabric,
    const ArtifactRootReference &physicalTimingProfile,
    const ArtifactRootReference &constraints,
    const std::optional<ArtifactRootReference> &policyBundle = std::nullopt,
    CandidateGeneratorRegistry registry = CandidateGeneratorRegistry::Public);

llvm::Expected<ResolvedCandidateGeneratorBinding>
resolveSpatialPnrCandidateGeneratorBinding(
    const ::loom::pnr::ResolvedPnrConfigView &config,
    CandidateGeneratorRegistry registry = CandidateGeneratorRegistry::Public);

std::vector<CandidateGeneratorWorkUnitSummary>
spatialPnrCandidateGeneratorWorkSummary(
    const ::loom::pnr::SpatialPnrGenerationAccounting &accounting);

/// Converts PnR finite-work termination into the DSE generator's independent
/// retained-output completeness channel. A completed fixed attempt sequence
/// has no incomplete reason.
std::optional<CandidateGeneratorIncompleteReason> pnrGenerationIncompleteReason(
    ::loom::pnr::PnrGenerationTermination termination);

/// Strictly imports one exact D/T/F/C/K binding of the public registry shape
/// and invokes the Spatial PnR owner. Import or coupling failures are returned through the owner's Invalid
/// outcome; no partial candidate set is exposed.
::loom::pnr::SpatialPnrGenerationOutcome invokeSpatialPnrCandidateGenerator(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
    const ResolvedCandidateGeneratorBinding &binding,
    const ArtifactStore &store, std::uint32_t candidateWorkerCount = 1,
    const ExecutionControlView &executionControl = {},
    std::optional<std::uint64_t> maximumCandidatePublications = std::nullopt,
    ExecutionResourceBudget executionBudget = {});

} // namespace loom::dse

#endif // LOOM_DSE_MAPPINGCANDIDATEGENERATOR_H
