#ifndef LOOM_DSE_MAPPINGCANDIDATEGENERATOR_H
#define LOOM_DSE_MAPPINGCANDIDATEGENERATOR_H

#include "DSE/CandidateGenerator.h"
#include "PnR/SpatialCorrection.h"
#include "PnR/SpatialPnrGenerator.h"

#include <array>
#include <optional>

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

const CandidateGeneratorDescriptor &spatialPnrCandidateGeneratorDescriptor();
/// The staged registry shape of kind 0: the public slots plus
/// `policy_bundle`, and a `SpatialCorrectionTrace` output.
const CandidateGeneratorDescriptor &
stagedSpatialPnrCandidateGeneratorDescriptor();
/// Registers both registry shapes of kind 0.
llvm::Error registerSpatialPnrCandidateGenerator();

/// The `policy_bundle: ZeroOrOne loom.model_parameter_bundle 1.0` input slot
/// of the staged Spatial generators, contracted to the Mapping-provider
/// policy of learned correction.
CandidateGeneratorInputSlotDescriptor
spatialPolicyBundleInputSlot(CandidateGeneratorInputSlotRef slot);

/// The staged Spatial generators publish every SpatialCorrectionTrace of
/// their Spatial invocations on this output slot.
inline constexpr CandidateGeneratorOutputSlotRef
    spatialCorrectionTraceOutputSlot(1);
CandidateGeneratorOutputSlotDescriptor
spatialCorrectionTraceOutputSlotDescriptor(PlanValueCardinality cardinality);

/// The descriptor callback's check of the adopted `policy_bundle`: the
/// bundle cardinality rule of Spatial Input Admission against the resolved
/// Spatial PnR config view. Returns the adopted bundle that every Spatial
/// invocation receives, or none under Annealing.
llvm::Expected<std::optional<::loom::pnr::SpatialCorrectionPolicyInput>>
admitSpatialPolicyBundle(
    const ::loom::pnr::ResolvedPnrConfigView &config,
    llvm::ArrayRef<evaluation::FinalizedModelParameterBundle> adopted);

/// The correction trace one Spatial invocation published, if any.
std::optional<ArtifactRootReference> spatialCorrectionTraceOf(
    const ::loom::pnr::SpatialPnrGenerationOutcome &outcome);

/// Binds the trace output slot and the mechanical lineage of each trace.
void bindSpatialCorrectionTraceOutput(
    std::vector<ArtifactRootReference> traces,
    std::vector<CandidateGeneratorOutputBinding> &outputs,
    std::vector<CandidateGeneratorLineageEdge> &lineage);

llvm::Expected<std::vector<CandidateGeneratorInputBinding>>
bindSpatialPnrCandidateGeneratorInputs(
    const ArtifactRootReference &dataflow,
    const ArtifactRootReference &techMapping,
    const ArtifactRootReference &fabric,
    const ArtifactRootReference &physicalTimingProfile,
    const ArtifactRootReference &constraints);

llvm::Expected<ResolvedCandidateGeneratorBinding>
resolveSpatialPnrCandidateGeneratorBinding(
    const ::loom::pnr::ResolvedPnrConfigView &config);

llvm::Expected<std::vector<CandidateGeneratorInputBinding>>
bindStagedSpatialPnrCandidateGeneratorInputs(
    const ArtifactRootReference &dataflow,
    const ArtifactRootReference &techMapping,
    const ArtifactRootReference &fabric,
    const ArtifactRootReference &physicalTimingProfile,
    const ArtifactRootReference &constraints,
    const std::optional<ArtifactRootReference> &policyBundle);

llvm::Expected<ResolvedCandidateGeneratorBinding>
resolveStagedSpatialPnrCandidateGeneratorBinding(
    const ::loom::pnr::ResolvedPnrConfigView &config);

std::vector<CandidateGeneratorWorkUnitSummary>
spatialPnrCandidateGeneratorWorkSummary(
    const ::loom::pnr::SpatialPnrGenerationAccounting &accounting);

/// Converts PnR finite-work termination into the DSE generator's independent
/// retained-output completeness channel. A completed fixed attempt sequence
/// has no incomplete reason.
std::optional<CandidateGeneratorIncompleteReason> pnrGenerationIncompleteReason(
    ::loom::pnr::PnrGenerationTermination termination);

/// Strictly imports one exact D/T/F/C/K binding and invokes the Spatial PnR
/// owner. Import or coupling failures are returned through the owner's Invalid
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
