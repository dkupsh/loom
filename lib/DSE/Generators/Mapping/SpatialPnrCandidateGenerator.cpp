#include "DSE/MappingCandidateGenerator.h"

#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Fabric/Artifact/FabricArtifact.h"
#include "Fabric/Identity/FabricPhysicalTiming.h"
#include "LearnedPolicy/CorrectionPolicyContract.h"
#include "Mapping/Artifact/MappingArtifact.h"
#include "Mapping/Artifact/MappingConstraintSet.h"
#include "PnR/PnrConfig.h"
#include "PnR/SpatialCorrectionTrace.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <array>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace loom::dse {
namespace {

enum InputSlot : std::uint32_t {
  DataflowInput,
  TechMappingInput,
  FabricInput,
  PhysicalTimingProfileInput,
  ConstraintInput,
  InputSlotCount,
  PolicyBundleInput = InputSlotCount,
  StagedInputSlotCount,
};

constexpr std::array<CandidateGeneratorInputSlotDescriptor, InputSlotCount>
    inputSlots = {
        {{CandidateGeneratorInputSlotRef(DataflowInput), "dataflow",
          PlanValueRole::CandidateSet, &::dataflow::canonicalDataflowSchema,
          PlanValueCardinality::ExactlyOne},
         {CandidateGeneratorInputSlotRef(TechMappingInput), "tech_mapping",
          PlanValueRole::CandidateSet, &::loom::mapping::mappingArtifactSchema,
          PlanValueCardinality::ExactlyOne},
         {CandidateGeneratorInputSlotRef(FabricInput), "fabric",
          PlanValueRole::CandidateSet, &::loom::fabric::fabricArtifactSchema,
          PlanValueCardinality::ExactlyOne},
         {CandidateGeneratorInputSlotRef(PhysicalTimingProfileInput),
          "physical_timing_profile", PlanValueRole::CandidateSet,
          &::loom::fabric::fabricPhysicalTimingProfileArtifactSchema,
          PlanValueCardinality::ExactlyOne},
         {CandidateGeneratorInputSlotRef(ConstraintInput),
          "spatial_constraints", PlanValueRole::CandidateSet,
          &::loom::mapping::mappingConstraintSetSchema,
          PlanValueCardinality::ExactlyOne}}};

constexpr std::array<CandidateGeneratorOutputSlotDescriptor, 1> outputSlots = {
    {{CandidateGeneratorOutputSlotRef(0), "spatial_mapping",
      PlanValueRole::CandidateSet, &::loom::mapping::mappingArtifactSchema,
      PlanValueCardinality::FiniteSet}}};

const std::array<CandidateGeneratorInputSlotDescriptor, StagedInputSlotCount>
    stagedInputSlots = {
        inputSlots[DataflowInput],
        inputSlots[TechMappingInput],
        inputSlots[FabricInput],
        inputSlots[PhysicalTimingProfileInput],
        inputSlots[ConstraintInput],
        spatialPolicyBundleInputSlot(
            CandidateGeneratorInputSlotRef(PolicyBundleInput))};

const std::array<CandidateGeneratorOutputSlotDescriptor, 2> stagedOutputSlots =
    {outputSlots[0], spatialCorrectionTraceOutputSlotDescriptor(
                         PlanValueCardinality::ZeroOrOne)};

llvm::Error validateSpatialConfig(llvm::ArrayRef<std::uint8_t> bytes,
                                  const ComponentViewDigest &digest) {
  auto adopted = ::loom::pnr::adoptResolvedSpatialPnrConfigView(
      ::loom::pnr::resolvedSpatialPnrConfigSchemaDescriptorBytes(), bytes,
      digest);
  if (!adopted)
    return adopted.takeError();
  return llvm::Error::success();
}

const CandidateGeneratorDescriptor descriptor{
    spatialPnrCandidateGeneratorKind,
    "mapping.spatial_pnr",
    "loom.mapping.spatial_pnr.generator.v23",
    inputSlots,
    outputSlots,
    ResolvedDseConfigViewContract{
        ::loom::pnr::resolvedSpatialPnrConfigSchemaDescriptorBytes(),
        validateSpatialConfig},
    CandidateGeneratorDeterminism::Deterministic,
    pnrCandidateGeneratorWorkUnits,
    nullptr,
    ProviderForm::InProcess,
};

const CandidateGeneratorDescriptor stagedDescriptor{
    spatialPnrCandidateGeneratorKind,
    "mapping.spatial_pnr",
    "loom.mapping.spatial_pnr.generator.v24",
    stagedInputSlots,
    stagedOutputSlots,
    ResolvedDseConfigViewContract{
        ::loom::pnr::resolvedSpatialPnrConfigSchemaDescriptorBytes(),
        validateSpatialConfig},
    CandidateGeneratorDeterminism::Deterministic,
    pnrCandidateGeneratorWorkUnits,
    nullptr,
    ProviderForm::InProcess,
    nullptr,
    nullptr,
    nullptr,
    CandidateGeneratorRegistry::Staged,
};

::loom::pnr::SpatialPnrGenerationOutcome invalidOutcome(std::string message) {
  return ::loom::pnr::InvalidSpatialPnrGeneration{
      ::loom::pnr::InvalidSpatialPnrGenerationReason::FrozenInput,
      {},
      std::move(message)};
}

const ArtifactRootReference &
singleInput(llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
            InputSlot slot) {
  return inputBindings[slot].artifacts.front();
}

/// Strictly imports one exact D/T/F/C/K binding of either registry shape and
/// invokes the Spatial PnR owner. Under the staged shape the adopted
/// `policy_bundle` passes the bundle cardinality rule here and reaches the
/// Spatial invocation as the adopted handle, never as a reference to import.
::loom::pnr::SpatialPnrGenerationOutcome invokeSpatial(
    const CandidateGeneratorDescriptor &selected,
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
    const ResolvedCandidateGeneratorBinding &binding,
    llvm::ArrayRef<evaluation::FinalizedModelParameterBundle> adoptedPolicy,
    const ArtifactStore &store, std::uint32_t candidateWorkerCount,
    const ExecutionControlView &executionControl,
    std::optional<std::uint64_t> maximumCandidatePublications,
    ExecutionResourceBudget executionBudget) {
  if (binding.descriptorRef() != selected.reference())
    return invalidOutcome("binding does not select the Spatial PnR generator");
  if (llvm::Error error = validateCandidateGeneratorInputBindings(
          selected.reference(), inputBindings))
    return invalidOutcome(llvm::toString(std::move(error)));

  auto config = ::loom::pnr::adoptResolvedSpatialPnrConfigView(
      ::loom::pnr::resolvedSpatialPnrConfigSchemaDescriptorBytes(),
      binding.canonicalConfigBytes(), binding.configDigest());
  if (!config)
    return invalidOutcome(llvm::toString(config.takeError()));
  std::optional<::loom::pnr::SpatialPnrCorrectionInputs> correction;
  if (selected.registry == CandidateGeneratorRegistry::Staged) {
    auto policy = admitSpatialPolicyBundle(*config, adoptedPolicy);
    if (!policy)
      return invalidOutcome(llvm::toString(policy.takeError()));
    if (*policy)
      correction.emplace(::loom::pnr::SpatialPnrCorrectionInputs{
          std::move(*policy), std::nullopt, {}});
  }

  auto dataflowArtifact = ::dataflow::importCanonicalDataflow(
      singleInput(inputBindings, DataflowInput), store);
  if (!dataflowArtifact)
    return invalidOutcome(llvm::toString(dataflowArtifact.takeError()));
  const auto &dataflow = dataflowArtifact->view();

  auto fabric = ::loom::fabric::importEntireFabricRoot(
      singleInput(inputBindings, FabricInput), store);
  if (!fabric)
    return invalidOutcome(llvm::toString(fabric.takeError()));
  auto physicalTiming = ::loom::fabric::importFabricPhysicalTimingProfile(
      singleInput(inputBindings, PhysicalTimingProfileInput), fabric->view(),
      store);
  if (!physicalTiming)
    return invalidOutcome(llvm::toString(physicalTiming.takeError()));
  auto tech = ::loom::mapping::importTechMapping(
      singleInput(inputBindings, TechMappingInput), store);
  if (!tech)
    return invalidOutcome(llvm::toString(tech.takeError()));
  auto constraints = ::loom::mapping::importSpatialMappingConstraintSet(
      singleInput(inputBindings, ConstraintInput), store);
  if (!constraints)
    return invalidOutcome(llvm::toString(constraints.takeError()));

  if (tech->view().dataflowIdentity() != dataflow.identity() ||
      tech->view().fabricIdentity() != fabric->view().identity() ||
      constraints->view().dataflowIdentity() != dataflow.identity() ||
      constraints->view().techMappingIdentity() != tech->view().identity() ||
      constraints->view().fabricIdentity() != fabric->view().identity())
    return invalidOutcome("D/T/F/K binding has inconsistent artifact owners");

  ::loom::pnr::SpatialPnrGenerationInputs generationInputs{
      dataflow,
      tech->view(),
      fabric->view(),
      *physicalTiming,
      *config,
      constraints->view(),
      store,
      candidateWorkerCount,
      executionControl,
      nullptr,
      nullptr,
      nullptr,
      true,
      maximumCandidatePublications,
      executionBudget};
  generationInputs.correction = correction ? &*correction : nullptr;
  return ::loom::pnr::generateSpatialMappings(generationInputs);
}

CandidateGeneratorIncompleteReason adaptUnverifiedInfeasibility(
    ::loom::pnr::SpatialPnrInfeasibilityProofKind kind) {
  switch (kind) {
  case ::loom::pnr::SpatialPnrInfeasibilityProofKind::FrozenDerivedContext:
  case ::loom::pnr::SpatialPnrInfeasibilityProofKind::FrozenActiveProblem:
  case ::loom::pnr::SpatialPnrInfeasibilityProofKind::InitializerRelation:
  case ::loom::pnr::SpatialPnrInfeasibilityProofKind::GraphBoundaryEndpointHall:
    return CandidateGeneratorIncompleteReason::ProofNotEstablished;
  }
  llvm_unreachable("unknown Spatial PnR infeasibility kind");
}

llvm::Expected<CandidateGeneratorProviderResult>
invokeSpatialProvider(llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
                      const ResolvedCandidateGeneratorBinding &binding,
                      const ArtifactStore &store, const BlobStore &,
                      const CandidateGeneratorInvocationView &invocation) {
  const bool staged = binding.descriptorRef() == stagedDescriptor.reference();
  ::loom::pnr::SpatialPnrGenerationOutcome outcome = invokeSpatial(
      staged ? stagedDescriptor : descriptor, inputs, binding,
      invocation.adoptedBundles(
          CandidateGeneratorInputSlotRef(PolicyBundleInput)),
      store, defaultCandidateWorkerCount(invocation.executionBudget()),
      invocation.executionControl(),
      invocation.maximumOutputArtifacts(CandidateGeneratorOutputSlotRef(0)),
      invocation.executionBudget());
  if (const auto *invalid =
          std::get_if<::loom::pnr::InvalidSpatialPnrGeneration>(&outcome))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "spatial_pnr_generator_invalid: " +
                                       invalid->diagnostic);
  const std::optional<ArtifactRootReference> trace =
      spatialCorrectionTraceOf(outcome);
  const auto result =
      [&](std::optional<CandidateGeneratorIncompleteReason> reason,
          std::vector<ArtifactRootReference> candidates,
          const ::loom::pnr::SpatialPnrGenerationAccounting &accounting)
      -> CandidateGeneratorProviderResult {
    std::vector<CandidateGeneratorLineageEdge> lineageEdges;
    lineageEdges.reserve(candidates.size());
    for (const ArtifactRootReference &candidate : candidates)
      lineageEdges.push_back(CandidateGeneratorLineageEdge{
          CandidateGeneratorLineageEdgeKind::MechanicalDerivation,
          CandidateGeneratorOutputSlotRef(0),
          candidate,
          {},
          {}});
    std::vector<CandidateGeneratorOutputBinding> outputs = {
        {CandidateGeneratorOutputSlotRef(0), std::move(candidates)}};
    if (staged)
      bindSpatialCorrectionTraceOutput(
          trace ? std::vector<ArtifactRootReference>{*trace}
                : std::vector<ArtifactRootReference>{},
          outputs, lineageEdges);
    std::vector<CandidateGeneratorWorkUnitSummary> workSummary =
        spatialPnrCandidateGeneratorWorkSummary(accounting);
    if (reason)
      return {IncompleteCandidateGeneratorResult{*reason, std::move(outputs),
                                                 std::move(lineageEdges)},
              std::move(workSummary)};
    return {CompletedCandidateGeneratorResult{std::move(outputs),
                                              std::move(lineageEdges)},
            std::move(workSummary)};
  };
  if (auto *generated =
          std::get_if<::loom::pnr::GeneratedSpatialMappings>(&outcome))
    return result(pnrGenerationIncompleteReason(generated->termination),
                  std::move(generated->candidates), generated->accounting);
  if (const auto *infeasible =
          std::get_if<::loom::pnr::ProvenInfeasibleSpatialMapping>(&outcome))
    return result(adaptUnverifiedInfeasibility(infeasible->proofKind), {},
                  infeasible->accounting);
  if (const auto *incomplete =
          std::get_if<::loom::pnr::IncompleteSpatialPnrGeneration>(&outcome))
    return result(incomplete->reason ==
                          ::loom::pnr::IncompleteSpatialPnrGenerationReason::
                              SemanticLimitReached
                      ? CandidateGeneratorIncompleteReason::SemanticLimitReached
                      : CandidateGeneratorIncompleteReason::ProofNotEstablished,
                  {}, incomplete->accounting);
  if (auto *interrupted =
          std::get_if<::loom::pnr::InterruptedSpatialPnrGeneration>(&outcome))
    return result(CandidateGeneratorIncompleteReason::CancelledOrTimeout,
                  std::move(interrupted->candidates), interrupted->accounting);
  if (const auto *unsupported =
          std::get_if<::loom::pnr::UnsupportedSpatialPnrGeneration>(&outcome))
    return result(CandidateGeneratorIncompleteReason::Unsupported, {},
                  unsupported->accounting);
  return result(
      CandidateGeneratorIncompleteReason::ExecutionFailed, {},
      std::get<::loom::pnr::InternalSpatialPnrGeneration>(outcome).accounting);
}

const CandidateGeneratorProvider provider{
    descriptor.reference(),
    CandidateGeneratorInProcessProvider{invokeSpatialProvider}};

const CandidateGeneratorProvider stagedProvider{
    stagedDescriptor.reference(),
    CandidateGeneratorInProcessProvider{invokeSpatialProvider}};

} // namespace

const CandidateGeneratorDescriptor &spatialPnrCandidateGeneratorDescriptor() {
  return descriptor;
}

const CandidateGeneratorDescriptor &
stagedSpatialPnrCandidateGeneratorDescriptor() {
  return stagedDescriptor;
}

CandidateGeneratorInputSlotDescriptor
spatialPolicyBundleInputSlot(CandidateGeneratorInputSlotRef slot) {
  return {slot,
          "policy_bundle",
          PlanValueRole::CandidateSet,
          &evaluation::modelParameterBundleSchema,
          PlanValueCardinality::ZeroOrOne,
          &learned::correctionPolicyContract().reference};
}

CandidateGeneratorOutputSlotDescriptor
spatialCorrectionTraceOutputSlotDescriptor(PlanValueCardinality cardinality) {
  return {spatialCorrectionTraceOutputSlot, "correction_trace",
          PlanValueRole::CandidateSet, &::loom::pnr::spatialCorrectionTraceSchema,
          cardinality};
}

llvm::Expected<std::optional<::loom::pnr::SpatialCorrectionPolicyInput>>
admitSpatialPolicyBundle(
    const ::loom::pnr::ResolvedPnrConfigView &config,
    llvm::ArrayRef<evaluation::FinalizedModelParameterBundle> adopted) {
  const bool learned = config.policy().search.correctionPolicy() != nullptr;
  if (learned && adopted.size() != 1)
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "learned correction requires exactly one policy bundle");
  if (!learned && !adopted.empty())
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "a policy bundle requires learned correction");
  if (!learned)
    return std::nullopt;
  return ::loom::pnr::SpatialCorrectionPolicyInput{adopted.front().reference(),
                                                   std::cref(adopted.front())};
}

std::optional<ArtifactRootReference> spatialCorrectionTraceOf(
    const ::loom::pnr::SpatialPnrGenerationOutcome &outcome) {
  return std::visit(
      [](const auto &value) -> std::optional<ArtifactRootReference> {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T,
                                     ::loom::pnr::InvalidSpatialPnrGeneration> ||
                      std::is_same_v<T,
                                     ::loom::pnr::InternalSpatialPnrGeneration>)
          return std::nullopt;
        else
          return value.correctionTrace;
      },
      outcome);
}

void bindSpatialCorrectionTraceOutput(
    std::vector<ArtifactRootReference> traces,
    std::vector<CandidateGeneratorOutputBinding> &outputs,
    std::vector<CandidateGeneratorLineageEdge> &lineage) {
  llvm::sort(traces, artifactRootReferenceLess);
  traces.erase(std::unique(traces.begin(), traces.end()), traces.end());
  for (const ArtifactRootReference &trace : traces)
    lineage.push_back(CandidateGeneratorLineageEdge{
        CandidateGeneratorLineageEdgeKind::MechanicalDerivation,
        spatialCorrectionTraceOutputSlot,
        trace,
        {},
        {}});
  outputs.push_back({spatialCorrectionTraceOutputSlot, std::move(traces)});
}

std::vector<CandidateGeneratorWorkUnitSummary>
spatialPnrCandidateGeneratorWorkSummary(
    const ::loom::pnr::SpatialPnrGenerationAccounting &accounting) {
  const std::array<std::uint64_t, pnrCandidateGeneratorWorkUnits.size()>
      planned = {
          accounting.plannedSeedAttemptSlots,
          accounting.plannedInitializerAssignmentAttempts,
          accounting.plannedEndpointExpansionSlots,
          accounting.plannedNegotiationIterationSlots,
          accounting.plannedCalibrationProposalSlots,
          accounting.plannedAnnealingBaseProposalSlots,
          accounting.plannedAnnealingMovableProposalSlots,
          accounting.plannedExactRepairRegionDecisions,
          accounting.plannedExactRepairSolverCalls,
      };
  const std::array<std::uint64_t, pnrCandidateGeneratorWorkUnits.size()>
      consumed = {
          accounting.seedAttemptSlots,
          accounting.initializerAssignmentAttempts,
          accounting.endpointExpansionSlots,
          accounting.negotiationIterationSlots,
          accounting.calibrationProposalSlots,
          accounting.annealingBaseProposalSlots,
          accounting.annealingMovableProposalSlots,
          accounting.exactRepairRegionDecisions,
          accounting.exactRepairSolverCalls,
      };
  std::vector<CandidateGeneratorWorkUnitSummary> summary;
  summary.reserve(consumed.size());
  for (std::size_t ordinal = 0; ordinal != consumed.size(); ++ordinal)
    summary.push_back({CandidateGeneratorWorkUnitRef(ordinal), planned[ordinal],
                       consumed[ordinal]});
  return summary;
}

std::optional<CandidateGeneratorIncompleteReason> pnrGenerationIncompleteReason(
    ::loom::pnr::PnrGenerationTermination termination) {
  switch (termination) {
  case ::loom::pnr::PnrGenerationTermination::FixedAttemptsCompleted:
    return std::nullopt;
  case ::loom::pnr::PnrGenerationTermination::SemanticLimitReached:
    return CandidateGeneratorIncompleteReason::SemanticLimitReached;
  case ::loom::pnr::PnrGenerationTermination::ProofNotEstablished:
    return CandidateGeneratorIncompleteReason::ProofNotEstablished;
  }
  llvm_unreachable("unknown PnR generation termination");
}

llvm::Error registerSpatialPnrCandidateGenerator() {
  for (const auto &[registered, implementation] :
       {std::pair(&descriptor, &provider),
        std::pair(&stagedDescriptor, &stagedProvider)}) {
    if (llvm::Error error = registerCandidateGeneratorDescriptor(*registered))
      return error;
    if (llvm::Error error = registerCandidateGeneratorProvider(*implementation))
      return error;
  }
  return llvm::Error::success();
}

llvm::Expected<std::vector<CandidateGeneratorInputBinding>>
bindSpatialPnrCandidateGeneratorInputs(
    const ArtifactRootReference &dataflow,
    const ArtifactRootReference &techMapping,
    const ArtifactRootReference &fabric,
    const ArtifactRootReference &physicalTimingProfile,
    const ArtifactRootReference &constraints) {
  if (llvm::Error error = registerSpatialPnrCandidateGenerator())
    return std::move(error);
  std::vector<CandidateGeneratorInputBinding> bindings = {
      {CandidateGeneratorInputSlotRef(DataflowInput), {dataflow}},
      {CandidateGeneratorInputSlotRef(TechMappingInput), {techMapping}},
      {CandidateGeneratorInputSlotRef(FabricInput), {fabric}},
      {CandidateGeneratorInputSlotRef(PhysicalTimingProfileInput),
       {physicalTimingProfile}},
      {CandidateGeneratorInputSlotRef(ConstraintInput), {constraints}},
  };
  if (llvm::Error error = validateCandidateGeneratorInputBindings(
          descriptor.reference(), bindings))
    return std::move(error);
  return bindings;
}

llvm::Expected<ResolvedCandidateGeneratorBinding>
resolveSpatialPnrCandidateGeneratorBinding(
    const ::loom::pnr::ResolvedPnrConfigView &config) {
  if (llvm::Error error = registerSpatialPnrCandidateGenerator())
    return std::move(error);
  return ResolvedCandidateGeneratorBinding::get(
      descriptor.reference(), config.canonicalViewBytes(), config.digest());
}

::loom::pnr::SpatialPnrGenerationOutcome invokeSpatialPnrCandidateGenerator(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
    const ResolvedCandidateGeneratorBinding &binding,
    const ArtifactStore &store, std::uint32_t candidateWorkerCount,
    const ExecutionControlView &executionControl,
    std::optional<std::uint64_t> maximumCandidatePublications,
    ExecutionResourceBudget executionBudget) {
  return invokeSpatial(descriptor, inputBindings, binding, {}, store,
                       candidateWorkerCount, executionControl,
                       maximumCandidatePublications, executionBudget);
}

llvm::Expected<std::vector<CandidateGeneratorInputBinding>>
bindStagedSpatialPnrCandidateGeneratorInputs(
    const ArtifactRootReference &dataflow,
    const ArtifactRootReference &techMapping,
    const ArtifactRootReference &fabric,
    const ArtifactRootReference &physicalTimingProfile,
    const ArtifactRootReference &constraints,
    const std::optional<ArtifactRootReference> &policyBundle) {
  if (llvm::Error error = registerSpatialPnrCandidateGenerator())
    return std::move(error);
  std::vector<CandidateGeneratorInputBinding> bindings = {
      {CandidateGeneratorInputSlotRef(DataflowInput), {dataflow}},
      {CandidateGeneratorInputSlotRef(TechMappingInput), {techMapping}},
      {CandidateGeneratorInputSlotRef(FabricInput), {fabric}},
      {CandidateGeneratorInputSlotRef(PhysicalTimingProfileInput),
       {physicalTimingProfile}},
      {CandidateGeneratorInputSlotRef(ConstraintInput), {constraints}},
      {CandidateGeneratorInputSlotRef(PolicyBundleInput), {}},
  };
  if (policyBundle)
    bindings[PolicyBundleInput].artifacts.push_back(*policyBundle);
  if (llvm::Error error = validateCandidateGeneratorInputBindings(
          stagedDescriptor.reference(), bindings))
    return std::move(error);
  return bindings;
}

llvm::Expected<ResolvedCandidateGeneratorBinding>
resolveStagedSpatialPnrCandidateGeneratorBinding(
    const ::loom::pnr::ResolvedPnrConfigView &config) {
  if (llvm::Error error = registerSpatialPnrCandidateGenerator())
    return std::move(error);
  return ResolvedCandidateGeneratorBinding::get(
      stagedDescriptor.reference(), config.canonicalViewBytes(),
      config.digest());
}

} // namespace loom::dse
