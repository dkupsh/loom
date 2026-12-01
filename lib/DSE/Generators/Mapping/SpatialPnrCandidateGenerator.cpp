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
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"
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

const CandidateGeneratorDescriptor &
selectedDescriptor(CandidateGeneratorRegistry registry) {
  return registry == CandidateGeneratorRegistry::Staged ? stagedDescriptor
                                                        : descriptor;
}

llvm::Expected<::loom::pnr::ResolvedPnrConfigView>
adoptConfig(const ResolvedCandidateGeneratorBinding &binding) {
  return ::loom::pnr::adoptResolvedSpatialPnrConfigView(
      ::loom::pnr::resolvedSpatialPnrConfigSchemaDescriptorBytes(),
      binding.canonicalConfigBytes(), binding.configDigest());
}

/// Strictly imports one exact D/T/F/C/K binding of either registry shape and
/// invokes the Spatial PnR owner. An admitted policy reaches the Spatial
/// invocation as the adopted handle, never as a reference to import; a
/// replay passes the recorded trace instead.
::loom::pnr::SpatialPnrGenerationOutcome invokeSpatial(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
    const ResolvedCandidateGeneratorBinding &binding,
    const ::loom::pnr::ResolvedPnrConfigView &config,
    const ::loom::pnr::SpatialPnrCorrectionInputs *correction,
    const ArtifactStore &store, std::uint32_t candidateWorkerCount,
    const ExecutionControlView &executionControl,
    std::optional<std::uint64_t> maximumCandidatePublications,
    ExecutionResourceBudget executionBudget) {
  if (llvm::Error error = validateCandidateGeneratorInputBindings(
          binding.descriptorRef(), inputBindings))
    return invalidOutcome(llvm::toString(std::move(error)));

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
      config,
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
  generationInputs.correction = correction;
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

const std::vector<CandidateGeneratorOutputBinding> &
outputBindingsOf(const CandidateGeneratorProviderResult &result) {
  return std::visit(
      [](const auto &outcome)
          -> const std::vector<CandidateGeneratorOutputBinding> & {
        using T = std::decay_t<decltype(outcome)>;
        if constexpr (std::is_same_v<T, IncompleteCandidateGeneratorResult>)
          return outcome.retainedOutputBindings;
        else
          return outcome.outputBindings;
      },
      result.outcome);
}

std::optional<CandidateGeneratorIncompleteReason>
incompleteReasonOf(const CandidateGeneratorProviderResult &result) {
  if (const auto *incomplete =
          std::get_if<IncompleteCandidateGeneratorResult>(&result.outcome))
    return incomplete->reason;
  return std::nullopt;
}

/// Maps one Spatial outcome to the provider result of either registry shape;
/// the staged shape binds `trace` on its trace output. Invalid is the
/// caller's to classify.
CandidateGeneratorProviderResult
providerResult(::loom::pnr::SpatialPnrGenerationOutcome outcome, bool staged,
               const std::optional<ArtifactRootReference> &trace) {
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

llvm::Error invalidGeneratorError(llvm::Error error) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                 "spatial_pnr_generator_invalid: " +
                                     llvm::toString(std::move(error)));
}

llvm::Expected<CandidateGeneratorProviderResult>
invokeSpatialProvider(llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
                      const ResolvedCandidateGeneratorBinding &binding,
                      const ArtifactStore &store, const BlobStore &,
                      const CandidateGeneratorInvocationView &invocation) {
  const bool staged = binding.descriptorRef() == stagedDescriptor.reference();
  auto config = adoptConfig(binding);
  if (!config)
    return invalidGeneratorError(config.takeError());
  std::optional<::loom::pnr::SpatialPnrCorrectionInputs> correction;
  if (staged) {
    constexpr CandidateGeneratorInputSlotRef slot(PolicyBundleInput);
    auto admitted = admitSpatialPolicyBundle(
        *config, invocation.adoptedBundles(slot), slot);
    if (!admitted)
      return admitted.takeError();
    if (*admitted)
      correction.emplace(::loom::pnr::SpatialPnrCorrectionInputs{
          std::move(**admitted), std::nullopt, {}});
  }
  ::loom::pnr::SpatialPnrGenerationOutcome outcome = invokeSpatial(
      inputs, binding, *config, correction ? &*correction : nullptr, store,
      defaultCandidateWorkerCount(invocation.executionBudget()),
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
  return providerResult(std::move(outcome), staged, trace);
}

/// Lineage replay of one staged kind 0 invocation under LearnedCorrection:
/// its one Spatial invocation replays the recorded trace without adopting
/// the bundle.
llvm::Expected<std::optional<CandidateGeneratorProviderResult>>
replaySpatialProvider(llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
                      const ResolvedCandidateGeneratorBinding &binding,
                      const CandidateGeneratorProviderResult &recorded,
                      const ArtifactStore &store, const BlobStore &,
                      const CandidateGeneratorInvocationView &invocation) {
  auto config = adoptConfig(binding);
  if (!config)
    return invalidGeneratorError(config.takeError());
  constexpr CandidateGeneratorInputSlotRef slot(PolicyBundleInput);
  if (llvm::Error error = checkSpatialPolicyBundleCardinality(
          *config, inputs[PolicyBundleInput].artifacts.size(), slot))
    return std::move(error);
  if (!config->policy().search.correctionPolicy())
    return std::nullopt;
  // A Spatial invocation publishes its trace when it ends after passing Input
  // Admission. An honest record holds no trace exactly after an InternalError
  // at any point, a stop observed during Input Admission, or an Unsupported
  // bundle admission. That record holds nothing and is recovered cold; any
  // other record without a trace is not a record of this invocation.
  if (llvm::none_of(outputBindingsOf(recorded), [](const auto &binding) {
        return !binding.artifacts.empty();
      })) {
    const std::optional<CandidateGeneratorIncompleteReason> reason =
        incompleteReasonOf(recorded);
    if (reason == CandidateGeneratorIncompleteReason::ExecutionFailed ||
        reason == CandidateGeneratorIncompleteReason::CancelledOrTimeout ||
        reason == CandidateGeneratorIncompleteReason::Unsupported)
      return std::nullopt;
    return spatialCorrectionTraceMismatch(
        "the record holds no trace of its Spatial invocation");
  }
  auto traces = importRecordedSpatialCorrectionTraces(
      recorded, inputs[PolicyBundleInput].artifacts.front(), store);
  if (!traces)
    return traces.takeError();
  const ArtifactRootReference &techMapping =
      singleInput(inputs, TechMappingInput);
  const std::optional<ArtifactRootReference> trace = traces->find(techMapping);
  if (!trace || traces->byTechMapping.size() != 1)
    return spatialCorrectionTraceMismatch(
        "the record holds no trace of exactly its one Spatial invocation");
  const ::loom::pnr::SpatialPnrCorrectionInputs correction{std::nullopt,
                                                           *trace, {}};
  ::loom::pnr::SpatialPnrGenerationOutcome outcome = invokeSpatial(
      inputs, binding, *config, &correction, store,
      defaultCandidateWorkerCount(invocation.executionBudget()),
      invocation.executionControl(),
      invocation.maximumOutputArtifacts(CandidateGeneratorOutputSlotRef(0)),
      invocation.executionBudget());
  if (auto *invalid =
          std::get_if<::loom::pnr::InvalidSpatialPnrGeneration>(&outcome))
    return llvm::make_error<SpatialCorrectionReplayFailure>(
        std::move(*invalid));
  if (auto *internal =
          std::get_if<::loom::pnr::InternalSpatialPnrGeneration>(&outcome))
    return llvm::make_error<SpatialCorrectionReplayFailure>(
        std::move(*internal));
  // A replay publishes no trace; its record's trace is the replayed one.
  CandidateGeneratorProviderResult replayed =
      providerResult(std::move(outcome), true, trace);
  if (llvm::Error error = requireSpatialReplayReproducesRecord(
          replayed, recorded, *traces, invocation))
    return std::move(error);
  return replayed;
}

const CandidateGeneratorProvider provider{
    descriptor.reference(),
    CandidateGeneratorInProcessProvider{invokeSpatialProvider}};

const CandidateGeneratorProvider stagedProvider{
    stagedDescriptor.reference(),
    CandidateGeneratorInProcessProvider{invokeSpatialProvider,
                                        replaySpatialProvider}};


} // namespace

const CandidateGeneratorDescriptor &
spatialPnrCandidateGeneratorDescriptor(CandidateGeneratorRegistry registry) {
  return selectedDescriptor(registry);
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
  return {spatialCorrectionTraceOutputSlot,
          "correction_trace",
          PlanValueRole::CandidateSet,
          &::loom::pnr::spatialCorrectionTraceSchema,
          cardinality,
          nullptr,
          std::nullopt,
          CandidateGeneratorOutputBound::Complete};
}

llvm::Error checkSpatialPolicyBundleCardinality(
    const ::loom::pnr::ResolvedPnrConfigView &config, std::size_t boundCount,
    CandidateGeneratorInputSlotRef slot) {
  const bool learned = config.policy().search.correctionPolicy() != nullptr;
  if (learned && boundCount != 1)
    return llvm::make_error<CandidateGeneratorInvalidInput>(
        slot, "learned correction requires exactly one policy bundle");
  if (!learned && boundCount != 0)
    return llvm::make_error<CandidateGeneratorInvalidInput>(
        slot, "a policy bundle requires learned correction");
  return llvm::Error::success();
}

llvm::Expected<std::optional<::loom::pnr::SpatialCorrectionPolicyInput>>
admitSpatialPolicyBundle(
    const ::loom::pnr::ResolvedPnrConfigView &config,
    llvm::ArrayRef<evaluation::FinalizedModelParameterBundle> adopted,
    CandidateGeneratorInputSlotRef slot) {
  if (llvm::Error error =
          checkSpatialPolicyBundleCardinality(config, adopted.size(), slot))
    return std::move(error);
  if (adopted.empty())
    return std::nullopt;
  return ::loom::pnr::SpatialCorrectionPolicyInput{adopted.front().reference(),
                                                   std::cref(adopted.front())};
}

char SpatialCorrectionReplayFailure::ID = 0;

void SpatialCorrectionReplayFailure::log(llvm::raw_ostream &stream) const {
  if (const auto *invalid =
          std::get_if<::loom::pnr::InvalidSpatialPnrGeneration>(&outcome_)) {
    stream << (invalid->reason == ::loom::pnr::InvalidSpatialPnrGenerationReason::
                                      CorrectionTraceMismatch
                   ? "spatial_correction_replay_invalid: "
                     "correction_trace_mismatch: "
                   : "spatial_correction_replay_invalid: frozen_input: ")
           << invalid->diagnostic;
    return;
  }
  if (std::holds_alternative<::loom::pnr::InterruptedSpatialPnrGeneration>(
          outcome_)) {
    stream << "spatial_correction_replay_interrupted: the replay's execution "
              "control stopped it before it reproduced the record";
    return;
  }
  stream << "spatial_correction_replay_internal: "
         << std::get<::loom::pnr::InternalSpatialPnrGeneration>(outcome_)
                .diagnostic;
}

std::error_code SpatialCorrectionReplayFailure::convertToErrorCode() const {
  return llvm::inconvertibleErrorCode();
}

llvm::Error spatialCorrectionTraceMismatch(std::string diagnostic) {
  return llvm::make_error<SpatialCorrectionReplayFailure>(
      ::loom::pnr::InvalidSpatialPnrGeneration{
          ::loom::pnr::InvalidSpatialPnrGenerationReason::
              CorrectionTraceMismatch,
          {},
          std::move(diagnostic)});
}

std::optional<ArtifactRootReference> RecordedSpatialCorrectionTraces::find(
    const ArtifactRootReference &techMapping) const {
  auto found = llvm::lower_bound(
      byTechMapping, techMapping, [](const auto &entry, const auto &key) {
        return artifactRootReferenceLess(entry.first, key);
      });
  if (found == byTechMapping.end() || found->first != techMapping)
    return std::nullopt;
  return found->second;
}

llvm::Expected<RecordedSpatialCorrectionTraces>
importRecordedSpatialCorrectionTraces(
    const CandidateGeneratorProviderResult &recorded,
    const ArtifactRootReference &policyBundle, const ArtifactStore &store) {
  const auto &outputs = outputBindingsOf(recorded);
  if (outputs.size() <= spatialCorrectionTraceOutputSlot.ordinal())
    return spatialCorrectionTraceMismatch(
        "the record has no correction trace output");
  RecordedSpatialCorrectionTraces traces;
  const std::optional<CandidateGeneratorIncompleteReason> reason =
      incompleteReasonOf(recorded);
  traces.interrupted =
      reason == CandidateGeneratorIncompleteReason::CancelledOrTimeout;
  traces.failed = reason == CandidateGeneratorIncompleteReason::ExecutionFailed;
  traces.reproducesWork = !traces.interrupted && !traces.failed;
  for (const ArtifactRootReference &root :
       outputs[spatialCorrectionTraceOutputSlot.ordinal()].artifacts) {
    auto trace = ::loom::pnr::importSpatialCorrectionTrace(root, store);
    if (!trace)
      return llvm::make_error<SpatialCorrectionReplayFailure>(
          ::loom::pnr::InvalidSpatialPnrGeneration{
              ::loom::pnr::InvalidSpatialPnrGenerationReason::FrozenInput,
              {},
              llvm::toString(trace.takeError())});
    if (trace->policyBundle != policyBundle)
      return spatialCorrectionTraceMismatch(
          "a recorded trace names another policy bundle");
    traces.reproducesWork &=
        !std::holds_alternative<::loom::pnr::SpatialCorrectionTraceInterrupted>(
            trace->outcome) &&
        llvm::all_of(trace->slots, [](const auto &slot) {
          return slot.stop == ::loom::pnr::SpatialCorrectionSlotStop::Completed;
        });
    traces.byTechMapping.emplace_back(trace->invocation.roots.techMapping,
                                      root);
  }
  llvm::sort(traces.byTechMapping, [](const auto &lhs, const auto &rhs) {
    return artifactRootReferenceLess(lhs.first, rhs.first);
  });
  for (std::size_t index = 1; index < traces.byTechMapping.size(); ++index)
    if (traces.byTechMapping[index - 1].first ==
        traces.byTechMapping[index].first)
      return spatialCorrectionTraceMismatch(
          "two recorded traces ran one TechMapping");
  return traces;
}

llvm::Error requireSpatialReplayReproducesRecord(
    const CandidateGeneratorProviderResult &replayed,
    const CandidateGeneratorProviderResult &recorded,
    const RecordedSpatialCorrectionTraces &traces,
    const CandidateGeneratorInvocationView &invocation) {
  if (invocation.stopRequested()) {
    ::loom::pnr::InterruptedSpatialPnrGeneration interrupted;
    interrupted.candidates =
        outputBindingsOf(replayed)[CandidateGeneratorOutputSlotRef(0).ordinal()]
            .artifacts;
    return llvm::make_error<SpatialCorrectionReplayFailure>(
        std::move(interrupted));
  }
  const auto internal = [](llvm::StringRef what) {
    return llvm::make_error<SpatialCorrectionReplayFailure>(
        ::loom::pnr::InternalSpatialPnrGeneration{
            ::loom::pnr::InternalSpatialPnrGenerationReason::Correction,
            {},
            ("replayed decisions reproduced the record but its " + what +
             " differs")
                .str()});
  };
  const auto &replayedOutputs = outputBindingsOf(replayed);
  const auto &recordedOutputs = outputBindingsOf(recorded);
  const auto traceSlot = [](const auto &outputs) {
    return outputs.size() > spatialCorrectionTraceOutputSlot.ordinal()
               ? llvm::ArrayRef(
                     outputs[spatialCorrectionTraceOutputSlot.ordinal()]
                         .artifacts)
               : llvm::ArrayRef<ArtifactRootReference>();
  };
  if (traceSlot(replayedOutputs) != traceSlot(recordedOutputs))
    return spatialCorrectionTraceMismatch(
        "the record holds a trace of a Spatial invocation the replay did not "
        "run");
  if (replayed.outcome.index() != recorded.outcome.index() ||
      incompleteReasonOf(replayed) != incompleteReasonOf(recorded))
    return internal("outcome");
  if (replayedOutputs.size() != recordedOutputs.size() ||
      !llvm::all_of(llvm::zip_equal(replayedOutputs, recordedOutputs),
                    [](const auto &pair) {
                      const auto &[lhs, rhs] = pair;
                      return lhs.slot == rhs.slot &&
                             lhs.artifacts == rhs.artifacts;
                    }))
    return internal("output set");
  if (traces.reproducesWork && replayed.workSummary != recorded.workSummary)
    return internal("work summary");
  return llvm::Error::success();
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
    const ArtifactRootReference &constraints,
    const std::optional<ArtifactRootReference> &policyBundle,
    CandidateGeneratorRegistry registry) {
  if (llvm::Error error = registerSpatialPnrCandidateGenerator())
    return std::move(error);
  const CandidateGeneratorDescriptor &selected = selectedDescriptor(registry);
  std::vector<CandidateGeneratorInputBinding> bindings = {
      {CandidateGeneratorInputSlotRef(DataflowInput), {dataflow}},
      {CandidateGeneratorInputSlotRef(TechMappingInput), {techMapping}},
      {CandidateGeneratorInputSlotRef(FabricInput), {fabric}},
      {CandidateGeneratorInputSlotRef(PhysicalTimingProfileInput),
       {physicalTimingProfile}},
      {CandidateGeneratorInputSlotRef(ConstraintInput), {constraints}},
  };
  if (selected.findInputSlot(CandidateGeneratorInputSlotRef(PolicyBundleInput)))
    bindings.push_back({CandidateGeneratorInputSlotRef(PolicyBundleInput),
                        policyBundle ? std::vector{*policyBundle}
                                     : std::vector<ArtifactRootReference>{}});
  else if (policyBundle)
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "spatial_pnr_generator_invalid: the selected registry shape has no "
        "policy_bundle slot");
  if (llvm::Error error = validateCandidateGeneratorInputBindings(
          selected.reference(), bindings))
    return std::move(error);
  return bindings;
}

llvm::Expected<ResolvedCandidateGeneratorBinding>
resolveSpatialPnrCandidateGeneratorBinding(
    const ::loom::pnr::ResolvedPnrConfigView &config,
    CandidateGeneratorRegistry registry) {
  if (llvm::Error error = registerSpatialPnrCandidateGenerator())
    return std::move(error);
  return ResolvedCandidateGeneratorBinding::get(
      selectedDescriptor(registry).reference(), config.canonicalViewBytes(),
      config.digest());
}

::loom::pnr::SpatialPnrGenerationOutcome invokeSpatialPnrCandidateGenerator(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
    const ResolvedCandidateGeneratorBinding &binding,
    const ArtifactStore &store, std::uint32_t candidateWorkerCount,
    const ExecutionControlView &executionControl,
    std::optional<std::uint64_t> maximumCandidatePublications,
    ExecutionResourceBudget executionBudget) {
  if (binding.descriptorRef() != descriptor.reference())
    return invalidOutcome("binding does not select the Spatial PnR generator");
  auto config = adoptConfig(binding);
  if (!config)
    return invalidOutcome(llvm::toString(config.takeError()));
  return invokeSpatial(inputBindings, binding, *config, nullptr, store,
                       candidateWorkerCount, executionControl,
                       maximumCandidatePublications, executionBudget);
}

} // namespace loom::dse
