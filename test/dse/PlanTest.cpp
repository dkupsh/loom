#include "DSE/Plan.h"
#include "DSE/PlanExecutor.h"

#include "Common/ArtifactStore.h"
#include "Common/BlobStore.h"
#include "Common/ComponentViewDigest.h"
#include "Config/ResolvedConfig.h"
#include "DSE/ResolvedConfigView.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace loom;
using namespace loom::dse;

[[noreturn]] void fail(const std::string &message) {
  std::cerr << "dse plan test failure: " << message << '\n';
  std::exit(1);
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    fail(llvm::toString(value.takeError()));
  return std::move(*value);
}

void requireErrorContains(llvm::Error error, llvm::StringRef needle) {
  const std::string message = llvm::toString(std::move(error));
  if (message.find(needle.str()) == std::string::npos)
    fail("expected error containing '" + needle.str() + "', got: " + message);
}

constexpr ArtifactSchemaDescriptor sourceSchema{"loom.test.plan_source",
                                                SchemaVersion{1, 0}};
constexpr ArtifactSchemaDescriptor candidateSchema{"loom.test.plan_candidate",
                                                   SchemaVersion{1, 0}};
constexpr std::array<std::uint8_t, 4> configSchema = {0x50, 0x4c, 0x41, 0x4e};

llvm::Error validateConfig(llvm::ArrayRef<std::uint8_t> bytes,
                           const ComponentViewDigest &digest) {
  if (bytes != llvm::ArrayRef<std::uint8_t>({0x01}))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "plan test config is not canonical");
  return validateComponentViewDigest(configSchema, bytes, digest);
}

llvm::Expected<std::vector<EvidenceObligationTemplateRef>>
resolveNoObligations(llvm::ArrayRef<std::uint8_t> bytes) {
  if (bytes != llvm::ArrayRef<std::uint8_t>({0x01}))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "plan test config is not canonical");
  return std::vector<EvidenceObligationTemplateRef>{};
}

constexpr std::array<CandidateGeneratorInputSlotDescriptor, 1> sourceInputs = {
    {{CandidateGeneratorInputSlotRef(0), "source", PlanValueRole::CandidateSet,
      &sourceSchema, PlanValueCardinality::ExactlyOne}}};
constexpr std::array<CandidateGeneratorInputSlotDescriptor, 1> candidateInputs =
    {{{CandidateGeneratorInputSlotRef(0), "parent", PlanValueRole::CandidateSet,
       &candidateSchema, PlanValueCardinality::FiniteSet}}};
constexpr std::array<CandidateGeneratorInputSlotDescriptor, 1> requiredInputs =
    {{{CandidateGeneratorInputSlotRef(0), "parent", PlanValueRole::CandidateSet,
       &candidateSchema, PlanValueCardinality::NonEmptySet}}};
constexpr std::array<CandidateGeneratorOutputSlotDescriptor, 1> outputs = {{{
    CandidateGeneratorOutputSlotRef(0),
    "candidate",
    PlanValueRole::CandidateSet,
    &candidateSchema,
    PlanValueCardinality::FiniteSet,
}}};
constexpr std::array<CandidateGeneratorWorkUnitDescriptor, 1> sourceWorkUnits =
    {{{CandidateGeneratorWorkUnitRef(0), "source_candidate_attempt"}}};
constexpr std::array<PromotionAcquisitionInputSlotDescriptor, 1>
    promotionInputs = {{{PromotionAcquisitionInputSlotRef(0), "candidate",
                         PlanValueRole::CandidateSet, &candidateSchema,
                         PlanValueCardinality::FiniteSet}}};

const CandidateGeneratorDescriptor sourceGenerator{
    CandidateGeneratorKind(0x7fff1000),
    "test.plan.source",
    "loom.test.plan.source.v1",
    sourceInputs,
    outputs,
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    CandidateGeneratorDeterminism::Deterministic,
    sourceWorkUnits,
    {},
    ProviderForm::InProcess};

const CandidateGeneratorDescriptor transformGenerator{
    CandidateGeneratorKind(0x7fff1001),
    "test.plan.transform",
    "loom.test.plan.transform.v1",
    candidateInputs,
    outputs,
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    CandidateGeneratorDeterminism::Deterministic,
    {},
    {},
    ProviderForm::InProcess};

const CandidateGeneratorDescriptor unavailableGenerator{
    CandidateGeneratorKind(0x7fff1002),
    "test.plan.unavailable",
    "loom.test.plan.unavailable.v1",
    candidateInputs,
    outputs,
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    CandidateGeneratorDeterminism::Deterministic,
    {},
    {},
    ProviderForm::InProcess};

const CandidateGeneratorDescriptor requiredConsumer{
    CandidateGeneratorKind(0x7fff1003),
    "test.plan.required_parent",
    "loom.test.plan.required_parent.v1",
    requiredInputs,
    outputs,
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    CandidateGeneratorDeterminism::Deterministic,
    {},
    {},
    ProviderForm::InProcess};

const PromotionAcquisitionDescriptor objectiveAcquisition{
    PromotionAcquisitionKind(0x7fff2000),
    "test.plan.objective",
    "loom.test.plan.objective.v1",
    promotionInputs,
    PromotionAcquisitionInputSlotRef(0),
    evaluation::CaseSubjectRoleRef(0),
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    resolveNoObligations,
};

const PromotionAcquisitionDescriptor unavailableAcquisition{
    PromotionAcquisitionKind(0x7fff2001),
    "test.plan.unavailable_objective",
    "loom.test.plan.unavailable_objective.v1",
    promotionInputs,
    PromotionAcquisitionInputSlotRef(0),
    evaluation::CaseSubjectRoleRef(0),
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    resolveNoObligations,
};

bool sourceGenerationStopsAfterRetainingOutputs = false;
bool sourceGenerationReturnsEmpty = false;
std::optional<std::uint64_t> sourceObservedOutputMaximum;

ArtifactRootReference makeReference(const ArtifactSchemaDescriptor &schema,
                                    std::uint8_t fill) {
  std::array<std::uint8_t, ArtifactIdentity::byteSize> bytes{};
  bytes.fill(fill);
  return ArtifactRootReference{schema.identity.str(), schema.version,
                               take(ArtifactIdentity::fromBytes(bytes))};
}

ArtifactRootReference publishReference(const ArtifactStore &store,
                                       const ArtifactSchemaDescriptor &schema,
                                       std::uint8_t byte) {
  const ArtifactIdentity identity = take(store.put(
      schema, CanonicalSemanticBytes(std::vector<std::uint8_t>{byte})));
  return ArtifactRootReference{schema.identity.str(), schema.version, identity};
}

GeneratePlanNodeDefinition makeNode(CandidateGeneratorDescriptorRef descriptor,
                                    std::vector<PlanInputBinding> inputs,
                                    const ComponentViewDigest &digest) {
  return GeneratePlanNodeDefinition{
      descriptor, std::move(inputs), {0x01}, digest};
}

PromotePlanNodeDefinition
makePromoteNode(PromotionAcquisitionDescriptorRef descriptor,
                PlanInputBinding input, const ComponentViewDigest &digest,
                CandidateSelectionPolicy selection) {
  return PromotePlanNodeDefinition{
      descriptor,
      {std::move(input)},
      {0x01},
      digest,
      QualityGatePolicyRef(0),
      std::move(selection),
      PromotePurpose::CandidateSelection,
  };
}

llvm::Expected<CandidateGeneratorProviderResult>
generateSource(llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
               const ResolvedCandidateGeneratorBinding &binding,
               const ArtifactStore &store, const BlobStore &,
               const CandidateGeneratorInvocationView &invocation) {
  if (inputBindings.size() != 1 ||
      inputBindings.front().artifacts.size() != 1 ||
      binding.descriptorRef() != sourceGenerator.reference())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "source provider received invalid inputs");
  if (sourceGenerationReturnsEmpty)
    return CandidateGeneratorProviderResult{
        CompletedCandidateGeneratorResult{
            {{CandidateGeneratorOutputSlotRef(0), {}}}, {}},
        {{CandidateGeneratorWorkUnitRef(0), 1, 1}}};
  const ArtifactRootReference first =
      publishReference(store, candidateSchema, 0x31);
  const ArtifactRootReference second =
      publishReference(store, candidateSchema, 0x22);
  sourceObservedOutputMaximum =
      invocation.maximumOutputArtifacts(CandidateGeneratorOutputSlotRef(0));
  const bool demandLimited =
      sourceObservedOutputMaximum && *sourceObservedOutputMaximum < 2;
  std::vector<ArtifactRootReference> candidates = {first, second, first};
  if (sourceObservedOutputMaximum) {
    llvm::sort(candidates, artifactRootReferenceLess);
    candidates.erase(std::unique(candidates.begin(), candidates.end()),
                     candidates.end());
    if (candidates.size() > *sourceObservedOutputMaximum)
      candidates.erase(candidates.begin() + static_cast<std::size_t>(
                                                *sourceObservedOutputMaximum),
                       candidates.end());
  }
  std::vector<CandidateGeneratorOutputBinding> outputBindings = {
      {CandidateGeneratorOutputSlotRef(0), candidates}};
  std::vector<ArtifactRootReference> lineageCandidates = candidates;
  llvm::sort(lineageCandidates, artifactRootReferenceLess);
  lineageCandidates.erase(
      std::unique(lineageCandidates.begin(), lineageCandidates.end()),
      lineageCandidates.end());
  std::vector<CandidateGeneratorLineageEdge> lineageEdges;
  lineageEdges.reserve(lineageCandidates.size());
  for (const ArtifactRootReference &candidate : lineageCandidates)
    lineageEdges.push_back(
        {CandidateGeneratorLineageEdgeKind::MechanicalDerivation,
         CandidateGeneratorOutputSlotRef(0),
         candidate,
         {},
         {}});
  if (sourceGenerationStopsAfterRetainingOutputs || demandLimited)
    return CandidateGeneratorProviderResult{
        IncompleteCandidateGeneratorResult{
            CandidateGeneratorIncompleteReason::SemanticLimitReached,
            std::move(outputBindings), std::move(lineageEdges)},
        {{CandidateGeneratorWorkUnitRef(0), 2, 2}}};
  return CandidateGeneratorProviderResult{
      CompletedCandidateGeneratorResult{std::move(outputBindings),
                                        std::move(lineageEdges)},
      {{CandidateGeneratorWorkUnitRef(0), 2, 2}}};
}

llvm::Expected<PromotionAcquisitionResolutionOutcome>
resolveObjectives(const ResolvedPromotionAcquisitionBinding &binding,
                  llvm::ArrayRef<PromotionAcquisitionInputBinding> inputs,
                  llvm::ArrayRef<PromotionEvidenceAcquisitionTask> tasks,
                  const ArtifactStore &, const BlobStore &) {
  if (binding.descriptorRef() != objectiveAcquisition.reference() ||
      inputs.size() != 1 || inputs.front().artifacts.size() != 2 ||
      !tasks.empty())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "objective provider received invalid input");
  return PromotionAcquisitionResolutionOutcome{
      CompletedPromotionAcquisitionResolution{}};
}

void registerOwners() {
  if (llvm::Error error = registerCandidateGeneratorDescriptor(sourceGenerator))
    fail(llvm::toString(std::move(error)));
  if (llvm::Error error =
          registerCandidateGeneratorDescriptor(transformGenerator))
    fail(llvm::toString(std::move(error)));
  if (llvm::Error error =
          registerCandidateGeneratorDescriptor(unavailableGenerator))
    fail(llvm::toString(std::move(error)));
  if (llvm::Error error =
          registerPromotionAcquisitionDescriptor(objectiveAcquisition))
    fail(llvm::toString(std::move(error)));
  if (llvm::Error error =
          registerPromotionAcquisitionDescriptor(unavailableAcquisition))
    fail(llvm::toString(std::move(error)));

  const CandidateGeneratorProvider sourceProvider{
      sourceGenerator.reference(),
      CandidateGeneratorInProcessProvider{generateSource}};
  if (llvm::Error error = registerCandidateGeneratorProvider(sourceProvider))
    fail(llvm::toString(std::move(error)));
  const PromotionAcquisitionProvider objectiveProvider{
      objectiveAcquisition.reference(), resolveObjectives};
  if (llvm::Error error =
          registerPromotionAcquisitionProvider(objectiveProvider))
    fail(llvm::toString(std::move(error)));
}

ResolvedDseConfigView resolveView(std::vector<DsePlanNodeDefinition> nodes,
                                  ResolvedObjectiveCatalogs objectiveCatalogs,
                                  std::vector<QualityGatePolicy> qualityGates) {
  ResolvedConfig config = defaultResolvedConfig();
  config.dse.objectiveCatalogs = std::move(objectiveCatalogs);
  config.dse.qualityGatePolicies = std::move(qualityGates);
  config.dse.planNodes = std::move(nodes);
  return take(projectResolvedDseConfigView(config));
}

void exerciseOrderedTypedUseDef() {
  registerOwners();
  const ComponentViewDigest digest = take(computeComponentViewDigest(
      configSchema, std::array<std::uint8_t, 1>{0x01}));
  const ArtifactRootReference source = makeReference(sourceSchema, 0x11);
  const ResolvedObjectiveCatalogs objectiveCatalogs{};
  const std::vector<QualityGatePolicy> qualityGates = {
      take(QualityGatePolicy::get({}))};

  std::vector<DsePlanNodeDefinition> nodes;
  nodes.push_back(makeNode(sourceGenerator.reference(),
                           {ExactPlanArtifacts{{source, source}}}, digest));
  nodes.push_back(makePromoteNode(objectiveAcquisition.reference(),
                                  PlanOutputRef{0, 0}, digest,
                                  AllPassingSelection{}));
  ResolvedDsePlan plan =
      take(ResolvedDsePlan::get(nodes, {}, objectiveCatalogs, qualityGates));
  const auto &generate = std::get<ResolvedGeneratePlanNode>(plan.nodes()[0]);
  const auto &promote = std::get<ResolvedPromotePlanNode>(plan.nodes()[1]);
  if (plan.nodes().size() != 2 || generate.inputBindings().size() != 1 ||
      std::get<ExactPlanArtifacts>(generate.inputBindings()[0])
              .artifacts.size() != 1 ||
      std::get<PlanOutputRef>(promote.inputBindings()[0]) !=
          PlanOutputRef{0, 0})
    fail("resolved mixed plan did not preserve canonical typed use-def");
  const PlanValueDescriptor *produced = plan.resolve(PlanOutputRef{1, 0});
  if (!produced || produced->role != PlanValueRole::CandidateSet ||
      produced->schema != candidateSchema ||
      produced->cardinality != PlanValueCardinality::FiniteSet)
    fail("resolved Promote output did not derive the candidate contract");
  const PlanValueDescriptor *evidence = plan.resolve(PlanOutputRef{1, 1});
  if (!evidence || evidence->role != PlanValueRole::EvidenceSet ||
      evidence->schema != evaluation::EvaluationEvidence::artifactSchema ||
      evidence->modelParameterContract || evidence->calibrationPartitionRole)
    fail("resolved Promote output did not derive the Evidence contract");

  llvm::SmallString<128> storePath;
  if (std::error_code error =
          llvm::sys::fs::createUniqueDirectory("loom-dse-plan", storePath))
    fail("cannot create plan test ArtifactStore: " + error.message());
  ArtifactStore store(storePath);
  llvm::SmallString<128> blobPath(storePath);
  llvm::sys::path::append(blobPath, "blobs");
  if (std::error_code error = llvm::sys::fs::create_directories(blobPath))
    fail("cannot create BlobStore directory: " + error.message());
  const BlobStore blobs(blobPath);
  const ArtifactRootReference executionSource =
      publishReference(store, sourceSchema, 0x11);
  std::vector<DsePlanNodeDefinition> executionNodes;
  executionNodes.push_back(makeNode(sourceGenerator.reference(),
                                    {ExactPlanArtifacts{{executionSource}}},
                                    digest));
  executionNodes.push_back(makePromoteNode(objectiveAcquisition.reference(),
                                           PlanOutputRef{0, 0}, digest,
                                           AllPassingSelection{}));
  ResolvedDseConfigView view =
      resolveView(std::move(executionNodes), objectiveCatalogs, qualityGates);
  DsePlanExecutionOutcome execution = take(executeDsePlan(view, store, blobs));
  const auto *completed = std::get_if<CompletedDsePlanExecution>(&execution);
  if (!completed)
    fail("available mixed plan did not complete");
  llvm::ArrayRef<ArtifactRootReference> generated =
      completed->resolve(PlanOutputRef{0, 0});
  llvm::ArrayRef<ArtifactRootReference> selected =
      completed->resolve(PlanOutputRef{1, 0});
  std::vector<ArtifactRootReference> expected = {
      publishReference(store, candidateSchema, 0x31),
      publishReference(store, candidateSchema, 0x22)};
  llvm::sort(expected, artifactRootReferenceLess);
  if (!llvm::equal(generated, expected) || !llvm::equal(selected, expected) ||
      !completed->resolve(PlanOutputRef{1, 1}).empty())
    fail("mixed execution did not canonicalize and select its candidates");
  if (completed->generateInvocations().size() != 1 ||
      !completed->generateInvocationWasDispatched(0))
    fail("completed plan lost its Generate invocation record");
  if (completed->generateWorkSummaries().size() != 1 ||
      completed->generateWorkSummaries().front().planNodeOrdinal != 0 ||
      completed->generateWorkSummaries().front().units !=
          std::vector<CandidateGeneratorWorkUnitSummary>{
              {CandidateGeneratorWorkUnitRef(0), 2, 2}})
    fail("completed plan lost its Generate work summary");
  const GenerateInvocationRecord &record =
      completed->generateInvocations().front();
  if (record.planNodeOrdinal != 0 || record.inputBindings.size() != 1 ||
      record.inputBindings.front().artifacts !=
          std::vector<ArtifactRootReference>{executionSource} ||
      record.generatorBinding.descriptorRef() != sourceGenerator.reference() ||
      record.outputBindings.size() != 1 ||
      !llvm::equal(record.outputBindings.front().artifacts, generated) ||
      record.lineageEdges.size() != 2)
    fail("Generate invocation record lost exact binding or output facts");
  for (const CandidateGeneratorLineageEdge &edge : record.lineageEdges)
    if (edge.kind != CandidateGeneratorLineageEdgeKind::MechanicalDerivation ||
        edge.outputSlot != CandidateGeneratorOutputSlotRef(0) ||
        !edge.parents.empty() || !edge.ownerPayload.empty())
      fail("Generate invocation record changed mechanical lineage");

  sourceGenerationStopsAfterRetainingOutputs = true;
  DsePlanExecutionOutcome retainedGeneration =
      take(executeDsePlan(view, store, blobs));
  sourceGenerationStopsAfterRetainingOutputs = false;
  const auto *retainedIncomplete =
      std::get_if<IncompleteDsePlanExecution>(&retainedGeneration);
  if (!retainedIncomplete ||
      !retainedIncomplete->incompleteGenerateInvocation() ||
      !retainedIncomplete->incompleteGenerateWorkSummary() ||
      retainedIncomplete->executionStopped() ||
      retainedIncomplete->incompleteGenerateWorkSummary()->units !=
          std::vector<CandidateGeneratorWorkUnitSummary>{
              {CandidateGeneratorWorkUnitRef(0), 2, 2}} ||
      retainedIncomplete->retainedOutputCount() != 1 ||
      !llvm::equal(
          retainedIncomplete->availableExecution().resolve(PlanOutputRef{1, 0}),
          expected) ||
      !retainedIncomplete->availableExecution()
           .resolve(PlanOutputRef{1, 1})
           .empty() ||
      retainedIncomplete->retainedOutput(0).data() !=
          retainedIncomplete->incompleteGenerateInvocation()
              ->outputBindings.front()
              .artifacts.data())
    fail("incomplete Generate output is copied outside its canonical binding");
  if (generated.data() != record.outputBindings.front().artifacts.data())
    fail("Generate plan output is copied outside its canonical output binding");

  sourceGenerationReturnsEmpty = true;
  DsePlanExecutionOutcome emptyGeneration =
      take(executeDsePlan(view, store, blobs));
  sourceGenerationReturnsEmpty = false;
  const auto *emptyCompleted =
      std::get_if<CompletedDsePlanExecution>(&emptyGeneration);
  if (!emptyCompleted ||
      !emptyCompleted->resolve(PlanOutputRef{0, 0}).empty() ||
      !emptyCompleted->resolve(PlanOutputRef{1, 0}).empty() ||
      !emptyCompleted->resolve(PlanOutputRef{1, 1}).empty())
    fail("empty CandidateSet did not complete as no feasible candidate");

  const std::vector<DsePlanNodeDefinition> unavailableNodes = {
      makeNode(sourceGenerator.reference(),
               {ExactPlanArtifacts{{executionSource}}}, digest),
      makeNode(unavailableGenerator.reference(), {PlanOutputRef{0, 0}}, digest),
  };
  ResolvedDseConfigView unavailableView =
      resolveView(unavailableNodes, objectiveCatalogs, qualityGates);
  DsePlanExecutionOutcome unavailable =
      take(executeDsePlan(unavailableView, store, blobs));
  const auto *incomplete =
      std::get_if<IncompleteDsePlanExecution>(&unavailable);
  const auto *reason = incomplete
                           ? std::get_if<CandidateGeneratorIncompleteReason>(
                                 &incomplete->reason())
                           : nullptr;
  if (!incomplete || incomplete->nodeOrdinal() != 1 || !reason ||
      *reason != CandidateGeneratorIncompleteReason::ProviderUnavailable ||
      !incomplete->executionStopped() ||
      incomplete->availableExecution().resolve(PlanOutputRef{0, 0}).size() !=
          2 ||
      incomplete->availableExecution().generateInvocations().size() != 2 ||
      !incomplete->availableExecution().generateInvocationWasDispatched(0) ||
      incomplete->availableExecution().generateInvocationWasDispatched(1) ||
      !incomplete->incompleteGenerateInvocation() ||
      !incomplete->incompleteGenerateWorkSummary() ||
      !incomplete->incompleteGenerateWorkSummary()->units.empty() ||
      incomplete->incompleteGenerateInvocation()->planNodeOrdinal != 1 ||
      incomplete->incompleteGenerateInvocation()
              ->generatorBinding.descriptorRef() !=
          unavailableGenerator.reference() ||
      incomplete->incompleteGenerateInvocation()->outputBindings.size() != 1 ||
      !incomplete->incompleteGenerateInvocation()
           ->outputBindings.front()
           .artifacts.empty() ||
      !incomplete->incompleteGenerateInvocation()->lineageEdges.empty())
    fail("missing Generate provider did not produce typed Incomplete");
  DsePlanGenerateInvocationRecords unavailableRecords =
      takeDsePlanGenerateInvocationRecords(std::move(unavailable));
  if (unavailableRecords.resolvedDseConfigViewDigest() !=
          unavailableView.digest() ||
      unavailableRecords.completed().size() != 1 ||
      unavailableRecords.completedWorkSummaries().size() != 1 ||
      unavailableRecords.completedWorkSummaries().front().units !=
          std::vector<CandidateGeneratorWorkUnitSummary>{
              {CandidateGeneratorWorkUnitRef(0), 2, 2}} ||
      unavailableRecords.incomplete().size() != 1 ||
      unavailableRecords.incompleteWorkSummaries().size() != 1 ||
      !unavailableRecords.incompleteWorkSummaries().front().units.empty() ||
      unavailableRecords.incomplete().front().planNodeOrdinal != 1)
    fail("outer controller projection lost incomplete Generate provenance");
  const DsePlanGenerateInvocationSummary unavailableSummary =
      take(validateAndSummarizeDsePlanGenerateInvocations(
          llvm::ArrayRef(&unavailableRecords, 1), store, blobs));
  if (unavailableSummary.planExecutions != 1 ||
      unavailableSummary.completedInvocations != 1 ||
      unavailableSummary.incompleteInvocations != 1 ||
      unavailableSummary.inputBindings != 2 ||
      unavailableSummary.inputArtifacts != 3 ||
      unavailableSummary.outputBindings != 2 ||
      unavailableSummary.outputArtifacts != 2 ||
      unavailableSummary.lineageEdges != 2 ||
      unavailableSummary.workUnitSummaries != 1 ||
      unavailableSummary.plannedWorkSlots != 2 ||
      unavailableSummary.consumedWorkSlots != 2)
    fail("Generate invocation consumer lost typed provenance facts");

  const std::vector<DsePlanNodeDefinition> unavailablePromotionNodes = {
      makeNode(sourceGenerator.reference(),
               {ExactPlanArtifacts{{executionSource}}}, digest),
      makePromoteNode(unavailableAcquisition.reference(), PlanOutputRef{0, 0},
                      digest, AllPassingSelection{}),
  };
  ResolvedDseConfigView unavailablePromotion =
      resolveView(unavailablePromotionNodes, objectiveCatalogs, qualityGates);
  DsePlanExecutionOutcome unavailablePromotionOutcome =
      take(executeDsePlan(unavailablePromotion, store, blobs));
  const auto *promotionIncomplete =
      std::get_if<IncompleteDsePlanExecution>(&unavailablePromotionOutcome);
  const auto *promotionReason =
      promotionIncomplete ? std::get_if<PromotionAcquisitionIncompleteReason>(
                                &promotionIncomplete->reason())
                          : nullptr;
  if (!promotionIncomplete || promotionIncomplete->nodeOrdinal() != 1 ||
      !promotionReason ||
      *promotionReason !=
          PromotionAcquisitionIncompleteReason::ProviderUnavailable ||
      promotionIncomplete->availableExecution().generateInvocations().size() !=
          1 ||
      promotionIncomplete->availableExecution()
              .generateInvocations()
              .front()
              .planNodeOrdinal != 0 ||
      promotionIncomplete->availableExecution()
              .generateInvocations()
              .front()
              .outputBindings.size() != 1 ||
      promotionIncomplete->availableExecution()
              .generateInvocations()
              .front()
              .lineageEdges.size() != 2)
    fail("missing Promote provider did not produce typed Incomplete");

  const std::vector<DsePlanNodeDefinition> joinedNodes = {
      makeNode(sourceGenerator.reference(),
               {ExactPlanArtifacts{{executionSource}}}, digest),
      makeNode(sourceGenerator.reference(),
               {ExactPlanArtifacts{{executionSource}}}, digest),
      makeNode(unavailableGenerator.reference(),
               {BoundedPlanOutputJoin{
                   {PlanOutputRef{0, 0}, PlanOutputRef{1, 0}}, 1, 2}},
               digest),
  };
  const std::vector<std::uint8_t> encodedJoin =
      canonicalDsePlanNodeBytes(joinedNodes.back());
  DsePlanNodeDefinition adoptedJoin = take(adoptDsePlanNode(encodedJoin));
  const auto &adoptedJoinBinding = std::get<BoundedPlanOutputJoin>(
      std::get<GeneratePlanNodeDefinition>(adoptedJoin).inputBindings[0]);
  if (adoptedJoinBinding.outputs !=
          std::vector<PlanOutputRef>{{0, 0}, {1, 0}} ||
      adoptedJoinBinding.maximumArtifacts != 1 ||
      adoptedJoinBinding.maximumProducerArtifacts != 2)
    fail("bounded output join codec changed its sources or bound");
  ResolvedDseConfigView joinedView =
      resolveView(joinedNodes, objectiveCatalogs, qualityGates);
  DsePlanExecutionOutcome joined =
      take(executeDsePlan(joinedView, store, blobs));
  const auto *joinedIncomplete =
      std::get_if<IncompleteDsePlanExecution>(&joined);
  const GenerateInvocationRecord *joinedInvocation =
      joinedIncomplete ? joinedIncomplete->incompleteGenerateInvocation()
                       : nullptr;
  if (!joinedIncomplete || joinedIncomplete->nodeOrdinal() != 2 ||
      !joinedInvocation || joinedInvocation->inputBindings.size() != 1 ||
      joinedInvocation->inputBindings.front().artifacts !=
          std::vector<ArtifactRootReference>{generated.front()} ||
      sourceObservedOutputMaximum != std::optional<std::uint64_t>(2))
    fail("bounded output join did not canonicalize, deduplicate, and truncate");

  if (llvm::Error error =
          registerCandidateGeneratorDescriptor(requiredConsumer))
    fail(llvm::toString(std::move(error)));
  std::vector<DsePlanNodeDefinition> requiredJoin = {
      makeNode(sourceGenerator.reference(),
               {ExactPlanArtifacts{{executionSource}}}, digest),
      makeNode(requiredConsumer.reference(),
               {BoundedPlanOutputJoin{
                   {PlanOutputRef{0, 0}}, 1, 2, {generated.front()}}},
               digest)};
  auto requiredView =
      resolveView(requiredJoin, objectiveCatalogs, qualityGates);
  auto requiredExecution = take(executeDsePlan(requiredView, store, blobs));
  const auto *requiredIncomplete =
      std::get_if<IncompleteDsePlanExecution>(&requiredExecution);
  const auto *requiredInvocation =
      requiredIncomplete ? requiredIncomplete->incompleteGenerateInvocation()
                         : nullptr;
  if (!requiredInvocation || requiredIncomplete->nodeOrdinal() != 1 ||
      requiredInvocation->inputBindings.front().artifacts.size() != 1)
    fail("nonempty bounded union did not reach its required consumer");
  std::get<BoundedPlanOutputJoin>(
      std::get<GeneratePlanNodeDefinition>(requiredJoin.back())
          .inputBindings[0])
      .exactArtifacts.clear();
  auto unprovenNonempty =
      ResolvedDsePlan::get(requiredJoin, {}, objectiveCatalogs, qualityGates);
  if (unprovenNonempty)
    fail("potentially empty union satisfied a required consumer");
  requireErrorContains(unprovenNonempty.takeError(), "cardinality");

  std::vector<DsePlanNodeDefinition> duplicateJoin = {
      makeNode(sourceGenerator.reference(),
               {ExactPlanArtifacts{{executionSource}}}, digest),
      makeNode(unavailableGenerator.reference(),
               {BoundedPlanOutputJoin{
                   {PlanOutputRef{0, 0}, PlanOutputRef{0, 0}}, 1}},
               digest),
  };
  auto rejectedDuplicateJoin =
      ResolvedDsePlan::get(duplicateJoin, {}, objectiveCatalogs, qualityGates);
  if (rejectedDuplicateJoin)
    fail("plan accepted duplicate bounded output join sources");
  requireErrorContains(rejectedDuplicateJoin.takeError(),
                       "canonical and unique");

  std::vector<DsePlanNodeDefinition> zeroBoundJoin = {
      makeNode(sourceGenerator.reference(),
               {ExactPlanArtifacts{{executionSource}}}, digest),
      makeNode(unavailableGenerator.reference(),
               {BoundedPlanOutputJoin{{PlanOutputRef{0, 0}}, 0}}, digest),
  };
  auto rejectedZeroBound =
      ResolvedDsePlan::get(zeroBoundJoin, {}, objectiveCatalogs, qualityGates);
  if (rejectedZeroBound)
    fail("plan accepted a zero-bound output join");
  requireErrorContains(rejectedZeroBound.takeError(), "positive artifact");

  std::vector<DsePlanNodeDefinition> invertedBoundJoin = {
      makeNode(sourceGenerator.reference(),
               {ExactPlanArtifacts{{executionSource}}}, digest),
      makeNode(unavailableGenerator.reference(),
               {BoundedPlanOutputJoin{{PlanOutputRef{0, 0}}, 2, 1}}, digest),
  };
  auto rejectedInvertedBound = ResolvedDsePlan::get(
      invertedBoundJoin, {}, objectiveCatalogs, qualityGates);
  if (rejectedInvertedBound)
    fail("plan accepted a producer bound below its retained beam");
  requireErrorContains(rejectedInvertedBound.takeError(), "producer bound");
  llvm::sys::fs::remove_directories(storePath);

  std::vector<DsePlanNodeDefinition> forward;
  forward.push_back(
      makeNode(transformGenerator.reference(), {PlanOutputRef{1, 0}}, digest));
  auto rejectedForward =
      ResolvedDsePlan::get(forward, {}, objectiveCatalogs, qualityGates);
  if (rejectedForward)
    fail("plan accepted a forward use-def edge");
  requireErrorContains(rejectedForward.takeError(), "earlier node");

  std::vector<DsePlanNodeDefinition> foreign;
  foreign.push_back(makeNode(
      sourceGenerator.reference(),
      {ExactPlanArtifacts{{makeReference(candidateSchema, 0x22)}}}, digest));
  auto rejectedForeign =
      ResolvedDsePlan::get(foreign, {}, objectiveCatalogs, qualityGates);
  if (rejectedForeign)
    fail("plan accepted a foreign static artifact schema");
  requireErrorContains(rejectedForeign.takeError(), "artifact schema");
}

// Content-order invariance: children differ only in a salt byte that changes
// every artifact identity but no typed decision. The generator declares ranks
// opposite to its decision bytes. The bounded join and the consumer's
// allocation order must follow the declared rank, never the payload bytes or
// the identity order the salt happens to produce.
constexpr std::array<std::uint8_t, 4> decisionPayloadSchema = {0x44, 0x45,
                                                               0x43, 0x31};
constexpr std::array<std::uint8_t, 2> decisionPayloads = {0x01, 0x02};
std::uint8_t decisionSalt = 0;
std::vector<ArtifactRootReference> observedAllocationOrder;

llvm::Error validateDecisionPayload(llvm::ArrayRef<std::uint8_t> payload,
                                    const ArtifactRootReference &,
                                    llvm::ArrayRef<ArtifactRootReference>,
                                    const ArtifactStore &) {
  if (payload.size() != 1)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "decision payload is not one byte");
  return llvm::Error::success();
}

const CandidateGeneratorOwnerLineagePayloadContract decisionLineage{
    decisionPayloadSchema, validateDecisionPayload,
    CandidateLineageContentOrder::GeneratorRanked};

const CandidateGeneratorDescriptor decisionGenerator{
    CandidateGeneratorKind(0x7fff1004),
    "test.plan.decision",
    "loom.test.plan.decision.v1",
    sourceInputs,
    outputs,
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    CandidateGeneratorDeterminism::Deterministic,
    sourceWorkUnits,
    &decisionLineage,
    ProviderForm::InProcess};

const CandidateGeneratorDescriptor allocationObserver{
    CandidateGeneratorKind(0x7fff1005),
    "test.plan.allocation_observer",
    "loom.test.plan.allocation_observer.v1",
    candidateInputs,
    outputs,
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    CandidateGeneratorDeterminism::Deterministic,
    sourceWorkUnits,
    {},
    ProviderForm::InProcess};

// A generator that closes one input mechanically, refines it by one decision,
// and returns another input unchanged.
const CandidateGeneratorDescriptor closureGenerator{
    CandidateGeneratorKind(0x7fff1006),
    "test.plan.closure",
    "loom.test.plan.closure.v1",
    candidateInputs,
    outputs,
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    CandidateGeneratorDeterminism::Deterministic,
    sourceWorkUnits,
    &decisionLineage,
    ProviderForm::InProcess};

// One Mapping-style module producer: no declared content order.
const CandidateGeneratorDescriptor moduleGenerator{
    CandidateGeneratorKind(0x7fff1007),
    "test.plan.module",
    "loom.test.plan.module.v1",
    sourceInputs,
    outputs,
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    CandidateGeneratorDeterminism::Deterministic,
    sourceWorkUnits,
    {},
    ProviderForm::InProcess};

// An unranked node that republishes its inputs unchanged.
const CandidateGeneratorDescriptor forwardGenerator{
    CandidateGeneratorKind(0x7fff1008),
    "test.plan.forward",
    "loom.test.plan.forward.v1",
    candidateInputs,
    outputs,
    ResolvedDseConfigViewContract{configSchema, validateConfig},
    CandidateGeneratorDeterminism::Deterministic,
    sourceWorkUnits,
    {},
    ProviderForm::InProcess};

ArtifactRootReference decisionChild(const ArtifactStore &store,
                                    std::uint8_t payload) {
  const ArtifactIdentity identity = take(store.put(
      candidateSchema, CanonicalSemanticBytes(
                           std::vector<std::uint8_t>{decisionSalt, payload})));
  return ArtifactRootReference{candidateSchema.identity.str(),
                               candidateSchema.version, identity};
}

llvm::Expected<CandidateGeneratorProviderResult>
generateDecisions(llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
                  const ResolvedCandidateGeneratorBinding &,
                  const ArtifactStore &store, const BlobStore &,
                  const CandidateGeneratorInvocationView &) {
  const ArtifactRootReference &parent = inputBindings.front().artifacts.front();
  std::vector<ArtifactRootReference> children;
  std::vector<CandidateGeneratorLineageEdge> lineageEdges;
  for (std::size_t index = 0; index < decisionPayloads.size(); ++index) {
    const std::uint8_t payload = decisionPayloads[index];
    children.push_back(decisionChild(store, payload));
    lineageEdges.push_back(
        {CandidateGeneratorLineageEdgeKind::CandidateDecision,
         CandidateGeneratorOutputSlotRef(0),
         children.back(),
         {parent},
         {payload},
         decisionPayloads.size() - 1 - index});
  }
  llvm::sort(children, artifactRootReferenceLess);
  return CandidateGeneratorProviderResult{
      CompletedCandidateGeneratorResult{
          {{CandidateGeneratorOutputSlotRef(0), std::move(children)}},
          std::move(lineageEdges)},
      {{CandidateGeneratorWorkUnitRef(0), 2, 2}}};
}

llvm::Expected<CandidateGeneratorProviderResult>
observeAllocationOrder(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
    const ResolvedCandidateGeneratorBinding &, const ArtifactStore &,
    const BlobStore &, const CandidateGeneratorInvocationView &invocation) {
  observedAllocationOrder =
      invocation
          .allocationOrder(inputBindings, CandidateGeneratorInputSlotRef(0))
          .vec();
  return CandidateGeneratorProviderResult{
      CompletedCandidateGeneratorResult{
          {{CandidateGeneratorOutputSlotRef(0), {}}}, {}},
      {{CandidateGeneratorWorkUnitRef(0), 1, 1}}};
}

ArtifactRootReference saltedCandidate(const ArtifactStore &store,
                                      std::uint8_t tag, std::uint8_t marker) {
  const ArtifactIdentity identity = take(store.put(
      candidateSchema, CanonicalSemanticBytes(std::vector<std::uint8_t>{
                           tag, decisionSalt, marker})));
  return ArtifactRootReference{candidateSchema.identity.str(),
                               candidateSchema.version, identity};
}

constexpr std::uint8_t closureDecisionTag = 0xc1;
constexpr std::uint8_t closureMechanicalTag = 0xc2;
constexpr std::uint8_t moduleTag = 0xd1;

llvm::Expected<CandidateGeneratorProviderResult>
generateClosures(llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
                 const ResolvedCandidateGeneratorBinding &,
                 const ArtifactStore &store, const BlobStore &,
                 const CandidateGeneratorInvocationView &invocation) {
  // Allocation order: the unchanged parent first, the closed parent second.
  const llvm::ArrayRef<ArtifactRootReference> parents =
      invocation.allocationOrder(inputBindings,
                                 CandidateGeneratorInputSlotRef(0));
  const ArtifactRootReference &unchanged = parents.front();
  const ArtifactRootReference &closed = parents.back();
  const ArtifactRootReference refined =
      saltedCandidate(store, closureDecisionTag, 0);
  const ArtifactRootReference mechanical =
      saltedCandidate(store, closureMechanicalTag, 0);
  std::vector<ArtifactRootReference> children = {unchanged, refined,
                                                 mechanical};
  llvm::sort(children, artifactRootReferenceLess);
  return CandidateGeneratorProviderResult{
      CompletedCandidateGeneratorResult{
          {{CandidateGeneratorOutputSlotRef(0), std::move(children)}},
          {{CandidateGeneratorLineageEdgeKind::CandidateDecision,
            CandidateGeneratorOutputSlotRef(0),
            refined,
            {closed},
            {0x05},
            0},
           {CandidateGeneratorLineageEdgeKind::MechanicalDerivation,
            CandidateGeneratorOutputSlotRef(0),
            mechanical,
            {closed},
            {},
            1}}},
      {{CandidateGeneratorWorkUnitRef(0), 2, 2}}};
}

ArtifactRootReference moduleChild(const ArtifactStore &store,
                                  const ArtifactRootReference &module,
                                  std::uint8_t mapping) {
  std::vector<std::uint8_t> bytes = {moduleTag, decisionSalt, mapping};
  bytes.insert(bytes.end(), module.artifact.bytes().begin(),
               module.artifact.bytes().end());
  const ArtifactIdentity identity = take(
      store.put(candidateSchema, CanonicalSemanticBytes(std::move(bytes))));
  return ArtifactRootReference{candidateSchema.identity.str(),
                               candidateSchema.version, identity};
}

llvm::Expected<CandidateGeneratorProviderResult>
generateModule(llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
               const ResolvedCandidateGeneratorBinding &,
               const ArtifactStore &store, const BlobStore &,
               const CandidateGeneratorInvocationView &) {
  const ArtifactRootReference &module = inputBindings.front().artifacts.front();
  std::vector<ArtifactRootReference> children;
  std::vector<CandidateGeneratorLineageEdge> lineageEdges;
  for (std::uint8_t mapping = 0; mapping != 2; ++mapping) {
    children.push_back(moduleChild(store, module, mapping));
    lineageEdges.push_back(
        {CandidateGeneratorLineageEdgeKind::MechanicalDerivation,
         CandidateGeneratorOutputSlotRef(0),
         children.back(),
         {},
         {},
         mapping});
  }
  llvm::sort(children, artifactRootReferenceLess);
  return CandidateGeneratorProviderResult{
      CompletedCandidateGeneratorResult{
          {{CandidateGeneratorOutputSlotRef(0), std::move(children)}},
          std::move(lineageEdges)},
      {{CandidateGeneratorWorkUnitRef(0), 2, 2}}};
}

llvm::Expected<CandidateGeneratorProviderResult>
forwardCandidates(llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings,
                  const ResolvedCandidateGeneratorBinding &,
                  const ArtifactStore &, const BlobStore &,
                  const CandidateGeneratorInvocationView &) {
  return CandidateGeneratorProviderResult{
      CompletedCandidateGeneratorResult{{{CandidateGeneratorOutputSlotRef(0),
                                          inputBindings.front().artifacts}},
                                        {}},
      {{CandidateGeneratorWorkUnitRef(0), 1, 1}}};
}

/// Runs every Generate batch inline, so a plan executes through the batching
/// path with the same providers as direct execution.
class InlineBatchExecutor final : public detail::DsePlanWorkExecutor {
public:
  bool shouldStopBeforeDispatch() const override { return false; }

  llvm::Expected<CandidateGeneratorProviderResult>
  executeGenerate(std::uint64_t,
                  llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
                  llvm::ArrayRef<CandidateGeneratorOutputDemand> demands,
                  llvm::ArrayRef<CandidateGeneratorInputBinding> order,
                  const ResolvedCandidateGeneratorBinding &binding,
                  const ArtifactStore &store, const BlobStore &blobs) override {
    return invokeCandidateGenerator(
        inputs, binding, store, blobs,
        CandidateGeneratorInvocationView({}, demands, {}, order));
  }

  llvm::Expected<std::vector<CandidateGeneratorProviderResult>>
  executeGenerateBatch(llvm::ArrayRef<detail::DseGenerateExecutionTask> tasks,
                       const ArtifactStore &store,
                       const BlobStore &blobs) override {
    std::vector<CandidateGeneratorProviderResult> results;
    for (const detail::DseGenerateExecutionTask &task : tasks) {
      auto result =
          executeGenerate(task.planNodeOrdinal, task.inputs, task.outputDemands,
                          task.allocationOrder, task.binding, store, blobs);
      if (!result)
        return result.takeError();
      results.push_back(std::move(*result));
    }
    return results;
  }

  llvm::Error
  beginPromotion(std::uint64_t, llvm::ArrayRef<ArtifactRootReference>,
                 llvm::ArrayRef<EvidenceObligationTemplateRef>) override {
    return llvm::createStringError("inline batch executor has no Promote");
  }

  llvm::Expected<std::vector<PromotionEvidenceExecutionResult>>
  execute(llvm::ArrayRef<PromotionEvidenceExecutionTask>, const ArtifactStore &,
          const BlobStore &) override {
    return llvm::createStringError("inline batch executor has no Promote");
  }
};

void exerciseContentOrderInvariance() {
  for (const CandidateGeneratorDescriptor *descriptor :
       {&decisionGenerator, &allocationObserver, &closureGenerator,
        &moduleGenerator, &forwardGenerator})
    if (llvm::Error error = registerCandidateGeneratorDescriptor(*descriptor))
      fail(llvm::toString(std::move(error)));
  for (const auto &[descriptor, generate] :
       {std::pair{&closureGenerator, &generateClosures},
        std::pair{&moduleGenerator, &generateModule},
        std::pair{&forwardGenerator, &forwardCandidates}})
    if (llvm::Error error = registerCandidateGeneratorProvider(
            {descriptor->reference(),
             CandidateGeneratorInProcessProvider{generate}}))
      fail(llvm::toString(std::move(error)));
  if (llvm::Error error = registerCandidateGeneratorProvider(
          {decisionGenerator.reference(),
           CandidateGeneratorInProcessProvider{generateDecisions}}))
    fail(llvm::toString(std::move(error)));
  if (llvm::Error error = registerCandidateGeneratorProvider(
          {allocationObserver.reference(),
           CandidateGeneratorInProcessProvider{observeAllocationOrder}}))
    fail(llvm::toString(std::move(error)));

  const ComponentViewDigest digest = take(computeComponentViewDigest(
      configSchema, std::array<std::uint8_t, 1>{0x01}));
  const ResolvedObjectiveCatalogs objectiveCatalogs{};
  const std::vector<QualityGatePolicy> qualityGates = {
      take(QualityGatePolicy::get({}))};
  llvm::SmallString<128> storePath;
  if (std::error_code error = llvm::sys::fs::createUniqueDirectory(
          "loom-dse-content-order", storePath))
    fail("cannot create content-order ArtifactStore: " + error.message());
  ArtifactStore store(storePath);
  llvm::SmallString<128> blobPath(storePath);
  llvm::sys::path::append(blobPath, "blobs");
  if (std::error_code error = llvm::sys::fs::create_directories(blobPath))
    fail("cannot create BlobStore directory: " + error.message());
  const BlobStore blobs(blobPath);
  const ArtifactRootReference source =
      publishReference(store, sourceSchema, 0x11);

  const std::vector<DsePlanNodeDefinition> joinedNodes = {
      makeNode(decisionGenerator.reference(), {ExactPlanArtifacts{{source}}},
               digest),
      makeNode(allocationObserver.reference(),
               {BoundedPlanOutputJoin{{PlanOutputRef{0, 0}}, 1, 2}}, digest)};
  const std::vector<DsePlanNodeDefinition> directNodes = {
      makeNode(decisionGenerator.reference(), {ExactPlanArtifacts{{source}}},
               digest),
      makeNode(allocationObserver.reference(), {PlanOutputRef{0, 0}},
               digest)};
  const ResolvedDseConfigView joinedView =
      resolveView(joinedNodes, objectiveCatalogs, qualityGates);
  const ResolvedDseConfigView directView =
      resolveView(directNodes, objectiveCatalogs, qualityGates);

  bool identityOrderDisagreed = false;
  for (unsigned salt = 0; salt < 8; ++salt) {
    decisionSalt = static_cast<std::uint8_t>(salt);
    const ArtifactRootReference first =
        decisionChild(store, decisionPayloads.back());
    const ArtifactRootReference second =
        decisionChild(store, decisionPayloads.front());
    identityOrderDisagreed |= artifactRootReferenceLess(second, first);

    DsePlanExecutionOutcome joined =
        take(executeDsePlan(joinedView, store, blobs));
    if (!std::holds_alternative<CompletedDsePlanExecution>(joined) ||
        observedAllocationOrder != std::vector<ArtifactRootReference>{first})
      fail("bounded join kept a candidate by identity or bytes, not rank");

    DsePlanExecutionOutcome direct =
        take(executeDsePlan(directView, store, blobs));
    const auto *completed = std::get_if<CompletedDsePlanExecution>(&direct);
    if (!completed ||
        observedAllocationOrder !=
            std::vector<ArtifactRootReference>{first, second} ||
        completed->contentOrder(PlanOutputRef{0, 0}, {second, first}) !=
            observedAllocationOrder)
      fail("allocation order followed identity or bytes, not rank");
  }
  if (!identityOrderDisagreed)
    fail("no salt reversed the identity order of the decision children");

  // A mechanical closure descends from the one parent it closes. In a grant
  // holding an unchanged candidate, a decision child, and a mechanical
  // closure of the same parent, the closure orders after the decision child
  // and does not inherit the unchanged candidate's earlier lineage.
  const std::vector<DsePlanNodeDefinition> closureNodes = {
      makeNode(decisionGenerator.reference(), {ExactPlanArtifacts{{source}}},
               digest),
      makeNode(closureGenerator.reference(), {PlanOutputRef{0, 0}}, digest),
      makeNode(allocationObserver.reference(),
               {BoundedPlanOutputJoin{{PlanOutputRef{1, 0}}, 2, 3}}, digest)};
  const ResolvedDseConfigView closureView =
      resolveView(closureNodes, objectiveCatalogs, qualityGates);
  for (unsigned salt = 0; salt < 8; ++salt) {
    decisionSalt = static_cast<std::uint8_t>(salt);
    const ArtifactRootReference unchanged =
        decisionChild(store, decisionPayloads.back());
    const ArtifactRootReference refined =
        saltedCandidate(store, closureDecisionTag, 0);
    const ArtifactRootReference mechanical =
        saltedCandidate(store, closureMechanicalTag, 0);
    DsePlanExecutionOutcome closures =
        take(executeDsePlan(closureView, store, blobs));
    const auto *completed = std::get_if<CompletedDsePlanExecution>(&closures);
    if (!completed ||
        completed->contentOrder(PlanOutputRef{1, 0},
                                {mechanical, refined, unchanged}) !=
            std::vector<ArtifactRootReference>{unchanged, refined,
                                               mechanical} ||
        observedAllocationOrder !=
            std::vector<ArtifactRootReference>{unchanged, refined})
      fail("mechanical closure inherited lineage from an unrelated input");
  }

  // An unranked node that forwards candidates unchanged keeps their lineage,
  // so a width-one join after it still keeps the rank-first candidate.
  const ResolvedDseConfigView forwardView = resolveView(
      {makeNode(decisionGenerator.reference(), {ExactPlanArtifacts{{source}}},
                digest),
       makeNode(forwardGenerator.reference(), {PlanOutputRef{0, 0}}, digest),
       makeNode(allocationObserver.reference(),
                {BoundedPlanOutputJoin{{PlanOutputRef{1, 0}}, 1, 2}}, digest)},
      objectiveCatalogs, qualityGates);
  for (unsigned salt = 0; salt < 8; ++salt) {
    decisionSalt = static_cast<std::uint8_t>(salt);
    const ArtifactRootReference first =
        decisionChild(store, decisionPayloads.back());
    DsePlanExecutionOutcome forwarded =
        take(executeDsePlan(forwardView, store, blobs));
    if (!std::holds_alternative<CompletedDsePlanExecution>(forwarded) ||
        observedAllocationOrder != std::vector<ArtifactRootReference>{first})
      fail("an unranked forwarder dropped its inputs' lineage");
  }

  // A candidate's lineage belongs to the binding that delivers it. An exact
  // input that an earlier ranked node also publishes keeps the empty lineage,
  // so direct execution and batched execution, which records that producer
  // only after binding the exact input, keep the same survivors.
  bool exactInputDisagreed = false;
  for (unsigned salt = 0; salt < 8; ++salt) {
    decisionSalt = static_cast<std::uint8_t>(salt);
    const ArtifactRootReference first =
        decisionChild(store, decisionPayloads.back());
    const ArtifactRootReference second =
        decisionChild(store, decisionPayloads.front());
    exactInputDisagreed |= artifactRootReferenceLess(second, first);
    std::vector<ArtifactRootReference> identityOrder = {first, second};
    llvm::sort(identityOrder, artifactRootReferenceLess);
    for (const CandidateGeneratorDescriptor *consumer :
         {&allocationObserver, &closureGenerator}) {
      const ResolvedDseConfigView exactView =
          resolveView({makeNode(decisionGenerator.reference(),
                                {ExactPlanArtifacts{{source}}}, digest),
                       makeNode(consumer->reference(),
                                {ExactPlanArtifacts{identityOrder}}, digest)},
                      objectiveCatalogs, qualityGates);
      DsePlanExecutionOutcome direct =
          take(executeDsePlan(exactView, store, blobs));
      const std::vector<ArtifactRootReference> directOrder =
          observedAllocationOrder;
      InlineBatchExecutor executor;
      DsePlanExecutionOutcome batched =
          take(detail::executeDsePlanWithWorkExecutor(exactView, store, blobs,
                                                      &executor));
      const auto *directCompleted =
          std::get_if<CompletedDsePlanExecution>(&direct);
      const auto *batchedCompleted =
          std::get_if<CompletedDsePlanExecution>(&batched);
      if (!directCompleted || !batchedCompleted ||
          directCompleted->resolve(PlanOutputRef{1, 0}) !=
              batchedCompleted->resolve(PlanOutputRef{1, 0}))
        fail("batched execution kept different survivors than direct");
      if (consumer == &allocationObserver &&
          (directOrder != observedAllocationOrder ||
           directOrder != identityOrder))
        fail("an exact input took a producer's lineage");
    }
  }
  if (!exactInputDisagreed)
    fail("no salt reversed the identity order of the exact inputs");

  // Generators without a declared content order keep identity order. Two
  // module producers overfilling one join keep the identity-order prefix of
  // their union, never every candidate of the earlier producer.
  const ArtifactRootReference firstModule =
      publishReference(store, sourceSchema, 0x20);
  const ArtifactRootReference secondModule =
      publishReference(store, sourceSchema, 0x40);
  const std::vector<DsePlanNodeDefinition> moduleNodes = {
      makeNode(moduleGenerator.reference(), {ExactPlanArtifacts{{firstModule}}},
               digest),
      makeNode(moduleGenerator.reference(),
               {ExactPlanArtifacts{{secondModule}}}, digest),
      makeNode(allocationObserver.reference(),
               {BoundedPlanOutputJoin{
                   {PlanOutputRef{0, 0}, PlanOutputRef{1, 0}}, 2}},
               digest)};
  const ResolvedDseConfigView moduleView =
      resolveView(moduleNodes, objectiveCatalogs, qualityGates);
  bool joinCrossedProducers = false;
  for (unsigned salt = 0; salt < 16; ++salt) {
    decisionSalt = static_cast<std::uint8_t>(salt);
    std::vector<ArtifactRootReference> firstChildren, moduleUnion;
    for (const ArtifactRootReference &module : {firstModule, secondModule})
      for (std::uint8_t mapping = 0; mapping != 2; ++mapping) {
        moduleUnion.push_back(moduleChild(store, module, mapping));
        if (module == firstModule)
          firstChildren.push_back(moduleUnion.back());
      }
    llvm::sort(moduleUnion, artifactRootReferenceLess);
    llvm::sort(firstChildren, artifactRootReferenceLess);
    const std::vector<ArtifactRootReference> identityPrefix(
        moduleUnion.begin(), moduleUnion.begin() + 2);
    DsePlanExecutionOutcome modules =
        take(executeDsePlan(moduleView, store, blobs));
    if (!std::holds_alternative<CompletedDsePlanExecution>(modules) ||
        observedAllocationOrder != identityPrefix)
      fail("an unordered module join left artifact identity order");
    joinCrossedProducers |= identityPrefix != firstChildren;
  }
  if (!joinCrossedProducers)
    fail("no salt made the module join keep a later producer's candidate");
  llvm::sys::fs::remove_directories(storePath);
}

} // namespace

int main() {
  exerciseOrderedTypedUseDef();
  exerciseContentOrderInvariance();
  return 0;
}
