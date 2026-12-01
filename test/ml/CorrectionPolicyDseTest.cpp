// The staged registry 3.5 Spatial generators (kinds 0 and 7) with a learned
// correction policy bundle: the generator-boundary import and its handoff,
// trace outputs, resolved plan identity, the plan executor, and cold
// recovery.

#include "Common/ArtifactStore.h"
#include "Common/BlobStore.h"
#include "Config/ResolvedConfig.h"
#include "DSE/CandidateGeneratorRecovery.h"
#include "DSE/InvocationManifest.h"
#include "DSE/MappingCandidateGenerator.h"
#include "DSE/PlanExecutor.h"
#include "DSE/ResolvedConfigView.h"
#include "DSE/RootCompleteSpatialPnrCandidateGenerator.h"
#include "Evaluation/ModelParameterBundle.h"
#include "PnR/PnrConfig.h"
#include "PnR/SpatialCorrectionTrace.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace loom;
using namespace loom::dse;

[[noreturn]] void fail(const llvm::Twine &message) {
  llvm::errs() << "correction policy DSE test failure: " << message << '\n';
  std::exit(1);
}

void require(bool condition, const llvm::Twine &message) {
  if (!condition)
    fail(message);
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    fail(llvm::toString(value.takeError()));
  return std::move(*value);
}

void requireSuccess(llvm::Error error) {
  if (error)
    fail(llvm::toString(std::move(error)));
}

template <typename T>
void requireFailure(llvm::Expected<T> value, llvm::StringRef needle,
                    const llvm::Twine &context) {
  require(!value, context + " was accepted");
  const std::string message = llvm::toString(value.takeError());
  require(llvm::StringRef(message).contains(needle),
          context + " lost its diagnostic: " + message);
}

std::vector<std::uint8_t> hexBytes(llvm::StringRef hex) {
  std::string bytes;
  require(llvm::tryGetFromHex(hex, bytes), "fixture field is not hex");
  return std::vector<std::uint8_t>(bytes.begin(), bytes.end());
}

const llvm::json::Object &member(const llvm::json::Object &object,
                                 llvm::StringRef key) {
  const llvm::json::Object *value = object.getObject(key);
  require(value != nullptr, "fixture lacks '" + key + "'");
  return *value;
}

llvm::StringRef text(const llvm::json::Object &object, llvm::StringRef key) {
  std::optional<llvm::StringRef> value = object.getString(key);
  require(value.has_value(), "fixture lacks string '" + key + "'");
  return *value;
}

ArtifactRootReference reference(const llvm::json::Object &row) {
  const llvm::json::Array *version = row.getArray("schema_version");
  require(version && version->size() == 2, "fixture reference lacks version");
  return {text(row, "schema_identity").str(),
          {static_cast<std::uint32_t>(*(*version)[0].getAsInteger()),
           static_cast<std::uint32_t>(*(*version)[1].getAsInteger())},
          take(ArtifactIdentity::fromBytes(hexBytes(text(row, "artifact"))))};
}

ArtifactRootReference bundleReference(llvm::StringRef identity) {
  return {evaluation::modelParameterBundleSchema.identity.str(),
          evaluation::modelParameterBundleSchema.version,
          take(ArtifactIdentity::fromBytes(hexBytes(identity)))};
}

pnr::ResolvedPnrConfigView config(const llvm::json::Object &row) {
  return take(pnr::adoptResolvedSpatialPnrConfigView(
      hexBytes(text(row, "descriptor")), hexBytes(text(row, "bytes")),
      take(ComponentViewDigest::fromBytes(hexBytes(text(row, "digest"))))));
}

pnr::ResolvedPnrConfigView firstVerified(const pnr::ResolvedPnrConfigView &view) {
  ResolvedConfig settings;
  settings.dse.spatialPnr = view.policy();
  settings.dse.spatialPnr.search.completionGoal =
      ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  settings.dse.objectiveCatalogs = view.selectedObjectiveCatalogs();
  return take(pnr::projectResolvedSpatialPnrConfigView(settings));
}

struct Problem final {
  ArtifactRootReference dataflow;
  ArtifactRootReference techMapping;
  ArtifactRootReference fabric;
  ArtifactRootReference constraints;
  ArtifactRootReference timing;
};

/// `routed` is a problem on which learned correction finalizes Mappings;
/// `problem` exercises kind 7 on a whole-graph TechMapping root.
struct Fixture final {
  ArtifactStore store;
  BlobStore blobs;
  std::string work;
  Problem routed;
  pnr::ResolvedPnrConfigView routedLearned;
  Problem problem;
  pnr::ResolvedPnrConfigView learned;
  pnr::ResolvedPnrConfigView annealing;
  ArtifactRootReference bundle;
  ArtifactRootReference otherBundle;
  ArtifactRootReference wrongContract;
};

std::string makeDirectory(llvm::StringRef parent, llvm::StringRef name) {
  llvm::SmallString<256> path(parent);
  llvm::sys::path::append(path, name);
  if (std::error_code error = llvm::sys::fs::create_directories(path))
    fail("cannot create " + path + ": " + error.message());
  return path.str().str();
}

/// Every Artifact one invocation returned on each output slot.
std::vector<ArtifactRootReference>
slotOutputs(const CandidateGeneratorProviderResult &result,
            CandidateGeneratorOutputSlotRef slot) {
  const auto &bindings = std::visit(
      [](const auto &outcome)
          -> const std::vector<CandidateGeneratorOutputBinding> & {
        using T = std::decay_t<decltype(outcome)>;
        if constexpr (std::is_same_v<T, IncompleteCandidateGeneratorResult>)
          return outcome.retainedOutputBindings;
        else
          return outcome.outputBindings;
      },
      result.outcome);
  require(slot.ordinal() < bindings.size(), "provider omitted an output slot");
  return bindings[slot.ordinal()].artifacts;
}

/// Every trace names the adopted bundle and the candidates its invocation
/// finalized, all of which the generator returned.
void requireBundleTraces(llvm::ArrayRef<ArtifactRootReference> traces,
                         llvm::ArrayRef<ArtifactRootReference> mappings,
                         const Fixture &fixture, std::size_t minimum,
                         llvm::StringRef context) {
  require(traces.size() >= minimum,
          context + " did not publish a trace for its Spatial invocations");
  for (const ArtifactRootReference &root : traces) {
    const pnr::SpatialCorrectionTrace trace =
        take(pnr::importSpatialCorrectionTrace(root, fixture.store));
    require(trace.policyBundle == fixture.bundle,
            context + " ran a Spatial invocation without the adopted bundle");
    for (const ArtifactRootReference &candidate : trace.candidates)
      require(llvm::is_contained(mappings, candidate),
              context + " dropped a traced SpatialMapping");
  }
}

struct StagedInvocation final {
  std::vector<CandidateGeneratorInputBinding> inputs;
  ResolvedCandidateGeneratorBinding binding;
};

StagedInvocation directInvocation(const Fixture &fixture,
                                  const pnr::ResolvedPnrConfigView &view,
                                  std::optional<ArtifactRootReference> bundle) {
  const Problem &problem = fixture.routed;
  return {take(bindStagedSpatialPnrCandidateGeneratorInputs(
              problem.dataflow, problem.techMapping, problem.fabric,
              problem.timing, problem.constraints, bundle)),
          take(resolveStagedSpatialPnrCandidateGeneratorBinding(view))};
}

StagedInvocation rootCompleteInvocation(
    const Fixture &fixture, const pnr::ResolvedPnrConfigView &view,
    std::optional<ArtifactRootReference> bundle) {
  const Problem &problem = fixture.problem;
  return {take(bindStagedRootCompleteSpatialPnrCandidateGeneratorInputs(
              {problem.techMapping}, problem.fabric, problem.timing, bundle)),
          take(resolveStagedRootCompleteSpatialPnrCandidateGeneratorBinding(
              view))};
}

/// The boundary strict-imports the bundle once. The provider, every Spatial
/// invocation, and finalized-work publication run against an empty
/// BlobStore, so any further import of the payload would fail.
void checkSingleBoundaryImport(const Fixture &fixture,
                               const StagedInvocation &invocation,
                               std::size_t minimumMappings,
                               llvm::StringRef context) {
  const CandidateGeneratorAdoptedInputs adopted = take(
      adoptCandidateGeneratorInputs(invocation.inputs, invocation.binding,
                                    fixture.store, fixture.blobs));
  const BlobStore payloadFree(makeDirectory(fixture.work, context.str() +
                                                              "-payload-free"));
  CandidateGeneratorProviderResult result = take(invokeCandidateGenerator(
      invocation.inputs, invocation.binding, adopted, fixture.store,
      payloadFree, CandidateGeneratorInvocationView{}));
  require(slotOutputs(result, CandidateGeneratorOutputSlotRef(0)).size() >=
              minimumMappings,
          context + " finalized no SpatialMapping");
  requireBundleTraces(slotOutputs(result, spatialCorrectionTraceOutputSlot),
                      slotOutputs(result, CandidateGeneratorOutputSlotRef(0)),
                      fixture, 1, context);

  const auto runKey =
      take(DseRunKey::fromBytes(std::vector<std::uint8_t>(32, 7)));
  const auto workUnit = take(WorkUnitKey::get(
      0,
      take(WorkUnitDescriptorRef::get(
          invocation.binding.descriptorRef().descriptorSchema().identity,
          invocation.binding.descriptorRef().descriptorSchema().version,
          invocation.binding.descriptorRef().kind().ordinal())),
      0));
  const BlobDigest record = take(publishCandidateGeneratorFinalizedWorkRecord(
      runKey, workUnit, invocation.inputs, invocation.binding, adopted, result,
      fixture.store, payloadFree));
  requireFailure(
      importCandidateGeneratorFinalizedWorkRecord(
          candidateGeneratorFinalizedWorkRecordSchemaVersion, record, runKey,
          workUnit, invocation.inputs, invocation.binding, fixture.store,
          payloadFree),
      "blob_store_missing", context + " cold recovery without the bundle payload");
  // Cold recovery adopts the bundle again through its importer.
  const auto recordBytes = take(payloadFree.get(record));
  require(take(fixture.blobs.put(recordBytes)) == record,
          "finalized-work record changed its digest");
  const CandidateGeneratorProviderResult recovered =
      take(importCandidateGeneratorFinalizedWorkRecord(
          candidateGeneratorFinalizedWorkRecordSchemaVersion, record, runKey,
          workUnit, invocation.inputs, invocation.binding, fixture.store,
          fixture.blobs));
  require(slotOutputs(recovered, spatialCorrectionTraceOutputSlot) ==
              slotOutputs(result, spatialCorrectionTraceOutputSlot),
          context + " cold recovery changed the trace outputs");

  const CandidateGeneratorAdoptedInputs other =
      take(adoptCandidateGeneratorInputs(
          rootCompleteInvocation(fixture, fixture.learned, fixture.otherBundle)
              .inputs,
          take(resolveStagedRootCompleteSpatialPnrCandidateGeneratorBinding(
              fixture.learned)),
          fixture.store, fixture.blobs));
  requireFailure(invokeCandidateGenerator(invocation.inputs, invocation.binding,
                                          other, fixture.store, fixture.blobs,
                                          CandidateGeneratorInvocationView{}),
                 "another input closure",
                 context + " handles adopted for another closure");
}

void checkBoundaryRefusals(const Fixture &fixture) {
  for (const bool rootComplete : {false, true}) {
    const auto invocation = [&](const pnr::ResolvedPnrConfigView &view,
                                std::optional<ArtifactRootReference> bundle) {
      return rootComplete ? rootCompleteInvocation(fixture, view, bundle)
                          : directInvocation(fixture, view, bundle);
    };
    const auto invoke = [&](const StagedInvocation &staged) {
      return invokeCandidateGenerator(staged.inputs, staged.binding,
                                      fixture.store, fixture.blobs);
    };
    const std::string kind = rootComplete ? "kind 7" : "kind 0";
    const pnr::ResolvedPnrConfigView &learned =
        rootComplete ? fixture.learned : fixture.routedLearned;
    requireFailure(invoke(invocation(learned, std::nullopt)),
                   "requires exactly one policy bundle",
                   kind + " learned view with the empty binding");
    requireFailure(invoke(invocation(fixture.annealing, fixture.bundle)),
                   "requires learned correction",
                   kind + " annealing view with a bundle");
    requireFailure(invoke(invocation(learned, fixture.wrongContract)),
                   "parameter contract",
                   kind + " bundle for another contract");
    ArtifactRootReference missing = fixture.bundle;
    missing.artifact = take(
        ArtifactIdentity::fromBytes(std::vector<std::uint8_t>(32, 0)));
    requireFailure(invoke(invocation(learned, missing)),
                   "stored object is missing", kind + " missing bundle");
  }

  // Under the public registry kind 7 refuses learned correction, and the
  // staged kind 7 refuses it without the first-verified order.
  const Problem &problem = fixture.problem;
  const auto publicResult = take(invokeCandidateGenerator(
      take(bindRootCompleteSpatialPnrCandidateGeneratorInputs(
          {problem.techMapping}, problem.fabric, problem.timing)),
      take(resolveRootCompleteSpatialPnrCandidateGeneratorBinding(
          fixture.learned)),
      fixture.store, fixture.blobs));
  const auto exhaustive = take(invokeCandidateGenerator(
      rootCompleteInvocation(fixture, fixture.learned, fixture.bundle).inputs,
      rootCompleteInvocation(fixture, fixture.learned, fixture.bundle).binding,
      fixture.store, fixture.blobs));
  for (const auto *result : {&publicResult, &exhaustive}) {
    const auto *incomplete =
        std::get_if<IncompleteCandidateGeneratorResult>(&result->outcome);
    require(incomplete && incomplete->reason ==
                              CandidateGeneratorIncompleteReason::Unsupported,
            "kind 7 ran learned correction without its learned ranking path");
  }
}

struct PlanRun final {
  ResolvedConfig resolved;
  ResolvedDseConfigView view;
  DseRunClosure closure;
};

PlanRun stagedPlan(const Fixture &fixture, const ArtifactRootReference &bundle) {
  const Problem &routed = fixture.routed;
  const Problem &problem = fixture.problem;
  const pnr::ResolvedPnrConfigView rootComplete =
      firstVerified(fixture.learned);
  ResolvedConfig resolved = defaultResolvedConfig();
  resolved.dse.planNodes = {
      GeneratePlanNodeDefinition{
          stagedSpatialPnrCandidateGeneratorDescriptor().reference(),
          {ExactPlanArtifacts{{routed.dataflow}},
           ExactPlanArtifacts{{routed.techMapping}},
           ExactPlanArtifacts{{routed.fabric}},
           ExactPlanArtifacts{{routed.timing}},
           ExactPlanArtifacts{{routed.constraints}},
           ExactPlanArtifacts{{bundle}}},
          fixture.routedLearned.canonicalViewBytes().vec(),
          fixture.routedLearned.digest()},
      GeneratePlanNodeDefinition{
          stagedRootCompleteSpatialPnrCandidateGeneratorDescriptor()
              .reference(),
          {ExactPlanArtifacts{{problem.techMapping}},
           ExactPlanArtifacts{{problem.fabric}},
           ExactPlanArtifacts{{problem.timing}},
           ExactPlanArtifacts{{bundle}}},
          rootComplete.canonicalViewBytes().vec(),
          rootComplete.digest()},
  };
  (void)take(fixture.store.put(ResolvedConfig::artifactSchema,
                               canonicalResolvedConfigBytes(resolved)));
  ResolvedDseConfigView view = take(projectResolvedDseConfigView(resolved));
  DseRunClosure closure = take(DseRunClosure::get(
      take(DseProducerSemanticBuildIdentity::get(
          "loom.test.correction_policy_dse.v1")),
      {routed.dataflow, routed.techMapping, routed.fabric, routed.timing,
       routed.constraints, problem.techMapping, problem.fabric, problem.timing,
       bundle},
      resolved, {}, fixture.store));
  return {std::move(resolved), std::move(view), std::move(closure)};
}

/// Plan identity records the bound bundle; the executor publishes each
/// node's traces and recovers them cold from its finalized-work records.
void checkPlanExecution(const Fixture &fixture) {
  const PlanRun run = stagedPlan(fixture, fixture.bundle);
  const PlanRun other = stagedPlan(fixture, fixture.otherBundle);
  require(run.view.digest() != other.view.digest() &&
              resolvedConfigIdentity(run.resolved) !=
                  resolvedConfigIdentity(other.resolved),
          "resolved plan identity does not record the bound bundle");
  require(stagedPlan(fixture, fixture.bundle).view.digest() == run.view.digest(),
          "resolved plan identity is not deterministic");

  const std::string journalRoot = makeDirectory(fixture.work, "journal");
  auto scheduler =
      take(SiteScheduler::create(take(SiteCapacity::get(2, 0, 0))));
  const auto policy = take(
      PlanExecutionPolicy::get(1, take(SiteResourceClaim::get(1, 0, 0))));
  ExecutionJournal journal =
      take(openExecutionJournal(journalRoot, run.closure, run.view));
  const DsePlanExecutionResult live = take(executeDsePlan(
      run.view, run.closure, journal, scheduler, policy, fixture.store,
      fixture.blobs));
  const auto records = projectDsePlanGenerateInvocationRecords(live);
  std::vector<GenerateInvocationRecord> invocations(records.completed().begin(),
                                                    records.completed().end());
  invocations.insert(invocations.end(), records.incomplete().begin(),
                     records.incomplete().end());
  require(invocations.size() == 2,
          "plan did not execute both staged Spatial generators");
  require(records.completed().size() == 1 &&
              records.completed().front().planNodeOrdinal == 0 &&
              !records.completed().front().outputBindings[0].artifacts.empty(),
          "kind 0 plan node finalized no SpatialMapping");
  for (const GenerateInvocationRecord &invocation : invocations) {
    require(invocation.generatorBinding.descriptorRef().descriptorSchema() ==
                stagedCandidateGeneratorDescriptorSchema,
            "plan executed a public descriptor shape");
    require(invocation.outputBindings.size() == 2,
            "staged invocation lacks its trace output slot");
    requireBundleTraces(invocation.outputBindings[1].artifacts,
                        invocation.outputBindings[0].artifacts, fixture, 1,
                        "plan node " +
                            std::to_string(invocation.planNodeOrdinal));
  }
  const auto terminal = take(journal.workUnits());
  require(terminal.size() == 2 &&
              llvm::all_of(terminal,
                           [](const auto &record) {
                             return record.finalizedWorkRecord.has_value();
                           }),
          "plan executor did not publish finalized-work records");

  ExecutionJournal reopened =
      take(openExecutionJournal(journalRoot, run.closure, run.view));
  const DsePlanExecutionResult recovered = take(resumeDsePlan(
      run.view, run.closure, reopened, scheduler, policy, fixture.store,
      fixture.blobs, InvocationManifestRetention::Release));
  const auto recoveredRecords =
      projectDsePlanGenerateInvocationRecords(recovered);
  require(recoveredRecords.completed().size() == records.completed().size() &&
              recoveredRecords.incomplete().size() ==
                  records.incomplete().size(),
          "cold recovery changed the plan's invocation records");
  const auto sameOutputs = [](llvm::ArrayRef<GenerateInvocationRecord> lhs,
                              llvm::ArrayRef<GenerateInvocationRecord> rhs) {
    for (const auto [left, right] : llvm::zip_equal(lhs, rhs))
      for (const auto [recoveredSlot, liveSlot] :
           llvm::zip_equal(left.outputBindings, right.outputBindings))
        require(recoveredSlot.artifacts == liveSlot.artifacts,
                "cold recovery changed a staged invocation's outputs");
  };
  sameOutputs(recoveredRecords.completed(), records.completed());
  sameOutputs(recoveredRecords.incomplete(), records.incomplete());

  // Without the payload, cold recovery fails at the bundle importer.
  const BlobStore payloadFree(makeDirectory(fixture.work, "recovery-blobs"));
  for (const auto &record : terminal) {
    const auto bytes = take(fixture.blobs.get(
        record.finalizedWorkRecord->payloadDigest));
    (void)take(payloadFree.put(bytes));
  }
  ExecutionJournal withoutPayload =
      take(openExecutionJournal(journalRoot, run.closure, run.view));
  requireFailure(resumeDsePlan(run.view, run.closure, withoutPayload,
                               scheduler, policy, fixture.store, payloadFree,
                               InvocationManifestRetention::Release),
                 "blob_store_missing",
                 "cold recovery without the bundle payload");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 5)
    fail("usage: loom-correction-policy-dse-test <artifact-store> "
         "<blob-store> <fixture.json> <work>");
  auto buffer = llvm::MemoryBuffer::getFile(argv[3]);
  require(static_cast<bool>(buffer), "cannot read the fixture report");
  llvm::json::Value report = take(llvm::json::parse((*buffer)->getBuffer()));
  const llvm::json::Object *object = report.getAsObject();
  require(object != nullptr, "fixture report is not an object");
  const llvm::json::Object &bundles = member(*object, "bundles");
  const llvm::json::Object &routed = member(*object, "routed");
  const auto problem = [](const llvm::json::Object &row) {
    return Problem{reference(member(row, "dataflow")),
                   reference(member(row, "tech_mapping")),
                   reference(member(row, "fabric")),
                   reference(member(row, "constraints")),
                   reference(member(row, "physical_timing_profile"))};
  };
  Fixture fixture{
      ArtifactStore(argv[1]),
      BlobStore(argv[2]),
      argv[4],
      problem(member(routed, "problem")),
      config(member(routed, "config")),
      problem(member(*object, "problem")),
      config(member(*object, "config")),
      config(member(*object, "counterpart")),
      bundleReference(text(bundles, "valid")),
      bundleReference(text(bundles, "other")),
      bundleReference(text(bundles, "wrong")),
  };
  requireSuccess(registerSpatialPnrCandidateGenerator());
  requireSuccess(registerRootCompleteSpatialPnrCandidateGenerator());
  require(findCandidateGeneratorDescriptor(spatialPnrCandidateGeneratorKind) ==
                  &spatialPnrCandidateGeneratorDescriptor() &&
              findCandidateGeneratorDescriptor(
                  spatialPnrCandidateGeneratorKind,
                  CandidateGeneratorRegistry::Staged) ==
                  &stagedSpatialPnrCandidateGeneratorDescriptor(),
          "registry lookup is not keyed by version and kind");

  checkBoundaryRefusals(fixture);
  checkSingleBoundaryImport(
      fixture, directInvocation(fixture, fixture.routedLearned, fixture.bundle),
      1, "kind-0");
  checkSingleBoundaryImport(
      fixture,
      rootCompleteInvocation(fixture, firstVerified(fixture.learned),
                             fixture.bundle),
      0, "kind-7");
  checkPlanExecution(fixture);
  llvm::outs() << "staged Spatial generators passed bundle handoff, traces, "
                  "plan identity, and cold recovery\n";
  return EXIT_SUCCESS;
}
