// The registry 3.5 Spatial generators (kinds 0 and 7) with a learned
// correction policy bundle: the generator-boundary import and its handoff,
// trace outputs, the root-complete learned ranking path and static
// observation checks, resolved plan identity, the plan executor, cold
// recovery, and lineage replay from recorded traces. The `replay` mode
// replays a journal another process recorded, without a policy runtime.

#include "Common/ArtifactStore.h"
#include "Common/BlobStore.h"
#include "Config/ResolvedConfig.h"
#include "DSE/CandidateGeneratorRecovery.h"
#include "DSE/InvocationManifest.h"
#include "DSE/Plan.h"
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

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <functional>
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

void requireFailure(llvm::Error error, llvm::StringRef needle,
                    const llvm::Twine &context) {
  require(static_cast<bool>(error), context + " was accepted");
  const std::string message = llvm::toString(std::move(error));
  require(llvm::StringRef(message).contains(needle),
          context + " lost its diagnostic: " + message);
}

template <typename T>
void requireFailure(llvm::Expected<T> value, llvm::StringRef needle,
                    const llvm::Twine &context) {
  require(!value, context + " was accepted");
  requireFailure(value.takeError(), needle, context);
}

/// The descriptor callback classified the invocation Invalid on one slot.
template <typename T>
void requireInvalidInput(llvm::Expected<T> value,
                         CandidateGeneratorInputSlotRef slot,
                         const llvm::Twine &context) {
  require(!value, context + " was accepted");
  bool typed = false;
  llvm::Error rest = llvm::handleErrors(
      value.takeError(), [&](const CandidateGeneratorInvalidInput &invalid) {
        typed = invalid.slot() == slot;
      });
  require(typed && !rest, context + " lost its typed Invalid classification: " +
                              llvm::toString(std::move(rest)));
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

/// `routed` is a problem on which learned correction finalizes Mappings. The
/// two `pair` TechMappings share one Fabric, so one kind 7 invocation runs a
/// Spatial invocation for each.
struct Fixture final {
  ArtifactStore store;
  BlobStore blobs;
  std::string work;
  Problem routed;
  pnr::ResolvedPnrConfigView routedLearned;
  std::vector<ArtifactRootReference> pairTechMappings;
  ArtifactRootReference pairFabric;
  ArtifactRootReference pairTiming;
  pnr::ResolvedPnrConfigView learned;
  pnr::ResolvedPnrConfigView annealing;
  ArtifactRootReference bundle;
  ArtifactRootReference otherBundle;
  ArtifactRootReference wrongContract;
  Problem wide;
};

constexpr CandidateGeneratorInputSlotRef directPolicySlot(5);
constexpr CandidateGeneratorInputSlotRef rootCompletePolicySlot(3);

std::string makeDirectory(llvm::StringRef parent, llvm::StringRef name) {
  llvm::SmallString<256> path(parent);
  llvm::sys::path::append(path, name);
  if (std::error_code error = llvm::sys::fs::create_directories(path))
    fail("cannot create " + path + ": " + error.message());
  return path.str().str();
}

/// Every Artifact one invocation returned on one output slot.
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

std::vector<ArtifactRootReference>
canonical(std::vector<ArtifactRootReference> references) {
  llvm::sort(references, artifactRootReferenceLess);
  return references;
}

/// One trace per Spatial invocation: each names the adopted bundle, the
/// traces cover exactly the expected TechMappings, and every traced candidate
/// is among the generator's outputs.
void requireBundleTraces(llvm::ArrayRef<ArtifactRootReference> traces,
                         llvm::ArrayRef<ArtifactRootReference> mappings,
                         const Fixture &fixture,
                         llvm::ArrayRef<ArtifactRootReference> techMappings,
                         const llvm::Twine &context) {
  std::vector<ArtifactRootReference> traced;
  for (const ArtifactRootReference &root : traces) {
    const pnr::SpatialCorrectionTrace trace =
        take(pnr::importSpatialCorrectionTrace(root, fixture.store));
    require(trace.policyBundle == fixture.bundle,
            context + " ran a Spatial invocation without the adopted bundle");
    traced.push_back(trace.invocation.roots.techMapping);
    for (const ArtifactRootReference &candidate : trace.candidates)
      require(llvm::is_contained(mappings, candidate),
              context + " dropped a traced SpatialMapping");
  }
  require(canonical(std::move(traced)) == canonical(techMappings.vec()),
          context + " did not publish one trace per Spatial invocation");
}

/// One result with the Artifacts of one output slot replaced; the lineage
/// keeps exactly the edges of the remaining outputs.
CandidateGeneratorProviderResult
withSlot(CandidateGeneratorProviderResult result,
         CandidateGeneratorOutputSlotRef slot,
         std::vector<ArtifactRootReference> artifacts) {
  std::visit(
      [&](auto &outcome) {
        using T = std::decay_t<decltype(outcome)>;
        if constexpr (!std::is_same_v<T,
                                      ProvenInfeasibleCandidateGeneratorResult>) {
          auto &bindings =
              [&]() -> std::vector<CandidateGeneratorOutputBinding> & {
            if constexpr (std::is_same_v<T, IncompleteCandidateGeneratorResult>)
              return outcome.retainedOutputBindings;
            else
              return outcome.outputBindings;
          }();
          bindings[slot.ordinal()].artifacts = artifacts;
          llvm::erase_if(outcome.lineageEdges, [&](const auto &edge) {
            return edge.outputSlot == slot &&
                   !llvm::is_contained(artifacts, edge.output);
          });
        }
      },
      result.outcome);
  return result;
}

/// The same record, stopped with `reason`.
CandidateGeneratorProviderResult
stoppedRecord(const CandidateGeneratorProviderResult &result,
              CandidateGeneratorIncompleteReason reason) {
  std::vector<CandidateGeneratorOutputBinding> outputs;
  std::vector<CandidateGeneratorLineageEdge> lineage;
  std::visit(
      [&](const auto &outcome) {
        using T = std::decay_t<decltype(outcome)>;
        if constexpr (std::is_same_v<T, IncompleteCandidateGeneratorResult>)
          outputs = outcome.retainedOutputBindings;
        else if constexpr (std::is_same_v<T, CompletedCandidateGeneratorResult>)
          outputs = outcome.outputBindings;
        if constexpr (!std::is_same_v<T,
                                      ProvenInfeasibleCandidateGeneratorResult>)
          lineage = outcome.lineageEdges;
      },
      result.outcome);
  return {IncompleteCandidateGeneratorResult{reason, std::move(outputs),
                                             std::move(lineage)},
          result.workSummary};
}

using ReplayResult =
    llvm::Expected<std::optional<CandidateGeneratorProviderResult>>;

/// The replay reproduced its record.
CandidateGeneratorProviderResult replayedResult(ReplayResult value,
                                                const llvm::Twine &context) {
  std::optional<CandidateGeneratorProviderResult> replayed =
      take(std::move(value));
  require(replayed.has_value(), context + " was not replayed");
  return std::move(*replayed);
}

enum class ReplayFailure : std::uint8_t {
  CorrectionTraceMismatch,
  Internal,
  Interrupted,
};

/// The replay failed with the Spatial owner's typed classification.
void requireReplayFailure(ReplayResult value, ReplayFailure expected,
                          const llvm::Twine &context) {
  require(!value, context + " was replayed");
  bool typed = false;
  std::string observed;
  llvm::Error rest = llvm::handleErrors(
      value.takeError(), [&](const SpatialCorrectionReplayFailure &failure) {
        observed = failure.message();
        const auto &outcome = failure.outcome();
        switch (expected) {
        case ReplayFailure::CorrectionTraceMismatch: {
          const auto *invalid =
              std::get_if<pnr::InvalidSpatialPnrGeneration>(&outcome);
          typed = invalid && invalid->reason ==
                                 pnr::InvalidSpatialPnrGenerationReason::
                                     CorrectionTraceMismatch;
          break;
        }
        case ReplayFailure::Internal:
          typed =
              std::holds_alternative<pnr::InternalSpatialPnrGeneration>(outcome);
          break;
        case ReplayFailure::Interrupted:
          typed = std::holds_alternative<pnr::InterruptedSpatialPnrGeneration>(
              outcome);
          break;
        }
      });
  require(typed && !rest, context + " lost its typed replay classification: " +
                              observed + llvm::toString(std::move(rest)));
}

bool stopped(const void *) { return true; }

/// An execution control that stops once it has been queried `limit` times.
struct CountedStop final {
  std::uint64_t limit;
  mutable std::atomic<std::uint64_t> queries{0};

  static bool query(const void *context) {
    const auto &stop = *static_cast<const CountedStop *>(context);
    return stop.queries.fetch_add(1, std::memory_order_relaxed) >= stop.limit;
  }
  ExecutionControlView view() const { return {this, query}; }
};

struct SpatialInvocation final {
  std::vector<CandidateGeneratorInputBinding> inputs;
  ResolvedCandidateGeneratorBinding binding;
};

using InvocationShape = std::function<SpatialInvocation(
    const pnr::ResolvedPnrConfigView &, std::optional<ArtifactRootReference>)>;

InvocationShape directShape(const Fixture &fixture) {
  return [&fixture](const pnr::ResolvedPnrConfigView &view,
                    std::optional<ArtifactRootReference> bundle) {
    const Problem &problem = fixture.routed;
    return SpatialInvocation{
        take(bindSpatialPnrCandidateGeneratorInputs(
            problem.dataflow, problem.techMapping, problem.fabric,
            problem.timing, problem.constraints, bundle)),
        take(resolveSpatialPnrCandidateGeneratorBinding(view))};
  };
}

InvocationShape rootCompleteShape(const Fixture &fixture) {
  return [&fixture](const pnr::ResolvedPnrConfigView &view,
                    std::optional<ArtifactRootReference> bundle) {
    return SpatialInvocation{
        take(bindRootCompleteSpatialPnrCandidateGeneratorInputs(
            fixture.pairTechMappings, fixture.pairFabric, fixture.pairTiming,
            bundle)),
        take(resolveRootCompleteSpatialPnrCandidateGeneratorBinding(view))};
  };
}

/// Lineage replay re-executes the recorded invocation from its traces
/// against a BlobStore without the bundle payload and reproduces it, work
/// included whenever the record's slots all completed. A trace the replay
/// cannot reproduce is CorrectionTraceMismatch; matching decisions with
/// another recorded result are InternalError; recorded lineage must equal
/// the replayed lineage; and a replay stopped by its own control is
/// Interrupted, never a verified record.
void checkReplay(const Fixture &fixture, const SpatialInvocation &invocation,
                 const CandidateGeneratorProviderResult &recorded,
                 const BlobStore &payloadFree, llvm::StringRef context) {
  const auto replay = [&](const CandidateGeneratorProviderResult &record,
                          const CandidateGeneratorInvocationView &view =
                              CandidateGeneratorInvocationView{}) {
    return replayCandidateGeneratorInvocation(invocation.inputs,
                                              invocation.binding, record,
                                              fixture.store, payloadFree, view);
  };
  const CandidateGeneratorProviderResult replayed =
      replayedResult(replay(recorded), context);
  for (const CandidateGeneratorOutputSlotRef slot :
       {CandidateGeneratorOutputSlotRef(0), spatialCorrectionTraceOutputSlot})
    require(slotOutputs(replayed, slot) == slotOutputs(recorded, slot),
            context + " replay changed an output slot");
  require(replayed.outcome.index() == recorded.outcome.index(),
          context + " replay changed the outcome class");
  const RecordedSpatialCorrectionTraces traces = take(
      importRecordedSpatialCorrectionTraces(recorded, fixture.bundle,
                                            fixture.store));
  require(!traces.reproducesWork ||
              replayed.workSummary == recorded.workSummary,
          context + " replay changed the reproducible work");

  const std::vector<ArtifactRootReference> traced =
      slotOutputs(recorded, spatialCorrectionTraceOutputSlot);
  require(!traced.empty(), context + " recorded no trace");
  // A record emptied of its traces and SpatialMappings that keeps its status
  // is not a record of this invocation.
  requireReplayFailure(
      replay(withSlot(withSlot(recorded, spatialCorrectionTraceOutputSlot, {}),
                      CandidateGeneratorOutputSlotRef(0), {})),
      ReplayFailure::CorrectionTraceMismatch,
      context + " record emptied of its traces");

  // One recorded decision repeated past the recorded ending.
  for (const ArtifactRootReference &root : traced) {
    pnr::SpatialCorrectionTrace trace =
        take(pnr::importSpatialCorrectionTrace(root, fixture.store));
    auto slot = llvm::find_if(trace.slots, [](const auto &slot) {
      return slot.stop == pnr::SpatialCorrectionSlotStop::Completed &&
             !slot.decisions.empty();
    });
    if (slot == trace.slots.end())
      continue;
    slot->decisions.push_back(slot->decisions.back());
    const auto bytes = take(pnr::encodeSpatialCorrectionTrace(trace));
    const ArtifactRootReference changed{
        pnr::spatialCorrectionTraceSchema.identity.str(),
        pnr::spatialCorrectionTraceSchema.version,
        take(fixture.store.put(pnr::spatialCorrectionTraceSchema, bytes))};
    std::vector<ArtifactRootReference> tampered = traced;
    *llvm::find(tampered, root) = changed;
    llvm::sort(tampered, artifactRootReferenceLess);
    requireReplayFailure(
        replay(withSlot(recorded, spatialCorrectionTraceOutputSlot, tampered)),
        ReplayFailure::CorrectionTraceMismatch,
        context + " trace with an extra decision");
    break;
  }

  // The same traces with a SpatialMapping the record never published.
  std::vector<ArtifactRootReference> mappings =
      slotOutputs(recorded, CandidateGeneratorOutputSlotRef(0));
  if (!mappings.empty()) {
    mappings.pop_back();
    requireReplayFailure(
        replay(withSlot(recorded, CandidateGeneratorOutputSlotRef(0),
                        mappings)),
        ReplayFailure::Internal,
        context + " record with another SpatialMapping set");
  }

  // A record relabelled ExecutionFailed still holds its traces, so it
  // replays, and the replayed outcome refuses the label.
  requireReplayFailure(
      replay(stoppedRecord(recorded,
                           CandidateGeneratorIncompleteReason::ExecutionFailed)),
      ReplayFailure::Internal, context + " record relabelled ExecutionFailed");

  // The record's outputs with one lineage edge dropped.
  CandidateGeneratorProviderResult dropped = recorded;
  std::visit(
      [](auto &outcome) {
        using T = std::decay_t<decltype(outcome)>;
        if constexpr (!std::is_same_v<T,
                                      ProvenInfeasibleCandidateGeneratorResult>)
          outcome.lineageEdges.pop_back();
      },
      dropped.outcome);
  requireFailure(replay(dropped), "replayed lineage differs",
                 context + " record with a dropped lineage edge");

  const ExecutionControlView stop(nullptr, stopped);
  requireReplayFailure(replay(recorded, CandidateGeneratorInvocationView(
                                            stop, {})),
                       ReplayFailure::Interrupted,
                       context + " replay stopped by its own control");
}

/// An interrupted first-verified kind 7 record holds a trace for an ordered
/// prefix of its traversal: replay stops at the first candidate without a
/// trace, so exactly one of the two single-trace records replays and the
/// other is CorrectionTraceMismatch. The exhaustive traversal invokes every
/// candidate, so both of its single-trace records replay.
void checkInterruptedTraversal(const Fixture &fixture,
                               const pnr::ResolvedPnrConfigView &view,
                               const CandidateGeneratorProviderResult &recorded,
                               bool firstVerifiedOrder,
                               llvm::StringRef context) {
  const SpatialInvocation invocation =
      rootCompleteShape(fixture)(view, fixture.bundle);
  const std::vector<ArtifactRootReference> traced =
      slotOutputs(recorded, spatialCorrectionTraceOutputSlot);
  require(traced.size() == fixture.pairTechMappings.size(),
          context + " did not trace every TechMapping");
  std::size_t replayedCount = 0;
  for (const ArtifactRootReference &kept : traced) {
    CandidateGeneratorProviderResult prefix =
        withSlot(stoppedRecord(recorded,
                               CandidateGeneratorIncompleteReason::
                                   CancelledOrTimeout),
                 spatialCorrectionTraceOutputSlot,
                 {kept});
    prefix = withSlot(std::move(prefix), CandidateGeneratorOutputSlotRef(0),
                      {});
    ReplayResult replayed = replayCandidateGeneratorInvocation(
        invocation.inputs, invocation.binding, prefix, fixture.store,
        fixture.blobs);
    if (replayed) {
      require(replayed->has_value(), context + " record was not replayed");
      ++replayedCount;
      continue;
    }
    if (!firstVerifiedOrder)
      fail(context + " refused an interrupted record of its traversal: " +
           llvm::toString(replayed.takeError()));
    requireReplayFailure(std::move(replayed),
                         ReplayFailure::CorrectionTraceMismatch,
                         context + " trace beyond the interrupted prefix");
  }
  require(replayedCount == (firstVerifiedOrder ? 1 : traced.size()),
          context + " did not follow its traversal under interruption");
}

/// The boundary strict-imports the bundle once. The provider, every Spatial
/// invocation, and finalized-work publication run against an empty
/// BlobStore, so any further import of the payload would fail. Handles
/// adopted for another closure, including an empty policy binding, are
/// refused.
CandidateGeneratorProviderResult
checkSingleBoundaryImport(const Fixture &fixture, const InvocationShape &shape,
                          const pnr::ResolvedPnrConfigView &learned,
                          llvm::ArrayRef<ArtifactRootReference> traced,
                          std::size_t minimumMappings,
                          llvm::StringRef context) {
  const SpatialInvocation invocation = shape(learned, fixture.bundle);
  const CandidateGeneratorAdoptedInputs adopted = take(
      adoptCandidateGeneratorInputs(invocation.inputs, invocation.binding,
                                    fixture.store, fixture.blobs));
  const BlobStore payloadFree(
      makeDirectory(fixture.work, context.str() + "-payload-free"));
  CandidateGeneratorProviderResult result = take(invokeCandidateGenerator(
      invocation.inputs, invocation.binding, adopted, fixture.store,
      payloadFree, CandidateGeneratorInvocationView{}));
  require(slotOutputs(result, CandidateGeneratorOutputSlotRef(0)).size() >=
              minimumMappings,
          context + " finalized no SpatialMapping");
  requireBundleTraces(slotOutputs(result, spatialCorrectionTraceOutputSlot),
                      slotOutputs(result, CandidateGeneratorOutputSlotRef(0)),
                      fixture, traced, context);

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
      "blob_store_missing",
      context + " cold recovery without the bundle payload");
  // Cold recovery adopts the bundle again through its importer.
  require(take(fixture.blobs.put(take(payloadFree.get(record)))) == record,
          "finalized-work record changed its digest");
  // A record from before the correction-step row, with the nine-row work
  // catalog, is refused when it is admitted and never replayed.
  {
    std::vector<std::uint8_t> stale(take(fixture.blobs.get(record)));
    constexpr std::size_t unitBytes = 4 + 8 + 8;
    const std::size_t countOffset =
        stale.size() - 8 - pnrCandidateGeneratorWorkUnits.size() * unitBytes;
    for (std::size_t index = 0; index != 8; ++index)
      stale[countOffset + index] = static_cast<std::uint8_t>(
          (pnrCandidateGeneratorWorkUnits.size() - 1) >> (56 - 8 * index));
    stale.resize(stale.size() - unitBytes);
    const BlobDigest staleRecord = take(fixture.blobs.put(stale));
    requireFailure(
        replayCandidateGeneratorFinalizedWorkRecord(
            candidateGeneratorFinalizedWorkRecordSchemaVersion, staleRecord,
            runKey, workUnit, invocation.inputs, invocation.binding,
            fixture.store, fixture.blobs),
        "candidate_generator_recovery_invalid: recovery record work summary",
        context + " replay of a nine-row work record");
    requireFailure(
        importCandidateGeneratorFinalizedWorkRecord(
            candidateGeneratorFinalizedWorkRecordSchemaVersion, staleRecord,
            runKey, workUnit, invocation.inputs, invocation.binding,
            fixture.store, fixture.blobs),
        "candidate_generator_recovery_invalid: recovery record work summary",
        context + " import of a nine-row work record");
  }
  // A record version from before generator-declared lineage ranks is refused
  // at admission, before its bytes are read.
  requireFailure(
      importCandidateGeneratorFinalizedWorkRecord(
          SchemaVersion{candidateGeneratorFinalizedWorkRecordSchemaVersion.major,
                        candidateGeneratorFinalizedWorkRecordSchemaVersion
                                .minor -
                            1},
          record, runKey, workUnit, invocation.inputs, invocation.binding,
          fixture.store, fixture.blobs),
      "candidate_generator_recovery_invalid: recovery record predates "
      "generator-declared lineage ranks",
      context + " import of an unranked recovery record");
  const CandidateGeneratorProviderResult recovered =
      take(importCandidateGeneratorFinalizedWorkRecord(
          candidateGeneratorFinalizedWorkRecordSchemaVersion, record, runKey,
          workUnit, invocation.inputs, invocation.binding, fixture.store,
          fixture.blobs));
  require(slotOutputs(recovered, spatialCorrectionTraceOutputSlot) ==
              slotOutputs(result, spatialCorrectionTraceOutputSlot),
          context + " cold recovery changed the trace outputs");
  checkReplay(fixture, invocation, result, payloadFree, context);

  // Annealing adopts an empty policy slot; those handles cannot stand in
  // for a bound bundle at the provider or at publication.
  const SpatialInvocation annealing = shape(fixture.annealing, std::nullopt);
  const CandidateGeneratorAdoptedInputs empty =
      take(adoptCandidateGeneratorInputs(annealing.inputs, annealing.binding,
                                         fixture.store, fixture.blobs));
  requireFailure(invokeCandidateGenerator(invocation.inputs, invocation.binding,
                                          empty, fixture.store, fixture.blobs,
                                          CandidateGeneratorInvocationView{}),
                 "another input closure",
                 context + " empty policy handles for a bound bundle");
  requireFailure(publishCandidateGeneratorFinalizedWorkRecord(
                     runKey, workUnit, invocation.inputs, invocation.binding,
                     empty, result, fixture.store, fixture.blobs),
                 "another input closure",
                 context + " publication with empty policy handles");
  const CandidateGeneratorAdoptedInputs other =
      take(adoptCandidateGeneratorInputs(
          shape(learned, fixture.otherBundle).inputs, invocation.binding,
          fixture.store, fixture.blobs));
  requireFailure(invokeCandidateGenerator(invocation.inputs, invocation.binding,
                                          other, fixture.store, fixture.blobs,
                                          CandidateGeneratorInvocationView{}),
                 "another input closure",
                 context + " handles adopted for another bundle");
  return result;
}

/// A BlobStore whose copy of the bundle payload is corrupt.
BlobStore corruptPayload(const Fixture &fixture) {
  const evaluation::ModelParameterBundle root = take(
      evaluation::importModelParameterBundleRoot(fixture.bundle, fixture.store));
  const std::string directory = makeDirectory(fixture.work, "corrupt-blobs");
  llvm::SmallString<256> path(directory);
  llvm::sys::path::append(path,
                          llvm::toHex(root.payloadDigest().bytes(), true));
  std::error_code error;
  llvm::raw_fd_ostream stream(path, error);
  require(!error, "cannot write the corrupt payload");
  stream << "corrupt";
  return BlobStore(directory);
}

void checkBoundaryRefusals(const Fixture &fixture) {
  const BlobStore corrupt = corruptPayload(fixture);
  for (const bool rootComplete : {false, true}) {
    const InvocationShape shape =
        rootComplete ? rootCompleteShape(fixture) : directShape(fixture);
    const CandidateGeneratorInputSlotRef slot =
        rootComplete ? rootCompletePolicySlot : directPolicySlot;
    const auto invoke = [&](const SpatialInvocation &invocation,
                            const BlobStore &blobs) {
      return invokeCandidateGenerator(invocation.inputs, invocation.binding,
                                      fixture.store, blobs);
    };
    const std::string kind = rootComplete ? "kind 7" : "kind 0";
    const pnr::ResolvedPnrConfigView &learned =
        rootComplete ? fixture.learned : fixture.routedLearned;
    requireInvalidInput(invoke(shape(learned, std::nullopt), fixture.blobs),
                        slot, kind + " learned view with the empty binding");
    requireInvalidInput(
        invoke(shape(fixture.annealing, fixture.bundle), fixture.blobs), slot,
        kind + " annealing view with a bundle");
    requireFailure(
        invoke(shape(learned, fixture.wrongContract), fixture.blobs),
        "parameter contract", kind + " bundle for another contract");
    ArtifactRootReference missing = fixture.bundle;
    missing.artifact = take(
        ArtifactIdentity::fromBytes(std::vector<std::uint8_t>(32, 0)));
    requireFailure(invoke(shape(learned, missing), fixture.blobs),
                   "stored object is missing", kind + " missing bundle");
    requireFailure(invoke(shape(learned, fixture.bundle), corrupt), "blob",
                   kind + " corrupt bundle payload");
  }
}

std::uint64_t consumed(const CandidateGeneratorProviderResult &result,
                       std::uint32_t unit) {
  const CandidateGeneratorWorkUnitSummary &summary = result.workSummary[unit];
  require(summary.planned == summary.consumed,
          "an uninterrupted invocation left planned work unconsumed");
  return summary.consumed;
}

constexpr std::uint32_t seedAttemptUnit = 0;
constexpr std::uint32_t assignmentAttemptUnit = 1;
constexpr std::uint32_t correctionStepUnit = 9;

/// Under the exhaustive goal kind 7 ranks each TechMapping by its
/// ordinal-zero builtin seed and never transfers it: each learned restart
/// charges one seed attempt and no assignment attempt, so the only builtin
/// assignment work is the ranking seeds', one seed attempt per TechMapping.
/// The first-verified order builds no ranking seed.
void checkLearnedRanking(const Fixture &fixture) {
  const auto run = [&](const pnr::ResolvedPnrConfigView &view) {
    const SpatialInvocation invocation =
        rootCompleteShape(fixture)(view, fixture.bundle);
    const auto result = take(invokeCandidateGenerator(
        invocation.inputs, invocation.binding, fixture.store, fixture.blobs));
    const auto *incomplete =
        std::get_if<IncompleteCandidateGeneratorResult>(&result.outcome);
    require(!incomplete || incomplete->reason !=
                               CandidateGeneratorIncompleteReason::Unsupported,
            "kind 7 refused learned correction");
    return result;
  };
  const std::uint64_t techMappings = fixture.pairTechMappings.size();
  const std::uint64_t restarts =
      fixture.learned.policy().search.initializer.seedAttemptCount;
  const auto exhaustive = run(fixture.learned);
  requireBundleTraces(slotOutputs(exhaustive, spatialCorrectionTraceOutputSlot),
                      slotOutputs(exhaustive, CandidateGeneratorOutputSlotRef(0)),
                      fixture, fixture.pairTechMappings, "exhaustive kind 7");
  require(consumed(exhaustive, seedAttemptUnit) ==
              techMappings * (restarts + 1),
          "exhaustive kind 7 did not charge one ranking seed per TechMapping "
          "beside its learned restarts");
  require(consumed(exhaustive, assignmentAttemptUnit) > 0,
          "the ranking seeds charged no builtin assignment work");
  require(exhaustive.workSummary.size() ==
                  pnrCandidateGeneratorWorkUnits.size() &&
              pnrCandidateGeneratorWorkUnits[correctionStepUnit].spelling ==
                  "correction_step" &&
              consumed(exhaustive, correctionStepUnit) > 0,
          "learned kind 7 charged no correction step");
  const auto firstVerifiedResult = run(firstVerified(fixture.learned));
  require(firstVerifiedResult.workSummary[assignmentAttemptUnit].consumed == 0,
          "the first-verified order built a ranking seed");
  checkInterruptedTraversal(fixture, fixture.learned, exhaustive, false,
                            "exhaustive kind 7");
  checkInterruptedTraversal(fixture, firstVerified(fixture.learned),
                            firstVerifiedResult, true, "first-verified kind 7");
}

/// An interruption is never an execution failure. A stop observed at any
/// point of an exhaustive kind 7 invocation, including while it builds its
/// ranking seeds, is CancelledOrTimeout under learned correction and under
/// the public Annealing shape. A kind 0 stop observed during Spatial Input
/// Admission holds neither a trace nor an output, so its record is recovered
/// cold rather than replayed.
void checkInterruptions(const Fixture &fixture) {
  const ExecutionResourceBudget serial{1, std::nullopt};
  bool rankingInterrupted = false;
  for (const bool learned : {true, false}) {
    const auto inputs = take(bindRootCompleteSpatialPnrCandidateGeneratorInputs(
        fixture.pairTechMappings, fixture.pairFabric, fixture.pairTiming,
        learned ? std::optional(fixture.bundle) : std::nullopt));
    const auto binding =
        take(resolveRootCompleteSpatialPnrCandidateGeneratorBinding(
            learned ? fixture.learned : fixture.annealing));
    for (std::uint64_t limit = 0; limit != 48; ++limit) {
      const CountedStop stop{limit};
      const auto result = take(invokeCandidateGenerator(
          inputs, binding, fixture.store, fixture.blobs,
          CandidateGeneratorInvocationView(stop.view(), {}, serial)));
      const auto *incomplete =
          std::get_if<IncompleteCandidateGeneratorResult>(&result.outcome);
      require(!incomplete ||
                  incomplete->reason !=
                      CandidateGeneratorIncompleteReason::ExecutionFailed,
              "an interrupted kind 7 invocation was an execution failure");
      // Every learned kind 7 record replays, traces or not.
      if (learned)
        (void)replayedResult(
            replayCandidateGeneratorInvocation(inputs, binding, result,
                                               fixture.store, fixture.blobs),
            "an interrupted learned kind 7 record");
      const auto &seeds = result.workSummary[seedAttemptUnit];
      if (seeds.planned != seeds.consumed) {
        require(incomplete &&
                    incomplete->reason ==
                        CandidateGeneratorIncompleteReason::CancelledOrTimeout,
                "an interrupted ranking seed was not CancelledOrTimeout");
        rankingInterrupted = true;
      }
    }
  }
  require(rankingInterrupted, "no stop point interrupted a ranking seed");

  const SpatialInvocation direct =
      directShape(fixture)(fixture.routedLearned, fixture.bundle);
  const ExecutionControlView stop(nullptr, stopped);
  const auto admission = take(invokeCandidateGenerator(
      direct.inputs, direct.binding, fixture.store, fixture.blobs,
      CandidateGeneratorInvocationView(stop, {})));
  const auto *incomplete =
      std::get_if<IncompleteCandidateGeneratorResult>(&admission.outcome);
  require(incomplete &&
              incomplete->reason ==
                  CandidateGeneratorIncompleteReason::CancelledOrTimeout &&
              slotOutputs(admission, spatialCorrectionTraceOutputSlot).empty() &&
              slotOutputs(admission, CandidateGeneratorOutputSlotRef(0))
                  .empty(),
          "a kind 0 stop at Input Admission held a trace or an output");
  require(!take(replayCandidateGeneratorInvocation(direct.inputs,
                                                   direct.binding, admission,
                                                   fixture.store, fixture.blobs))
               .has_value(),
          "a record without traces or outputs was replayed");
}

/// A frozen problem that fails the policy contract's static observation
/// checks makes the whole kind 7 invocation Unsupported before ranking or
/// search under either completion goal: no work and no trace.
void checkStaticObservationChecks(const Fixture &fixture) {
  for (const pnr::ResolvedPnrConfigView &view :
       {fixture.learned, firstVerified(fixture.learned)}) {
    const auto inputs = take(bindRootCompleteSpatialPnrCandidateGeneratorInputs(
        {fixture.wide.techMapping}, fixture.wide.fabric, fixture.wide.timing,
        fixture.bundle));
    const auto binding =
        take(resolveRootCompleteSpatialPnrCandidateGeneratorBinding(view));
    const auto result = take(
        invokeCandidateGenerator(inputs, binding, fixture.store, fixture.blobs));
    (void)replayedResult(
        replayCandidateGeneratorInvocation(inputs, binding, result,
                                           fixture.store, fixture.blobs),
        "a kind 7 record refused by its static observation checks");
    const auto *incomplete =
        std::get_if<IncompleteCandidateGeneratorResult>(&result.outcome);
    require(incomplete && incomplete->reason ==
                              CandidateGeneratorIncompleteReason::Unsupported,
            "an unrepresentable observation did not make kind 7 Unsupported");
    require(llvm::all_of(result.workSummary,
                         [](const auto &unit) {
                           return unit.planned == 0 && unit.consumed == 0;
                         }) &&
                slotOutputs(result, spatialCorrectionTraceOutputSlot).empty(),
            "kind 7 ranked or searched before its static observation checks");
  }
}

/// A kind 0 node on the routed problem: learned correction with the
/// bundle, or Annealing with the empty policy binding.
GeneratePlanNodeDefinition
directNode(const Fixture &fixture, const ArtifactRootReference &bundle,
           bool learned = true) {
  const Problem &routed = fixture.routed;
  const pnr::ResolvedPnrConfigView &view =
      learned ? fixture.routedLearned : fixture.annealing;
  return {spatialPnrCandidateGeneratorDescriptor().reference(),
          {ExactPlanArtifacts{{routed.dataflow}},
           ExactPlanArtifacts{{routed.techMapping}},
           ExactPlanArtifacts{{routed.fabric}},
           ExactPlanArtifacts{{routed.timing}},
           ExactPlanArtifacts{{routed.constraints}},
           ExactPlanArtifacts{learned ? std::vector{bundle}
                                      : std::vector<ArtifactRootReference>{}}},
          view.canonicalViewBytes().vec(),
          view.digest()};
}

GeneratePlanNodeDefinition
rootCompleteNode(const Fixture &fixture, const ArtifactRootReference &bundle,
                 const pnr::ResolvedPnrConfigView &view) {
  return {rootCompleteSpatialPnrCandidateGeneratorDescriptor().reference(),
          {ExactPlanArtifacts{fixture.pairTechMappings},
           ExactPlanArtifacts{{fixture.pairFabric}},
           ExactPlanArtifacts{{fixture.pairTiming}},
           ExactPlanArtifacts{{bundle}}},
          view.canonicalViewBytes().vec(),
          view.digest()};
}

struct PlanRun final {
  ResolvedConfig resolved;
  ResolvedDseConfigView view;
  DseRunClosure closure;
};

PlanRun spatialPlan(const Fixture &fixture,
                    std::vector<DsePlanNodeDefinition> nodes,
                    const ArtifactRootReference &bundle) {
  ResolvedConfig resolved = defaultResolvedConfig();
  resolved.dse.planNodes = std::move(nodes);
  (void)take(fixture.store.put(ResolvedConfig::artifactSchema,
                               canonicalResolvedConfigBytes(resolved)));
  ResolvedDseConfigView view = take(projectResolvedDseConfigView(resolved));
  const Problem &routed = fixture.routed;
  std::vector<ArtifactRootReference> inputs = {
      routed.dataflow, routed.techMapping, routed.fabric, routed.timing,
      routed.constraints, fixture.pairFabric, fixture.pairTiming, bundle};
  inputs.insert(inputs.end(), fixture.pairTechMappings.begin(),
                fixture.pairTechMappings.end());
  DseRunClosure closure = take(DseRunClosure::get(
      take(DseProducerSemanticBuildIdentity::get(
          "loom.test.correction_policy_dse.v1")),
      inputs, resolved, {}, fixture.store));
  return {std::move(resolved), std::move(view), std::move(closure)};
}

/// Kind 0, kind 7 under the first-verified and the exhaustive goals, and an
/// Annealing kind 0, whose record carries no replayable decisions.
PlanRun bothKinds(const Fixture &fixture, const ArtifactRootReference &bundle) {
  return spatialPlan(
      fixture,
      {directNode(fixture, bundle),
       rootCompleteNode(fixture, bundle, firstVerified(fixture.learned)),
       rootCompleteNode(fixture, bundle, fixture.learned),
       directNode(fixture, bundle, false)},
      bundle);
}

constexpr std::size_t planNodeCount = 4;
constexpr std::uint64_t annealingPlanNode = 3;

/// Every Generate record of one plan result in plan-node order, with its
/// work summary.
std::vector<std::pair<GenerateInvocationRecord, GenerateInvocationWorkSummary>>
planRecords(const DsePlanExecutionResult &result) {
  const auto records = projectDsePlanGenerateInvocationRecords(result);
  std::vector<std::pair<GenerateInvocationRecord, GenerateInvocationWorkSummary>>
      rows;
  for (const auto [record, work] : llvm::zip_equal(
           records.completed(), records.completedWorkSummaries()))
    rows.emplace_back(record, work);
  for (const auto [record, work] : llvm::zip_equal(
           records.incomplete(), records.incompleteWorkSummaries()))
    rows.emplace_back(record, work);
  llvm::sort(rows, [](const auto &lhs, const auto &rhs) {
    return lhs.first.planNodeOrdinal < rhs.first.planNodeOrdinal;
  });
  return rows;
}

/// The plan's records as JSON: outcome, every output slot, and work.
llvm::json::Array recordsJson(const DsePlanExecutionResult &result) {
  llvm::json::Array rows;
  for (const auto &[record, work] : planRecords(result)) {
    llvm::json::Array slots;
    for (const CandidateGeneratorOutputBinding &binding : record.outputBindings) {
      llvm::json::Array artifacts;
      for (const ArtifactRootReference &artifact : binding.artifacts)
        artifacts.push_back(llvm::toHex(artifact.artifact.bytes(), true));
      slots.push_back(std::move(artifacts));
    }
    llvm::json::Array units;
    for (const CandidateGeneratorWorkUnitSummary &unit : work.units)
      units.push_back(llvm::json::Array{unit.planned, unit.consumed});
    rows.push_back(llvm::json::Object{
        {"plan_node", record.planNodeOrdinal},
        {"incomplete_reason",
         record.incompleteReason
             ? llvm::json::Value(candidateGeneratorIncompleteReasonSpelling(
                                     *record.incompleteReason)
                                     .str())
             : llvm::json::Value(nullptr)},
        {"outputs", std::move(slots)},
        {"work", std::move(units)}});
  }
  return rows;
}

/// Lineage replay of the recorded journal: every invocation replays
/// from its recorded traces against `blobs`.
llvm::json::Array replayJournal(const Fixture &fixture, const PlanRun &run,
                                llvm::StringRef journalRoot,
                                const BlobStore &blobs) {
  const ExecutionJournal journal =
      take(openExecutionJournal(journalRoot, run.closure, run.view));
  return recordsJson(take(
      replayDsePlanJournal(run.view, run.closure, journal, fixture.store, blobs)));
}

std::string journalDirectory(const Fixture &fixture) {
  llvm::SmallString<256> path(fixture.work);
  llvm::sys::path::append(path, "journal");
  return path.str().str();
}

std::string liveRecordsPath(const Fixture &fixture) {
  llvm::SmallString<256> path(fixture.work);
  llvm::sys::path::append(path, "live-records.json");
  return path.str().str();
}

/// Plan identity records the bound bundle; the executor publishes each
/// node's traces under exact 3.5 work keys and recovers them cold from its
/// finalized-work records; a Manifest round-trips the 3.5 records; and
/// plan admission refuses a bound on a Complete trace output.
void checkPlanExecution(const Fixture &fixture) {
  const PlanRun run = bothKinds(fixture, fixture.bundle);
  const PlanRun other = bothKinds(fixture, fixture.otherBundle);
  require(run.view.digest() != other.view.digest() &&
              resolvedConfigIdentity(run.resolved) !=
                  resolvedConfigIdentity(other.resolved),
          "resolved plan identity does not record the bound bundle");
  require(bothKinds(fixture, fixture.bundle).view.digest() == run.view.digest(),
          "resolved plan identity is not deterministic");

  const std::string journalRoot = journalDirectory(fixture);
  (void)makeDirectory(fixture.work, "journal");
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
  require(invocations.size() == planNodeCount,
          "plan did not execute every Spatial generator node");
  require(llvm::any_of(records.completed(),
                       [](const GenerateInvocationRecord &record) {
                         return record.planNodeOrdinal == 0 &&
                                !record.outputBindings[0].artifacts.empty();
                       }),
          "kind 0 plan node finalized no SpatialMapping");
  for (const auto &[record, work] : planRecords(live))
    require(work.units.size() == pnrCandidateGeneratorWorkUnits.size() &&
                (record.planNodeOrdinal != annealingPlanNode ||
                 (work.units[correctionStepUnit].planned == 0 &&
                  work.units[correctionStepUnit].consumed == 0)),
            "a plan node misreported its correction-step work row");
  for (const GenerateInvocationRecord &invocation : invocations) {
    require(invocation.generatorBinding.descriptorRef().descriptorSchema() ==
                candidateGeneratorDescriptorSchema,
            "plan executed a descriptor outside registry 3.5");
    require(invocation.outputBindings.size() == 2,
            "invocation lacks its trace output slot");
    if (invocation.planNodeOrdinal == annealingPlanNode) {
      require(invocation.outputBindings[1].artifacts.empty(),
              "the Annealing plan node published a correction trace");
      continue;
    }
    const std::vector<ArtifactRootReference> traced =
        invocation.planNodeOrdinal == 0
            ? std::vector{fixture.routed.techMapping}
            : fixture.pairTechMappings;
    requireBundleTraces(invocation.outputBindings[1].artifacts,
                        invocation.outputBindings[0].artifacts, fixture, traced,
                        "plan node " +
                            std::to_string(invocation.planNodeOrdinal));
  }
  const auto terminal = take(journal.workUnits());
  require(terminal.size() == planNodeCount &&
              llvm::all_of(
                  terminal,
                  [](const auto &record) {
                    return record.finalizedWorkRecord.has_value() &&
                           record.key.descriptor().ownerRegistryIdentity() ==
                               candidateGeneratorDescriptorSchema.identity &&
                           record.key.descriptor().ownerRegistryVersion() ==
                               candidateGeneratorDescriptorSchema.version;
                  }),
          "journal work keys lost the 3.5 descriptor version or record");

  // Lineage replay of the journal needs only the finalized-work records:
  // without the bundle payload, it reproduces every record, work included.
  const BlobStore recordsOnly(makeDirectory(fixture.work, "replay-blobs"));
  for (const auto &record : terminal)
    (void)take(recordsOnly.put(
        take(fixture.blobs.get(record.finalizedWorkRecord->payloadDigest))));
  const llvm::json::Array liveRecords = recordsJson(live);
  require(replayJournal(fixture, run, journalRoot, recordsOnly) == liveRecords,
          "journal replay did not reproduce the recorded plan");
  {
    std::error_code error;
    llvm::raw_fd_ostream stream(liveRecordsPath(fixture), error);
    require(!error, "cannot write the live records");
    stream << llvm::json::Value(llvm::json::Array(liveRecords)) << '\n';
  }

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
                "cold recovery changed an invocation's outputs");
  };
  sameOutputs(recoveredRecords.completed(), records.completed());
  sameOutputs(recoveredRecords.incomplete(), records.incomplete());

  // Without the payload, cold recovery fails at the bundle importer.
  const BlobStore payloadFree(makeDirectory(fixture.work, "recovery-blobs"));
  for (const auto &record : terminal)
    (void)take(payloadFree.put(
        take(fixture.blobs.get(record.finalizedWorkRecord->payloadDigest))));
  ExecutionJournal withoutPayload =
      take(openExecutionJournal(journalRoot, run.closure, run.view));
  requireFailure(resumeDsePlan(run.view, run.closure, withoutPayload,
                               scheduler, policy, fixture.store, payloadFree,
                               InvocationManifestRetention::Release),
                 "blob_store_missing",
                 "cold recovery without the bundle payload");

  // A Manifest adopts back with its exact 3.5 records.
  const PlanRun single = spatialPlan(
      fixture, {directNode(fixture, fixture.bundle)}, fixture.bundle);
  DsePlanExecutionOutcome completed =
      take(executeDsePlan(single.view, fixture.store, fixture.blobs));
  const auto *closed = std::get_if<CompletedDsePlanExecution>(&completed);
  require(closed != nullptr, "single kind 0 plan did not complete");
  const std::vector<ArtifactRootReference> selected =
      closed->resolve(PlanOutputRef{0, 0}).vec();
  const auto manifestRecords =
      takeDsePlanGenerateInvocationRecords(std::move(completed));
  const InvocationManifest manifest = take(InvocationManifest::get(
      single.closure, 0, std::nullopt, single.resolved, manifestRecords,
      InvocationCompletedSelection{selected, {}}, fixture.store,
      fixture.blobs));
  const InvocationManifest adopted = take(adoptInvocationManifest(
      manifest.canonicalBytes(), single.resolved, fixture.store, fixture.blobs));
  require(
      adopted.canonicalBytes() == manifest.canonicalBytes() &&
          adopted.generateRecords().size() == 1 &&
          adopted.generateRecords()
                  .front()
                  .invocation.generatorBinding.descriptorRef()
                  .descriptorSchema() == candidateGeneratorDescriptorSchema &&
          adopted.generateRecords()
                  .front()
                  .invocation.outputBindings[1]
                  .artifacts ==
              manifestRecords.completed().front().outputBindings[1].artifacts,
      "Manifest did not round-trip its exact 3.5 records");

  // A bounded join over the Complete trace output is refused at admission.
  GeneratePlanNodeDefinition consumer = directNode(fixture, fixture.bundle);
  consumer.inputBindings[0] = BoundedPlanOutputJoin{{PlanOutputRef{0, 1}}, 1};
  ResolvedConfig bounded = defaultResolvedConfig();
  bounded.dse.planNodes = {
      rootCompleteNode(fixture, fixture.bundle, firstVerified(fixture.learned)),
      consumer};
  auto refused = projectResolvedDseConfigView(bounded);
  require(!refused, "plan admission accepted a bounded trace output");
  bool typed = false;
  llvm::Error rest = llvm::handleErrors(
      refused.takeError(), [&](const DsePlanCompleteOutputBounded &error) {
        typed = error.output() == PlanOutputRef{0, 1};
      });
  require(typed && !rest, "bounded trace output lost its typed refusal: " +
                              llvm::toString(std::move(rest)));
}

} // namespace

int main(int argc, char **argv) {
  // `replay` replays the journal a learned run recorded in <work>, with no
  // policy runtime, and compares it with that run's records.
  const bool replayMode = argc == 6 && llvm::StringRef(argv[1]) == "replay";
  if (argc != 5 && !replayMode)
    fail("usage: loom-correction-policy-dse-test [replay] <artifact-store> "
         "<blob-store> <fixture.json> <work>");
  char **args = argv + (replayMode ? 2 : 1);
  auto buffer = llvm::MemoryBuffer::getFile(args[2]);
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
  const Problem crossbar = problem(member(*object, "crossbar"));
  const Problem smallCrossbar = problem(member(*object, "small_crossbar"));
  require(crossbar.fabric == smallCrossbar.fabric &&
              crossbar.timing == smallCrossbar.timing &&
              crossbar.techMapping != smallCrossbar.techMapping,
          "the crossbar rows do not share one Fabric");
  Fixture fixture{
      ArtifactStore(args[0]),
      BlobStore(args[1]),
      args[3],
      problem(member(routed, "problem")),
      config(member(routed, "config")),
      canonical({crossbar.techMapping, smallCrossbar.techMapping}),
      crossbar.fabric,
      crossbar.timing,
      config(member(*object, "config")),
      config(member(*object, "counterpart")),
      bundleReference(text(bundles, "valid")),
      bundleReference(text(bundles, "other")),
      bundleReference(text(bundles, "wrong")),
      problem(member(*object, "wide")),
  };
  requireSuccess(registerSpatialPnrCandidateGenerator());
  requireSuccess(registerRootCompleteSpatialPnrCandidateGenerator());
  if (replayMode) {
    auto recorded = llvm::MemoryBuffer::getFile(liveRecordsPath(fixture));
    require(static_cast<bool>(recorded), "cannot read the live records");
    const llvm::json::Value live =
        take(llvm::json::parse((*recorded)->getBuffer()));
    const llvm::json::Array replayed =
        replayJournal(fixture, bothKinds(fixture, fixture.bundle),
                      journalDirectory(fixture), fixture.blobs);
    llvm::outs() << llvm::json::Value(llvm::json::Array(replayed)) << '\n';
    require(llvm::json::Value(llvm::json::Array(replayed)) == live,
            "offline journal replay did not reproduce the recorded plan");
    llvm::outs() << "offline journal replay reproduced " << replayed.size()
                 << " invocations\n";
    return EXIT_SUCCESS;
  }
  for (const CandidateGeneratorDescriptor *descriptor :
       {&spatialPnrCandidateGeneratorDescriptor(),
        &rootCompleteSpatialPnrCandidateGeneratorDescriptor()})
    require(findCandidateGeneratorDescriptor(descriptor->kind) == descriptor &&
                descriptor->reference().descriptorSchema().version ==
                    SchemaVersion{3, 5} &&
                descriptor->workUnits.size() == 10,
            "the public registry does not hold the 3.5 Spatial shapes");

  checkBoundaryRefusals(fixture);
  const CandidateGeneratorProviderResult direct = checkSingleBoundaryImport(
      fixture, directShape(fixture), fixture.routedLearned,
      {fixture.routed.techMapping}, 1, "kind-0");
  const CandidateGeneratorProviderResult rootComplete =
      checkSingleBoundaryImport(fixture, rootCompleteShape(fixture),
                                firstVerified(fixture.learned),
                                fixture.pairTechMappings, 0, "kind-7");
  // A kind 7 record holding a SpatialMapping its traces never produced.
  {
    const SpatialInvocation invocation = rootCompleteShape(fixture)(
        firstVerified(fixture.learned), fixture.bundle);
    std::vector<ArtifactRootReference> foreign =
        slotOutputs(rootComplete, CandidateGeneratorOutputSlotRef(0));
    foreign.push_back(
        slotOutputs(direct, CandidateGeneratorOutputSlotRef(0)).front());
    llvm::sort(foreign, artifactRootReferenceLess);
    requireReplayFailure(
        replayCandidateGeneratorInvocation(
            invocation.inputs, invocation.binding,
            withSlot(rootComplete, CandidateGeneratorOutputSlotRef(0), foreign),
            fixture.store, fixture.blobs),
        ReplayFailure::Internal, "kind 7 record with a foreign SpatialMapping");
  }
  checkLearnedRanking(fixture);
  checkInterruptions(fixture);
  checkStaticObservationChecks(fixture);
  checkPlanExecution(fixture);
  llvm::outs()
      << "registry 3.5 Spatial generators passed bundle handoff, traces, "
         "learned ranking, static checks, plan identity, cold "
         "recovery, and lineage replay\n";
  return EXIT_SUCCESS;
}
