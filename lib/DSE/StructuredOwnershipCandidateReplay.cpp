#include "StructuredOwnershipInvocationState.h"

#include "Common/ArtifactStore.h"
#include "Evaluation/Models/CanonicalDataflowFunctional.h"
#include "Evaluation/Models/StructuredProgramFunctional.h"
#include "Frontend/IR/StructuredProgramArtifact.h"

#include "llvm/ADT/STLExtras.h"

#include <functional>
#include <utility>

namespace loom::dse {
namespace {

using detail::ArtifactReferenceSet;
using detail::CanonicalDerivationIndex;
using detail::CanonicalDerivationKey;
using detail::EvaluationTimer;
using detail::invalidOwnershipInvocation;

struct StaticGraphLaunchLineage final {
  dataflow::StaticGraphLaunchRef parent;
  dataflow::StaticGraphLaunchRef child;

  bool operator==(const StaticGraphLaunchLineage &other) const {
    return parent == other.parent && child == other.child;
  }
};

struct DataflowRewriteLineageEdge final {
  DataflowRewriteDerivation derivation;
  std::vector<StaticGraphLaunchLineage> staticGraphLaunches;

  bool operator==(const DataflowRewriteLineageEdge &other) const {
    return derivation == other.derivation &&
           staticGraphLaunches == other.staticGraphLaunches;
  }
};

} // namespace

class detail::StructuredOwnershipDataflowLineageIndex::Impl final {
public:
  std::map<ArtifactRootReference, ArtifactRootReference,
           decltype(&artifactRootReferenceLess)>
      roots{&artifactRootReferenceLess};
  CanonicalDerivationIndex<DataflowRewriteLineageEdge> lineage;
  ArtifactReferenceSet nodes;
};

detail::StructuredOwnershipDataflowLineageIndex::
    StructuredOwnershipDataflowLineageIndex()
    : impl_(std::make_unique<Impl>()) {}

detail::StructuredOwnershipDataflowLineageIndex::
    ~StructuredOwnershipDataflowLineageIndex() = default;

bool detail::StructuredOwnershipDataflowLineageIndex::empty() const {
  return impl_->roots.empty();
}

llvm::Error detail::StructuredOwnershipDataflowLineageIndex::recordRoot(
    const ArtifactRootReference &structuredParent,
    const ArtifactRootReference &dataflowRoot) {
  if (structuredParent.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      structuredParent.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      dataflowRoot.schemaIdentity !=
          dataflow::canonicalDataflowSchema.identity ||
      dataflowRoot.schemaVersion != dataflow::canonicalDataflowSchema.version)
    return invalidOwnershipInvocation("Dataflow root has a foreign Artifact schema");
  auto [root, inserted] =
      impl_->roots.try_emplace(structuredParent, dataflowRoot);
  if (!inserted && root->second != dataflowRoot)
    return invalidOwnershipInvocation("Structured parent changed its Canonical Dataflow root");
  impl_->nodes.insert(dataflowRoot);
  return llvm::Error::success();
}

llvm::Expected<ArtifactRootReference>
detail::StructuredOwnershipDataflowLineageIndex::root(
    const ArtifactRootReference &structuredParent) const {
  auto root = impl_->roots.find(structuredParent);
  if (root == impl_->roots.end())
    return invalidOwnershipInvocation("Structured parent has no Canonical Dataflow root");
  return root->second;
}

llvm::Error detail::StructuredOwnershipDataflowLineageIndex::recordDecision(
    const ArtifactRootReference &parent, const ArtifactRootReference &child,
    const dataflow::DataflowRewriteDecision &decision,
    llvm::ArrayRef<dataflow::StaticGraphLaunchRef> parentLaunches,
    llvm::ArrayRef<dataflow::StaticGraphLaunchRef> childLaunches) {
  if (parent.schemaIdentity != dataflow::canonicalDataflowSchema.identity ||
      parent.schemaVersion != dataflow::canonicalDataflowSchema.version ||
      child.schemaIdentity != dataflow::canonicalDataflowSchema.identity ||
      child.schemaVersion != dataflow::canonicalDataflowSchema.version)
    return invalidOwnershipInvocation("Dataflow rewrite lineage contains a foreign reference");
  if (impl_->nodes.find(parent) == impl_->nodes.end())
    return invalidOwnershipInvocation("Dataflow rewrite parent is outside the prepared lineage");
  if (parent == child)
    return invalidOwnershipInvocation("Dataflow rewrite cannot derive a candidate from itself");
  if (parentLaunches.size() != childLaunches.size())
    return invalidOwnershipInvocation("Dataflow rewrite changed tracked launch cardinality");
  std::vector<StaticGraphLaunchLineage> launches;
  launches.reserve(parentLaunches.size());
  for (auto [parentLaunch, childLaunch] :
       llvm::zip_equal(parentLaunches, childLaunches)) {
    if (parentLaunch.artifact != parent.artifact ||
        childLaunch.artifact != child.artifact)
      return invalidOwnershipInvocation("Dataflow rewrite launch lineage has a foreign owner");
    launches.push_back({parentLaunch, childLaunch});
  }
  auto payload = dataflow::encodeDataflowRewriteDecision(decision);
  if (!payload)
    return payload.takeError();
  DataflowRewriteDerivation derivation{parent, child, decision};
  DataflowRewriteLineageEdge edge{derivation, std::move(launches)};
  auto [lineage, inserted] = impl_->lineage[child].try_emplace(
      CanonicalDerivationKey{parent, std::move(*payload)}, edge);
  if (!inserted && !(lineage->second == edge))
    return invalidOwnershipInvocation("Dataflow lineage key has conflicting decisions");
  impl_->nodes.insert(child);
  return llvm::Error::success();
}

llvm::Expected<std::optional<std::vector<DataflowRewriteDerivation>>>
detail::StructuredOwnershipDataflowLineageIndex::tryResolve(
    const ArtifactRootReference &structuredParent,
    const ArtifactRootReference &candidate) const {
  auto root = impl_->roots.find(structuredParent);
  if (root == impl_->roots.end())
    return invalidOwnershipInvocation("Structured parent has no Canonical Dataflow root");
  if (impl_->nodes.find(candidate) == impl_->nodes.end())
    return std::optional<std::vector<DataflowRewriteDerivation>>{};

  std::vector<DataflowRewriteDerivation> result;
  enum class VisitState { Visiting, DeadEnd, ReachesRoot };
  std::map<ArtifactRootReference, VisitState,
           decltype(&artifactRootReferenceLess)>
      states(&artifactRootReferenceLess);
  std::function<llvm::Expected<bool>(const ArtifactRootReference &)> visit =
      [&](const ArtifactRootReference &reference) -> llvm::Expected<bool> {
    if (reference == root->second)
      return true;
    auto state = states.find(reference);
    if (state != states.end()) {
      if (state->second == VisitState::Visiting)
        return invalidOwnershipInvocation("Dataflow candidate lineage contains a cycle");
      return state->second == VisitState::ReachesRoot;
    }
    auto edges = impl_->lineage.find(reference);
    if (edges == impl_->lineage.end()) {
      states.try_emplace(reference, VisitState::DeadEnd);
      return false;
    }
    states.try_emplace(reference, VisitState::Visiting);
    bool reachesRoot = false;
    for (const auto &entry : edges->second) {
      const DataflowRewriteDerivation &edge = entry.second.derivation;
      auto reaches = visit(edge.parent);
      if (!reaches)
        return reaches.takeError();
      if (!*reaches)
        continue;
      reachesRoot = true;
      result.push_back(edge);
    }
    states.find(reference)->second =
        reachesRoot ? VisitState::ReachesRoot : VisitState::DeadEnd;
    return reachesRoot;
  };
  auto reaches = visit(candidate);
  if (!reaches)
    return reaches.takeError();
  if (!*reaches)
    return std::optional<std::vector<DataflowRewriteDerivation>>{};
  llvm::sort(result, [](const DataflowRewriteDerivation &lhs,
                        const DataflowRewriteDerivation &rhs) {
    if (artifactRootReferenceLess(lhs.parent, rhs.parent))
      return true;
    if (artifactRootReferenceLess(rhs.parent, lhs.parent))
      return false;
    if (artifactRootReferenceLess(lhs.child, rhs.child))
      return true;
    if (artifactRootReferenceLess(rhs.child, lhs.child))
      return false;
    return dataflow::dataflowRewriteDecisionLess(lhs.decision, rhs.decision);
  });
  return std::optional<std::vector<DataflowRewriteDerivation>>(
      std::move(result));
}

llvm::Expected<dataflow::StaticGraphLaunchRef>
detail::StructuredOwnershipDataflowLineageIndex::projectStaticGraphLaunch(
    const ArtifactRootReference &structuredParent,
    const ArtifactRootReference &candidate,
    dataflow::StaticGraphLaunchRef rootLaunch) const {
  auto root = impl_->roots.find(structuredParent);
  if (root == impl_->roots.end())
    return invalidOwnershipInvocation("Structured parent has no Canonical Dataflow root");
  if (rootLaunch.artifact != root->second.artifact)
    return invalidOwnershipInvocation("Dataflow root launch has a foreign artifact owner");

  ArtifactReferenceSet visiting;
  std::function<llvm::Expected<std::optional<dataflow::StaticGraphLaunchRef>>(
      const ArtifactRootReference &)>
      visit = [&](const ArtifactRootReference &reference)
      -> llvm::Expected<std::optional<dataflow::StaticGraphLaunchRef>> {
    if (reference == root->second)
      return std::optional<dataflow::StaticGraphLaunchRef>(rootLaunch);
    if (!visiting.insert(reference).second)
      return invalidOwnershipInvocation("Dataflow launch lineage contains a cycle");
    auto edges = impl_->lineage.find(reference);
    if (edges == impl_->lineage.end()) {
      visiting.erase(reference);
      return std::optional<dataflow::StaticGraphLaunchRef>{};
    }

    std::optional<dataflow::StaticGraphLaunchRef> projected;
    for (const auto &entry : edges->second) {
      const DataflowRewriteLineageEdge &edge = entry.second;
      auto parentLaunch = visit(edge.derivation.parent);
      if (!parentLaunch)
        return parentLaunch.takeError();
      if (!*parentLaunch)
        continue;
      auto mapped = llvm::find_if(edge.staticGraphLaunches,
                                  [&](const StaticGraphLaunchLineage &lineage) {
                                    return lineage.parent == **parentLaunch;
                                  });
      if (mapped == edge.staticGraphLaunches.end())
        return invalidOwnershipInvocation("Dataflow rewrite omitted a tracked graph launch");
      if (projected && *projected != mapped->child)
        return invalidOwnershipInvocation("Dataflow rewrite paths disagree on graph launch");
      projected = mapped->child;
    }
    visiting.erase(reference);
    return projected;
  };

  auto projected = visit(candidate);
  if (!projected)
    return projected.takeError();
  if (!*projected)
    return invalidOwnershipInvocation("Dataflow candidate does not descend from its exact D0");
  if ((*projected)->artifact != candidate.artifact)
    return invalidOwnershipInvocation("Dataflow projected launch has the wrong child owner");
  return **projected;
}

llvm::Expected<StructuredOwnershipInvocation::Impl::ResolvedLineage>
StructuredOwnershipInvocation::Impl::resolveLineage(const ArtifactRootReference &candidate) const {
  ResolvedLineage result;
  ArtifactReferenceSet visiting;
  ArtifactReferenceSet visited;
  std::function<llvm::Error(const ArtifactRootReference &)> visit =
      [&](const ArtifactRootReference &reference) -> llvm::Error {
    if (visited.find(reference) != visited.end())
      return llvm::Error::success();
    if (!visiting.insert(reference).second)
      return invalidOwnershipInvocation("Structured candidate lineage contains a cycle");
    auto ownershipEdges = ownershipLineage.find(reference);
    if (ownershipEdges != ownershipLineage.end())
      for (const auto &entry : ownershipEdges->second)
        result.ownership.push_back(entry.second);
    auto memoryEdges = memoryCommunicationLineage.find(reference);
    if (memoryEdges != memoryCommunicationLineage.end()) {
      for (const auto &entry : memoryEdges->second) {
        const StructuredMemoryCommunicationDerivation &edge = entry.second;
        if (llvm::Error error = visit(edge.parent))
          return error;
        result.memoryCommunication.push_back(edge);
      }
    }
    auto edges = scheduleLineage.find(reference);
    if (edges != scheduleLineage.end()) {
      for (const auto &entry : edges->second) {
        const StructuredScheduleDerivation &edge = entry.second;
        if (llvm::Error error = visit(edge.parent))
          return error;
        result.schedule.push_back(edge);
      }
    }
    auto executionEdges = executionShapeLineage.find(reference);
    auto accuracyEdges = specialMathAccuracyLineage.find(reference);
    auto mechanicalParent = specialMathMechanicalParents.find(reference);
    if (mechanicalParent != specialMathMechanicalParents.end())
      if (llvm::Error error = visit(mechanicalParent->second))
        return error;
    if (accuracyEdges != specialMathAccuracyLineage.end()) {
      for (const auto &entry : accuracyEdges->second) {
        const StructuredSpecialMathAccuracyDerivation &edge = entry.second;
        if (llvm::Error error = visit(edge.parent))
          return error;
        result.specialMathAccuracy.push_back(edge);
      }
    }
    if (executionEdges != executionShapeLineage.end()) {
      for (const auto &entry : executionEdges->second) {
        const StructuredExecutionShapeDerivation &edge = entry.second;
        if (llvm::Error error = visit(edge.parent))
          return error;
        result.executionShape.push_back(edge);
      }
    }
    visiting.erase(reference);
    visited.insert(reference);
    return llvm::Error::success();
  };
  if (llvm::Error error = visit(candidate))
    return error;
  if (result.ownership.empty())
    return invalidOwnershipInvocation("Structured candidate has no Ownership lineage");
  return result;
}

llvm::Expected<std::optional<std::vector<DataflowRewriteDerivation>>>
StructuredOwnershipInvocation::Impl::tryResolveDataflowLineage(const ArtifactRootReference &structuredParent,
                          const ArtifactRootReference &candidate) const {
  return dataflowLineage.tryResolve(structuredParent, candidate);
}

llvm::Expected<std::vector<DataflowRewriteDerivation>>
StructuredOwnershipInvocation::Impl::resolveDataflowLineage(const ArtifactRootReference &structuredParent,
                       const ArtifactRootReference &candidate) const {
  auto result = tryResolveDataflowLineage(structuredParent, candidate);
  if (!result)
    return result.takeError();
  if (!*result)
    return invalidOwnershipInvocation("Dataflow candidate does not descend from its exact D0");
  return std::move(**result);
}

llvm::Error
StructuredOwnershipInvocation::ensureSelectedCandidateFunctionalReplay(
    const ArtifactRootReference &candidate, const ArtifactStore &store) {
  if (!impl_->generationParentReference || !impl_->workloadReference ||
      !impl_->runtimeInputReference)
    return invalidOwnershipInvocation("functional replay precedes candidate generation");
  if (candidate == *impl_->generationParentReference &&
      impl_->generationParentFunctionallyVerified)
    return llvm::Error::success();
  if (impl_->selectedFunctionalReplays.find(candidate) !=
      impl_->selectedFunctionalReplays.end())
    return llvm::Error::success();
  auto replay = evaluation::models::getPrimedStructuredProgramFunctionalReplay(
      candidate, *impl_->workloadReference, *impl_->runtimeInputReference);
  if (!replay) {
    llvm::consumeError(replay.takeError());
    if (llvm::Error error =
            detail::StructuredOwnershipInvocationAccess::primeFunctionalReplay(
                *this, candidate, store))
      return error;
    replay =
        evaluation::models::getPrimedStructuredProgramFunctionalReplay(
            candidate, *impl_->workloadReference,
            *impl_->runtimeInputReference);
    if (!replay)
      return replay.takeError();
  }
  impl_->selectedFunctionalReplays.try_emplace(candidate,
                                               std::move(*replay));
  return llvm::Error::success();
}

llvm::Expected<SelectedStructuredOwnershipCandidate>
StructuredOwnershipInvocation::materializeSelectedCandidate(
    const ArtifactRootReference &candidate, const ArtifactStore &store) {
  return materializeCandidate(candidate, store, true);
}

llvm::Expected<SelectedStructuredOwnershipCandidate>
StructuredOwnershipInvocation::materializeAnalyticContinuationCandidate(
    const ArtifactRootReference &candidate, const ArtifactStore &store) {
  return materializeCandidate(candidate, store, false);
}

llvm::Expected<SelectedStructuredOwnershipCandidate>
StructuredOwnershipInvocation::materializeCandidate(
    const ArtifactRootReference &candidate, const ArtifactStore &store,
    bool requireFunctionalReplay) {
  if (!impl_->generationParentReference || !impl_->sourceReference ||
      !impl_->workloadReference || !impl_->runtimeInputReference)
    return invalidOwnershipInvocation("candidate generation has not completed");
  if (requireFunctionalReplay &&
      (candidate != *impl_->generationParentReference ||
       !impl_->generationParentFunctionallyVerified))
    if (llvm::Error error =
            ensureSelectedCandidateFunctionalReplay(candidate, store))
      return std::move(error);

  std::optional<frontend::MaterializedOwnershipCandidate> materialized;
  if (candidate == *impl_->generationParentReference) {
    auto structured = frontend::importStructuredProgram(candidate, store);
    if (!structured)
      return structured.takeError();
    auto projected =
        lowering::lowerStructuredProgramToCanonicalDataflowWithProjection(
            *structured, impl_->lowering);
    if (!projected)
      return projected.takeError();
    materialized.emplace(
        frontend::MaterializedOwnershipCandidate{std::move(*structured),
                                                 std::move(projected->artifact),
                                                 std::move(projected->spatialGraphs),
                                                 std::nullopt,
                                                 {},
                                                 impl_->sourceProvenance});
  } else {
    if (requireFunctionalReplay) {
      auto found = impl_->materialized.find(candidate);
      if (found != impl_->materialized.end()) {
        auto structured = frontend::importStructuredProgram(candidate, store);
        if (!structured)
          return structured.takeError();
        auto dataflow = dataflow::importCanonicalDataflow(
            found->second.canonicalDataflow.identity(),
            found->second.canonicalDataflow.canonicalBytes());
        if (!dataflow)
          return dataflow.takeError();
        materialized.emplace(frontend::MaterializedOwnershipCandidate{
            std::move(*structured), std::move(*dataflow),
            found->second.spatialGraphs, found->second.ownedSpatialRegion,
            found->second.blockActivityLineage,
            found->second.sourceProvenance});
      } else {
        // An exact functional Evidence cache hit may satisfy Promote without
        // calling this invocation's priming callback. Reconstruct the local
        // selected view from the same finalized candidate state, then require
        // the cached replay below before returning it as terminal.
        auto finalized = impl_->finalCandidates.find(candidate);
        if (finalized == impl_->finalCandidates.end())
          return invalidOwnershipInvocation(
              "selected candidate has neither local nor finalized functional "
              "projection");
        auto state = std::move(finalized->second);
        impl_->finalCandidates.erase(finalized);
        materialized.emplace(frontend::MaterializedOwnershipCandidate{
            std::move(state.structuredProgram),
            std::move(state.projected.artifact),
            std::move(state.projected.spatialGraphs),
            std::move(state.ownedSpatialRegion),
            std::move(state.blockActivityLineage),
            std::move(state.sourceProvenance)});
      }
    } else {
      auto found = impl_->finalCandidates.find(candidate);
      if (found == impl_->finalCandidates.end())
        return invalidOwnershipInvocation(
            "analytic continuation candidate has no finalized projection");
      auto state = std::move(found->second);
      impl_->finalCandidates.erase(found);
      materialized.emplace(frontend::MaterializedOwnershipCandidate{
          std::move(state.structuredProgram),
          std::move(state.projected.artifact),
          std::move(state.projected.spatialGraphs),
          std::move(state.ownedSpatialRegion),
          std::move(state.blockActivityLineage),
          std::move(state.sourceProvenance)});
    }
  }

  std::vector<StructuredOwnershipDerivation> derivations;
  std::vector<StructuredExecutionShapeDerivation> executionShapeDerivations;
  std::vector<StructuredSpecialMathAccuracyDerivation>
      specialMathAccuracyDerivations;
  std::vector<StructuredScheduleDerivation> scheduleDerivations;
  std::vector<StructuredMemoryCommunicationDerivation>
      memoryCommunicationDerivations;
  if (candidate != *impl_->generationParentReference) {
    auto lineage = impl_->resolveLineage(candidate);
    if (!lineage)
      return lineage.takeError();
    derivations = std::move(lineage->ownership);
    executionShapeDerivations = std::move(lineage->executionShape);
    specialMathAccuracyDerivations = std::move(lineage->specialMathAccuracy);
    scheduleDerivations = std::move(lineage->schedule);
    memoryCommunicationDerivations = std::move(lineage->memoryCommunication);
  }

  std::optional<sim::SourceBackedDfgValidationResult> functionalReplay;
  if (requireFunctionalReplay &&
      (candidate != *impl_->generationParentReference ||
       !impl_->generationParentFunctionallyVerified)) {
    auto replay = impl_->selectedFunctionalReplays.find(candidate);
    if (replay == impl_->selectedFunctionalReplays.end())
      return invalidOwnershipInvocation("terminal candidate lost its retained functional replay");
    if (replay->second.status !=
        sim::SourceBackedDfgValidationStatus::Equivalent)
      return invalidOwnershipInvocation("selected accelerator candidate lacks equivalent replay");
    functionalReplay.emplace(replay->second);
  }
  return SelectedStructuredOwnershipCandidate{
      std::move(*materialized),
      std::move(derivations),
      std::move(executionShapeDerivations),
      std::move(specialMathAccuracyDerivations),
      std::move(scheduleDerivations),
      std::move(memoryCommunicationDerivations),
      {},
      std::move(functionalReplay)};
}

llvm::Expected<ArtifactRootReference>
StructuredOwnershipInvocation::prepareDataflowGeneration(
    const ArtifactRootReference &structuredParent, const ArtifactStore &store) {
  auto found = impl_->materialized.find(structuredParent);
  if (found == impl_->materialized.end())
    return invalidOwnershipInvocation("Dataflow generation requires a promoted Structured parent");
  auto published = dataflow::publishCanonicalDataflow(
      found->second.canonicalDataflow, store);
  if (!published)
    return published.takeError();
  if (llvm::Error error =
          impl_->dataflowLineage.recordRoot(structuredParent, *published))
    return std::move(error);
  return *published;
}

llvm::Expected<SelectedStructuredOwnershipCandidate>
StructuredOwnershipInvocation::materializeSelectedDataflowCandidate(
    const ArtifactRootReference &structuredParent,
    const ArtifactRootReference &dataflowCandidate,
    const ArtifactStore &store) {
  if (!impl_->workloadReference || !impl_->runtimeInputReference)
    return invalidOwnershipInvocation("Dataflow selection precedes source preparation");
  auto dataflowDerivations =
      impl_->resolveDataflowLineage(structuredParent, dataflowCandidate);
  if (!dataflowDerivations)
    return dataflowDerivations.takeError();
  auto replay = evaluation::models::getPrimedCanonicalDataflowFunctionalReplay(
      dataflowCandidate, structuredParent, *impl_->workloadReference,
      *impl_->runtimeInputReference);
  if (!replay)
    return replay.takeError();
  if (replay->status != sim::SourceBackedDfgValidationStatus::Equivalent)
    return invalidOwnershipInvocation("selected Dataflow candidate lacks equivalent replay");

  auto found = impl_->materialized.find(structuredParent);
  if (found == impl_->materialized.end())
    return invalidOwnershipInvocation("selected Dataflow candidate lost its Structured parent");
  auto selectedStructured =
      frontend::importStructuredProgram(structuredParent, store);
  if (!selectedStructured)
    return selectedStructured.takeError();
  auto selectedDataflow =
      dataflow::importCanonicalDataflow(dataflowCandidate, store);
  if (!selectedDataflow)
    return selectedDataflow.takeError();
  frontend::MaterializedOwnershipCandidate materialized{
      std::move(*selectedStructured),     std::move(*selectedDataflow),
      found->second.spatialGraphs,        found->second.ownedSpatialRegion,
      found->second.blockActivityLineage, found->second.sourceProvenance};

  auto lineage = impl_->resolveLineage(structuredParent);
  if (!lineage)
    return lineage.takeError();
  return SelectedStructuredOwnershipCandidate{
      std::move(materialized),
      std::move(lineage->ownership),
      std::move(lineage->executionShape),
      std::move(lineage->specialMathAccuracy),
      std::move(lineage->schedule),
      std::move(lineage->memoryCommunication),
      std::move(*dataflowDerivations),
      std::move(*replay)};
}

llvm::Error detail::StructuredOwnershipInvocationAccess::primeFunctionalReplay(
    StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &candidate, const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  ++impl.evaluationTiming.functionalReplayCalls;
  EvaluationTimer timer(
      impl.evaluationTiming.functionalReplayElapsedNanoseconds);
  if (!impl.generationParentReference || !impl.sourceReference ||
      !impl.workloadReference || !impl.runtimeInputReference ||
      !impl.sourceObservations)
    return invalidOwnershipInvocation("functional acquisition precedes Ownership generation");
  const bool isGenerationParent =
      candidate == *impl.generationParentReference;
  if (isGenerationParent && impl.generationParentFunctionallyVerified)
    return llvm::Error::success();
  if (impl.primedCandidates.find(candidate) != impl.primedCandidates.end()) {
    auto replay =
        evaluation::models::getPrimedStructuredProgramFunctionalReplay(
            candidate, *impl.workloadReference, *impl.runtimeInputReference);
    if (replay)
      return llvm::Error::success();
    llvm::consumeError(replay.takeError());
    impl.primedCandidates.erase(candidate);
  }

  std::optional<StructuredOwnershipInvocation::Impl::ResolvedLineage> lineage;
  if (!isGenerationParent) {
    auto resolved = impl.resolveLineage(candidate);
    if (!resolved)
      return resolved.takeError();
    lineage.emplace(std::move(*resolved));
  }

  auto materialized = impl.materialized.find(candidate);
  if (materialized == impl.materialized.end()) {
    std::optional<frontend::MaterializedOwnershipCandidate> reconstructed;
    auto scheduled = impl.finalCandidates.find(candidate);
    if (scheduled != impl.finalCandidates.end()) {
      auto state = std::move(scheduled->second);
      impl.finalCandidates.erase(scheduled);
      reconstructed.emplace(frontend::MaterializedOwnershipCandidate{
          std::move(state.structuredProgram),
          std::move(state.projected.artifact),
          std::move(state.projected.spatialGraphs),
          std::move(state.ownedSpatialRegion),
          std::move(state.blockActivityLineage),
          std::move(state.sourceProvenance)});
    } else if (isGenerationParent) {
      auto structured = frontend::importStructuredProgram(candidate, store);
      if (!structured)
        return structured.takeError();
      auto projected =
          lowering::lowerStructuredProgramToCanonicalDataflowWithProjection(
              *structured, impl.lowering);
      if (!projected)
        return projected.takeError();
      reconstructed.emplace(frontend::MaterializedOwnershipCandidate{
          std::move(*structured), std::move(projected->artifact),
          std::move(projected->spatialGraphs), std::nullopt, {},
          impl.sourceProvenance});
    } else {
      const StructuredOwnershipDerivation &derivation =
          lineage->ownership.front();
      auto direct = frontend::materializeSpatialOwnershipDecision(
          impl.runtime, impl.generationParent, derivation.scope,
          derivation.decision, impl.fabric, impl.entrySymbol, impl.lowering,
          impl.sourceProvenance);
      if (!direct) {
        // The exact Fabric or the Dataflow boundary refused this generated
        // decision: the candidate cannot execute, so its functional Evidence
        // is typed Unsupported rather than an invocation failure.
        bool rejected = false;
        llvm::Error unhandled = llvm::handleErrors(
            direct.takeError(),
            [&](const frontend::SpatialOwnershipCandidateRejection &) {
              rejected = true;
            });
        if (unhandled)
          return unhandled;
        if (!rejected)
          return invalidOwnershipInvocation("functional candidate failed without a classified "
                         "error");
        if (llvm::Error error = evaluation::models::
                primeStructuredProgramFunctionalReplayUnsupported(
                    candidate, *impl.workloadReference,
                    *impl.runtimeInputReference))
          return error;
        impl.primedCandidates.insert(candidate);
        return llvm::Error::success();
      }
      reconstructed.emplace(std::move(*direct));
    }
    auto inserted =
        impl.materialized.try_emplace(candidate, std::move(*reconstructed));
    if (!inserted.second)
      return invalidOwnershipInvocation("functional candidate materialization raced its owner");
    materialized = inserted.first;
  }
  for (const lowering::StructuredSpatialGraphProjection &projection :
       materialized->second.spatialGraphs)
    if (projection.staticGraphLaunch.artifact !=
        materialized->second.canonicalDataflow.identity())
      return invalidOwnershipInvocation("functional candidate has a foreign graph projection");
  if (materialized->second.structuredProgram.identity() != candidate.artifact)
    return invalidOwnershipInvocation("rematerialized candidate changed identity");
  auto stored = store.get(candidate);
  if (!stored)
    return stored.takeError();
  if (!stored->bytes().equals(
          materialized->second.structuredProgram.canonicalBytes().bytes()))
    return invalidOwnershipInvocation("rematerialized candidate changed canonical bytes");
  auto replayLimits = planStructuredFunctionalReplayBudget(
      impl.runtime, impl.functionalReplayLimits, materialized->second,
      impl.sourceProgram, impl.workload, impl.runtimeInput,
      impl.sharedEvaluation, impl.executionControl);
  if (!replayLimits)
    return replayLimits.takeError();
  if (llvm::Error error =
          evaluation::models::primeStructuredProgramFunctionalReplay(
              candidate,
              {*impl.workloadReference, *impl.runtimeInputReference,
               impl.sourceProgram, materialized->second, impl.workload,
               impl.runtimeInput, *impl.sourceObservations, impl.runtime,
               *replayLimits},
              store))
    return error;
  impl.primedCandidates.insert(candidate);
  return llvm::Error::success();
}

llvm::Error
detail::StructuredOwnershipInvocationAccess::primeDataflowFunctionalReplay(
    StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &structuredParent,
    const ArtifactRootReference &dataflowCandidate,
    const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  ++impl.evaluationTiming.functionalReplayCalls;
  EvaluationTimer timer(
      impl.evaluationTiming.functionalReplayElapsedNanoseconds);
  if (!impl.generationParentReference || !impl.sourceReference ||
      !impl.workloadReference || !impl.runtimeInputReference ||
      !impl.sourceObservations)
    return invalidOwnershipInvocation(
        "Dataflow functional acquisition precedes source preparation");
  const auto key = std::make_pair(structuredParent, dataflowCandidate);
  if (impl.primedDataflowCandidates.find(key) !=
      impl.primedDataflowCandidates.end())
    return llvm::Error::success();

  auto dataflowLineage =
      impl.resolveDataflowLineage(structuredParent, dataflowCandidate);
  if (!dataflowLineage)
    return dataflowLineage.takeError();

  auto d0 = impl.dataflowLineage.root(structuredParent);
  if (!d0)
    return d0.takeError();
  if (dataflowCandidate == *d0) {
    auto structuredReplay =
        evaluation::models::getPrimedStructuredProgramFunctionalReplay(
            structuredParent, *impl.workloadReference,
            *impl.runtimeInputReference);
    if (!structuredReplay)
      return structuredReplay.takeError();
    if (llvm::Error error =
            evaluation::models::primeCanonicalDataflowFunctionalReplayResult(
                dataflowCandidate, structuredParent, *impl.workloadReference,
                *impl.runtimeInputReference, *structuredReplay))
      return error;
    impl.primedDataflowCandidates.insert(key);
    return llvm::Error::success();
  }

  auto parentState = impl.materialized.find(structuredParent);
  if (parentState == impl.materialized.end())
    return invalidOwnershipInvocation("Dataflow candidate has no selected Structured parent");
  auto structured = frontend::importStructuredProgram(structuredParent, store);
  if (!structured)
    return structured.takeError();
  auto dataflow = dataflow::importCanonicalDataflow(dataflowCandidate, store);
  if (!dataflow)
    return dataflow.takeError();

  std::vector<lowering::StructuredSpatialGraphProjection> spatialGraphs =
      parentState->second.spatialGraphs;
  for (lowering::StructuredSpatialGraphProjection &projection : spatialGraphs) {
    auto projected = impl.dataflowLineage.projectStaticGraphLaunch(
        structuredParent, dataflowCandidate, projection.staticGraphLaunch);
    if (!projected)
      return projected.takeError();
    projection.staticGraphLaunch = *projected;
  }

  frontend::MaterializedOwnershipCandidate candidate{
      std::move(*structured),
      std::move(*dataflow),
      std::move(spatialGraphs),
      parentState->second.ownedSpatialRegion,
      parentState->second.blockActivityLineage,
      parentState->second.sourceProvenance};
  auto replayLimits = planStructuredFunctionalReplayBudget(
      impl.runtime, impl.functionalReplayLimits, candidate, impl.sourceProgram,
      impl.workload, impl.runtimeInput, impl.sharedEvaluation,
      impl.executionControl);
  if (!replayLimits)
    return replayLimits.takeError();
  if (llvm::Error error =
          evaluation::models::primeCanonicalDataflowFunctionalReplay(
              dataflowCandidate, structuredParent,
              {*impl.workloadReference, *impl.runtimeInputReference,
               impl.sourceProgram, candidate, impl.workload, impl.runtimeInput,
               *impl.sourceObservations, impl.runtime, *replayLimits},
              store))
    return error;
  impl.primedDataflowCandidates.insert(key);
  return llvm::Error::success();
}

} // namespace loom::dse
