#include "StructuredOwnershipInvocationState.h"

#include "Common/ArtifactStore.h"
#include "Config/ResolvedConfig.h"
#include "Evaluation/Models/CanonicalDataflowFunctional.h"
#include "Evaluation/Models/StructuredEvaluationInvocationCache.h"
#include "Evaluation/Models/StructuredFabricAnalytic.h"
#include "Evaluation/Models/StructuredProgramFunctional.h"
#include "Dataflow/IR/DataflowOps.h"
#include "Frontend/IR/StructuredProgramArtifact.h"
#include "Frontend/Lowering/CanonicalDataflowLowering.h"
#include "Simulator/NativeSimulationOracle.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace loom::dse {

llvm::Error detail::invalidOwnershipInvocation(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                 "structured_ownership_invocation_invalid: " +
                                     message);
}

namespace {

using detail::CanonicalDerivationKey;
using detail::EvaluationTimer;
using detail::invalidOwnershipInvocation;

thread_local StructuredOwnershipInvocation *currentInvocation = nullptr;

bool sameRoot(const ArtifactRootReference &reference,
              const ArtifactSchemaDescriptor &schema,
              const ArtifactIdentity &identity) {
  return reference.schemaIdentity == schema.identity &&
         reference.schemaVersion == schema.version &&
         reference.artifact == identity;
}

/// Returns the logical-domain fact already materialized in a Structured
/// candidate, or nullopt when the candidate has not crossed the Dataflow
/// boundary yet.  Compiler providers may query this fact between semantic
/// generators; at that point special-math (and other Dataflow-facing choices)
/// can still be intentionally unresolved, so canonical lowering is not a
/// valid way to answer a structural thread-domain question.
std::optional<bool> inspectMaterializedLogicalThreadDomain(
    const frontend::StructuredProgramCandidate &candidate) {
  bool sawThread = false;
  bool validShape = true;
  bool logical = false;
  candidate.module().walk([&](dataflow::ThreadOp thread) {
    sawThread = true;
    if (thread.isExternal())
      return;
    mlir::Block &entry = thread.getBody().front();
    const std::size_t inputCount = thread.getFunctionType().getNumInputs();
    if (entry.getNumArguments() < inputCount + 1) {
      validShape = false;
      return;
    }
    if (thread.getDomain().getKind() == dataflow::ThreadDomainKind::DynamicWork) {
      if (entry.getNumArguments() != inputCount + 1)
        validShape = false;
      return;
    }
    for (std::size_t ordinal = inputCount + 1;
         ordinal < entry.getNumArguments(); ++ordinal)
      if (!llvm::isa<mlir::IndexType>(entry.getArgument(ordinal).getType()))
        validShape = false;
    logical |= entry.getNumArguments() > inputCount + 1;
  });
  if (!sawThread || !validShape)
    return std::nullopt;
  return logical;
}

llvm::Error requireProjectedDataflowOwner(
    const lowering::ProjectedCanonicalDataflow &projected,
    llvm::StringRef producer) {
  for (const lowering::StructuredSpatialGraphProjection &projection :
       projected.spatialGraphs)
    if (projection.staticGraphLaunch.artifact != projected.artifact.identity())
      return invalidOwnershipInvocation(producer +
                     " produced a foreign static graph launch projection");
  return llvm::Error::success();
}

} // namespace

llvm::Expected<std::shared_ptr<const sim::NativeStructuredProgramObservations>>
StructuredOwnershipSharedEvaluation::profiledObservations(
    const ArtifactRootReference &candidate, const ArtifactRootReference &source,
    const ArtifactRootReference &workload,
    const ArtifactRootReference &runtimeInput,
    const frontend::StructuredProgramCandidate &candidateProgram,
    const frontend::StructuredProgramCandidate &sourceProgram,
    const sim::CanonicalSimulationWorkload &simulationWorkload,
    const sim::CanonicalSimulationRuntimeInput &simulationRuntimeInput) const {
  if (!sameRoot(candidate, frontend::structuredProgramArtifactSchema,
                candidateProgram.identity()) ||
      !sameRoot(source, frontend::structuredProgramArtifactSchema,
                sourceProgram.identity()) ||
      !sameRoot(workload, sim::simulationWorkloadSchema,
                simulationWorkload.identity()) ||
      !sameRoot(runtimeInput, sim::simulationRuntimeInputSchema,
                simulationRuntimeInput.identity()))
    return invalidOwnershipInvocation("profile cache key differs from its exact inputs");
  const ProfileKey key{candidate, source, workload, runtimeInput};
  {
    std::unique_lock<std::mutex> lock(profileMutex_);
    while (true) {
      auto found = profiles_.find(key);
      if (found == profiles_.end()) {
        profiles_.emplace(key, ProfileEntry{});
        ++statistics_.profileCacheMisses;
        break;
      }
      if (!found->second.inFlight) {
        ++statistics_.profileCacheHits;
        return found->second.observations;
      }
      ++statistics_.profileSingleFlightWaits;
      profileChanged_.wait(lock, [&] {
        auto current = profiles_.find(key);
        return current == profiles_.end() || !current->second.inFlight;
      });
    }
  }

  auto executed = sim::executeProfiledSelectedStructuredProgram(
      cache().runtime(), candidateProgram, sourceProgram, simulationWorkload,
      simulationRuntimeInput);
  if (!executed) {
    llvm::Error error = executed.takeError();
    {
      std::lock_guard<std::mutex> lock(profileMutex_);
      profiles_.erase(key);
    }
    profileChanged_.notify_all();
    return std::move(error);
  }
  auto observations =
      std::make_shared<const sim::NativeStructuredProgramObservations>(
          std::move(*executed));
  bool invalidState = false;
  {
    std::lock_guard<std::mutex> lock(profileMutex_);
    auto found = profiles_.find(key);
    if (found == profiles_.end() || !found->second.inFlight) {
      profiles_.erase(key);
      invalidState = true;
    } else {
      found->second.observations = observations;
      found->second.inFlight = false;
    }
  }
  profileChanged_.notify_all();
  if (invalidState)
    return invalidOwnershipInvocation("profile single-flight state changed during execution");
  return observations;
}

StructuredOwnershipSharedEvaluationStatistics
StructuredOwnershipSharedEvaluation::statistics() const {
  std::lock_guard<std::mutex> lock(profileMutex_);
  return statistics_;
}

class StructuredOwnershipInvocationScope::Impl final {
public:
  explicit Impl(StructuredOwnershipInvocation &invocation)
      : previous(
            detail::StructuredOwnershipInvocationAccess::bind(&invocation)),
        evaluationScope(
            detail::StructuredOwnershipInvocationAccess::evaluationCache(
                invocation)) {}

  ~Impl() { detail::StructuredOwnershipInvocationAccess::bind(previous); }

private:
  StructuredOwnershipInvocation *previous;
  evaluation::models::StructuredEvaluationInvocationCacheScope evaluationScope;
};

StructuredOwnershipInvocation::StructuredOwnershipInvocation(
    InvocationRuntime runtime,
    const frontend::StructuredProgramCandidate &generationParent,
    const frontend::StructuredProgramCandidate &sourceProgram,
    const sim::CanonicalSimulationWorkload &workload,
    const sim::CanonicalSimulationRuntimeInput &runtimeInput,
    const fabric::FinalizedFabricRoot &fabric, const ResolvedConfig &config,
    const lowering::CanonicalDataflowLoweringOptions &lowering,
    std::uint32_t candidateWorkerCount,
    StructuredFunctionalReplayBudget functionalReplayLimits,
    llvm::ArrayRef<frontend::StructuredOperationSourceProvenance>
        sourceProvenance,
    const StructuredOwnershipSharedEvaluation *sharedEvaluation,
    ExecutionControlView executionControl,
    bool generationParentFunctionallyVerified)
    : impl_(std::make_unique<Impl>(
          runtime, generationParent, sourceProgram, workload, runtimeInput,
          fabric, config, lowering, candidateWorkerCount,
          functionalReplayLimits, sourceProvenance, sharedEvaluation,
          executionControl, generationParentFunctionallyVerified)) {}

StructuredOwnershipInvocation::~StructuredOwnershipInvocation() = default;

llvm::Error StructuredOwnershipInvocation::prepareInputs(
    const ArtifactRootReference &generationParent,
    const ArtifactRootReference &source, const ArtifactRootReference &workload,
    const ArtifactRootReference &runtimeInput, const ArtifactStore &store) {
  Impl &impl = *impl_;
  if (impl.generationParentReference) {
    if (!impl.sourceReference ||
        *impl.generationParentReference != generationParent ||
        *impl.sourceReference != source || !impl.generationParentObservations ||
        !impl.workloadReference || !impl.runtimeInputReference ||
        !impl.sourceObservations || *impl.workloadReference != workload ||
        *impl.runtimeInputReference != runtimeInput)
      return invalidOwnershipInvocation("prepared input roots differ from the invocation");
    return llvm::Error::success();
  }
  if (impl.sourceReference || impl.generationParentObservations ||
      impl.workloadReference || impl.runtimeInputReference ||
      impl.sourceObservations)
    return invalidOwnershipInvocation("input preparation is partially initialized");
  if (!sameRoot(generationParent, frontend::structuredProgramArtifactSchema,
                impl.generationParent.identity()) ||
      !sameRoot(source, frontend::structuredProgramArtifactSchema,
                impl.sourceProgram.identity()) ||
      !sameRoot(workload, sim::simulationWorkloadSchema,
                impl.workload.identity()) ||
      !sameRoot(runtimeInput, sim::simulationRuntimeInputSchema,
                impl.runtimeInput.identity()))
    return invalidOwnershipInvocation("prepared roots differ from the bound invocation");

  auto entrySymbol =
      detail::structuredWorkloadEntrySymbol(impl.sourceProgram, impl.workload);
  if (!entrySymbol)
    return entrySymbol.takeError();

  std::optional<sim::NativeStructuredProgramObservations> observations;
  const sim::NativeStructuredProgramObservations *sourceObservations = nullptr;
  if (impl.sharedEvaluation) {
    if (impl.sharedEvaluation->cache().runtime() != impl.runtime)
      return invalidOwnershipInvocation(
          "shared evaluation belongs to a different invocation runtime");
    sourceObservations = &impl.sharedEvaluation->sourceObservations();
  } else {
    auto executed = sim::executeNativeStructuredProgram(
        impl.runtime, impl.sourceProgram, impl.workload, impl.runtimeInput);
    if (!executed)
      return executed.takeError();
    observations.emplace(std::move(*executed));
    sourceObservations = &*observations;
  }
  std::optional<sim::NativeStructuredProgramObservations> parentObservations;
  if (impl.generationParent.identity() == impl.sourceProgram.identity()) {
    parentObservations = *sourceObservations;
  } else if (impl.sharedEvaluation) {
    auto profiled = impl.sharedEvaluation->profiledObservations(
        generationParent, source, workload, runtimeInput, impl.generationParent,
        impl.sourceProgram, impl.workload, impl.runtimeInput);
    if (!profiled)
      return profiled.takeError();
    parentObservations = **profiled;
  } else {
    auto profiled = sim::executeProfiledSelectedStructuredProgram(
        impl.runtime, impl.generationParent, impl.sourceProgram, impl.workload,
        impl.runtimeInput);
    if (!profiled)
      return profiled.takeError();
    parentObservations.emplace(std::move(*profiled));
  }
  evaluation::models::StructuredEvaluationInvocationCacheScope cacheScope(
      impl.evaluationCache());
  if (llvm::Error error =
          evaluation::models::primeStructuredProgramSourceObservations(
              source, workload, runtimeInput, *sourceObservations))
    return error;
  const evaluation::models::StructuredFabricAnalyticInvocation invocation{
      workload,          runtimeInput,       impl.workload,
      impl.runtimeInput, impl.sourceProgram, *sourceObservations};
  if (llvm::Error error =
          evaluation::models::primeStructuredFabricAnalyticResult(
              source, {impl.sourceProgram, nullptr, {}, {}, sourceObservations},
              invocation, impl.fabric, impl.config, store))
    return error;

  impl.generationParentReference.emplace(generationParent);
  impl.sourceReference.emplace(source);
  impl.workloadReference.emplace(workload);
  impl.runtimeInputReference.emplace(runtimeInput);
  impl.entrySymbol = std::move(*entrySymbol);
  if (observations) {
    impl.ownedSourceObservations.emplace(std::move(*observations));
    impl.sourceObservations = &*impl.ownedSourceObservations;
    ++impl.sourceNativeExecutionCount;
  } else {
    impl.sourceObservations = sourceObservations;
  }
  impl.generationParentObservations.emplace(std::move(*parentObservations));
  return llvm::Error::success();
}

std::uint64_t
StructuredOwnershipInvocation::sourceNativeExecutionCount() const {
  return impl_->sourceNativeExecutionCount;
}

evaluation::models::StructuredEvaluationInvocationCacheStatistics
StructuredOwnershipInvocation::evaluationCacheStatistics() const {
  return impl_->evaluationCache().statistics();
}

StructuredOwnershipEvaluationTiming
StructuredOwnershipInvocation::evaluationTiming() const {
  return impl_->evaluationTiming;
}

llvm::Expected<bool>
StructuredOwnershipInvocation::selectedCandidateHasLogicalThreadDomain(
    const ArtifactRootReference &candidate) const {
  if (!impl_->generationParentReference)
    return invalidOwnershipInvocation("candidate generation has not completed");
  if (auto found = impl_->logicalThreadDomainFacts.find(candidate);
      found != impl_->logicalThreadDomainFacts.end())
    return found->second;
  const auto remember = [&](bool value) {
    impl_->logicalThreadDomainFacts.try_emplace(candidate, value);
    return value;
  };
  if (candidate == *impl_->generationParentReference) {
    if (std::optional<bool> structural =
            inspectMaterializedLogicalThreadDomain(impl_->generationParent))
      return remember(*structural);
    auto projected = lowering::lowerStructuredProgramToCanonicalDataflow(
        impl_->generationParent, impl_->lowering);
    if (!projected)
      return projected.takeError();
    const auto &view = projected->view();
    for (const dataflow::CanonicalRootThreadLaunchView &launch :
         view.rootThreadLaunches()) {
      auto domain = view.projectRootThreadLogicalDomain(launch.ref);
      if (!domain)
        return domain.takeError();
      if (domain->coordinateRank != 0)
        return remember(true);
    }
    return remember(false);
  }

  std::optional<dataflow::CanonicalDataflowArtifact *> dataflow;
  auto materialized = impl_->materialized.find(candidate);
  if (materialized != impl_->materialized.end())
    dataflow = &materialized->second.canonicalDataflow;
  auto final = impl_->finalCandidates.find(candidate);
  if (!dataflow && final != impl_->finalCandidates.end())
    dataflow = &final->second.projected.artifact;
  if (!dataflow) {
    auto structured = impl_->structuredCandidates.find(candidate);
    if (structured != impl_->structuredCandidates.end()) {
      if (std::optional<bool> structural =
              inspectMaterializedLogicalThreadDomain(
                  structured->second.structuredProgram))
        return remember(*structural);
      auto lowered = lowering::lowerStructuredProgramToCanonicalDataflow(
          structured->second.structuredProgram, impl_->lowering);
      if (!lowered)
        return lowered.takeError();
      // Keep the temporary artifact alive through the projection below. This
      // path is only used to classify an existing candidate; replay ownership
      // remains with the promotion provider.
      const auto &view = lowered->view();
      for (const dataflow::CanonicalRootThreadLaunchView &launch :
           view.rootThreadLaunches()) {
        auto domain = view.projectRootThreadLogicalDomain(launch.ref);
        if (!domain)
          return domain.takeError();
        if (domain->coordinateRank != 0)
          return remember(true);
      }
      return remember(false);
    }
    return invalidOwnershipInvocation(
        "selected candidate has no retained Structured/Dataflow state: candidate=" +
        llvm::toHex(encodeArtifactRootReference(candidate)) +
        ", generation_parent=" +
        llvm::toHex(encodeArtifactRootReference(*impl_->generationParentReference)));
  }
  const auto &view = (*dataflow)->view();
  for (const dataflow::CanonicalRootThreadLaunchView &launch :
       view.rootThreadLaunches()) {
    auto domain = view.projectRootThreadLogicalDomain(launch.ref);
    if (!domain)
      return domain.takeError();
    if (domain->coordinateRank != 0)
      return remember(true);
  }
  return remember(false);
}

llvm::ArrayRef<StructuredOwnershipCandidateDisposition>
StructuredOwnershipInvocation::dispositions() const {
  return impl_->dispositions;
}

llvm::ArrayRef<StructuredOwnershipFinalizationRejection>
StructuredOwnershipInvocation::finalizationRejections() const {
  return impl_->finalizationRejections;
}

StructuredOwnershipInvocationScope::StructuredOwnershipInvocationScope(
    StructuredOwnershipInvocation &invocation)
    : impl_(std::make_unique<Impl>(invocation)) {}

StructuredOwnershipInvocationScope::~StructuredOwnershipInvocationScope() =
    default;

StructuredOwnershipInvocation *
detail::StructuredOwnershipInvocationAccess::current() {
  return currentInvocation;
}

StructuredOwnershipInvocation *
detail::StructuredOwnershipInvocationAccess::bind(
    StructuredOwnershipInvocation *invocation) {
  StructuredOwnershipInvocation *previous = currentInvocation;
  currentInvocation = invocation;
  return previous;
}

llvm::Error detail::StructuredOwnershipInvocationAccess::prepareGeneration(
    StructuredOwnershipInvocation &invocation,
    const frontend::StructuredProgramCandidate &generationParent,
    const frontend::StructuredProgramCandidate &sourceProgram,
    const sim::CanonicalSimulationWorkload &workload,
    const sim::CanonicalSimulationRuntimeInput &runtimeInput,
    const fabric::FinalizedFabricRoot &fabric, const ArtifactStore &store,
    StructuredOwnershipGenerationOptions &options) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (impl.candidateWorkerCount == 0)
    return invalidOwnershipInvocation("candidate worker count must be positive");
  if (generationParent.identity() != impl.generationParent.identity() ||
      sourceProgram.identity() != impl.sourceProgram.identity() ||
      workload.identity() != impl.workload.identity() ||
      runtimeInput.identity() != impl.runtimeInput.identity() ||
      fabric.reference() != impl.fabric.reference())
    return invalidOwnershipInvocation("Generate inputs differ from the bound invocation");
  options.runtime = impl.runtime;
  options.lowering = impl.lowering;
  options.candidateWorkerCount = impl.candidateWorkerCount;
  if (!impl.generationParentReference) {
    auto generationParentReference =
        frontend::publishStructuredProgram(impl.generationParent, store);
    if (!generationParentReference)
      return generationParentReference.takeError();
    auto sourceReference =
        frontend::publishStructuredProgram(impl.sourceProgram, store);
    if (!sourceReference)
      return sourceReference.takeError();
    auto workloadReference =
        sim::publishSimulationWorkload(impl.workload, store);
    if (!workloadReference)
      return workloadReference.takeError();
    auto runtimeInputReference =
        sim::publishSimulationRuntimeInput(impl.runtimeInput, store);
    if (!runtimeInputReference)
      return runtimeInputReference.takeError();
    if (llvm::Error error = invocation.prepareInputs(
            *generationParentReference, *sourceReference, *workloadReference,
            *runtimeInputReference, store))
      return error;
  }
  return llvm::Error::success();
}

llvm::Expected<detail::StructuredOwnershipPreparedSource>
detail::StructuredOwnershipInvocationAccess::preparedSource(
    const StructuredOwnershipInvocation &invocation) {
  const StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationParentReference || !impl.workloadReference ||
      !impl.runtimeInputReference || !impl.generationParentObservations)
    return invalidOwnershipInvocation("input preparation has not completed");
  return StructuredOwnershipPreparedSource{
      *impl.generationParentReference, *impl.workloadReference,
      *impl.runtimeInputReference, *impl.generationParentObservations,
      impl.entrySymbol};
}

const ResolvedConfig &detail::StructuredOwnershipInvocationAccess::config(
    const StructuredOwnershipInvocation &invocation) {
  return invocation.impl_->config;
}

const lowering::CanonicalDataflowLoweringOptions &
detail::StructuredOwnershipInvocationAccess::loweringOptions(
    const StructuredOwnershipInvocation &invocation) {
  return invocation.impl_->lowering;
}

InvocationRuntime detail::StructuredOwnershipInvocationAccess::runtime(
    const StructuredOwnershipInvocation &invocation) {
  return invocation.impl_->runtime;
}

const fabric::FinalizedFabricRoot &
detail::StructuredOwnershipInvocationAccess::fabric(
    const StructuredOwnershipInvocation &invocation) {
  return invocation.impl_->fabric;
}

evaluation::models::StructuredEvaluationInvocationCache &
detail::StructuredOwnershipInvocationAccess::evaluationCache(
    StructuredOwnershipInvocation &invocation) {
  return invocation.impl_->evaluationCache();
}

llvm::ArrayRef<frontend::StructuredOperationSourceProvenance>
detail::StructuredOwnershipInvocationAccess::sourceProvenance(
    const StructuredOwnershipInvocation &invocation) {
  return invocation.impl_->sourceProvenance;
}

llvm::Error detail::StructuredOwnershipInvocationAccess::recordGeneration(
    StructuredOwnershipInvocation &invocation,
    ArtifactRootReference generationParentReference,
    ArtifactRootReference workloadReference,
    ArtifactRootReference runtimeInputReference,
    StructuredOwnershipActiveDomain activeDomain,
    llvm::ArrayRef<StructuredOwnershipCandidateDisposition> dispositions,
    std::vector<StructuredOwnershipCandidateState> candidates,
    const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (impl.generationRecorded)
    return invalidOwnershipInvocation("invocation contains more than one Ownership generation");
  if (!impl.generationParentReference || !impl.sourceReference ||
      !impl.workloadReference || !impl.runtimeInputReference ||
      !impl.sourceObservations || !impl.generationParentObservations ||
      *impl.generationParentReference != generationParentReference ||
      *impl.workloadReference != workloadReference ||
      *impl.runtimeInputReference != runtimeInputReference)
    return invalidOwnershipInvocation("generated roots differ from the bound invocation");
  if (!impl.structuredCandidates.empty())
    return invalidOwnershipInvocation("Ownership cache is initialized before generation");
  std::map<ArtifactRootReference, std::size_t,
           decltype(&artifactRootReferenceLess)>
      uniqueCandidates(&artifactRootReferenceLess);
  for (auto item : llvm::enumerate(candidates)) {
    StructuredOwnershipCandidateState &state = item.value();
    if (state.reference.schemaIdentity !=
            frontend::structuredProgramArtifactSchema.identity ||
        state.reference.schemaVersion !=
            frontend::structuredProgramArtifactSchema.version ||
        state.reference.artifact !=
            state.candidate.structuredProgram.identity())
      return invalidOwnershipInvocation("Ownership cache contains a foreign Structured reference");
    auto stored = store.get(state.reference);
    if (!stored)
      return stored.takeError();
    if (!stored->bytes().equals(
            state.candidate.structuredProgram.canonicalBytes().bytes()))
      return invalidOwnershipInvocation("Ownership cache differs from its published bytes");
    auto [found, inserted] =
        uniqueCandidates.try_emplace(state.reference, item.index());
    if (!inserted &&
        candidates[found->second]
                .candidate.structuredProgram.canonicalBytes()
                .bytes() !=
            state.candidate.structuredProgram.canonicalBytes().bytes())
      return invalidOwnershipInvocation(
          "deduplicated Ownership candidate changed canonical bytes");
  }
  impl.activeDomain = activeDomain;
  impl.dispositions.assign(dispositions.begin(), dispositions.end());
  for (const StructuredOwnershipCandidateDisposition &disposition :
       dispositions) {
    const auto *child = std::get_if<ArtifactRootReference>(&disposition.result);
    if (!child || *child == generationParentReference)
      continue;
    if (!disposition.coordinate.decision)
      return invalidOwnershipInvocation("Ownership child has no typed decision");
    if (uniqueCandidates.find(*child) == uniqueCandidates.end())
      return invalidOwnershipInvocation("Ownership lineage target has no candidate state");
    StructuredOwnershipDerivation derivation{disposition.coordinate.scope,
                                             *disposition.coordinate.decision};
    auto payload = frontend::encodeSpatialOwnershipDecision(
        frontend::SpatialOwnershipDecision{derivation.scope,
                                           derivation.decision});
    if (!payload)
      return payload.takeError();
    auto [found, inserted] = impl.ownershipLineage[*child].try_emplace(
        CanonicalDerivationKey{generationParentReference, std::move(*payload)},
        derivation);
    if (!inserted && !(found->second == derivation))
      return invalidOwnershipInvocation("Ownership lineage key has conflicting decisions");
  }
  for (auto [reference, index] : uniqueCandidates)
    if (impl.structuredCandidates
            .try_emplace(reference, std::move(candidates[index].candidate))
            .second)
      impl.structuredReachable.insert(reference);
  impl.generationRecorded = true;
  return llvm::Error::success();
}

StructuredOwnershipActiveDomain
detail::StructuredOwnershipInvocationAccess::activeDomain(
    const StructuredOwnershipInvocation &invocation) {
  return invocation.impl_->activeDomain;
}

llvm::Expected<frontend::MaterializedStructuredOwnershipCandidate>
detail::StructuredOwnershipInvocationAccess::clonePreClosureCandidate(
    StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &reference) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationRecorded)
    return invalidOwnershipInvocation("ExecutionShape generation precedes Ownership generation");
  auto found = impl.structuredCandidates.find(reference);
  if (found == impl.structuredCandidates.end())
    return invalidOwnershipInvocation("pre-closure input has no Structured candidate state");
  auto clone = frontend::importStructuredProgram(
      found->second.structuredProgram.identity(),
      found->second.structuredProgram.canonicalBytes());
  if (!clone)
    return clone.takeError();
  return frontend::MaterializedStructuredOwnershipCandidate{
      std::move(*clone), found->second.ownedSpatialRegion,
      found->second.blockActivityLineage, found->second.sourceProvenance};
}

llvm::Expected<std::optional<frontend::StructuredEntityRef>>
detail::StructuredOwnershipInvocationAccess::ownedSpatialRegion(
    const StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &reference) {
  const StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationRecorded)
    return invalidOwnershipInvocation("Spatial projection lookup precedes Ownership generation");
  auto final = impl.finalCandidates.find(reference);
  if (final != impl.finalCandidates.end())
    return final->second.ownedSpatialRegion;
  auto structured = impl.structuredCandidates.find(reference);
  if (structured != impl.structuredCandidates.end())
    return structured->second.ownedSpatialRegion;
  auto materialized = impl.materialized.find(reference);
  if (materialized != impl.materialized.end())
    return materialized->second.ownedSpatialRegion;
  return invalidOwnershipInvocation("Structured candidate has no bound Spatial projection");
}

llvm::Expected<llvm::ArrayRef<frontend::StructuredOperationSourceProvenance>>
detail::StructuredOwnershipInvocationAccess::sourceProvenance(
    const StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &reference) {
  const StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationRecorded)
    return invalidOwnershipInvocation("source provenance lookup precedes Ownership generation");
  auto final = impl.finalCandidates.find(reference);
  if (final != impl.finalCandidates.end())
    return llvm::ArrayRef(final->second.sourceProvenance);
  auto structured = impl.structuredCandidates.find(reference);
  if (structured != impl.structuredCandidates.end())
    return llvm::ArrayRef(structured->second.sourceProvenance);
  auto materialized = impl.materialized.find(reference);
  if (materialized != impl.materialized.end())
    return llvm::ArrayRef(materialized->second.sourceProvenance);
  return invalidOwnershipInvocation("Structured candidate has no source provenance state");
}

llvm::Error
detail::StructuredOwnershipInvocationAccess::recordScheduleCandidate(
    StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &parent, const ArtifactRootReference &child,
    const frontend::StructuredScheduleDecision &decision,
    frontend::MaterializedStructuredScheduleCandidate candidate,
    const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationRecorded || !impl.sourceReference)
    return invalidOwnershipInvocation("Schedule generation precedes Ownership generation");
  if (parent.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      parent.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      child.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      child.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      child.artifact != candidate.structuredProgram.identity())
    return invalidOwnershipInvocation("Schedule lineage contains a foreign Structured reference");
  if (parent == child)
    return llvm::Error::success();
  if (impl.structuredReachable.find(parent) == impl.structuredReachable.end())
    return invalidOwnershipInvocation("Schedule parent has no Ownership lineage");
  auto stored = store.get(child);
  if (!stored)
    return stored.takeError();
  if (!stored->bytes().equals(
          candidate.structuredProgram.canonicalBytes().bytes()))
    return invalidOwnershipInvocation("Schedule child differs from its published bytes");

  auto payload = frontend::encodeStructuredScheduleDecision(decision);
  if (!payload)
    return payload.takeError();
  StructuredScheduleDerivation derivation{parent, child,
                                          impl.fabric.reference(), decision};
  auto [lineage, inserted] = impl.scheduleLineage[child].try_emplace(
      CanonicalDerivationKey{parent, std::move(*payload)}, derivation);
  if (!inserted && !(lineage->second == derivation))
    return invalidOwnershipInvocation("Schedule lineage key has conflicting decisions");
  impl.structuredReachable.insert(child);

  auto found = impl.structuredCandidates.find(child);
  if (found == impl.structuredCandidates.end()) {
    impl.structuredCandidates.try_emplace(
        child, frontend::MaterializedStructuredOwnershipCandidate{
                   std::move(candidate.structuredProgram),
                   std::move(candidate.trackedSpatialRegion),
                   {},
                   std::move(candidate.sourceProvenance)});
  } else if (found->second.structuredProgram.canonicalBytes().bytes() !=
             candidate.structuredProgram.canonicalBytes().bytes()) {
    return invalidOwnershipInvocation("deduplicated Schedule child changed canonical bytes");
  }
  return llvm::Error::success();
}

void detail::StructuredOwnershipInvocationAccess::recordScheduleRefusal(
    StructuredOwnershipInvocation &invocation,
    frontend::StructuredScopRefusal refusal) {
  invocation.impl_->scheduleRefusals.push_back(std::move(refusal));
}

llvm::ArrayRef<frontend::StructuredScopRefusal>
detail::StructuredOwnershipInvocationAccess::scheduleRefusals(
    const StructuredOwnershipInvocation &invocation) {
  return invocation.impl_->scheduleRefusals;
}

llvm::Error
detail::StructuredOwnershipInvocationAccess::recordFinalizationRejection(
    StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &candidate,
    StructuredOwnershipCandidateRejectionRecord rejection) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationRecorded)
    return invalidOwnershipInvocation("finalization rejection precedes Ownership generation");
  auto lineage = impl.resolveLineage(candidate);
  if (!lineage)
    return lineage.takeError();
  const StructuredOwnershipDerivation &ownership = lineage->ownership.front();
  impl.finalizationRejections.push_back(
      {StructuredOwnershipCandidateCoordinate{ownership.scope,
                                              ownership.decision},
       std::move(rejection)});
  return llvm::Error::success();
}

llvm::Error
detail::StructuredOwnershipInvocationAccess::recordMemoryCommunicationCandidate(
    StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &parent, const ArtifactRootReference &child,
    const frontend::StructuredMemoryCommunicationDecision &decision,
    frontend::MaterializedStructuredMemoryCommunicationCandidate candidate,
    const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationRecorded || !impl.sourceReference)
    return invalidOwnershipInvocation(
        "MemoryCommunication generation precedes Ownership generation");
  if (parent.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      parent.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      child.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      child.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      child.artifact != candidate.structuredProgram.identity())
    return invalidOwnershipInvocation(
        "MemoryCommunication lineage contains a foreign Structured reference");
  if (parent == child)
    return llvm::Error::success();
  if (impl.structuredReachable.find(parent) == impl.structuredReachable.end())
    return invalidOwnershipInvocation("MemoryCommunication parent has no Ownership lineage");
  auto stored = store.get(child);
  if (!stored)
    return stored.takeError();
  if (!stored->bytes().equals(
          candidate.structuredProgram.canonicalBytes().bytes()))
    return invalidOwnershipInvocation(
        "MemoryCommunication child differs from its published bytes");

  auto payload =
      frontend::encodeStructuredMemoryCommunicationDecision(decision);
  if (!payload)
    return payload.takeError();
  StructuredMemoryCommunicationDerivation derivation{parent, decision};
  auto [lineage, inserted] = impl.memoryCommunicationLineage[child].try_emplace(
      CanonicalDerivationKey{parent, std::move(*payload)}, derivation);
  if (!inserted && !(lineage->second == derivation))
    return invalidOwnershipInvocation("MemoryCommunication lineage key has conflicting decisions");
  impl.structuredReachable.insert(child);

  auto found = impl.structuredCandidates.find(child);
  if (found == impl.structuredCandidates.end()) {
    impl.structuredCandidates.try_emplace(
        child, frontend::MaterializedStructuredOwnershipCandidate{
                   std::move(candidate.structuredProgram),
                   std::move(candidate.trackedSpatialRegion),
                   {},
                   std::move(candidate.sourceProvenance)});
  } else if (found->second.structuredProgram.canonicalBytes().bytes() !=
             candidate.structuredProgram.canonicalBytes().bytes()) {
    return invalidOwnershipInvocation(
        "deduplicated MemoryCommunication child changed canonical bytes");
  }
  return llvm::Error::success();
}

llvm::Error
detail::StructuredOwnershipInvocationAccess::recordExecutionShapeCandidate(
    StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &parent, const ArtifactRootReference &child,
    std::optional<frontend::StructuredExecutionShapeDecision> decision,
    frontend::MaterializedStructuredOwnershipCandidate candidate,
    const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationRecorded || !impl.sourceReference)
    return invalidOwnershipInvocation("ExecutionShape generation precedes Ownership generation");
  if (parent.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      parent.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      child.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      child.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      child.artifact != candidate.structuredProgram.identity())
    return invalidOwnershipInvocation(
        "ExecutionShape lineage contains a foreign Structured reference");
  if (impl.structuredReachable.find(parent) == impl.structuredReachable.end())
    return invalidOwnershipInvocation("ExecutionShape parent has no Ownership lineage");
  auto stored = store.get(child);
  if (!stored)
    return stored.takeError();
  if (!stored->bytes().equals(
          candidate.structuredProgram.canonicalBytes().bytes()))
    return invalidOwnershipInvocation("ExecutionShape child differs from its published bytes");

  if (decision && parent != child) {
    auto payload = frontend::encodeStructuredExecutionShapeDecision(*decision);
    if (!payload)
      return payload.takeError();
    StructuredExecutionShapeDerivation derivation{parent, *decision};
    auto [lineage, inserted] = impl.executionShapeLineage[child].try_emplace(
        CanonicalDerivationKey{parent, std::move(*payload)}, derivation);
    if (!inserted && !(lineage->second == derivation))
      return invalidOwnershipInvocation("ExecutionShape lineage key has conflicting decisions");
  } else if (decision || parent != child) {
    return invalidOwnershipInvocation("ExecutionShape pass-through has inconsistent lineage");
  }
  impl.structuredReachable.insert(child);

  auto found = impl.structuredCandidates.find(child);
  if (found == impl.structuredCandidates.end()) {
    impl.structuredCandidates.try_emplace(child, std::move(candidate));
  } else if (found->second.structuredProgram.canonicalBytes().bytes() !=
             candidate.structuredProgram.canonicalBytes().bytes()) {
    return invalidOwnershipInvocation("deduplicated ExecutionShape child changed canonical bytes");
  }
  return llvm::Error::success();
}

llvm::Error detail::StructuredOwnershipInvocationAccess::
    recordSpecialMathAccuracyDerivation(
        StructuredOwnershipInvocation &invocation,
        const ArtifactRootReference &parent, const ArtifactRootReference &child,
        const frontend::StructuredSpecialMathAccuracyDecision &decision,
        const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationRecorded || !impl.sourceReference)
    return invalidOwnershipInvocation(
        "SpecialMathAccuracy generation precedes Ownership generation");
  if (parent.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      parent.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      child.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      child.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      parent == child)
    return invalidOwnershipInvocation(
        "SpecialMathAccuracy lineage contains invalid Structured references");
  if (impl.structuredReachable.find(parent) == impl.structuredReachable.end())
    return invalidOwnershipInvocation("SpecialMathAccuracy parent has no Structured lineage");
  auto stored = store.get(child);
  if (!stored)
    return stored.takeError();

  auto payload =
      frontend::encodeStructuredSpecialMathAccuracyDecision(decision);
  if (!payload)
    return payload.takeError();
  StructuredSpecialMathAccuracyDerivation derivation{parent, decision};
  auto [lineage, inserted] = impl.specialMathAccuracyLineage[child].try_emplace(
      CanonicalDerivationKey{parent, std::move(*payload)}, derivation);
  if (!inserted && !(lineage->second == derivation))
    return invalidOwnershipInvocation("SpecialMathAccuracy lineage key has conflicting decisions");
  impl.structuredReachable.insert(child);
  return llvm::Error::success();
}

llvm::Error detail::StructuredOwnershipInvocationAccess::
    recordSpecialMathAccuracyMechanicalCandidate(
        StructuredOwnershipInvocation &invocation,
        const ArtifactRootReference &parent, const ArtifactRootReference &child,
        const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationRecorded || !impl.sourceReference)
    return invalidOwnershipInvocation(
        "SpecialMathAccuracy generation precedes Ownership generation");
  if (parent.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      parent.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      child.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      child.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      parent == child)
    return invalidOwnershipInvocation(
        "SpecialMathAccuracy mechanical lineage contains invalid Structured "
        "references");
  if (impl.structuredReachable.find(parent) == impl.structuredReachable.end())
    return invalidOwnershipInvocation(
        "SpecialMathAccuracy mechanical parent has no Structured lineage");
  auto stored = store.get(child);
  if (!stored)
    return stored.takeError();
  auto [position, inserted] =
      impl.specialMathMechanicalParents.try_emplace(child, parent);
  if (!inserted && position->second != parent)
    return invalidOwnershipInvocation(
        "SpecialMathAccuracy mechanical child has conflicting parents");
  impl.structuredReachable.insert(child);
  return llvm::Error::success();
}

llvm::Error detail::StructuredOwnershipInvocationAccess::
    recordSpecialMathAccuracyFinalCandidate(
        StructuredOwnershipInvocation &invocation,
        const ArtifactRootReference &child,
        frontend::MaterializedOwnershipCandidate candidate,
        const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (!impl.generationRecorded || !impl.sourceReference)
    return invalidOwnershipInvocation(
        "SpecialMathAccuracy finalization precedes Ownership generation");
  if (child.schemaIdentity !=
          frontend::structuredProgramArtifactSchema.identity ||
      child.schemaVersion !=
          frontend::structuredProgramArtifactSchema.version ||
      child.artifact != candidate.structuredProgram.identity())
    return invalidOwnershipInvocation(
        "SpecialMathAccuracy final candidate has a foreign Structured root");
  if (impl.structuredReachable.find(child) == impl.structuredReachable.end())
    return invalidOwnershipInvocation(
        "SpecialMathAccuracy final candidate has no Structured lineage");
  auto stored = store.get(child);
  if (!stored)
    return stored.takeError();
  if (!stored->bytes().equals(
          candidate.structuredProgram.canonicalBytes().bytes()))
    return invalidOwnershipInvocation(
        "SpecialMathAccuracy final candidate differs from published bytes");

  lowering::ProjectedCanonicalDataflow projected{
      std::move(candidate.canonicalDataflow),
      std::move(candidate.spatialGraphs)};
  if (llvm::Error error =
          requireProjectedDataflowOwner(projected, "SpecialMathAccuracy"))
    return error;
  auto found = impl.finalCandidates.find(child);
  if (found == impl.finalCandidates.end()) {
    impl.finalCandidates.try_emplace(
        child,
        StructuredOwnershipInvocation::Impl::FinalCandidateState{
            std::move(candidate.structuredProgram),
            std::move(candidate.ownedSpatialRegion),
            std::move(candidate.blockActivityLineage),
            std::move(candidate.sourceProvenance), std::move(projected)});
  } else if (found->second.structuredProgram.canonicalBytes().bytes() !=
             candidate.structuredProgram.canonicalBytes().bytes()) {
    return invalidOwnershipInvocation(
        "deduplicated SpecialMathAccuracy candidate changed canonical bytes");
  }
  return llvm::Error::success();
}

llvm::Error
detail::StructuredOwnershipInvocationAccess::recordDataflowRewriteCandidate(
    StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &parent, const ArtifactRootReference &child,
    const dataflow::DataflowRewriteDecision &decision,
    llvm::ArrayRef<dataflow::StaticGraphLaunchRef> parentLaunches,
    llvm::ArrayRef<dataflow::StaticGraphLaunchRef> childLaunches,
    const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  if (impl.dataflowLineage.empty())
    return invalidOwnershipInvocation("Dataflow rewrite precedes D0 preparation");
  if (parent.schemaIdentity != dataflow::canonicalDataflowSchema.identity ||
      parent.schemaVersion != dataflow::canonicalDataflowSchema.version ||
      child.schemaIdentity != dataflow::canonicalDataflowSchema.identity ||
      child.schemaVersion != dataflow::canonicalDataflowSchema.version)
    return invalidOwnershipInvocation("Dataflow rewrite lineage contains a foreign reference");
  auto stored = store.get(child);
  if (!stored)
    return stored.takeError();
  return impl.dataflowLineage.recordDecision(parent, child, decision,
                                             parentLaunches, childLaunches);
}

llvm::Error detail::StructuredOwnershipInvocationAccess::primeAnalyticCandidate(
    StructuredOwnershipInvocation &invocation,
    const ArtifactRootReference &candidate, const ArtifactStore &store) {
  StructuredOwnershipInvocation::Impl &impl = *invocation.impl_;
  ++impl.evaluationTiming.analyticCalls;
  EvaluationTimer timer(impl.evaluationTiming.analyticElapsedNanoseconds);
  auto found = impl.finalCandidates.find(candidate);
  if (found == impl.finalCandidates.end())
    return llvm::Error::success();
  auto cached = evaluation::models::hasStructuredFabricAnalyticResult(
      candidate, impl.fabric.reference(), *impl.workloadReference,
      *impl.runtimeInputReference, impl.config, impl.evaluationCache());
  if (!cached)
    return cached.takeError();
  if (*cached)
    return llvm::Error::success();
  auto &state = found->second;
  std::shared_ptr<const sim::NativeStructuredProgramObservations>
      sharedObservations;
  std::optional<sim::NativeStructuredProgramObservations> ownedObservations;
  const sim::NativeStructuredProgramObservations *observations = nullptr;
  if (impl.sharedEvaluation) {
    auto profiled = impl.sharedEvaluation->profiledObservations(
        candidate, *impl.sourceReference, *impl.workloadReference,
        *impl.runtimeInputReference, state.structuredProgram,
        impl.sourceProgram, impl.workload, impl.runtimeInput);
    if (!profiled) {
      llvm::consumeError(profiled.takeError());
      return llvm::Error::success();
    }
    sharedObservations = std::move(*profiled);
    observations = sharedObservations.get();
  } else {
    auto profiled = sim::executeProfiledSelectedStructuredProgram(
        impl.runtime, state.structuredProgram, impl.sourceProgram,
        impl.workload, impl.runtimeInput);
    if (!profiled) {
      llvm::consumeError(profiled.takeError());
      return llvm::Error::success();
    }
    ownedObservations.emplace(std::move(*profiled));
    observations = &*ownedObservations;
  }
  const evaluation::models::StructuredFabricAnalyticInvocation analytic{
      *impl.workloadReference, *impl.runtimeInputReference,
      impl.workload,           impl.runtimeInput,
      impl.sourceProgram,      *impl.sourceObservations};
  return evaluation::models::primeStructuredFabricAnalyticResult(
      candidate,
      {state.structuredProgram,
       &state.projected.artifact,
       state.projected.spatialGraphs,
       {},
       observations},
      analytic, impl.fabric, impl.config, store);
}

} // namespace loom::dse
