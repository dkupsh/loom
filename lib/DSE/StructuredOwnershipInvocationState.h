#ifndef LOOM_DSE_STRUCTUREDOWNERSHIPINVOCATIONSTATE_H
#define LOOM_DSE_STRUCTUREDOWNERSHIPINVOCATIONSTATE_H

#include "DSE/StructuredOwnershipInvocationInternal.h"

#include <chrono>
#include <limits>
#include <map>
#include <set>

namespace loom::dse::detail {

llvm::Error invalidOwnershipInvocation(const llvm::Twine &message);

class EvaluationTimer final {
public:
  explicit EvaluationTimer(std::uint64_t &elapsed)
      : elapsed_(elapsed), start_(std::chrono::steady_clock::now()) {}

  ~EvaluationTimer() {
    const auto duration = std::chrono::steady_clock::now() - start_;
    const auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           duration)
                           .count();
    if (nanos <= 0)
      return;
    const auto delta = static_cast<std::uint64_t>(nanos);
    if (elapsed_ > std::numeric_limits<std::uint64_t>::max() - delta)
      elapsed_ = std::numeric_limits<std::uint64_t>::max();
    else
      elapsed_ += delta;
  }

private:
  std::uint64_t &elapsed_;
  std::chrono::steady_clock::time_point start_;
};

struct ArtifactReferenceLess final {
  bool operator()(const ArtifactRootReference &lhs,
                  const ArtifactRootReference &rhs) const {
    return artifactRootReferenceLess(lhs, rhs);
  }
};

using ArtifactReferenceSet =
    std::set<ArtifactRootReference, ArtifactReferenceLess>;

struct CanonicalDerivationKey final {
  ArtifactRootReference parent;
  std::vector<std::uint8_t> ownerPayload;
};

struct CanonicalDerivationKeyLess final {
  bool operator()(const CanonicalDerivationKey &lhs,
                  const CanonicalDerivationKey &rhs) const {
    if (artifactRootReferenceLess(lhs.parent, rhs.parent))
      return true;
    if (artifactRootReferenceLess(rhs.parent, lhs.parent))
      return false;
    return lhs.ownerPayload < rhs.ownerPayload;
  }
};

template <typename Derivation>
using CanonicalDerivationSet =
    std::map<CanonicalDerivationKey, Derivation, CanonicalDerivationKeyLess>;

template <typename Derivation>
using CanonicalDerivationIndex =
    std::map<ArtifactRootReference, CanonicalDerivationSet<Derivation>,
             ArtifactReferenceLess>;

struct DataflowReplayKeyLess final {
  bool
  operator()(const std::pair<ArtifactRootReference, ArtifactRootReference> &lhs,
             const std::pair<ArtifactRootReference, ArtifactRootReference> &rhs)
      const {
    if (artifactRootReferenceLess(lhs.first, rhs.first))
      return true;
    if (artifactRootReferenceLess(rhs.first, lhs.first))
      return false;
    return artifactRootReferenceLess(lhs.second, rhs.second);
  }
};

} // namespace loom::dse::detail

namespace loom::dse {

class StructuredOwnershipInvocation::Impl final {
public:
  struct FinalCandidateState final {
    frontend::StructuredProgramCandidate structuredProgram;
    std::optional<frontend::StructuredEntityRef> ownedSpatialRegion;
    std::vector<frontend::StructuredBlockActivityLineage> blockActivityLineage;
    std::vector<frontend::StructuredOperationSourceProvenance> sourceProvenance;
    lowering::ProjectedCanonicalDataflow projected;
  };

  struct ResolvedLineage final {
    std::vector<StructuredOwnershipDerivation> ownership;
    std::vector<StructuredExecutionShapeDerivation> executionShape;
    std::vector<StructuredSpecialMathAccuracyDerivation> specialMathAccuracy;
    std::vector<StructuredScheduleDerivation> schedule;
    std::vector<StructuredMemoryCommunicationDerivation> memoryCommunication;
  };

  Impl(InvocationRuntime runtime,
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
      : runtime(runtime), generationParent(generationParent),
        sourceProgram(sourceProgram), workload(workload),
        runtimeInput(runtimeInput), fabric(fabric), config(config),
        lowering(lowering), candidateWorkerCount(candidateWorkerCount),
        functionalReplayLimits(functionalReplayLimits),
        sourceProvenance(sourceProvenance.begin(), sourceProvenance.end()),
        sharedEvaluation(sharedEvaluation), executionControl(executionControl),
        generationParentFunctionallyVerified(
            generationParentFunctionallyVerified),
        localEvaluationCache(runtime),
        structuredCandidates(&artifactRootReferenceLess),
        materialized(&artifactRootReferenceLess),
        specialMathMechanicalParents(&artifactRootReferenceLess),
        finalCandidates(&artifactRootReferenceLess),
        selectedFunctionalReplays(&artifactRootReferenceLess),
        logicalThreadDomainFacts(&artifactRootReferenceLess) {}

  InvocationRuntime runtime;
  const frontend::StructuredProgramCandidate &generationParent;
  const frontend::StructuredProgramCandidate &sourceProgram;
  const sim::CanonicalSimulationWorkload &workload;
  const sim::CanonicalSimulationRuntimeInput &runtimeInput;
  const fabric::FinalizedFabricRoot &fabric;
  const ResolvedConfig &config;
  lowering::CanonicalDataflowLoweringOptions lowering;
  std::uint32_t candidateWorkerCount;
  StructuredFunctionalReplayBudget functionalReplayLimits;
  std::vector<frontend::StructuredOperationSourceProvenance> sourceProvenance;
  const StructuredOwnershipSharedEvaluation *sharedEvaluation = nullptr;
  ExecutionControlView executionControl;
  bool generationParentFunctionallyVerified = true;
  evaluation::models::StructuredEvaluationInvocationCache localEvaluationCache;

  evaluation::models::StructuredEvaluationInvocationCache &evaluationCache() {
    return sharedEvaluation ? sharedEvaluation->cache() : localEvaluationCache;
  }

  std::optional<ArtifactRootReference> generationParentReference;
  std::optional<ArtifactRootReference> sourceReference;
  std::optional<ArtifactRootReference> workloadReference;
  std::optional<ArtifactRootReference> runtimeInputReference;
  std::string entrySymbol;
  std::optional<sim::NativeStructuredProgramObservations>
      ownedSourceObservations;
  const sim::NativeStructuredProgramObservations *sourceObservations = nullptr;
  std::optional<sim::NativeStructuredProgramObservations>
      generationParentObservations;
  std::uint64_t sourceNativeExecutionCount = 0;
  StructuredOwnershipEvaluationTiming evaluationTiming;
  bool generationRecorded = false;
  StructuredOwnershipActiveDomain activeDomain =
      StructuredOwnershipActiveDomain::NonEmpty;
  std::vector<StructuredOwnershipCandidateDisposition> dispositions;
  std::vector<StructuredOwnershipFinalizationRejection> finalizationRejections;
  std::vector<frontend::StructuredScopRefusal> scheduleRefusals;
  std::map<ArtifactRootReference,
           frontend::MaterializedStructuredOwnershipCandidate,
           decltype(&artifactRootReferenceLess)>
      structuredCandidates;
  std::map<ArtifactRootReference, frontend::MaterializedOwnershipCandidate,
           decltype(&artifactRootReferenceLess)>
      materialized;
  detail::CanonicalDerivationIndex<StructuredOwnershipDerivation> ownershipLineage;
  detail::CanonicalDerivationIndex<StructuredExecutionShapeDerivation>
      executionShapeLineage;
  detail::CanonicalDerivationIndex<StructuredSpecialMathAccuracyDerivation>
      specialMathAccuracyLineage;
  std::map<ArtifactRootReference, ArtifactRootReference,
           decltype(&artifactRootReferenceLess)>
      specialMathMechanicalParents;
  detail::CanonicalDerivationIndex<StructuredScheduleDerivation> scheduleLineage;
  detail::CanonicalDerivationIndex<StructuredMemoryCommunicationDerivation>
      memoryCommunicationLineage;
  detail::StructuredOwnershipDataflowLineageIndex dataflowLineage;
  std::map<ArtifactRootReference, FinalCandidateState,
           decltype(&artifactRootReferenceLess)>
      finalCandidates;
  std::map<ArtifactRootReference, sim::SourceBackedDfgValidationResult,
           decltype(&artifactRootReferenceLess)>
      selectedFunctionalReplays;
  std::map<ArtifactRootReference, bool, decltype(&artifactRootReferenceLess)>
      logicalThreadDomainFacts;
  detail::ArtifactReferenceSet structuredReachable;
  detail::ArtifactReferenceSet primedCandidates;
  std::set<std::pair<ArtifactRootReference, ArtifactRootReference>,
           detail::DataflowReplayKeyLess>
      primedDataflowCandidates;

  llvm::Expected<ResolvedLineage>
  resolveLineage(const ArtifactRootReference &candidate) const;

  llvm::Expected<std::optional<std::vector<DataflowRewriteDerivation>>>
  tryResolveDataflowLineage(const ArtifactRootReference &structuredParent,
                            const ArtifactRootReference &candidate) const;

  llvm::Expected<std::vector<DataflowRewriteDerivation>>
  resolveDataflowLineage(const ArtifactRootReference &structuredParent,
                         const ArtifactRootReference &candidate) const;
};

} // namespace loom::dse

#endif // LOOM_DSE_STRUCTUREDOWNERSHIPINVOCATIONSTATE_H
