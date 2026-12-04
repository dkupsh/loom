#ifndef LOOM_DSE_PLAN_H
#define LOOM_DSE_PLAN_H

#include "Common/ArtifactLocalReference.h"
#include "DSE/CandidateGenerator.h"
#include "DSE/PlanValue.h"
#include "DSE/PromotionAcquisition.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace loom::dse {

class ResolvedDseConfigView;
class DsePlanExecutionBuilder;

struct GeneratePlanNodeDefinition final {
  CandidateGeneratorDescriptorRef descriptor;
  std::vector<PlanInputBinding> inputBindings;
  std::vector<std::uint8_t> canonicalConfigBytes;
  ComponentViewDigest configDigest;
};

enum class PromotePurpose : std::uint32_t {
  CandidateSelection = 0,
  ModelRelease = 1,
};

struct PromotePlanNodeDefinition final {
  PromotionAcquisitionDescriptorRef acquisition;
  std::vector<PlanInputBinding> inputBindings;
  std::vector<std::uint8_t> canonicalConfigBytes;
  ComponentViewDigest configDigest;
  QualityGatePolicyRef qualityGate;
  CandidateSelectionPolicy selection;
  PromotePurpose purpose = PromotePurpose::CandidateSelection;
};

using DsePlanNodeDefinition =
    std::variant<GeneratePlanNodeDefinition, PromotePlanNodeDefinition>;

class ResolvedGeneratePlanNode final {
public:
  CandidateGeneratorDescriptorRef descriptorRef() const { return descriptor_; }
  llvm::ArrayRef<PlanInputBinding> inputBindings() const {
    return inputBindings_;
  }
  llvm::ArrayRef<std::uint8_t> canonicalConfigBytes() const {
    return canonicalConfigBytes_;
  }
  const ComponentViewDigest &configDigest() const { return configDigest_; }

private:
  ResolvedGeneratePlanNode(CandidateGeneratorDescriptorRef descriptor,
                           std::vector<PlanInputBinding> inputBindings,
                           std::vector<std::uint8_t> canonicalConfigBytes,
                           ComponentViewDigest configDigest)
      : descriptor_(descriptor), inputBindings_(std::move(inputBindings)),
        canonicalConfigBytes_(std::move(canonicalConfigBytes)),
        configDigest_(configDigest) {}

  CandidateGeneratorDescriptorRef descriptor_;
  std::vector<PlanInputBinding> inputBindings_;
  std::vector<std::uint8_t> canonicalConfigBytes_;
  ComponentViewDigest configDigest_;

  friend class ResolvedDsePlan;
};

class ResolvedPromotePlanNode final {
public:
  PromotionAcquisitionDescriptorRef acquisitionRef() const {
    return acquisitionBinding_.descriptorRef();
  }
  const ResolvedPromotionAcquisitionBinding &acquisitionBinding() const {
    return acquisitionBinding_;
  }
  llvm::ArrayRef<PlanInputBinding> inputBindings() const {
    return inputBindings_;
  }
  llvm::ArrayRef<std::uint8_t> canonicalConfigBytes() const {
    return acquisitionBinding_.canonicalConfigBytes();
  }
  const ComponentViewDigest &configDigest() const {
    return acquisitionBinding_.configDigest();
  }
  QualityGatePolicyRef qualityGateRef() const { return qualityGate_; }
  const CandidateSelectionPolicy &selection() const { return selection_; }
  llvm::ArrayRef<EvidenceObligationTemplateRef> objectiveObligations() const {
    return objectiveObligations_;
  }
  PromotePurpose purpose() const { return purpose_; }

private:
  ResolvedPromotePlanNode(
      ResolvedPromotionAcquisitionBinding acquisitionBinding,
      std::vector<PlanInputBinding> inputBindings,
      QualityGatePolicyRef qualityGate, CandidateSelectionPolicy selection,
      std::vector<EvidenceObligationTemplateRef> objectiveObligations,
      PromotePurpose purpose)
      : acquisitionBinding_(std::move(acquisitionBinding)),
        inputBindings_(std::move(inputBindings)),
        qualityGate_(std::move(qualityGate)), selection_(std::move(selection)),
        objectiveObligations_(std::move(objectiveObligations)),
        purpose_(purpose) {}

  ResolvedPromotionAcquisitionBinding acquisitionBinding_;
  std::vector<PlanInputBinding> inputBindings_;
  QualityGatePolicyRef qualityGate_;
  CandidateSelectionPolicy selection_;
  std::vector<EvidenceObligationTemplateRef> objectiveObligations_;
  PromotePurpose purpose_;

  friend class ResolvedDsePlan;
};

using ResolvedDsePlanNode =
    std::variant<ResolvedGeneratePlanNode, ResolvedPromotePlanNode>;

/// Plan admission refuses a bounded join over a Complete generator output:
/// the producer always publishes every Artifact on that slot, so only a
/// downstream selection may bound what the plan consumes.
class DsePlanCompleteOutputBounded final
    : public llvm::ErrorInfo<DsePlanCompleteOutputBounded> {
public:
  static char ID;

  explicit DsePlanCompleteOutputBounded(PlanOutputRef output)
      : output_(output) {}

  PlanOutputRef output() const { return output_; }
  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

private:
  PlanOutputRef output_;
};

/// Immutable typed use-def resolution for one ordered Generate/Promote block.
class ResolvedDsePlan final {
public:
  static llvm::Expected<ResolvedDsePlan>
  get(llvm::ArrayRef<DsePlanNodeDefinition> nodes,
      llvm::ArrayRef<EvidenceObligationTemplate> evidenceObligationTemplates,
      const ResolvedObjectiveCatalogs &objectiveCatalogs,
      llvm::ArrayRef<QualityGatePolicy> qualityGates);

  llvm::ArrayRef<ResolvedDsePlanNode> nodes() const { return nodes_; }
  const PlanValueDescriptor *resolve(PlanOutputRef output) const;
  const QualityGatePolicy *resolve(QualityGatePolicyRef gate) const;
  llvm::ArrayRef<QualityGatePolicy> qualityGatePolicies() const {
    return qualityGates_;
  }
  const ObjectiveProgram *objectiveProgram() const {
    return objectiveProgram_ ? &*objectiveProgram_ : nullptr;
  }

private:
  ResolvedDsePlan(std::vector<ResolvedDsePlanNode> nodes,
                  std::vector<std::uint64_t> outputOffsets,
                  std::vector<PlanValueDescriptor> outputs,
                  std::vector<QualityGatePolicy> qualityGates,
                  std::optional<ObjectiveProgram> objectiveProgram)
      : nodes_(std::move(nodes)), outputOffsets_(std::move(outputOffsets)),
        outputs_(std::move(outputs)), qualityGates_(std::move(qualityGates)),
        objectiveProgram_(std::move(objectiveProgram)) {}

  std::vector<ResolvedDsePlanNode> nodes_;
  std::vector<std::uint64_t> outputOffsets_;
  std::vector<PlanValueDescriptor> outputs_;
  std::vector<QualityGatePolicy> qualityGates_;
  std::optional<ObjectiveProgram> objectiveProgram_;
};

/// Exact invocation-local record for one executed Generate plan node. Valid
/// output bindings and search completeness are independent facts: an
/// incomplete invocation may retain outputs for downstream nodes.
struct GenerateInvocationRecord final {
  std::uint64_t planNodeOrdinal;
  std::vector<CandidateGeneratorInputBinding> inputBindings;
  ResolvedCandidateGeneratorBinding generatorBinding;
  std::vector<CandidateGeneratorOutputBinding> outputBindings;
  std::vector<CandidateGeneratorLineageEdge> lineageEdges;
  std::optional<CandidateGeneratorIncompleteReason> incompleteReason;
  std::optional<CandidateGeneratorInfeasibilityProof> infeasibilityProof =
      std::nullopt;
};

/// Nonsemantic execution accounting paired to one GenerateInvocationRecord by
/// exact PlanNodeRef. It remains separate from the lineage record because it
/// cannot affect candidate identity or derivation.
struct GenerateInvocationWorkSummary final {
  std::uint64_t planNodeOrdinal;
  std::vector<CandidateGeneratorWorkUnitSummary> units;
};

/// Descriptor-owned transient feedback retained only for the active in-process
/// plan result. It is deliberately absent from Journal and Manifest state.
struct GenerateInvocationFeedback final {
  std::uint64_t planNodeOrdinal;
  std::vector<std::uint8_t> canonicalPayload;
};

/// One typed derivation step of a plan candidate: the Generate node that
/// produced it, the rank its generator declared for the derivation, and the
/// canonical owner payload of the decision recorded on its lineage edge. The
/// generator-declared rank is the search order of the generator that owns it;
/// the payload, a fixed-width big-endian typed decision encoding, separates
/// derivations of equal rank.
struct CandidateLineageStep final {
  std::uint64_t planNodeOrdinal = 0;
  std::uint64_t rank = 0;
  std::vector<std::uint8_t> decision;

  friend bool operator==(const CandidateLineageStep &lhs,
                         const CandidateLineageStep &rhs) {
    return lhs.planNodeOrdinal == rhs.planNodeOrdinal &&
           lhs.rank == rhs.rank && lhs.decision == rhs.decision;
  }
  friend bool operator<(const CandidateLineageStep &lhs,
                        const CandidateLineageStep &rhs) {
    if (lhs.planNodeOrdinal != rhs.planNodeOrdinal)
      return lhs.planNodeOrdinal < rhs.planNodeOrdinal;
    if (lhs.rank != rhs.rank)
      return lhs.rank < rhs.rank;
    return lhs.decision < rhs.decision;
  }
};

/// The derivation of a candidate from the plan's exact inputs. An exact input
/// has the empty lineage, and a parent orders before each of its children.
using CandidateLineage = std::vector<CandidateLineageStep>;
/// Lineage of the candidates one plan node publishes or one input binding
/// carries. A candidate absent from the map has the empty lineage of an
/// exact plan input.
using CandidateLineages = std::map<ArtifactRootReference, CandidateLineage,
                                   decltype(&artifactRootReferenceLess)>;

class CompletedDsePlanExecution final {
public:
  CompletedDsePlanExecution(CompletedDsePlanExecution &&) = default;
  CompletedDsePlanExecution &operator=(CompletedDsePlanExecution &&) = default;
  CompletedDsePlanExecution(const CompletedDsePlanExecution &) = delete;
  CompletedDsePlanExecution &
  operator=(const CompletedDsePlanExecution &) = delete;

  bool hasOutput(PlanOutputRef output) const;
  llvm::ArrayRef<ArtifactRootReference> resolve(PlanOutputRef output) const;
  /// Canonical union of matching artifacts published by the executed nodes.
  std::vector<ArtifactRootReference>
  outputArtifacts(const ArtifactSchemaDescriptor &schema) const;
  /// Returns the invocation-local best-first order for a selected-candidate
  /// output when its Promote node used an objective total ordering. The
  /// ordinary output remains the canonical candidate set and is the only
  /// representation consumed by plan use-def edges.
  llvm::ArrayRef<ArtifactRootReference>
  resolvePreferenceOrder(PlanOutputRef output) const;
  const ComponentViewDigest &resolvedDseConfigViewDigest() const {
    return resolvedDseConfigViewDigest_;
  }
  llvm::ArrayRef<GenerateInvocationRecord> generateInvocations() const {
    return generateInvocations_;
  }
  /// Operational provenance aligned with generateInvocations(). A false value
  /// means the result was recovered/imported without dispatching provider work
  /// in this execution.
  bool generateInvocationWasDispatched(std::size_t ordinal) const;
  /// The optional typed cause of an incomplete invocation, aligned with
  /// generateInvocations(). It refines, and never replaces, the invocation's
  /// incompleteReason.
  std::optional<CandidateGeneratorIncompleteCause>
  generateInvocationIncompleteCause(std::size_t ordinal) const;
  llvm::ArrayRef<GenerateInvocationWorkSummary> generateWorkSummaries() const {
    return generateWorkSummaries_;
  }
  llvm::ArrayRef<GenerateInvocationFeedback> generateFeedback() const {
    return generateFeedback_;
  }
  /// The plan's content order of candidates bound through `input`:
  /// lexicographic derivation lineage, then artifact identity between
  /// candidates with equal lineage. A candidate's lineage is a property of
  /// the binding that delivers it: an exact input has the empty lineage and a
  /// produced input has the lineage its producer recorded, whatever order the
  /// executor recorded the nodes in. Bounded joins, generator output grants,
  /// and objective ties consume this one order.
  std::vector<ArtifactRootReference>
  contentOrder(const PlanInputBinding &input,
               llvm::ArrayRef<ArtifactRootReference> candidates) const;
  /// The lineage each candidate carries through `input`.
  CandidateLineages inputLineages(const PlanInputBinding &input) const;
  /// The lineage each Generate input carries through its own binding, the
  /// least over the bindings that deliver it. Every producer a binding names
  /// is recorded before the node is invoked, so the result does not depend on
  /// how the executor batches nodes.
  CandidateLineages
  inputLineages(llvm::ArrayRef<PlanInputBinding> bindings,
                llvm::ArrayRef<CandidateGeneratorInputBinding> inputs) const;
  /// Candidates in lineage order, then artifact identity between equal
  /// lineages. A candidate absent from `lineages` has the empty lineage.
  static std::vector<ArtifactRootReference>
  orderByLineage(const CandidateLineages &lineages,
                 llvm::ArrayRef<ArtifactRootReference> candidates);

private:
  struct GenerateNodeOutputs final {
    std::size_t invocationOrdinal;
    CandidateLineages lineages;
  };

  struct PromoteNodeOutputs final {
    std::vector<std::vector<ArtifactRootReference>> outputBindings;
    std::vector<ArtifactRootReference> preferenceOrder;
    CandidateLineages lineages;
  };

  using NodeOutputs = std::variant<GenerateNodeOutputs, PromoteNodeOutputs>;

  explicit CompletedDsePlanExecution(ComponentViewDigest digest)
      : resolvedDseConfigViewDigest_(digest) {}
  llvm::Error appendGenerate(
      GenerateInvocationRecord invocation,
      GenerateInvocationWorkSummary workSummary,
      std::optional<std::vector<std::uint8_t>> feedback,
      std::optional<CandidateGeneratorIncompleteCause> incompleteCause,
      bool dispatched, CandidateLineages inputLineages);
  void
  appendPromote(std::vector<std::vector<ArtifactRootReference>> outputBindings,
                CandidateLineages candidateLineages,
                std::vector<ArtifactRootReference> preferenceOrder = {});
  static CandidateLineages
  deriveLineages(const GenerateInvocationRecord &invocation,
                 const CandidateLineages &inputLineages);
  const CandidateLineages &nodeLineages(std::uint64_t nodeOrdinal) const;

  std::vector<NodeOutputs> nodeOutputs_;
  std::vector<GenerateInvocationRecord> generateInvocations_;
  std::vector<GenerateInvocationWorkSummary> generateWorkSummaries_;
  std::vector<GenerateInvocationFeedback> generateFeedback_;
  std::vector<bool> generateDispatched_;
  std::vector<std::optional<CandidateGeneratorIncompleteCause>>
      generateIncompleteCauses_;
  ComponentViewDigest resolvedDseConfigViewDigest_;

  friend class DsePlanExecutionBuilder;
  friend class IncompleteDsePlanExecution;
};

using DsePlanIncompleteReason =
    std::variant<CandidateGeneratorIncompleteReason,
                 PromotionAcquisitionIncompleteReason,
                 IncompleteSelectionReason>;

llvm::StringRef toString(const DsePlanIncompleteReason &reason);

/// Invocation-local transfer record for a plan that published usable outputs
/// without exhausting every candidate or Evidence domain. The resolved view
/// digest disambiguates PlanNodeRef across composed compiler selections.
struct RetainedDsePlanIncompleteness final {
  ComponentViewDigest resolvedDseConfigViewDigest;
  std::uint64_t nodeOrdinal = 0;
  DsePlanIncompleteReason reason;
};

class IncompleteDsePlanExecution final {
public:
  IncompleteDsePlanExecution(IncompleteDsePlanExecution &&) = default;
  IncompleteDsePlanExecution &
  operator=(IncompleteDsePlanExecution &&) = default;
  IncompleteDsePlanExecution(const IncompleteDsePlanExecution &) = delete;
  IncompleteDsePlanExecution &
  operator=(const IncompleteDsePlanExecution &) = delete;

  std::uint64_t nodeOrdinal() const { return nodeOrdinal_; }
  const DsePlanIncompleteReason &reason() const { return reason_; }
  bool executionStopped() const { return executionStopped_; }
  const CompletedDsePlanExecution &availableExecution() const {
    return availableExecution_;
  }
  std::size_t retainedOutputCount() const;
  llvm::ArrayRef<ArtifactRootReference>
  retainedOutput(std::size_t outputSlotOrdinal) const;
  const GenerateInvocationRecord *incompleteGenerateInvocation() const;
  const GenerateInvocationWorkSummary *incompleteGenerateWorkSummary() const;
  /// The typed cause the incomplete Generate invocation reported, if any.
  std::optional<CandidateGeneratorIncompleteCause>
  incompleteGenerateCause() const;

private:
  IncompleteDsePlanExecution(std::uint64_t nodeOrdinal,
                             DsePlanIncompleteReason reason,
                             CompletedDsePlanExecution availableExecution,
                             bool generateNode, bool executionStopped)
      : nodeOrdinal_(nodeOrdinal), reason_(std::move(reason)),
        availableExecution_(std::move(availableExecution)),
        generateNode_(generateNode), executionStopped_(executionStopped) {}

  std::uint64_t nodeOrdinal_ = 0;
  DsePlanIncompleteReason reason_;
  CompletedDsePlanExecution availableExecution_;
  bool generateNode_ = false;
  bool executionStopped_ = true;

  friend class DsePlanExecutionBuilder;
};

using DsePlanExecutionOutcome =
    std::variant<CompletedDsePlanExecution, IncompleteDsePlanExecution>;

/// Invocation-local transfer projection for InvocationManifest.
/// The component-view digest scopes every PlanNodeRef to one exact resolved
/// plan. This record is not an Artifact or a candidate identity.
class DsePlanGenerateInvocationRecords final {
public:
  const ComponentViewDigest &resolvedDseConfigViewDigest() const {
    return resolvedDseConfigViewDigest_;
  }
  llvm::ArrayRef<GenerateInvocationRecord> completed() const {
    return completed_;
  }
  llvm::ArrayRef<GenerateInvocationWorkSummary> completedWorkSummaries() const {
    return completedWorkSummaries_;
  }
  llvm::ArrayRef<GenerateInvocationRecord> incomplete() const {
    return incomplete_;
  }
  llvm::ArrayRef<GenerateInvocationWorkSummary>
  incompleteWorkSummaries() const {
    return incompleteWorkSummaries_;
  }

private:
  DsePlanGenerateInvocationRecords(
      ComponentViewDigest resolvedDseConfigViewDigest,
      std::vector<GenerateInvocationRecord> completed,
      std::vector<GenerateInvocationWorkSummary> completedWorkSummaries,
      std::vector<GenerateInvocationRecord> incomplete,
      std::vector<GenerateInvocationWorkSummary> incompleteWorkSummaries)
      : resolvedDseConfigViewDigest_(resolvedDseConfigViewDigest),
        completed_(std::move(completed)),
        completedWorkSummaries_(std::move(completedWorkSummaries)),
        incomplete_(std::move(incomplete)),
        incompleteWorkSummaries_(std::move(incompleteWorkSummaries)) {}

  ComponentViewDigest resolvedDseConfigViewDigest_;
  std::vector<GenerateInvocationRecord> completed_;
  std::vector<GenerateInvocationWorkSummary> completedWorkSummaries_;
  std::vector<GenerateInvocationRecord> incomplete_;
  std::vector<GenerateInvocationWorkSummary> incompleteWorkSummaries_;

  friend class DsePlanExecutionBuilder;
};

DsePlanGenerateInvocationRecords
takeDsePlanGenerateInvocationRecords(DsePlanExecutionOutcome outcome);

/// Projects immutable InvocationManifest records without consuming the plan
/// result retained by higher-level selection and runtime validation.
DsePlanGenerateInvocationRecords
projectDsePlanGenerateInvocationRecords(const DsePlanExecutionOutcome &outcome);

/// Derived diagnostics produced while strictly consuming immutable Generate
/// invocation records. The records and referenced Artifacts remain the only
/// semantic authority.
struct DsePlanGenerateInvocationSummary final {
  std::uint64_t planExecutions = 0;
  std::uint64_t completedInvocations = 0;
  std::uint64_t provenInfeasibleInvocations = 0;
  std::uint64_t incompleteInvocations = 0;
  std::uint64_t inputBindings = 0;
  std::uint64_t inputArtifacts = 0;
  std::uint64_t outputBindings = 0;
  std::uint64_t outputArtifacts = 0;
  std::uint64_t lineageEdges = 0;
  std::uint64_t workUnitSummaries = 0;
  std::uint64_t plannedWorkSlots = 0;
  std::uint64_t consumedWorkSlots = 0;
};

llvm::Expected<DsePlanGenerateInvocationSummary>
validateAndSummarizeDsePlanGenerateInvocations(
    llvm::ArrayRef<DsePlanGenerateInvocationRecords> records,
    const ArtifactStore &store, const BlobStore &blobs);

llvm::Expected<DsePlanExecutionOutcome>
executeDsePlan(const ResolvedDseConfigView &view, const ArtifactStore &store,
               const BlobStore &blobs);

llvm::Expected<DsePlanExecutionOutcome>
executeDsePlan(const ResolvedDseConfigView &view, const ArtifactStore &store,
               const BlobStore &blobs,
               const ExecutionControlView &executionControl);

} // namespace loom::dse

#endif // LOOM_DSE_PLAN_H
