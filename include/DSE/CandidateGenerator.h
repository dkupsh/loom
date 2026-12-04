#ifndef LOOM_DSE_CANDIDATEGENERATOR_H
#define LOOM_DSE_CANDIDATEGENERATOR_H

#include "Common/Artifact.h"
#include "Common/BlobDigest.h"
#include "Common/BlobStore.h"
#include "Common/ComponentViewDigest.h"
#include "Common/ExecutionControl.h"
#include "Common/ProviderForm.h"
#include "DSE/PlanValue.h"
#include "Evaluation/ModelParameterBundle.h"
#include "ExternalTool/InvocationBundle.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace loom {
class ArtifactStore;
}

namespace loom::dse {

class ResolvedCandidateGeneratorBinding;

/// Host-local capacity capped by the invocation's admitted CPU budget.
/// Providers may cap this further by their canonical work slots.
std::uint32_t
defaultCandidateWorkerCount(ExecutionResourceBudget executionBudget = {});

inline constexpr ArtifactSchemaDescriptor candidateGeneratorDescriptorSchema{
    "loom.candidate_generator_descriptor", SchemaVersion{3, 5}};

class CandidateGeneratorKind final {
public:
  explicit constexpr CandidateGeneratorKind(std::uint32_t ordinal)
      : ordinal_(ordinal) {}

  constexpr std::uint32_t ordinal() const { return ordinal_; }

  friend constexpr bool operator==(CandidateGeneratorKind lhs,
                                   CandidateGeneratorKind rhs) {
    return lhs.ordinal_ == rhs.ordinal_;
  }
  friend constexpr bool operator!=(CandidateGeneratorKind lhs,
                                   CandidateGeneratorKind rhs) {
    return !(lhs == rhs);
  }
  friend constexpr bool operator<(CandidateGeneratorKind lhs,
                                  CandidateGeneratorKind rhs) {
    return lhs.ordinal_ < rhs.ordinal_;
  }

private:
  std::uint32_t ordinal_;
};

class CandidateGeneratorInputSlotRef final {
public:
  explicit constexpr CandidateGeneratorInputSlotRef(std::uint32_t ordinal)
      : ordinal_(ordinal) {}
  constexpr std::uint32_t ordinal() const { return ordinal_; }

  friend constexpr bool operator==(CandidateGeneratorInputSlotRef lhs,
                                   CandidateGeneratorInputSlotRef rhs) {
    return lhs.ordinal_ == rhs.ordinal_;
  }
  friend constexpr bool operator!=(CandidateGeneratorInputSlotRef lhs,
                                   CandidateGeneratorInputSlotRef rhs) {
    return !(lhs == rhs);
  }

private:
  std::uint32_t ordinal_;
};

class CandidateGeneratorOutputSlotRef final {
public:
  explicit constexpr CandidateGeneratorOutputSlotRef(std::uint32_t ordinal)
      : ordinal_(ordinal) {}
  constexpr std::uint32_t ordinal() const { return ordinal_; }

  friend constexpr bool operator==(CandidateGeneratorOutputSlotRef lhs,
                                   CandidateGeneratorOutputSlotRef rhs) {
    return lhs.ordinal_ == rhs.ordinal_;
  }
  friend constexpr bool operator!=(CandidateGeneratorOutputSlotRef lhs,
                                   CandidateGeneratorOutputSlotRef rhs) {
    return !(lhs == rhs);
  }

private:
  std::uint32_t ordinal_;
};

class CandidateGeneratorWorkUnitRef final {
public:
  explicit constexpr CandidateGeneratorWorkUnitRef(std::uint32_t ordinal)
      : ordinal_(ordinal) {}
  constexpr std::uint32_t ordinal() const { return ordinal_; }

  friend constexpr bool operator==(CandidateGeneratorWorkUnitRef lhs,
                                   CandidateGeneratorWorkUnitRef rhs) {
    return lhs.ordinal_ == rhs.ordinal_;
  }

private:
  std::uint32_t ordinal_;
};

struct CandidateGeneratorInputBinding final {
  CandidateGeneratorInputSlotRef slot;
  std::vector<ArtifactRootReference> artifacts;
};

/// One plan-derived bound for an output slot. A missing maximum means that
/// every provider-owned candidate remains observable by at least one consumer.
struct CandidateGeneratorOutputDemand final {
  CandidateGeneratorOutputSlotRef slot;
  std::optional<std::uint64_t> maximumArtifacts;
};


struct CandidateGeneratorInputSlotDescriptor final {
  CandidateGeneratorInputSlotRef slot;
  llvm::StringRef semanticRole;
  PlanValueRole role;
  const ArtifactSchemaDescriptor *schema;
  PlanValueCardinality cardinality;
  const evaluation::ModelParameterContractRef *modelParameterContract = nullptr;
  std::optional<CalibrationPartitionRole> calibrationPartitionRole =
      std::nullopt;
};

/// Whether a plan may bound how many Artifacts a producer publishes on one
/// output slot. A `Complete` slot always carries every Artifact its
/// invocation produced; a consumer bounds only what it consumes, through a
/// downstream selection.
enum class CandidateGeneratorOutputBound : std::uint8_t {
  PlanBounded,
  Complete,
};

struct CandidateGeneratorOutputSlotDescriptor final {
  CandidateGeneratorOutputSlotRef slot;
  llvm::StringRef semanticRole;
  PlanValueRole role;
  const ArtifactSchemaDescriptor *schema;
  PlanValueCardinality cardinality;
  const evaluation::ModelParameterContractRef *modelParameterContract = nullptr;
  std::optional<CalibrationPartitionRole> calibrationPartitionRole =
      std::nullopt;
  CandidateGeneratorOutputBound bound = CandidateGeneratorOutputBound::PlanBounded;
};

enum class CandidateGeneratorDeterminism : std::uint32_t {
  Deterministic,
  IndependentReplicates,
};

struct CandidateGeneratorWorkUnitDescriptor final {
  CandidateGeneratorWorkUnitRef unit;
  llvm::StringRef spelling;
};

/// Invocation-local execution accounting for one descriptor-owned work-unit
/// kind. Counts summarize logical slots, not policy limits or wall time. A
/// provider plans an admitted slot before its atomic owner boundary and
/// consumes it only after that boundary executes.
struct CandidateGeneratorWorkUnitSummary final {
  CandidateGeneratorWorkUnitRef unit;
  std::uint64_t planned = 0;
  std::uint64_t consumed = 0;

  friend bool operator==(const CandidateGeneratorWorkUnitSummary &lhs,
                         const CandidateGeneratorWorkUnitSummary &rhs) {
    return lhs.unit == rhs.unit && lhs.planned == rhs.planned &&
           lhs.consumed == rhs.consumed;
  }
};

/// Whether a generator's lineage edges define the plan's content order for
/// bounded cuts. A generator whose declared ranks and typed decisions express
/// its own search order declares `GeneratorRanked`; every other generator's
/// outputs carry no content key, so cuts over them stay in artifact identity
/// order.
enum class CandidateLineageContentOrder : std::uint8_t {
  Unordered,
  GeneratorRanked,
};

struct CandidateGeneratorOwnerLineagePayloadContract final {
  llvm::ArrayRef<std::uint8_t> schemaDescriptorBytes;
  llvm::Error (*validateCanonical)(
      llvm::ArrayRef<std::uint8_t>, const ArtifactRootReference &output,
      llvm::ArrayRef<ArtifactRootReference> canonicalParents,
      const ArtifactStore &store);
  CandidateLineageContentOrder contentOrder =
      CandidateLineageContentOrder::Unordered;
};

/// Descriptor-owned validation for one invocation-local hardware-demand or
/// other search-feedback payload. The payload is never persisted by the
/// generic controller; a domain-specific bounded reopen may consume it before
/// the invocation ends.
struct CandidateGeneratorOwnerFeedbackPayloadContract final {
  llvm::ArrayRef<std::uint8_t> schemaDescriptorBytes;
  llvm::Error (*validateCanonical)(
      llvm::ArrayRef<std::uint8_t>,
      llvm::ArrayRef<CandidateGeneratorInputBinding> canonicalInputs,
      const ArtifactStore &store);
};

class CandidateGeneratorInfeasibilityProofKindRef final {
public:
  explicit constexpr CandidateGeneratorInfeasibilityProofKindRef(
      std::uint32_t ordinal)
      : ordinal_(ordinal) {}
  constexpr std::uint32_t ordinal() const { return ordinal_; }

  friend constexpr bool
  operator==(CandidateGeneratorInfeasibilityProofKindRef lhs,
             CandidateGeneratorInfeasibilityProofKindRef rhs) {
    return lhs.ordinal_ == rhs.ordinal_;
  }
  friend constexpr bool
  operator!=(CandidateGeneratorInfeasibilityProofKindRef lhs,
             CandidateGeneratorInfeasibilityProofKindRef rhs) {
    return !(lhs == rhs);
  }

private:
  std::uint32_t ordinal_;
};

/// Descriptor-owned proof that the exact invocation has no feasible output.
/// The generic controller preserves the owner-local kind and canonical witness
/// bytes without interpreting either one.
struct CandidateGeneratorInfeasibilityProof final {
  CandidateGeneratorInfeasibilityProofKindRef kind;
  std::vector<std::uint8_t> witness;

  friend bool operator==(const CandidateGeneratorInfeasibilityProof &lhs,
                         const CandidateGeneratorInfeasibilityProof &rhs) {
    return lhs.kind == rhs.kind && lhs.witness == rhs.witness;
  }
};

struct CandidateGeneratorOwnerInfeasibilityProofContract final {
  llvm::ArrayRef<std::uint8_t> schemaDescriptorBytes;
  llvm::Error (*validateCanonical)(
      const CandidateGeneratorInfeasibilityProof &proof,
      llvm::ArrayRef<CandidateGeneratorInputBinding> canonicalInputs,
      const ResolvedCandidateGeneratorBinding &binding,
      const ArtifactStore &store, const BlobStore &blobs);
};

struct CandidateGeneratorOwnerOutcomeContract;
struct CandidateGeneratorDescriptor;

class CandidateGeneratorDescriptorRef final {
public:
  static llvm::Expected<CandidateGeneratorDescriptorRef>
  get(const ArtifactSchemaDescriptor &descriptorSchema,
      CandidateGeneratorKind kind);

  const ArtifactSchemaDescriptor &descriptorSchema() const {
    return descriptorSchema_;
  }
  CandidateGeneratorKind kind() const { return kind_; }
  const CandidateGeneratorDescriptor *descriptor() const;

  friend bool operator==(const CandidateGeneratorDescriptorRef &lhs,
                         const CandidateGeneratorDescriptorRef &rhs) {
    return lhs.descriptorSchema_ == rhs.descriptorSchema_ &&
           lhs.kind_ == rhs.kind_;
  }
  friend bool operator!=(const CandidateGeneratorDescriptorRef &lhs,
                         const CandidateGeneratorDescriptorRef &rhs) {
    return !(lhs == rhs);
  }

private:
  CandidateGeneratorDescriptorRef(ArtifactSchemaDescriptor descriptorSchema,
                                  CandidateGeneratorKind kind)
      : descriptorSchema_(descriptorSchema), kind_(kind) {}

  ArtifactSchemaDescriptor descriptorSchema_;
  CandidateGeneratorKind kind_;
};

struct CandidateGeneratorDescriptor final {
  CandidateGeneratorKind kind;
  llvm::StringRef spelling;
  llvm::StringRef implementationSemanticIdentity;
  llvm::ArrayRef<CandidateGeneratorInputSlotDescriptor> inputSlots;
  llvm::ArrayRef<CandidateGeneratorOutputSlotDescriptor> outputSlots;
  ResolvedDseConfigViewContract resolvedConfigView;
  CandidateGeneratorDeterminism determinism;
  llvm::ArrayRef<CandidateGeneratorWorkUnitDescriptor> workUnits;
  const CandidateGeneratorOwnerLineagePayloadContract *ownerLineagePayload =
      nullptr;
  /// The closed provider form of this descriptor, recovered from the exact
  /// registry descriptor reference before any implementation lookup.
  ProviderForm providerForm;
  const CandidateGeneratorOwnerFeedbackPayloadContract *ownerFeedbackPayload =
      nullptr;
  const CandidateGeneratorOwnerOutcomeContract *ownerOutcome = nullptr;
  const CandidateGeneratorOwnerInfeasibilityProofContract
      *ownerInfeasibilityProof = nullptr;

  CandidateGeneratorDescriptorRef reference() const;
  const CandidateGeneratorInputSlotDescriptor *
  findInputSlot(CandidateGeneratorInputSlotRef slot) const;
  const CandidateGeneratorOutputSlotDescriptor *
  findOutputSlot(CandidateGeneratorOutputSlotRef slot) const;
};

llvm::Error registerCandidateGeneratorDescriptor(
    const CandidateGeneratorDescriptor &descriptor);
const CandidateGeneratorDescriptor *
findCandidateGeneratorDescriptor(CandidateGeneratorKind kind);

llvm::Error validateCandidateGeneratorInputBindings(
    CandidateGeneratorDescriptorRef descriptor,
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputBindings);

class ResolvedCandidateGeneratorBinding final {
public:
  static llvm::Expected<ResolvedCandidateGeneratorBinding>
  get(CandidateGeneratorDescriptorRef descriptor,
      llvm::ArrayRef<std::uint8_t> canonicalConfigBytes,
      const ComponentViewDigest &configDigest);

  CandidateGeneratorDescriptorRef descriptorRef() const { return descriptor_; }
  llvm::ArrayRef<std::uint8_t> canonicalConfigBytes() const {
    return canonicalConfigBytes_;
  }
  const ComponentViewDigest &configDigest() const { return configDigest_; }

private:
  ResolvedCandidateGeneratorBinding(
      CandidateGeneratorDescriptorRef descriptor,
      std::vector<std::uint8_t> canonicalConfigBytes,
      ComponentViewDigest configDigest)
      : descriptor_(descriptor),
        canonicalConfigBytes_(std::move(canonicalConfigBytes)),
        configDigest_(configDigest) {}

  CandidateGeneratorDescriptorRef descriptor_;
  std::vector<std::uint8_t> canonicalConfigBytes_;
  ComponentViewDigest configDigest_;
};

/// A descriptor callback rejected the exact input closure of one invocation,
/// which makes the invocation Invalid. The slot names the input whose binding
/// the descriptor's resolved config view does not admit.
class CandidateGeneratorInvalidInput final
    : public llvm::ErrorInfo<CandidateGeneratorInvalidInput> {
public:
  static char ID;

  CandidateGeneratorInvalidInput(CandidateGeneratorInputSlotRef slot,
                                 std::string message)
      : slot_(slot), message_(std::move(message)) {}

  CandidateGeneratorInputSlotRef slot() const { return slot_; }
  llvm::StringRef detail() const { return message_; }
  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

private:
  CandidateGeneratorInputSlotRef slot_;
  std::string message_;
};

/// The strict imports of every Artifact bound to a contracted input slot of
/// one invocation, produced once at the generator boundary by
/// adoptCandidateGeneratorInputs. The provider callback and finalized-work
/// publication consume these handles; neither imports the bundle again.
class CandidateGeneratorAdoptedInputs final {
public:
  /// The adopted bundles of one input slot in canonical binding order; empty
  /// for a slot without a parameter contract.
  llvm::ArrayRef<evaluation::FinalizedModelParameterBundle>
  bundles(CandidateGeneratorInputSlotRef slot) const;

  /// Requires these handles to have been adopted for the binding's exact
  /// descriptor and to hold, for every contracted slot including an empty
  /// one, exactly the bound references under the slot's contract.
  llvm::Error
  validateBinds(const ResolvedCandidateGeneratorBinding &binding,
                llvm::ArrayRef<CandidateGeneratorInputBinding> inputs) const;

private:
  CandidateGeneratorAdoptedInputs(
      CandidateGeneratorDescriptorRef descriptor,
      std::vector<std::vector<evaluation::FinalizedModelParameterBundle>>
          slots)
      : descriptor_(descriptor), slots_(std::move(slots)) {}

  CandidateGeneratorDescriptorRef descriptor_;
  std::vector<std::vector<evaluation::FinalizedModelParameterBundle>> slots_;

  friend llvm::Expected<CandidateGeneratorAdoptedInputs>
  adoptCandidateGeneratorInputs(
      llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
      const ResolvedCandidateGeneratorBinding &binding,
      const ArtifactStore &store, const BlobStore &blobs);
};

/// Validates the input bindings and strict-imports every contracted input
/// through its Artifact-family importer, checking the slot's exact parameter
/// contract.
llvm::Expected<CandidateGeneratorAdoptedInputs> adoptCandidateGeneratorInputs(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    const ArtifactStore &store, const BlobStore &blobs);

/// Immutable invocation policy derived from the resolved plan. Output demand
/// is semantic visibility policy owned by that plan and bounds provider work
/// only when the provider contract explicitly permits it. Interruption and
/// resource budgets remain transient execution policy. None is mutable
/// candidate state. The generator boundary attaches the adopted contracted
/// inputs before it calls the provider.
class CandidateGeneratorInvocationView final {
public:
  constexpr CandidateGeneratorInvocationView() = default;
  constexpr CandidateGeneratorInvocationView(
      ExecutionControlView executionControl,
      llvm::ArrayRef<CandidateGeneratorOutputDemand> outputDemands,
      ExecutionResourceBudget executionBudget = {},
      llvm::ArrayRef<CandidateGeneratorInputBinding> allocationOrder = {})
      : executionControl_(executionControl), outputDemands_(outputDemands),
        executionBudget_(executionBudget), allocationOrder_(allocationOrder) {}

  ExecutionControlView executionControl() const { return executionControl_; }
  bool stopRequested() const { return executionControl_.stopRequested(); }
  std::optional<std::uint64_t>
  maximumOutputArtifacts(CandidateGeneratorOutputSlotRef slot) const;
  llvm::ArrayRef<CandidateGeneratorOutputDemand> outputDemands() const {
    return outputDemands_;
  }
  ExecutionResourceBudget executionBudget() const { return executionBudget_; }
  /// The canonical input set of one slot in the plan's content order (see
  /// CompletedDsePlanExecution::contentOrder). A provider that allocates a
  /// finite output grant across several inputs visits them in this order. An
  /// invocation outside a plan has no derivation lineage, so the content
  /// order is the canonical identity order of `inputs`.
  llvm::ArrayRef<ArtifactRootReference>
  allocationOrder(llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
                  CandidateGeneratorInputSlotRef slot) const;
  /// The bundles the generator boundary adopted for one contracted slot.
  llvm::ArrayRef<evaluation::FinalizedModelParameterBundle>
  adoptedBundles(CandidateGeneratorInputSlotRef slot) const {
    return adoptedInputs_ ? adoptedInputs_->bundles(slot)
                          : llvm::ArrayRef<
                                evaluation::FinalizedModelParameterBundle>();
  }
  CandidateGeneratorInvocationView
  withAdoptedInputs(const CandidateGeneratorAdoptedInputs &adopted) const {
    CandidateGeneratorInvocationView view = *this;
    view.adoptedInputs_ = &adopted;
    return view;
  }

private:
  ExecutionControlView executionControl_;
  llvm::ArrayRef<CandidateGeneratorOutputDemand> outputDemands_;
  ExecutionResourceBudget executionBudget_;
  llvm::ArrayRef<CandidateGeneratorInputBinding> allocationOrder_;
  const CandidateGeneratorAdoptedInputs *adoptedInputs_ = nullptr;
};

struct CandidateGeneratorOutputBinding final {
  CandidateGeneratorOutputSlotRef slot;
  std::vector<ArtifactRootReference> artifacts;
};

enum class CandidateGeneratorLineageEdgeKind : std::uint32_t {
  MechanicalDerivation = 0,
  CandidateDecision = 1,
};

struct CandidateGeneratorLineageEdge final {
  CandidateGeneratorLineageEdgeKind kind;
  CandidateGeneratorOutputSlotRef outputSlot;
  ArtifactRootReference output;
  std::vector<ArtifactRootReference> parents;
  std::vector<std::uint8_t> ownerPayload;
  /// The generator-declared content rank of this derivation: its position in
  /// the generator's own search order, lower first. The generator is the sole
  /// owner of this order; bounded plan cuts read it through
  /// CompletedDsePlanExecution::contentOrder. It is carried data and never
  /// orders edges canonically. A generator without a content order declares
  /// every rank zero.
  std::uint64_t rank = 0;

  friend bool operator==(const CandidateGeneratorLineageEdge &lhs,
                         const CandidateGeneratorLineageEdge &rhs) {
    return lhs.kind == rhs.kind && lhs.outputSlot == rhs.outputSlot &&
           lhs.output == rhs.output && lhs.parents == rhs.parents &&
           lhs.ownerPayload == rhs.ownerPayload && lhs.rank == rhs.rank;
  }
};

/// Refusal of a persisted record that carries lineage edges, such as an
/// InvocationManifest or a finalized-work recovery record, whose schema
/// version is not the current one. An earlier minor version of the current
/// major predates generator-declared lineage ranks: its ranks cannot be
/// reconstructed without rerunning the generator, so it is never imported.
class LineageRecordVersionError final
    : public llvm::ErrorInfo<LineageRecordVersionError> {
public:
  static char ID;

  LineageRecordVersionError(std::string schemaIdentity, SchemaVersion found,
                            SchemaVersion current)
      : schemaIdentity_(std::move(schemaIdentity)), found_(found),
        current_(current) {}

  llvm::StringRef schemaIdentity() const { return schemaIdentity_; }
  SchemaVersion found() const { return found_; }
  SchemaVersion current() const { return current_; }
  bool predatesLineageRanks() const {
    return found_.major == current_.major && found_.minor < current_.minor;
  }

  void log(llvm::raw_ostream &os) const override;
  std::error_code convertToErrorCode() const override;

private:
  std::string schemaIdentity_;
  SchemaVersion found_;
  SchemaVersion current_;
};

/// Admits exactly the current version of one lineage-carrying record schema.
llvm::Error admitLineageRecordVersion(llvm::StringRef schemaIdentity,
                                      SchemaVersion found,
                                      SchemaVersion current);

/// Descriptor-owned closure across all canonical output slots and lineage
/// edges. Per-slot cardinality and per-edge payload validation remain generic;
/// this contract owns semantic relations that span several output artifacts.
enum class CandidateGeneratorOutcomeKind : std::uint8_t {
  Completed = 0,
  ProvenInfeasible = 1,
  Incomplete = 2,
};

struct CandidateGeneratorOwnerOutcomeContract final {
  llvm::ArrayRef<std::uint8_t> schemaDescriptorBytes;
  llvm::Error (*validateCanonical)(
      llvm::ArrayRef<CandidateGeneratorInputBinding> canonicalInputs,
      llvm::ArrayRef<CandidateGeneratorOutputBinding> canonicalOutputs,
      llvm::ArrayRef<CandidateGeneratorLineageEdge> canonicalLineageEdges,
      CandidateGeneratorOutcomeKind outcomeKind, const ArtifactStore &store);
};

struct CompletedCandidateGeneratorResult final {
  std::vector<CandidateGeneratorOutputBinding> outputBindings;
  std::vector<CandidateGeneratorLineageEdge> lineageEdges;
};

enum class CandidateGeneratorIncompleteReason : std::uint32_t {
  ProofNotEstablished = 0,
  SemanticLimitReached = 1,
  ProviderUnavailable = 2,
  Unsupported = 3,
  ExecutionFailed = 4,
  CancelledOrTimeout = 5,
};

llvm::StringRef candidateGeneratorIncompleteReasonSpelling(
    CandidateGeneratorIncompleteReason reason);

/// Optional typed cause refining a generic incomplete reason. It never changes
/// the reason's classification, and an incomplete result without a known
/// cause carries none.
enum class CandidateGeneratorIncompleteCause : std::uint8_t {
  /// A fixed, deterministic search budget of the generator was exhausted
  /// before the search reached a decision. It is not an infeasibility proof.
  SearchBudgetExceeded,
};

/// The canonical spelling owner of CandidateGeneratorIncompleteCause, used by
/// every persisted encoding.
llvm::StringRef candidateGeneratorIncompleteCauseSpelling(
    CandidateGeneratorIncompleteCause cause);
std::optional<CandidateGeneratorIncompleteCause>
parseCandidateGeneratorIncompleteCause(llvm::StringRef spelling);

struct IncompleteCandidateGeneratorResult final {
  CandidateGeneratorIncompleteReason reason;
  std::vector<CandidateGeneratorOutputBinding> retainedOutputBindings;
  std::vector<CandidateGeneratorLineageEdge> lineageEdges;
  std::optional<CandidateGeneratorIncompleteCause> cause = std::nullopt;
};

struct ProvenInfeasibleCandidateGeneratorResult final {
  std::vector<CandidateGeneratorOutputBinding> outputBindings;
  CandidateGeneratorInfeasibilityProof proof;
};

using CandidateGeneratorProviderOutcome =
    std::variant<CompletedCandidateGeneratorResult,
                 ProvenInfeasibleCandidateGeneratorResult,
                 IncompleteCandidateGeneratorResult>;

/// One transient provider report: the outcome variant plus exactly one dense
/// work summary outside it. The descriptor owns the stable work-unit
/// ordinals; the provider is the sole runtime observation source of the
/// planned and consumed counts; InvocationManifest remains the sole
/// persistent owner.
struct CandidateGeneratorProviderResult final {
  CandidateGeneratorProviderOutcome outcome;
  std::vector<CandidateGeneratorWorkUnitSummary> workSummary;
  /// Optional descriptor-owned transient feedback. It is validated against
  /// the exact invocation inputs, excluded from Artifact and journal identity,
  /// and unavailable to terminal replay unless promoted by its semantic owner.
  std::optional<std::vector<std::uint8_t>> ownerFeedback = std::nullopt;
  /// True only when this result came from an actual provider invocation or
  /// external tool execution in the current process. Recovery/import of a
  /// terminal work record leaves it false. This is operational provenance;
  /// it never participates in candidate identity or persisted recovery bytes.
  bool dispatched = false;
};

using CandidateGeneratorProviderFunction =
    llvm::Expected<CandidateGeneratorProviderResult> (*)(
        llvm::ArrayRef<CandidateGeneratorInputBinding>,
        const ResolvedCandidateGeneratorBinding &, const ArtifactStore &,
        const BlobStore &, const CandidateGeneratorInvocationView &);

/// The external prepare callable of one ExternalPrepareImport generator. It
/// materializes one deterministic finalized bundle and never executes a
/// process, publishes an output Artifact, or publishes Evidence.
using CandidateGeneratorPrepareFunction =
    llvm::Expected<external_tool::PreparedExternalToolInvocation> (*)(
        llvm::ArrayRef<CandidateGeneratorInputBinding>,
        const ResolvedCandidateGeneratorBinding &, const ArtifactStore &,
        const BlobStore &,
        const external_tool::ExternalToolPreparationContext &);

/// The external import callable of one ExternalPrepareImport generator. It
/// receives the full typed closure again, validates the current durable
/// generation of the exact prepared bundle, and returns the provider result.
/// This form is reserved for recovery when no live execution receipt exists.
using CandidateGeneratorImportFunction =
    llvm::Expected<CandidateGeneratorProviderResult> (*)(
        llvm::ArrayRef<CandidateGeneratorInputBinding>,
        const ResolvedCandidateGeneratorBinding &,
        const external_tool::PreparedExternalToolInvocation &,
        const ArtifactStore &, const BlobStore &);

/// The receipt-bound import callable for a generator invocation executed in
/// the current process. It must pass the sealed execution observation to the
/// strict ExternalTool importer instead of adopting the durable generation.
using CandidateGeneratorImportWithExecutionFunction =
    llvm::Expected<CandidateGeneratorProviderResult> (*)(
        llvm::ArrayRef<CandidateGeneratorInputBinding>,
        const ResolvedCandidateGeneratorBinding &,
        const external_tool::PreparedExternalToolInvocation &,
        const external_tool::ExternalToolInvocationExecutionObservation &,
        const ArtifactStore &, const BlobStore &);

/// Re-executes one recorded in-process invocation from the decisions its
/// recorded outputs carry, without adopting the contracted inputs, and
/// returns the replayed result only when it reproduces the record. A record
/// that carries no replayable decisions yields no result. The provider owns
/// which records it can replay and the typed failure classes.
using CandidateGeneratorReplayFunction =
    llvm::Expected<std::optional<CandidateGeneratorProviderResult>> (*)(
        llvm::ArrayRef<CandidateGeneratorInputBinding>,
        const ResolvedCandidateGeneratorBinding &,
        const CandidateGeneratorProviderResult &, const ArtifactStore &,
        const BlobStore &, const CandidateGeneratorInvocationView &);

/// The closed provider implementation forms. The registered form must match
/// the descriptor's provider form exactly. An in-process provider may also
/// replay its recorded invocations.
struct CandidateGeneratorInProcessProvider final {
  CandidateGeneratorProviderFunction invoke;
  CandidateGeneratorReplayFunction replay = nullptr;

  friend bool operator==(const CandidateGeneratorInProcessProvider &lhs,
                         const CandidateGeneratorInProcessProvider &rhs) {
    return lhs.invoke == rhs.invoke && lhs.replay == rhs.replay;
  }
};

struct CandidateGeneratorExternalPrepareImportProvider final {
  CandidateGeneratorPrepareFunction prepare;
  CandidateGeneratorImportFunction import;
  CandidateGeneratorImportWithExecutionFunction importWithExecution = nullptr;

  friend bool
  operator==(const CandidateGeneratorExternalPrepareImportProvider &lhs,
             const CandidateGeneratorExternalPrepareImportProvider &rhs) {
    return lhs.prepare == rhs.prepare && lhs.import == rhs.import &&
           lhs.importWithExecution == rhs.importWithExecution;
  }
};

using CandidateGeneratorProviderImplementation =
    std::variant<CandidateGeneratorInProcessProvider,
                 CandidateGeneratorExternalPrepareImportProvider>;

struct CandidateGeneratorProvider final {
  CandidateGeneratorDescriptorRef descriptor;
  CandidateGeneratorProviderImplementation implementation;
};

llvm::Error
registerCandidateGeneratorProvider(const CandidateGeneratorProvider &provider);

/// Invokes the exact registered in-process provider and canonicalizes every
/// typed output set. Missing implementation is a typed Incomplete outcome
/// with the mechanically derived all-zero work summary; an
/// ExternalPrepareImport provider is never invoked through this facade. The
/// overloads without adopted inputs adopt them at this boundary first.
llvm::Expected<CandidateGeneratorProviderResult>
invokeCandidateGenerator(llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
                         const ResolvedCandidateGeneratorBinding &binding,
                         const CandidateGeneratorAdoptedInputs &adopted,
                         const ArtifactStore &store, const BlobStore &blobs,
                         const CandidateGeneratorInvocationView &invocation);

llvm::Expected<CandidateGeneratorProviderResult>
invokeCandidateGenerator(llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
                         const ResolvedCandidateGeneratorBinding &binding,
                         const ArtifactStore &store, const BlobStore &blobs);

llvm::Expected<CandidateGeneratorProviderResult>
invokeCandidateGenerator(llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
                         const ResolvedCandidateGeneratorBinding &binding,
                         const ArtifactStore &store, const BlobStore &blobs,
                         const ExecutionControlView &executionControl);

llvm::Expected<CandidateGeneratorProviderResult>
invokeCandidateGenerator(llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
                         const ResolvedCandidateGeneratorBinding &binding,
                         const ArtifactStore &store, const BlobStore &blobs,
                         const CandidateGeneratorInvocationView &invocation);

/// Lineage replay of one recorded in-process invocation: validates the input
/// bindings without adopting contracted inputs, re-executes the registered
/// provider's replay from the decisions the record carries, validates the
/// replayed result like a live one, and requires the record's lineage to
/// equal the replayed lineage. The provider requires the record's status,
/// outputs, and work as its replay contract defines; a mismatch is its typed
/// failure. No result means the provider declares no replay or the record
/// carries no replayable decisions.
llvm::Expected<std::optional<CandidateGeneratorProviderResult>>
replayCandidateGeneratorInvocation(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    const CandidateGeneratorProviderResult &recorded,
    const ArtifactStore &store, const BlobStore &blobs,
    const CandidateGeneratorInvocationView &invocation = {});

llvm::Error validateCandidateGeneratorWorkSummary(
    CandidateGeneratorDescriptorRef descriptor,
    llvm::ArrayRef<CandidateGeneratorWorkUnitSummary> summary);

/// Revalidates a complete provider report at an owner-controlled persistence
/// boundary. Canonical set ordering is restored in-place before the caller
/// compares or publishes the result. The overload without adopted inputs is
/// cold revalidation: it adopts the contracted inputs through their importer.
llvm::Error validateCandidateGeneratorProviderResult(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    CandidateGeneratorProviderResult &result, const ArtifactStore &store,
    const BlobStore &blobs);

llvm::Error validateCandidateGeneratorProviderResult(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    const CandidateGeneratorAdoptedInputs &adopted,
    CandidateGeneratorProviderResult &result, const ArtifactStore &store,
    const BlobStore &blobs);

/// Prepares one deterministic finalized invocation bundle through the exact
/// registered ExternalPrepareImport provider. The descriptor form is
/// validated before any provider lookup; the caller alone decides whether,
/// where, and when to execute run.sh.
llvm::Expected<external_tool::PreparedExternalToolInvocation>
prepareCandidateGeneratorInvocation(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    const ArtifactStore &store, const BlobStore &blobs,
    const external_tool::ExternalToolPreparationContext &context);

/// Strictly imports one prepared invocation through the exact registered
/// ExternalPrepareImport provider and validates the provider result against
/// the full typed closure.
llvm::Expected<CandidateGeneratorProviderResult>
importCandidateGeneratorInvocation(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    const external_tool::PreparedExternalToolInvocation &prepared,
    const ArtifactStore &store, const BlobStore &blobs);

/// Receipt-bound import for a just-executed invocation. The provider must pass
/// the sealed observation to the strict ExternalTool importer; a provider
/// without this callback is valid only for recovery import.
llvm::Expected<CandidateGeneratorProviderResult>
importCandidateGeneratorInvocation(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    const external_tool::PreparedExternalToolInvocation &prepared,
    const external_tool::ExternalToolInvocationExecutionObservation &execution,
    const ArtifactStore &store, const BlobStore &blobs);

/// The canonical key bytes of one descriptor reference under the shared
/// owner-local registry reference framing: u64be identity length, exact
/// registry identity bytes, u32be major and minor schema versions, and the
/// u32be owner-local kind.
std::vector<std::uint8_t> canonicalCandidateGeneratorDescriptorReferenceBytes(
    CandidateGeneratorDescriptorRef reference);

/// The mechanically derived binding identity of one resolved generator
/// binding: SHA-256 over the "loom.candidate_generator_binding.v1\0" domain
/// prefix and the length-framed canonical descriptor-reference and
/// resolved-config-view bytes. Never caller-authored.
BlobDigest deriveCandidateGeneratorBindingIdentity(
    CandidateGeneratorDescriptorRef descriptor,
    llvm::ArrayRef<std::uint8_t> canonicalConfigBytes);

/// Derives the complete external-tool semantic contract from the exact typed
/// generator invocation. The descriptor must select ExternalPrepareImport;
/// adapters consume the returned value without encoding any semantic field.
llvm::Expected<external_tool::ExternalToolSemanticContract>
deriveExternalToolSemanticContract(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding);

/// Strictly revalidates one immutable invocation record at an external
/// consumption boundary. The check imports every exact input, output, parent,
/// and internal lineage target; it does not create another record authority.
llvm::Error validateCanonicalCandidateGeneratorInvocation(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    llvm::ArrayRef<CandidateGeneratorOutputBinding> outputs,
    llvm::ArrayRef<CandidateGeneratorLineageEdge> lineageEdges, bool completed,
    const std::optional<CandidateGeneratorInfeasibilityProof>
        &infeasibilityProof,
    const ArtifactStore &store, const BlobStore &blobs);

llvm::Error validateCanonicalCandidateGeneratorInvocation(
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    llvm::ArrayRef<CandidateGeneratorOutputBinding> outputs,
    llvm::ArrayRef<CandidateGeneratorLineageEdge> lineageEdges, bool completed,
    const ArtifactStore &store);

} // namespace loom::dse

#endif // LOOM_DSE_CANDIDATEGENERATOR_H
