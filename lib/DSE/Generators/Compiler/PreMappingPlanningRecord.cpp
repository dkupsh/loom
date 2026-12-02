#include "DSE/PreMappingExploration.h"

#include "Common/ArtifactLocalReference.h"
#include "Frontend/IR/StructuredProgramArtifact.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <cstdint>
#include <optional>
#include <vector>

// The planning-record vocabulary of Pre-Mapping exploration: disposition and
// boundary spellings, the terminal-outcome predicate, and the stable candidate
// identity that Application activation recomputes.

namespace loom::dse {
namespace {

constexpr llvm::StringLiteral candidateIdentityDescriptor{
    "loom.dse.pre_mapping_candidate_identity.2"};

void appendIdentityU64(std::vector<std::uint8_t> &bytes, std::uint64_t value) {
  for (unsigned index = 0; index != 8; ++index)
    bytes.push_back(static_cast<std::uint8_t>(value >> (index * 8)));
}

void appendIdentityBytes(std::vector<std::uint8_t> &bytes,
                         llvm::ArrayRef<std::uint8_t> value) {
  appendIdentityU64(bytes, value.size());
  bytes.insert(bytes.end(), value.begin(), value.end());
}

void appendIdentityRoot(std::vector<std::uint8_t> &bytes,
                        const ArtifactRootReference &reference) {
  appendIdentityBytes(bytes, encodeArtifactRootReference(reference));
}

void appendIdentityOptionalRoot(
    std::vector<std::uint8_t> &bytes,
    const std::optional<ArtifactRootReference> &reference) {
  bytes.push_back(reference ? 1 : 0);
  if (reference)
    appendIdentityRoot(bytes, *reference);
}

} // namespace

llvm::StringRef toString(PreMappingCandidatePlanningDisposition value) {
  switch (value) {
  case PreMappingCandidatePlanningDisposition::Retained:
    return "retained";
  case PreMappingCandidatePlanningDisposition::HeuristicPruned:
    return "heuristic_pruned";
  case PreMappingCandidatePlanningDisposition::CoordinateBudget:
    return "coordinate_budget";
  case PreMappingCandidatePlanningDisposition::OwnershipGenerationBudget:
    return "ownership_generation_budget";
  case PreMappingCandidatePlanningDisposition::ProgramMaterializationBudget:
    return "program_materialization_budget";
  case PreMappingCandidatePlanningDisposition::AnalyticEvaluationBudget:
    return "analytic_evaluation_budget";
  case PreMappingCandidatePlanningDisposition::FunctionalReplayBudget:
    return "functional_replay_budget";
  case PreMappingCandidatePlanningDisposition::DataflowPromotionBudget:
    return "dataflow_promotion_budget";
  case PreMappingCandidatePlanningDisposition::MappingPairBudget:
    return "mapping_pair_budget";
  case PreMappingCandidatePlanningDisposition::ExactGateRejected:
    return "exact_gate_rejected";
  case PreMappingCandidatePlanningDisposition::Unsupported:
    return "unsupported";
  case PreMappingCandidatePlanningDisposition::Unknown:
    return "unknown";
  case PreMappingCandidatePlanningDisposition::CancelledOrTimeout:
    return "cancelled_or_timeout";
  }
  llvm_unreachable("unknown pre-Mapping candidate disposition");
}

llvm::StringRef toString(PreMappingCheckpointBoundary value) {
  switch (value) {
  case PreMappingCheckpointBoundary::CoordinatePlanning:
    return "coordinate_planning";
  case PreMappingCheckpointBoundary::OwnershipGeneration:
    return "ownership_generation";
  case PreMappingCheckpointBoundary::EvidencePromotion:
    return "evidence_promotion";
  case PreMappingCheckpointBoundary::DataflowPromotion:
    return "dataflow_promotion";
  case PreMappingCheckpointBoundary::MappingAdmission:
    return "mapping_admission";
  case PreMappingCheckpointBoundary::FunctionalReplay:
    return "functional_replay";
  }
  llvm_unreachable("unknown pre-Mapping checkpoint boundary");
}

bool PreMappingCoordinateOutcome::hasTypedTerminalOutcome() const {
  return !llvm::is_contained(
             conditions,
             PreMappingCoordinateTerminalCondition::NoTypedRefusal) &&
         (!ownershipRefusals.empty() || !scheduleRefusals.empty() ||
          functionalMismatches || !conditions.empty());
}

llvm::Expected<ComponentViewDigest> computePreMappingCandidateIdentity(
    const PreMappingCandidatePlanningRecord &record,
    const ArtifactRootReference &sourceProgram,
    const ArtifactRootReference &fabric, const ArtifactRootReference &workload,
    const ArtifactRootReference &runtimeInput,
    const ComponentViewDigest &frontierPolicyDigest) {
  // Invocation roots and policy are provenance context, not candidate
  // identity. Keep the parameters at this API boundary so callers can still
  // validate the exact invocation tuple around the semantic join.
  (void)sourceProgram;
  (void)fabric;
  (void)workload;
  (void)runtimeInput;
  (void)frontierPolicyDigest;
  std::vector<std::uint8_t> bytes;
  appendIdentityOptionalRoot(bytes, record.structuredProgram);
  appendIdentityOptionalRoot(bytes, record.canonicalDataflow);

  std::vector<std::vector<std::uint8_t>> roots;
  roots.reserve(record.ownedProtocolRoots.size());
  for (const frontend::StructuredEntityRef &root : record.ownedProtocolRoots)
    roots.push_back(frontend::encodeStructuredEntityRef(root));
  llvm::sort(roots);
  appendIdentityU64(bytes, roots.size());
  for (const std::vector<std::uint8_t> &root : roots)
    appendIdentityBytes(bytes, root);

  bytes.push_back(record.projection ? 1 : 0);
  if (record.projection)
    appendIdentityBytes(bytes, record.projection->identity.bytes());
  // Logical-domain facts and verified spectrum classifications are evaluation
  // evidence. They deliberately do not alter the stable candidate identity.
  return computeComponentViewDigest({reinterpret_cast<const std::uint8_t *>(
                                         candidateIdentityDescriptor.data()),
                                     candidateIdentityDescriptor.size()},
                                    bytes);
}

} // namespace loom::dse
