#include "SpatialPnrReplay.h"

#include "PnR/MappingObjective.h"

#include "llvm/ADT/ArrayRef.h"

#include <algorithm>

namespace loom::pnr {
namespace {

ArtifactRootReference root(const ArtifactSchemaDescriptor &schema,
                           const ArtifactIdentity &identity) {
  return {schema.identity.str(), schema.version, identity};
}

InternalSpatialPnrGeneration
replayMismatch(const char *diagnostic,
               const SpatialPnrGenerationAccounting &accounting = {}) {
  return {InternalSpatialPnrGenerationReason::ReplayMismatch, accounting,
          diagnostic};
}

} // namespace

SpatialPnrReplayInvocation
describeSpatialPnrReplayInvocation(const SpatialPnrGenerationInputs &inputs) {
  const auto &objective = mappingObjectiveRegistryDescriptor();
  const auto configBytes = inputs.config.canonicalViewBytes();
  return {
      root(::dataflow::canonicalDataflowSchema, inputs.dataflow.identity()),
      root(mapping::mappingArtifactSchema, inputs.techMapping.identity()),
      root(fabric::fabricArtifactSchema, inputs.fabric.identity()),
      root(mapping::mappingConstraintSetSchema, inputs.constraints.identity()),
      llvm::toStringRef(inputs.config.schemaDescriptorBytes()).str(),
      {configBytes.begin(), configBytes.end()},
      inputs.config.digest(),
      inputs.config.spatialAnnealingReplayDescriptor().str(),
      spatialPnrFreezeDescriptor().str(),
      llvm::toStringRef(inputs.physicalTiming.schemaDescriptorBytes()).str(),
      inputs.physicalTiming.digest(),
      objective.identity.str(),
      {objective.schemaMajor, objective.schemaMinor},
      LOOM_ORTOOLS_SOURCE_COMMIT,
      deriveDeterministicWorkBudgetView(inputs.config),
      inputs.maximumCandidatePublications};
}

std::optional<SpatialPnrReplayResult>
describeSpatialPnrReplayResult(const SpatialPnrGenerationOutcome &outcome) {
  if (const auto *result = std::get_if<GeneratedSpatialMappings>(&outcome))
    return SpatialPnrReplayResult{
        result->candidates, result->termination,
        result->formalAccounting.value_or(result->accounting),
        result->terminationCause};
  if (const auto *result =
          std::get_if<ProvenInfeasibleSpatialMapping>(&outcome))
    return SpatialPnrReplayResult{
        {},
        result->proofKind,
        result->formalAccounting.value_or(result->accounting)};
  if (const auto *result =
          std::get_if<IncompleteSpatialPnrGeneration>(&outcome))
    return SpatialPnrReplayResult{{}, result->reason, result->accounting,
                                  result->terminationCause};
  if (const auto *result =
          std::get_if<UnsupportedSpatialPnrGeneration>(&outcome))
    return SpatialPnrReplayResult{{}, result->reason, result->accounting};
  return std::nullopt;
}

namespace detail {

std::optional<InternalSpatialPnrGeneration>
checkSpatialPnrReplayInvocation(const SpatialPnrGenerationInputs &inputs) {
  if (inputs.config.spatialAnnealingReplayDescriptor().empty())
    return replayMismatch(
        "direct Spatial replay requires a Spatial annealing view");
  const auto &expected = inputs.replayExpectation->invocation;
  const auto actual = describeSpatialPnrReplayInvocation(inputs);
  if (expected.dataflow != actual.dataflow ||
      expected.techMapping != actual.techMapping ||
      expected.fabric != actual.fabric ||
      expected.constraints != actual.constraints)
    return replayMismatch("Spatial replay artifact tuple differs");
  if (expected.configDescriptor != actual.configDescriptor ||
      expected.annealingDescriptor != actual.annealingDescriptor)
    return replayMismatch("Spatial replay descriptor pair differs");
  if (expected.configBytes != actual.configBytes ||
      expected.configDigest != actual.configDigest)
    return replayMismatch("Spatial replay config view differs");
  if (expected.timingDescriptor != actual.timingDescriptor ||
      expected.timingDigest != actual.timingDigest)
    return replayMismatch("Spatial replay physical timing profile differs");
  if (expected.freezeDescriptor != actual.freezeDescriptor ||
      expected.objectiveRegistry != actual.objectiveRegistry ||
      expected.objectiveRegistryVersion != actual.objectiveRegistryVersion ||
      expected.solverBuild != actual.solverBuild)
    return replayMismatch("Spatial replay provider identity differs");
  if (expected.maximumCandidatePublications !=
      actual.maximumCandidatePublications)
    return replayMismatch("Spatial replay publication cap differs");
  if (!std::equal(expected.workLimits.begin(), expected.workLimits.end(),
                  actual.workLimits.begin(), actual.workLimits.end(),
                  [](const auto &lhs, const auto &rhs) {
                    return lhs.unit == rhs.unit && lhs.limit == rhs.limit;
                  }))
    return replayMismatch("Spatial replay semantic work limits differ");
  return std::nullopt;
}

SpatialPnrGenerationOutcome
finishSpatialPnrReplay(const SpatialPnrReplayResult &expected,
                       SpatialPnrGenerationOutcome outcome,
                       const SpatialPnrReplayPublications &publications) {
  const auto actual = describeSpatialPnrReplayResult(outcome);
  if (!actual)
    return outcome;
  if (actual->candidates != expected.candidates ||
      !(actual->outcome == expected.outcome) ||
      !(actual->formalAccounting == expected.formalAccounting) ||
      actual->terminationCause != expected.terminationCause)
    return replayMismatch(
        "Spatial replay formal result differs",
        std::visit([](const auto &result) { return result.accounting; },
                   outcome));
  publications.deliver();
  return outcome;
}

void SpatialPnrReplayPublications::prepare(std::uint32_t restartCount) {
  if (buffer_ && observer_)
    publications_.resize(restartCount);
}

void SpatialPnrReplayPublications::notify(
    std::uint32_t ordinal, const ArtifactRootReference &reference,
    const std::optional<dse::ObjectiveVector> &objective) {
  if (!observer_)
    return;
  const auto finalizedAt = std::chrono::steady_clock::now();
  if (buffer_)
    publications_[ordinal] = Publication{reference, objective, finalizedAt};
  else
    observer_(reference, objective, finalizedAt);
}

void SpatialPnrReplayPublications::deliver() const {
  for (const auto &publication : publications_)
    if (publication)
      observer_(publication->reference, publication->objective,
                publication->finalizedAt);
}

} // namespace detail
} // namespace loom::pnr
