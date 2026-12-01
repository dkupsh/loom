#include "PnR/SpatialPnrStages.h"

#include "Common/MappingDebugLog.h"
#include "Mapping/Artifact/MappingProgressAnalysis.h"
#include "PnR/FabricTopologyQualityDiagnostic.h"
#include "PnR/CorrectionObservation.h"

namespace loom::pnr {
namespace {

enum class FreezeFailureKind : std::uint8_t {
  Invalid,
  ProvenInfeasible,
  Internal,
};

struct FreezeFailure final {
  FreezeFailureKind kind = FreezeFailureKind::Internal;
  std::string diagnostic;
};

std::string errorMessage(const llvm::ErrorInfoBase &error) {
  std::string message;
  llvm::raw_string_ostream stream(message);
  error.log(stream);
  return stream.str();
}

FreezeFailure classifyFreezeFailure(llvm::Error error) {
  FreezeFailure result;
  llvm::handleAllErrors(
      std::move(error),
      [&](const SpatialPnrFreezeFailure &failure) {
        result.kind = failure.kind() == SpatialPnrFreezeFailureKind::Invalid
                          ? FreezeFailureKind::Invalid
                          : FreezeFailureKind::ProvenInfeasible;
        result.diagnostic = errorMessage(failure);
      },
      [&](const llvm::ErrorInfoBase &failure) {
        result.kind = FreezeFailureKind::Internal;
        result.diagnostic = errorMessage(failure);
      });
  return result;
}

} // namespace

SpatialPnrPreRestartResult
freezeSpatialPnrRestarts(const SpatialPnrGenerationInputs &inputs) {
  const SpatialPnrGenerationAccounting accounting;
  std::optional<FabricDerivedContextBundle> ownedContexts;
  const FabricDerivedContextBundle *derivedContexts = inputs.derivedContexts;
  if (!derivedContexts) {
    DerivedContextCacheAccess staticAccess;
    DerivedContextCacheAccess timingAccess;
    auto built = buildFabricDerivedContextBundle(
        inputs.fabric, inputs.physicalTiming, &staticAccess, &timingAccess);
    if (!built) {
      FreezeFailure failure = classifyFreezeFailure(built.takeError());
      switch (failure.kind) {
      case FreezeFailureKind::Invalid:
        return SpatialPnrGenerationOutcome{InvalidSpatialPnrGeneration{
            InvalidSpatialPnrGenerationReason::FrozenInput, accounting,
            std::move(failure.diagnostic)}};
      case FreezeFailureKind::ProvenInfeasible:
        return SpatialPnrGenerationOutcome{ProvenInfeasibleSpatialMapping{
            accounting, std::move(failure.diagnostic), std::nullopt,
            SpatialPnrInfeasibilityProofKind::FrozenDerivedContext}};
      case FreezeFailureKind::Internal:
        return SpatialPnrGenerationOutcome{InternalSpatialPnrGeneration{
            InternalSpatialPnrGenerationReason::FrozenModelConstruction,
            accounting, std::move(failure.diagnostic)}};
      }
    }
    ownedContexts.emplace(std::move(*built));
    derivedContexts = &*ownedContexts;
    emitFabricDerivedContextStatistics(
        *derivedContexts, mapping_debug::Stage::SpatialPnr, staticAccess.hits,
        staticAccess.misses, timingAccess.hits, timingAccess.misses);
  } else {
    emitFabricDerivedContextStatistics(
        *derivedContexts, mapping_debug::Stage::SpatialPnr, 1, 0, 1, 0);
  }

  if (inputs.emitTopologyQualityDiagnostic &&
      inputs.topologyQualityDiagnostic) {
    emitFabricTopologyQuality(*inputs.topologyQualityDiagnostic,
                              mapping_debug::Stage::SpatialPnr);
  } else if (inputs.emitTopologyQualityDiagnostic) {
    if (const auto *topology = derivedContexts->topologyQualityDiagnostic())
      emitFabricTopologyQuality(*topology, mapping_debug::Stage::SpatialPnr);
  }
  llvm::Expected<FrozenSpatialPnrProblemHandle> problem =
      inputs.preparedActiveProblem
          ? llvm::Expected<FrozenSpatialPnrProblemHandle>(
                inputs.preparedActiveProblem)
          : freezeSpatialPnrProblem(inputs.dataflow, inputs.techMapping,
                                    inputs.fabric, inputs.physicalTiming,
                                    inputs.config, inputs.constraints,
                                    derivedContexts);
  if (!problem) {
    FreezeFailure failure = classifyFreezeFailure(problem.takeError());
    switch (failure.kind) {
    case FreezeFailureKind::Invalid:
      return SpatialPnrGenerationOutcome{InvalidSpatialPnrGeneration{
          InvalidSpatialPnrGenerationReason::FrozenInput, accounting,
          std::move(failure.diagnostic)}};
    case FreezeFailureKind::ProvenInfeasible:
      return SpatialPnrGenerationOutcome{ProvenInfeasibleSpatialMapping{
          accounting, std::move(failure.diagnostic), std::nullopt,
          SpatialPnrInfeasibilityProofKind::FrozenActiveProblem}};
    case FreezeFailureKind::Internal:
      return SpatialPnrGenerationOutcome{InternalSpatialPnrGeneration{
          InternalSpatialPnrGenerationReason::FrozenModelConstruction,
          accounting, std::move(failure.diagnostic)}};
    }
  }
  if (inputs.preparedActiveProblem) {
    if (llvm::Error error = revalidateFrozenSpatialPnrCacheHit(
            **problem, inputs.dataflow, inputs.techMapping, inputs.fabric,
            inputs.physicalTiming, inputs.config, inputs.constraints))
      return SpatialPnrGenerationOutcome{InvalidSpatialPnrGeneration{
          InvalidSpatialPnrGenerationReason::FrozenInput, accounting,
          llvm::toString(std::move(error))}};
  }
  emitSpatialActiveProblemStatistics(**problem,
                                     mapping_debug::Stage::SpatialPnr,
                                     inputs.preparedActiveProblem ? 1 : 0,
                                     inputs.preparedActiveProblem ? 0 : 1);
  if (inputs.executionControl.stopRequested())
    return SpatialPnrInterruptionStage::FrozenModelConstruction;

  return SpatialPnrPreparedProblem{std::move(*problem),
                                   std::move(ownedContexts)};
}

std::optional<SpatialPnrGenerationOutcome>
checkSpatialPnrPreRestart(const FrozenSpatialPnrProblem &problem,
                          const SpatialPnrGenerationInputs &inputs) {
  const SpatialPnrGenerationAccounting accounting;
  if (inputs.config.policy().search.correctionPolicy())
    if (const auto &failure = correctionObservationAdmission(problem))
      return SpatialPnrGenerationOutcome{UnsupportedSpatialPnrGeneration{
          std::holds_alternative<CorrectionOutOfCatalog>(*failure)
              ? UnsupportedSpatialPnrGenerationReason::OutOfCatalog
              : UnsupportedSpatialPnrGenerationReason::ObservationUnrepresentable,
          accounting, describeCorrectionObservationFailure(*failure)}};

  if (std::optional<std::string> unsupported =
          unsupportedSpatialExactRepairDomain(problem))
    return SpatialPnrGenerationOutcome{UnsupportedSpatialPnrGeneration{
        UnsupportedSpatialPnrGenerationReason::ExactRepairCapability,
        accounting, std::move(*unsupported)}};

  switch (problem.progressBasis().kind) {
  case ::loom::mapping::MappingDataflowProgressBasisKind::Acyclic:
  case ::loom::mapping::MappingDataflowProgressBasisKind::InitializedFeedback:
    break;
  case ::loom::mapping::MappingDataflowProgressBasisKind::Cyclic:
    ::loom::mapping::emitMappingDataflowProgressBasisDiagnostic(
        problem.progressBasis(), inputs.dataflow,
        mapping_debug::Stage::SpatialPnr);
    return SpatialPnrGenerationOutcome{IncompleteSpatialPnrGeneration{
        IncompleteSpatialPnrGenerationReason::ProofNotEstablished, accounting,
        "proof_not_established: cyclic Dataflow basis requires a typed "
        "progress breaker"}};
  }

  return std::nullopt;
}

SpatialPnrPreRestartResult
prepareSpatialPnrRestarts(const SpatialPnrGenerationInputs &inputs) {
  auto frozen = freezeSpatialPnrRestarts(inputs);
  if (const auto *prepared = std::get_if<SpatialPnrPreparedProblem>(&frozen))
    if (auto failed = checkSpatialPnrPreRestart(*prepared->problem, inputs))
      return std::move(*failed);
  return frozen;
}

} // namespace loom::pnr
