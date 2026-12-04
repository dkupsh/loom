#include "DSE/ResolvedConfigView.h"

#include "DSE/MappingCandidateGenerator.h"
#include "DSE/RootCompleteSpatialPnrCandidateGenerator.h"
#include "DSE/SpatialMappingFeedbackCandidateGenerator.h"
#include "DSE/SpatialPnrConfig.h"

#include "Config/ResolvedConfig.h"

namespace loom::dse {

llvm::Error validateDseSpatialPnrProjection(const ResolvedConfig &config) {
  if (config.dse.spatialPnr.search.spatialAnnealingOptions())
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "DSE Spatial PnR requires the exact 16.0 component view");
  return llvm::Error::success();
}

llvm::Expected<ResolvedDseConfigView>
projectResolvedDseConfigView(const ResolvedConfig &config) {
  for (const auto &node : config.dse.planNodes) {
    const auto *generate = std::get_if<GeneratePlanNodeDefinition>(&node);
    if (!generate)
      continue;
    const auto kind = generate->descriptor.kind();
    if (kind == spatialPnrCandidateGeneratorKind ||
        kind == rootCompleteSpatialPnrCandidateGeneratorKind ||
        kind == spatialMappingFeedbackCandidateGeneratorKind)
      if (auto error = validateDseSpatialPnrProjection(config))
        return std::move(error);
  }
  return ResolvedDseConfigView::get(
      config.dse.modelAuthorizations, config.dse.evidenceObligationTemplates,
      config.dse.objectiveCatalogs, config.dse.qualityGatePolicies,
      config.dse.planNodes);
}

} // namespace loom::dse
