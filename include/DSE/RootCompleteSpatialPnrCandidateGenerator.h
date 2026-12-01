#ifndef LOOM_DSE_ROOTCOMPLETESPATIALPNRCANDIDATEGENERATOR_H
#define LOOM_DSE_ROOTCOMPLETESPATIALPNRCANDIDATEGENERATOR_H

#include "DSE/CandidateGenerator.h"
#include "PnR/PnrConfig.h"

#include <optional>

namespace loom::dse {

inline constexpr CandidateGeneratorKind
    rootCompleteSpatialPnrCandidateGeneratorKind(7);

/// The kind 7 descriptor of one registry. The staged shape adds the
/// `policy_bundle` slot and the `SpatialCorrectionTrace` output of every
/// Spatial invocation it runs.
const CandidateGeneratorDescriptor &
rootCompleteSpatialPnrCandidateGeneratorDescriptor(
    CandidateGeneratorRegistry registry = CandidateGeneratorRegistry::Public);
/// Registers both registry shapes of kind 7.
llvm::Error registerRootCompleteSpatialPnrCandidateGenerator();

/// Binds the input slots of the selected registry shape. A policy bundle
/// needs a shape that declares `policy_bundle`.
llvm::Expected<std::vector<CandidateGeneratorInputBinding>>
bindRootCompleteSpatialPnrCandidateGeneratorInputs(
    llvm::ArrayRef<ArtifactRootReference> techMappingCandidates,
    const ArtifactRootReference &fabric,
    const ArtifactRootReference &physicalTimingProfile,
    const std::optional<ArtifactRootReference> &policyBundle = std::nullopt,
    CandidateGeneratorRegistry registry = CandidateGeneratorRegistry::Public);

llvm::Expected<ResolvedCandidateGeneratorBinding>
resolveRootCompleteSpatialPnrCandidateGeneratorBinding(
    const ::loom::pnr::ResolvedPnrConfigView &config,
    CandidateGeneratorRegistry registry = CandidateGeneratorRegistry::Public);

} // namespace loom::dse

#endif // LOOM_DSE_ROOTCOMPLETESPATIALPNRCANDIDATEGENERATOR_H
