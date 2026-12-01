#ifndef LOOM_DSE_ROOTCOMPLETESPATIALPNRCANDIDATEGENERATOR_H
#define LOOM_DSE_ROOTCOMPLETESPATIALPNRCANDIDATEGENERATOR_H

#include "DSE/CandidateGenerator.h"
#include "PnR/PnrConfig.h"

#include <optional>

namespace loom::dse {

inline constexpr CandidateGeneratorKind
    rootCompleteSpatialPnrCandidateGeneratorKind(7);

const CandidateGeneratorDescriptor &
rootCompleteSpatialPnrCandidateGeneratorDescriptor();
/// The staged registry shape of kind 7: the public slots plus
/// `policy_bundle`, and the `SpatialCorrectionTrace` output of every Spatial
/// invocation it runs.
const CandidateGeneratorDescriptor &
stagedRootCompleteSpatialPnrCandidateGeneratorDescriptor();
/// Registers both registry shapes of kind 7.
llvm::Error registerRootCompleteSpatialPnrCandidateGenerator();

llvm::Expected<std::vector<CandidateGeneratorInputBinding>>
bindRootCompleteSpatialPnrCandidateGeneratorInputs(
    llvm::ArrayRef<ArtifactRootReference> techMappingCandidates,
    const ArtifactRootReference &fabric,
    const ArtifactRootReference &physicalTimingProfile);

llvm::Expected<ResolvedCandidateGeneratorBinding>
resolveRootCompleteSpatialPnrCandidateGeneratorBinding(
    const ::loom::pnr::ResolvedPnrConfigView &config);

llvm::Expected<std::vector<CandidateGeneratorInputBinding>>
bindStagedRootCompleteSpatialPnrCandidateGeneratorInputs(
    llvm::ArrayRef<ArtifactRootReference> techMappingCandidates,
    const ArtifactRootReference &fabric,
    const ArtifactRootReference &physicalTimingProfile,
    const std::optional<ArtifactRootReference> &policyBundle);

llvm::Expected<ResolvedCandidateGeneratorBinding>
resolveStagedRootCompleteSpatialPnrCandidateGeneratorBinding(
    const ::loom::pnr::ResolvedPnrConfigView &config);

} // namespace loom::dse

#endif // LOOM_DSE_ROOTCOMPLETESPATIALPNRCANDIDATEGENERATOR_H
