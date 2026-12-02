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
llvm::Error registerRootCompleteSpatialPnrCandidateGenerator();

/// Binds every input slot. The caller binds `policy_bundle` explicitly: no
/// bundle under Annealing, and the one exact bundle under LearnedCorrection.
llvm::Expected<std::vector<CandidateGeneratorInputBinding>>
bindRootCompleteSpatialPnrCandidateGeneratorInputs(
    llvm::ArrayRef<ArtifactRootReference> techMappingCandidates,
    const ArtifactRootReference &fabric,
    const ArtifactRootReference &physicalTimingProfile,
    const std::optional<ArtifactRootReference> &policyBundle);

llvm::Expected<ResolvedCandidateGeneratorBinding>
resolveRootCompleteSpatialPnrCandidateGeneratorBinding(
    const ::loom::pnr::ResolvedPnrConfigView &config);

} // namespace loom::dse

#endif // LOOM_DSE_ROOTCOMPLETESPATIALPNRCANDIDATEGENERATOR_H
