#include "LearnedPolicy/ScriptedPolicy.h"

namespace loom::learned {

CorrectionScoringResult
sampleCorrectionAction(const ScriptedPolicy &,
                       const pnr::CorrectionObservation &, std::int32_t,
                       CorrectionCandidateProjection) noexcept {
  return {CorrectionScoringError::Unsupported};
}

ScriptedPolicyAdoption
adoptScriptedPolicy(std::string_view, std::string_view,
                    const ScriptedPolicyDigests &) noexcept {
  return {ScriptedPolicyError::Unsupported, {}};
}

} // namespace loom::learned
