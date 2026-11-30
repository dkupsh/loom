#include "LearnedPolicy/ScriptedPolicy.h"

namespace loom::learned {

std::optional<CorrectionInferenceMemory>
boundCorrectionInference(const ScriptedPolicy &,
                         CorrectionInferenceShape) noexcept {
  return std::nullopt;
}

std::optional<std::uint64_t> correctionSamplingSeed() noexcept {
  return std::nullopt;
}

std::shared_ptr<CorrectionSamplingStream>
createCorrectionSamplingStream(std::uint64_t) noexcept {
  return {};
}

CorrectionScoringResult
sampleCorrectionAction(const ScriptedPolicy &, CorrectionSamplingStream &,
                       const pnr::CorrectionObservation &, std::int32_t,
                       CorrectionCandidateProjection) noexcept {
  return {CorrectionScoringError::Unsupported};
}

llvm::Expected<CorrectionPolicyLogits>
scoreCorrectionPolicy(const ScriptedPolicy &,
                      const pnr::CorrectionObservation &, std::int32_t,
                      std::int64_t, const pnr::CorrectionCandidateSet &) {
  return llvm::createStringError(std::errc::not_supported,
                                 "correction policy scoring requires libtorch");
}

ScriptedPolicyAdoption
adoptScriptedPolicy(std::string_view, std::string_view,
                    const ScriptedPolicyDigests &) noexcept {
  return {ScriptedPolicyError::Unsupported, {}};
}

} // namespace loom::learned
