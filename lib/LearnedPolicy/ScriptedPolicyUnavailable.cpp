#include "LearnedPolicy/ScriptedPolicy.h"

namespace loom::learned {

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
