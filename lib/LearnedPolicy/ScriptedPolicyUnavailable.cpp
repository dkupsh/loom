#include "LearnedPolicy/ScriptedPolicy.h"

namespace loom::learned {

ScriptedPolicyAdoption
adoptScriptedPolicy(std::string_view, std::string_view,
                    const ScriptedPolicyDigest &) noexcept {
  return {ScriptedPolicyError::Unsupported, {}};
}

} // namespace loom::learned
