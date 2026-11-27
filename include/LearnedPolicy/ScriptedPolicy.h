#ifndef LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H
#define LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H

#include <string_view>

namespace loom::learned {

enum class ScriptedPolicyError {
  None,
  TorchFailure,
  ContractMismatch,
  InterfaceMismatch,
  InternalError,
};

/// Load a CPU TorchScript archive and check its contract bytes and methods.
/// Policy adoption also requires the owning contract's architecture and
/// parameter checks.
[[nodiscard]] ScriptedPolicyError
checkScriptedPolicyInterface(std::string_view archive,
                             std::string_view expectedContract) noexcept;

} // namespace loom::learned

#endif // LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H
