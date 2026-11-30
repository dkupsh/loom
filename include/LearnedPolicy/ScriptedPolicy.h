#ifndef LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H
#define LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>

namespace loom::learned {

enum class ScriptedPolicyError {
  None,
  TorchFailure,
  ContractMismatch,
  InterfaceMismatch,
  InternalError,
  Unsupported,
  InvalidTensorLayout,
  InvalidArchitectureValue,
  ArchitectureMismatch,
  NonfiniteParameter,
  InvalidLogitScale,
};

using ScriptedPolicyDigest = std::array<std::uint8_t, 32>;
class ScriptedPolicy;

struct ScriptedPolicyDigestResult {
  ScriptedPolicyError error;
  ScriptedPolicyDigest digest{};
};

struct ScriptedPolicyAdoption {
  ScriptedPolicyError error;
  std::shared_ptr<const ScriptedPolicy> policy;
};

/// Load a CPU TorchScript archive and check its contract bytes and methods.
/// Policy adoption also requires the owning contract's architecture and
/// parameter checks.
[[nodiscard]] ScriptedPolicyError
checkScriptedPolicyInterface(std::string_view archive,
                             std::string_view expectedContract) noexcept;

[[nodiscard]] ScriptedPolicyDigestResult
scriptedPolicyArchitectureDigest(std::string_view archive) noexcept;

[[nodiscard]] ScriptedPolicyAdoption
adoptScriptedPolicy(std::string_view archive, std::string_view expectedContract,
                    const ScriptedPolicyDigest &expectedArchitecture) noexcept;

} // namespace loom::learned

#endif // LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H
