#ifndef LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H
#define LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H

#include <array>
#include <cstddef>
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
  LoadRecordsMismatch,
  ArchitectureMismatch,
  NonfiniteParameter,
  InvalidLogitScale,
  PayloadTooLarge,
};

inline constexpr std::size_t maximumCorrectionPolicyPayloadBytes =
    256 * 1024 * 1024;

using ScriptedPolicyDigest = std::array<std::uint8_t, 32>;
class ScriptedPolicy;

struct ScriptedPolicyDigests {
  ScriptedPolicyDigest architecture{};
  ScriptedPolicyDigest loadRecords{};
};

struct ScriptedPolicyDigestResult {
  ScriptedPolicyError error;
  ScriptedPolicyDigests digests{};
};

struct ScriptedPolicyAdoption {
  ScriptedPolicyError error;
  std::shared_ptr<const ScriptedPolicy> policy;
};

/// Derive a reference pin from the generator's trusted actor export.
[[nodiscard]] ScriptedPolicyDigestResult
scriptedPolicyReferenceDigests(std::string_view archive) noexcept;

[[nodiscard]] ScriptedPolicyAdoption
adoptScriptedPolicy(std::string_view archive, std::string_view expectedContract,
                    const ScriptedPolicyDigests &expected) noexcept;

} // namespace loom::learned

#endif // LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H
