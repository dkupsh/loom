#ifndef LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H
#define LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H

#include "llvm/Support/Error.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace loom::pnr {
struct CorrectionCandidateSet;
struct CorrectionObservation;
} // namespace loom::pnr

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

struct CorrectionPolicyLogits final {
  std::vector<float> anchor;
  std::vector<float> value;
};

/// Run both factors of the adopted archive at a specified anchor.
[[nodiscard]] llvm::Expected<CorrectionPolicyLogits>
scoreCorrectionPolicy(const ScriptedPolicy &policy,
                      const pnr::CorrectionObservation &observation,
                      std::int32_t anchor, std::int64_t anchors,
                      const pnr::CorrectionCandidateSet &candidates);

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
