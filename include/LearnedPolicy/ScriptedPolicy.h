#ifndef LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H
#define LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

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

enum class CorrectionScoringError {
  None,
  InvalidScoreTensor,
  InvalidLogit,
  TorchFailure,
  InternalError,
  Unsupported,
};

struct CorrectionScoringResult final {
  CorrectionScoringError error;
  std::int32_t anchor = 0;
  std::int32_t value = 0;
};

using CorrectionCandidateProjection = pnr::CorrectionCandidateSet (*)(
    const pnr::CorrectionObservation &, std::int32_t);

/// Samples one action from the two exported factors in order. The projection
/// is the native candidate-set owner and is called only for the sampled anchor.
[[nodiscard]] CorrectionScoringResult sampleCorrectionAction(
    const ScriptedPolicy &policy, const pnr::CorrectionObservation &observation,
    std::int32_t anchors, CorrectionCandidateProjection project) noexcept;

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
