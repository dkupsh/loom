#ifndef LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H
#define LOOM_LEARNED_POLICY_SCRIPTED_POLICY_H

#include "llvm/Support/Error.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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
class CorrectionSamplingStream;

struct CorrectionInferenceShape final {
  std::uint64_t nodes;
  std::uint64_t arcs;
  std::uint64_t anchors;
  std::uint64_t domain;
};

struct CorrectionInferenceMemory final {
  std::uint64_t sharedBytes;
  std::uint64_t workerBytes;
};

/// The adopted archive and loaded model are shared by all restart workers.
/// The shape bounds both exported calls for a single worker.
[[nodiscard]] std::optional<CorrectionInferenceMemory>
boundCorrectionInference(const ScriptedPolicy &policy,
                         CorrectionInferenceShape shape) noexcept;

/// Obtain one invocation seed from the inference runtime's entropy source.
[[nodiscard]] std::optional<std::uint64_t> correctionSamplingSeed() noexcept;

[[nodiscard]] std::shared_ptr<CorrectionSamplingStream>
createCorrectionSamplingStream(std::uint64_t seed) noexcept;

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
    const ScriptedPolicy &policy, CorrectionSamplingStream &sampling,
    const pnr::CorrectionObservation &observation, std::int32_t anchors,
    CorrectionCandidateProjection project) noexcept;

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
