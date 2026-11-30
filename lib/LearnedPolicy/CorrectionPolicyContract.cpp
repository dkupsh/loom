#include "LearnedPolicy/CorrectionPolicyContract.h"

#include "PnR/CorrectionOperationTable.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>

namespace loom::learned {
namespace {

constexpr llvm::StringLiteral identity = "loom.pnr.correction_policy";
constexpr SchemaVersion version{1, 0};
constexpr std::uint32_t kind = 0;
constexpr std::uint64_t maximumPayloadBytes = 256 * 1024 * 1024;
#include "CorrectionPolicyArchitectureDigest.inc"

const ScriptedPolicyDigest &registeredArchitecture() {
  static const auto digest = [] {
    const auto decoded = llvm::fromHex(architectureDigestHex);
    ScriptedPolicyDigest digest;
    std::copy(decoded.begin(), decoded.end(), digest.begin());
    return digest;
  }();
  return digest;
}

llvm::Error adoptionError(std::errc code, llvm::StringRef message) {
  return llvm::createStringError(std::make_error_code(code),
                                 "Correction policy: " + message);
}

llvm::Error adoptionError(ScriptedPolicyError error) {
  switch (error) {
  case ScriptedPolicyError::None:
    llvm_unreachable("successful policy adoption");
  case ScriptedPolicyError::Unsupported:
    return adoptionError(std::errc::not_supported,
                         "Unsupported without libtorch");
  case ScriptedPolicyError::InternalError:
    return adoptionError(std::errc::io_error, "libtorch adoption failed");
  case ScriptedPolicyError::TorchFailure:
    return adoptionError(std::errc::invalid_argument,
                         "libtorch rejected the TorchScript archive");
  case ScriptedPolicyError::ContractMismatch:
    return adoptionError(std::errc::invalid_argument,
                         "loom_contract does not match the native contract");
  case ScriptedPolicyError::InterfaceMismatch:
    return adoptionError(std::errc::invalid_argument,
                         "TorchScript interface signatures do not match");
  case ScriptedPolicyError::InvalidTensorLayout:
    return adoptionError(std::errc::invalid_argument,
                         "TorchScript tensor is not dense and contiguous");
  case ScriptedPolicyError::InvalidArchitectureValue:
    return adoptionError(std::errc::invalid_argument,
                         "unsupported TorchScript architecture value");
  case ScriptedPolicyError::ArchitectureMismatch:
    return adoptionError(std::errc::invalid_argument,
                         "architecture digest does not match");
  case ScriptedPolicyError::NonfiniteParameter:
    return adoptionError(std::errc::invalid_argument,
                         "TorchScript parameter is nonfinite");
  case ScriptedPolicyError::InvalidLogitScale:
    return adoptionError(std::errc::invalid_argument,
                         "logit_scale is outside [1, 8]");
  }
  llvm_unreachable("unknown scripted policy error");
}

} // namespace

const evaluation::MappingProviderPolicyContractDescriptor &
correctionPolicyContract() {
  static const evaluation::MappingProviderPolicyContractDescriptor value{
      llvm::cantFail(
          evaluation::ModelParameterContractRef::get(identity, version, kind)),
      "docs/spec-ml-correction-policy.md",
      maximumPayloadBytes,
      AdoptedCorrectionPolicy::adopt,
      AdoptedCorrectionPolicy::encode,
  };
  return value;
}

llvm::StringRef correctionPolicyContractText() {
  static const auto text =
      llvm::formatv("{0} {1}.{2} {3}", identity, version.major, version.minor,
                    pnr::correctionOperationTableDigest())
          .str();
  return text;
}

llvm::Expected<evaluation::OwnerValue>
AdoptedCorrectionPolicy::adopt(llvm::ArrayRef<std::uint8_t> archive) {
  if (archive.size() > maximumPayloadBytes)
    return adoptionError(std::errc::invalid_argument,
                         "archive exceeds the contract payload bound");
  const auto bytes = llvm::StringRef(
      reinterpret_cast<const char *>(archive.data()), archive.size());
  auto result = adoptScriptedPolicy(bytes, correctionPolicyContractText(),
                                    registeredArchitecture());
  if (result.error != ScriptedPolicyError::None)
    return adoptionError(result.error);
  return evaluation::OwnerValue::get(
      AdoptedCorrectionPolicy(std::move(result.policy), archive));
}

llvm::Expected<std::vector<std::uint8_t>>
AdoptedCorrectionPolicy::encode(const evaluation::OwnerValue &parameters) {
  const auto *policy = parameters.getIf<AdoptedCorrectionPolicy>();
  if (!policy)
    return adoptionError(std::errc::invalid_argument,
                         "expected adopted correction policy parameters");
  return policy->archive_;
}

} // namespace loom::learned
