#ifndef LOOM_LEARNED_POLICY_CORRECTION_POLICY_CONTRACT_H
#define LOOM_LEARNED_POLICY_CORRECTION_POLICY_CONTRACT_H

#include "Evaluation/ModelParameter.h"
#include "LearnedPolicy/ScriptedPolicy.h"

#include <memory>
#include <utility>
#include <vector>

namespace loom::learned {

const evaluation::MappingProviderPolicyContractDescriptor &
correctionPolicyContract();

/// Exact bytes of the TorchScript extra file required for this contract.
llvm::StringRef correctionPolicyContractText();

[[nodiscard]] ScriptedPolicyError
checkCorrectionPolicyInterface(std::string_view archive,
                               std::string_view expectedContract);

class AdoptedCorrectionPolicy final {
public:
  const ScriptedPolicy &scorer() const { return *scorer_; }
  std::uint64_t archiveBytes() const { return archive_.size(); }

private:
  AdoptedCorrectionPolicy(std::shared_ptr<const ScriptedPolicy> scorer,
                          llvm::ArrayRef<std::uint8_t> archive)
      : scorer_(std::move(scorer)), archive_(archive.begin(), archive.end()) {}

  static llvm::Expected<evaluation::OwnerValue>
  adopt(llvm::ArrayRef<std::uint8_t> archive);
  static llvm::Expected<std::vector<std::uint8_t>>
  encode(const evaluation::OwnerValue &parameters);

  std::shared_ptr<const ScriptedPolicy> scorer_;
  std::vector<std::uint8_t> archive_;

  friend const evaluation::MappingProviderPolicyContractDescriptor &
  correctionPolicyContract();
};

} // namespace loom::learned

#endif // LOOM_LEARNED_POLICY_CORRECTION_POLICY_CONTRACT_H
