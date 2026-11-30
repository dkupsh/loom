#include "LearnedPolicy/CorrectionPolicyContract.h"

#include "Common/ArtifactStore.h"
#include "Common/BlobStore.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

int main(int argc, char **argv) {
  using namespace loom;
  using namespace loom::evaluation;
  using namespace loom::learned;
  const auto &policy = correctionPolicyContract();
  const auto form = resolveModelParameterContract(policy.reference);
  const auto *mapping =
      form
          ? std::get_if<const MappingProviderPolicyContractDescriptor *>(&*form)
          : nullptr;
  if (!mapping || *mapping != &policy ||
      findModelParameterContract(policy.reference)) {
    llvm::errs() << "Correction policy did not resolve as a Mapping contract\n";
    return 1;
  }
  if (argc == 2 && llvm::StringRef(argv[1]) == "--contract") {
    llvm::outs() << correctionPolicyContractText() << '\n';
    return 0;
  }
  if (argc != 3)
    return 2;

#if LOOM_TEST_CPU_POLICY
  const bool checkScale = llvm::StringRef(argv[1]) == "--validate-scale";
#else
  const bool checkScale = false;
#endif
  auto archive = llvm::MemoryBuffer::getFile(argv[checkScale ? 2 : 1]);
  if (!archive)
    return 2;
  const auto bytes = (*archive)->getBuffer();
#if LOOM_TEST_CPU_POLICY
  if (checkScale) {
    const auto digest = scriptedPolicyArchitectureDigest(bytes);
    if (digest.error != ScriptedPolicyError::None)
      return 2;
    const auto adoption = adoptScriptedPolicy(
        bytes, correctionPolicyContractText(), digest.digest);
    return adoption.error == ScriptedPolicyError::InvalidLogitScale ? 0 : 1;
  }
#endif

  const auto payload = llvm::arrayRefFromStringRef(bytes);
  auto adopted = policy.adopt(payload);
  if (!adopted) {
    bool unsupported = false;
    llvm::handleAllErrors(
        adopted.takeError(), [&](const llvm::ErrorInfoBase &error) {
          unsupported = error.convertToErrorCode() == std::errc::not_supported;
          error.log(llvm::errs());
          llvm::errs() << '\n';
        });
    return unsupported ? 3 : 1;
  }

  const auto encoded = llvm::cantFail(policy.encode(*adopted));
  if (llvm::ArrayRef(encoded) != payload) {
    llvm::errs() << "encode changed the adopted archive\n";
    return 1;
  }
  llvm::SmallString<128> artifactRoot(argv[2]), blobRoot(argv[2]);
  llvm::sys::path::append(artifactRoot, "artifacts");
  llvm::sys::path::append(blobRoot, "blobs");
  const BlobStore blobs(blobRoot);
  const auto authored = llvm::cantFail(finalizeModelParameterBundle(
      policy.reference, *adopted, ArtifactStore(artifactRoot), blobs));
  const auto cold = llvm::cantFail(importModelParameterBundle(
      authored.reference(), ArtifactStore(artifactRoot), blobs));
  const auto restored = llvm::cantFail(policy.encode(cold.ownerParameters()));
  if (!cold.parametersIf<AdoptedCorrectionPolicy>() ||
      llvm::ArrayRef(restored) != payload) {
    llvm::errs() << "Strict bundle import did not retain the adopted archive\n";
    return 1;
  }
}
