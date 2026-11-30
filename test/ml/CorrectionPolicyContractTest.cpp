#include "../../lib/LearnedPolicy/CategoricalFactor.h"

#include "LearnedPolicy/CorrectionPolicyContract.h"

#include "Common/ArtifactStore.h"
#include "Common/BlobStore.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

namespace {

bool checkCategoricalFactor() {
  using loom::learned::detail::sampleCategoricalFactor;
  constexpr auto minimum = std::uint64_t{0};
  constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
  constexpr auto masked = -std::numeric_limits<float>::infinity();
  const float singleton[] = {0, masked};
  const bool singletonSupport[] = {true, false};
  for (auto draw : {minimum, maximum}) {
    unsigned draws = 0;
    const auto selected =
        sampleCategoricalFactor(singleton, 2, singletonSupport, [&] {
          ++draws;
          return draw;
        });
    if (selected != 0 || draws != 1)
      return false;
  }

  const float skewed[] = {0, -40};
  const auto select = [&](std::array<std::uint64_t, 2> words) {
    unsigned draws = 0;
    return sampleCategoricalFactor(skewed, 2, nullptr,
                                   [&] { return words.at(draws++); });
  };
  if (select({maximum, minimum}) != 0 || select({minimum, maximum}) != 1)
    return false;

  constexpr std::int32_t count = (1 << 24) + 1;
  std::vector<float> wide(count, masked);
  auto support = std::make_unique<bool[]>(count);
  wide.back() = 0;
  support[count - 1] = true;
  unsigned draws = 0;
  const auto selected =
      sampleCategoricalFactor(wide.data(), count, support.get(), [&] {
        ++draws;
        return minimum;
      });
  return selected == count - 1 && draws == 1;
}

} // namespace

int main(int argc, char **argv) {
  using namespace loom;
  using namespace loom::evaluation;
  using namespace loom::learned;
  if (argc == 2 && llvm::StringRef(argv[1]) == "--sample-factors") {
    if (checkCategoricalFactor())
      return 0;
    llvm::errs() << "correction categorical sampling failed\n";
    return 1;
  }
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
  const bool reportBundleRefs =
      argc == 4 && llvm::StringRef(argv[3]) == "--bundle-refs";
  if (argc != 3 && !reportBundleRefs)
    return 2;

  auto archive = llvm::MemoryBuffer::getFile(argv[1]);
  if (!archive)
    return 2;
  const auto bytes = (*archive)->getBuffer();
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
  auto evaluationResult = inferModelParameters(cold, {});
  if (evaluationResult ||
      !llvm::StringRef(llvm::toString(evaluationResult.takeError()))
           .contains("model parameter contract is unregistered")) {
    llvm::errs() << "Evaluation accepted the registered Mapping policy\n";
    return 1;
  }
  const auto &scorer = cold.parametersIf<AdoptedCorrectionPolicy>()->scorer();
  const auto baseline = boundCorrectionInference(scorer, {20, 80, 4, 8});
  const auto moreArcs = boundCorrectionInference(scorer, {20, 81, 4, 8});
  const auto moreValues = boundCorrectionInference(scorer, {20, 80, 4, 9});
  const auto fixed = boundCorrectionInference(scorer, {20, 80, 0, 0});
  if (!baseline || !moreArcs || !moreValues || !fixed ||
      baseline->sharedBytes <= payload.size() ||
      moreArcs->sharedBytes != baseline->sharedBytes ||
      moreArcs->workerBytes < baseline->workerBytes + 128 * sizeof(float) ||
      moreValues->workerBytes < baseline->workerBytes + 128 * sizeof(float) ||
      fixed->workerBytes != 0 ||
      boundCorrectionInference(
          scorer, {std::numeric_limits<std::uint64_t>::max(), 80, 4, 8})) {
    llvm::errs()
        << "correction inference memory bound lost model or shape storage\n";
    return 1;
  }
  if (reportBundleRefs) {
    const auto foreign = llvm::cantFail(
        ModelParameterContractRef::get("loom.test.foreign_policy", {1, 0}, 0));
    auto bytes = canonicalModelParameterContractReferenceBytes(foreign);
    const auto &digest = cold.bundle().payloadDigest().bytes();
    bytes.insert(bytes.end(), digest.begin(), digest.end());
    const auto wrongContract =
        llvm::cantFail(ArtifactStore(artifactRoot)
                           .put(modelParameterBundleSchema,
                                CanonicalSemanticBytes(std::move(bytes))));
    llvm::outs() << llvm::toHex(authored.reference().artifact.bytes(), true)
                 << '\n'
                 << llvm::toHex(wrongContract.bytes(), true) << '\n';
  } else {
    const auto &reference = cold.reference();
    llvm::outs() << llvm::json::Value(llvm::json::Object{
        {"schema_identity", reference.schemaIdentity},
        {"schema_version", llvm::json::Array{reference.schemaVersion.major,
                                             reference.schemaVersion.minor}},
        {"artifact", llvm::toHex(reference.artifact.bytes(), true)}}) << '\n';
  }
}
