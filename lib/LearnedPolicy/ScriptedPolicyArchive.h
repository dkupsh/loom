#ifndef LOOM_LEARNED_POLICY_SCRIPTED_POLICY_ARCHIVE_H
#define LOOM_LEARNED_POLICY_SCRIPTED_POLICY_ARCHIVE_H

#include "LearnedPolicy/ScriptedPolicy.h"

#include "llvm/Support/SHA256.h"

#include <caffe2/serialize/inline_container.h>

namespace loom::learned {

inline constexpr char policyContractRecord[] = "extra/loom_contract";

void hashPolicyLength(llvm::SHA256 &hash, std::uint64_t length);

/// Bound the stored and expanded ZIP before the Torch reader can allocate.
/// Only the layout torch.jit.save writes is accepted, so the directory
/// validated here is the one the reader uses.
[[nodiscard]] ScriptedPolicyError checkPolicyZip(std::string_view archive);

struct ScriptedPolicyArchiveHashes {
  llvm::SHA256 architecture;
  ScriptedPolicyDigest loadRecords;
};

/// Start the architecture hash and derive the pin for all inputs to the loader.
/// This reads ZIP records without deserializing any TorchScript or pickle.
ScriptedPolicyArchiveHashes
hashPolicyArchive(caffe2::serialize::PyTorchStreamReader &reader);

} // namespace loom::learned

#endif // LOOM_LEARNED_POLICY_SCRIPTED_POLICY_ARCHIVE_H
