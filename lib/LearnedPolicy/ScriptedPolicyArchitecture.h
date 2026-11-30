#ifndef LOOM_LEARNED_POLICY_SCRIPTED_POLICY_ARCHITECTURE_H
#define LOOM_LEARNED_POLICY_SCRIPTED_POLICY_ARCHITECTURE_H

#include "ScriptedPolicyArchive.h"

namespace torch::jit {
struct Module;
} // namespace torch::jit

namespace loom::learned {

ScriptedPolicyDigestResult
digestArchitecture(caffe2::serialize::PyTorchStreamReader &reader,
                   const torch::jit::Module &module,
                   ScriptedPolicyArchiveHashes hashes);

} // namespace loom::learned

#endif // LOOM_LEARNED_POLICY_SCRIPTED_POLICY_ARCHITECTURE_H
