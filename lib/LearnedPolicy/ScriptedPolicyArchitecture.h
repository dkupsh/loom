#ifndef LOOM_LEARNED_POLICY_SCRIPTED_POLICY_ARCHITECTURE_H
#define LOOM_LEARNED_POLICY_SCRIPTED_POLICY_ARCHITECTURE_H

#include "LearnedPolicy/ScriptedPolicy.h"

namespace caffe2::serialize {
class PyTorchStreamReader;
} // namespace caffe2::serialize

namespace torch::jit {
struct Module;
} // namespace torch::jit

namespace loom::learned {

ScriptedPolicyDigestResult
digestArchitecture(caffe2::serialize::PyTorchStreamReader &reader,
                   const torch::jit::Module &module);

} // namespace loom::learned

#endif // LOOM_LEARNED_POLICY_SCRIPTED_POLICY_ARCHITECTURE_H
