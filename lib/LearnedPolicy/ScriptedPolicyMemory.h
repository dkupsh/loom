#ifndef LOOM_LEARNED_POLICY_SCRIPTED_POLICY_MEMORY_H
#define LOOM_LEARNED_POLICY_SCRIPTED_POLICY_MEMORY_H

#include "ScriptedPolicyArchitecture.h"

namespace loom::learned {

struct ScriptedPolicyMemory final {
  std::optional<std::uint64_t> sharedBytes;
  std::uint64_t width;
  std::uint64_t heads;
  std::uint64_t attentionBlocks;
  std::uint64_t feedForwardWidth;
  std::uint64_t panelRows;
  std::uint64_t numericColumns;
  std::uint64_t poolBlocks;
  std::uint64_t anchorInputWidth;
  std::uint64_t anchorHiddenWidth;
  std::uint64_t hardwareHiddenWidth;
  std::uint64_t pairInputWidth;
  std::uint64_t pairHiddenWidth;

  std::optional<CorrectionInferenceMemory>
  bound(CorrectionInferenceShape shape) const noexcept;
};

// Inspect only the adopted, pinned architecture.
ScriptedPolicyMemory
measureScriptedPolicyMemory(const torch::jit::Module &module,
                            caffe2::serialize::PyTorchStreamReader &reader,
                            std::uint64_t archiveBytes,
                            std::uint64_t tensorStorageBytes);

} // namespace loom::learned

#endif // LOOM_LEARNED_POLICY_SCRIPTED_POLICY_MEMORY_H
