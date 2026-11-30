#include "LearnedPolicy/CorrectionPolicyContract.h"

#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

extern "C" bool loom_policy_native_joint();

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto archive = llvm::MemoryBuffer::getFile(argv[1]);
  if (!archive)
    return 2;
  using loom::learned::ScriptedPolicyError;
  const auto accepted = loom::learned::checkCorrectionPolicyInterface(
      (*archive)->getBuffer(), argv[2]);
  const auto malformed =
      loom::learned::checkCorrectionPolicyInterface("invalid archive", argv[2]);
  if (accepted != ScriptedPolicyError::None ||
      malformed != ScriptedPolicyError::TorchFailure ||
      !loom_policy_native_joint()) {
    llvm::errs() << "Policy runtime joint failed (archive status "
                 << static_cast<int>(accepted) << ", malformed status "
                 << static_cast<int>(malformed) << ")\n";
    return 1;
  }
  llvm::outs() << "CPU TorchScript, typed failure, CP-SAT and MLIR verified\n";
  auto maps = llvm::MemoryBuffer::getFileAsStream("/proc/self/maps");
  if (!maps)
    return 2;
  llvm::outs() << (*maps)->getBuffer();
  return 0;
}
