#include "LearnedPolicy/ScriptedPolicy.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

int main(int argc, char **argv) {
  if (argc != 2) {
    llvm::errs() << "Usage: loom-correction-policy-digest ARCHIVE|-\n";
    return 2;
  }
  auto archive = llvm::MemoryBuffer::getFileOrSTDIN(argv[1]);
  if (!archive) {
    llvm::errs() << archive.getError().message() << '\n';
    return 1;
  }
  const auto result =
      loom::learned::scriptedPolicyReferenceDigests((*archive)->getBuffer());
  if (result.error != loom::learned::ScriptedPolicyError::None) {
    llvm::errs() << "Cannot digest TorchScript architecture ("
                 << static_cast<int>(result.error) << ")\n";
    return 1;
  }
  llvm::outs() << llvm::toHex(result.digests.architecture, /*LowerCase=*/true)
               << '\n'
               << llvm::toHex(result.digests.loadRecords, /*LowerCase=*/true)
               << '\n';
}
