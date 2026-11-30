#include "PnR/CorrectionOperationTable.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/SHA256.h"

namespace loom::pnr {
namespace {

constexpr llvm::StringRef operations[] = {
#include "PnR/CorrectionOperationTable.inc"
};

} // namespace

llvm::ArrayRef<llvm::StringRef> correctionOperationTable() {
  return operations;
}

llvm::StringRef correctionOperationTableDigest() {
  static const std::string digest = [] {
    llvm::SHA256 hash;
    for (const auto operation : operations) {
      std::array<std::uint8_t, 4> length;
      llvm::support::endian::write32be(length.data(), operation.size());
      hash.update(length);
      hash.update(operation);
    }
    return llvm::toHex(hash.final(), /*LowerCase=*/true);
  }();
  return digest;
}

} // namespace loom::pnr
