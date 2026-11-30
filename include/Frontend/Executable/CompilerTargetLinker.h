#ifndef LOOM_FRONTEND_EXECUTABLE_COMPILERTARGETLINKER_H
#define LOOM_FRONTEND_EXECUTABLE_COMPILERTARGETLINKER_H

#include "Frontend/Executable/CompilerTargetBinding.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <string>
#include <vector>

namespace llvm {
class Module;
}

namespace loom {

struct CompilerTargetLinkWorkspace final {
  std::string temporaryDirectory;
};

class CompilerTargetDeallocatorUnavailable final
    : public llvm::ErrorInfo<CompilerTargetDeallocatorUnavailable> {
public:
  static char ID;
  explicit CompilerTargetDeallocatorUnavailable(llvm::StringRef symbol)
      : symbol_(symbol.str()) {}
  llvm::StringRef symbol() const { return symbol_; }
  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

private:
  std::string symbol_;
};

/// Refuses unresolved deallocator imports before application projection.
/// The static guest runtime does not provide these symbols.
llvm::Error requireGuestDeallocatorProviders(const llvm::Module &module);

/// Links one exact target object into a static ELF executable through the
/// pinned in-process LLD provider. Temporary paths are invocation state and
/// are removed before return; they never enter the executable contract.
llvm::Expected<std::vector<std::uint8_t>> linkCompilerTargetExecutable(
    llvm::ArrayRef<std::uint8_t> objectBytes,
    const CompilerTargetBinding &binding, llvm::StringRef entrySymbol,
    std::uint64_t imageBase, const CompilerTargetLinkWorkspace &workspace);

} // namespace loom

#endif // LOOM_FRONTEND_EXECUTABLE_COMPILERTARGETLINKER_H
