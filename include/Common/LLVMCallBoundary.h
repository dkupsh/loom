#ifndef LOOM_COMMON_LLVMCALLBOUNDARY_H
#define LOOM_COMMON_LLVMCALLBOUNDARY_H

#include "Common/InvocationRuntime.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/SHA256.h"

#include <bitset>

namespace loom {

enum class NativeAllocatorSymbolKind { Deallocator, Allocator, Hook };

struct NativeAllocatorSymbol {
  llvm::StringLiteral name;
  NativeAllocatorSymbolKind kind;
  unsigned arguments;
  llvm::StringLiteral version;
};

// The audited x86-64 Itanium ABI entry points and glibc hook symbols.
inline constexpr NativeAllocatorSymbol nativeAllocatorSymbols[] = {
    {"free", NativeAllocatorSymbolKind::Deallocator, 1, "GLIBC_2.2.5"},
    {"_ZdlPv", NativeAllocatorSymbolKind::Deallocator, 1, "GLIBCXX_3.4"},
    {"_ZdaPv", NativeAllocatorSymbolKind::Deallocator, 1, "GLIBCXX_3.4"},
    {"_ZdlPvm", NativeAllocatorSymbolKind::Deallocator, 2, "CXXABI_1.3.9"},
    {"_ZdaPvm", NativeAllocatorSymbolKind::Deallocator, 2, "CXXABI_1.3.9"},
    {"_ZdlPvSt11align_val_t", NativeAllocatorSymbolKind::Deallocator, 2,
     "CXXABI_1.3.11"},
    {"_ZdaPvSt11align_val_t", NativeAllocatorSymbolKind::Deallocator, 2,
     "CXXABI_1.3.11"},
    {"_ZdlPvmSt11align_val_t", NativeAllocatorSymbolKind::Deallocator, 3,
     "CXXABI_1.3.11"},
    {"_ZdaPvmSt11align_val_t", NativeAllocatorSymbolKind::Deallocator, 3,
     "CXXABI_1.3.11"},
    {"_ZdlPvRKSt9nothrow_t", NativeAllocatorSymbolKind::Deallocator, 2,
     "GLIBCXX_3.4"},
    {"_ZdaPvRKSt9nothrow_t", NativeAllocatorSymbolKind::Deallocator, 2,
     "GLIBCXX_3.4"},
    {"_ZdlPvSt11align_val_tRKSt9nothrow_t",
     NativeAllocatorSymbolKind::Deallocator, 3, "CXXABI_1.3.11"},
    {"_ZdaPvSt11align_val_tRKSt9nothrow_t",
     NativeAllocatorSymbolKind::Deallocator, 3, "CXXABI_1.3.11"},
    {"_Znwm", NativeAllocatorSymbolKind::Allocator, 1, "GLIBCXX_3.4"},
    {"malloc", NativeAllocatorSymbolKind::Allocator, 1, "GLIBC_2.2.5"},
    {"__free_hook", NativeAllocatorSymbolKind::Hook, 0, "GLIBC_2.2.5"},
    {"__malloc_hook", NativeAllocatorSymbolKind::Hook, 0, "GLIBC_2.2.5"},
    {"__realloc_hook", NativeAllocatorSymbolKind::Hook, 0, "GLIBC_2.2.5"},
    {"__memalign_hook", NativeAllocatorSymbolKind::Hook, 0, "GLIBC_2.2.5"},
    {"__malloc_initialize_hook", NativeAllocatorSymbolKind::Hook, 0,
     "GLIBC_2.2.5"},
    {"__after_morecore_hook", NativeAllocatorSymbolKind::Hook, 0,
     "GLIBC_2.2.5"},
    {"__morecore", NativeAllocatorSymbolKind::Hook, 0, "GLIBC_2.2.5"},
};

inline const NativeAllocatorSymbol *
findNativeAllocatorSymbol(llvm::StringRef name) {
  // The audited native ELF ABI has no global prefix. LLVM's explicit
  // linker-name marker is not part of the symbol spelling.
  name.consume_front("\01");
  for (const auto &symbol : nativeAllocatorSymbols)
    if (symbol.name == name)
      return &symbol;
  return nullptr;
}

inline bool hasModuleAssembly(mlir::ModuleOp module) {
  auto assembly = module->getAttrOfType<mlir::ArrayAttr>(
      mlir::LLVM::LLVMDialect::getModuleLevelAsmAttrName());
  return assembly && !assembly.empty();
}

// Shared policy over linker symbols. The two IR adapters supply facts about
// declarations and uses. Definitions with an ELF version suffix also block
// the contract, while version-qualified imports receive no call guarantee.
class NativeAllocatorContract {
  bool assembly;
  std::bitset<std::size(nativeAllocatorSymbols)> replacements;
  bool allocatorDeclared = false;
  bool auditedImportUsed = false;

public:
  explicit NativeAllocatorContract(bool assembly) : assembly(assembly) {}

  void observe(llvm::StringRef name, bool declaration, bool used) {
    const auto *symbol = findNativeAllocatorSymbol(name);
    if (!symbol && !declaration)
      symbol = findNativeAllocatorSymbol(name.split('@').first);
    if (!symbol)
      return;
    if (!declaration) {
      replacements.set(symbol - nativeAllocatorSymbols);
      return;
    }
    allocatorDeclared |= symbol->kind == NativeAllocatorSymbolKind::Allocator;
    auditedImportUsed |=
        used && symbol->kind != NativeAllocatorSymbolKind::Hook;
  }

  bool eligible() const { return !assembly && replacements.none(); }
  bool canTrackAllocation() const { return eligible() && allocatorDeclared; }
  bool requiresRuntimeCheck() const { return eligible() && auditedImportUsed; }

  std::string digest() const {
    llvm::SHA256 hash;
    hash.update("loom.native_allocator_contract.1");
    hash.update(assembly ? "assembly" : "no assembly");
    for (auto [index, symbol] : llvm::enumerate(nativeAllocatorSymbols)) {
      hash.update(symbol.name);
      hash.update(symbol.version);
      const std::uint8_t signature[] = {
          static_cast<std::uint8_t>(symbol.kind),
          static_cast<std::uint8_t>(symbol.arguments)};
      hash.update(signature);
      hash.update(replacements.test(index) ? "definition" : "no definition");
    }
    return llvm::toHex(hash.final(), /*LowerCase=*/true);
  }
};

inline NativeAllocatorContract
classifyNativeAllocatorContract(mlir::ModuleOp module,
                                bool inspectUses = false) {
  NativeAllocatorContract contract(hasModuleAssembly(module));
  for (auto &operation : *module.getBody()) {
    auto name = operation.getAttrOfType<mlir::StringAttr>(
        mlir::SymbolTable::getSymbolAttrName());
    if (!name || !findNativeAllocatorSymbol(name.getValue().split('@').first))
      continue;
    bool declaration = false;
    if (auto fn = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(operation))
      declaration = fn.isExternal();
    else if (auto global = llvm::dyn_cast<mlir::LLVM::GlobalOp>(operation))
      declaration =
          global.getLinkage() == mlir::LLVM::Linkage::ExternWeak ||
          (global.getLinkage() == mlir::LLVM::Linkage::External &&
           !global.getValueOrNull() && global.getInitializerRegion().empty());
    const bool used =
        inspectUses && declaration &&
        !mlir::SymbolTable::symbolKnownUseEmpty(&operation, module);
    contract.observe(name.getValue(), declaration, used);
  }
  return contract;
}

inline NativeAllocatorContract
classifyNativeAllocatorContract(const llvm::Module &module) {
  NativeAllocatorContract contract(!module.getModuleInlineAsm().empty());
  for (const auto &value : module.global_values())
    contract.observe(value.getName(), value.isDeclaration(),
                     !value.use_empty());
  return contract;
}

class LLVMCallBoundary {
  bool auditedAllocator = false;
  bool mayAllocate = false;

  const NativeAllocatorSymbol *lookup(mlir::LLVM::LLVMFuncOp callee) const {
    if (!auditedAllocator || !callee || !callee.isExternal() ||
        callee.getCConv() != mlir::LLVM::CConv::C || callee.isVarArg())
      return nullptr;
    auto *symbol = findNativeAllocatorSymbol(callee.getSymName());
    return symbol && callee.getNumArguments() == symbol->arguments ? symbol
                                                                   : nullptr;
  }

public:
  LLVMCallBoundary(mlir::ModuleOp module, InvocationRuntime runtime) {
    if (runtime != InvocationRuntime::NativeJit)
      return;
    const auto contract = classifyNativeAllocatorContract(module);
    auditedAllocator = contract.eligible();
    mayAllocate = contract.canTrackAllocation();
  }

  bool hasAuditedAllocator() const { return auditedAllocator && mayAllocate; }

  bool isDeallocator(mlir::LLVM::LLVMFuncOp callee) const {
    auto *symbol = lookup(callee);
    if (!symbol || symbol->kind != NativeAllocatorSymbolKind::Deallocator ||
        !llvm::isa<mlir::LLVM::LLVMVoidType>(
            callee.getFunctionType().getReturnType()))
      return false;
    auto pointer = llvm::dyn_cast<mlir::LLVM::LLVMPointerType>(
        callee.getArgumentTypes()[0]);
    return pointer && pointer.getAddressSpace() == 0;
  }

  bool isAllocator(mlir::LLVM::LLVMFuncOp callee) const {
    auto *symbol = lookup(callee);
    return symbol && symbol->kind == NativeAllocatorSymbolKind::Allocator &&
           callee.getArgumentTypes()[0].isInteger(64) &&
           llvm::isa<mlir::LLVM::LLVMPointerType>(
               callee.getFunctionType().getReturnType());
  }

  bool hasNoCallbackGuarantee(mlir::Operation *callee) const {
    auto function = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(callee);
    return function &&
           (function.getNocallbackAttr() || isDeallocator(function));
  }
};

} // namespace loom

#endif // LOOM_COMMON_LLVMCALLBOUNDARY_H
