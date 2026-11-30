#ifndef LOOM_COMMON_LLVMCALLBOUNDARY_H
#define LOOM_COMMON_LLVMCALLBOUNDARY_H

#include "Common/InvocationRuntime.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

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
    if (runtime != InvocationRuntime::NativeJit || hasModuleAssembly(module))
      return;
    mlir::SymbolTable symbols(module);
    for (const auto &symbol : nativeAllocatorSymbols) {
      auto *operation = symbols.lookup(symbol.name);
      if (!operation)
        continue;
      if (auto fn = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(operation);
          fn && fn.isExternal()) {
        mayAllocate |= symbol.kind == NativeAllocatorSymbolKind::Allocator;
        continue;
      }
      if (auto global = llvm::dyn_cast<mlir::LLVM::GlobalOp>(operation);
          global && global.getLinkage() == mlir::LLVM::Linkage::External &&
          !global.getValueOrNull() && global.getInitializerRegion().empty())
        continue;
      return;
    }
    auditedAllocator = true;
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
