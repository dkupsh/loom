#ifndef LOOM_COMMON_LLVMCALLBOUNDARY_H
#define LOOM_COMMON_LLVMCALLBOUNDARY_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

namespace loom {

enum class LLVMCallbackRuntime { AttributeOnly, NativeJit };

// The C and Itanium C++ deallocation entry points of the closed native runtime.
inline constexpr llvm::StringLiteral deallocationEntryPoints[] = {
    "free",
    "_ZdlPv", "_ZdaPv",
    "_ZdlPvj", "_ZdaPvj",
    "_ZdlPvm", "_ZdaPvm",
    "_ZdlPvRKSt9nothrow_t", "_ZdaPvRKSt9nothrow_t",
    "_ZdlPvSt11align_val_t", "_ZdaPvSt11align_val_t",
    "_ZdlPvjSt11align_val_t", "_ZdaPvjSt11align_val_t",
    "_ZdlPvmSt11align_val_t", "_ZdaPvmSt11align_val_t",
    "_ZdlPvSt11align_val_tRKSt9nothrow_t",
    "_ZdaPvSt11align_val_tRKSt9nothrow_t",
};

inline bool hasNoCallbackGuarantee(mlir::Operation *callee) {
  auto function = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(callee);
  return function && function.getNocallbackAttr();
}

/// The input module must remain unchanged for the lifetime of this proof.
class LLVMCallbackGuarantees {
  mlir::ModuleOp module;
  bool hasDefaultDeallocation;

  static bool admitsDefaultDeallocation(mlir::ModuleOp module) {
    if (auto assembly = module->getAttr(
            mlir::LLVM::LLVMDialect::getModuleLevelAsmAttrName())) {
      auto lines = llvm::dyn_cast<mlir::ArrayAttr>(assembly);
      if (!lines || !lines.empty())
        return false;
    }
    // One replacement invalidates the whole family because default delete
    // can forward to a replaced free.
    return !module.walk<mlir::WalkOrder::PreOrder>([](mlir::Operation *op) {
      auto symbol = op->getAttrOfType<mlir::StringAttr>(
          mlir::SymbolTable::getSymbolAttrName());
      auto function = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(op);
      if (symbol && llvm::is_contained(deallocationEntryPoints,
                                       symbol.getValue()) &&
          (!function || !function.isExternal()))
        return mlir::WalkResult::interrupt();
      return function ? mlir::WalkResult::skip() : mlir::WalkResult::advance();
    }).wasInterrupted();
  }

public:
  LLVMCallbackGuarantees(mlir::ModuleOp module, LLVMCallbackRuntime runtime)
      : module(module),
        hasDefaultDeallocation(runtime == LLVMCallbackRuntime::NativeJit &&
                                module && admitsDefaultDeallocation(module)) {}

  bool hasNoCallbackGuarantee(mlir::LLVM::LLVMFuncOp callee) const {
    return loom::hasNoCallbackGuarantee(callee) ||
           (hasDefaultDeallocation && callee && callee.isExternal() &&
            callee->getParentOfType<mlir::ModuleOp>() == module &&
            llvm::is_contained(deallocationEntryPoints, callee.getSymName()));
  }
};

} // namespace loom

#endif // LOOM_COMMON_LLVMCALLBOUNDARY_H
