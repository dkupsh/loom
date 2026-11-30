#ifndef LOOM_COMMON_LLVMCALLBOUNDARY_H
#define LOOM_COMMON_LLVMCALLBOUNDARY_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

namespace loom {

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
  auto declaration = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(callee);
  if (!declaration)
    return false;
  if (declaration.getNocallbackAttr())
    return true;
  if (!declaration.isExternal() ||
      !llvm::is_contained(deallocationEntryPoints, declaration.getSymName()))
    return false;
  auto module = declaration->getParentOfType<mlir::ModuleOp>();
  if (!module)
    return false;
  // Any replacement invalidates the default family contract, including when
  // default delete would forward to a replaced free.
  auto replacement = module.walk<mlir::WalkOrder::PreOrder>(
      [](mlir::Operation *operation) {
        auto symbol = operation->getAttrOfType<mlir::StringAttr>(
            mlir::SymbolTable::getSymbolAttrName());
        auto function = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(operation);
        if (symbol &&
            llvm::is_contained(deallocationEntryPoints, symbol.getValue()) &&
            (!function || !function.isExternal()))
          return mlir::WalkResult::interrupt();
        return function ? mlir::WalkResult::skip()
                        : mlir::WalkResult::advance();
      });
  return !replacement.wasInterrupted();
}

} // namespace loom

#endif // LOOM_COMMON_LLVMCALLBOUNDARY_H
