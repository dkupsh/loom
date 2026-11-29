#ifndef LOOM_COMMON_LLVMCALLBOUNDARY_H
#define LOOM_COMMON_LLVMCALLBOUNDARY_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace loom {

inline bool hasNoCallbackGuarantee(mlir::Operation *callee) {
  auto declaration = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(callee);
  return declaration && declaration.getNocallbackAttr();
}

} // namespace loom

#endif // LOOM_COMMON_LLVMCALLBOUNDARY_H
