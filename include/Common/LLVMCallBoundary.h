#ifndef LOOM_COMMON_LLVMCALLBOUNDARY_H
#define LOOM_COMMON_LLVMCALLBOUNDARY_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"

namespace loom {

inline bool hasNoCallbackGuarantee(mlir::Operation *callee) {
  auto function = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(callee);
  return function && function.getNocallbackAttr();
}

inline bool hasModuleAssembly(mlir::ModuleOp module) {
  auto assembly = module->getAttrOfType<mlir::ArrayAttr>(
      mlir::LLVM::LLVMDialect::getModuleLevelAsmAttrName());
  return assembly && !assembly.empty();
}

} // namespace loom

#endif // LOOM_COMMON_LLVMCALLBOUNDARY_H
