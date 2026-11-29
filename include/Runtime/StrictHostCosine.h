#ifndef LOOM_RUNTIME_STRICTHOSTCOSINE_H
#define LOOM_RUNTIME_STRICTHOSTCOSINE_H

#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"

namespace loom {

/// Whether a HostCore LLVM call has the freestanding cosine contract.
inline bool isStrictHostCosine(const llvm::CallBase &call) {
  const llvm::Function *callee = call.getCalledFunction();
  return callee && callee->getIntrinsicID() == llvm::Intrinsic::cos &&
         (call.getType()->isFloatTy() || call.getType()->isDoubleTy()) &&
         !call.hasFnAttr(llvm::Attribute::StrictFP) &&
         !call.getFunction()->hasFnAttribute(llvm::Attribute::StrictFP) &&
         !call.getFastMathFlags().approxFunc();
}

} // namespace loom

#endif
