#ifndef LOOM_RUNTIME_STRICTHOSTSPECIALMATH_H
#define LOOM_RUNTIME_STRICTHOSTSPECIALMATH_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"

namespace loom {

inline constexpr llvm::Intrinsic::ID hostSpecialMathIntrinsics[] = {
    llvm::Intrinsic::cos, llvm::Intrinsic::log, llvm::Intrinsic::exp};

inline bool isHostSpecialMathIntrinsic(llvm::Intrinsic::ID intrinsic) {
  return llvm::is_contained(hostSpecialMathIntrinsics, intrinsic);
}

/// Whether a HostCore LLVM call has the freestanding special-math contract.
inline bool isStrictHostSpecialMath(const llvm::CallBase &call) {
  const llvm::Function *callee = call.getCalledFunction();
  return callee && isHostSpecialMathIntrinsic(callee->getIntrinsicID()) &&
         (call.getType()->isFloatTy() || call.getType()->isDoubleTy()) &&
         !call.hasFnAttr(llvm::Attribute::StrictFP) &&
         !call.getFunction()->hasFnAttribute(llvm::Attribute::StrictFP) &&
         !call.getFastMathFlags().approxFunc();
}

} // namespace loom

#endif
