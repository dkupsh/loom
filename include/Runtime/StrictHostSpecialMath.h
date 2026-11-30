#ifndef LOOM_RUNTIME_STRICTHOSTSPECIALMATH_H
#define LOOM_RUNTIME_STRICTHOSTSPECIALMATH_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"

#include <iterator>

namespace loom {

struct HostSpecialMathOperation {
  llvm::Intrinsic::ID intrinsic;
  llvm::StringLiteral mnemonic;
};

inline constexpr HostSpecialMathOperation hostSpecialMathOperations[] = {
#define LOOM_HOST_SPECIAL_MATH(name) {llvm::Intrinsic::name, #name},
#include "Runtime/HostSpecialMath.def"
#undef LOOM_HOST_SPECIAL_MATH
};

inline const HostSpecialMathOperation *
lookupHostSpecialMathIntrinsic(llvm::Intrinsic::ID intrinsic) {
  auto operation = llvm::find_if(hostSpecialMathOperations, [&](auto &entry) {
    return entry.intrinsic == intrinsic;
  });
  return operation == std::end(hostSpecialMathOperations) ? nullptr : operation;
}

inline const HostSpecialMathOperation *
lookupHostSpecialMathMnemonic(llvm::StringRef mnemonic) {
  auto operation = llvm::find_if(hostSpecialMathOperations, [&](auto &entry) {
    return entry.mnemonic == mnemonic;
  });
  return operation == std::end(hostSpecialMathOperations) ? nullptr : operation;
}

/// Whether a HostCore LLVM call has the freestanding special-math contract.
inline bool isStrictHostSpecialMath(const llvm::CallBase &call) {
  const llvm::Function *callee = call.getCalledFunction();
  return callee && lookupHostSpecialMathIntrinsic(callee->getIntrinsicID()) &&
         (call.getType()->isFloatTy() || call.getType()->isDoubleTy()) &&
         !call.hasFnAttr(llvm::Attribute::StrictFP) &&
         !call.getFunction()->hasFnAttribute(llvm::Attribute::StrictFP) &&
         !call.getFastMathFlags().approxFunc();
}

} // namespace loom

#endif
