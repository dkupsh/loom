#ifndef LOOM_RUNTIME_STRICTHOSTSPECIALMATH_H
#define LOOM_RUNTIME_STRICTHOSTSPECIALMATH_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"

#include <iterator>

namespace loom {

enum class HostSpecialMathFormats { Binary32, Binary32AndBinary64 };

struct HostSpecialMathOperation {
  llvm::Intrinsic::ID intrinsic;
  llvm::StringLiteral mnemonic;
  llvm::StringLiteral mathOperation;
  HostSpecialMathFormats formats;

  bool providesBinary64() const {
    return formats == HostSpecialMathFormats::Binary32AndBinary64;
  }
};

inline constexpr HostSpecialMathOperation hostSpecialMathOperations[] = {
#define LOOM_HOST_SPECIAL_MATH(name, operation, arity, formats)                \
  {llvm::Intrinsic::name, #name, #operation, HostSpecialMathFormats::formats},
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

/// Resolves a `math` or `llvm.intr` dialect operation name.
inline const HostSpecialMathOperation *
lookupHostSpecialMathOperation(llvm::StringRef operationName) {
  auto operation = llvm::find_if(hostSpecialMathOperations, [&](auto &entry) {
    llvm::StringRef name = operationName;
    return (name.consume_front("math.") && name == entry.mathOperation) ||
           (name.consume_front("llvm.intr.") && name == entry.mnemonic);
  });
  return operation == std::end(hostSpecialMathOperations) ? nullptr : operation;
}

/// Whether a HostCore LLVM call has the freestanding special-math contract.
inline bool isStrictHostSpecialMath(const llvm::CallBase &call) {
  const llvm::Function *callee = call.getCalledFunction();
  const HostSpecialMathOperation *operation =
      callee ? lookupHostSpecialMathIntrinsic(callee->getIntrinsicID())
             : nullptr;
  return operation &&
         (call.getType()->isFloatTy() ||
          (call.getType()->isDoubleTy() && operation->providesBinary64())) &&
         !call.hasFnAttr(llvm::Attribute::StrictFP) &&
         !call.getFunction()->hasFnAttribute(llvm::Attribute::StrictFP) &&
         !call.getFastMathFlags().approxFunc();
}

} // namespace loom

#endif
