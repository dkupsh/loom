#ifndef LOOM_FRONTEND_IR_HOSTSPECIALMATHSTAGING_H
#define LOOM_FRONTEND_IR_HOSTSPECIALMATHSTAGING_H

#include "llvm/ADT/StringRef.h"

namespace loom::frontend {

/// Identifies storage charged to the HostCore special-math staging budget.
inline constexpr llvm::StringLiteral hostSpecialMathStagingAttrName =
    "loom.host_special_math_staging";

} // namespace loom::frontend

#endif
