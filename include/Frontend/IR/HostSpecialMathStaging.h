#ifndef LOOM_FRONTEND_IR_HOSTSPECIALMATHSTAGING_H
#define LOOM_FRONTEND_IR_HOSTSPECIALMATHSTAGING_H

#include "llvm/ADT/StringRef.h"

namespace loom::frontend {

/// Identifies an allocation charged to the HostCore special-math staging
/// budget. The wire spelling also identifies existing cosine staging artifacts.
inline constexpr llvm::StringLiteral hostSpecialMathStagingAttrName =
    "loom.host_cosine_staging";

} // namespace loom::frontend

#endif
