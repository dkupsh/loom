#ifndef LOOM_FRONTEND_IR_HOSTCOSINESTAGING_H
#define LOOM_FRONTEND_IR_HOSTCOSINESTAGING_H

#include "llvm/ADT/StringRef.h"

namespace loom::frontend {

/// Identifies an allocation charged to the HostCore cosine staging budget.
inline constexpr llvm::StringLiteral hostCosineStagingAttrName =
    "loom.host_cosine_staging";

} // namespace loom::frontend

#endif
