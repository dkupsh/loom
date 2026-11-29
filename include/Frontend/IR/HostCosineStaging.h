#ifndef LOOM_FRONTEND_IR_HOSTCOSINESTAGING_H
#define LOOM_FRONTEND_IR_HOSTCOSINESTAGING_H

#include "llvm/ADT/StringRef.h"

namespace loom::frontend {

/// Marks a loop or allocation owned by the HostCore cosine pre-pass.
inline constexpr llvm::StringLiteral hostCosineStagingAttrName =
    "loom.host_cosine_staging";

} // namespace loom::frontend

#endif
