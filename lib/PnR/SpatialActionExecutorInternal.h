#ifndef LOOM_LIB_PNR_SPATIALACTIONEXECUTORINTERNAL_H
#define LOOM_LIB_PNR_SPATIALACTIONEXECUTORINTERNAL_H

#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"

namespace loom::pnr::detail {

llvm::Error executorError(const llvm::Twine &message);
llvm::Error intrinsicTransitionFailure(const llvm::Twine &message);
/// Consumes a no-route failure that a profile admitting unrouted obligations
/// may retain: an endpoint search that is unreachable or reaches its work
/// limit, or a route that the net router reports as a non-closure because its
/// failure does not hold under fixed constraints alone.
/// Every other failure is returned.
llvm::Error consumeRetainableRouteFailure(llvm::Error failure);

} // namespace loom::pnr::detail

#endif // LOOM_LIB_PNR_SPATIALACTIONEXECUTORINTERNAL_H
