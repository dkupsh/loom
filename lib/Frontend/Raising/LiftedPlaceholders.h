#ifndef LOOM_FRONTEND_RAISING_LIFTEDPLACEHOLDERS_H
#define LOOM_FRONTEND_RAISING_LIFTEDPLACEHOLDERS_H

// Raising-internal contract between CFG-to-SCF structuring and the definition
// of the placeholders it creates. Neither entity is public: the marker has lift
// provenance only because the lift strips any marker its input spells, and the
// definition runs only inside buildRaisingPipeline after that lift.

#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringRef.h"

#include <memory>

namespace loom::raising {

// The discardable attribute the lift sets on each placeholder it creates for
// a value on a path that never reads it.
::llvm::StringRef liftedPlaceholderAttrName();

// Replace each marked llvm.mlir.undef or ub.poison whose type arith.constant
// represents (a signless integer, index, or floating scalar, or a fixed vector
// of those) with a zero constant, and drop every marker. Source undef and
// poison are unmarked and keep their meaning.
std::unique_ptr<::mlir::Pass> createDefineLiftedPlaceholdersPass();

} // namespace loom::raising

#endif // LOOM_FRONTEND_RAISING_LIFTEDPLACEHOLDERS_H
