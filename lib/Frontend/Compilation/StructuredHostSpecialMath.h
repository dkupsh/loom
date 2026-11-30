#ifndef LOOM_FRONTEND_COMPILATION_STRUCTUREDHOSTSPECIALMATH_H
#define LOOM_FRONTEND_COMPILATION_STRUCTUREDHOSTSPECIALMATH_H

#include "Frontend/Compilation/OwnershipCandidateGenerator.h"

namespace loom {
class SpatialRegionOp;
} // namespace loom

namespace loom::frontend::detail {

/// Whether the scope contains writes into storage reserved for a HostCore
/// pre-pass. Those writes and their loop remain owned by the caller.
bool containsHostSpecialMathStagingWrites(mlir::Operation *scope);

llvm::Error materializeConstantRotates(
    loom::SpatialRegionOp spatial, const fabric::FinalizedFabricRoot &fabric);

llvm::Error stageHostSpecialMath(PreparedSpatialOwnershipSelection &prepared,
                                 const fabric::FinalizedFabricRoot &fabric,
                                 llvm::StringRef entrySymbol,
                                 InvocationRuntime runtime);

} // namespace loom::frontend::detail

#endif
