#ifndef LOOM_FRONTEND_COMPILATION_STRUCTUREDHOSTSPECIALMATH_H
#define LOOM_FRONTEND_COMPILATION_STRUCTUREDHOSTSPECIALMATH_H

#include "Frontend/Compilation/OwnershipCandidateGenerator.h"

namespace loom::frontend::detail {

llvm::Error stageHostSpecialMath(PreparedSpatialOwnershipSelection &prepared,
                                 const fabric::FinalizedFabricRoot &fabric,
                                 llvm::StringRef entrySymbol);

} // namespace loom::frontend::detail

#endif
