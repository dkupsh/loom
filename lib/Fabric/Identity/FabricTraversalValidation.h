#ifndef LOOM_LIB_FABRIC_IDENTITY_FABRICTRAVERSALVALIDATION_H
#define LOOM_LIB_FABRIC_IDENTITY_FABRICTRAVERSALVALIDATION_H

#include "Fabric/Identity/FabricRefImport.h"

namespace loom::fabric::detail {

/// Checks traversal owners and ordinals, including the directed connection
/// relation for point connections. Callers supplying other traversals from
/// outside the view must also check admission.
llvm::Error validateTraversalStructure(const FabricArtifactView &view,
                                       const FabricPhysicalTraversalRef &ref);

} // namespace loom::fabric::detail

#endif // LOOM_LIB_FABRIC_IDENTITY_FABRICTRAVERSALVALIDATION_H
