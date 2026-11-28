#ifndef LOOM_TEST_MAPPING_SPATIALROUTEVERIFICATIONTESTSUPPORT_H
#define LOOM_TEST_MAPPING_SPATIALROUTEVERIFICATIONTESTSUPPORT_H

#include "Mapping/Artifact/MappingArtifact.h"

namespace loom::test {

void rejectUnattachedSwitchBranch(
    ::mapping::SpatialOp root, const ArtifactStore &store,
    const mapping::FinalizedSpatialMapping &mapping,
    const fabric::FabricArtifactView &fabric);

void exerciseSpatialRouteStreamVerification(
    mlir::MLIRContext &context,
    const ::dataflow::CanonicalDataflowArtifact &dataflow,
    const ArtifactStore &store);

} // namespace loom::test

#endif // LOOM_TEST_MAPPING_SPATIALROUTEVERIFICATIONTESTSUPPORT_H
