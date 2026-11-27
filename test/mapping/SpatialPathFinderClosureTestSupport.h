#ifndef LOOM_TEST_MAPPING_SPATIALPATHFINDERCLOSURETESTSUPPORT_H
#define LOOM_TEST_MAPPING_SPATIALPATHFINDERCLOSURETESTSUPPORT_H

namespace mlir {
class MLIRContext;
}

namespace loom {
class ArtifactStore;

namespace test {

void exerciseSpatialPathFinderRouteAlternatives(ArtifactStore &store,
                                                mlir::MLIRContext &context);

} // namespace test
} // namespace loom

#endif // LOOM_TEST_MAPPING_SPATIALPATHFINDERCLOSURETESTSUPPORT_H
