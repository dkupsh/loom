#pragma once

#include "PnR/PnrIndex.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>

namespace loom::fabric {
class FabricArtifactView;
enum class FabricPortDirection : std::uint32_t;
} // namespace loom::fabric

namespace loom::pnr {
class FrozenSpatialPnrProblem;
struct FrozenSpatialGraphBoundary;
class SpatialCandidateState;
class SpatialMoveTransaction;
} // namespace loom::pnr

namespace loom::test {

llvm::Expected<pnr::PnrIndex>
moduleBoundaryAttachmentOption(const fabric::FabricArtifactView &fabric,
                               const pnr::FrozenSpatialPnrProblem &problem,
                               const pnr::FrozenSpatialGraphBoundary &boundary,
                               fabric::FabricPortDirection direction,
                               std::uint64_t ordinal);

llvm::Error selectReachableGraphBoundaries(
    pnr::SpatialCandidateState &candidate, pnr::SpatialMoveTransaction &move,
    llvm::ArrayRef<pnr::PnrIndex> selectedPortAttachments = {},
    bool requireDistinctEndpoints = false);

} // namespace loom::test
