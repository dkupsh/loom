#pragma once

#include "Fabric/Artifact/FabricArtifact.h"

#include "llvm/Support/Error.h"

#include <memory>

namespace loom::pnr {
class FrozenSpatialPnrProblem;
}

namespace loom::test {

llvm::Error verifyTemporalPeIngressTagDomains(
    const fabric::FinalizedFabricRoot &fabric);

llvm::Error verifyTagScratchAdmission(
    const std::shared_ptr<const pnr::FrozenSpatialPnrProblem> &problemHandle);

} // namespace loom::test
