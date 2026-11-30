#include "Mapping/Artifact/SpatialRouteStreamVerification.h"

using namespace loom::mapping;

char SplitBoundaryStreamConflict::ID;
char SpatialPeIngressStreamConflict::ID;

SplitBoundaryStreamConflict::SplitBoundaryStreamConflict(
    fabric::FabricBoundaryOccurrenceRef owner)
    : ErrorInfo(ArtifactErrorKind::Content,
                "split t2s boundary " + llvm::Twine(owner.id()) +
                    " carries distinct logical nets on opposite outputs"),
      owner(owner) {}

SpatialPeIngressStreamConflict::SpatialPeIngressStreamConflict(
    fabric::FabricPeOccurrenceRef pe, fabric::FabricOrdinal input)
    : ErrorInfo(ArtifactErrorKind::Content,
                "Spatial PE " + llvm::Twine(pe.id()) + " input " +
                    llvm::Twine(input) +
                    " carries distinct logical nets to FU inputs"),
      pe(pe), input(input) {}

llvm::Error SpatialRouteStreamVerification::recordBoundaryTraversal(
    const fabric::FabricPhysicalTraversalRef &traversal,
    std::uint64_t logicalNet) {
  const auto *boundary = boundaryStreamOutput(traversal);
  if (!boundary)
    return llvm::Error::success();

  auto &selection =
      boundaries_
          .try_emplace(boundary->owner.id(),
                       BoundarySelection{logicalNet, boundary->output})
          .first->second;
  selection = selection.with(logicalNet, boundary->output);
  if (selection.conflicts())
    return llvm::make_error<SplitBoundaryStreamConflict>(boundary->owner);
  return llvm::Error::success();
}

bool SpatialRouteStreamVerification::admitsBoundaryTraversal(
    const fabric::FabricPhysicalTraversalRef &traversal,
    std::uint64_t logicalNet) const {
  const auto *boundary = boundaryStreamOutput(traversal);
  if (!boundary)
    return true;
  const auto found = boundaries_.find(boundary->owner.id());
  return found == boundaries_.end() ||
         !found->second.with(logicalNet, boundary->output).conflicts();
}

llvm::Error SpatialRouteStreamVerification::recordSpatialPeIngress(
    const fabric::FabricPhysicalTraversalRef &traversal,
    ::fabric::DataPathKind endpointKind, std::uint64_t logicalNet) {
  const auto ingress = spatialPeIngress(traversal, endpointKind);
  if (!ingress)
    return llvm::Error::success();
  if (peInputs_.try_emplace(ingress->key(), logicalNet).first->second !=
      logicalNet)
    return llvm::make_error<SpatialPeIngressStreamConflict>(ingress->pe,
                                                            ingress->input);
  return llvm::Error::success();
}
