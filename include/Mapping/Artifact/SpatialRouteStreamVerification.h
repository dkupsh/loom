#ifndef LOOM_MAPPING_ARTIFACT_SPATIALROUTESTREAMVERIFICATION_H
#define LOOM_MAPPING_ARTIFACT_SPATIALROUTESTREAMVERIFICATION_H

#include "Fabric/IR/BoundaryDataPath.h"
#include "Fabric/Identity/FabricRefs.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <utility>

namespace loom::mapping {

class SplitBoundaryStreamConflict final
    : public llvm::ErrorInfo<SplitBoundaryStreamConflict> {
public:
  inline static char ID = 0;

  explicit SplitBoundaryStreamConflict(
      fabric::FabricBoundaryOccurrenceRef owner)
      : owner(owner) {}

  void log(llvm::raw_ostream &stream) const override {
    stream << "split t2s boundary " << owner.id()
           << " carries distinct logical nets on opposite outputs";
  }
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }

  const fabric::FabricBoundaryOccurrenceRef owner;
};

class SpatialPeIngressStreamConflict final
    : public llvm::ErrorInfo<SpatialPeIngressStreamConflict> {
public:
  inline static char ID = 0;

  explicit SpatialPeIngressStreamConflict(fabric::FabricPeOccurrenceRef pe,
                                          fabric::FabricOrdinal input)
      : pe(pe), input(input) {}

  void log(llvm::raw_ostream &stream) const override {
    stream << "Spatial PE " << pe.id() << " input " << input
           << " carries distinct logical nets to FU inputs";
  }
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }

  const fabric::FabricPeOccurrenceRef pe;
  const fabric::FabricOrdinal input;
};

/// The input-mux selector of a Spatial PE, identified by its untagged PE input
/// endpoint. Temporal PE ingress is tag-selective and is owned by the operand
/// queue relations instead.
inline const fabric::FabricPeSelectorPayload *
spatialPeIngress(const fabric::FabricPhysicalTraversalRef &traversal,
                 ::fabric::DataPathKind endpointKind) {
  const auto *selector =
      std::get_if<fabric::FabricPeSelectorPayload>(&traversal.payload);
  if (endpointKind == ::fabric::DataPathKind::Bits && selector &&
      selector->source.owner ==
          fabric::FabricTransportEndpointOwnerRef::of(selector->owner))
    return selector;
  return nullptr;
}

/// Shared Mapping rule for physical streams that Fabric forks without tag
/// selection. Callers feed every selected traversal with its RouteTree's
/// logical net before traversals are deduplicated into the handshake graph:
/// * distinct logical nets may not select different outputs of one boundary;
///   only split t2s has more than one output, and its peer output is a
///   Fabric-owned consequence rather than a second logical net;
/// * one Spatial PE input may not reach FU inputs for distinct logical nets,
///   because its input mux is a selector rather than a flow separator.
class SpatialRouteStreamVerification final {
public:
  llvm::Error
  recordBoundaryTraversal(const fabric::FabricPhysicalTraversalRef &traversal,
                          std::uint64_t logicalNet) {
    const auto *boundary =
        std::get_if<fabric::FabricBoundaryTraversalPayload>(&traversal.payload);
    if (!boundary)
      return llvm::Error::success();

    auto &selection =
        boundaries_
            .try_emplace(boundary->owner.id(),
                         BoundarySelection{logicalNet, boundary->output})
            .first->second;
    selection.hasDistinctNet |= logicalNet != selection.firstNet;
    selection.hasOppositeOutput |= boundary->output != selection.firstOutput;
    if (selection.hasDistinctNet && selection.hasOppositeOutput)
      return llvm::make_error<SplitBoundaryStreamConflict>(boundary->owner);
    return llvm::Error::success();
  }

  llvm::Error
  recordSpatialPeIngress(const fabric::FabricPhysicalTraversalRef &traversal,
                         ::fabric::DataPathKind endpointKind,
                         std::uint64_t logicalNet) {
    const auto *selector = spatialPeIngress(traversal, endpointKind);
    if (!selector)
      return llvm::Error::success();

    const auto key =
        std::make_pair(selector->owner.id(), selector->source.ordinal);
    if (peInputs_.try_emplace(key, logicalNet).first->second != logicalNet)
      return llvm::make_error<SpatialPeIngressStreamConflict>(
          selector->owner, selector->source.ordinal);
    return llvm::Error::success();
  }

private:
  struct BoundarySelection {
    std::uint64_t firstNet;
    fabric::FabricOrdinal firstOutput;
    bool hasDistinctNet = false;
    bool hasOppositeOutput = false;
  };

  llvm::DenseMap<fabric::FabricEntityId, BoundarySelection> boundaries_;
  llvm::DenseMap<std::pair<fabric::FabricEntityId, fabric::FabricOrdinal>,
                 std::uint64_t>
      peInputs_;
};

} // namespace loom::mapping

#endif // LOOM_MAPPING_ARTIFACT_SPATIALROUTESTREAMVERIFICATION_H
