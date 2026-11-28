#ifndef LOOM_MAPPING_ARTIFACT_SPATIALROUTESTREAMVERIFICATION_H
#define LOOM_MAPPING_ARTIFACT_SPATIALROUTESTREAMVERIFICATION_H

#include "Fabric/IR/BoundaryDataPath.h"
#include "Fabric/Identity/FabricRefs.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>
#include <utility>

namespace loom::mapping {

class SplitBoundaryStreamConflict final
    : public llvm::ErrorInfo<SplitBoundaryStreamConflict> {
public:
  static char ID;

  explicit SplitBoundaryStreamConflict(
      fabric::FabricBoundaryOccurrenceRef owner)
      : owner(owner) {}

  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

  const fabric::FabricBoundaryOccurrenceRef owner;
};

class SpatialPeIngressStreamConflict final
    : public llvm::ErrorInfo<SpatialPeIngressStreamConflict> {
public:
  static char ID;

  explicit SpatialPeIngressStreamConflict(fabric::FabricPeOccurrenceRef pe,
                                          fabric::FabricOrdinal input)
      : pe(pe), input(input) {}

  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

  const fabric::FabricPeOccurrenceRef pe;
  const fabric::FabricOrdinal input;
};

/// The input-mux selector of a Spatial PE, identified by its PE occurrence and
/// untagged input ordinal. Temporal PE ingress is tag-selective and is owned
/// by the operand queue relations instead.
struct SpatialPeIngress final {
  fabric::FabricPeOccurrenceRef pe;
  fabric::FabricOrdinal input = 0;

  std::pair<fabric::FabricEntityId, fabric::FabricOrdinal> key() const {
    return {pe.id(), input};
  }
  friend bool operator<(const SpatialPeIngress &lhs,
                        const SpatialPeIngress &rhs) {
    return lhs.key() < rhs.key();
  }
  friend bool operator==(const SpatialPeIngress &lhs,
                         const SpatialPeIngress &rhs) {
    return lhs.key() == rhs.key();
  }
};

inline std::optional<SpatialPeIngress>
spatialPeIngress(const fabric::FabricPhysicalTraversalRef &traversal,
                 ::fabric::DataPathKind endpointKind) {
  const auto *selector =
      std::get_if<fabric::FabricPeSelectorPayload>(&traversal.payload);
  if (endpointKind != ::fabric::DataPathKind::Bits || !selector ||
      selector->source.owner !=
          fabric::FabricTransportEndpointOwnerRef::of(selector->owner))
    return std::nullopt;
  return SpatialPeIngress{selector->owner, selector->source.ordinal};
}

/// The boundary output a selected traversal forks a physical stream onto.
inline const fabric::FabricBoundaryTraversalPayload *
boundaryStreamOutput(const fabric::FabricPhysicalTraversalRef &traversal) {
  return std::get_if<fabric::FabricBoundaryTraversalPayload>(
      &traversal.payload);
}

/// Shared Mapping rule for physical streams that Fabric forks without tag
/// selection. Callers feed every selected traversal with its RouteTree's
/// logical net before traversals are deduplicated into the handshake graph:
/// * distinct logical nets may not select different outputs of one boundary;
///   only split t2s has more than one output, and its peer output is a
///   Fabric-owned consequence rather than a second logical net;
/// * one Spatial PE input may not reach FU inputs for distinct logical nets,
///   because its input mux is a selector rather than a flow separator.
/// Route search asks `admitsBoundaryTraversal` before it selects a boundary
/// output, so search and verification apply one rule.
class SpatialRouteStreamVerification final {
public:
  llvm::Error
  recordBoundaryTraversal(const fabric::FabricPhysicalTraversalRef &traversal,
                          std::uint64_t logicalNet);
  /// Whether recording `traversal` for `logicalNet` would keep every recorded
  /// boundary free of a split stream conflict.
  bool
  admitsBoundaryTraversal(const fabric::FabricPhysicalTraversalRef &traversal,
                          std::uint64_t logicalNet) const;
  llvm::Error
  recordSpatialPeIngress(const fabric::FabricPhysicalTraversalRef &traversal,
                         ::fabric::DataPathKind endpointKind,
                         std::uint64_t logicalNet);

private:
  struct BoundarySelection {
    std::uint64_t firstNet;
    fabric::FabricOrdinal firstOutput;
    bool hasDistinctNet = false;
    bool hasOppositeOutput = false;

    BoundarySelection with(std::uint64_t logicalNet,
                           fabric::FabricOrdinal output) const {
      BoundarySelection next = *this;
      next.hasDistinctNet |= logicalNet != firstNet;
      next.hasOppositeOutput |= output != firstOutput;
      return next;
    }
    bool conflicts() const { return hasDistinctNet && hasOppositeOutput; }
  };

  llvm::DenseMap<fabric::FabricEntityId, BoundarySelection> boundaries_;
  llvm::DenseMap<std::pair<fabric::FabricEntityId, fabric::FabricOrdinal>,
                 std::uint64_t>
      peInputs_;
};

} // namespace loom::mapping

#endif // LOOM_MAPPING_ARTIFACT_SPATIALROUTESTREAMVERIFICATION_H
