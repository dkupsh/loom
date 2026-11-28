#ifndef LOOM_LIB_PNR_SPATIALROUTECONSTRAINTMODEL_H
#define LOOM_LIB_PNR_SPATIALROUTECONSTRAINTMODEL_H

#include "Mapping/Artifact/SpatialRouteStreamVerification.h"
#include "PnR/FrozenConstraintIndex.h"
#include "PnR/PnrIndex.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace loom::pnr {

class FrozenSpatialPnrProblem;
class FrozenSpatialResourceIndex;
class FrozenSpatialRoutingGraph;
class FrozenSpatialTransferIndex;
class SpatialCandidateState;

namespace detail {

class SpatialRouteConstraintViolation final
    : public llvm::ErrorInfo<SpatialRouteConstraintViolation> {
public:
  static char ID;
  explicit SpatialRouteConstraintViolation(llvm::StringRef message)
      : message_(message) {}

  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

private:
  std::string message_;
};

enum class SpatialRouteConstraintProjection : std::uint8_t {
  Traversal,
  ResourceState,
};

enum class SpatialRouteConstraintRelationKind : std::uint8_t {
  Equal,
  Disjoint,
};

struct SpatialRouteConstraintDomain final {
  PnrIndex valueOffset = 0;
  PnrIndex valueCount = 0;
  bool restricted = false;
};

struct SpatialRouteConstraintRelation final {
  SpatialRouteConstraintProjection projection =
      SpatialRouteConstraintProjection::Traversal;
  SpatialRouteConstraintRelationKind kind =
      SpatialRouteConstraintRelationKind::Equal;
  PnrIndex memberOffset = 0;
  PnrIndex memberCount = 0;
};

/// Removable dense projection of route-set constraints. RouteTree remains the
/// only selected traversal authority; this model contains only exact K-to-F
/// domains and relation incidence needed by hot search, plus the boundary
/// traversals on which the shared Mapping stream rule can reject a selection.
class SpatialRouteConstraintModel final {
public:
  static llvm::Expected<std::shared_ptr<const SpatialRouteConstraintModel>>
  create(const ArtifactIdentity &dataflowIdentity,
         const FrozenConstraintIndex &constraints,
         const FrozenSpatialTransferIndex &transfers,
         const FrozenSpatialResourceIndex &resources,
         const FrozenSpatialRoutingGraph &routing);

  llvm::ArrayRef<PnrIndex> equalityClosure(PnrIndex logicalNet) const;
  llvm::ArrayRef<PnrIndex> netRelations(PnrIndex logicalNet) const;
  llvm::ArrayRef<SpatialRouteConstraintRelation> relations() const {
    return relations_;
  }
  llvm::ArrayRef<PnrIndex>
  relationMembers(const SpatialRouteConstraintRelation &relation) const;
  bool netHasConstraints(PnrIndex logicalNet) const;
  /// Ascending traversals of boundaries with more than one output. Only these
  /// can fork one physical stream onto distinct logical nets.
  llvm::ArrayRef<PnrIndex> boundaryStreamTraversals() const {
    return boundaryStreamTraversals_;
  }

private:
  std::vector<PnrIndex> boundaryStreamTraversals_;
  std::vector<SpatialRouteConstraintDomain> traversalDomains_;
  std::vector<PnrIndex> traversalDomainValues_;
  std::vector<SpatialRouteConstraintDomain> resourceStateDomains_;
  std::vector<PnrIndex> resourceStateDomainValues_;
  std::vector<SpatialRouteConstraintRelation> relations_;
  std::vector<PnrIndex> relationMembers_;
  std::vector<PnrIndex> netRelationOffsets_;
  std::vector<PnrIndex> netRelations_;
  std::vector<PnrIndex> netEqualityComponents_;
  std::vector<PnrIndex> equalityComponentOffsets_;
  std::vector<PnrIndex> equalityComponentMembers_;
  std::vector<std::uint8_t> netConstraintFlags_;

  friend class SpatialRouteConstraintScratch;
};

/// Allocation-free worker-local route constraint projection and verifier.
///
/// Boundary stream eligibility compares a routed net with every other net's
/// current RouteTree, including nets still pending in the sweep, so a
/// preserved route can never be overtaken. A sweep may instead defer a peer:
/// the peer stops blocking until it finishes, and its owner must reroute it.
class SpatialRouteConstraintScratch final {
public:
  llvm::Error prepare(const FrozenSpatialPnrProblem &problem);
  llvm::Error beginSweep(llvm::ArrayRef<PnrIndex> logicalNets);
  llvm::Expected<llvm::ArrayRef<std::uint64_t>>
  eligibleTraversals(const SpatialCandidateState &candidate,
                     PnrIndex logicalNet);
  llvm::Error finishNet(PnrIndex logicalNet);
  /// Appends the sweep members, not yet deferred, whose current boundary
  /// stream selections exclude an active traversal for `logicalNet`. These
  /// are potential blockers: the traversal need not be reachable by the route
  /// that failed.
  llvm::Error boundaryStreamBlockers(const SpatialCandidateState &candidate,
                                     PnrIndex logicalNet,
                                     std::vector<PnrIndex> &blockers);
  /// Stops `logicalNet` from blocking boundary streams until it finishes
  /// again. The sweep owner must reroute it before closing the sweep.
  llvm::Error deferBoundaryStreamPeer(PnrIndex logicalNet);
  /// Whether the boundary stream rule excludes an active traversal for
  /// `logicalNet` against the current RouteTrees of the nets that are not
  /// deferred. A route that fails under such an exclusion depends on other
  /// routes and therefore proves nothing about `logicalNet` alone.
  llvm::Expected<bool>
  excludesBoundaryStream(const SpatialCandidateState &candidate,
                         PnrIndex logicalNet);
  llvm::Error verifyAll(const SpatialCandidateState &candidate);
  llvm::Error verifyAffected(const SpatialCandidateState &candidate,
                             llvm::ArrayRef<PnrIndex> logicalNets);
  std::size_t retainedStorageBytes() const;

private:
  void clearBits(std::vector<std::uint64_t> &bits);
  llvm::Error collectSelected(const SpatialCandidateState &candidate,
                              PnrIndex logicalNet,
                              SpatialRouteConstraintProjection projection,
                              std::vector<std::uint64_t> &bits);
  bool traversalAllowedByResourceBits(PnrIndex traversal,
                                      llvm::ArrayRef<std::uint64_t> bits,
                                      bool requireSubset) const;
  llvm::Error verifyNetDomains(const SpatialCandidateState &candidate,
                               PnrIndex logicalNet);
  llvm::Error verifyRelation(const SpatialCandidateState &candidate,
                             PnrIndex relation);
  bool netSelectsTraversal(const SpatialCandidateState &candidate,
                           PnrIndex logicalNet, PnrIndex traversal) const;
  /// Visits every boundary stream traversal that the selections of the
  /// other nets, except deferred peers, exclude for `logicalNet`.
  llvm::Error
  visitExcludedBoundaryStreams(const SpatialCandidateState &candidate,
                               PnrIndex logicalNet,
                               llvm::function_ref<void(PnrIndex)> visit) const;
  llvm::Error verifyBoundaryStreams(const SpatialCandidateState &candidate);

  const FrozenSpatialPnrProblem *problem_ = nullptr;
  const SpatialRouteConstraintModel *model_ = nullptr;
  std::vector<std::uint64_t> activeTraversalBits_;
  std::vector<std::uint64_t> eligibleTraversalBits_;
  std::vector<std::uint64_t> selectedTraversalBits_;
  std::vector<std::uint64_t> selectedResourceStateBits_;
  std::vector<std::uint64_t> referenceBits_;
  std::vector<std::uint64_t> seenBits_;
  std::vector<std::uint8_t> pendingNets_;
  std::vector<std::uint8_t> sweepNets_;
  std::vector<std::uint8_t> deferredStreamPeers_;
  std::vector<std::uint64_t> relationMarks_;
  std::vector<PnrIndex> affectedRelations_;
  std::uint64_t relationEpoch_ = 0;
  bool sweepActive_ = false;
};

} // namespace detail
} // namespace loom::pnr

#endif // LOOM_LIB_PNR_SPATIALROUTECONSTRAINTMODEL_H
