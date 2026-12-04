#ifndef LOOM_LIB_PNR_SPATIALROUTECONSTRAINTMODEL_H
#define LOOM_LIB_PNR_SPATIALROUTECONSTRAINTMODEL_H

#include "Mapping/Artifact/SpatialRouteStreamVerification.h"
#include "PnR/FrozenConstraintIndex.h"
#include "PnR/PnrIndex.h"
#include "SequentialRouting/SequentialRoutingFacts.h"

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
  // Counts the domain and operand bitmap rows that a sweep can capture in
  // each projection. Several relations can share the same operand row.
  std::pair<std::uint64_t, std::uint64_t> sequentialFactRowCounts() const;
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

/// The traversals one route search of a logical net may use.
struct SpatialRouteEligibility final {
  llvm::ArrayRef<std::uint64_t> traversalBits;
  /// A route relation or the boundary stream rule, evaluated against another
  /// net's current RouteTree, removed a traversal that the Fabric and the
  /// net's own domains admit. Such a selection can change, so a search that
  /// finds no path under it proves nothing about the net alone.
  bool narrowedByOtherRoutes = false;
};

/// Allocation-free worker-local route constraint projection and verifier.
///
/// Boundary stream eligibility compares a routed net with every other net's
/// current RouteTree, including nets still pending in the sweep, so a
/// preserved route can never be overtaken. A sweep may instead defer peers of
/// a net that found no route: the peers stop blocking until they finish, and
/// the sweep owner must reroute the net and each peer. Sweep membership and
/// deferral state exist only on a Fabric with split boundary traversals.
class SpatialRouteConstraintScratch final {
public:
  llvm::Error prepare(const FrozenSpatialPnrProblem &problem);
  llvm::Error beginSweep(llvm::ArrayRef<PnrIndex> logicalNets);
  llvm::Expected<SpatialRouteEligibility>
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
  /// Stops each of `peers` from blocking boundary streams until it finishes
  /// again, and marks `retriedNet` and the peers as stream reroutes until
  /// they finish. The sweep owner must reroute all of them before closing the
  /// sweep.
  llvm::Error deferBoundaryStreamPeers(PnrIndex retriedNet,
                                       llvm::ArrayRef<PnrIndex> peers);
  /// Whether `logicalNet` retried, or was deferred by, a boundary stream
  /// deferral of the active sweep and has not finished since. Such an attempt
  /// follows a bounded heuristic, so its failure proves nothing about the net.
  bool boundaryStreamRerouted(PnrIndex logicalNet) const {
    return logicalNet < streamDeferrals_.size() &&
           (streamDeferrals_[logicalNet] & StreamRerouted) != 0;
  }
  llvm::Error verifyAll(const SpatialCandidateState &candidate);
  llvm::Error verifyAffected(const SpatialCandidateState &candidate,
                             llvm::ArrayRef<PnrIndex> logicalNets);
  llvm::Error captureSequentialFacts(const SpatialCandidateState &candidate,
                                     SequentialRouteConstraintFacts &facts);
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
  /// Narrows the eligible traversals by the net's own domains and by its
  /// relations to other nets' current routes. Returns whether a relation
  /// removed a traversal.
  llvm::Expected<bool>
  narrowByNetConstraints(const SpatialCandidateState &candidate,
                         PnrIndex logicalNet);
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
  /// Per-net boundary stream deferral state of the active sweep.
  enum StreamDeferral : std::uint8_t {
    StreamPeerDeferred = 1,
    StreamRerouted = 2,
  };
  std::vector<std::uint8_t> streamDeferrals_;
  std::vector<std::uint64_t> relationMarks_;
  std::vector<PnrIndex> affectedRelations_;
  std::uint64_t relationEpoch_ = 0;
  bool sweepActive_ = false;
};

} // namespace detail
} // namespace loom::pnr

#endif // LOOM_LIB_PNR_SPATIALROUTECONSTRAINTMODEL_H
