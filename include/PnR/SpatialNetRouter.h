#ifndef LOOM_PNR_SPATIALNETROUTER_H
#define LOOM_PNR_SPATIALNETROUTER_H

#include "PnR/EndpointRouter.h"
#include "PnR/SpatialRouteCostState.h"
#include "PnR/SpatialTagContinuity.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace loom::pnr {

/// Derived routing cut for one frozen NetUsesTraversal literal. The frozen
/// constraint remains the semantic owner; this ordinal form exists only while
/// one exact-repair probe is active.
struct SpatialTraversalRouteCut final {
  PnrIndex logicalNet = 0;
  std::optional<PnrIndex> sinkObligation;
  PnrIndex traversal = 0;
};

namespace detail {
class SpatialNetRouterPrivate;

enum class SpatialNegotiatedRouteScope : std::uint8_t {
  Preserve,
  SelectedSinks,
  WholeNet,
};

struct SpatialNegotiatedRoutePlan final {
  SpatialNegotiatedRouteScope scope = SpatialNegotiatedRouteScope::WholeNet;
  llvm::ArrayRef<PnrIndex> sinkObligations;
};
} // namespace detail

struct SpatialSequentialWholeNet final {};
struct SpatialSequentialSingleSink final {
  PnrIndex sinkObligation;
};
struct SpatialSequentialRootedSubtree final {
  PnrIndex rootEndpoint;
};
using SpatialSequentialRouteScope =
    std::variant<SpatialSequentialWholeNet, SpatialSequentialSingleSink,
                 SpatialSequentialRootedSubtree>;

/// Worker-local whole-net routing scratch. The selected logical net must
/// already be excluded from the supplied cost state. RouteTree and resource
/// mutations remain owned by the supplied SpatialMoveTransaction. After an
/// error, the caller rolls back that transaction and deselects the logical net
/// to restore the cost overlay.
class SpatialNetRouterScratch final {
public:
  SpatialNetRouterScratch();
  SpatialNetRouterScratch(const SpatialNetRouterScratch &) = delete;
  SpatialNetRouterScratch &operator=(const SpatialNetRouterScratch &) = delete;
  SpatialNetRouterScratch(SpatialNetRouterScratch &&) = delete;
  SpatialNetRouterScratch &operator=(SpatialNetRouterScratch &&) = delete;
  ~SpatialNetRouterScratch();

  llvm::Error prepare(const FrozenSpatialPnrProblem &problem,
                      SpatialPnrWorkLedgerView workLedger = {});
  llvm::Error beginConstraintSweep(llvm::ArrayRef<PnrIndex> logicalNets);
  llvm::Error finishConstraintNet(PnrIndex logicalNet);
  /// Sweep members whose boundary stream selections exclude a traversal for
  /// `logicalNet`; see SpatialRouteConstraintScratch.
  llvm::Error boundaryStreamBlockers(const SpatialCandidateState &candidate,
                                     PnrIndex logicalNet,
                                     std::vector<PnrIndex> &blockers);
  /// Defers `peers` so that `retriedNet` can route first; see
  /// SpatialRouteConstraintScratch.
  llvm::Error deferBoundaryStreamPeers(PnrIndex retriedNet,
                                       llvm::ArrayRef<PnrIndex> peers);

  llvm::Expected<detail::SpatialNegotiatedRoutePlan>
  planNegotiatedRoute(const SpatialCandidateState &candidate,
                      const SpatialRouteCostState &costs, PnrIndex logicalNet);

  /// Whether the internal RouteTree portion selected by a derived cut still
  /// contains its traversal. Source- and sink-local traversals belong to
  /// attachment decisions and are intentionally outside this query.
  llvm::Expected<bool>
  internalRouteCutHolds(const SpatialCandidateState &candidate,
                        const SpatialTraversalRouteCut &cut) const;

  /// Temporary traversal omissions constrain only this route search and
  /// compose with the caller's cut. They do not become frozen constraints.
  ///
  /// Every route below reports no route as the endpoint `Unreachable` failure,
  /// which proves that the net has no route under its fixed constraints, only
  /// when the failed query found no eligible path without dropping one by cost
  /// range, started from an empty RouteTree, no route relation or boundary
  /// stream selection of another net's current route excluded a traversal for
  /// it, no target required a buffered traversal only for prerequisite sinks
  /// without a route, the route has no temporary omission, and no boundary
  /// stream deferral of the sweep retried or deferred the net. Every other
  /// route that finds no path returns SpatialPathFinderClosureFailure
  /// NonClosure.
  llvm::Expected<RouteCost>
  routeWholeNet(SpatialMoveTransaction &move,
                const SpatialCandidateState &candidate,
                SpatialRouteCostState &costs, PnrIndex logicalNet,
                std::uint64_t endpointExpansionLimit,
                std::optional<SpatialTraversalRouteCut> cut = std::nullopt,
                llvm::ArrayRef<PnrIndex> omittedTraversals = {});
  llvm::Expected<RouteCost>
  routeSingleSink(SpatialMoveTransaction &move,
                  const SpatialCandidateState &candidate,
                  SpatialRouteCostState &costs, PnrIndex logicalNet,
                  PnrIndex sinkObligation, std::uint64_t endpointExpansionLimit,
                  std::optional<SpatialTraversalRouteCut> cut = std::nullopt);
  llvm::Expected<RouteCost> routeRootedSubtree(
      SpatialMoveTransaction &move, const SpatialCandidateState &candidate,
      SpatialRouteCostState &costs, PnrIndex logicalNet, PnrIndex rootEndpoint,
      std::uint64_t endpointExpansionLimit,
      std::optional<SpatialTraversalRouteCut> cut = std::nullopt);
  llvm::Expected<RouteCost>
  routeSinkSet(SpatialMoveTransaction &move,
               const SpatialCandidateState &candidate,
               SpatialRouteCostState &costs, PnrIndex logicalNet,
               llvm::ArrayRef<PnrIndex> sinkObligations,
               std::uint64_t endpointExpansionLimit,
               std::optional<SpatialTraversalRouteCut> cut = std::nullopt,
               llvm::ArrayRef<PnrIndex> omittedTraversals = {});

  /// Release the requested portion and return its sink obligations in
  /// canonical order. The sweep releases every requested portion before it
  /// builds the exact working occupancy.
  llvm::Error releaseSequentialRoute(SpatialMoveTransaction &move,
                                     const SpatialCandidateState &candidate,
                                     PnrIndex logicalNet,
                                     const SpatialSequentialRouteScope &scope,
                                     std::vector<PnrIndex> &sinks);
  llvm::Error
  reconcileSequentialCapacity(const SpatialCandidateState &candidate,
                              PnrIndex logicalNet,
                              llvm::MutableArrayRef<std::uint64_t> usage);
  /// Search an already released portion. Working occupancy includes the
  /// retained trees. A completed branch is reserved before the next search.
  llvm::Expected<RouteCost> routeSequentialReleased(
      SpatialMoveTransaction &move, const SpatialCandidateState &candidate,
      SpatialRouteCostState &costs, PnrIndex logicalNet,
      llvm::ArrayRef<PnrIndex> sinks,
      llvm::MutableArrayRef<std::uint64_t> usage,
      std::uint64_t endpointExpansionLimit,
      std::optional<SpatialTraversalRouteCut> cut = std::nullopt,
      llvm::ArrayRef<PnrIndex> omittedTraversals = {});

  std::uint64_t endpointQueryCount() const;
  std::uint64_t endpointExpansionCount() const {
    return endpointSearch_.endpointExpansionCount();
  }
  std::uint64_t heuristicCacheHitCount() const {
    return endpointSearch_.heuristicCacheHitCount();
  }
  std::uint64_t heuristicBuildCount() const {
    return endpointSearch_.heuristicBuildCount();
  }
  std::uint64_t forwardHeuristicQueryCount() const {
    return endpointSearch_.forwardHeuristicQueryCount();
  }
  std::uint64_t forwardHeuristicUnreachableCount() const {
    return endpointSearch_.forwardHeuristicUnreachableCount();
  }
  std::uint64_t heuristicCacheEvictionCount() const {
    return endpointSearch_.heuristicCacheEvictionCount();
  }
  std::uint64_t arcCostValidationScanCount() const {
    return endpointSearch_.arcCostValidationScanCount();
  }
  std::uint64_t physicalTimingValidationScanCount() const {
    return endpointSearch_.physicalTimingValidationScanCount();
  }
  std::size_t heuristicCacheEntryCount() const {
    return endpointSearch_.heuristicCacheEntryCount();
  }
  std::size_t heuristicCacheRetainedBytes() const {
    return endpointSearch_.heuristicCacheRetainedBytes();
  }
  std::size_t retainedStorageBytes() const;

private:
  friend class SpatialActionExecutorScratch;
  void restoreRouteWork(std::uint64_t expansions, std::uint64_t queries);

  struct SourceCandidate final {
    PnrIndex endpoint = 0;
    PnrIndex replicationGroup = getInvalidPnrIndex();
  };

  struct TargetCandidate final {
    PnrIndex endpoint = 0;
    PnrIndex sinkObligation = 0;
    bool requiresTraversal = false;
    /// The buffered-traversal requirement comes only from external sink
    /// prerequisites that have no route yet, which the progress verifier
    /// does not check in the current state.
    bool requiresTraversalAhead = false;
  };

  /// What shaped the failed endpoint query of one route besides its fixed
  /// constraints.
  struct NoRouteEvidence final {
    /// The query searched from a RouteTree that already held a branch, so
    /// earlier greedy choices of the same route shaped it.
    bool partialTree = false;
    /// Another net's current route excluded an eligible traversal.
    bool narrowedByOtherRoutes = false;
    /// A target required a buffered traversal ahead of the progress
    /// verifier, for a prerequisite sink that has no route yet.
    bool requiresTraversalAhead = false;
  };

  llvm::Error collectSourceFrontier(
      const RouteTreeState &tree, PnrIndex unroutedSource,
      std::optional<SpatialTraversalRouteCut> cut = std::nullopt);
  llvm::Error
  collectTargetFrontier(const SpatialCandidateState &candidate,
                        PnrIndex logicalNet, PnrIndex sinkCount,
                        std::optional<PnrIndex> onlySink = std::nullopt,
                        bool allowEmpty = false);
  llvm::Error addPathClaims(const FrozenSpatialRoutingGraph &routing,
                            llvm::ArrayRef<PnrIndex> forwardArcs,
                            llvm::MutableArrayRef<std::uint64_t> usage = {});
  llvm::Error markSubtree(const RouteTreeState &tree, PnrIndex rootEndpoint);
  llvm::Error collectCurrentClaims(const RouteTreeState &tree);
  llvm::Error updateCurrentTagUses(const RouteTreeState &tree,
                                   SpatialRouteCostState &costs);
  /// Same contract as updateCurrentTagUses for a tree that just attached one
  /// branch, extending the retained continuity projection instead of
  /// rebuilding it whenever the branch starts no new segment.
  llvm::Error updateTagUsesForBranch(const RouteTreeState &tree,
                                     SpatialRouteCostState &costs,
                                     PnrIndex attachment,
                                     llvm::ArrayRef<PnrIndex> branchArcs);
  llvm::Expected<RouteCost> routeSelectedSinks(
      SpatialMoveTransaction &move, const SpatialCandidateState &candidate,
      SpatialRouteCostState &costs, PnrIndex logicalNet,
      std::uint64_t endpointExpansionLimit,
      std::optional<SpatialTraversalRouteCut> cut,
      llvm::ArrayRef<PnrIndex> omittedTraversals = {},
      std::optional<llvm::MutableArrayRef<std::uint64_t>> capacityUsage = {});
  llvm::Expected<RouteCost> searchSelectedSinks(
      SpatialMoveTransaction &move, const SpatialCandidateState &candidate,
      SpatialRouteCostState &costs, PnrIndex logicalNet,
      std::uint64_t endpointExpansionLimit,
      std::optional<SpatialTraversalRouteCut> cut,
      llvm::ArrayRef<PnrIndex> omittedTraversals, NoRouteEvidence &evidence,
      std::optional<llvm::MutableArrayRef<std::uint64_t>> capacityUsage);
  void beginEndpointMarks();

  EndpointRouteSearchScratch endpointSearch_;
  std::vector<SourceCandidate> sourceCandidates_;
  std::vector<PnrIndex> sourceEndpoints_;
  std::vector<PnrIndex> sourceReplicationGroups_;
  std::vector<PnrIndex> excludedAttachmentEndpoints_;
  std::vector<std::uint64_t> sourceTimingArrivalQuanta_;
  std::vector<TargetCandidate> targetCandidates_;
  std::vector<PnrIndex> targetEndpoints_;
  std::vector<PnrIndex> targetPreferenceRanks_;
  std::vector<std::uint8_t> targetRequiresTraversal_;
  std::vector<std::uint64_t> targetTimingDelayQuanta_;
  std::vector<PnrIndex> targetObligationByEndpoint_;
  std::vector<std::uint8_t> unresolvedSinks_;
  std::vector<std::uint64_t> prospectiveClaimBits_;
  std::vector<std::uint64_t> bufferedTraversalBits_;
  std::vector<std::uint64_t> effectiveTraversalBits_;
  std::vector<std::uint64_t> arcTimingDelayQuanta_;
  std::vector<std::uint8_t> arcTimingRegisteredDestination_;
  EndpointRouteInputRevisionOwner physicalTimingRevisionOwner_;
  std::vector<std::uint64_t> routeNodeTimingArrivals_;
  std::vector<std::pair<PnrIndex, std::uint64_t>> routeNodeTimingWorklist_;
  std::vector<std::uint64_t> endpointMarks_;
  std::vector<PnrIndex> subtreeWorklist_;
  SpatialTagContinuityProjection tagContinuity_;
  SpatialTagContinuityScratch tagContinuityScratch_;
  /// Cold oracle for LOOM_PNR_VERIFY_TAG_CONTINUITY=1; empty otherwise.
  SpatialTagContinuityProjection tagContinuityShadow_;
  SpatialTagContinuityScratch tagContinuityShadowScratch_;
  std::uint64_t endpointMarkEpoch_ = 0;
  std::unique_ptr<detail::SpatialNetRouterPrivate> private_;
  const FrozenSpatialPnrProblem *preparedProblem_ = nullptr;
};

} // namespace loom::pnr

#endif // LOOM_PNR_SPATIALNETROUTER_H
