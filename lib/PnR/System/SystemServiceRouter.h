#ifndef LOOM_PNR_SYSTEM_SYSTEMSERVICEROUTER_H
#define LOOM_PNR_SYSTEM_SYSTEMSERVICEROUTER_H

#include "PnR/EndpointRouter.h"
#include "PnR/RoutingNegotiation.h"
#include "PnR/System/SystemCandidateState.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/FunctionExtras.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace loom::pnr::detail {

enum class SystemRoutingClosureFailureKind : std::uint8_t {
  FixedTerminalCapacityCut,
  NonClosure,
  NoProgress,
};

/// Exact fixed-terminal routing evidence that can reopen occurrence-level
/// graph binding choices. Service legs remain the router-owned subject; a
/// caller maps them to its own mutable decision domain.
struct SystemRoutingReopenWitness final {
  PnrIndex capacityCell = getInvalidPnrIndex();
  std::vector<PnrIndex> serviceLegs;
};

class SystemRoutingClosureFailure final
    : public llvm::ErrorInfo<SystemRoutingClosureFailure> {
public:
  static char ID;

  SystemRoutingClosureFailure(
      SystemRoutingClosureFailureKind kind, std::string message,
      std::optional<SystemRoutingReopenWitness> reopenWitness = std::nullopt)
      : kind_(kind), message_(std::move(message)),
        reopenWitness_(std::move(reopenWitness)) {}

  SystemRoutingClosureFailureKind kind() const { return kind_; }
  const std::optional<SystemRoutingReopenWitness> &reopenWitness() const {
    return reopenWitness_;
  }
  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

private:
  SystemRoutingClosureFailureKind kind_;
  std::string message_;
  std::optional<SystemRoutingReopenWitness> reopenWitness_;
};

struct CanonicalSystemServiceRoutes final {
  std::vector<SystemServiceRouteSelection> routes;
  std::vector<SystemServiceRouteNodeSelection> nodes;
  std::vector<SystemServiceRouteSinkSelection> sinks;
};

struct SystemServiceRouteTraversalExclusion final {
  PnrIndex leg = getInvalidPnrIndex();
  PnrIndex traversal = getInvalidPnrIndex();
};

enum class SystemServiceRouteRepairRegionKind : std::uint8_t {
  SingleSink,
  RootedSubtree,
};

struct SystemServiceRouteRepairRegion final {
  SystemServiceRouteRepairRegionKind kind;
  PnrIndex leg = getInvalidPnrIndex();
  PnrIndex anchor = getInvalidPnrIndex();
};

struct SystemServiceRoutesView final {
  llvm::ArrayRef<SystemServiceRouteSelection> routes;
  llvm::ArrayRef<SystemServiceRouteNodeSelection> nodes;
  llvm::ArrayRef<SystemServiceRouteSinkSelection> sinks;
};

using SystemRouteArcCostProjection =
    llvm::function_ref<llvm::Expected<llvm::ArrayRef<RouteCost>>(
        llvm::ArrayRef<std::uint64_t> workingCapacityUsage)>;

struct SystemServiceRouteBuildRequest final {
  llvm::ArrayRef<PnrIndex> legOrder;
  SystemRouteArcCostProjection currentArcCosts;
  std::optional<SystemServiceRoutesView> priorRoutes;
  std::optional<SystemServiceRouteTraversalExclusion> exclusion;
  std::optional<SystemServiceRouteRepairRegion> repairRegion;
  llvm::ArrayRef<PnrIndex> reroutedLegs;
  bool enforceCapacity = true;
};

struct SystemServiceRouteAtomicPatternCatalog final {
  std::vector<std::vector<PnrIndex>> traversalsByGroup;
  std::vector<std::uint64_t> unicastEligibility;
};

struct BuiltSystemServiceRoutes final {
  CanonicalSystemServiceRoutes selections;
  std::vector<std::uint64_t> capacityUsage;
};

/// Negotiation-local routing state derived once from one frozen System problem.
/// The scratch borrows the problem and must not outlive it. Lower-bound costs
/// remain immutable while prepared, so owner-backed revisions admit exact
/// EndpointRouter validation and heuristic reuse.
class SystemServiceRouterScratch final {
public:
  SystemServiceRouterScratch() = default;
  SystemServiceRouterScratch(const SystemServiceRouterScratch &) = delete;
  SystemServiceRouterScratch &
  operator=(const SystemServiceRouterScratch &) = delete;
  SystemServiceRouterScratch(SystemServiceRouterScratch &&) = delete;
  SystemServiceRouterScratch &operator=(SystemServiceRouterScratch &&) = delete;
  ~SystemServiceRouterScratch() = default;

  llvm::Error prepare(const FrozenSystemPnrProblem &problem,
                      PnrWorkLedgerView workLedger = {});

  std::uint64_t heuristicCacheHitCount() const {
    return endpointSearch_.heuristicCacheHitCount();
  }
  std::uint64_t heuristicBuildCount() const {
    return endpointSearch_.heuristicBuildCount();
  }
  std::uint64_t heuristicCacheEvictionCount() const {
    return endpointSearch_.heuristicCacheEvictionCount();
  }
  std::size_t heuristicCacheRetainedBytes() const {
    return endpointSearch_.heuristicCacheRetainedBytes();
  }
  llvm::ArrayRef<RouteCost> lowerBoundArcCosts() const {
    return lowerBoundArcCosts_;
  }
  std::size_t retainedStorageBytes() const;

private:
  friend llvm::Expected<BuiltSystemServiceRoutes>
  buildSystemServiceRoutes(const FrozenSystemPnrProblem &problem,
                           llvm::ArrayRef<PnrIndex> threadChoices,
                           llvm::ArrayRef<PnrIndex> graphChoices,
                           SystemServiceRouterScratch &scratch,
                           const SystemServiceRouteBuildRequest &request,
                           std::uint64_t &endpointExpansions);

  const FrozenSystemPnrProblem *preparedProblem_ = nullptr;
  SystemServiceRouteAtomicPatternCatalog atomicPatterns_;
  std::vector<RouteCost> lowerBoundArcCosts_;
  EndpointRouteInputRevisionOwner lowerBoundArcCostRevisionOwner_;
  EndpointRouteInputRevisionOwner currentArcCostRevisionOwner_;
  EndpointRouteSearchScratch endpointSearch_;
};

struct SystemFixedTerminalCapacityLegEvidence final {
  PnrIndex leg = getInvalidPnrIndex();
  // Endpoints selected by the probed route, for diagnostics.
  PnrIndex sourceEndpoint = getInvalidPnrIndex();
  std::vector<PnrIndex> sinkEndpoints;
  std::vector<PnrIndex> claimingTraversals;
  std::uint64_t minimumClaim = 0;
  std::uint64_t reachableEndpointCount = 0;
  std::vector<PnrIndex> unreachableSinkEndpoints;

  bool isForced() const { return !unreachableSinkEndpoints.empty(); }
};

struct SystemFixedTerminalCapacityConflict final {
  PnrIndex capacityCell = getInvalidPnrIndex();
  std::uint64_t usage = 0;
  std::uint64_t capacity = 0;
  std::uint64_t mandatoryUsage = 0;
  std::vector<SystemFixedTerminalCapacityLegEvidence> logicalNets;

  bool hasCertificate() const { return mandatoryUsage > capacity; }
};

llvm::Expected<std::vector<PnrIndex>>
buildSystemServiceRouteLegOrder(const FrozenEndpointRoutingTopology &topology,
                                SystemServiceRoutesView routes,
                                llvm::ArrayRef<std::uint64_t> capacityUsage);

llvm::Expected<std::vector<std::uint64_t>>
measureSystemServiceRouteCapacityUsage(
    const FrozenEndpointRoutingTopology &topology,
    SystemServiceRoutesView routes, bool enforceCapacity);

llvm::Expected<std::uint64_t> measureSystemServiceRouteTraversalClaim(
    const FrozenEndpointRoutingTopology &topology,
    SystemServiceRoutesView routes);

llvm::Expected<std::vector<SystemFixedTerminalCapacityConflict>>
analyzeSystemFixedTerminalCapacityConflicts(
    const FrozenSystemPnrProblem &problem,
    llvm::ArrayRef<PnrIndex> threadChoices,
    llvm::ArrayRef<PnrIndex> graphChoices, SystemServiceRoutesView routes,
    llvm::ArrayRef<std::uint64_t> capacityUsage);

llvm::Expected<BuiltSystemServiceRoutes>
buildSystemServiceRoutes(const FrozenSystemPnrProblem &problem,
                         llvm::ArrayRef<PnrIndex> threadChoices,
                         llvm::ArrayRef<PnrIndex> graphChoices,
                         SystemServiceRouterScratch &scratch,
                         const SystemServiceRouteBuildRequest &request,
                         std::uint64_t &endpointExpansions);

llvm::Error verifySystemServiceRoutes(
    const FrozenSystemPnrProblem &problem,
    llvm::ArrayRef<PnrIndex> threadChoices,
    llvm::ArrayRef<PnrIndex> graphChoices,
    llvm::ArrayRef<SystemServiceRouteSelection> routes,
    llvm::ArrayRef<SystemServiceRouteNodeSelection> nodes,
    llvm::ArrayRef<SystemServiceRouteSinkSelection> sinks);

} // namespace loom::pnr::detail

#endif // LOOM_PNR_SYSTEM_SYSTEMSERVICEROUTER_H
