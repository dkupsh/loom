#include "PnR/EndpointRouter.h"
#include "PnR/SpatialPnrProblem.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <system_error>
#include <utility>

using namespace loom::pnr;

namespace {

void fail(const char *test, const std::string &message) {
  llvm::errs() << test << ": " << message << '\n';
  std::exit(1);
}

template <typename T> T take(const char *test, llvm::Expected<T> value) {
  if (!value)
    fail(test, llvm::toString(value.takeError()));
  return *value;
}

void requireSuccess(const char *test, llvm::Error error) {
  if (error)
    fail(test, llvm::toString(std::move(error)));
}

void requirePath(const char *test, const EndpointRouteSearchResult &result,
                 PnrIndex source, PnrIndex target, RouteCost cost,
                 llvm::ArrayRef<PnrIndex> arcs) {
  if (result.source != source || result.target != target ||
      result.cost != cost || result.forwardArcs != arcs)
    fail(test, "route result does not match the canonical shortest path");
}

void expectFailure(const char *test,
                   llvm::Expected<EndpointRouteSearchResult> result,
                   EndpointRouteSearchFailureKind expected) {
  if (result)
    fail(test, "expected route search failure");
  bool matched = false;
  llvm::handleAllErrors(result.takeError(),
                        [&](const EndpointRouteSearchFailure &error) {
                          matched = error.kind() == expected;
                        });
  if (!matched)
    fail(test, "route search returned the wrong failure kind");
}

struct Fixture final {
  static constexpr PnrIndex noReplicationGroup = getInvalidPnrIndex();

  std::array<EndpointRoutingArc, 7> arcs{{
      {1, 0, 64, 8},
      {2, 1, 64, 8},
      {4, 2, 64, 8},
      {3, 3, 16, 8},
      {5, 4, 64, 8},
      {4, 5, 64, 8},
      {4, 6, 64, 8},
  }};
  std::array<PnrIndex, 7> arcSources{{0, 0, 1, 2, 2, 3, 5}};
  std::array<PnrIndex, 7> adjacencyOffsets{{0, 2, 3, 5, 6, 6, 7}};
  std::array<PnrIndex, 7> reverseAdjacencyOffsets{{0, 0, 1, 2, 3, 6, 7}};
  std::array<PnrIndex, 7> reverseArcOrdinals{{0, 1, 3, 2, 5, 6, 4}};
  std::array<PnrIndex, 7> traversalReplicationGroups{{
      noReplicationGroup,
      noReplicationGroup,
      noReplicationGroup,
      7,
      8,
      noReplicationGroup,
      noReplicationGroup,
  }};
  std::array<RouteCost, 7> lowerCosts{{10, 1, 1, 1, 1, 1, 1}};
  std::array<RouteCost, 7> currentCosts{{10, 1, 1, 1, 1, 1, 1}};

  EndpointRoutingGraphView graph() const {
    return {6,
            arcs,
            arcSources,
            adjacencyOffsets,
            reverseAdjacencyOffsets,
            reverseArcOrdinals,
            traversalReplicationGroups};
  }
};

EndpointRouteSearchRequest request(
    const Fixture &fixture, llvm::ArrayRef<PnrIndex> sources,
    llvm::ArrayRef<PnrIndex> sourceGroups, llvm::ArrayRef<PnrIndex> targets,
    llvm::ArrayRef<PnrIndex> targetRanks, std::uint32_t payloadWidth,
    std::uint64_t expansionLimit,
    const EndpointRouteInputRevisionOwner *lowerBoundRevisionOwner = nullptr,
    const EndpointRouteInputRevisionOwner *currentRevisionOwner = nullptr) {
  EndpointRouteSearchRequest result;
  result.sourceEndpoints = sources;
  result.sourceReplicationGroups = sourceGroups;
  result.targetEndpoints = targets;
  result.targetPreferenceRanks = targetRanks;
  result.lowerBoundArcCosts = fixture.lowerCosts;
  result.currentArcCosts = fixture.currentCosts;
  result.requiredPayloadWidthBits = payloadWidth;
  result.endpointExpansionLimit = expansionLimit;
  if (lowerBoundRevisionOwner)
    result.lowerBoundArcCostRevision = lowerBoundRevisionOwner->revision();
  if (currentRevisionOwner)
    result.currentArcCostRevision = currentRevisionOwner->revision();
  return result;
}

void arbitraryTopologyAndCanonicalTieBreak() {
  Fixture fixture;
  EndpointRouteSearchScratch scratch;
  requireSuccess(__func__, scratch.prepare(fixture.graph()));
  if (scratch.endpointExpansionCount() != 0)
    fail(__func__, "fresh route scratch retained endpoint work");
  const std::size_t retained = scratch.retainedStorageBytes();

  const std::array<PnrIndex, 1> sources{{0}};
  const std::array<PnrIndex, 1> unrestricted{{Fixture::noReplicationGroup}};
  const std::array<PnrIndex, 1> targetFour{{4}};
  const std::array<PnrIndex, 1> rankZero{{0}};
  const std::array<PnrIndex, 3> expected{{1, 3, 5}};
  const auto result =
      take(__func__, scratch.search(request(fixture, sources, unrestricted,
                                            targetFour, rankZero, 1, 64)));
  requirePath(__func__, result, 0, 4, 3, expected);

  const std::array<PnrIndex, 2> equalTargets{{3, 5}};
  const std::array<PnrIndex, 2> targetRanks{{1, 0}};
  const std::array<PnrIndex, 2> preferredTargetPath{{1, 4}};
  const auto tied =
      take(__func__, scratch.search(request(fixture, sources, unrestricted,
                                            equalTargets, targetRanks, 1, 64)));
  requirePath(__func__, tied, 0, 5, 2, preferredTargetPath);

  const std::array<PnrIndex, 1> branchSource{{2}};
  const std::array<PnrIndex, 1> requiredGroup{{8}};
  const std::array<PnrIndex, 2> branchRanks{{0, 1}};
  const std::array<PnrIndex, 1> groupEightPath{{4}};
  const auto groupFiltered = take(
      __func__, scratch.search(request(fixture, branchSource, requiredGroup,
                                       equalTargets, branchRanks, 1, 64)));
  requirePath(__func__, groupFiltered, 2, 5, 1, groupEightPath);
  auto excluded =
      request(fixture, sources, unrestricted, targetFour, rankZero, 1, 64);
  excluded.excludedAttachmentEndpoints = branchSource;
  const std::array<PnrIndex, 2> nonReentryPath{{0, 2}};
  requirePath(__func__, take(__func__, scratch.search(excluded)), 0, 4, 11,
              nonReentryPath);
  if (scratch.retainedStorageBytes() != retained)
    fail(__func__, "warm route search changed retained scratch storage");
}

void widthFilteringAndWorkLimit() {
  Fixture fixture;
  EndpointRouteSearchScratch scratch;
  requireSuccess(__func__, scratch.prepare(fixture.graph()));
  const std::array<PnrIndex, 1> sources{{0}};
  const std::array<PnrIndex, 1> sourceGroups{{Fixture::noReplicationGroup}};
  const std::array<PnrIndex, 1> targets{{4}};
  const std::array<PnrIndex, 1> targetRanks{{0}};

  const std::array<PnrIndex, 3> widePath{{1, 4, 6}};
  const auto wide =
      take(__func__, scratch.search(request(fixture, sources, sourceGroups,
                                            targets, targetRanks, 32, 64)));
  requirePath(__func__, wide, 0, 4, 3, widePath);
  if (scratch.endpointExpansionCount() == 0)
    fail(__func__, "successful route did not report endpoint expansions");

  expectFailure(__func__,
                scratch.search(request(fixture, sources, sourceGroups, targets,
                                       targetRanks, 128, 64)),
                EndpointRouteSearchFailureKind::Unreachable);
  const std::uint64_t beforeLimitedSearch = scratch.endpointExpansionCount();
  expectFailure(__func__,
                scratch.search(request(fixture, sources, sourceGroups, targets,
                                       targetRanks, 1, 1)),
                EndpointRouteSearchFailureKind::WorkLimit);
  if (scratch.endpointExpansionCount() != beforeLimitedSearch + 1)
    fail(__func__, "work-limited route did not report consumed expansion");
}

void requiredTraversalProductState() {
  Fixture fixture;
  EndpointRouteSearchScratch scratch;
  requireSuccess(__func__, scratch.prepare(fixture.graph()));
  const std::array<PnrIndex, 1> sources{{0}};
  const std::array<PnrIndex, 1> sourceGroups{{Fixture::noReplicationGroup}};
  const std::array<PnrIndex, 1> targets{{4}};
  const std::array<PnrIndex, 1> targetRanks{{0}};
  const std::array<std::uint64_t, 1> required{{std::uint64_t{1} << 4}};
  const std::array<PnrIndex, 3> expected{{1, 4, 6}};

  auto constrained =
      request(fixture, sources, sourceGroups, targets, targetRanks, 1, 64);
  const std::array<std::uint8_t, 1> targetRequiresTraversal{{1}};
  constrained.targetRequiresTraversal = targetRequiresTraversal;
  constrained.requiredTraversalBits = required;
  const auto result = take(__func__, scratch.search(constrained));
  requirePath(__func__, result, 0, 4, 3, expected);

  const std::array<std::uint64_t, 1> excludesRequired{{
      ((std::uint64_t{1} << fixture.arcs.size()) - 1) &
          ~(std::uint64_t{1} << 4),
  }};
  constrained.eligibleTraversalBits = excludesRequired;
  expectFailure(__func__, scratch.search(constrained),
                EndpointRouteSearchFailureKind::Unreachable);

  const std::array<PnrIndex, 2> mixedTargets{{3, 4}};
  const std::array<PnrIndex, 2> mixedRanks{{0, 1}};
  const std::array<std::uint8_t, 2> mixedRequirements{{1, 0}};
  auto mixed =
      request(fixture, sources, sourceGroups, mixedTargets, mixedRanks, 1, 64);
  mixed.targetRequiresTraversal = mixedRequirements;
  mixed.requiredTraversalBits = required;
  const std::array<PnrIndex, 3> unrestrictedTargetPath{{1, 3, 5}};
  requirePath(__func__, take(__func__, scratch.search(mixed)), 0, 4, 3,
              unrestrictedTargetPath);
}

void checkedCostAndAdmissibility() {
  Fixture fixture;
  EndpointRouteSearchScratch scratch;
  requireSuccess(__func__, scratch.prepare(fixture.graph()));
  const std::array<PnrIndex, 1> sources{{0}};
  const std::array<PnrIndex, 1> sourceGroups{{Fixture::noReplicationGroup}};
  const std::array<PnrIndex, 1> targets{{4}};
  const std::array<PnrIndex, 1> targetRanks{{0}};

  fixture.currentCosts[1] = 0;
  expectFailure(__func__,
                scratch.search(request(fixture, sources, sourceGroups, targets,
                                       targetRanks, 1, 64)),
                EndpointRouteSearchFailureKind::Invalid);

  // A path whose accumulated cost is not representable is dropped, so the
  // search selects the finite alternative instead of failing.
  fixture.currentCosts = fixture.lowerCosts;
  fixture.lowerCosts[5] = maxFiniteRouteCost;
  fixture.currentCosts[5] = maxFiniteRouteCost;
  const std::array<PnrIndex, 3> representable{{1, 4, 6}};
  const auto rerouted =
      take(__func__, scratch.search(request(fixture, sources, sourceGroups,
                                            targets, targetRanks, 1, 64)));
  requirePath(__func__, rerouted, 0, 4, 3, representable);
}

/// A search that reaches no target after dropping a path by cost range proved
/// only that no representable path exists, never that the target is
/// unreachable, whether the forward search, the reverse heuristic, a cached
/// heuristic row, or a row composed from cached singletons dropped it.
void costRangePruningIsNotUnreachable() {
  const std::array<PnrIndex, 1> sources{{0}};
  const std::array<PnrIndex, 1> sourceGroups{{Fixture::noReplicationGroup}};
  const std::array<PnrIndex, 1> targets{{4}};
  const std::array<PnrIndex, 1> targetRanks{{0}};
  constexpr auto exhausted = EndpointRouteSearchFailureKind::CostRangeExhausted;

  // Admissible lower bounds keep the heuristic finite; only the current
  // prices of the last arcs push every path past the finite range.
  {
    Fixture fixture;
    EndpointRouteSearchScratch scratch;
    requireSuccess(__func__, scratch.prepare(fixture.graph()));
    for (PnrIndex arc : {2, 5, 6})
      fixture.currentCosts[arc] = maxFiniteRouteCost;
    expectFailure(__func__,
                  scratch.search(request(fixture, sources, sourceGroups,
                                         targets, targetRanks, 1, 64)),
                  exhausted);
  }

  // Lower bounds at the largest finite value make the reverse heuristic drop
  // the source, so the forward search never expands. The cached row and a
  // row composed from cached singletons keep that evidence.
  Fixture fixture;
  fixture.lowerCosts.fill(maxFiniteRouteCost);
  fixture.currentCosts.fill(maxFiniteRouteCost);
  EndpointRouteSearchScratch scratch;
  EndpointRouteInputRevisionOwner lowerBoundRevisionOwner;
  EndpointRouteInputRevisionOwner currentRevisionOwner;
  requireSuccess(__func__, scratch.prepare(fixture.graph()));
  const auto cached =
      request(fixture, sources, sourceGroups, targets, targetRanks, 1, 64,
              &lowerBoundRevisionOwner, &currentRevisionOwner);
  expectFailure(__func__, scratch.search(cached), exhausted);
  expectFailure(__func__, scratch.search(cached), exhausted);
  if (scratch.heuristicCacheHitCount() != 1)
    fail(__func__, "cost-range evidence was not checked on a cached row");
  const std::array<PnrIndex, 2> bothTargets{{3, 4}};
  const std::array<PnrIndex, 2> bothRanks{{0, 1}};
  expectFailure(__func__,
                scratch.search(request(
                    fixture, sources, sourceGroups, bothTargets, bothRanks, 1,
                    64, &lowerBoundRevisionOwner, &currentRevisionOwner)),
                exhausted);
  if (scratch.heuristicComposeCount() != 1)
    fail(__func__, "cost-range evidence was not checked on a composed row");

  // The chain uses two finite arcs but their sum overflows. Seeding both
  // targets at once would hide that prune because the first target costs
  // zero. The isolated source makes the lost evidence observable.
  const std::array<EndpointRoutingArc, 2> chainArcs{
      {{2, 0, 64, 8}, {1, 1, 64, 8}}};
  const std::array<PnrIndex, 2> chainSources{0, 2};
  const std::array<PnrIndex, 5> offsets{0, 1, 1, 2, 2};
  const std::array<PnrIndex, 5> reverseOffsets{0, 0, 1, 2, 2};
  const std::array<PnrIndex, 2> reverseArcs{1, 0};
  const std::array<PnrIndex, 2> groups{Fixture::noReplicationGroup,
                                       Fixture::noReplicationGroup};
  const EndpointRoutingGraphView chain{
      4, chainArcs, chainSources, offsets, reverseOffsets, reverseArcs, groups};
  const std::array<PnrIndex, 1> isolated{3};
  const std::array<PnrIndex, 2> chainTargets{1, 2};
  const std::array<RouteCost, 2> chainCosts{maxFiniteRouteCost, 1};
  auto chainRequest =
      request(fixture, isolated, sourceGroups, chainTargets, bothRanks, 1, 64,
              &lowerBoundRevisionOwner, &currentRevisionOwner);
  chainRequest.lowerBoundArcCosts = chainCosts;
  chainRequest.currentArcCosts = chainCosts;
  const auto singleton = [&] {
    auto query = chainRequest;
    query.targetEndpoints = query.targetEndpoints.take_front();
    query.targetPreferenceRanks = query.targetPreferenceRanks.take_front();
    return query;
  }();
  constexpr std::uint32_t firstFillerWidth = 65;
  constexpr std::uint32_t fillerWidthLimit = 8192;
  constexpr std::uint64_t expectedExpansions = 4;
  for (bool hasBudget : {false, true}) {
    for (bool fillCache : {false, true}) {
      EndpointRouteSearchScratch cache;
      std::uint64_t credit = fillerWidthLimit + 2 * expectedExpansions;
      SpatialPnrWorkLedgerView ledger;
      if (hasBudget)
        ledger = ledger.withEndpointExpansionBudget(credit);
      requireSuccess(__func__, cache.prepare(chain, ledger));
      if (fillCache) {
        // Evict one row so the cached overflow singleton is now the oldest.
        // Inserting the missing singleton can displace that evidence if
        // composition waits to read its cached rows until after all builds.
        auto filler = singleton;
        filler.requiredPayloadWidthBits = firstFillerWidth;
        constexpr auto unreachable =
            EndpointRouteSearchFailureKind::Unreachable;
        expectFailure(__func__, cache.search(filler), unreachable);
        expectFailure(__func__, cache.search(singleton), exhausted);
        for (++filler.requiredPayloadWidthBits;
             filler.requiredPayloadWidthBits < fillerWidthLimit &&
             cache.heuristicCacheEvictionCount() == 0;
             ++filler.requiredPayloadWidthBits)
          expectFailure(__func__, cache.search(filler), unreachable);
        if (cache.heuristicCacheEvictionCount() != 1)
          fail(__func__, "singleton searches did not fill the cache");
      }

      const auto evictions = cache.heuristicCacheEvictionCount();
      const auto builds = cache.heuristicBuildCount();
      const auto initialCredit = credit;
      expectFailure(fillCache ? "cost-range composition with cache eviction"
                              : __func__,
                    cache.search(chainRequest), exhausted);
      if (cache.heuristicBuildCount() - builds != (fillCache ? 1 : 2) ||
          cache.heuristicComposeCount() != 1 ||
          (cache.heuristicCacheEvictionCount() > evictions) != fillCache)
        fail(__func__, "composition did not exercise the requested cache");
      const auto expectedCharge = hasBudget ? expectedExpansions : 0;
      if (cache.endpointExpansionCount() != 0 ||
          initialCredit - credit != expectedCharge)
        fail(__func__, "cache pressure changed the route-expansion charge");
      expectFailure(__func__, cache.search(chainRequest), exhausted);
      if (cache.heuristicCacheHitCount() != 1 ||
          initialCredit - credit != 2 * expectedCharge)
        fail(__func__, "cached composition changed the route-expansion charge");
    }
  }
}

void timingAwareArrivalAndBoundary() {
  Fixture fixture;
  fixture.lowerCosts.fill(1);
  fixture.currentCosts.fill(1);
  EndpointRouteSearchScratch scratch;
  EndpointRouteInputRevisionOwner lowerBoundRevisionOwner;
  EndpointRouteInputRevisionOwner currentRevisionOwner;
  EndpointRouteInputRevisionOwner timingRevisionOwner;
  requireSuccess(__func__, scratch.prepare(fixture.graph()));
  const std::array<PnrIndex, 1> sources{{0}};
  const std::array<PnrIndex, 1> sourceGroups{{Fixture::noReplicationGroup}};
  const std::array<PnrIndex, 1> targets{{4}};
  const std::array<PnrIndex, 1> targetRanks{{0}};
  const std::array<std::uint64_t, 7> delays{{8, 5, 8, 5, 1, 5, 1}};
  std::array<std::uint8_t, 7> boundaries{};
  const std::array<std::uint64_t, 1> sourceArrivals{{0}};
  const std::array<std::uint64_t, 1> targetDelays{{0}};
  auto combinational =
      request(fixture, sources, sourceGroups, targets, targetRanks, 1, 128,
              &lowerBoundRevisionOwner, &currentRevisionOwner);
  combinational.physicalTimingEnabled = true;
  combinational.physicalTimingRevision = timingRevisionOwner.revision();
  combinational.arcTimingDelayQuanta = delays;
  combinational.arcTimingRegisteredDestination = boundaries;
  combinational.sourceTimingArrivalQuanta = sourceArrivals;
  combinational.targetTimingDelayQuanta = targetDelays;
  combinational.requiredTimingQuanta = 8;
  combinational.timingCriticality = 2;
  const std::array<PnrIndex, 3> timingPreferredPath{{1, 4, 6}};
  const auto combinationalResult =
      take(__func__, scratch.search(combinational));
  if (combinationalResult.forwardArcs !=
      llvm::ArrayRef<PnrIndex>(timingPreferredPath))
    fail(__func__, "candidate path arrival did not affect route selection");
  const auto repeatedCombinationalResult =
      take(__func__, scratch.search(combinational));
  if (repeatedCombinationalResult.forwardArcs !=
      combinationalResult.forwardArcs)
    fail(__func__, "stable timing projection changed its canonical path");

  const std::array<std::uint64_t, 7> recharacterizedDelays{
      {1, 5, 1, 5, 8, 5, 8}};
  requireSuccess(__func__, timingRevisionOwner.advance());
  auto recharacterized = combinational;
  recharacterized.physicalTimingRevision = timingRevisionOwner.revision();
  recharacterized.arcTimingDelayQuanta = recharacterizedDelays;
  const std::array<PnrIndex, 2> recharacterizedPath{{0, 2}};
  const auto recharacterizedResult =
      take(__func__, scratch.search(recharacterized));
  if (recharacterizedResult.forwardArcs !=
      llvm::ArrayRef<PnrIndex>(recharacterizedPath))
    fail(__func__,
         "recharacterized provider delays did not replay a changed route");

  const std::array<std::uint64_t, 1> lateRegisteredSourceArrival{{8}};
  requireSuccess(__func__, timingRevisionOwner.advance());
  auto lateCombinational = combinational;
  lateCombinational.physicalTimingRevision = timingRevisionOwner.revision();
  lateCombinational.sourceTimingArrivalQuanta = lateRegisteredSourceArrival;
  const auto lateCombinationalResult =
      take(__func__, scratch.search(lateCombinational));
  requireSuccess(__func__, timingRevisionOwner.advance());
  boundaries[1] = 1;
  auto registered = lateCombinational;
  registered.physicalTimingRevision = timingRevisionOwner.revision();
  registered.arcTimingRegisteredDestination = boundaries;
  const auto registeredResult = take(__func__, scratch.search(registered));
  if (registeredResult.forwardArcs !=
          llvm::ArrayRef<PnrIndex>(timingPreferredPath) ||
      registeredResult.cost >= lateCombinationalResult.cost)
    fail(__func__, "registered boundary did not reduce candidate path slack");

  const std::array<PnrIndex, 1> overlappingTarget{{0}};
  const std::array<std::uint64_t, 1> lateSourceArrival{{10}};
  const std::array<std::uint64_t, 1> localTargetDelay{{2}};
  auto terminal =
      request(fixture, sources, sourceGroups, overlappingTarget, targetRanks, 1,
              128, &lowerBoundRevisionOwner, &currentRevisionOwner);
  terminal.physicalTimingEnabled = true;
  terminal.physicalTimingRevision = timingRevisionOwner.revision();
  terminal.arcTimingDelayQuanta = delays;
  terminal.arcTimingRegisteredDestination = boundaries;
  terminal.sourceTimingArrivalQuanta = lateSourceArrival;
  terminal.targetTimingDelayQuanta = localTargetDelay;
  terminal.requiredTimingQuanta = 8;
  terminal.timingCriticality = 0;
  const auto terminalResult = take(__func__, scratch.search(terminal));
  const RouteCost expectedTerminalCost =
      (RouteCost{4} * routeCostScale + 7) / 8;
  if (!terminalResult.forwardArcs.empty() ||
      terminalResult.cost != expectedTerminalCost)
    fail(__func__,
         "source arrival and sink-local traversal slack were not counted "
         "exactly once");
  if (scratch.heuristicBuildCount() != 5 ||
      scratch.heuristicCacheHitCount() != 1)
    fail(__func__,
         "timing-aware search did not reuse its admissible route heuristic");

  const std::array<PnrIndex, 2> multiSources{{0, 5}};
  const std::array<PnrIndex, 2> multiSourceGroups{
      {Fixture::noReplicationGroup, Fixture::noReplicationGroup}};
  const std::array<std::uint64_t, 2> multiSourceArrivals{
      {std::numeric_limits<std::uint64_t>::max(), 0}};
  auto finiteAlternative = combinational;
  finiteAlternative.sourceEndpoints = multiSources;
  finiteAlternative.sourceReplicationGroups = multiSourceGroups;
  finiteAlternative.sourceTimingArrivalQuanta = multiSourceArrivals;
  const auto alternative = take(__func__, scratch.search(finiteAlternative));
  if (alternative.source != 5 || alternative.target != 4)
    fail(__func__, "unrepresentable source slack hid a finite route");
  finiteAlternative.sourceEndpoints =
      llvm::ArrayRef(multiSources).take_front(1);
  finiteAlternative.sourceReplicationGroups =
      llvm::ArrayRef(multiSourceGroups).take_front(1);
  finiteAlternative.sourceTimingArrivalQuanta =
      llvm::ArrayRef(multiSourceArrivals).take_front(1);
  // The only source's slack cost leaves the finite range, which drops a path
  // the prices exclude rather than proving the target unreachable.
  expectFailure(__func__, scratch.search(finiteAlternative),
                EndpointRouteSearchFailureKind::CostRangeExhausted);
}

void failureKindSpellings() {
  const std::array<std::pair<EndpointRouteSearchFailureKind, llvm::StringRef>,
                   5>
      expected{{
          {EndpointRouteSearchFailureKind::Invalid, "invalid"},
          {EndpointRouteSearchFailureKind::ArithmeticOverflow,
           "arithmetic_overflow"},
          {EndpointRouteSearchFailureKind::Unreachable, "unreachable"},
          {EndpointRouteSearchFailureKind::WorkLimit, "work_limit"},
          {EndpointRouteSearchFailureKind::CostRangeExhausted,
           "cost_range_exhausted"},
      }};
  for (auto [kind, spelling] : expected)
    if (stringifyEndpointRouteSearchFailureKind(kind) != spelling)
      fail(__func__, "failure kind spelling is not canonical");
}

void exactHeuristicCacheInvalidation() {
  Fixture fixture;
  EndpointRouteSearchScratch scratch;
  EndpointRouteInputRevisionOwner lowerBoundRevisionOwner;
  EndpointRouteInputRevisionOwner currentRevisionOwner;
  requireSuccess(__func__, scratch.prepare(fixture.graph()));
  const std::array<PnrIndex, 1> sources{{0}};
  const std::array<PnrIndex, 1> sourceGroups{{Fixture::noReplicationGroup}};
  const std::array<PnrIndex, 1> targets{{4}};
  const std::array<PnrIndex, 1> targetRanks{{0}};
  const std::array<PnrIndex, 3> initialPath{{1, 3, 5}};

  auto cachedRequest =
      request(fixture, sources, sourceGroups, targets, targetRanks, 1, 64,
              &lowerBoundRevisionOwner, &currentRevisionOwner);
  requirePath(__func__, take(__func__, scratch.search(cachedRequest)), 0, 4, 3,
              initialPath);
  if (scratch.heuristicBuildCount() != 1 ||
      scratch.heuristicCacheHitCount() != 0)
    fail(__func__, "cold exact heuristic query did not build once");
  const std::size_t warmStorage = scratch.retainedStorageBytes();
  requirePath(__func__, take(__func__, scratch.search(cachedRequest)), 0, 4, 3,
              initialPath);
  if (scratch.heuristicBuildCount() != 1 ||
      scratch.heuristicCacheHitCount() != 1 ||
      scratch.retainedStorageBytes() != warmStorage)
    fail(__func__, "warm exact heuristic query did not reuse stable storage");

  std::array<RouteCost, 7> reboundLowerCosts = fixture.lowerCosts;
  std::array<RouteCost, 7> reboundCurrentCosts = fixture.currentCosts;
  reboundLowerCosts[3] = 20;
  reboundCurrentCosts[3] = 20;
  requireSuccess(__func__, lowerBoundRevisionOwner.advance());
  requireSuccess(__func__, currentRevisionOwner.advance());
  auto reboundRequest = cachedRequest;
  reboundRequest.lowerBoundArcCostRevision = lowerBoundRevisionOwner.revision();
  reboundRequest.currentArcCostRevision = currentRevisionOwner.revision();
  reboundRequest.lowerBoundArcCosts = reboundLowerCosts;
  reboundRequest.currentArcCosts = reboundCurrentCosts;
  const std::array<PnrIndex, 3> revisedPath{{1, 4, 6}};
  requirePath(__func__, take(__func__, scratch.search(reboundRequest)), 0, 4, 3,
              revisedPath);
  if (scratch.heuristicBuildCount() != 2 ||
      scratch.heuristicCacheHitCount() != 1)
    fail(__func__, "a distinct cost view reused an unrelated heuristic");

  requireSuccess(__func__, lowerBoundRevisionOwner.advance());
  requireSuccess(__func__, currentRevisionOwner.advance());
  fixture.lowerCosts[3] = 20;
  fixture.currentCosts[3] = 20;
  auto revisedRequest =
      request(fixture, sources, sourceGroups, targets, targetRanks, 1, 64,
              &lowerBoundRevisionOwner, &currentRevisionOwner);
  requirePath(__func__, take(__func__, scratch.search(revisedRequest)), 0, 4, 3,
              revisedPath);
  if (scratch.heuristicBuildCount() != 3 ||
      scratch.heuristicCacheHitCount() != 1)
    fail(__func__, "cost revision reused a stale exact heuristic");
}

void exactHeuristicCachePreservesWideCosts() {
  constexpr RouteCost unit = RouteCost{1} << 40;
  Fixture fixture;
  fixture.lowerCosts = {unit, unit, 100 * unit, unit, unit, unit, unit};
  fixture.currentCosts = fixture.lowerCosts;
  EndpointRouteSearchScratch scratch;
  EndpointRouteInputRevisionOwner lowerBoundRevisionOwner;
  EndpointRouteInputRevisionOwner currentRevisionOwner;
  requireSuccess(__func__, scratch.prepare(fixture.graph()));
  const std::array<PnrIndex, 1> sources{{0}};
  const std::array<PnrIndex, 1> sourceGroups{{Fixture::noReplicationGroup}};
  const std::array<PnrIndex, 1> targets{{4}};
  const std::array<PnrIndex, 1> targetRanks{{0}};
  const std::array<PnrIndex, 3> expected{{1, 3, 5}};
  auto cachedRequest =
      request(fixture, sources, sourceGroups, targets, targetRanks, 1, 64,
              &lowerBoundRevisionOwner, &currentRevisionOwner);

  const std::uint64_t coldBegin = scratch.endpointExpansionCount();
  requirePath(__func__, take(__func__, scratch.search(cachedRequest)), 0, 4,
              3 * unit, expected);
  const std::uint64_t coldExpansions =
      scratch.endpointExpansionCount() - coldBegin;
  const std::uint64_t warmBegin = scratch.endpointExpansionCount();
  requirePath(__func__, take(__func__, scratch.search(cachedRequest)), 0, 4,
              3 * unit, expected);
  const std::uint64_t warmExpansions =
      scratch.endpointExpansionCount() - warmBegin;
  if (coldExpansions != warmExpansions || scratch.heuristicBuildCount() != 1 ||
      scratch.heuristicCacheHitCount() != 1)
    fail(__func__, "wide-cost cache hit changed deterministic route work");
}

void validatedInputRevisionInvalidation() {
  Fixture fixture;
  EndpointRouteSearchScratch scratch;
  EndpointRouteInputRevisionOwner lowerBoundRevisionOwner;
  EndpointRouteInputRevisionOwner currentRevisionOwner;
  EndpointRouteInputRevisionOwner timingRevisionOwner;
  requireSuccess(__func__, scratch.prepare(fixture.graph()));
  const std::array<PnrIndex, 1> sources{{0}};
  const std::array<PnrIndex, 1> sourceGroups{{Fixture::noReplicationGroup}};
  const std::array<PnrIndex, 1> targets{{4}};
  const std::array<PnrIndex, 1> targetRanks{{0}};

  auto versioned =
      request(fixture, sources, sourceGroups, targets, targetRanks, 1, 128,
              &lowerBoundRevisionOwner, &currentRevisionOwner);
  (void)take(__func__, scratch.search(versioned));
  (void)take(__func__, scratch.search(versioned));
  if (scratch.arcCostValidationScanCount() != 1)
    fail(__func__, "stable cost revisions repeated full validation");

  EndpointRouteInputRevisionOwner movedCurrentRevisionOwner(
      std::move(currentRevisionOwner));
  (void)take(__func__, scratch.search(versioned));
  if (scratch.arcCostValidationScanCount() != 1)
    fail(__func__, "owner move invalidated its stable revision state");

  requireSuccess(__func__, movedCurrentRevisionOwner.advance());
  fixture.currentCosts[0] = routeCostInfinity;
  versioned.currentArcCostRevision = movedCurrentRevisionOwner.revision();
  expectFailure(__func__, scratch.search(versioned),
                EndpointRouteSearchFailureKind::Invalid);
  if (scratch.arcCostValidationScanCount() != 2)
    fail(__func__, "a current-cost revision reused prior validation");

  requireSuccess(__func__, movedCurrentRevisionOwner.advance());
  fixture.currentCosts[0] = fixture.lowerCosts[0];
  versioned.currentArcCostRevision = movedCurrentRevisionOwner.revision();
  (void)take(__func__, scratch.search(versioned));
  auto staleCurrent = versioned;
  requireSuccess(__func__, movedCurrentRevisionOwner.advance());
  fixture.currentCosts[0] = routeCostInfinity;
  expectFailure(__func__, scratch.search(staleCurrent),
                EndpointRouteSearchFailureKind::Invalid);
  if (scratch.arcCostValidationScanCount() != 4)
    fail(__func__, "a stale current-cost token reused prior validation");

  requireSuccess(__func__, movedCurrentRevisionOwner.advance());
  fixture.currentCosts[0] = fixture.lowerCosts[0];
  versioned.currentArcCostRevision = movedCurrentRevisionOwner.revision();
  (void)take(__func__, scratch.search(versioned));
  requireSuccess(__func__, lowerBoundRevisionOwner.advance());
  fixture.lowerCosts[0] = fixture.currentCosts[0] + 1;
  versioned.lowerBoundArcCostRevision = lowerBoundRevisionOwner.revision();
  expectFailure(__func__, scratch.search(versioned),
                EndpointRouteSearchFailureKind::Invalid);
  if (scratch.arcCostValidationScanCount() != 6)
    fail(__func__, "a lower-bound revision reused prior validation");

  requireSuccess(__func__, lowerBoundRevisionOwner.advance());
  fixture.lowerCosts[0] = fixture.currentCosts[0];
  versioned.lowerBoundArcCostRevision = lowerBoundRevisionOwner.revision();
  const std::array<std::uint64_t, 7> validDelays{{1, 1, 1, 1, 1, 1, 1}};
  std::array<std::uint64_t, 7> delays = validDelays;
  std::array<std::uint8_t, 7> boundaries{};
  const std::array<std::uint64_t, 1> sourceArrivals{{0}};
  const std::array<std::uint64_t, 1> targetDelays{{0}};
  versioned.physicalTimingEnabled = true;
  versioned.physicalTimingRevision = timingRevisionOwner.revision();
  versioned.arcTimingDelayQuanta = delays;
  versioned.arcTimingRegisteredDestination = boundaries;
  versioned.sourceTimingArrivalQuanta = sourceArrivals;
  versioned.targetTimingDelayQuanta = targetDelays;
  versioned.requiredTimingQuanta = 8;
  (void)take(__func__, scratch.search(versioned));
  (void)take(__func__, scratch.search(versioned));
  if (scratch.physicalTimingValidationScanCount() != 1)
    fail(__func__, "stable timing revision repeated full validation");

  auto staleTiming = versioned;
  requireSuccess(__func__, timingRevisionOwner.advance());
  delays[0] = 0;
  expectFailure(__func__, scratch.search(staleTiming),
                EndpointRouteSearchFailureKind::Invalid);
  requireSuccess(__func__, timingRevisionOwner.advance());
  delays = validDelays;
  boundaries[0] = 2;
  versioned.physicalTimingRevision = timingRevisionOwner.revision();
  expectFailure(__func__, scratch.search(versioned),
                EndpointRouteSearchFailureKind::Invalid);
  if (scratch.physicalTimingValidationScanCount() != 3)
    fail(__func__, "timing input changes reused prior validation");

  requireSuccess(__func__, timingRevisionOwner.advance());
  boundaries[0] = 0;
  versioned.physicalTimingRevision = timingRevisionOwner.revision();
  (void)take(__func__, scratch.search(versioned));

  auto unversionedTiming = versioned;
  unversionedTiming.physicalTimingRevision.reset();
  auto unversionedDelays = delays;
  auto unversionedBoundaries = boundaries;
  unversionedTiming.arcTimingDelayQuanta = unversionedDelays;
  unversionedTiming.arcTimingRegisteredDestination = unversionedBoundaries;
  const std::uint64_t coldTimingValidationBegin =
      scratch.physicalTimingValidationScanCount();
  const std::uint64_t uncachedTimingHeuristicBegin =
      scratch.heuristicBuildCount();
  (void)take(__func__, scratch.search(unversionedTiming));
  (void)take(__func__, scratch.search(unversionedTiming));
  if (scratch.physicalTimingValidationScanCount() !=
      coldTimingValidationBegin + 2)
    fail(__func__, "unversioned timing did not retain cold validation");
  if (scratch.heuristicBuildCount() != uncachedTimingHeuristicBegin + 2)
    fail(__func__, "unversioned timing reused a route heuristic");
  unversionedDelays[0] = 0;
  expectFailure(__func__, scratch.search(unversionedTiming),
                EndpointRouteSearchFailureKind::Invalid);

  auto unversioned =
      request(fixture, sources, sourceGroups, targets, targetRanks, 1, 128);
  auto unversionedLowerCosts = fixture.lowerCosts;
  auto unversionedCurrentCosts = fixture.currentCosts;
  unversioned.lowerBoundArcCosts = unversionedLowerCosts;
  unversioned.currentArcCosts = unversionedCurrentCosts;
  const std::uint64_t coldValidationBegin =
      scratch.arcCostValidationScanCount();
  (void)take(__func__, scratch.search(unversioned));
  (void)take(__func__, scratch.search(unversioned));
  if (scratch.arcCostValidationScanCount() != coldValidationBegin + 2)
    fail(__func__, "unversioned costs did not retain cold validation");
  unversionedCurrentCosts[0] = routeCostInfinity;
  expectFailure(__func__, scratch.search(unversioned),
                EndpointRouteSearchFailureKind::Invalid);

  auto orphanedRevision =
      request(fixture, sources, sourceGroups, targets, targetRanks, 1, 128);
  orphanedRevision.currentArcCostRevision =
      movedCurrentRevisionOwner.revision();
  {
    EndpointRouteInputRevisionOwner temporaryOwner;
    orphanedRevision.lowerBoundArcCostRevision = temporaryOwner.revision();
  }
  const std::uint64_t orphanedValidationBegin =
      scratch.arcCostValidationScanCount();
  const std::uint64_t orphanedHeuristicBuildBegin =
      scratch.heuristicBuildCount();
  const std::uint64_t orphanedHeuristicHitBegin =
      scratch.heuristicCacheHitCount();
  (void)take(__func__, scratch.search(orphanedRevision));
  (void)take(__func__, scratch.search(orphanedRevision));
  if (scratch.arcCostValidationScanCount() != orphanedValidationBegin + 2)
    fail(__func__, "an ownerless revision did not retain cold validation");
  if (scratch.heuristicBuildCount() != orphanedHeuristicBuildBegin + 2 ||
      scratch.heuristicCacheHitCount() != orphanedHeuristicHitBegin)
    fail(__func__, "an ownerless revision reused a retained heuristic");
}

void certifiedInputRevisionSkipsValidation() {
  Fixture fixture;
  EndpointRouteSearchScratch scratch;
  EndpointRouteInputRevisionOwner lowerBoundRevisionOwner;
  EndpointRouteInputRevisionOwner currentRevisionOwner;
  requireSuccess(__func__, scratch.prepare(fixture.graph()));
  const std::array<PnrIndex, 1> sources{{0}};
  const std::array<PnrIndex, 1> sourceGroups{{Fixture::noReplicationGroup}};
  const std::array<PnrIndex, 1> targets{{4}};
  const std::array<PnrIndex, 1> targetRanks{{0}};

  requireSuccess(__func__, lowerBoundRevisionOwner.certify());
  requireSuccess(__func__, currentRevisionOwner.certify());
  auto certified =
      request(fixture, sources, sourceGroups, targets, targetRanks, 1, 128,
              &lowerBoundRevisionOwner, &currentRevisionOwner);
  (void)take(__func__, scratch.search(certified));
  if (scratch.arcCostValidationScanCount() != 0)
    fail(__func__, "certified cost revisions were scanned by the search");

  // An advance withdraws the certification: the scan resumes and rejects the
  // input the owner has not certified since.
  requireSuccess(__func__, currentRevisionOwner.advance());
  fixture.currentCosts[0] = routeCostInfinity;
  certified.currentArcCostRevision = currentRevisionOwner.revision();
  expectFailure(__func__, scratch.search(certified),
                EndpointRouteSearchFailureKind::Invalid);
  if (scratch.arcCostValidationScanCount() != 1)
    fail(__func__, "an advanced revision kept its certification");

  fixture.currentCosts[0] = fixture.lowerCosts[0];
  requireSuccess(__func__, currentRevisionOwner.certify());
  (void)take(__func__, scratch.search(certified));
  if (scratch.arcCostValidationScanCount() != 1)
    fail(__func__, "a re-certified revision was scanned again");
}

void capacityLabelsRetainTheFeasibleReconvergingPrefix() {
  const std::array<EndpointRoutingArc, 5> arcs{{
      {1, 0, 64, 0},
      {2, 1, 64, 0},
      {3, 2, 64, 0},
      {3, 3, 64, 0},
      {4, 4, 64, 0},
  }};
  const std::array<PnrIndex, 5> arcSources{0, 0, 1, 2, 3};
  const std::array<PnrIndex, 6> offsets{0, 2, 3, 4, 5, 5};
  const std::array<PnrIndex, 6> reverseOffsets{0, 0, 1, 2, 4, 5};
  const std::array<PnrIndex, 5> reverseArcs{0, 1, 2, 3, 4};
  std::array<PnrIndex, 5> groups;
  groups.fill(getInvalidPnrIndex());
  const EndpointRoutingGraphView graph{
      5, arcs, arcSources, offsets, reverseOffsets, reverseArcs, groups};
  EndpointRouteSearchScratch scratch;
  requireSuccess(__func__, scratch.prepare(graph));
  std::array<FrozenSpatialTraversal, 5> traversals{};
  traversals[0].routeClaimCount = 1;
  traversals[1].routeClaimOffset = 1;
  traversals[1].routeClaimCount = 1;
  traversals[4].routeClaimOffset = 2;
  traversals[4].routeClaimCount = 1;
  std::array<PnrIndex, 3> traversalClaims{0, 1, 1};
  std::array<FrozenSpatialRouteClaim, 2> claims{};
  claims[0].amount = 1;
  claims[1].amount = 1;
  claims[0].requesterGroup.ordinal = 2;
  claims[1].requesterGroup.ordinal = 1;
  std::array<FrozenSpatialCapacityDimension, 2> dimensions{{{1, 0}, {1, 0}}};
  std::array<std::uint64_t, 2> usage{0, 0};
  std::array<std::uint64_t, 1> selected{0};
  const std::array<PnrIndex, 2> ranks{1, 0};
  const std::array<PnrIndex, 2> sources{0, 3};
  const std::array<PnrIndex, 1> target{4}, preference{0};
  const std::array<std::uint64_t, 2> arrivals{0, 0};
  const std::array<std::uint64_t, 1> terminal{0};
  const std::array<std::uint64_t, 5> delay{1, 1, 1, 1, 1};
  const std::array<std::uint8_t, 5> registered{};
  std::array<RouteCost, 5> cost{1, 2, 1, 1, 1};
  const std::array<RouteCost, 5> priced{1, 100, 1, 100, 1};
  EndpointRouteSearchRequest query;
  query.sourceEndpoints = llvm::ArrayRef(sources).take_front();
  query.sourceReplicationGroups = llvm::ArrayRef(groups).take_front();
  query.targetEndpoints = target;
  query.targetPreferenceRanks = preference;
  query.endpointExpansionLimit = 6;
  query.lowerBoundArcCosts = cost;
  query.currentArcCosts = priced;
  query.physicalTimingEnabled = true;
  query.sourceTimingArrivalQuanta = llvm::ArrayRef(arrivals).take_front();
  query.targetTimingDelayQuanta = terminal;
  query.arcTimingDelayQuanta = delay;
  query.arcTimingRegisteredDestination = registered;
  query.requiredTimingQuanta = 10;
  constexpr RouteCost arcTiming = (routeCostScale + 9) / 10;
  query.capacity = EndpointRouteCapacityView{
      traversals, traversalClaims, claims, dimensions, usage, selected, ranks};

  requirePath(__func__, take(__func__, scratch.search(query)), 0, 4,
              4 + 3 * arcTiming, {1, 3, 4});
  if (scratch.endpointExpansionCount() != 6)
    fail(__func__, "reconverging claim states did not expand independently");
  query.endpointExpansionLimit = 5;
  expectFailure(__func__, scratch.search(query),
                EndpointRouteSearchFailureKind::WorkLimit);
  query.endpointExpansionLimit = 10;

  usage[0] = 2;
  auto blocked = scratch.search(query);
  if (blocked)
    fail(__func__, "capacity admitted an additional positive increment");
  llvm::handleAllErrors(
      blocked.takeError(), [&](const EndpointRouteSearchFailure &error) {
        if (!error.rejectedCapacityExtension())
          fail(__func__, "capacity rejection lost its no-route evidence");
      });
  selected[0] = 2;
  requirePath(__func__, take(__func__, scratch.search(query)), 0, 4,
              4 + 3 * arcTiming, {1, 3, 4});

  usage[0] = 0;
  selected[0] = 0;
  dimensions[0].capacity = 2;
  cost[1] = 1;
  requirePath(__func__, take(__func__, scratch.search(query)), 0, 4,
              3 + 3 * arcTiming, {1, 3, 4});
  query.capacity->canonicalClaimRanks = {};
  requirePath(__func__, take(__func__, scratch.search(query)), 0, 4,
              3 + 3 * arcTiming, {1, 3, 4});
  traversalClaims[0] = 1;
  requirePath(__func__, take(__func__, scratch.search(query)), 0, 4,
              3 + 3 * arcTiming, {0, 2, 4});

  query.sourceEndpoints = sources;
  query.sourceReplicationGroups = llvm::ArrayRef(groups).take_front(2);
  query.sourceTimingArrivalQuanta = arrivals;
  requirePath(__func__, take(__func__, scratch.search(query)), 3, 4,
              1 + arcTiming, {4});

  const std::array<std::uint64_t, 1> emptyCut{0};
  query.eligibleTraversalBits = emptyCut;
  expectFailure(__func__, scratch.search(query),
                EndpointRouteSearchFailureKind::Unreachable);
  query.eligibleTraversalBits = {};
  cost[4] = maxFiniteRouteCost;
  expectFailure(__func__, scratch.search(query),
                EndpointRouteSearchFailureKind::CostRangeExhausted);

  // Two independent nets share a capacity dimension. Only the first net can
  // use the detour, so its cheapest path may prevent the second from routing.
  const std::array<PnrIndex, 1> reconvergence{3}, forcedSource{1};
  query.targetEndpoints = reconvergence;
  query.sourceEndpoints = llvm::ArrayRef(sources).take_front();
  query.sourceReplicationGroups = llvm::ArrayRef(groups).take_front();
  query.sourceTimingArrivalQuanta = llvm::ArrayRef(arrivals).take_front();
  dimensions[0].capacity = 1;
  claims[1].capacityDimension = 1;
  traversalClaims[0] = 0;
  traversals[2].routeClaimCount = 1;
  cost[1] = 2;
  requirePath(__func__, take(__func__, scratch.search(query)), 0, 3,
              2 + 2 * arcTiming, {0, 2});
  usage[0] = 1;
  query.sourceEndpoints = forcedSource;
  expectFailure(__func__, scratch.search(query),
                EndpointRouteSearchFailureKind::Unreachable);
  usage[0] = 0;
  requirePath(__func__, take(__func__, scratch.search(query)), 1, 3,
              1 + arcTiming, {2});
  usage[0] = 1;
  query.sourceEndpoints = llvm::ArrayRef(sources).take_front();
  requirePath(__func__, take(__func__, scratch.search(query)), 0, 3,
              3 + 2 * arcTiming, {1, 3});

  const std::array<PnrIndex, 2> readyTargets{3, 4}, readyRanks{0, 1};
  const std::array<std::uint8_t, 2> needsBufferedTraversal{1, 0};
  const std::array<std::uint64_t, 1> bufferedTraversal{std::uint64_t{1} << 4};
  const std::array<std::uint64_t, 2> terminalDelays{0, 0};
  cost[4] = 1;
  query.targetEndpoints = readyTargets;
  query.targetPreferenceRanks = readyRanks;
  query.targetTimingDelayQuanta = terminalDelays;
  query.targetRequiresTraversal = needsBufferedTraversal;
  query.requiredTraversalBits = bufferedTraversal;
  requirePath(__func__, take(__func__, scratch.search(query)), 0, 4,
              4 + 3 * arcTiming, {1, 3, 4});

  // A claim row wider than the packed mask uses the general label store.
  // Repeating an already acquired key still leaves its increment at zero.
  const std::array<PnrIndex, 12> wideRow{0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  traversals[4].routeClaimCount = 10;
  query.capacity->traversalClaimKeys = wideRow;
  requirePath(__func__, take(__func__, scratch.search(query)), 0, 4,
              4 + 3 * arcTiming, {1, 3, 4});
}

} // namespace

int main() {
  arbitraryTopologyAndCanonicalTieBreak();
  widthFilteringAndWorkLimit();
  requiredTraversalProductState();
  checkedCostAndAdmissibility();
  costRangePruningIsNotUnreachable();
  timingAwareArrivalAndBoundary();
  failureKindSpellings();
  exactHeuristicCacheInvalidation();
  exactHeuristicCachePreservesWideCosts();
  validatedInputRevisionInvalidation();
  certifiedInputRevisionSkipsValidation();
  capacityLabelsRetainTheFeasibleReconvergingPrefix();
  return 0;
}
