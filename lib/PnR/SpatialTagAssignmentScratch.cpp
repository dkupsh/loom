#include "SpatialTagAssignmentState.h"

#include "PnR/SpatialPathFinderRouter.h"
#include "PnR/SpatialPnrProblem.h"

#include "SpatialTagConstraintModel.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/MathExtras.h"

using namespace loom::pnr;

namespace {

using TagNetState = detail::SpatialTagNetState;

std::size_t
retainedTagValues(const std::vector<std::optional<llvm::APInt>> &values) {
  std::size_t bytes = values.capacity() * sizeof(std::optional<llvm::APInt>);
  for (const auto &value : values)
    if (value && !value->isSingleWord())
      bytes += value->getNumWords() * sizeof(std::uint64_t);
  return bytes;
}

std::size_t retainedBytes(const TagNetState &net) {
  return net.continuity.retainedStorageBytes() +
         net.values.capacity() * sizeof(std::optional<llvm::APInt>);
}

std::size_t
retainedBytes(const ::loom::pnr::detail::SpatialTagColoringCache &cache) {
  using ::loom::pnr::detail::SpatialTagColoringComponentCache;
  std::size_t bytes =
      cache.components.capacity() * sizeof(SpatialTagColoringComponentCache);
  for (const auto &component : cache.components) {
    bytes += component.identities.capacity() *
                 sizeof(::loom::pnr::detail::SpatialTagColoringVertexIdentity) +
             component.vertices.capacity() *
                 sizeof(::loom::pnr::detail::SpatialTagColoringVertex) +
             component.domainOffsets.capacity() * sizeof(PnrIndex) +
             component.domains.capacity() * sizeof(PnrIndex) +
             component.intervalOffsets.capacity() * sizeof(PnrIndex) +
             component.intervals.capacity() *
                 sizeof(::loom::pnr::detail::SpatialTagColoringInterval) +
             component.conflictOffsets.capacity() * sizeof(PnrIndex) +
             component.conflicts.capacity() * sizeof(PnrIndex) +
             component.values.capacity() * sizeof(std::optional<llvm::APInt>);
  }
  return bytes;
}

// Trace possible tag writers back to route sources. Where several writers
// are reachable, use the entire frozen writer inventory. Most sources have
// no writer or one writer reachable from the selected attachment. Each
// writer ordinal and the tagged root can occur only once in a RouteTree.
struct ReachableTagWriters final {
  PnrIndex first = getInvalidPnrIndex();
  bool several = false;
};

void visitSourceAttachments(const FrozenSpatialPortIndex &ports,
                            const FrozenSpatialTerminalBinding &binding,
                            llvm::function_ref<void(PnrIndex)> visit) {
  const auto visitOptions = [&](PnrIndex offset, PnrIndex count) {
    for (const auto &option : ports.attachmentOptions().slice(offset, count))
      visit(option.endpoint);
  };
  if (binding.kind == FrozenSpatialTerminalBindingKind::GraphBoundary) {
    const auto &boundary = ports.graphBoundaries()[binding.index];
    visitOptions(boundary.attachmentOptionOffset,
                 boundary.attachmentOptionCount);
    return;
  }
  const auto &demand = ports.portDemands()[binding.index];
  for (const auto &placement : ports.placementDomains().slice(
           demand.placementDomainOffset, demand.placementDomainCount))
    visitOptions(placement.attachmentOptionOffset,
                 placement.attachmentOptionCount);
}

std::vector<std::uint64_t>
boundTagOriginsByNet(const FrozenSpatialPnrProblem &problem) {
  const auto &routing = problem.routing();
  const auto endpoints = routing.routingEndpoints();
  const auto arcs = routing.routingArcs();
  const auto sources = routing.arcSources();
  const auto &tags = routing.tagContinuity();
  const auto points = tags.points();
  const std::uint64_t writers = llvm::count_if(
      points, [](const auto &point) { return point.outputTagWidthBits != 0; });
  std::vector<ReachableTagWriters> reachable(endpoints.size());
  if (writers != 0) {
    std::vector<PnrIndex> pending;
    const auto visit = [&](PnrIndex endpoint, ReachableTagWriters incoming) {
      auto &current = reachable[endpoint];
      if (current.several ||
          (current.first == incoming.first && !incoming.several))
        return;
      if (current.first == getInvalidPnrIndex()) {
        current = incoming;
      } else {
        current.several = true;
      }
      pending.push_back(endpoint);
    };
    for (auto [arc, edge] : llvm::enumerate(arcs)) {
      const auto point = tags.traversalPointOrdinals()[edge.traversal];
      if (point != getInvalidPnrIndex() &&
          points[point].outputTagWidthBits != 0)
        visit(sources[arc], {point, false});
    }
    const auto reverseOffsets = routing.reverseAdjacencyOffsets();
    const auto reverseArcs = routing.reverseArcOrdinals();
    for (std::size_t cursor = 0; cursor < pending.size(); ++cursor) {
      const PnrIndex endpoint = pending[cursor];
      for (PnrIndex offset = reverseOffsets[endpoint];
           offset < reverseOffsets[endpoint + 1]; ++offset)
        visit(sources[reverseArcs[offset]], reachable[endpoint]);
    }
  }
  const auto &ports = problem.ports();
  const auto bindings = problem.transfers().logicalNetSourceBindings();
  std::vector<std::uint64_t> result(bindings.size());
  for (auto [net, binding] : llvm::enumerate(bindings)) {
    auto &netOrigins = result[net];
    visitSourceAttachments(ports, binding, [&](PnrIndex endpoint) {
      const auto &writer = reachable[endpoint];
      const std::uint64_t origins =
          (writer.several ? writers : (writer.first != getInvalidPnrIndex())) +
          (endpoints[endpoint].dataPath.kind ==
           ::fabric::DataPathKind::BitsTag);
      netOrigins = std::max(netOrigins, origins);
    });
  }
  return result;
}

// Sequential routing allocates route claim capacity before attaching a
// path. For each writer, walk upstream to the first capacity-limited arcs.
// Its users must enter across that cut or have a source inside it. Count a
// tagged source separately, since it can start a segment without a traversal.
std::uint64_t boundSequentialTagOrigins(const FrozenSpatialPnrProblem &problem,
                                        std::uint64_t originLimit) {
  const auto &routing = problem.routing();
  const auto &tags = routing.tagContinuity();
  const auto points = tags.points();
  const auto endpoints = routing.routingEndpoints();
  const auto bindings = problem.transfers().logicalNetSourceBindings();
  const auto arcs = routing.routingArcs();
  const auto arcSources = routing.arcSources();
  const auto reverseOffsets = routing.reverseAdjacencyOffsets();
  const auto reverseArcs = routing.reverseArcOrdinals();
  const auto claims = routing.routeClaims();
  const auto dimensions = problem.resources().capacityDimensions();
  const std::uint64_t nets = bindings.size();

  std::vector<PnrIndex> lastSourceNet(endpoints.size(), getInvalidPnrIndex());
  std::vector<std::uint64_t> sourceNets(endpoints.size(), 0);
  std::uint64_t taggedRoots = 0;
  for (PnrIndex net = 0; net < bindings.size(); ++net) {
    bool tagged = false;
    visitSourceAttachments(problem.ports(), bindings[net],
                           [&](PnrIndex endpoint) {
                             if (lastSourceNet[endpoint] != net) {
                               lastSourceNet[endpoint] = net;
                               ++sourceNets[endpoint];
                             }
                             tagged |= endpoints[endpoint].dataPath.kind ==
                                       ::fabric::DataPathKind::BitsTag;
                           });
    taggedRoots += tagged;
  }
  if (taggedRoots >= originLimit)
    return originLimit;

  std::vector<std::uint64_t> traversalUsers(routing.traversals().size(), nets);
  for (auto [traversal, record] : llvm::enumerate(routing.traversals()))
    for (PnrIndex key : routing.traversalClaimKeys().slice(
             record.routeClaimOffset, record.routeClaimCount)) {
      const auto &claim = claims[key];
      if (claim.amount != 0)
        traversalUsers[traversal] = std::min<std::uint64_t>(
            traversalUsers[traversal],
            dimensions[claim.capacityDimension].capacity / claim.amount);
    }
  if (llvm::all_of(traversalUsers,
                   [&](std::uint64_t count) { return count == nets; }))
    return originLimit;

  std::vector<std::vector<PnrIndex>> writerInputs(points.size());
  for (auto [arc, edge] : llvm::enumerate(arcs)) {
    const auto point = tags.traversalPointOrdinals()[edge.traversal];
    if (point != getInvalidPnrIndex() && points[point].outputTagWidthBits != 0)
      writerInputs[point].push_back(arcSources[arc]);
  }

  std::vector<PnrIndex> visited(endpoints.size(), getInvalidPnrIndex());
  std::vector<PnrIndex> pending;
  std::uint64_t origins = taggedRoots;
  for (PnrIndex writer = 0; writer < points.size(); ++writer) {
    pending.clear();
    const auto visit = [&](PnrIndex endpoint) {
      if (visited[endpoint] != writer) {
        visited[endpoint] = writer;
        pending.push_back(endpoint);
      }
    };
    for (PnrIndex endpoint : writerInputs[writer])
      visit(endpoint);
    std::uint64_t users = 0;
    for (std::size_t next = 0; next < pending.size() && users < nets; ++next) {
      const auto endpoint = pending[next];
      users += std::min(nets - users, sourceNets[endpoint]);
      for (PnrIndex index = reverseOffsets[endpoint];
           index < reverseOffsets[endpoint + 1] && users < nets; ++index) {
        const auto arc = reverseArcs[index];
        const auto capacity = traversalUsers[arcs[arc].traversal];
        if (capacity == nets)
          visit(arcSources[arc]);
        else
          users += std::min(nets - users, capacity);
      }
    }
    origins += std::min(originLimit - origins, users);
    if (origins == originLimit)
      break;
  }
  return origins;
}

std::uint64_t
countTaggedSwitchEndpoints(const FrozenSpatialRoutingGraph &routing) {
  const auto endpoints = routing.routingEndpoints();
  const auto endpointDomains =
      routing.tagContinuity().endpointMatchDomainOrdinals();
  std::uint64_t switchEndpoints = 0;
  const auto offsets = routing.topology().reverseAdjacencyOffsets();
  const auto sources = routing.arcSources();
  const auto arcs = routing.routingArcs();
  const auto traversals = routing.traversals();
  const auto reverse = routing.topology().reverseArcOrdinals();
  for (PnrIndex endpoint = 0; endpoint < endpoints.size(); ++endpoint)
    if (llvm::any_of(
            reverse.slice(offsets[endpoint],
                          offsets[endpoint + 1] - offsets[endpoint]),
            [&](PnrIndex arc) {
              return endpointDomains[sources[arc]] != getInvalidPnrIndex() &&
                     std::holds_alternative<
                         ::loom::fabric::FabricSwitchTraversalPayload>(
                         traversals[arcs[arc].traversal].reference.payload);
            }))
      ++switchEndpoints;
  return switchEndpoints;
}

std::optional<std::uint64_t> pairCount(std::uint64_t members) {
  if (members == 0)
    return 0;
  return members % 2 == 0
             ? llvm::checkedMulUnsigned(members / 2, members - 1)
             : llvm::checkedMulUnsigned(members, (members - 1) / 2);
}

} // namespace

std::optional<std::uint64_t>
loom::pnr::detail::spatialTagVerificationScratchBound(
    const FrozenSpatialPnrProblem &problem) {
  const auto &routing = problem.routing();
  const auto &continuity = routing.tagContinuity();
  const auto domains = continuity.matchDomains();
  const auto endpoints = routing.routingEndpoints();
  const std::uint64_t nets = problem.transfers().logicalNets().size();
  if (nets == 0)
    return 0;
  constexpr auto index = sizeof(PnrIndex);
  constexpr auto vertex = sizeof(SpatialTagVertexRef);
  constexpr auto pointer = sizeof(void *);

  std::optional<std::uint64_t> bytes = 0;
  const auto charge = [&](std::optional<std::uint64_t> count,
                          std::uint64_t width) {
    const auto term =
        count ? llvm::checkedMulUnsigned(*count, width) : std::nullopt;
    bytes =
        bytes && term ? llvm::checkedAddUnsigned(*bytes, *term) : std::nullopt;
  };
  // The cold continuity check processes one route at a time. Slot storage
  // cannot exceed the endpoints because new nodes reuse inactive slots.
  // Count node-to-segment indexes, the traversal queue, incidence collection
  // and the two rebuilt incidence indexes.
  charge(endpoints.size(), 6 * index);
  charge(domains.size() + 1, index);

  std::uint64_t origins = 0;
  std::uint64_t maxTagWidth = 0;
  for (const auto &endpoint : endpoints)
    if (endpoint.dataPath.kind == ::fabric::DataPathKind::BitsTag)
      maxTagWidth =
          std::max<std::uint64_t>(maxTagWidth, endpoint.dataPath.tagWidthBits);
  origins += maxTagWidth != 0;
  for (const auto &point : continuity.points()) {
    origins += point.outputTagWidthBits != 0;
    maxTagWidth =
        std::max<std::uint64_t>(maxTagWidth, point.outputTagWidthBits);
  }
  const auto tagWords =
      llvm::divideCeil(maxTagWidth, 64) * sizeof(std::uint64_t);
  // Continuity origin sorting, inventory vertices and CSR cursors; tag
  // relation verification can copy the values into class and witness lists.
  // The same peak covers up to two tag deltas in Action completion and
  // rollback: each owns one tag copy per origin and one entry per use.
  charge(origins, 4 * (sizeof(SpatialTagContinuitySegment) + index));
  charge(llvm::checkedMulUnsigned(nets, origins),
         3 * vertex + index + 5 * (sizeof(llvm::APInt) + tagWords));
  charge(nets, 4 * pointer + index + 3 * sizeof(std::vector<PnrIndex>));

  // Domain lists, merge cursors, resident counts and the occupancy headers.
  charge(domains.size(), sizeof(SpatialTagDomainOccupancy) + index +
                             4 * sizeof(std::vector<PnrIndex>) + 12 * pointer);
  const auto endpointDomains = continuity.endpointMatchDomainOrdinals();
  const auto incidences = llvm::count_if(endpointDomains, [](PnrIndex domain) {
    return domain != getInvalidPnrIndex();
  });
  // Net/domain indexes, domain members, occupancy entries and members,
  // domain signature lookups, and the assignment peer buffer. Capacity
  // growth can transiently keep both the old and the new vector. This also
  // covers the temporary marginal-residency maps and the output domain
  // uses of tag deltas, which run after routing queries.
  charge(llvm::checkedMulUnsigned(nets, std::uint64_t(incidences)),
         3 * (sizeof(SpatialTagDomainOccupancy::Entry) + 3 * vertex +
              2 * index + pointer) +
             tagWords);

  const auto switchEndpoints = countTaggedSwitchEndpoints(routing);
  // A selected crosspoint can supply one output, one signature and one
  // demand. The bound includes both cold demand derivations, the nested
  // map nodes, signature views, and Fabric's row and member projections.
  charge(
      llvm::checkedMulUnsigned(nets, switchEndpoints),
      3 * (sizeof(SpatialTemporalSwitchCrosspoint) +
           2 * sizeof(SpatialTemporalSwitchSegmentDemand) +
           2 * sizeof(SpatialTemporalSwitchInputSignature) +
           2 * sizeof(::loom::fabric::FabricTemporalSwitchRouteSignatureView) +
           sizeof(::loom::fabric::FabricTemporalSwitchTaggedRouteDemandView) +
           sizeof(
               ::loom::fabric::FabricTemporalSwitchCandidateRouteDemandView) +
           sizeof(::loom::fabric::FabricTemporalSwitchCandidateRouteRow) +
           sizeof(::loom::fabric::FabricTemporalSwitchPackedRouteRow) +
           24 * pointer) +
          3 * tagWords);
  charge(1, 4096);
  return bytes;
}

namespace {

// Independent coloring flattens views of each net's frozen restriction for
// every vertex. Cache components own only the encodable bounds.
std::optional<std::uint64_t> boundTagColoringIntervals(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<std::uint64_t> origins, std::uint64_t vertices,
    std::uint64_t tagBytes) {
  const auto &restrictions = problem.constraints().shard(
      ::mapping::SpatialConstraintProjection::NetAssignedTagValues);
  const auto intervalBytes =
      sizeof(detail::SpatialTagColoringInterval) + 2 * tagBytes;
  std::uint64_t bytes = 0;
  for (auto [net, originCount] :
       llvm::zip_equal(problem.transfers().logicalNets(), origins)) {
    const auto restriction = restrictions.restrictedDomain(
        ::loom::mapping::SpatialConstraintSubject{net.producer});
    if (!restriction)
      continue;
    const auto rows = llvm::checkedMulUnsigned<std::uint64_t>(
        std::min(originCount, vertices), restriction->size());
    const auto rowBytes =
        rows ? llvm::checkedMulUnsigned(*rows, intervalBytes) : std::nullopt;
    const auto total =
        rowBytes ? llvm::checkedAddUnsigned(bytes, *rowBytes) : std::nullopt;
    if (!total)
      return std::nullopt;
    bytes = *total;
  }
  return bytes;
}

// Only one exact component keeps candidates at a time. The colorer uses
// at most one candidate per component member in each vertex's list.
std::optional<std::uint64_t>
boundExactTagColoringCandidates(std::uint64_t vertices, std::uint64_t tagBytes) {
  const auto local = std::min<std::uint64_t>(
      vertices, detail::spatialTagExactColoringVertexLimit);
  const auto valueBytes = sizeof(std::optional<llvm::APInt>) + tagBytes;
  const auto lists = llvm::checkedMulUnsigned(
      local, sizeof(std::vector<llvm::APInt>) + 4 * valueBytes);
  const auto values =
      llvm::checkedMulUnsigned(local * local, sizeof(llvm::APInt) + tagBytes);
  return lists && values ? llvm::checkedAddUnsigned(*lists, *values)
                         : std::nullopt;
}

std::optional<std::uint64_t>
boundTagRelationWorkspace(const FrozenSpatialPnrProblem &problem,
                          std::uint64_t vertices, std::uint64_t tagBytes) {
  if (!problem.tagConstraints().hasRelations())
    return 0;
  // Rebuild uses one peer-mark row and gathers at most one value per
  // assigned vertex. Verification keeps one projected set per class and
  // checks one group at a time. Include the value buffers during growth.
  const auto classes = llvm::checkedMulUnsigned<std::uint64_t>(
      problem.tagConstraints().classCount(),
      sizeof(std::vector<llvm::APInt>) + sizeof(PnrIndex));
  const auto values = llvm::checkedMulUnsigned(
      vertices, 5 * (sizeof(llvm::APInt) + tagBytes) + sizeof(PnrIndex) +
                    2 * sizeof(std::uint8_t));
  return classes && values ? llvm::checkedAddUnsigned(*classes, *values)
                           : std::nullopt;
}

struct TentativeTagStorageBound final {
  std::uint64_t projection;
  std::uint64_t summaries;
};

std::optional<TentativeTagStorageBound>
boundTentativeTagStorage(const FrozenSpatialPnrProblem &problem,
                         llvm::ArrayRef<std::uint64_t> origins,
                         std::uint64_t vertices, std::uint64_t incidences,
                         std::uint64_t tagBytes) {
  using namespace loom::pnr::detail;
  const auto &routing = problem.routing();
  const std::uint64_t domains = routing.tagContinuity().matchDomains().size();
  const auto nets = problem.transfers().logicalNets();
  constexpr auto index = sizeof(PnrIndex);
  const auto valueBytes = sizeof(std::optional<llvm::APInt>) + tagBytes;
  std::optional<std::uint64_t> bytes = 0;
  const auto charge = [&](std::optional<std::uint64_t> count,
                          std::uint64_t width) {
    const auto term =
        count ? llvm::checkedMulUnsigned(*count, width) : std::nullopt;
    bytes =
        bytes && term ? llvm::checkedAddUnsigned(*bytes, *term) : std::nullopt;
  };
  // The initial, current, and trial summaries can coexist during negotiation.
  charge(3, sizeof(SpatialTagAssignmentSummary));
  charge(nets.size(), 10 * sizeof(std::size_t) +
                          sizeof(llvm::ArrayRef<std::optional<llvm::APInt>>));
  charge(domains, 6 * sizeof(std::uint64_t));
  charge(vertices, 6 * valueBytes);
  charge(incidences, 6 * (index + sizeof(std::uint64_t)));
  const auto &handshake = problem.handshake();
  // Each activation contributes its frozen fragments at most once. Include
  // both domain-local and flattened lists and growth of their buffers.
  charge(handshake.switchActivationBaseFragments().size(), 6 * index);
  charge(handshake.switchTraversalFragments().size(), 6 * index);
  charge(handshake.switchContentionRelations().size(), 6 * index);
  const auto summaries = bytes;

  // Reuse the cold bounds for one continuity worklist, switch demands and
  // packing, occupancy and its peer lists, and tag relation validation.
  const auto cold = spatialTagVerificationScratchBound(problem);
  if (!summaries || !cold)
    return std::nullopt;
  bytes = llvm::checkedAddUnsigned(*summaries, *cold);
  // The projected owner keeps every net's continuity and inventory live.
  charge(1, sizeof(SpatialTagAssignmentStateStorage));
  charge(nets.size(), sizeof(SpatialTagNetState) +
                          4 * sizeof(std::vector<PnrIndex>) +
                          6 * sizeof(std::size_t));
  charge(llvm::checkedMulUnsigned<std::uint64_t>(
             nets.size(), routing.routingEndpoints().size()),
         index);
  charge(llvm::checkedMulUnsigned<std::uint64_t>(nets.size(), domains + 1),
         index);
  charge(domains, sizeof(std::uint64_t) + 2 * sizeof(std::vector<PnrIndex>));
  charge(vertices,
         3 * sizeof(SpatialTagContinuitySegment) + 4 * index + 2 * valueBytes);
  charge(incidences, 2 * index);
  charge(boundTagRelationWorkspace(problem, vertices, tagBytes), 1);

  if (vertices != 0 && !problem.tagConstraints().hasRelations()) {
    // Canonical coloring inputs, component membership and cache comparison
    // metadata, one neighbor row, and one row of assigned value pointers.
    charge(vertices, 4 * sizeof(SpatialTagColoringVertexIdentity) +
                         4 * sizeof(SpatialTagColoringVertex) + 12 * index +
                         14 * sizeof(void *) + 3 * valueBytes);
    charge(incidences, 8 * index);
    charge(domains, sizeof(std::vector<PnrIndex>));
    charge(boundExactTagColoringCandidates(vertices, tagBytes), 1);
    charge(boundTagColoringIntervals(problem, origins, vertices, tagBytes), 6);
  }
  if (!bytes)
    return std::nullopt;
  return TentativeTagStorageBound{*bytes, *summaries};
}

} // namespace

std::optional<loom::pnr::detail::SpatialTagUpdateStorageBound>
loom::pnr::detail::spatialTagUpdateStorageBound(
    const FrozenSpatialPnrProblem &problem) {
  const auto &tags = problem.routing().tagContinuity();
  if (problem.transfers().logicalNets().empty())
    return SpatialTagUpdateStorageBound{0, 0, 0, 0, 0};

  const auto origins = boundTagOriginsByNet(problem);
  std::uint64_t projectedVertices = 0;
  for (const auto count : origins) {
    const auto next = llvm::checkedAddUnsigned(projectedVertices, count);
    if (!next)
      return std::nullopt;
    projectedVertices = *next;
  }
  // Only the index and journal use the hard capacity cap. PathFinder
  // projections can exceed it and keep only linear inventory and scratch.
  const bool mayUseInventory =
      projectedVertices != 0 && !tags.matchDomains().empty() &&
      usesSequentialSpatialRouting(problem.config().policy().search);
  const auto vertices =
      mayUseInventory ? boundSequentialTagOrigins(problem, projectedVertices)
                      : projectedVertices;

  std::vector<std::uint64_t> domainEndpoints(tags.matchDomains().size(), 0);
  for (PnrIndex domain : tags.endpointMatchDomainOrdinals())
    if (domain != getInvalidPnrIndex())
      ++domainEndpoints[domain];

  std::uint64_t domainWords = 0;
  std::uint64_t domainPairs = 0;
  std::uint64_t incidences = 0;
  std::uint64_t projectedIncidences = 0;
  for (const auto endpoints : domainEndpoints) {
    std::uint64_t members = 0;
    for (const auto perNet : origins)
      members += std::min(perNet, endpoints);
    const auto nextProjected =
        llvm::checkedAddUnsigned(projectedIncidences, members);
    if (!nextProjected)
      return std::nullopt;
    projectedIncidences = *nextProjected;
    members = std::min(members, vertices);
    const auto pairs = pairCount(members);
    const auto nextPairs =
        pairs ? llvm::checkedAddUnsigned(domainPairs, *pairs) : std::nullopt;
    const auto nextWords =
        pairs ? llvm::checkedAddUnsigned(domainWords,
                                         llvm::divideCeil(*pairs, 64))
              : std::nullopt;
    const auto nextIncidences = llvm::checkedAddUnsigned(incidences, members);
    if (!nextPairs || !nextWords || !nextIncidences)
      return std::nullopt;
    domainPairs = *nextPairs;
    domainWords = *nextWords;
    incidences = *nextIncidences;
  }
  constexpr auto pairBytes = sizeof(SpatialTagConflictPair);
  constexpr auto index = sizeof(PnrIndex);
  const auto possiblePairs = pairCount(vertices);
  const auto uniquePairs =
      possiblePairs ? std::min(*possiblePairs, domainPairs) : domainPairs;
  const auto storedPairs =
      problem.config().policy().search.spatialAnnealingOptions() ? uniquePairs
                                                                 : domainPairs;
  const bool colorsIndependently = !problem.tagConstraints().hasRelations();
  std::uint64_t maxTagWidth = 0;
  for (const auto &endpoint : problem.routing().routingEndpoints())
    if (endpoint.dataPath.kind == ::fabric::DataPathKind::BitsTag)
      maxTagWidth =
          std::max<std::uint64_t>(maxTagWidth, endpoint.dataPath.tagWidthBits);
  const auto tagBytes =
      llvm::divideCeil(maxTagWidth, 64) * sizeof(std::uint64_t);
  const auto projection = boundTentativeTagStorage(
      problem, origins, projectedVertices, projectedIncidences, tagBytes);
  const auto relationWorkspace =
      boundTagRelationWorkspace(problem, vertices, tagBytes);
  if (!projection || !relationWorkspace)
    return std::nullopt;
  if (projectedVertices == 0)
    return SpatialTagUpdateStorageBound{0, *relationWorkspace,
                                        projection->projection,
                                        projection->summaries, 0};
  const auto coloringIntervals =
      colorsIndependently
          ? boundTagColoringIntervals(problem, origins, vertices, tagBytes)
          : std::optional<std::uint64_t>(0);
  const auto exactCandidates =
      colorsIndependently ? boundExactTagColoringCandidates(vertices, tagBytes)
                          : std::optional<std::uint64_t>(0);
  if (!coloringIntervals || !exactCandidates)
    return std::nullopt;
  std::optional<std::uint64_t> bytes = 0;
  const auto charge = [&](std::uint64_t count, std::uint64_t width) {
    const auto term = llvm::checkedMulUnsigned(count, width);
    bytes =
        bytes && term ? llvm::checkedAddUnsigned(*bytes, *term) : std::nullopt;
  };

  // A staged update swaps the previous CSR and pair buffers into scratch.
  // Both buffers can grow beyond the calibration sample. Extended search
  // merges domain pair streams directly into the distinct pair vector.
  // The CSR stores two incidences per pair. Allow twofold growth in each.
  charge(domainWords, 2 * sizeof(std::uint64_t));
  charge(storedPairs, 4 * pairBytes);
  charge(uniquePairs, 8 * index);
  charge(vertices, 4 * sizeof(SpatialTagVertexRef) + 2 * index);
  charge(incidences, 2 * (sizeof(SpatialTagVertexRef) + index));
  charge(tags.matchDomains().size(),
         sizeof(SpatialTagDomainConflicts) +
             sizeof(std::vector<SpatialTagVertexRef>));
  charge(origins.size(), 2 * sizeof(std::vector<PnrIndex>) + 2 * index);
  charge(4, index);
  if (colorsIndependently) {
    charge(uniquePairs, 4 * index);
    charge(*coloringIntervals, 2);
    charge(vertices, 2 * sizeof(SpatialTagColoringComponentCache) +
                         sizeof(SpatialTagColoringVertexIdentity) +
                         sizeof(SpatialTagColoringVertex) + 6 * index +
                         sizeof(std::optional<llvm::APInt>) + tagBytes);
  }
  const auto live = bytes;

  // During staging, include the buffer being replaced on growth, the
  // changed words and their journal growth, and the coloring workspace.
  bytes = 0;
  charge(*relationWorkspace, 1);
  charge(domainWords,
         3 * sizeof(SpatialTagConflictWordEdit) + sizeof(std::uint64_t));
  charge(storedPairs, 2 * pairBytes);
  charge(uniquePairs, 4 * index);
  if (colorsIndependently) {
    charge(uniquePairs, 6 * index);
    // Include the input, the replacement cache and their vector growth.
    charge(*coloringIntervals, 6);
    charge(*exactCandidates, 1);
    std::uint64_t maxDomainTagWidth = 0;
    for (const auto &domain : tags.matchDomains())
      maxDomainTagWidth =
          std::max<std::uint64_t>(maxDomainTagWidth, domain.tagWidthBits);
    const auto distinctTags =
        maxDomainTagWidth < 64
            ? std::min(vertices, UINT64_C(1) << maxDomainTagWidth)
            : vertices;
    // A saturation value must have at least one colored neighbor.
    const auto tagLimit = llvm::checkedMulUnsigned(vertices, distinctTags);
    const auto edgeLimit =
        llvm::checkedMulUnsigned<std::uint64_t>(uniquePairs, 2);
    if (!tagLimit && !edgeLimit)
      return std::nullopt;
    const auto saturationEntries =
        std::min(tagLimit.value_or(UINT64_MAX), edgeLimit.value_or(UINT64_MAX));
    charge(saturationEntries,
           3 * (sizeof(std::pair<llvm::APInt, PnrIndex>) + tagBytes));
    charge(vertices, 2 * sizeof(SpatialTagColoringComponentCache) +
                         sizeof(SpatialTagColoringVertexIdentity) +
                         sizeof(SpatialTagColoringVertex) +
                         8 * sizeof(std::vector<PnrIndex>) + 16 * index +
                         12 * sizeof(void *) +
                         3 * (sizeof(std::optional<llvm::APInt>) + tagBytes));
  }
  charge(incidences, 3 * sizeof(SpatialTagVertexRef) + 4 * index);
  charge(vertices, 3 * sizeof(SpatialTagVertexRef) + 4 * index);
  charge(tags.matchDomains().size(),
         8 * sizeof(std::vector<PnrIndex>) + 4 * sizeof(void *));
  charge(origins.size(), 4 * sizeof(std::vector<PnrIndex>) + 4 * index);
  if (!live || !bytes)
    return std::nullopt;
  const auto journal = *bytes;

  // A policy-admitted PathFinder result can outlive its probe in a
  // Sequential worker. The compact owner holds the incidence lists,
  // switch demands and reusable coloring input without pair or CSR arrays.
  bytes = 0;
  if (mayUseInventory) {
    charge(origins.size(),
           sizeof(PnrIndex) + sizeof(std::vector<PnrIndex>) +
               sizeof(std::vector<SpatialTemporalSwitchSegmentDemand>));
    charge(1, sizeof(PnrIndex));
    charge(tags.matchDomains().size(),
           sizeof(std::vector<SpatialTagVertexRef>));
    charge(projectedVertices, 2 * sizeof(SpatialTagVertexRef));
    charge(projectedIncidences, 2 * (sizeof(SpatialTagVertexRef) + index));
    const auto switchUses = llvm::checkedMulUnsigned<std::uint64_t>(
        origins.size(), countTaggedSwitchEndpoints(problem.routing()));
    if (!switchUses)
      return std::nullopt;
    charge(*switchUses, 2 * (sizeof(SpatialTemporalSwitchSegmentDemand) +
                             sizeof(SpatialTemporalSwitchInputSignature) +
                             sizeof(::loom::fabric::FabricOrdinal) + index));
    if (colorsIndependently) {
      charge(projectedVertices,
             sizeof(SpatialTagColoringComponentCache) +
                 sizeof(SpatialTagColoringVertexIdentity) +
                 sizeof(SpatialTagColoringVertex) + 4 * index +
                 sizeof(std::optional<llvm::APInt>) + tagBytes);
      charge(projectedIncidences, 2 * index);
      const auto intervals = boundTagColoringIntervals(
          problem, origins, projectedVertices, tagBytes);
      if (!intervals)
        return std::nullopt;
      charge(*intervals, 2);
    }
  }
  if (!bytes)
    return std::nullopt;
  return SpatialTagUpdateStorageBound{*live, journal, projection->projection,
                                      projection->summaries, *bytes};
}

std::size_t SpatialTagAssignmentState::retainedStorageBytes() const {
  std::size_t bytes =
      sizeof(*storage_) + storage_->nets.capacity() * sizeof(TagNetState) +
      storage_->occupancy.capacity() *
          sizeof(detail::SpatialTagDomainOccupancy) +
      storage_->residentCounts.capacity() * sizeof(PnrIndex) +
      storage_->classBuilt.capacity() + storage_->netReadiness.capacity() +
      storage_->interference.retainedStorageBytes() +
      retainedBytes(storage_->coloringCache);
  for (const auto &net : storage_->nets)
    bytes +=
        net.continuity.retainedStorageBytes() + retainedTagValues(net.values);
  for (const auto &domain : storage_->occupancy) {
    bytes += domain.retainedBytes();
    for (const auto &[tag, vertices] : domain)
      bytes += vertices.capacity() * sizeof(detail::SpatialTagVertexRef);
  }
  for (const auto &component : storage_->coloringCache.components)
    for (const auto &value : component.values)
      if (value && !value->isSingleWord())
        bytes += value->getNumWords() * sizeof(std::uint64_t);
  return bytes;
}

SpatialTagAssignmentScratch::SpatialTagAssignmentScratch()
    : storage_(std::make_unique<detail::SpatialTagAssignmentScratchStorage>()) {
}

SpatialTagAssignmentScratch::~SpatialTagAssignmentScratch() {
  assert(!storage_->active &&
         "destroying Physical Tag scratch during an active transaction");
}

llvm::Error
SpatialTagAssignmentScratch::prepare(const FrozenSpatialPnrProblem &problem) {
  if (storage_->active)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "cannot prepare scratch during an active transaction");
  storage_->problem = &problem;
  storage_->stagedNets.resize(problem.transfers().logicalNets().size());
  storage_->stagedValues.resize(problem.transfers().logicalNets().size());
  storage_->touchedRoutes.clear();
  storage_->touchedRoutes.reserve(problem.transfers().logicalNets().size());
  storage_->routedNets.clear();
  storage_->routedNets.reserve(problem.transfers().logicalNets().size());
  storage_->valueOnlyNets.clear();
  storage_->valueOnlyNets.reserve(problem.transfers().logicalNets().size());
  storage_->rebuiltNets.clear();
  storage_->rebuiltNets.reserve(problem.transfers().logicalNets().size());
  storage_->synchronizedNets.clear();
  storage_->synchronizedNets.reserve(problem.transfers().logicalNets().size());
  storage_->oldNetReadiness.clear();
  storage_->changedDomains.clear();
  storage_->changedDomains.reserve(
      problem.routing().tagContinuity().matchDomains().size());
  storage_->stagedColoringCache.components.clear();
  storage_->coloringCacheActive = false;
  return llvm::Error::success();
}

std::size_t SpatialTagAssignmentScratch::retainedStorageBytes() const {
  std::size_t bytes =
      storage_->stagedNets.capacity() * sizeof(detail::SpatialTagNetState) +
      storage_->stagedValues.capacity() *
          sizeof(std::vector<std::optional<llvm::APInt>>) +
      storage_->touchedRoutes.capacity() * sizeof(PnrIndex) +
      storage_->routedNets.capacity() * sizeof(PnrIndex) +
      storage_->valueOnlyNets.capacity() * sizeof(PnrIndex) +
      storage_->rebuiltNets.capacity() * sizeof(PnrIndex) +
      storage_->synchronizedNets.capacity() * sizeof(PnrIndex) +
      storage_->changedDomains.capacity() * sizeof(PnrIndex) +
      storage_->oldNetReadiness.capacity() * sizeof(std::uint8_t) +
      storage_->continuityScratch.retainedStorageBytes() +
      storage_->interferenceScratch.retainedStorageBytes() +
      retainedBytes(storage_->stagedColoringCache);
  if (storage_->previousInterference)
    bytes += storage_->previousInterference->retainedStorageBytes();
  for (const auto &net : storage_->stagedNets)
    bytes += retainedBytes(net);
  for (const auto &values : storage_->stagedValues)
    bytes += values.capacity() * sizeof(std::optional<llvm::APInt>);
  return bytes;
}
