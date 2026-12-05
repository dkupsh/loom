#include "SpatialTagAssignmentState.h"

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
retainedBytes(const ::loom::pnr::detail::SpatialTagColoringCache &cache,
              bool legacyReservation = false) {
  using ::loom::pnr::detail::SpatialTagColoringComponentCache;
  const std::size_t componentBytes =
      sizeof(SpatialTagColoringComponentCache) -
      (legacyReservation
           ? sizeof(SpatialTagColoringComponentCache::denseConflicts)
           : 0);
  std::size_t bytes = cache.components.capacity() * componentBytes;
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
    if (component.denseConflicts)
      bytes += sizeof(*component.denseConflicts) +
               component.denseConflicts->retainedBytes();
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
    const auto visit = [&](PnrIndex offset, PnrIndex count) {
      for (const auto &attachment :
           ports.attachmentOptions().slice(offset, count)) {
        const auto endpoint = attachment.endpoint;
        const auto &writer = reachable[endpoint];
        const std::uint64_t origins =
            (writer.several ? writers
                            : (writer.first != getInvalidPnrIndex())) +
            (endpoints[endpoint].dataPath.kind ==
             ::fabric::DataPathKind::BitsTag);
        netOrigins = std::max(netOrigins, origins);
      }
    };
    if (binding.kind == FrozenSpatialTerminalBindingKind::GraphBoundary) {
      const auto &boundary = ports.graphBoundaries()[binding.index];
      visit(boundary.attachmentOptionOffset, boundary.attachmentOptionCount);
      continue;
    }
    const auto &demand = ports.portDemands()[binding.index];
    for (const auto &placement : ports.placementDomains().slice(
             demand.placementDomainOffset, demand.placementDomainCount))
      visit(placement.attachmentOptionOffset, placement.attachmentOptionCount);
  }
  return result;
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

std::optional<loom::pnr::detail::SpatialTagUpdateStorageBound>
loom::pnr::detail::spatialTagUpdateStorageBound(
    const FrozenSpatialPnrProblem &problem) {
  const auto &tags = problem.routing().tagContinuity();
  if (tags.matchDomains().empty() || problem.transfers().logicalNets().empty())
    return SpatialTagUpdateStorageBound{0, 0};

  const auto origins = boundTagOriginsByNet(problem);
  std::uint64_t vertices = 0;
  for (const auto count : origins) {
    const auto next = llvm::checkedAddUnsigned(vertices, count);
    if (!next)
      return std::nullopt;
    vertices = *next;
  }
  std::vector<std::uint64_t> domainEndpoints(tags.matchDomains().size(), 0);
  for (PnrIndex domain : tags.endpointMatchDomainOrdinals())
    if (domain != getInvalidPnrIndex())
      ++domainEndpoints[domain];

  std::uint64_t domainWords = 0;
  std::uint64_t domainPairs = 0;
  std::uint64_t incidences = 0;
  for (const auto endpoints : domainEndpoints) {
    std::uint64_t members = 0;
    for (const auto perNet : origins)
      members += std::min(perNet, endpoints);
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
  const auto sparseVertices =
      std::min<std::uint64_t>(vertices, spatialTagDenseConflictThreshold);
  const auto sparsePairs = std::min(domainPairs, *pairCount(sparseVertices));
  const auto denseWords =
      llvm::checkedMulUnsigned(vertices, llvm::divideCeil(vertices, 64));
  const auto denseBytes =
      denseWords ? llvm::checkedMulUnsigned(*denseWords, sizeof(std::uint64_t))
                 : std::nullopt;
  if (!denseBytes)
    return std::nullopt;
  constexpr auto pairBytes = sizeof(SpatialTagConflictPair);
  constexpr auto index = sizeof(PnrIndex);
  const auto graphBytes =
      std::max(*denseBytes, 2 * sparsePairs * (pairBytes + 2 * index));
  const bool colorsIndependently = !problem.tagConstraints().hasRelations();
  const auto colorGraphBytes =
      colorsIndependently ? std::max(*denseBytes, 4 * sparsePairs * index) : 0;
  std::optional<std::uint64_t> bytes = 0;
  const auto charge = [&](std::uint64_t count, std::uint64_t width) {
    const auto term = llvm::checkedMulUnsigned(count, width);
    bytes =
        bytes && term ? llvm::checkedAddUnsigned(*bytes, *term) : std::nullopt;
  };

  // Domain triangles and the live union may both grow beyond the sample.
  // The sparse union has at most the fixed number of vertices above; larger
  // unions and the corresponding coloring cache use bit rows.
  charge(domainWords, 2 * sizeof(std::uint64_t));
  charge(1, graphBytes);
  charge(1, colorGraphBytes);
  const auto live = bytes;

  // A sweep can touch every net and domain. Every old word can differ,
  // but its journal needs only the position and old word. Include vector
  // growth in the journal and one growing live buffer, the new coloring
  // cache, and the sparse coloring input copy.
  bytes = 0;
  charge(domainWords,
         3 * sizeof(SpatialTagConflictWordEdit) + sizeof(std::uint64_t));
  charge(1, graphBytes);
  charge(1, colorGraphBytes);
  if (colorsIndependently) {
    charge(sparsePairs, 2 * index);
    std::uint64_t maxTagWidth = 0;
    for (const auto &domain : tags.matchDomains())
      maxTagWidth = std::max<std::uint64_t>(maxTagWidth, domain.tagWidthBits);
    const auto distinctTags =
        maxTagWidth < 64 ? std::min(vertices, UINT64_C(1) << maxTagWidth)
                         : vertices;
    const auto tagBytes =
        llvm::divideCeil(maxTagWidth, 64) * sizeof(std::uint64_t);
    const auto saturationEntries =
        llvm::checkedMulUnsigned(vertices, distinctTags);
    if (!saturationEntries)
      return std::nullopt;
    charge(*saturationEntries,
           3 * (sizeof(std::pair<llvm::APInt, PnrIndex>) + tagBytes));
  }
  charge(incidences, 3 * sizeof(SpatialTagVertexRef) + 4 * index);
  charge(vertices, 3 * sizeof(SpatialTagVertexRef) + 4 * index);
  charge(tags.matchDomains().size(),
         8 * sizeof(std::vector<PnrIndex>) + 4 * sizeof(void *));
  charge(origins.size(), 4 * sizeof(std::vector<PnrIndex>) + 4 * index);
  if (!live || !bytes)
    return std::nullopt;
  return SpatialTagUpdateStorageBound{*live, *bytes};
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
      retainedBytes(storage_->stagedColoringCache,
                    storage_->problem &&
                        !storage_->problem->config()
                             .policy()
                             .search.spatialAnnealingOptions());
  for (const auto &net : storage_->stagedNets)
    bytes += retainedBytes(net);
  for (const auto &values : storage_->stagedValues)
    bytes += values.capacity() * sizeof(std::optional<llvm::APInt>);
  return bytes;
}
