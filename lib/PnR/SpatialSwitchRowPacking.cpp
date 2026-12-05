#include "SpatialSwitchRowPacking.h"

#include "Fabric/Identity/FabricTemporalSwitchRoute.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <map>
#include <queue>
#include <system_error>
#include <tuple>
#include <vector>

using namespace loom::pnr;
using namespace loom::pnr::detail;

namespace {

std::size_t
retainedSignatureBytes(const SpatialTemporalSwitchInputSignature &signature) {
  return signature.outputs.capacity() * sizeof(::loom::fabric::FabricOrdinal) +
         signature.traversals.capacity() * sizeof(PnrIndex);
}

std::size_t
retainedDemandBytes(const SpatialTemporalSwitchSegmentDemand &demand) {
  std::size_t bytes = demand.signatures.capacity() *
                      sizeof(SpatialTemporalSwitchInputSignature);
  for (const auto &signature : demand.signatures)
    bytes += retainedSignatureBytes(signature);
  return bytes;
}

llvm::Error invalid(const llvm::Twine &message) {
  return llvm::createStringError(
      std::make_error_code(std::errc::invalid_argument),
      "invalid Spatial Temporal switch row demand: " + message);
}

struct DemandKey final {
  PnrIndex domain = 0;
  PnrIndex logicalNet = 0;
  PnrIndex segment = 0;

  friend bool operator<(DemandKey lhs, DemandKey rhs) {
    return std::tie(lhs.domain, lhs.logicalNet, lhs.segment) <
           std::tie(rhs.domain, rhs.logicalNet, rhs.segment);
  }
};

struct SelectedCrosspoint final {
  ::loom::fabric::FabricSwitchOccurrenceRef occurrence;
  ::loom::fabric::FabricOrdinal output = 0;
  PnrIndex traversal = 0;
};

using InputOutputs =
    std::map<::loom::fabric::FabricOrdinal, std::vector<SelectedCrosspoint>>;

llvm::Expected<PnrIndex> checkedIndex(std::size_t value,
                                      llvm::StringRef description) {
  if (value >= getInvalidPnrIndex())
    return invalid(description + " exceeds PnrIndex");
  return static_cast<PnrIndex>(value);
}

llvm::Error appendRouteDemands(const FrozenSpatialPnrProblem &problem,
                               PnrIndex logicalNet, const RouteTreeState &route,
                               const SpatialTagContinuityProjection &continuity,
                               std::map<DemandKey, InputOutputs> &selected) {
  const FrozenSpatialRoutingGraph &routing = problem.routing();
  if (&route.routingGraph() != &routing)
    return invalid("route belongs to another frozen problem");
  if (route.isUnrouted())
    return llvm::Error::success();
  const auto nodes = route.nodeStorage();
  const auto nodeSegments = continuity.nodeSegments();
  if (nodeSegments.size() != nodes.size())
    return invalid("route and continuity node inventories disagree");
  const auto arcs = routing.routingArcs();
  const auto arcSources = routing.arcSources();
  const auto traversals = routing.traversals();
  const auto endpoints = routing.routingEndpoints();
  const auto endpointDomains =
      routing.tagContinuity().endpointMatchDomainOrdinals();
  const auto domains = routing.tagContinuity().matchDomains();
  if (endpointDomains.size() != endpoints.size())
    return invalid("endpoint match-domain index has the wrong width");
  for (auto [slot, node] : llvm::enumerate(nodes)) {
    if (!node.isActive() || node.parentArc == getInvalidPnrIndex())
      continue;
    if (node.parentArc >= arcs.size() || node.parentArc >= arcSources.size())
      return invalid("route node names an absent physical arc");
    const PnrIndex traversal = arcs[node.parentArc].traversal;
    if (traversal >= traversals.size())
      return invalid("route node names an absent physical traversal");
    const auto *payload =
        std::get_if<::loom::fabric::FabricSwitchTraversalPayload>(
            &traversals[traversal].reference.payload);
    if (!payload)
      continue;
    const PnrIndex source = arcSources[node.parentArc];
    if (source >= endpoints.size() || source >= endpointDomains.size())
      return invalid("switch traversal source is out of range");
    const PnrIndex domain = endpointDomains[source];
    if (domain == getInvalidPnrIndex())
      continue;
    if (domain >= domains.size() ||
        domains[domain].kind !=
            ::loom::fabric::FabricPhysicalTagMatchDomainKind::
                TemporalSwitchTable ||
        endpoints[source].reference.owner !=
            ::loom::fabric::FabricTransportEndpointOwnerRef::of(
                payload->owner) ||
        endpoints[source].reference.ordinal != payload->input)
      return invalid("switch traversal disagrees with its match domain");
    const PnrIndex segment = nodeSegments[slot];
    if (segment == getInvalidPnrIndex() ||
        segment >= continuity.segments().size())
      return invalid("Temporal switch traversal has no tag segment");
    selected[{domain, logicalNet, segment}][payload->input].push_back(
        {payload->owner, payload->output, traversal});
  }
  return llvm::Error::success();
}

llvm::Expected<std::vector<SpatialTemporalSwitchSegmentDemand>>
materializeDemands(std::map<DemandKey, InputOutputs> selected) {
  std::vector<SpatialTemporalSwitchSegmentDemand> result;
  result.reserve(selected.size());
  for (auto &[key, inputs] : selected) {
    SpatialTemporalSwitchSegmentDemand demand{
        key.domain, key.logicalNet, key.segment, {}};
    demand.signatures.reserve(inputs.size());
    for (auto &[input, crosspoints] : inputs) {
      llvm::sort(crosspoints, [](const auto &lhs, const auto &rhs) {
        return std::tie(lhs.output, lhs.traversal) <
               std::tie(rhs.output, rhs.traversal);
      });
      if (std::adjacent_find(crosspoints.begin(), crosspoints.end(),
                             [](const auto &lhs, const auto &rhs) {
                               return lhs.output == rhs.output;
                             }) != crosspoints.end())
        return invalid("one segment repeats a switch crosspoint");
      SpatialTemporalSwitchInputSignature signature{
          crosspoints.front().occurrence, input, {}, {}};
      signature.outputs.reserve(crosspoints.size());
      signature.traversals.reserve(crosspoints.size());
      for (const SelectedCrosspoint &crosspoint : crosspoints) {
        if (crosspoint.occurrence != signature.occurrence)
          return invalid("one input signature crosses switch occurrences");
        signature.outputs.push_back(crosspoint.output);
        signature.traversals.push_back(crosspoint.traversal);
      }
      demand.signatures.push_back(std::move(signature));
    }
    std::vector<::loom::fabric::FabricTemporalSwitchRouteSignatureView> views;
    views.reserve(demand.signatures.size());
    for (const SpatialTemporalSwitchInputSignature &signature :
         demand.signatures)
      views.push_back(
          {signature.occurrence, signature.input, signature.outputs});
    if (llvm::Error error =
            ::loom::fabric::validateFabricTemporalSwitchRouteDemand({views}))
      return std::move(error);
    result.push_back(std::move(demand));
  }
  return result;
}

llvm::Error
verifyDemandCoverage(const FrozenSpatialPnrProblem &problem,
                     PnrIndex logicalNet,
                     const SpatialTagContinuityProjection &continuity,
                     const std::map<DemandKey, InputOutputs> &selected) {
  const auto domains = problem.routing().tagContinuity().matchDomains();
  const auto offsets = continuity.segmentDomainOffsets();
  const auto segmentDomains = continuity.segmentDomains();
  std::size_t observed = 0;
  for (PnrIndex segment = 0; segment < continuity.segments().size(); ++segment)
    for (PnrIndex incidence = offsets[segment];
         incidence < offsets[segment + 1]; ++incidence) {
      const PnrIndex domain = segmentDomains[incidence];
      if (domain >= domains.size())
        return invalid("continuity segment names an absent match domain");
      if (domains[domain].kind !=
          ::loom::fabric::FabricPhysicalTagMatchDomainKind::TemporalSwitchTable)
        continue;
      if (selected.find({domain, logicalNet, segment}) == selected.end())
        return invalid("switch-domain incidence has no route signature");
      ++observed;
    }
  const std::size_t selectedForNet =
      llvm::count_if(selected, [&](const auto &entry) {
        return entry.first.logicalNet == logicalNet;
      });
  if (observed != selectedForNet)
    return invalid("switch row demand inventory is not canonical");
  return llvm::Error::success();
}

} // namespace

std::size_t loom::pnr::detail::retainedSpatialTemporalSwitchDemandStorageBytes(
    const std::vector<SpatialTemporalSwitchSegmentDemand> &demands) {
  std::size_t bytes =
      demands.capacity() * sizeof(SpatialTemporalSwitchSegmentDemand);
  for (const auto &demand : demands)
    bytes += retainedDemandBytes(demand);
  return bytes;
}

std::size_t SpatialTemporalSwitchDemandScratch::retainedStorageBytes() const {
  std::size_t bytes =
      retainedSpatialTemporalSwitchDemandStorageBytes(demandPool_) +
      signaturePool_.capacity() * sizeof(SpatialTemporalSwitchInputSignature) +
      vectorPool_.capacity() *
          sizeof(std::vector<SpatialTemporalSwitchSegmentDemand>) +
      crosspoints_.capacity() * sizeof(SpatialTemporalSwitchCrosspoint) +
      views_.capacity() *
          sizeof(::loom::fabric::FabricTemporalSwitchRouteSignatureView);
  for (const auto &signature : signaturePool_)
    bytes += retainedSignatureBytes(signature);
  for (const auto &demands : vectorPool_)
    bytes += retainedSpatialTemporalSwitchDemandStorageBytes(demands);
  return bytes;
}

llvm::ArrayRef<PnrIndex>
SpatialTagInterferenceProjection::conflicts(PnrIndex vertex) const {
  assert(vertex + 1 < conflictOffsets_.size());
  return llvm::ArrayRef(conflicts_)
      .slice(conflictOffsets_[vertex],
             conflictOffsets_[vertex + 1] - conflictOffsets_[vertex]);
}

namespace {

const SpatialTemporalSwitchSegmentDemand *
findSwitchDemand(llvm::ArrayRef<SpatialTemporalSwitchSegmentDemand> demands,
                 PnrIndex domain, PnrIndex segment) {
  const auto key = std::make_pair(domain, segment);
  const auto found = llvm::lower_bound(
      demands, key, [](const auto &demand, const auto target) {
        return std::make_pair(demand.domain, demand.segment) < target;
      });
  return found != demands.end() && found->domain == domain &&
                 found->segment == segment
             ? &*found
             : nullptr;
}

} // namespace

bool SpatialTagInterferenceProjection::inventoryMembersInterfere(
    PnrIndex domain, PnrIndex lhs, PnrIndex rhs) const {
  const auto demand = [&](PnrIndex vertex) {
    const PnrIndex net = vertexRef(vertex).logicalNet;
    return findSwitchDemand(switchDemands(net), domain,
                            vertex - netSegmentOffsets_[net]);
  };
  // Inventory construction verifies that every Temporal member has a demand.
  const auto *left = demand(lhs);
  if (!left)
    return true;
  const auto *right = demand(rhs);
  assert(right);
  return !compatibleSpatialTemporalSwitchDemands(*left, *right);
}

bool SpatialTagInterferenceProjection::interferes(PnrIndex lhs,
                                                  PnrIndex rhs) const {
  if (lhs == rhs || lhs >= vertexRefs_.size() || rhs >= vertexRefs_.size())
    return false;
  if (!hasConflictIndex()) {
    const auto left = vertexRefs_[lhs];
    const auto right = vertexRefs_[rhs];
    const auto &rightDomains = netDomains_[right.logicalNet];
    return llvm::any_of(netDomains_[left.logicalNet], [&](PnrIndex domain) {
      return llvm::binary_search(rightDomains, domain) &&
             interferes(domain, left, right);
    });
  }
  const auto row = conflicts(lhs);
  return std::binary_search(row.begin(), row.end(), rhs);
}

bool SpatialTagInterferenceProjection::interferes(PnrIndex domain, PnrIndex lhs,
                                                  PnrIndex rhs) const {
  if (lhs == rhs || domain >= domainVertices_.size() ||
      lhs >= vertexRefs_.size() || rhs >= vertexRefs_.size())
    return false;
  return interferes(domain, vertexRefs_[lhs], vertexRefs_[rhs]);
}

bool SpatialTagInterferenceProjection::interferes(
    SpatialTagVertexRef lhs, SpatialTagVertexRef rhs) const {
  return interferes(vertexOrdinal(lhs), vertexOrdinal(rhs));
}

bool SpatialTagInterferenceProjection::interferes(
    PnrIndex domain, SpatialTagVertexRef lhs, SpatialTagVertexRef rhs) const {
  if (lhs == rhs || domain >= domainVertices_.size())
    return false;
  const auto members = domainVertices(domain);
  const auto left = llvm::lower_bound(members, std::min(lhs, rhs));
  const auto right = llvm::lower_bound(members, std::max(lhs, rhs));
  if (left == members.end() || !(*left == std::min(lhs, rhs)) ||
      right == members.end() || !(*right == std::max(lhs, rhs)))
    return false;
  if (!hasConflictIndex())
    return inventoryMembersInterfere(domain, vertexOrdinal(lhs),
                                     vertexOrdinal(rhs));
  const std::size_t leftIndex = left - members.begin();
  const std::size_t rightIndex = right - members.begin();
  // Sum the row lengths preceding leftIndex without multiplying by two.
  const std::size_t fullRows = members.size() - 1;
  const std::size_t preceding =
      leftIndex * (fullRows - leftIndex) +
      (leftIndex % 2 == 0 ? leftIndex / 2 * (leftIndex + 1)
                          : leftIndex * ((leftIndex + 1) / 2));
  const std::size_t bit = preceding + rightIndex - leftIndex - 1;
  const auto &words = domainConflicts_[domain];
  return bit / 64 < words.size() && ((words[bit / 64] >> (bit % 64)) & 1);
}

SpatialTagVertexRef
SpatialTagInterferenceProjection::vertexRef(PnrIndex vertex) const {
  assert(vertex < vertexRefs_.size());
  return vertexRefs_[vertex];
}

PnrIndex SpatialTagInterferenceProjection::vertexOrdinal(
    SpatialTagVertexRef vertex) const {
  const auto found = llvm::lower_bound(vertexRefs_, vertex);
  if (found == vertexRefs_.end() || !(*found == vertex))
    return getInvalidPnrIndex();
  return static_cast<PnrIndex>(found - vertexRefs_.begin());
}

std::size_t SpatialTagInterferenceProjection::retainedStorageBytes() const {
  std::size_t bytes =
      netSegmentOffsets_.capacity() * sizeof(PnrIndex) +
      vertexRefs_.capacity() * sizeof(SpatialTagVertexRef) +
      conflictOffsets_.capacity() * sizeof(PnrIndex) +
      conflicts_.capacity() * sizeof(PnrIndex) +
      globalConflicts_.capacity() * sizeof(SpatialTagConflictPair) +
      domainVertices_.capacity() * sizeof(std::vector<SpatialTagVertexRef>) +
      domainConflicts_.capacity() * sizeof(SpatialTagDomainConflicts) +
      netDomains_.capacity() * sizeof(std::vector<PnrIndex>) +
      netSwitchDemands_.capacity() *
          sizeof(std::vector<SpatialTemporalSwitchSegmentDemand>);
  for (const auto &vertices : domainVertices_)
    bytes += vertices.capacity() * sizeof(SpatialTagVertexRef);
  for (const auto &conflicts : domainConflicts_)
    bytes += conflicts.capacity() * sizeof(std::uint64_t);
  for (const auto &domains : netDomains_)
    bytes += domains.capacity() * sizeof(PnrIndex);
  for (const auto &demands : netSwitchDemands_) {
    bytes += demands.capacity() * sizeof(SpatialTemporalSwitchSegmentDemand);
    for (const SpatialTemporalSwitchSegmentDemand &demand : demands) {
      bytes += demand.signatures.capacity() *
               sizeof(SpatialTemporalSwitchInputSignature);
      for (const SpatialTemporalSwitchInputSignature &signature :
           demand.signatures)
        bytes += signature.outputs.capacity() *
                     sizeof(::loom::fabric::FabricOrdinal) +
                 signature.traversals.capacity() * sizeof(PnrIndex);
    }
  }
  return bytes;
}

std::size_t SpatialTagInterferenceUpdateScratch::retainedStorageBytes() const {
  std::size_t bytes =
      demandScratch_.retainedStorageBytes() +
      previousNetSegmentOffsets_.capacity() * sizeof(PnrIndex) +
      previousVertexRefs_.capacity() * sizeof(SpatialTagVertexRef) +
      previousConflictOffsets_.capacity() * sizeof(PnrIndex) +
      previousConflicts_.capacity() * sizeof(PnrIndex) +
      previousGlobalConflicts_.capacity() * sizeof(SpatialTagConflictPair) +
      affectedDomains_.capacity() * sizeof(PnrIndex) +
      domainDeltas_.capacity() * sizeof(DomainDelta) +
      netDemandDeltas_.capacity() * sizeof(NetDemandDelta);
  for (const DomainDelta &delta : domainDeltas_)
    bytes += delta.vertices.capacity() * sizeof(SpatialTagVertexRef) +
             delta.words.capacity() * sizeof(SpatialTagConflictWordEdit);
  for (const NetDemandDelta &delta : netDemandDeltas_) {
    bytes +=
        delta.domains.capacity() * sizeof(PnrIndex) +
        delta.demands.capacity() * sizeof(SpatialTemporalSwitchSegmentDemand);
    for (const SpatialTemporalSwitchSegmentDemand &demand : delta.demands) {
      bytes += demand.signatures.capacity() *
               sizeof(SpatialTemporalSwitchInputSignature);
      for (const SpatialTemporalSwitchInputSignature &signature :
           demand.signatures)
        bytes += signature.outputs.capacity() *
                     sizeof(::loom::fabric::FabricOrdinal) +
                 signature.traversals.capacity() * sizeof(PnrIndex);
    }
  }
  return bytes;
}

bool loom::pnr::detail::compatibleSpatialTemporalSwitchDemands(
    const SpatialTemporalSwitchSegmentDemand &lhs,
    const SpatialTemporalSwitchSegmentDemand &rhs) {
  using SignatureView = ::loom::fabric::FabricTemporalSwitchRouteSignatureView;
  if (lhs.domain != rhs.domain || lhs.signatures.empty() ||
      rhs.signatures.empty())
    return false;
  return llvm::all_of(lhs.signatures, [&](const auto &left) {
    const SignatureView leftView{left.occurrence, left.input, left.outputs};
    return llvm::all_of(rhs.signatures, [&](const auto &right) {
      return ::loom::fabric::compatibleFabricTemporalSwitchRouteSignatures(
          leftView, {right.occurrence, right.input, right.outputs});
    });
  });
}

llvm::Expected<std::vector<SpatialTemporalSwitchSegmentDemand>>
loom::pnr::detail::deriveSpatialTemporalSwitchSegmentDemands(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity) {
  if (routes.size() != problem.transfers().logicalNets().size() ||
      continuity.size() != routes.size())
    return invalid("route and continuity inventories disagree");
  std::map<DemandKey, InputOutputs> selected;
  for (PnrIndex logicalNet = 0; logicalNet < routes.size(); ++logicalNet) {
    const RouteTreeState *route = routes[logicalNet];
    if (!route || !continuity[logicalNet])
      return invalid("route has no tag-continuity projection");
    if (llvm::Error error = appendRouteDemands(
            problem, logicalNet, *route, *continuity[logicalNet], selected))
      return std::move(error);
  }
  for (PnrIndex logicalNet = 0; logicalNet < continuity.size(); ++logicalNet) {
    if (llvm::Error error = verifyDemandCoverage(
            problem, logicalNet, *continuity[logicalNet], selected))
      return std::move(error);
  }
  return materializeDemands(std::move(selected));
}

llvm::Expected<std::vector<SpatialTemporalSwitchSegmentDemand>>
loom::pnr::detail::deriveSpatialTemporalSwitchSegmentDemands(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes) {
  if (routes.size() != problem.transfers().logicalNets().size())
    return invalid("route and continuity inventories disagree");
  // Cold handshake reconstruction needs only the collected switch demands
  // from each net. Reuse the dense continuity indexes for the next route.
  SpatialTagContinuityProjection continuity;
  SpatialTagContinuityScratch scratch;
  std::map<DemandKey, InputOutputs> selected;
  for (auto [logicalNet, route] : llvm::enumerate(routes)) {
    if (!route || &route->routingGraph() != &problem.routing())
      return invalid("route belongs to another frozen problem");
    if (llvm::Error error =
            rebuildSpatialTagContinuityUnchecked(*route, continuity, scratch))
      return std::move(error);
    if (llvm::Error error =
            appendRouteDemands(problem, logicalNet, *route, continuity, selected))
      return std::move(error);
    if (llvm::Error error =
            verifyDemandCoverage(problem, logicalNet, continuity, selected))
      return std::move(error);
  }
  return materializeDemands(std::move(selected));
}

namespace {

using FlatCrosspoint = ::loom::pnr::detail::SpatialTemporalSwitchCrosspoint;

/// Route-node walk shared with appendRouteDemands, collecting into one flat
/// vector instead of nested maps; one sort then linear grouping replaces the
/// per-crosspoint node allocations of the map-based path.
llvm::Error
collectRouteCrosspoints(const FrozenSpatialPnrProblem &problem,
                        const RouteTreeState &route,
                        const SpatialTagContinuityProjection &continuity,
                        std::vector<FlatCrosspoint> &crosspoints) {
  const FrozenSpatialRoutingGraph &routing = problem.routing();
  if (&route.routingGraph() != &routing)
    return invalid("route belongs to another frozen problem");
  if (route.isUnrouted())
    return llvm::Error::success();
  const auto nodes = route.nodeStorage();
  const auto nodeSegments = continuity.nodeSegments();
  if (nodeSegments.size() != nodes.size())
    return invalid("route and continuity node inventories disagree");
  const auto arcs = routing.routingArcs();
  const auto arcSources = routing.arcSources();
  const auto traversals = routing.traversals();
  const auto endpoints = routing.routingEndpoints();
  const auto endpointDomains =
      routing.tagContinuity().endpointMatchDomainOrdinals();
  const auto domains = routing.tagContinuity().matchDomains();
  if (endpointDomains.size() != endpoints.size())
    return invalid("endpoint match-domain index has the wrong width");
  for (auto [slot, node] : llvm::enumerate(nodes)) {
    if (!node.isActive() || node.parentArc == getInvalidPnrIndex())
      continue;
    if (node.parentArc >= arcs.size() || node.parentArc >= arcSources.size())
      return invalid("route node names an absent physical arc");
    const PnrIndex traversal = arcs[node.parentArc].traversal;
    if (traversal >= traversals.size())
      return invalid("route node names an absent physical traversal");
    const auto *payload =
        std::get_if<::loom::fabric::FabricSwitchTraversalPayload>(
            &traversals[traversal].reference.payload);
    if (!payload)
      continue;
    const PnrIndex source = arcSources[node.parentArc];
    if (source >= endpoints.size() || source >= endpointDomains.size())
      return invalid("switch traversal source is out of range");
    const PnrIndex domain = endpointDomains[source];
    if (domain == getInvalidPnrIndex())
      continue;
    if (domain >= domains.size() ||
        domains[domain].kind !=
            ::loom::fabric::FabricPhysicalTagMatchDomainKind::
                TemporalSwitchTable ||
        endpoints[source].reference.owner !=
            ::loom::fabric::FabricTransportEndpointOwnerRef::of(
                payload->owner) ||
        endpoints[source].reference.ordinal != payload->input)
      return invalid("switch traversal disagrees with its match domain");
    const PnrIndex segment = nodeSegments[slot];
    if (segment == getInvalidPnrIndex() ||
        segment >= continuity.segments().size())
      return invalid("Temporal switch traversal has no tag segment");
    crosspoints.push_back({domain, segment, payload->input, payload->output,
                           traversal, payload->owner});
  }
  return llvm::Error::success();
}

} // namespace

void loom::pnr::detail::SpatialTemporalSwitchDemandScratch::recycle(
    std::vector<SpatialTemporalSwitchSegmentDemand> &&demands) {
  if (demands.capacity() == 0)
    return;
  for (SpatialTemporalSwitchSegmentDemand &demand : demands) {
    for (SpatialTemporalSwitchInputSignature &signature : demand.signatures) {
      signature.outputs.clear();
      signature.traversals.clear();
      signaturePool_.push_back(std::move(signature));
    }
    demand.signatures.clear();
    demandPool_.push_back(std::move(demand));
  }
  demands.clear();
  vectorPool_.push_back(std::move(demands));
}

llvm::Expected<std::vector<SpatialTemporalSwitchSegmentDemand>>
loom::pnr::detail::deriveSpatialTemporalSwitchSegmentDemands(
    const FrozenSpatialPnrProblem &problem, PnrIndex logicalNet,
    const RouteTreeState &route,
    const SpatialTagContinuityProjection &continuity,
    SpatialTemporalSwitchDemandScratch &scratch) {
  std::vector<FlatCrosspoint> &crosspoints = scratch.crosspoints_;
  crosspoints.clear();
  if (llvm::Error error =
          collectRouteCrosspoints(problem, route, continuity, crosspoints))
    return std::move(error);
  llvm::sort(crosspoints,
             [](const FlatCrosspoint &lhs, const FlatCrosspoint &rhs) {
               return std::tie(lhs.domain, lhs.segment, lhs.input, lhs.output,
                               lhs.traversal) <
                      std::tie(rhs.domain, rhs.segment, rhs.input, rhs.output,
                               rhs.traversal);
             });
  std::vector<SpatialTemporalSwitchSegmentDemand> result;
  if (!scratch.vectorPool_.empty()) {
    result = std::move(scratch.vectorPool_.back());
    scratch.vectorPool_.pop_back();
    result.clear();
  }
  const auto acquireDemand = [&]() {
    if (scratch.demandPool_.empty())
      return SpatialTemporalSwitchSegmentDemand{};
    SpatialTemporalSwitchSegmentDemand demand =
        std::move(scratch.demandPool_.back());
    scratch.demandPool_.pop_back();
    demand.signatures.clear();
    return demand;
  };
  const auto acquireSignature = [&]() {
    if (scratch.signaturePool_.empty())
      return SpatialTemporalSwitchInputSignature{};
    SpatialTemporalSwitchInputSignature signature =
        std::move(scratch.signaturePool_.back());
    scratch.signaturePool_.pop_back();
    signature.outputs.clear();
    signature.traversals.clear();
    return signature;
  };
  std::vector<::loom::fabric::FabricTemporalSwitchRouteSignatureView> &views =
      scratch.views_;
  for (std::size_t begin = 0; begin < crosspoints.size();) {
    const PnrIndex domain = crosspoints[begin].domain;
    const PnrIndex segment = crosspoints[begin].segment;
    SpatialTemporalSwitchSegmentDemand demand = acquireDemand();
    demand.domain = domain;
    demand.logicalNet = logicalNet;
    demand.segment = segment;
    std::size_t end = begin;
    while (end < crosspoints.size() && crosspoints[end].domain == domain &&
           crosspoints[end].segment == segment) {
      const ::loom::fabric::FabricOrdinal input = crosspoints[end].input;
      SpatialTemporalSwitchInputSignature signature = acquireSignature();
      signature.occurrence = crosspoints[end].occurrence;
      signature.input = input;
      for (; end < crosspoints.size() && crosspoints[end].domain == domain &&
             crosspoints[end].segment == segment &&
             crosspoints[end].input == input;
           ++end) {
        if (!signature.outputs.empty() &&
            signature.outputs.back() == crosspoints[end].output)
          return invalid("one segment repeats a switch crosspoint");
        if (crosspoints[end].occurrence != signature.occurrence)
          return invalid("one input signature crosses switch occurrences");
        signature.outputs.push_back(crosspoints[end].output);
        signature.traversals.push_back(crosspoints[end].traversal);
      }
      demand.signatures.push_back(std::move(signature));
    }
    views.clear();
    views.reserve(demand.signatures.size());
    for (const SpatialTemporalSwitchInputSignature &signature :
         demand.signatures)
      views.push_back(
          {signature.occurrence, signature.input, signature.outputs});
    if (llvm::Error error =
            ::loom::fabric::validateFabricTemporalSwitchRouteDemand({views}))
      return std::move(error);
    result.push_back(std::move(demand));
    begin = end;
  }
  return result;
}

llvm::Expected<std::vector<SpatialTemporalSwitchSegmentDemand>>
loom::pnr::detail::deriveSpatialTemporalSwitchSegmentDemands(
    const FrozenSpatialPnrProblem &problem, PnrIndex logicalNet,
    const RouteTreeState &route,
    const SpatialTagContinuityProjection &continuity) {
  SpatialTemporalSwitchDemandScratch scratch;
  return deriveSpatialTemporalSwitchSegmentDemands(problem, logicalNet, route,
                                                   continuity, scratch);
}

namespace {

struct DomainConflictCursor final {
  llvm::ArrayRef<SpatialTagVertexRef> members;
  std::vector<const SpatialTemporalSwitchSegmentDemand *> switchDemands;
  std::size_t left = 0;
  std::size_t right = 1;

  bool hasNext() const { return left + 1 < members.size(); }
  SpatialTagConflictPair pair() const {
    return {members[left], members[right]};
  }
  bool advance() {
    const auto lhs = left;
    const auto rhs = right;
    if (++right == members.size()) {
      ++left;
      right = left + 1;
    }
    return switchDemands.empty() ||
           !compatibleSpatialTemporalSwitchDemands(*switchDemands[lhs],
                                                   *switchDemands[rhs]);
  }
};

struct PackedDomainPairCursor final {
  llvm::ArrayRef<SpatialTagVertexRef> members;
  llvm::ArrayRef<std::uint64_t> words;
  std::size_t left = 0;
  std::size_t right = 1;
  std::size_t bit = 0;
  SpatialTagConflictPair pair;

  bool advance() {
    while (left + 1 < members.size() && bit / 64 < words.size()) {
      const auto lhs = left;
      const auto rhs = right;
      if (++right == members.size()) {
        ++left;
        right = left + 1;
      }
      const auto current = bit++;
      if ((words[current / 64] >> (current % 64)) & 1) {
        pair = {members[lhs], members[rhs]};
        return true;
      }
    }
    return false;
  }
};

} // namespace

struct loom::pnr::detail::SpatialTagInterferenceBuilder final {
  static llvm::Expected<PnrIndex> segmentOrdinal(
      SpatialTagVertexRef vertex,
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity) {
    if (vertex.logicalNet >= continuity.size() ||
        !continuity[vertex.logicalNet])
      return invalid("tag vertex names an absent logical net");
    const auto segments = continuity[vertex.logicalNet]->segments();
    const auto found = llvm::lower_bound(
        segments, vertex,
        [](const SpatialTagContinuitySegment &segment,
           SpatialTagVertexRef target) {
          return std::tie(segment.originKind, segment.origin) <
                 std::tie(target.originKind, target.origin);
        });
    if (found == segments.end() || found->originKind != vertex.originKind ||
        found->origin != vertex.origin)
      return invalid("tag vertex names an absent continuity segment");
    return static_cast<PnrIndex>(found - segments.begin());
  }

  static llvm::Error rebuildCanonicalInventory(
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
      SpatialTagInterferenceProjection &result) {
    result.netSegmentOffsets_.clear();
    result.vertexRefs_.clear();
    result.netSegmentOffsets_.reserve(continuity.size() + 1);
    result.netSegmentOffsets_.push_back(0);
    for (PnrIndex logicalNet = 0; logicalNet < continuity.size();
         ++logicalNet) {
      const SpatialTagContinuityProjection *net = continuity[logicalNet];
      if (!net)
        return invalid("interference has a null continuity projection");
      const std::size_t end =
          result.vertexRefs_.size() + net->segments().size();
      auto offset = checkedIndex(end, "tag segment inventory");
      if (!offset)
        return offset.takeError();
      for (const SpatialTagContinuitySegment &segment : net->segments())
        result.vertexRefs_.push_back(
            {logicalNet, segment.originKind, segment.origin});
      result.netSegmentOffsets_.push_back(*offset);
    }
    if (!llvm::is_sorted(result.vertexRefs_))
      return invalid("tag vertex inventory is not canonical");
    return llvm::Error::success();
  }

  static const SpatialTemporalSwitchSegmentDemand *findDemand(
      const SpatialTagInterferenceProjection &projection,
      SpatialTagVertexRef vertex, PnrIndex domain,
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity) {
    auto segment = segmentOrdinal(vertex, continuity);
    if (!segment || vertex.logicalNet >= projection.netSwitchDemands_.size()) {
      if (!segment)
        llvm::consumeError(segment.takeError());
      return nullptr;
    }
    return findSwitchDemand(projection.switchDemands(vertex.logicalNet), domain,
                            *segment);
  }

  static llvm::Expected<std::vector<const SpatialTemporalSwitchSegmentDemand *>>
  gatherSwitchDemands(
      const FrozenSpatialPnrProblem &problem, PnrIndex domain,
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
      const SpatialTagInterferenceProjection &projection) {
    std::vector<const SpatialTemporalSwitchSegmentDemand *> demands;
    if (problem.routing().tagContinuity().matchDomains()[domain].kind !=
        ::loom::fabric::FabricPhysicalTagMatchDomainKind::TemporalSwitchTable)
      return demands;
    const auto members = projection.domainVertices(domain);
    demands.reserve(members.size());
    for (auto member : members) {
      const auto *demand = findDemand(projection, member, domain, continuity);
      if (!demand)
        return invalid("switch match-domain member has no row demand");
      demands.push_back(demand);
    }
    return demands;
  }

  static llvm::Expected<SpatialTagInterferenceProjection> deriveInventory(
      const FrozenSpatialPnrProblem &problem,
      llvm::ArrayRef<const RouteTreeState *> routes,
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity);

  static llvm::Error validateInventoryConflicts(
      const FrozenSpatialPnrProblem &problem,
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
      const SpatialTagInterferenceProjection &result) {
    const std::uint64_t pairLimit = (getInvalidPnrIndex() - 1) / 2;
    std::uint64_t remaining = pairLimit;
    bool mayOverflow = false;
    for (auto [domain, members] : llvm::enumerate(result.domainVertices_)) {
      auto demands = gatherSwitchDemands(problem, domain, continuity, result);
      if (!demands)
        return demands.takeError();
      const auto count = members.size();
      if (count < 2)
        continue;
      const auto pairs =
          llvm::checkedMulUnsigned(count / 2, count - (count % 2 == 0));
      if (!pairs)
        return invalid("tag interference domain size overflows");
      mayOverflow |= *pairs > remaining;
      remaining -= std::min<std::uint64_t>(remaining, *pairs);
    }
    if (!mayOverflow)
      return llvm::Error::success();

    // Preserve the indexed graph's incidence limit. When the sum of domain
    // sizes can exceed it, count each pair in its first conflicting domain.
    remaining = pairLimit;
    for (auto [domain, members] : llvm::enumerate(result.domainVertices_)) {
      auto demands = gatherSwitchDemands(problem, domain, continuity, result);
      if (!demands)
        return demands.takeError();
      DomainConflictCursor cursor{members, std::move(*demands)};
      while (cursor.hasNext()) {
        const auto pair = cursor.pair();
        if (!cursor.advance())
          continue;
        const auto &domains = result.netDomains_[pair.lhs.logicalNet];
        const auto earlier = llvm::ArrayRef(domains).take_front(
            llvm::lower_bound(domains, domain) - domains.begin());
        if (llvm::any_of(earlier, [&](PnrIndex peerDomain) {
              return result.interferes(peerDomain, pair.lhs, pair.rhs);
            }))
          continue;
        if (remaining == 0)
          return invalid(
              "tag interference incidence inventory exceeds PnrIndex");
        --remaining;
      }
    }
    return llvm::Error::success();
  }

  static llvm::Error
  verify(const FrozenSpatialPnrProblem &problem,
         llvm::ArrayRef<const RouteTreeState *> routes,
         llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
         const SpatialTagInterferenceProjection &cached, bool &matches);

  static llvm::Expected<DomainConflictCursor> domainCursor(
      const FrozenSpatialPnrProblem &problem, PnrIndex domain,
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
      SpatialTagInterferenceProjection &result) {
    const auto domains = problem.routing().tagContinuity().matchDomains();
    if (domain >= domains.size() || domain >= result.domainVertices_.size() ||
        domain >= result.domainConflicts_.size())
      return invalid("rebuilt tag match domain is out of range");
    auto &members = result.domainVertices_[domain];
    llvm::sort(members);
    members.erase(std::unique(members.begin(), members.end()), members.end());
    auto switchDemands =
        gatherSwitchDemands(problem, domain, continuity, result);
    if (!switchDemands)
      return switchDemands.takeError();
    return DomainConflictCursor{members, std::move(*switchDemands)};
  }

  static llvm::Error rebuildDomainPairs(
      const FrozenSpatialPnrProblem &problem, PnrIndex domain,
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
      SpatialTagInterferenceProjection &result,
      std::vector<SpatialTagConflictWordEdit> *journal = nullptr) {
    auto cursor = domainCursor(problem, domain, continuity, result);
    if (!cursor)
      return cursor.takeError();
    const auto members = cursor->members.size();
    if (members > 1 &&
        !llvm::checkedMulUnsigned(members / 2, members - (members % 2 == 0)))
      return invalid("tag interference domain size overflows");
    auto &words = result.domainConflicts_[domain];
    const auto previousSize = words.size();
    std::size_t lastUsedWord = 0;
    std::size_t wordIndex = 0;
    while (cursor->hasNext()) {
      std::uint64_t word = 0;
      for (unsigned bit = 0; bit < 64 && cursor->hasNext(); ++bit)
        if (cursor->advance())
          word |= std::uint64_t{1} << bit;
      if (journal && wordIndex < previousSize && words[wordIndex] != word)
        journal->push_back({wordIndex, words[wordIndex]});
      if (word != 0) {
        lastUsedWord = wordIndex + 1;
        if (words.size() < lastUsedWord)
          words.resize(lastUsedWord, 0);
      }
      if (wordIndex < words.size())
        words[wordIndex] = word;
      ++wordIndex;
    }
    if (journal)
      for (; wordIndex < previousSize; ++wordIndex)
        if (words[wordIndex] != 0)
          journal->push_back({wordIndex, words[wordIndex]});
    words.resize(lastUsedWord);
    return llvm::Error::success();
  }

  static void collectGlobalPairs(SpatialTagInterferenceProjection &result,
                                 bool appendBeforeDeduplication) {
    auto &pairs = result.globalConflicts_;
    pairs.clear();
    if (appendBeforeDeduplication) {
      // Append each full domain before deduplicating. Insert the exact
      // range size in one operation, then decode directly into those slots.
      for (auto [domain, words] : llvm::enumerate(result.domainConflicts_)) {
        std::size_t count = 0;
        for (const auto word : words)
          count += llvm::popcount(word);
        const auto begin = pairs.size();
        pairs.insert(pairs.end(), count, SpatialTagConflictPair{});
        auto out = pairs.begin() + begin;
        PackedDomainPairCursor cursor{
            result.domainVertices_[domain], words, 0, 1, 0, {}};
        while (cursor.advance())
          *out++ = cursor.pair;
        assert(out == pairs.end());
      }
      llvm::sort(pairs);
      pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
      return;
    }

    // Merge canonical domain streams so a pair shared by several domains
    // occupies one slot even while assembling the union.
    const auto later = [](const auto &lhs, const auto &rhs) {
      return rhs.pair < lhs.pair;
    };
    std::vector<PackedDomainPairCursor> pending;
    pending.reserve(result.domainConflicts_.size());
    for (auto [domain, words] : llvm::enumerate(result.domainConflicts_)) {
      PackedDomainPairCursor cursor{
          result.domainVertices_[domain], words, 0, 1, 0, {}};
      if (cursor.advance())
        pending.push_back(cursor);
    }
    std::priority_queue queue(later, std::move(pending));
    while (!queue.empty()) {
      auto cursor = queue.top();
      queue.pop();
      if (pairs.empty() || !(pairs.back() == cursor.pair))
        pairs.push_back(cursor.pair);
      if (cursor.advance())
        queue.push(cursor);
    }
  }

  static llvm::Error rebuildGlobal(const FrozenSpatialPnrProblem &problem,
                                   SpatialTagInterferenceProjection &result) {
    collectGlobalPairs(
        result, !problem.config().policy().search.spatialAnnealingOptions());
    const auto &pairs = result.globalConflicts_;

    // Count degrees and then use the row starts as insertion cursors.
    auto &offsets = result.conflictOffsets_;
    offsets.clear();
    offsets.reserve(result.vertexRefs_.size() + 1);
    offsets.resize(result.vertexRefs_.size() + 1, 0);
    for (const SpatialTagConflictPair &pair : pairs) {
      const PnrIndex lhs = result.vertexOrdinal(pair.lhs);
      const PnrIndex rhs = result.vertexOrdinal(pair.rhs);
      if (lhs == getInvalidPnrIndex() || rhs == getInvalidPnrIndex() ||
          lhs == rhs)
        return invalid("tag conflict names an absent canonical vertex");
      ++offsets[lhs];
      ++offsets[rhs];
    }
    std::size_t total = 0;
    for (auto &cursor : llvm::MutableArrayRef(offsets).drop_back()) {
      const PnrIndex degree = cursor;
      cursor = static_cast<PnrIndex>(total);
      if (degree > std::numeric_limits<std::size_t>::max() - total)
        return invalid("tag interference incidence size overflows");
      total += degree;
      auto offset = checkedIndex(total, "tag interference incidence inventory");
      if (!offset)
        return offset.takeError();
    }
    offsets.back() = static_cast<PnrIndex>(total);
    result.conflicts_.resize(total);
    for (const SpatialTagConflictPair &pair : result.globalConflicts_) {
      const PnrIndex lhs = result.vertexOrdinal(pair.lhs);
      const PnrIndex rhs = result.vertexOrdinal(pair.rhs);
      result.conflicts_[offsets[lhs]++] = rhs;
      result.conflicts_[offsets[rhs]++] = lhs;
    }
    // Canonical pair order emits lower neighbors first and then higher
    // neighbors, sorted within each group. Shift row ends back to starts.
    std::move_backward(offsets.begin(), offsets.end() - 1, offsets.end());
    offsets.front() = 0;
    return llvm::Error::success();
  }
};

llvm::Expected<SpatialTagInterferenceProjection>
SpatialTagInterferenceBuilder::deriveInventory(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity) {
  if (routes.size() != continuity.size())
    return invalid("interference route and continuity inventories disagree");
  SpatialTagInterferenceProjection result;
  if (llvm::Error error =
          SpatialTagInterferenceBuilder::rebuildCanonicalInventory(continuity,
                                                                   result))
    return std::move(error);
  const auto domains = problem.routing().tagContinuity().matchDomains();
  result.domainVertices_.resize(domains.size());
  result.netDomains_.resize(continuity.size());
  result.netSwitchDemands_.resize(continuity.size());
  for (PnrIndex logicalNet = 0; logicalNet < continuity.size(); ++logicalNet) {
    if (!routes[logicalNet])
      return invalid("interference has a null route");
    auto demands = deriveSpatialTemporalSwitchSegmentDemands(
        problem, logicalNet, *routes[logicalNet], *continuity[logicalNet]);
    if (!demands)
      return demands.takeError();
    result.netSwitchDemands_[logicalNet] = std::move(*demands);
    const auto offsets = continuity[logicalNet]->segmentDomainOffsets();
    const auto localDomains = continuity[logicalNet]->segmentDomains();
    result.netDomains_[logicalNet].assign(localDomains.begin(),
                                          localDomains.end());
    llvm::sort(result.netDomains_[logicalNet]);
    result.netDomains_[logicalNet].erase(
        std::unique(result.netDomains_[logicalNet].begin(),
                    result.netDomains_[logicalNet].end()),
        result.netDomains_[logicalNet].end());
    for (PnrIndex segment = 0;
         segment < continuity[logicalNet]->segments().size(); ++segment) {
      const SpatialTagVertexRef vertex =
          result.vertexRefs_[result.netSegmentOffsets_[logicalNet] + segment];
      for (PnrIndex incidence = offsets[segment];
           incidence < offsets[segment + 1]; ++incidence) {
        const PnrIndex domain = localDomains[incidence];
        if (domain >= result.domainVertices_.size())
          return invalid("tag segment names an absent match domain");
        result.domainVertices_[domain].push_back(vertex);
      }
    }
  }
  for (auto &members : result.domainVertices_) {
    llvm::sort(members);
    members.erase(std::unique(members.begin(), members.end()), members.end());
  }
  return result;
}

llvm::Expected<SpatialTagInterferenceProjection>
loom::pnr::detail::deriveSpatialTagInterference(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
    SpatialTagInterferenceStorage storage) {
  auto result = SpatialTagInterferenceBuilder::deriveInventory(problem, routes,
                                                               continuity);
  if (!result)
    return result.takeError();
  if (storage == SpatialTagInterferenceStorage::Inventory) {
    if (llvm::Error error =
            SpatialTagInterferenceBuilder::validateInventoryConflicts(
                problem, continuity, *result))
      return error;
    return result;
  }
  result->domainConflicts_.resize(result->domainVertices_.size());
  for (PnrIndex domain = 0; domain < result->domainVertices_.size(); ++domain)
    if (llvm::Error error = SpatialTagInterferenceBuilder::rebuildDomainPairs(
            problem, domain, continuity, *result))
      return error;
  if (llvm::Error error =
          SpatialTagInterferenceBuilder::rebuildGlobal(problem, *result))
    return error;
  return result;
}

llvm::Error SpatialTagInterferenceBuilder::verify(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
    const SpatialTagInterferenceProjection &cached, bool &matches) {
  auto expected = deriveInventory(problem, routes, continuity);
  if (!expected)
    return expected.takeError();

  matches = expected->netSegmentOffsets_ == cached.netSegmentOffsets_ &&
            expected->vertexRefs_ == cached.vertexRefs_ &&
            expected->domainVertices_ == cached.domainVertices_ &&
            expected->netDomains_ == cached.netDomains_ &&
            expected->netSwitchDemands_ == cached.netSwitchDemands_;
  if (!cached.hasConflictIndex()) {
    matches &= cached.domainConflicts_.empty() && cached.conflicts_.empty() &&
               cached.globalConflicts_.empty();
    return validateInventoryConflicts(problem, continuity, *expected);
  }
  matches &= expected->domainVertices_.size() == cached.domainConflicts_.size();

  // Stream each domain in canonical order, and merge the streams to verify
  // the global union and symmetric CSR using only one cursor per domain and
  // one cursor per vertex. A pair shared by multiple domains is checked in
  // each domain but consumes only one edge in the union.
  struct PendingPair final {
    SpatialTagConflictPair pair;
    std::size_t domain;
  };
  const auto later = [](const PendingPair &left, const PendingPair &right) {
    return right.pair < left.pair;
  };
  const std::size_t domains = expected->domainVertices_.size();
  std::vector<PendingPair> pending;
  pending.reserve(domains);
  struct CheckCursor final {
    DomainConflictCursor expected;
    llvm::ArrayRef<std::uint64_t> cached;
    std::size_t bit = 0;

    std::optional<SpatialTagConflictPair> next(bool &matches) {
      while (expected.hasNext()) {
        const auto pair = expected.pair();
        const bool conflict = expected.advance();
        const bool cachedConflict =
            bit / 64 < cached.size() && ((cached[bit / 64] >> (bit % 64)) & 1);
        ++bit;
        matches &= conflict == cachedConflict;
        if (conflict)
          return pair;
      }
      matches &= cached.size() <= llvm::divideCeil(bit, 64) &&
                 (cached.empty() || cached.back() != 0);
      if (bit % 64 != 0 && cached.size() == llvm::divideCeil(bit, 64))
        matches &= (cached.back() >> (bit % 64)) == 0;
      return std::nullopt;
    }
  };
  std::vector<CheckCursor> cursors;
  cursors.reserve(domains);
  for (PnrIndex domain = 0; domain < domains; ++domain) {
    auto demands = gatherSwitchDemands(problem, domain, continuity, *expected);
    if (!demands)
      return demands.takeError();
    const llvm::ArrayRef<std::uint64_t> cachedRow =
        domain < cached.domainConflicts_.size()
            ? llvm::ArrayRef(cached.domainConflicts_[domain])
            : llvm::ArrayRef<std::uint64_t>{};
    cursors.push_back(
        {{expected->domainVertices_[domain], std::move(*demands)}, cachedRow});
    if (auto pair = cursors.back().next(matches))
      pending.push_back({*pair, domain});
  }
  std::priority_queue queue(later, std::move(pending));
  std::vector<PnrIndex> checked(expected->vertexRefs_.size(), 0);
  const auto offsets = cached.conflictOffsets();
  const auto neighbors = cached.conflicts();
  const auto checkNeighbor = [&](PnrIndex vertex, PnrIndex neighbor) {
    if (vertex + 1 < offsets.size()) {
      const auto position =
          llvm::checkedAddUnsigned(offsets[vertex], checked[vertex]);
      matches &= position && *position < offsets[vertex + 1] &&
                 *position < neighbors.size() &&
                 neighbors[*position] == neighbor;
    } else {
      matches = false;
    }
    ++checked[vertex];
  };

  std::optional<SpatialTagConflictPair> previous;
  std::size_t uniquePairs = 0;
  while (!queue.empty()) {
    const auto [pair, domain] = queue.top();
    queue.pop();
    if (auto next = cursors[domain].next(matches))
      queue.push({*next, domain});
    if (previous && *previous == pair)
      continue;
    previous = pair;
    matches &= uniquePairs < cached.globalConflicts_.size() &&
               cached.globalConflicts_[uniquePairs] == pair;
    ++uniquePairs;
    const PnrIndex lhs = expected->vertexOrdinal(pair.lhs);
    const PnrIndex rhs = expected->vertexOrdinal(pair.rhs);
    if (lhs == getInvalidPnrIndex() || rhs == getInvalidPnrIndex() ||
        lhs == rhs)
      return invalid("tag conflict names an absent canonical vertex");
    checkNeighbor(lhs, rhs);
    checkNeighbor(rhs, lhs);
  }
  matches &= uniquePairs == cached.globalConflicts_.size();
  matches &= offsets.size() == checked.size() + 1 && offsets.front() == 0;
  std::size_t total = 0;
  for (auto [vertex, degree] : llvm::enumerate(checked)) {
    if (degree > std::numeric_limits<std::size_t>::max() - total)
      return invalid("tag interference incidence size overflows");
    total += degree;
    auto offset = checkedIndex(total, "tag interference incidence inventory");
    if (!offset)
      return offset.takeError();
    matches &= vertex + 1 < offsets.size() && offsets[vertex + 1] == *offset;
  }
  matches &= total == neighbors.size();
  return llvm::Error::success();
}

llvm::Error loom::pnr::detail::verifySpatialTagInterference(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
    const SpatialTagInterferenceProjection &cached, bool &matches) {
  return SpatialTagInterferenceBuilder::verify(problem, routes, continuity,
                                               cached, matches);
}

llvm::Error loom::pnr::detail::stageSpatialTagInterferenceUpdate(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
    llvm::ArrayRef<PnrIndex> touchedLogicalNets,
    SpatialTagInterferenceProjection &projection,
    SpatialTagInterferenceUpdateScratch &scratch) {
  if (scratch.active_)
    return invalid("tag interference update is already active");
  if (routes.size() != continuity.size() ||
      projection.netDomains_.size() != continuity.size() ||
      projection.netSwitchDemands_.size() != continuity.size())
    return invalid("tag interference update inventories disagree");
  std::vector<PnrIndex> touched(touchedLogicalNets.begin(),
                                touchedLogicalNets.end());
  llvm::sort(touched);
  touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
  for (PnrIndex logicalNet : touched)
    if (logicalNet >= routes.size() || !routes[logicalNet] ||
        !continuity[logicalNet])
      return invalid("tag interference update names an absent logical net");

  scratch.affectedDomains_.clear();
  for (PnrIndex logicalNet : touched) {
    scratch.affectedDomains_.insert(scratch.affectedDomains_.end(),
                                    projection.netDomains_[logicalNet].begin(),
                                    projection.netDomains_[logicalNet].end());
    for (PnrIndex domain : continuity[logicalNet]->segmentDomains())
      scratch.affectedDomains_.push_back(domain);
  }
  llvm::sort(scratch.affectedDomains_);
  scratch.affectedDomains_.erase(std::unique(scratch.affectedDomains_.begin(),
                                             scratch.affectedDomains_.end()),
                                 scratch.affectedDomains_.end());

  scratch.active_ = true;
  std::swap(scratch.previousNetSegmentOffsets_, projection.netSegmentOffsets_);
  std::swap(scratch.previousVertexRefs_, projection.vertexRefs_);
  std::swap(scratch.previousConflictOffsets_, projection.conflictOffsets_);
  std::swap(scratch.previousConflicts_, projection.conflicts_);
  std::swap(scratch.previousGlobalConflicts_, projection.globalConflicts_);
  const auto fail = [&](llvm::Error error) {
    rollbackSpatialTagInterferenceUpdate(projection, scratch);
    return error;
  };

  scratch.netDemandDeltas_.clear();
  scratch.netDemandDeltas_.reserve(touched.size());
  for (PnrIndex logicalNet : touched) {
    scratch.netDemandDeltas_.push_back({logicalNet, {}, {}});
    auto &delta = scratch.netDemandDeltas_.back();
    std::swap(delta.domains, projection.netDomains_[logicalNet]);
    projection.netDomains_[logicalNet].assign(
        continuity[logicalNet]->segmentDomains().begin(),
        continuity[logicalNet]->segmentDomains().end());
    llvm::sort(projection.netDomains_[logicalNet]);
    projection.netDomains_[logicalNet].erase(
        std::unique(projection.netDomains_[logicalNet].begin(),
                    projection.netDomains_[logicalNet].end()),
        projection.netDomains_[logicalNet].end());
    std::swap(delta.demands, projection.netSwitchDemands_[logicalNet]);
    auto demands = deriveSpatialTemporalSwitchSegmentDemands(
        problem, logicalNet, *routes[logicalNet], *continuity[logicalNet],
        scratch.demandScratch_);
    if (!demands)
      return fail(demands.takeError());
    projection.netSwitchDemands_[logicalNet] = std::move(*demands);
  }

  scratch.domainDeltas_.clear();
  scratch.domainDeltas_.reserve(scratch.affectedDomains_.size());
  for (PnrIndex domain : scratch.affectedDomains_) {
    if (domain >= projection.domainVertices_.size() ||
        domain >= projection.domainConflicts_.size())
      return fail(invalid("tag interference update domain is out of range"));
    scratch.domainDeltas_.push_back(
        {projection.domainConflicts_[domain].size(), {}, {}});
    auto &delta = scratch.domainDeltas_.back();
    std::swap(delta.vertices, projection.domainVertices_[domain]);
    auto &members = projection.domainVertices_[domain];
    for (SpatialTagVertexRef vertex : delta.vertices)
      if (!std::binary_search(touched.begin(), touched.end(),
                              vertex.logicalNet))
        members.push_back(vertex);
    for (PnrIndex logicalNet : touched) {
      const auto offsets = continuity[logicalNet]->segmentDomainOffsets();
      const auto localDomains = continuity[logicalNet]->segmentDomains();
      const auto segments = continuity[logicalNet]->segments();
      for (PnrIndex segment = 0; segment < segments.size(); ++segment)
        if (std::binary_search(localDomains.begin() + offsets[segment],
                               localDomains.begin() + offsets[segment + 1],
                               domain))
          members.push_back({logicalNet, segments[segment].originKind,
                             segments[segment].origin});
    }
  }
  if (llvm::Error error =
          SpatialTagInterferenceBuilder::rebuildCanonicalInventory(continuity,
                                                                   projection))
    return fail(std::move(error));
  for (auto [index, delta] : llvm::enumerate(scratch.domainDeltas_))
    if (llvm::Error error = SpatialTagInterferenceBuilder::rebuildDomainPairs(
            problem, scratch.affectedDomains_[index], continuity, projection,
            &delta.words))
      return fail(std::move(error));
  if (llvm::Error error =
          SpatialTagInterferenceBuilder::rebuildGlobal(problem, projection))
    return fail(std::move(error));
  return llvm::Error::success();
}

void loom::pnr::detail::commitSpatialTagInterferenceUpdate(
    SpatialTagInterferenceUpdateScratch &scratch) noexcept {
  if (!scratch.active_)
    return;
  scratch.active_ = false;
  scratch.previousNetSegmentOffsets_.clear();
  scratch.previousVertexRefs_.clear();
  scratch.previousConflictOffsets_.clear();
  scratch.previousConflicts_.clear();
  scratch.previousGlobalConflicts_.clear();
  scratch.affectedDomains_.clear();
  scratch.domainDeltas_.clear();
  for (auto &delta : scratch.netDemandDeltas_)
    scratch.demandScratch_.recycle(std::move(delta.demands));
  scratch.netDemandDeltas_.clear();
}

void loom::pnr::detail::rollbackSpatialTagInterferenceUpdate(
    SpatialTagInterferenceProjection &projection,
    SpatialTagInterferenceUpdateScratch &scratch) noexcept {
  if (!scratch.active_)
    return;
  for (auto &delta : scratch.netDemandDeltas_)
    std::swap(delta.domains, projection.netDomains_[delta.logicalNet]);
  for (auto &delta : scratch.netDemandDeltas_)
    std::swap(delta.demands, projection.netSwitchDemands_[delta.logicalNet]);
  for (auto [index, delta] : llvm::enumerate(scratch.domainDeltas_)) {
    const auto domain = scratch.affectedDomains_[index];
    std::swap(delta.vertices, projection.domainVertices_[domain]);
    auto &words = projection.domainConflicts_[domain];
    words.resize(delta.previousWordCount, 0);
    for (const auto &word : delta.words)
      words[word.index] = word.previous;
  }
  // Preserve the rejected vector sizes. A later probe can grow those
  // vectors, and their actual capacities enter restart admission.
  std::swap(scratch.previousNetSegmentOffsets_, projection.netSegmentOffsets_);
  std::swap(scratch.previousVertexRefs_, projection.vertexRefs_);
  std::swap(scratch.previousConflictOffsets_, projection.conflictOffsets_);
  std::swap(scratch.previousConflicts_, projection.conflicts_);
  std::swap(scratch.previousGlobalConflicts_, projection.globalConflicts_);
  scratch.active_ = false;
  scratch.affectedDomains_.clear();
  scratch.domainDeltas_.clear();
  scratch.netDemandDeltas_.clear();
}
