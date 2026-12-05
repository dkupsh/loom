#include "SequentialRouting/SequentialRoutingFacts.h"
#include "SpatialTagAssignmentState.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Errc.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <vector>

using namespace loom::pnr;
using namespace loom::pnr::detail;

namespace {

llvm::Error invalid(const llvm::Twine &message) {
  return llvm::createStringError(llvm::errc::invalid_argument,
                                 "invalid Spatial tag assignment: %s",
                                 message.str().c_str());
}

// Domain membership is independent of the marginal rows removed with one
// net. A shared row can cost zero while still coupling every participating net.
void completeTagDomainIncidence(
    const SpatialTagNetState &net,
    llvm::ArrayRef<::loom::fabric::FabricPhysicalTagMatchDomainView> domains,
    std::map<PnrIndex, std::uint64_t> &marginalRows) {
  for (PnrIndex segment = 0; segment < net.values.size(); ++segment)
    for (PnrIndex domain : tagSegmentDomains(net, segment)) {
      std::uint64_t &count = marginalRows[domain];
      if (!net.values[segment] ||
          domains[domain].kind !=
              ::loom::fabric::FabricPhysicalTagMatchDomainKind::
                  TemporalSwitchTable)
        ++count;
    }
}

} // namespace

std::uint64_t loom::pnr::detail::tagDomainConflictCount(
    llvm::ArrayRef<SpatialTagDomainOccupancy> occupancy,
    const SpatialTagInterferenceProjection &interference, PnrIndex domain) {
  assert(domain < occupancy.size());
  std::uint64_t conflicts = 0;
  for (const auto &entry : occupancy[domain])
    for (std::size_t lhs = 0; lhs != entry.second.size(); ++lhs)
      for (std::size_t rhs = lhs + 1; rhs != entry.second.size(); ++rhs)
        conflicts += interference.interferes(domain, entry.second[lhs],
                                             entry.second[rhs]);
  return conflicts;
}

llvm::Expected<SpatialTagAssignmentSummary>
loom::pnr::detail::summarizeTagAssignmentState(
    const SpatialTagAssignmentStateStorage &storage,
    bool includeDomainDetails) {
  SpatialTagAssignmentSummary summary;
  summary.unassignedCount = storage.unassignedCount;
  summary.conflictCount = storage.conflictCount;
  summary.residentCapacityOveruse = storage.residentCapacityOveruse;
  if (!includeDomainDetails)
    return summary;
  summary.domainResidentCounts.reserve(storage.residentCounts.size());
  summary.domainConflictCounts.reserve(storage.occupancy.size());
  for (PnrIndex domain = 0; domain < storage.residentCounts.size(); ++domain) {
    summary.domainResidentCounts.push_back(storage.residentCounts[domain]);
    summary.domainConflictCounts.push_back(tagDomainConflictCount(
        storage.occupancy, storage.interference, domain));
  }

  summary.netDomainUseOffsets.reserve(storage.nets.size() + 1);
  summary.netUnassignedCounts.reserve(storage.nets.size());
  summary.netTagValueOffsets.reserve(storage.nets.size() + 1);
  summary.netDomainUseOffsets.push_back(0);
  summary.netTagValueOffsets.push_back(0);
  std::vector<std::map<PnrIndex, std::uint64_t>> marginalRows(
      storage.nets.size());
  const auto matchDomains =
      storage.problem->routing().tagContinuity().matchDomains();
  for (PnrIndex domain = 0; domain < storage.occupancy.size(); ++domain) {
    if (matchDomains[domain].kind !=
        ::loom::fabric::FabricPhysicalTagMatchDomainKind::TemporalSwitchTable)
      continue;
    for (const auto &entry : storage.occupancy[domain]) {
      std::optional<PnrIndex> soleNet;
      bool shared = false;
      for (const auto &vertex : entry.second) {
        const PnrIndex logicalNet = vertex.logicalNet;
        if (logicalNet >= storage.nets.size())
          return invalid("tag occupancy vertex is outside its logical net");
        if (!soleNet)
          soleNet = logicalNet;
        else if (*soleNet != logicalNet)
          shared = true;
      }
      if (soleNet && !shared)
        ++marginalRows[*soleNet][domain];
    }
  }
  for (PnrIndex logicalNet = 0; logicalNet < storage.nets.size();
       ++logicalNet) {
    const SpatialTagNetState &net = storage.nets[logicalNet];
    summary.netUnassignedCounts.push_back(llvm::count_if(
        net.values, [](const auto &value) { return !value.has_value(); }));
    summary.netTagValues.insert(summary.netTagValues.end(), net.values.begin(),
                                net.values.end());
    completeTagDomainIncidence(net, matchDomains, marginalRows[logicalNet]);
    for (const auto &[domain, count] : marginalRows[logicalNet]) {
      summary.netDomainUseDomains.push_back(domain);
      summary.netDomainMarginalResidentCounts.push_back(count);
    }
    summary.netDomainUseOffsets.push_back(summary.netDomainUseDomains.size());
    summary.netTagValueOffsets.push_back(summary.netTagValues.size());
  }
  return summary;
}

llvm::Expected<SpatialTagAssignmentDelta>
loom::pnr::detail::summarizeTagAssignmentDelta(
    const SpatialTagAssignmentStateStorage &storage,
    llvm::ArrayRef<PnrIndex> logicalNets,
    llvm::ArrayRef<PnrIndex> changedDomains) {
  if (!llvm::is_sorted(logicalNets) ||
      std::adjacent_find(logicalNets.begin(), logicalNets.end()) !=
          logicalNets.end() ||
      !llvm::is_sorted(changedDomains) ||
      std::adjacent_find(changedDomains.begin(), changedDomains.end()) !=
          changedDomains.end())
    return invalid("tag assignment delta inventory is not canonical");

  SpatialTagAssignmentDelta delta;
  delta.unassignedCount = storage.unassignedCount;
  delta.domains.assign(changedDomains.begin(), changedDomains.end());
  delta.logicalNets.assign(logicalNets.begin(), logicalNets.end());
  delta.domainResidentCounts.reserve(changedDomains.size());
  delta.domainConflictCounts.reserve(changedDomains.size());
  for (PnrIndex domain : changedDomains) {
    if (domain >= storage.residentCounts.size() ||
        domain >= storage.occupancy.size())
      return invalid("tag assignment delta domain is out of range");
    delta.domainResidentCounts.push_back(storage.residentCounts[domain]);
    delta.domainConflictCounts.push_back(tagDomainConflictCount(
        storage.occupancy, storage.interference, domain));
  }

  std::vector<std::map<PnrIndex, std::uint64_t>> marginalRows(
      logicalNets.size());
  const auto matchDomains =
      storage.problem->routing().tagContinuity().matchDomains();
  std::vector<PnrIndex> temporalDomains;
  for (PnrIndex logicalNet : logicalNets) {
    if (logicalNet >= storage.nets.size())
      return invalid("tag assignment delta logical net is out of range");
    const auto &net = storage.nets[logicalNet];
    for (PnrIndex segment = 0; segment < net.values.size(); ++segment)
      for (PnrIndex domain : tagSegmentDomains(net, segment)) {
        if (domain >= matchDomains.size())
          return invalid("tag assignment delta use is out of range");
        if (matchDomains[domain].kind ==
            ::loom::fabric::FabricPhysicalTagMatchDomainKind::
                TemporalSwitchTable)
          temporalDomains.push_back(domain);
      }
  }
  llvm::sort(temporalDomains);
  temporalDomains.erase(
      std::unique(temporalDomains.begin(), temporalDomains.end()),
      temporalDomains.end());
  for (PnrIndex domain : temporalDomains)
    for (const auto &entry : storage.occupancy[domain]) {
      std::optional<PnrIndex> soleNet;
      bool shared = false;
      for (const auto &vertex : entry.second) {
        if (!soleNet)
          soleNet = vertex.logicalNet;
        else if (*soleNet != vertex.logicalNet)
          shared = true;
      }
      if (!soleNet || shared)
        continue;
      const auto found = llvm::lower_bound(logicalNets, *soleNet);
      if (found != logicalNets.end() && *found == *soleNet)
        ++marginalRows[found - logicalNets.begin()][domain];
    }

  delta.netDomainUseOffsets.reserve(logicalNets.size() + 1);
  delta.netUnassignedCounts.reserve(logicalNets.size());
  delta.netTagValueOffsets.reserve(logicalNets.size() + 1);
  delta.netDomainUseOffsets.push_back(0);
  delta.netTagValueOffsets.push_back(0);
  for (auto [local, logicalNet] : llvm::enumerate(logicalNets)) {
    const auto &net = storage.nets[logicalNet];
    const std::uint64_t unassigned = llvm::count_if(
        net.values, [](const auto &value) { return !value.has_value(); });
    delta.netUnassignedCounts.push_back(unassigned);
    delta.netTagValues.insert(delta.netTagValues.end(), net.values.begin(),
                              net.values.end());
    completeTagDomainIncidence(net, matchDomains, marginalRows[local]);
    for (const auto &[domain, count] : marginalRows[local]) {
      delta.netDomainUseDomains.push_back(domain);
      delta.netDomainMarginalResidentCounts.push_back(count);
    }
    delta.netDomainUseOffsets.push_back(delta.netDomainUseDomains.size());
    delta.netTagValueOffsets.push_back(delta.netTagValues.size());
  }
  return delta;
}

llvm::ArrayRef<SpatialTagContinuitySegment>
SpatialTagAssignmentState::segments(PnrIndex logicalNet) const {
  assert(logicalNet < storage_->nets.size());
  return storage_->nets[logicalNet].continuity.segments();
}

llvm::ArrayRef<PnrIndex>
SpatialTagAssignmentState::nodeSegments(PnrIndex logicalNet) const {
  assert(logicalNet < storage_->nets.size());
  return storage_->nets[logicalNet].continuity.nodeSegments();
}

llvm::ArrayRef<std::optional<llvm::APInt>>
SpatialTagAssignmentState::values(PnrIndex logicalNet) const {
  assert(logicalNet < storage_->nets.size());
  return storage_->nets[logicalNet].values;
}

llvm::ArrayRef<PnrIndex>
SpatialTagAssignmentState::segmentDomains(PnrIndex logicalNet,
                                          PnrIndex segment) const {
  assert(logicalNet < storage_->nets.size());
  return ::loom::pnr::detail::tagSegmentDomains(storage_->nets[logicalNet],
                                                segment);
}

std::uint64_t SpatialTagAssignmentState::unassignedCount() const {
  return storage_->unassignedCount;
}

std::uint64_t SpatialTagAssignmentState::conflictCount() const {
  return storage_->conflictCount;
}

std::uint64_t SpatialTagAssignmentState::residentCapacityOveruse() const {
  return storage_->residentCapacityOveruse;
}

std::uint64_t
SpatialTagAssignmentState::domainResidentCount(PnrIndex domain) const {
  assert(domain < storage_->residentCounts.size());
  return storage_->residentCounts[domain];
}

std::uint64_t SpatialTagAssignmentState::domainResidentCapacityOveruse(
    PnrIndex domain) const {
  assert(domain < storage_->residentCounts.size());
  const auto matchDomains =
      storage_->problem->routing().tagContinuity().matchDomains();
  assert(domain < matchDomains.size());
  return ::loom::pnr::detail::tagDomainResidentOveruse(
      storage_->residentCounts[domain],
      matchDomains[domain].residentEntryCapacity);
}

std::uint64_t
SpatialTagAssignmentState::domainConflictCount(PnrIndex domain) const {
  const std::uint64_t conflicts = ::loom::pnr::detail::tagDomainConflictCount(
      storage_->occupancy, storage_->interference, domain);
  assert(conflicts <= storage_->conflictCount);
  return conflicts;
}

bool SpatialTagAssignmentState::segmentConflicts(PnrIndex logicalNet,
                                                  PnrIndex segment) const {
  const auto &value = values(logicalNet)[segment];
  if (!value)
    return false;
  const auto &origin = segments(logicalNet)[segment];
  const detail::SpatialTagVertexRef vertex{logicalNet, origin.originKind,
                                           origin.origin};
  for (const auto domain : segmentDomains(logicalNet, segment)) {
    const auto &occupancy = storage_->occupancy[domain];
    const auto found = occupancy.find(*value);
    if (found != occupancy.end() &&
        llvm::any_of(found->second, [&](auto peer) {
          return peer != vertex &&
                 storage_->interference.interferes(vertex, peer);
        }))
      return true;
  }
  return false;
}

bool SpatialTagAssignmentState::domainValueConflicts(
    PnrIndex domain, const llvm::APInt &value) const {
  assert(domain < storage_->occupancy.size());
  const auto found = storage_->occupancy[domain].find(value);
  if (found == storage_->occupancy[domain].end())
    return false;
  for (std::size_t lhs = 0; lhs != found->second.size(); ++lhs)
    for (std::size_t rhs = lhs + 1; rhs != found->second.size(); ++rhs)
      if (storage_->interference.interferes(domain, found->second[lhs],
                                            found->second[rhs]))
        return true;
  return false;
}

llvm::Expected<SpatialTagAssignmentSummary>
SpatialTagAssignmentState::summarizeCurrentState(
    bool includeDomainDetails) const {
  return detail::summarizeTagAssignmentState(*storage_, includeDomainDetails);
}

llvm::Error SpatialTagAssignmentState::captureSequentialFacts(
    detail::SequentialTagFacts &facts) const {
  namespace fabric = ::loom::fabric;
  const auto domains =
      storage_->problem->routing().tagContinuity().matchDomains();
  facts.domains.resize(domains.size());
  using Demand = SpatialTemporalSwitchSegmentDemand;
  std::vector<std::vector<const Demand *>> domainDemands(domains.size());
  for (PnrIndex net = 0; net < storage_->nets.size(); ++net) {
    const auto segments = this->segments(net);
    const auto values = this->values(net);
    for (auto [segment, origin] : llvm::enumerate(segments)) {
      if (!values[segment])
        facts.unassigned.insert({net, origin.originKind, origin.origin});
      for (PnrIndex domain : segmentDomains(net, segment)) {
        auto &nets = facts.domains[domain].logicalNets;
        if (nets.empty() || nets.back() != net)
          nets.push_back(net);
      }
    }
    for (const Demand &demand : storage_->interference.switchDemands(net))
      domainDemands[demand.domain].push_back(&demand);
  }

  std::vector<fabric::FabricTemporalSwitchRouteSignatureView> signatures;
  std::vector<fabric::FabricTemporalSwitchCandidateRouteDemandView> views;
  for (auto [domain, owner] : llvm::enumerate(domains)) {
    auto &fact = facts.domains[domain];
    fact.residentOveruse = domainResidentCapacityOveruse(domain);
    for (auto [group, entry] : llvm::enumerate(storage_->occupancy[domain]))
      for (const auto vertex : entry.second) {
        detail::SequentialTagFacts::TaggedVertex tagged{
            vertex, static_cast<PnrIndex>(group), std::nullopt};
        if (owner.kind ==
            fabric::FabricPhysicalTagMatchDomainKind::TemporalSwitchTable) {
          const auto &interference = storage_->interference;
          const PnrIndex segment =
              interference.vertexOrdinal(vertex) -
              interference.netSegmentOffsets()[vertex.logicalNet];
          const auto demands = interference.switchDemands(vertex.logicalNet);
          const auto key = std::make_pair(domain, std::size_t{segment});
          const auto found = llvm::lower_bound(
              demands, key, [](const Demand &demand, auto target) {
                return std::make_pair(std::size_t{demand.domain},
                                      std::size_t{demand.segment}) < target;
              });
          if (found == demands.end() || found->domain != domain ||
              found->segment != segment)
            return invalid("tag occupancy has no switch row demand");
          tagged.switchDemand = *found;
        }
        fact.taggedVertices.push_back(std::move(tagged));
      }
    llvm::sort(fact.taggedVertices, [](const auto &lhs, const auto &rhs) {
      return lhs.vertex < rhs.vertex;
    });
    if (!owner.residentEntryCapacity || domainDemands[domain].empty())
      continue;
    signatures.clear();
    views.clear();
    std::size_t signatureCount = 0;
    for (const Demand *demand : domainDemands[domain])
      signatureCount += demand->signatures.size();
    signatures.reserve(signatureCount);
    for (const Demand *demand : domainDemands[domain]) {
      const auto begin = signatures.size();
      for (const auto &signature : demand->signatures)
        signatures.push_back(
            {signature.occurrence, signature.input, signature.outputs});
      const auto &value = values(demand->logicalNet)[demand->segment];
      views.push_back(
          {{llvm::ArrayRef(signatures).slice(begin, demand->signatures.size())},
           value ? &*value : nullptr});
    }
    auto rows =
        fabric::projectFabricTemporalSwitchCandidateRouteRowCount(views);
    if (!rows)
      return rows.takeError();
    fact.packedRowOveruse =
        tagDomainResidentOveruse(*rows, owner.residentEntryCapacity);
  }
  return llvm::Error::success();
}

llvm::Expected<SpatialTagAssignmentDelta>
SpatialTagAssignmentState::summarizeCurrentDelta(
    const SpatialTagAssignmentScratch &scratch) const {
  const auto &transaction = *scratch.storage_;
  if (!transaction.active || transaction.problem != storage_->problem)
    return invalid("tag assignment delta has no active transaction");
  return detail::summarizeTagAssignmentDelta(
      *storage_, transaction.synchronizedNets, transaction.changedDomains);
}

llvm::Expected<SpatialTagAssignmentDelta>
SpatialTagAssignmentState::summarizeCurrentDelta(
    llvm::ArrayRef<PnrIndex> logicalNets,
    llvm::ArrayRef<PnrIndex> changedDomains) const {
  return detail::summarizeTagAssignmentDelta(*storage_, logicalNets,
                                             changedDomains);
}

llvm::ArrayRef<PnrIndex> SpatialTagAssignmentState::changedDomains(
    const SpatialTagAssignmentScratch &scratch) const {
  const auto &transaction = *scratch.storage_;
  assert(transaction.active && transaction.problem == storage_->problem);
  return transaction.changedDomains;
}

llvm::ArrayRef<PnrIndex> SpatialTagAssignmentState::changedNets(
    const SpatialTagAssignmentScratch &scratch) const {
  assert(scratch.storage_ && scratch.storage_->problem == storage_->problem &&
         "Physical Tag scratch belongs to another state");
  if (!scratch.storage_->active)
    return {};
  return scratch.storage_->touchedRoutes;
}

llvm::Error loom::pnr::detail::synchronizeIndependentColoringCache(
    SpatialTagAssignmentStateStorage &storage,
    llvm::ArrayRef<SpatialTagValueUpdate> valueUpdates) {
  std::vector<PnrIndex> changedComponents;
  changedComponents.reserve(valueUpdates.size());
  for (const SpatialTagValueUpdate &update : valueUpdates) {
    const SpatialTagNetState &net = storage.nets[update.logicalNet];
    const SpatialTagContinuitySegment &segment =
        net.continuity.segments()[update.segmentOrdinal];
    const ::loom::pnr::detail::SpatialTagColoringVertexIdentity identity{
        update.logicalNet, static_cast<std::uint64_t>(segment.originKind),
        segment.origin};
    bool found = false;
    for (PnrIndex component = 0;
         component < storage.coloringCache.components.size(); ++component) {
      auto &cache = storage.coloringCache.components[component];
      const auto vertex = llvm::find(cache.identities, identity);
      if (vertex == cache.identities.end())
        continue;
      const std::size_t local =
          static_cast<std::size_t>(vertex - cache.identities.begin());
      if (cache.values.size() != cache.identities.size() ||
          local >= cache.values.size())
        return invalid("Physical Tag coloring cache has inconsistent values");
      cache.values[local] = ::fabric::canonicalPhysicalTagValue(update.value);
      changedComponents.push_back(component);
      found = true;
      break;
    }
    if (!found)
      return invalid(
          "route-local Physical Tag segment is absent from its coloring cache");
  }

  llvm::sort(changedComponents);
  changedComponents.erase(
      std::unique(changedComponents.begin(), changedComponents.end()),
      changedComponents.end());
  for (PnrIndex component : changedComponents) {
    auto &cache = storage.coloringCache.components[component];
    const bool indexed = storage.interference.hasConflictIndex();
    if (indexed && !cache.validConflictDimensions())
      return invalid(
          "Physical Tag coloring cache has inconsistent conflict offsets");
    cache.unassignedCount = 0;
    cache.conflictCount = 0;
    for (PnrIndex vertex = 0; vertex < cache.values.size(); ++vertex) {
      if (!cache.values[vertex]) {
        ++cache.unassignedCount;
        continue;
      }
      const auto countConflict = [&](PnrIndex peer) {
        if (peer > vertex && peer < cache.values.size() && cache.values[peer] &&
            ::fabric::comparePhysicalTagValues(*cache.values[vertex],
                                               *cache.values[peer]) == 0)
          ++cache.conflictCount;
      };
      if (indexed) {
        for (PnrIndex peer : cache.neighbors(vertex))
          countConflict(peer);
      } else {
        const auto left = tagColoringVertexRef(cache.identities[vertex]);
        for (PnrIndex peer = vertex + 1; peer < cache.values.size(); ++peer)
          if (storage.interference.interferes(
                  left, tagColoringVertexRef(cache.identities[peer])))
            countConflict(peer);
      }
    }
  }

  std::uint64_t cachedUnassigned = 0;
  std::uint64_t cachedConflicts = 0;
  for (const auto &component : storage.coloringCache.components) {
    if (component.unassignedCount >
            std::numeric_limits<std::uint64_t>::max() - cachedUnassigned ||
        component.conflictCount >
            std::numeric_limits<std::uint64_t>::max() - cachedConflicts)
      return invalid("Physical Tag coloring cache summary exceeds u64");
    cachedUnassigned += component.unassignedCount;
    cachedConflicts += component.conflictCount;
  }
  if (cachedUnassigned != storage.unassignedCount ||
      cachedConflicts != storage.conflictCount)
    return invalid(
        "exact Physical Tag values disagree with the coloring cache summary");
  return llvm::Error::success();
}
