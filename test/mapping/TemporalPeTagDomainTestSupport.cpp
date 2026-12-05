#include "TemporalPeTagDomainTestSupport.h"

#include "Fabric/IR/ResourceContractRecord.h"
#include "PnR/SpatialPnrProblem.h"
#include "SpatialSwitchRowPacking.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace loom::test {
namespace {

llvm::Error invalid(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), message);
}

} // namespace

llvm::Error verifyTemporalPeIngressTagDomains(
    const fabric::FinalizedFabricRoot &fabric) {
  const auto domains = fabric.view().physicalTagMatchDomains();
  if (fabric.view().peOccurrences().size() != 1 || domains.size() != 5)
    return invalid("temporal PE did not expose one tag match domain per "
                   "ingress");

  const auto pe = fabric.view().peOccurrences().front();
  const auto owner = fabric::FabricTransportEndpointOwnerRef::of(pe);
  const auto inventoryOwner = fabric::FabricInventoryOwnerRef::of(pe);
  const auto *contract = fabric.view().resourceContract(inventoryOwner);
  if (!contract)
    return invalid("temporal PE has no resource contract");

  std::vector<std::uint64_t> observed;
  std::uint32_t ingressAssignments = 0;
  std::uint32_t writerAssignments = 0;
  for (std::uint64_t ordinal = 0;
       ordinal < fabric.view().transportEndpointCount(owner); ++ordinal) {
    const fabric::FabricTransportEndpointRef endpoint{owner, ordinal};
    const auto domain = fabric.view().transportEndpointTagMatchDomain(endpoint);
    const auto assignment = fabric.view().physicalTagAssignmentPoint(endpoint);
    if (!assignment)
      return invalid("temporal PE tagged endpoint has no assignment pattern");
    if (assignment->pattern.owner.catalog() != inventoryOwner ||
        assignment->pattern.ordinal >= contract->usePatternCount())
      return invalid("temporal PE assignment pattern has the wrong owner");
    const auto assignmentPattern =
        contract->usePattern(::fabric::UsePatternKey(
            assignment->pattern.ordinal));
    if (!assignmentPattern.claims.empty() || assignmentPattern.commit ||
        !assignmentPattern.parameters.empty() ||
        assignmentPattern.sharingAssignments !=
            llvm::ArrayRef<::fabric::UsePatternValueSchema>(
                {::fabric::UsePatternValueSchema::physicalTag(4)}))
      return invalid("temporal PE assignment pattern is not owner-exact");

    if (fabric.view().transportEndpointDirection(endpoint) ==
        fabric::FabricPortDirection::Input) {
      if (assignment->kind !=
          fabric::FabricPhysicalTagAssignmentPointKind::Ingress)
        return invalid("temporal PE ingress acquired a writer assignment");
      ++ingressAssignments;
      if (!domain || *domain >= domains.size())
        return invalid("temporal PE ingress has no tag match domain");
      const auto &record = domains[*domain];
      if (record.kind !=
              fabric::FabricPhysicalTagMatchDomainKind::TemporalPeIngress ||
          record.owner != inventoryOwner || record.ingress != endpoint ||
          record.tagWidthBits != 4)
        return invalid(
            "temporal PE ingress tag match domain changed owner or width");
      observed.push_back(*domain);
    } else {
      if (assignment->kind !=
          fabric::FabricPhysicalTagAssignmentPointKind::Writer)
        return invalid("temporal PE output acquired an ingress assignment");
      ++writerAssignments;
      if (domain)
        return invalid("temporal PE output became a tag match domain");
    }
  }
  if (ingressAssignments != 5 || writerAssignments != 4)
    return invalid("temporal PE assignment-point inventory changed shape");
  llvm::sort(observed);
  if (std::adjacent_find(observed.begin(), observed.end()) != observed.end())
    return invalid("two temporal PE ingresses share a tag match domain");
  return llvm::Error::success();
}

} // namespace loom::test

llvm::Error loom::test::verifyTagScratchAdmission(
    const std::shared_ptr<const pnr::FrozenSpatialPnrProblem> &problemHandle) {
  using namespace pnr;
  using namespace pnr::detail;
  const auto &problem = *problemHandle;

  if (problem.config().policy().search.spatialAnnealingOptions())
    return invalid("tag scratch admission requires the original search policy");
  const auto &routing = problem.routing();
  const auto endpointDomains =
      routing.tagContinuity().endpointMatchDomainOrdinals();
  std::array<PnrIndex, 2> endpoints{getInvalidPnrIndex(), getInvalidPnrIndex()};
  for (auto [endpoint, domain] : llvm::enumerate(endpointDomains)) {
    if (domain == getInvalidPnrIndex())
      continue;
    if (endpoints[0] == getInvalidPnrIndex())
      endpoints[0] = endpoint;
    else if (domain != endpointDomains[endpoints[0]]) {
      endpoints[1] = endpoint;
      break;
    }
  }
  if (endpoints[1] == getInvalidPnrIndex())
    return invalid("tag scratch fixture needs two ingress domains");

  std::array<RouteTreeStateHandle, 3> trees;
  std::array<SpatialTagContinuityProjection, 3> projections;
  for (auto [index, tree] : llvm::enumerate(trees)) {
    auto created = RouteTreeState::create(
        FrozenSpatialRoutingGraphHandle(problemHandle, &routing), 1);
    if (!created)
      return created.takeError();
    tree = std::move(*created);
    if (index != 0) {
      const auto endpoint = endpoints[index - 1];
      RouteTreeTransactionScratch routeScratch;
      auto move = tree->beginTransaction(routeScratch);
      if (!move)
        return move.takeError();
      if (auto error = move->bindSource(endpoint))
        return error;
      if (auto error = move->bindSink(0, endpoint))
        return error;
      if (auto error = move->attachPath(endpoint, {}, 0))
        return error;
      if (auto error = move->commit())
        return error;
    }
    auto continuity = deriveSpatialTagContinuity(*tree);
    if (!continuity)
      return continuity.takeError();
    projections[index] = std::move(*continuity);
  }
  constexpr std::array<PnrIndex, 4> touched{0, 1, 2, 3};
  std::array<const RouteTreeState *, touched.size()> routes;
  std::array<const SpatialTagContinuityProjection *, touched.size()> tags;
  const auto select = [&](std::array<unsigned, touched.size()> state) {
    for (auto [net, tree] : llvm::enumerate(state)) {
      routes[net] = trees[tree].get();
      tags[net] = &projections[tree];
    }
  };
  select({0, 0, 0, 0});
  auto interference = deriveSpatialTagInterference(problem, routes, tags);
  if (!interference)
    return interference.takeError();
  SpatialTagInterferenceUpdateScratch scratch;

  // Independently reproduce the original vector operations for a sequence
  // of rejected probes against an empty committed projection.
  struct DomainDeltaStorage {
    PnrIndex domain;
    std::vector<SpatialTagVertexRef> vertices;
    std::vector<SpatialTagConflictPair> conflicts;
  };
  struct NetDeltaStorage {
    PnrIndex net;
    std::vector<PnrIndex> domains;
    std::vector<SpatialTemporalSwitchSegmentDemand> demands;
  };
  std::vector<DomainDeltaStorage> domainDeltas;
  std::vector<NetDeltaStorage> netDeltas;
  std::vector<PnrIndex> affected, segmentOffsets, conflictOffsets, neighbors;
  std::vector<SpatialTagVertexRef> vertices;
  std::vector<SpatialTagConflictPair> pairs;
  const auto check = [&](std::array<unsigned, touched.size()> state,
                         std::size_t incidences) -> llvm::Error {
    select(state);
    if (auto error = stageSpatialTagInterferenceUpdate(
            problem, routes, tags, touched, *interference, scratch))
      return error;
    if (interference->conflicts().size() != incidences) {
      rollbackSpatialTagInterferenceUpdate(*interference, scratch);
      return invalid("tag scratch fixture produced the wrong incidence count");
    }
    rollbackSpatialTagInterferenceUpdate(*interference, scratch);

    segmentOffsets.clear();
    segmentOffsets.reserve(touched.size() + 1);
    vertices.clear();
    affected.clear();
    std::array<std::vector<SpatialTagVertexRef>, 2> members;
    for (auto [net, tree] : llvm::enumerate(state)) {
      if (tree == 0)
        continue;
      const auto endpoint = endpoints[tree - 1];
      const SpatialTagVertexRef vertex{
          static_cast<PnrIndex>(net),
          SpatialTagContinuityOriginKind::RouteSource, endpoint};
      affected.push_back(endpointDomains[endpoint]);
      vertices.push_back(vertex);
      members[tree - 1].push_back(vertex);
    }
    llvm::sort(affected);
    affected.erase(std::unique(affected.begin(), affected.end()),
                   affected.end());
    domainDeltas.reserve(affected.size());
    netDeltas.reserve(touched.size());
    pairs.clear();
    for (const auto &domain : members) {
      std::vector<SpatialTagConflictPair> local;
      for (auto [left, vertex] : llvm::enumerate(domain))
        for (const auto peer : llvm::ArrayRef(domain).drop_front(left + 1))
          local.push_back({vertex, peer});
      pairs.insert(pairs.end(), local.begin(), local.end());
    }
    conflictOffsets.clear();
    conflictOffsets.reserve(vertices.size() + 1);
    neighbors.resize(incidences);

    const auto expected = (affected.capacity() + segmentOffsets.capacity() +
                           conflictOffsets.capacity() + neighbors.capacity()) *
                              sizeof(PnrIndex) +
                          vertices.capacity() * sizeof(SpatialTagVertexRef) +
                          pairs.capacity() * sizeof(SpatialTagConflictPair) +
                          domainDeltas.capacity() * sizeof(DomainDeltaStorage) +
                          netDeltas.capacity() * sizeof(NetDeltaStorage);
    if (scratch.retainedStorageBytes() != expected)
      return invalid("rejected tag update changed calibrated scratch bytes");

    select({0, 0, 0, 0});
    bool matches = false;
    if (auto error = verifySpatialTagInterference(problem, routes, tags,
                                                  *interference, matches))
      return error;
    if (!matches)
      return invalid("rejected tag update changed the committed interference");
    return llvm::Error::success();
  };
  if (auto error = check({1, 1, 2, 2}, 4))
    return error;
  if (auto error = check({2, 2, 2, 0}, 6))
    return error;
  if (auto error = check({0, 1, 0, 1}, 2))
    return error;
  return check({1, 1, 1, 0}, 6);
}
