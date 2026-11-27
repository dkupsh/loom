#include "CorrectionObservationInternal.h"

#include "Dataflow/IR/DataflowServiceSchema.h"
#include "Fabric/Identity/FabricRefBytes.h"
#include "PnR/SpatialBindingRelationModel.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <algorithm>
#include <limits>
#include <map>
#include <tuple>

namespace loom::pnr::detail {
namespace {

using Index = CorrectionNodeIndex;
using Context = CorrectionContextOrdinal;
using Member = CorrectionObservationMember;
using Arc = CorrectionArcKind;
using Kind = CorrectionNodeKind;
using Key = std::vector<std::uint8_t>;
using Value = std::pair<Index, Context>;
using Occurrence = loom::fabric::FabricTransportEndpointOwnerRef;

constexpr auto indexMax = std::numeric_limits<Index>::max();
constexpr auto contextMax = std::numeric_limits<Context>::max();

void addPair(CorrectionArcColumns &arcs, Index from, Index to, Arc forward,
             Arc reverse, std::int16_t attr = -1) {
  arcs.append(from, to, forward, attr);
  arcs.append(to, from, reverse, attr);
}

struct Occurrences final {
  explicit Occurrences(const FrozenSpatialPnrProblem &problem,
                       const loom::fabric::FabricArtifactView &fabric) {
    const auto add = [&](auto refs) {
      for (const auto &ref : refs) {
        auto owner = Occurrence::of(ref);
        entries.emplace(canonicalFabricBytes(owner), Entry{owner});
      }
    };
    add(fabric.peOccurrences());
    add(fabric.fuOccurrences());
    add(fabric.memoryOccurrences());
    add(fabric.switchOccurrences());
    add(fabric.fifoOccurrences());
    add(fabric.boundaryOccurrences());
    for (const auto &endpoint : problem.routing().routingEndpoints()) {
      const auto &owner = endpoint.reference.owner;
      entries.emplace(canonicalFabricBytes(owner), Entry{owner});
    }
  }

  template <typename Ref> Index node(Ref ref) const {
    return node(Occurrence::of(ref));
  }

  Index node(const Occurrence &owner) const {
    return entries.find(canonicalFabricBytes(owner))->second.node;
  }

  struct Entry final {
    Occurrence owner;
    Index node = -1;
  };

  std::map<Key, Entry> entries;
};

std::optional<Member>
projectOccurrences(FrozenCorrectionObservation &result,
                   Occurrences &occurrences,
                   const loom::fabric::FabricArtifactView &fabric) {
  using namespace loom::fabric;
  auto &nodes = result.base.nodes;
  std::size_t node = 0;
  for (auto &[key, entry] : occurrences.entries)
    entry.node = node++;
  result.parentPe.assign(occurrences.entries.size(), -1);
  for (const auto &[key, entry] : occurrences.entries) {
    const Index i = entry.node;
    auto kind = Kind::OtherOccurrence;
    std::optional<std::uint64_t> capacity;
    const auto &owner = entry.owner.payload;
    if (const auto *pe = std::get_if<FabricPeOccurrenceRef>(&owner)) {
      kind = fabric.peSchedule(*pe) == ::fabric::Schedule::Temporal
                 ? Kind::TemporalPe
                 : Kind::SpatialPe;
      capacity = fabric.peResidentContextCount(*pe);
    } else if (const auto *fu = std::get_if<FabricFuOccurrenceRef>(&owner)) {
      kind = Kind::FunctionUnit;
      const Index pe = occurrences.node(*fabric.parentPeOf(*fu));
      result.parentPe[i] = pe;
      addPair(result.base.arcs, pe, i, Arc::Contains, Arc::ContainedIn);
    } else if (const auto *memory =
                   std::get_if<FabricMemoryOccurrenceRef>(&owner)) {
      kind = Kind::MemoryEngine;
      capacity = fabric.memorySchedule(*memory) == ::fabric::Schedule::Temporal
                     ? fabric.memoryResidentContextCount(*memory)
                     : fabric.memoryOperationPorts(*memory).size();
    } else if (std::holds_alternative<FabricSwitchOccurrenceRef>(owner)) {
      kind = Kind::Switch;
    } else if (std::holds_alternative<FabricBoundaryOccurrenceRef>(owner)) {
      kind = Kind::BoundaryPort;
    }
    nodes.kind[i] = static_cast<std::int8_t>(kind);
    if (!capacity)
      continue;
    if (*capacity > indexMax)
      return Member::ContextCapacity;
    // The root binding relation enforces the same hard resident capacity.
    nodes.contextCapacity[i] = *capacity;
    nodes.contextOccupied[i] = 0;
    nodes.overuse[i] = 0;
  }
  return std::nullopt;
}

std::optional<Member> projectLinks(FrozenCorrectionObservation &result,
                                   const FrozenSpatialPnrProblem &problem,
                                   const Occurrences &occurrences) {
  const auto &routing = problem.routing();
  auto &nodes = result.base.nodes;
  const auto cells = problem.resources().capacityDimensions();
  const auto claims = routing.routeClaims();
  std::vector<std::uint64_t> usageBound;
  usageBound.reserve(cells.size());
  for (const auto &cell : cells)
    usageBound.push_back(cell.initialOccupancy);
  const auto netCount = problem.transfers().logicalNets().size();
  // Each net activates a distinct claim at most once, even when its tree
  // reaches that claim through several links.
  for (const auto &claim : claims) {
    const auto cell = claim.capacityDimension;
    const std::uint64_t limit = std::uint64_t(cells[cell].capacity) + indexMax;
    const std::uint64_t contribution = std::uint64_t(claim.amount) * netCount;
    if (contribution > limit - usageBound[cell])
      return Member::Overuse;
    usageBound[cell] += contribution;
  }

  std::vector<Index> owners;
  for (const auto &[ordinal, traversal] :
       llvm::enumerate(routing.traversals())) {
    const Index link = result.linkBegin + ordinal;
    nodes.kind[link] = static_cast<std::int8_t>(Kind::RoutingLink);
    nodes.overuse[link] = 0;
    nodes.routePressure[link] = 0;
    std::uint32_t width = 0;
    const auto arcs = routing.traversalArcs().slice(
        routing.traversalArcOffsets()[ordinal],
        routing.traversalArcOffsets()[ordinal + 1] -
            routing.traversalArcOffsets()[ordinal]);
    for (const auto arc : arcs)
      width = std::max(width, routing.routingArcs()[arc].payloadCapacityBits);
    if (width > contextMax)
      return Member::BitWidth;
    nodes.bitWidth[link] = width;

    std::optional<std::uint64_t> headroom;
    for (const auto key : routing.traversalClaimKeys().slice(
             traversal.routeClaimOffset, traversal.routeClaimCount)) {
      const auto &claim = claims[key];
      if (claim.amount == 0)
        continue;
      const auto &cell = cells[claim.capacityDimension];
      const auto maximum =
          (cell.capacity - cell.initialOccupancy) / claim.amount;
      headroom =
          headroom ? std::min(*headroom, std::uint64_t(maximum)) : maximum;
    }
    if (headroom && *headroom > indexMax)
      return Member::RouteHeadroom;

    const auto addEndpoints = [&](PnrIndex offset, PnrIndex count,
                                  bool sources) {
      owners.clear();
      for (const auto endpoint :
           routing.traversalEndpoints().slice(offset, count))
        owners.push_back(occurrences.node(
            routing.routingEndpoints()[endpoint].reference.owner));
      llvm::sort(owners);
      owners.erase(std::unique(owners.begin(), owners.end()), owners.end());
      for (const auto owner : owners)
        addPair(result.base.arcs, sources ? owner : link,
                sources ? link : owner, Arc::FabricForward, Arc::FabricReverse);
    };
    addEndpoints(traversal.sourceOffset, traversal.sourceCount, true);
    addEndpoints(traversal.destinationOffset, traversal.destinationCount,
                 false);
  }
  return std::nullopt;
}

std::optional<CorrectionObservationFailure> failure(Member member) {
  return CorrectionObservationUnrepresentable{member};
}

struct Realizations final {
  const FrozenSpatialPnrProblem &problem;
  const Occurrences &occurrences;
  FrozenCorrectionObservation &result;

  llvm::DenseMap<std::uint64_t, Index> actors =
      llvm::DenseMap<std::uint64_t, Index>();
  std::map<std::vector<Index>, Index> classes = {};

  std::optional<CorrectionObservationFailure>
  storeDomain(Index i, llvm::ArrayRef<Value> domain) {
    auto &nodes = result.base.nodes;
    if (domain.size() > indexMax)
      return failure(Member::DomainSize);
    nodes.domainSize[i] = domain.size();
    const bool movable = domain.size() > 1;
    nodes.movable[i] = movable;
    result.maximumDomain = movable
                               ? std::max(result.maximumDomain, domain.size())
                               : result.maximumDomain;
    std::vector<Index> support;
    for (const auto &[occurrence, context] : domain)
      if (support.empty() || support.back() != occurrence)
        support.push_back(occurrence);

    assert(llvm::is_sorted(domain) && "frozen choice order must be canonical");
    const auto entry = classes.try_emplace(support, classes.size()).first;
    nodes.hardwareClass[i] = entry->second;
    if (!movable)
      return std::nullopt;

    auto &exclusions = result.base.domainExclusions;
    auto existing = domain.begin();
    for (const auto occurrence : support) {
      const auto parent = result.parentPe[occurrence];
      const int begin = parent < 0 ? -1 : 0;
      const int end = parent < 0 ? 0 : nodes.contextCapacity[parent];
      // Check the generated contexts as well as the values in D_s: a
      // restricted-out context still has to fit in the exclusion column.
      if (end > contextMax + 1)
        return failure(Member::DomainExclusions);
      for (int context = begin; context < end; ++context) {
        if (existing != domain.end() &&
            *existing == Value(occurrence, context)) {
          ++existing;
          continue;
        }
        if (exclusions.context.size() == exclusions.context.max_size() ||
            exclusions.anchor.size() == exclusions.anchor.max_size())
          return failure(Member::DomainExclusions);
        exclusions.anchor.push_back(result.anchors);
        exclusions.occurrence.push_back(occurrence);
        exclusions.context.push_back(context);
      }
    }
    assert(existing == domain.end());
    ++result.anchors;
    return std::nullopt;
  }

  template <typename Realization>
  llvm::Expected<std::optional<CorrectionObservationFailure>>
  project(const Realization &view,
          const ::dataflow::CanonicalDataflowProgramView &dataflow,
          SpatialCorrectionAnchor ref, Index i, Kind kind) {
    auto &nodes = result.base.nodes;
    nodes.kind[i] = static_cast<std::int8_t>(kind);
    if (view.actors.size() > indexMax)
      return failure(Member::CoveredOperations);
    nodes.coveredOperations[i] = view.actors.size();
    nodes.fanIn[i] = 0;
    nodes.fanOut[i] = 0;

    const auto table = correctionOperationTable();
    nodes.operation[i] = table.size() - 1;
    std::uint32_t bitWidth = 0;
    for (const auto &selected : view.actors) {
      auto actor = dataflow.resolve(selected.actor);
      if (!actor)
        return actor.takeError();
      actors.try_emplace(selected.actor.entity.value(), i);
      if (view.actors.size() == 1) {
        const auto name = actor->op->getName().getStringRef();
        const auto found = llvm::lower_bound(table.drop_back(), name);
        if (found == table.end() - 1 || *found != name)
          return CorrectionObservationFailure{
              CorrectionOutOfCatalog{ref, name.str()}};
        nodes.operation[i] = found - table.begin();
      }
      const auto addPort = [&](mlir::Type type) -> llvm::Error {
        auto width = dataflow.transportPayloadBitWidth(type);
        if (!width)
          return width.takeError();
        bitWidth = std::max(bitWidth, *width);
        return llvm::Error::success();
      };
      if constexpr (std::is_same_v<Realization,
                                   loom::mapping::TechMemoryRealizationView>) {
        // Tech memory port ordinals are Canonical Service ordinals. The
        // original operation also has a memory-capability operand, which is
        // outside the transport projection.
        auto service =
            ::dataflow::semantics::CanonicalService::forActor(actor->op);
        if (!service)
          return service.takeError();
        for (const auto &port : service->arguments())
          if (auto error = addPort(port.type))
            return std::move(error);
        for (const auto &port : service->results())
          if (auto error = addPort(port.type))
            return std::move(error);
      } else {
        for (const auto type : actor->op->getOperandTypes())
          if (auto error = addPort(type))
            return std::move(error);
        for (const auto type : actor->op->getResultTypes())
          if (auto error = addPort(type))
            return std::move(error);
      }
    }
    if (bitWidth > contextMax)
      return failure(Member::BitWidth);
    if (bitWidth != 0)
      nodes.bitWidth[i] = bitWidth;

    const auto &index = problem.realizations();
    const auto &model = problem.bindingRelations();
    std::vector<Value> domain;
    if (kind == Kind::ComputeRealization) {
      nodes.residentDemand[i] = 1;
      for (const auto &value : model.computeChoices(ref.realization)) {
        const auto &context =
            index.computeInstructionContexts()[value.instructionContext];
        if (context.ordinal > contextMax)
          return failure(Member::CandidateContext);
        domain.emplace_back(result.computePlacementNodes[value.placement],
                            context.ordinal);
      }
    } else {
      // A memory row and a spatial operation port each have one actor owner.
      nodes.residentDemand[i] = view.actors.size();
      for (const auto &value : model.memoryChoices(ref.realization))
        domain.emplace_back(result.memoryPlacementNodes[value.placement], -1);
    }
    return storeDomain(i, domain);
  }

  std::optional<Member> packSupport() {
    auto &bytes = result.base.classSupport;
    const std::size_t stride = (classes.size() + 7) / 8;
    const auto size =
        llvm::checkedMulUnsigned(stride, occurrences.entries.size());
    if (!size || *size > bytes.max_size())
      return Member::ClassSupport;
    bytes.resize(*size);
    for (const auto &[support, hardwareClass] : classes)
      for (const auto node : support)
        bytes[node * stride + hardwareClass / 8] |= 1U << (hardwareClass % 8);
    return std::nullopt;
  }
};

std::optional<Member> projectNets(FrozenCorrectionObservation &result,
                                  const FrozenSpatialPnrProblem &problem,
                                  const Realizations &realizations) {
  const auto &transfers = problem.transfers();
  auto &nodes = result.base.nodes;
  const auto addIncidence = [&](Index net, auto *endpoint, bool producer) {
    if (!endpoint)
      return std::optional<Member>{};
    if (endpoint->ordinal > contextMax)
      return std::optional<Member>{Member::ArcAttribute};
    const auto i =
        realizations.actors.find(endpoint->actor.entity.value())->second;
    addPair(result.base.arcs, producer ? i : net, producer ? net : i,
            Arc::DataflowForward, Arc::DataflowReverse, endpoint->ordinal);
    return std::optional<Member>{};
  };
  std::vector<std::pair<Index, Index>> incidences;
  for (const auto &[ordinal, net] : llvm::enumerate(transfers.logicalNets())) {
    const Index i = result.netBegin + ordinal;
    nodes.kind[i] = static_cast<std::int8_t>(Kind::LogicalNet);
    if (net.payloadWidthBits > contextMax)
      return Member::BitWidth;
    nodes.bitWidth[i] = net.payloadWidthBits;
    if (net.sinkCount > indexMax)
      return Member::Sinks;
    nodes.sinks[i] = net.sinkCount;
    if (const auto *endpoint =
            std::get_if<::dataflow::ActorTokenResultRef>(&net.producer)) {
      if (auto member = addIncidence(i, endpoint, true))
        return member;
      ++nodes.fanOut[realizations.actors.find(endpoint->actor.entity.value())
                         ->second];
    }
    incidences.clear();
    for (const auto &sink :
         transfers.logicalNetSinks().slice(net.sinkOffset, net.sinkCount))
      if (const auto *endpoint =
              std::get_if<::dataflow::ActorTokenOperandRef>(&sink)) {
        if (auto member = addIncidence(i, endpoint, false))
          return member;
        incidences.emplace_back(
            realizations.actors.find(endpoint->actor.entity.value())->second,
            i);
      }
    llvm::sort(incidences);
    for (auto it = incidences.begin(),
              end = std::unique(incidences.begin(), incidences.end());
         it != end; ++it)
      ++nodes.fanIn[it->first];
  }
  return std::nullopt;
}

} // namespace

llvm::Expected<std::shared_ptr<const FrozenCorrectionObservation>>
freezeCorrectionObservation(
    const FrozenSpatialPnrProblem &problem,
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const ::loom::mapping::TechMappingView &techMapping,
    const ::loom::fabric::FabricArtifactView &fabric) {
  auto result = std::make_shared<FrozenCorrectionObservation>();
  const auto reject = [&](CorrectionObservationFailure why)
      -> std::shared_ptr<const FrozenCorrectionObservation> {
    auto rejected = std::make_shared<FrozenCorrectionObservation>();
    rejected->failure = std::move(why);
    return rejected;
  };
  Occurrences occurrences(problem, fabric);
  const auto occurrenceCount = occurrences.entries.size();
  const auto links = problem.routing().traversals().size();
  const auto compute = techMapping.computeRealizations().size();
  const auto memory = techMapping.memoryRealizations().size();
  const auto nets = problem.transfers().logicalNets().size();
  const std::uint64_t nodes =
      std::uint64_t(occurrenceCount) + links + compute + memory + nets;
  if (nodes > std::uint64_t(indexMax) + 1 ||
      nodes > result->base.nodes.coveredOperations.max_size())
    return reject(CorrectionObservationUnrepresentable{Member::NodeIndex});
  if (correctionOperationTable().size() > std::uint64_t(contextMax) + 1)
    return reject(CorrectionObservationUnrepresentable{Member::Operation});
  result->linkBegin = occurrenceCount;
  result->computeBegin = occurrenceCount + links;
  result->memoryBegin = result->computeBegin + compute;
  result->netBegin = result->memoryBegin + memory;

  // A tree contains at most one parent per non-root endpoint. A local
  // transfer uses at most two traversals and replaces the tree for its net.
  const auto endpoints = problem.routing().routingEndpoints().size();
  const auto tree = std::min(links, endpoints == 0 ? 0 : endpoints - 1);
  const auto local = problem.localTransfers().options().empty() ? 0 : 2;
  const std::uint64_t maximumArcs =
      2 * (std::uint64_t(problem.routing().traversalEndpoints().size()) +
           fabric.fuOccurrences().size() + nets +
           problem.transfers().logicalNetSinks().size() + compute + memory) +
      nets * std::max<std::uint64_t>(tree, local);
  if (maximumArcs > result->base.arcs.source.max_size())
    return reject(CorrectionObservationUnrepresentable{Member::Arcs});
  result->maximumArcs = maximumArcs;

  std::apply([&](auto &...column) { (column.assign(nodes, -1), ...); },
             result->base.nodes.columns());
  if (auto member = projectOccurrences(*result, occurrences, fabric))
    return reject(CorrectionObservationUnrepresentable{*member});
  if (auto member = projectLinks(*result, problem, occurrences))
    return reject(CorrectionObservationUnrepresentable{*member});
  for (const auto &placement : problem.realizations().computePlacements())
    result->computePlacementNodes.push_back(occurrences.node(placement.fu));
  for (const auto &placement : problem.realizations().memoryPlacements())
    result->memoryPlacementNodes.push_back(occurrences.node(placement.memory));

  Realizations realizations{problem, occurrences, *result};
  for (const auto &[ordinal, view] :
       llvm::enumerate(techMapping.computeRealizations())) {
    auto projected = realizations.project(
        view, dataflow,
        {SpatialRealizationKind::Compute, static_cast<PnrIndex>(ordinal)},
        result->computeBegin + ordinal, Kind::ComputeRealization);
    if (!projected)
      return projected.takeError();
    if (*projected)
      return reject(std::move(**projected));
  }
  for (const auto &[ordinal, view] :
       llvm::enumerate(techMapping.memoryRealizations())) {
    auto projected = realizations.project(
        view, dataflow,
        {SpatialRealizationKind::Memory, static_cast<PnrIndex>(ordinal)},
        result->memoryBegin + ordinal, Kind::MemoryRealization);
    if (!projected)
      return projected.takeError();
    if (*projected)
      return reject(std::move(**projected));
  }
  if (auto member = realizations.packSupport())
    return reject(CorrectionObservationUnrepresentable{*member});
  if (auto member = projectNets(*result, problem, realizations))
    return reject(CorrectionObservationUnrepresentable{*member});
  return std::shared_ptr<const FrozenCorrectionObservation>(std::move(result));
}

} // namespace loom::pnr::detail
