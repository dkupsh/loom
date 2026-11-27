#include "CorrectionObservationInternal.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <cmath>

namespace loom::pnr {
namespace {

using Index = CorrectionNodeIndex;
using Arc = CorrectionArcKind;
using Tag = CorrectionTagState;

std::array<bool, mappingMeasureKindCount>
orderedMeasures(const FrozenSpatialPnrProblem &problem) {
  const auto &config = problem.config();
  const auto &catalogs = config.selectedObjectiveCatalogs();
  const auto &ordering =
      catalogs.totalOrderings[config.policy()
                                  .objectiveSelection.selectedTotalOrdering];
  std::array<bool, mappingMeasureKindCount> mask{};
  for (const auto index : ordering.weightedLevels)
    for (const auto &term : catalogs.weightedLevels[index].terms)
      if (const auto *source =
              std::get_if<ResolvedMappingMeasureObjectiveSource>(
                  &catalogs.dimensions[term.dimension].source))
        mask[source->ordinal] = true;
  return mask;
}

float countFraction(std::uint64_t value, std::size_t anchors) {
  if (!value)
    return 0;
  const auto wide = static_cast<long double>(value);
  return wide / (wide + anchors);
}

float remainingFraction(std::uint64_t limit, std::uint64_t used) {
  assert(limit > 0 && used <= limit);
  return static_cast<long double>(limit - used) / limit;
}

Tag tagState(const SpatialCandidateState &candidate, PnrIndex net) {
  auto state = Tag::Untagged;
  const auto tags = candidate.tagValues(net);
  for (const auto &[segment, facts] :
       llvm::enumerate(candidate.tagSegments(net))) {
    if (facts.tagWidthBits == 0)
      continue;
    if (candidate.tagSegmentConflicts(net, segment))
      return Tag::Conflicting;
    if (!tags[segment])
      state = Tag::Unassigned;
    else if (state == Tag::Untagged)
      state = Tag::Assigned;
  }
  return state;
}

void projectPlacement(CorrectionObservation &observation, Index realization,
                      Index occurrence, Index resident,
                      CorrectionContextOrdinal context) {
  auto &nodes = observation.nodes;
  nodes.bound[realization] = 1;
  nodes.contextOccupied[resident] += nodes.residentDemand[realization];
  observation.arcs.append(realization, occurrence, Arc::PlacedOn, context);
  observation.arcs.append(occurrence, realization, Arc::Hosts, context);
}

void projectBindings(CorrectionObservation &observation,
                     const detail::FrozenCorrectionObservation &frozen,
                     const SpatialCandidateState &candidate) {
  const auto contexts =
      candidate.problem().realizations().computeInstructionContexts();
  auto &nodes = observation.nodes;
  for (const auto &[ordinal, binding] :
       llvm::enumerate(candidate.computeBindingSelections())) {
    const Index realization = frozen.computeBegin + ordinal;
    nodes.bound[realization] = 0;
    if (binding.placement == getInvalidPnrIndex())
      continue;
    const Index fu = frozen.computePlacementNodes[binding.placement];
    projectPlacement(observation, realization, fu, frozen.parentPe[fu],
                     contexts[binding.instructionContext].ordinal);
  }
  for (PnrIndex ordinal = 0;
       ordinal < candidate.problem().realizations().memoryRealizations().size();
       ++ordinal) {
    const Index realization = frozen.memoryBegin + ordinal;
    const auto binding = candidate.memoryBinding(ordinal);
    nodes.bound[realization] = 0;
    if (binding.placement == getInvalidPnrIndex())
      continue;
    const Index memory = frozen.memoryPlacementNodes[binding.placement];
    projectPlacement(observation, realization, memory, memory, -1);
  }
  for (std::size_t i = 0; i < frozen.linkBegin; ++i)
    if (nodes.contextCapacity[i] >= 0)
      nodes.overuse[i] =
          std::max(0, nodes.contextOccupied[i] - nodes.contextCapacity[i]);
}

void projectRoutes(CorrectionObservation &observation,
                   const detail::FrozenCorrectionObservation &frozen,
                   const SpatialCandidateState &candidate) {
  const auto &problem = candidate.problem();
  const auto &routing = problem.routing();
  const auto arcs = routing.routingArcs();
  auto &nodes = observation.nodes;
  std::vector<PnrIndex> selected;
  for (const auto &[ordinal, net] :
       llvm::enumerate(problem.transfers().logicalNets())) {
    const Index i = frozen.netBegin + ordinal;
    nodes.tagState[i] = static_cast<std::int8_t>(tagState(candidate, ordinal));
    nodes.unroutedSinks[i] = 0;
    const auto local = candidate.registerFifoTransfer(ordinal);
    selected.clear();
    if (local != getInvalidPnrIndex()) {
      const auto &transfer = problem.localTransfers().options()[local];
      selected.push_back(transfer.writeTraversal);
      selected.push_back(transfer.readTraversal);
    } else {
      const auto &tree = candidate.routeTree(ordinal);
      for (PnrIndex sink = 0; sink < net.sinkCount; ++sink)
        if (candidate.sinkReady(ordinal, sink) && !tree.sinkEndpoint(sink))
          ++nodes.unroutedSinks[i];
      for (const auto &node : tree.nodeStorage())
        if (node.isActive() && node.parentArc != getInvalidPnrIndex())
          selected.push_back(arcs[node.parentArc].traversal);
    }
    llvm::sort(selected);
    for (auto it = selected.begin(),
              end = std::unique(selected.begin(), selected.end());
         it != end; ++it) {
      const Index link = frozen.linkBegin + *it;
      observation.arcs.append(i, link, Arc::RoutedOver);
      ++nodes.routePressure[link];
    }
  }

  const auto cells = problem.resources().capacityDimensions();
  const auto claims = routing.routeClaims();
  for (const auto &[ordinal, traversal] :
       llvm::enumerate(routing.traversals())) {
    const Index link = frozen.linkBegin + ordinal;
    std::optional<std::uint64_t> minimum;
    std::uint64_t overuse = 0;
    for (const auto key : routing.traversalClaimKeys().slice(
             traversal.routeClaimOffset, traversal.routeClaimCount)) {
      const auto &claim = claims[key];
      if (claim.amount == 0)
        continue;
      const auto cell = claim.capacityDimension;
      const std::uint64_t capacity = cells[cell].capacity;
      const auto used = candidate.routeCapacityUsageRaw(cell);
      overuse = std::max(overuse, candidate.routeCapacityOveruseRaw(cell));
      const auto headroom =
          (capacity > used ? capacity - used : 0) / claim.amount;
      minimum = minimum ? std::min(*minimum, headroom) : headroom;
    }
    nodes.overuse[link] = overuse;
    if (minimum)
      nodes.routeHeadroom[link] = *minimum;
  }
}

} // namespace

void CorrectionArcColumns::append(Index from, Index to, Arc arc,
                                  std::int16_t attr) {
  source.push_back(from);
  target.push_back(to);
  kind.push_back(static_cast<std::int8_t>(arc));
  attribute.push_back(attr);
}

llvm::StringRef
correctionObservationMemberName(CorrectionObservationMember member) {
  switch (member) {
  case CorrectionObservationMember::NodeIndex:
    return "node index";
  case CorrectionObservationMember::Arcs:
    return "arcs";
  case CorrectionObservationMember::Operation:
    return "Operation";
  case CorrectionObservationMember::CoveredOperations:
    return "CoveredOperations";
  case CorrectionObservationMember::BitWidth:
    return "BitWidth";
  case CorrectionObservationMember::ContextCapacity:
    return "ContextCapacity";
  case CorrectionObservationMember::ContextOccupied:
    return "ContextOccupied";
  case CorrectionObservationMember::Overuse:
    return "Overuse";
  case CorrectionObservationMember::RoutePressure:
    return "RoutePressure";
  case CorrectionObservationMember::RouteHeadroom:
    return "RouteHeadroom";
  case CorrectionObservationMember::DomainSize:
    return "DomainSize";
  case CorrectionObservationMember::HardwareClass:
    return "HardwareClass";
  case CorrectionObservationMember::ResidentDemand:
    return "ResidentDemand";
  case CorrectionObservationMember::FanIn:
    return "FanIn";
  case CorrectionObservationMember::FanOut:
    return "FanOut";
  case CorrectionObservationMember::Sinks:
    return "Sinks";
  case CorrectionObservationMember::ArcAttribute:
    return "arc.attribute";
  case CorrectionObservationMember::ClassSupport:
    return "class_support";
  case CorrectionObservationMember::DomainExclusions:
    return "domain_exclusions";
  case CorrectionObservationMember::CandidateContext:
    return "candidate.context";
  }
  llvm_unreachable("invalid correction observation member");
}

std::string describeCorrectionObservationFailure(
    const CorrectionObservationFailure &failure) {
  if (const auto *missing = std::get_if<CorrectionOutOfCatalog>(&failure)) {
    const char *kind =
        missing->realization.kind == SpatialRealizationKind::Compute ? "compute"
                                                                     : "memory";
    return llvm::formatv("OutOfCatalog ({0} realization {1}, operation '{2}')",
                         kind, missing->realization.realization,
                         missing->operationName)
        .str();
  }
  const auto member =
      std::get<CorrectionObservationUnrepresentable>(failure).member;
  return ("ObservationUnrepresentable (" +
          correctionObservationMemberName(member) + ")")
      .str();
}

const std::optional<CorrectionObservationFailure> &
correctionObservationAdmission(const FrozenSpatialPnrProblem &problem) {
  return problem.correctionObservation().failure;
}

llvm::Expected<detail::CorrectionMeasures>
detail::projectCorrectionMeasures(const SpatialCandidateState &candidate) {
  const auto used = orderedMeasures(candidate.problem());
  CorrectionMeasures result{};
  for (const auto &measure : mappingMeasureDescriptors()) {
    const auto ordinal = static_cast<unsigned>(measure.kind);
    if (!used[ordinal])
      continue;
    auto value = spatialMappingMeasureValue(candidate, measure.kind);
    if (!value)
      return value.takeError();
    result[ordinal] = *value;
  }
  return result;
}

void updateCorrectionObservationCounters(CorrectionObservation &observation,
                                         const SpatialCorrectionRun &run) {
  const auto *policy = run.candidate().problem().config().policy()
                           .search.correctionPolicy();
  observation.global[40] =
      remainingFraction(run.stepLimit(), run.decisions().size());
  observation.global[41] =
      remainingFraction(policy->noProgressStepLimit, run.nonImprovingSteps());
}

static void projectGlobal(CorrectionObservation &observation,
                          const SpatialCorrectionRun &run,
                          const SpatialCandidateState &candidate) {
  static_assert(resolvedPnrViolationKindCount == 8);
  static_assert(mappingMeasureKindCount == 11);
  const auto anchors = run.anchors().size();
  auto output = observation.global.begin();
  for (const auto &violation : mappingViolationDescriptors()) {
    const auto value =
        llvm::cantFail(spatialMappingViolationValue(candidate, violation.kind));
    *output++ = std::log1p(static_cast<long double>(value));
    *output++ = countFraction(value, anchors);
  }
  const auto used = orderedMeasures(candidate.problem());
  const auto measures =
      llvm::cantFail(detail::projectCorrectionMeasures(candidate));
  for (std::size_t ordinal = 0; ordinal < measures.size(); ++ordinal) {
    *output++ = used[ordinal];
    const auto value = static_cast<long double>(measures[ordinal]);
    const auto start = static_cast<long double>(run.startMeasures()[ordinal]);
    *output++ = used[ordinal] ? std::log((value + 1) / (start + 1)) : 0;
  }
  const auto unplaced = candidate.unplacedCount();
  *output++ = std::log1p(static_cast<long double>(unplaced));
  *output++ = countFraction(unplaced, anchors);
  assert(output == observation.global.begin() + 40);
  updateCorrectionObservationCounters(observation, run);
  output += 2;
  *output++ = run.hasFeasibleIncumbent();
  assert(output == observation.global.end());
}

void updateCorrectionObservationGlobal(CorrectionObservation &observation,
                                       const SpatialCorrectionRun &run) {
  projectGlobal(observation, run, run.candidate());
}

CorrectionObservation
buildCorrectionObservation(const SpatialCorrectionRun &run) {
  return buildCorrectionObservation(run, run.candidate());
}

CorrectionObservation
buildCorrectionObservation(const SpatialCorrectionRun &run,
                           const SpatialCandidateState &candidate) {
  assert(&candidate.problem() == &run.candidate().problem());
  const auto &frozen = candidate.problem().correctionObservation();
  assert(!frozen.failure);
  CorrectionObservation observation = frozen.base;
  projectBindings(observation, frozen, candidate);
  projectRoutes(observation, frozen, candidate);
  projectGlobal(observation, run, candidate);
  return observation;
}

} // namespace loom::pnr
