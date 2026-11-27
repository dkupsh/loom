#include "PnR/CorrectionObservation.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cmath>

namespace loom::pnr {
namespace {

using Index = CorrectionNodeIndex;
using Context = CorrectionContextOrdinal;
using Kind = CorrectionNodeKind;
using Arc = CorrectionArcKind;
using Value = std::pair<Index, Context>;

struct Neighborhood final {
  explicit Neighborhood(const CorrectionObservation &observation)
      : next(observation.nodes.kind.size()), previous(next.size()),
        parentPe(next.size(), -1), binding(next.size(), {-1, -1}) {
    const auto &arcs = observation.arcs;
    for (std::size_t i = 0; i < arcs.kind.size(); ++i) {
      const Index from = arcs.source[i];
      const Index to = arcs.target[i];
      switch (static_cast<Arc>(arcs.kind[i])) {
      case Arc::FabricForward:
      case Arc::DataflowForward:
        // The two arc sets connect disjoint blocks. A search starting in the
        // fabric cannot enter the realization/net subgraph.
        next[from].push_back(to);
        previous[to].push_back(from);
        break;
      case Arc::ContainedIn:
        parentPe[from] = to;
        break;
      case Arc::PlacedOn:
        binding[from] = {to, arcs.attribute[i]};
        break;
      case Arc::FabricReverse:
      case Arc::Contains:
      case Arc::DataflowReverse:
      case Arc::Hosts:
      case Arc::RoutedOver:
        break;
      }
    }
    for (const auto &[occurrence, context] : binding)
      if (context >= 0)
        occupied.emplace_back(resident(occurrence), context);
    llvm::sort(occupied);
  }

  Index resident(Index occurrence) const {
    if (occurrence < 0)
      return -1;
    const auto parent = parentPe[occurrence];
    return parent >= 0 ? parent : occurrence;
  }

  CorrectionContextState contextState(Index node, Context context) const {
    if (context < 0)
      return CorrectionContextState::Memory;
    return llvm::binary_search(occupied, Value(node, context))
               ? CorrectionContextState::Occupied
               : CorrectionContextState::Free;
  }

  static std::vector<Index>
  endpoints(Index anchor, const std::vector<std::vector<Index>> &adjacency) {
    std::vector<Index> result;
    for (const auto net : adjacency[anchor])
      for (const auto endpoint : adjacency[net])
        if (endpoint != anchor)
          result.push_back(endpoint);
    llvm::sort(result);
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
  }

  std::vector<std::vector<Index>> next;
  std::vector<std::vector<Index>> previous;
  std::vector<Index> parentPe;
  std::vector<Value> binding;
  std::vector<Value> occupied;
};

struct FeatureScratch final {
  std::vector<Index> distances;
  std::vector<Index> queue;
  std::vector<Index> reachable;
  std::vector<Index> adjacentLinks;
};

std::array<float, 4> reachFeatures(
    const Neighborhood &graph, Index start, llvm::ArrayRef<Index> endpoints,
    const std::vector<std::vector<Index>> &adjacency, FeatureScratch &scratch) {
  if (endpoints.empty())
    return {};
  auto &distances = scratch.distances;
  auto &queue = scratch.queue;
  auto &reachable = scratch.reachable;
  distances.assign(adjacency.size(), -1);
  queue.clear();
  distances[start] = 0;
  queue.push_back(start);
  for (std::size_t cursor = 0; cursor < queue.size(); ++cursor) {
    const auto node = queue[cursor];
    for (const auto successor : adjacency[node]) {
      if (distances[successor] != -1)
        continue;
      distances[successor] = distances[node] + 1;
      queue.push_back(successor);
    }
  }
  reachable.clear();
  for (const auto endpoint : endpoints) {
    const auto resident = graph.resident(graph.binding[endpoint].first);
    if (resident >= 0 && distances[resident] >= 0)
      // Occurrence-to-occurrence paths alternate with traversal nodes.
      reachable.push_back(distances[resident] / 2);
  }
  if (reachable.empty())
    return {1, 0, 0, 0};
  // Sum in distance order so the floating-point result depends only on the
  // distances, even if the producer and consumer nodes were relabeled.
  llvm::sort(reachable);
  double sum = 0;
  for (const auto hops : reachable)
    sum += std::log1p(static_cast<double>(hops));
  return {
      1,
      static_cast<float>(static_cast<double>(reachable.size()) /
                         endpoints.size()),
      static_cast<float>(sum / reachable.size()),
      static_cast<float>(std::log1p(static_cast<double>(reachable.back())))};
}

std::array<float, 11> featuresFor(const CorrectionNodeColumns &nodes,
                                  const Neighborhood &graph, Index resident,
                                  llvm::ArrayRef<Index> producers,
                                  llvm::ArrayRef<Index> consumers,
                                  FeatureScratch &scratch) {
  const auto in =
      reachFeatures(graph, resident, producers, graph.previous, scratch);
  const auto out =
      reachFeatures(graph, resident, consumers, graph.next, scratch);
  auto &links = scratch.adjacentLinks;
  links.assign(graph.next[resident].begin(), graph.next[resident].end());
  links.insert(links.end(), graph.previous[resident].begin(),
               graph.previous[resident].end());
  llvm::sort(links);
  std::uint64_t pressure = 0;
  for (auto it = links.begin(), end = std::unique(links.begin(), links.end());
       it != end; ++it)
    pressure += nodes.routePressure[*it];

  return {in[0],
          in[1],
          in[2],
          in[3],
          out[0],
          out[1],
          out[2],
          out[3],
          static_cast<float>(nodes.overuse[resident]),
          static_cast<float>(pressure),
          static_cast<float>(nodes.contextCapacity[resident] -
                             nodes.contextOccupied[resident])};
}

Index anchorNode(const CorrectionNodeColumns &nodes, Index anchor) {
  assert(anchor >= 0);
  for (const auto &[node, movable] : llvm::enumerate(nodes.movable))
    if (movable == 1 && anchor-- == 0)
      return node;
  llvm_unreachable("candidate features require an observation anchor");
}

} // namespace

CorrectionCandidateSet
buildCorrectionCandidateSet(const CorrectionObservation &observation,
                            std::int32_t anchor) {
  const auto &nodes = observation.nodes;
  const auto node = anchorNode(nodes, anchor);
  const auto hardwareClass = nodes.hardwareClass[node];
  const auto maxClass = *llvm::max_element(nodes.hardwareClass);
  const std::size_t stride = (std::size_t(maxClass) + 8) / 8;
  const auto count = nodes.domainSize[node];
  const Neighborhood graph(observation);
  const auto producers = Neighborhood::endpoints(node, graph.previous);
  const auto consumers = Neighborhood::endpoints(node, graph.next);

  const auto &exclusions = observation.domainExclusions;
  const auto excluded = std::equal_range(exclusions.anchor.begin(),
                                         exclusions.anchor.end(), anchor);
  auto skip =
      static_cast<std::size_t>(excluded.first - exclusions.anchor.begin());
  const auto skipEnd =
      static_cast<std::size_t>(excluded.second - exclusions.anchor.begin());

  CorrectionCandidateSet result;
  result.occurrence.reserve(count);
  result.context.reserve(count);
  result.features.reserve(count);
  result.contextState.reserve(count);
  result.supported = std::make_unique<bool[]>(count);
  FeatureScratch scratch;
  Index lastResident = -1;
  std::array<float, 11> features{};
  std::size_t row = 0;
  for (const auto &[index, kind] : llvm::enumerate(nodes.kind)) {
    if (kind > static_cast<std::int8_t>(Kind::OtherOccurrence))
      continue;
    const auto byte =
        observation.classSupport[row * stride + hardwareClass / 8];
    ++row;
    if ((byte & (1U << (hardwareClass % 8))) == 0)
      continue;
    const Index occurrence = index;
    const auto resident = graph.resident(occurrence);
    const auto parent = graph.parentPe[occurrence];
    const int begin = parent < 0 ? -1 : 0;
    const int end = parent < 0 ? 0 : nodes.contextCapacity[parent];
    for (int context = begin; context < end; ++context) {
      const Value value{occurrence, context};
      if (skip != skipEnd && value == Value(exclusions.occurrence[skip],
                                            exclusions.context[skip])) {
        ++skip;
        continue;
      }
      if (resident != lastResident) {
        features =
            featuresFor(nodes, graph, resident, producers, consumers, scratch);
        lastResident = resident;
      }
      result.supported[result.occurrence.size()] = value != graph.binding[node];
      result.occurrence.push_back(occurrence);
      result.context.push_back(context);
      result.features.push_back(features);
      result.contextState.push_back(
          static_cast<std::int8_t>(graph.contextState(resident, context)));
    }
  }
  assert(result.occurrence.size() == static_cast<std::size_t>(count) &&
         skip == skipEnd);
  return result;
}

} // namespace loom::pnr
