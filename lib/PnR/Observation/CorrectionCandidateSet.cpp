#include "PnR/CorrectionObservation.h"

#include "llvm/ADT/DenseMap.h"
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

/// Breadth-first distances from `source` along `adjacency`, -1 where
/// unreachable.
void distancesFrom(Index source,
                   const std::vector<std::vector<Index>> &adjacency,
                   std::vector<Index> &distances, std::vector<Index> &queue) {
  distances.assign(adjacency.size(), -1);
  queue.clear();
  distances[source] = 0;
  queue.push_back(source);
  for (std::size_t cursor = 0; cursor < queue.size(); ++cursor) {
    const auto node = queue[cursor];
    for (const auto successor : adjacency[node]) {
      if (distances[successor] != -1)
        continue;
      distances[successor] = distances[node] + 1;
      queue.push_back(successor);
    }
  }
}

/// Bytes of the starts x endpoint residents distance table that one reach
/// measurement may hold. The table is transient scratch inside a runner's
/// policy forward, whose memory reservation measures 16 kB per graph node
/// (3.7 GB on the 234k-node Train graph). The Train corpora's tables stay
/// below 6 MB, at most 1,224 starts, so this cap leaves them unchanged and
/// only stops a wide domain from adding gigabytes outside that measurement.
/// Above it, each start searches forward, which gives the same features.
constexpr std::size_t reachTableByteLimit = std::size_t{64} << 20;

/// Reach features from each start to one side's endpoint occurrences, in
/// start order. Endpoints that share a resident share its search, and each
/// side searches from whichever set is smaller, over `backward`, the reverse
/// of `forward`, when it starts from the endpoint residents; both directions
/// give the same distances. Searching from the endpoint residents keeps a
/// starts x endpoint residents distance table, so it runs only while the
/// endpoint residents are fewer than the starts, the anchor's distinct
/// candidate residents, and the table fits in `reachTableByteLimit`;
/// otherwise each start searches forward and keeps no table.
std::vector<std::array<float, 4>>
reachFeatures(const Neighborhood &graph, llvm::ArrayRef<Index> starts,
              llvm::ArrayRef<Index> endpoints,
              const std::vector<std::vector<Index>> &forward,
              const std::vector<std::vector<Index>> &backward) {
  if (endpoints.empty())
    return std::vector<std::array<float, 4>>(starts.size());
  std::vector<Index> targets;
  std::vector<Index> slots;
  llvm::DenseMap<Index, Index> slotOf;
  for (const auto endpoint : endpoints) {
    const auto resident = graph.resident(graph.binding[endpoint].first);
    if (resident < 0) {
      slots.push_back(-1);
      continue;
    }
    const auto [found, inserted] =
        slotOf.try_emplace(resident, static_cast<Index>(targets.size()));
    slots.push_back(found->second);
    if (inserted)
      targets.push_back(resident);
  }

  std::vector<Index> reachable;
  const auto measure = [&](auto distanceTo) -> std::array<float, 4> {
    reachable.clear();
    for (const auto slot : slots) {
      if (slot < 0)
        continue;
      const auto hops = distanceTo(slot);
      if (hops >= 0)
        // Occurrence-to-occurrence paths alternate with traversal nodes.
        reachable.push_back(hops / 2);
    }
    if (reachable.empty())
      return {1, 0, 0, 0};
    // Sum in distance order so the floating-point result depends only on the
    // distances, even if the producer and consumer nodes were relabeled.
    llvm::sort(reachable);
    double sum = 0;
    for (const auto hops : reachable)
      sum += std::log1p(static_cast<double>(hops));
    return {1,
            static_cast<float>(static_cast<double>(reachable.size()) /
                               endpoints.size()),
            static_cast<float>(sum / reachable.size()),
            static_cast<float>(std::log1p(static_cast<double>(reachable.back())))};
  };

  std::vector<std::array<float, 4>> result;
  result.reserve(starts.size());
  std::vector<Index> distances;
  std::vector<Index> queue;
  const auto width = targets.size();
  if (width < starts.size() &&
      width <= reachTableByteLimit / sizeof(Index) / starts.size()) {
    std::vector<Index> table(starts.size() * width);
    for (const auto &[slot, target] : llvm::enumerate(targets)) {
      distancesFrom(target, backward, distances, queue);
      for (const auto &[row, start] : llvm::enumerate(starts))
        table[row * width + slot] = distances[start];
    }
    for (std::size_t row = 0; row < starts.size(); ++row)
      result.push_back(
          measure([&](Index slot) { return table[row * width + slot]; }));
  } else {
    for (const auto start : starts) {
      distancesFrom(start, forward, distances, queue);
      result.push_back(
          measure([&](Index slot) { return distances[targets[slot]]; }));
    }
  }
  return result;
}

std::array<float, 11> featuresFor(const CorrectionNodeColumns &nodes,
                                  const Neighborhood &graph, Index resident,
                                  const std::array<float, 4> &in,
                                  const std::array<float, 4> &out,
                                  std::vector<Index> &links) {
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
  // Features depend only on a value's resident, so each distinct resident is
  // measured once after the values are listed.
  std::vector<Index> starts;
  llvm::DenseMap<Index, unsigned> startOf;
  std::vector<unsigned> rowStart;
  rowStart.reserve(count);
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
      const auto [slot, inserted] = startOf.try_emplace(resident, starts.size());
      if (inserted)
        starts.push_back(resident);
      rowStart.push_back(slot->second);
      result.supported[result.occurrence.size()] = value != graph.binding[node];
      result.occurrence.push_back(occurrence);
      result.context.push_back(context);
      result.contextState.push_back(
          static_cast<std::int8_t>(graph.contextState(resident, context)));
    }
  }

  const auto in =
      reachFeatures(graph, starts, producers, graph.previous, graph.next);
  const auto out =
      reachFeatures(graph, starts, consumers, graph.next, graph.previous);
  std::vector<std::array<float, 11>> features;
  features.reserve(starts.size());
  std::vector<Index> scratch;
  for (const auto &[start, resident] : llvm::enumerate(starts))
    features.push_back(featuresFor(nodes, graph, resident, in[start],
                                   out[start], scratch));
  for (const auto start : rowStart)
    result.features.push_back(features[start]);
  assert(result.occurrence.size() == static_cast<std::size_t>(count) &&
         skip == skipEnd);
  return result;
}

} // namespace loom::pnr
