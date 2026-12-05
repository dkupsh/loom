#include "PlacementDistance.h"

#include "../SpatialBindingRelationModel.h"

#include "Fabric/Identity/FabricRefBytes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <map>
#include <set>
#include <system_error>

using namespace loom::pnr;
using namespace loom::pnr::detail;
namespace fabric_ref = loom::fabric;

std::optional<std::uint32_t> loom::pnr::detail::spatialMovementDistance(
    const SpatialAnnealingAlgorithm *algorithm) {
  if (!algorithm)
    return std::nullopt;
  if (const auto *movement = std::get_if<SpatialMovementAnnealing>(algorithm))
    return movement->maximumDistance;
  if (const auto *swap = std::get_if<SpatialSwapAnnealing>(algorithm))
    return swap->maximumDistance;
  return std::nullopt;
}

bool loom::pnr::detail::usesSpatialPlacementDistance(
    const ResolvedSpatialAnnealingOptions *options) {
  return options && (std::holds_alternative<SpatialForceDirectedPlacement>(
                         options->initialPlacement) ||
                     spatialMovementDistance(&options->algorithm).has_value());
}

llvm::Expected<SpatialPlacementDistance>
SpatialPlacementDistance::create(const FrozenSpatialPnrProblem &problem) {
  const auto &bindings = problem.bindingRelations();
  const auto *fabric = bindings.placementFabric();
  if (!fabric)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "Spatial placement requires the exact Fabric view");

  SpatialPlacementDistance result;
  using Owner = fabric_ref::FabricTransportEndpointOwnerRef;
  std::map<std::vector<std::uint8_t>, PnrIndex> vertices;
  const auto vertex = [&](const Owner &owner) -> llvm::Expected<PnrIndex> {
    auto key = fabric_ref::canonicalFabricBytes(owner);
    const auto found = vertices.find(key);
    if (found != vertices.end())
      return found->second;
    if (vertices.size() == getPnrIndexMax())
      return llvm::createStringError(
          std::errc::value_too_large,
          "Spatial placement vertex count exceeds PnrIndex");
    const auto index = static_cast<PnrIndex>(vertices.size());
    vertices.emplace(std::move(key), index);
    return index;
  };
  const auto insertOccurrences = [&](auto occurrences) -> llvm::Error {
    for (auto occurrence : occurrences) {
      auto added = vertex(Owner::of(occurrence));
      if (!added)
        return added.takeError();
    }
    return llvm::Error::success();
  };
  if (auto error = insertOccurrences(fabric->peOccurrences()))
    return error;
  if (auto error = insertOccurrences(fabric->memoryOccurrences()))
    return error;
  if (auto error = insertOccurrences(fabric->switchOccurrences()))
    return error;
  if (auto error = insertOccurrences(fabric->fifoOccurrences()))
    return error;
  if (auto error = insertOccurrences(fabric->boundaryOccurrences()))
    return error;

  const auto &realizations = problem.realizations();
  result.computeVertices_.reserve(realizations.computePlacements().size());
  for (const auto &placement : realizations.computePlacements()) {
    auto index = vertex(Owner::of(placement.parentPe));
    if (!index)
      return index.takeError();
    result.computeVertices_.push_back(*index);
  }
  result.memoryVertices_.reserve(realizations.memoryPlacements().size());
  for (const auto &placement : realizations.memoryPlacements()) {
    auto index = vertex(Owner::of(placement.memory));
    if (!index)
      return index.takeError();
    result.memoryVertices_.push_back(*index);
  }

  const auto &routing = problem.routing();
  std::vector<PnrIndex> endpointVertices;
  endpointVertices.reserve(routing.routingEndpoints().size());
  for (const auto &endpoint : routing.routingEndpoints()) {
    Owner owner = endpoint.reference.owner;
    if (const auto *fu =
            std::get_if<fabric_ref::FabricFuOccurrenceRef>(&owner.payload)) {
      auto pe = fabric->parentPeOf(*fu);
      if (!pe)
        return llvm::createStringError(std::errc::invalid_argument,
                                       "Spatial routing FU has no parent PE");
      owner = Owner::of(*pe);
    }
    auto index = vertex(owner);
    if (!index)
      return index.takeError();
    endpointVertices.push_back(*index);
  }

  const auto forEachProjectedArc = [&](auto &&visit) {
    for (auto [source, arc] :
         llvm::zip_equal(routing.arcSources(), routing.routingArcs())) {
      const PnrIndex from = endpointVertices[source];
      const PnrIndex to = endpointVertices[arc.target];
      if (from != to)
        visit(from, to);
    }
  };
  result.neighbors_.resize(vertices.size());
  std::vector<std::size_t> degrees(vertices.size());
  forEachProjectedArc([&](PnrIndex from, PnrIndex to) {
    ++degrees[from];
    ++degrees[to];
  });
  for (auto [neighbors, degree] : llvm::zip_equal(result.neighbors_, degrees))
    neighbors.reserve(degree);
  forEachProjectedArc([&](PnrIndex from, PnrIndex to) {
    result.neighbors_[from].push_back(to);
    result.neighbors_[to].push_back(from);
  });
  for (auto &neighbors : result.neighbors_) {
    llvm::sort(neighbors);
    neighbors.erase(std::unique(neighbors.begin(), neighbors.end()),
                    neighbors.end());
  }
  result.distances_.resize(result.neighbors_.size());
  result.frontier_.reserve(result.neighbors_.size());
  return result;
}

std::optional<PnrIndex> SpatialPlacementDistance::hops(PnrIndex from,
                                                       PnrIndex to) {
  if (from == to)
    return 0;
  auto &row = distances_[from];
  if (row.empty()) {
    row.assign(neighbors_.size(), getInvalidPnrIndex());
    frontier_.clear();
    frontier_.push_back(from);
    row[from] = 0;
    for (std::size_t index = 0; index < frontier_.size(); ++index) {
      const PnrIndex current = frontier_[index];
      for (const PnrIndex neighbor : neighbors_[current]) {
        if (row[neighbor] != getInvalidPnrIndex())
          continue;
        row[neighbor] = row[current] + 1;
        frontier_.push_back(neighbor);
      }
    }
  }
  if (row[to] == getInvalidPnrIndex())
    return std::nullopt;
  return row[to];
}

bool SpatialPlacementDistance::within(PnrIndex from, PnrIndex to,
                                      std::uint32_t maximumDistance) {
  const auto distance = hops(from, to);
  return distance && *distance <= maximumDistance;
}

llvm::Expected<std::size_t>
loom::pnr::detail::spatialPlacementDistanceScratchBytes(
    const FrozenSpatialPnrProblem &problem) {
  const auto *options = problem.config().policy().search.spatialAnnealingOptions();
  if (!usesSpatialPlacementDistance(options))
    return 0;
  const auto *fabric = problem.bindingRelations().placementFabric();
  if (!fabric)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "Spatial placement requires the exact Fabric view");
  std::size_t vertices = 0;
  const std::size_t endpoints = problem.routing().routingEndpoints().size();
  bool overflow = false;
  const auto add = [&](std::size_t &total, std::size_t increment) {
    auto sum = llvm::checkedAddUnsigned(total, increment);
    if (sum)
      total = *sum;
    else
      overflow = true;
  };
  // The inventory already covers every internal owner, including projected
  // FUs. Count only distinct traversal owners outside that inventory.
  using Kind = fabric_ref::FabricTransportEndpointOwnerKind;
  std::set<std::vector<std::uint8_t>> otherOwners;
  for (const auto &endpoint : problem.routing().routingEndpoints()) {
    const auto &owner = endpoint.reference.owner;
    switch (owner.kind()) {
    case Kind::FabricPeOccurrence:
    case Kind::FabricFuOccurrence:
    case Kind::FabricMemoryOccurrence:
    case Kind::FabricSwitchOccurrence:
    case Kind::FabricFifoOccurrence:
    case Kind::FabricBoundaryOccurrence:
      break;
    case Kind::SpatialCoreOccurrence:
    case Kind::SystemServiceEndpoint:
    case Kind::SystemTransportResource:
      otherOwners.insert(fabric_ref::canonicalFabricBytes(owner));
      break;
    }
  }
  for (std::size_t count :
       {fabric->peOccurrences().size(), fabric->memoryOccurrences().size(),
        fabric->switchOccurrences().size(), fabric->fifoOccurrences().size(),
        fabric->boundaryOccurrences().size(), otherOwners.size()})
    add(vertices, count);

  std::size_t bytes = 0;
  const auto addStorage = [&](std::size_t count, std::size_t width) {
    auto product = llvm::checkedMulUnsigned(count, width);
    if (product)
      add(bytes, *product);
    else
      overflow = true;
  };
  const auto rows = llvm::checkedMulUnsigned(vertices, vertices);
  if (rows)
    addStorage(*rows, sizeof(PnrIndex));
  else
    overflow = true;
  // Vector headers, frontier, projected degrees, and the occurrence tree.
  addStorage(vertices, 2 * sizeof(std::vector<PnrIndex>) + sizeof(PnrIndex) +
                           sizeof(std::size_t) + 128);
  if (std::holds_alternative<SpatialForceDirectedPlacement>(options->initialPlacement))
    addStorage(vertices, sizeof(std::uint64_t));
  addStorage(problem.routing().routingArcs().size(), 2 * sizeof(PnrIndex));
  addStorage(endpoints, sizeof(PnrIndex));
  addStorage(problem.realizations().computePlacements().size(),
             sizeof(PnrIndex));
  addStorage(problem.realizations().memoryPlacements().size(),
             sizeof(PnrIndex));
  if (overflow)
    return llvm::createStringError(
        std::errc::value_too_large,
        "Spatial placement scratch overflows size_t");
  return bytes;
}
