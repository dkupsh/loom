#include "PlacementOrdering.h"

#include "../SpatialBindingRelationModel.h"
#include "PlacementDistance.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <numeric>
#include <tuple>

using namespace loom::pnr;
using namespace loom::pnr::detail;

namespace {

using ForcePlacementScore = std::tuple<std::uint64_t, std::uint64_t, PnrIndex>;

std::vector<std::vector<PnrIndex>>
incidentPlacements(const FrozenSpatialPnrProblem &problem) {
  const auto &bindings = problem.bindingRelations();
  const auto &transfers = problem.transfers();
  const auto demands = problem.ports().portDemands();
  const auto realization = [&](FrozenSpatialTerminalBinding terminal) {
    if (terminal.kind != FrozenSpatialTerminalBindingKind::PortDemand)
      return getInvalidPnrIndex();
    const auto &demand = demands[terminal.index];
    return demand.kind == FrozenSpatialPortDemandKind::Compute
               ? demand.realization
               : bindings.computeDecisionCount() + demand.realization;
  };
  std::vector<std::vector<PnrIndex>> incidence(
      bindings.realizationDecisionCount());
  for (auto [net, source] : llvm::zip_equal(
           transfers.logicalNets(), transfers.logicalNetSourceBindings())) {
    const PnrIndex from = realization(source);
    if (from == getInvalidPnrIndex())
      continue;
    for (auto sink : transfers.logicalNetSinkBindings().slice(net.sinkOffset,
                                                              net.sinkCount)) {
      const PnrIndex to = realization(sink);
      if (to == getInvalidPnrIndex() || to == from)
        continue;
      incidence[from].push_back(to);
      incidence[to].push_back(from);
    }
  }
  return incidence;
}

} // namespace

std::optional<std::uint64_t> loom::pnr::detail::spatialInitialPlacementScratchBound(
    const FrozenSpatialPnrProblem &problem,
    const SpatialInitialPlacement &placement) {
  if (std::holds_alternative<SpatialGreedyPlacement>(placement))
    return 0;

  const auto &bindings = problem.bindingRelations();
  const std::uint64_t realizations = bindings.realizationDecisionCount();
  const auto offsets = bindings.relations().decisionChoiceOffsets();
  const bool force = std::holds_alternative<SpatialForceDirectedPlacement>(placement);
  std::optional<std::uint64_t> total = 0;
  const auto charge = [&](std::uint64_t count, std::uint64_t width) {
    const auto bytes = llvm::checkedMulUnsigned(count, width);
    total = total && bytes ? llvm::checkedAddUnsigned(*total, *bytes)
                           : std::nullopt;
  };
  charge(realizations, sizeof(std::vector<PnrIndex>));
  charge(offsets[realizations], sizeof(PnrIndex));
  std::uint64_t largestDomain = 0;
  for (std::uint64_t decision = 0; decision < realizations; ++decision)
    largestDomain =
        std::max(largestDomain,
                 std::uint64_t(offsets[decision + 1] - offsets[decision]));
  // The solver validates the supplied order with one seen array. Replacing
  // it can hold the old and the new largest row at the same time.
  charge(largestDomain, 2 * sizeof(std::uint8_t));
  if (force) {
    charge(realizations, sizeof(std::vector<PnrIndex>) + sizeof(PnrIndex));
    // Each sink can add two incidences. A growing row can retain its old
    // buffer until the replacement is installed.
    charge(problem.transfers().logicalNetSinkBindings().size(),
           6 * sizeof(PnrIndex));
    charge(largestDomain, 3 * sizeof(ForcePlacementScore));
  }
  return total;
}

llvm::Error loom::pnr::detail::addForcePlacementScore(std::uint64_t &score,
                                                      std::uint64_t amount) {
  const auto sum = llvm::checkedAddUnsigned(score, amount);
  if (!sum)
    return llvm::createStringError(
        std::errc::value_too_large,
        "Spatial force-directed placement score overflows u64");
  score = *sum;
  return llvm::Error::success();
}

llvm::Expected<std::vector<std::vector<PnrIndex>>>
loom::pnr::detail::orderInitialPlacements(
    const FrozenSpatialPnrProblem &problem,
    const SpatialInitialPlacement &placement, bool diversifyForce,
    DeterministicPnrRandomStream &stream, std::uint64_t assignmentLimit,
    std::uint64_t &assignmentAttempts, SpatialPnrWorkLedgerView ledger,
    ExecutionControlView executionControl) {
  const auto &bindings = problem.bindingRelations();
  const auto offsets = bindings.relations().decisionChoiceOffsets();
  const auto *force = std::get_if<SpatialForceDirectedPlacement>(&placement);
  std::vector<std::vector<PnrIndex>> orders(
      bindings.realizationDecisionCount());
  for (auto [decision, order] : llvm::enumerate(orders)) {
    order.resize(offsets[decision + 1] - offsets[decision]);
    std::iota(order.begin(), order.end(), PnrIndex{0});
    if (force && !diversifyForce)
      continue;
    for (std::size_t count = order.size(); count > 1; --count) {
      auto rank = stream.nextBounded(count);
      if (!rank)
        return rank.takeError();
      std::swap(order[count - 1], order[*rank]);
    }
  }
  if (!force)
    return orders;

  auto distance = SpatialPlacementDistance::create(problem);
  if (!distance)
    return distance.takeError();
  const auto vertex = [&](PnrIndex decision, PnrIndex localChoice) {
    if (decision < bindings.computeDecisionCount())
      return distance->computeVertex(
          bindings.computeChoices(decision)[localChoice].placement);
    return distance->memoryVertex(
        bindings
            .memoryChoices(decision -
                           bindings.computeDecisionCount())[localChoice]
            .placement);
  };
  const auto incidence = incidentPlacements(problem);
  std::vector<PnrIndex> previous;
  previous.reserve(orders.size());
  for (auto [decision, order] : llvm::enumerate(orders)) {
    if (order.empty())
      return llvm::make_error<InitializerRelationSolveFailure>(
          InitializerRelationSolveFailureKind::ProvenInfeasible,
          "Spatial initializer has an empty realization domain");
    previous.push_back(vertex(decision, order.front()));
  }

  std::vector<ForcePlacementScore> scores;
  std::vector<std::uint64_t> occupancy(distance->vertexCount());
  for (std::uint32_t iteration = 0; iteration < force->forceIterations;
       ++iteration) {
    if (assignmentAttempts == assignmentLimit)
      break;
    if (llvm::Error error =
            ledger.plan(SpatialPnrWorkKind::InitializerAssignment))
      return error;
    if (executionControl.stopRequested())
      return llvm::make_error<InitializerRelationInterrupted>();

    llvm::fill(occupancy, 0);
    for (PnrIndex occupied : previous)
      if (auto error = addForcePlacementScore(occupancy[occupied], 1))
        return error;
    for (auto [decision, order] : llvm::enumerate(orders)) {
      scores.clear();
      for (PnrIndex choice : order) {
        const PnrIndex destination = vertex(decision, choice);
        std::uint64_t disconnected = 0;
        std::uint64_t cost =
            occupancy[destination] - (destination == previous[decision]);
        for (PnrIndex peer : incidence[decision]) {
          const auto hops = distance->hops(destination, previous[peer]);
          if (auto error = hops ? addForcePlacementScore(cost, *hops)
                                : addForcePlacementScore(disconnected, 1))
            return error;
        }
        scores.emplace_back(disconnected, cost, choice);
      }
      llvm::sort(scores);
      for (auto [rank, score] : llvm::enumerate(scores))
        order[rank] = std::get<2>(score);
    }
    for (auto [decision, order] : llvm::enumerate(orders))
      previous[decision] = vertex(decision, order.front());

    if (llvm::Error error =
            ledger.consume(SpatialPnrWorkKind::InitializerAssignment))
      return error;
    ++assignmentAttempts;
  }
  if (assignmentAttempts == assignmentLimit)
    return llvm::make_error<InitializerRelationSolveFailure>(
        InitializerRelationSolveFailureKind::WorkLimit,
        "Spatial initializer exhausted its assignment work limit during force "
        "placement");
  return orders;
}
