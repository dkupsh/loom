#include "PnR/SpatialActionExecutor.h"

#include "Common/MappingDebugLog.h"
#include "SpatialActionExecutorInternal.h"
#include "SpatialOperandArrival.h"
#include "SpatialRouteConstraintModel.h"
#include "SpatialTagConstraintModel.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

using namespace loom;
using namespace loom::pnr;

namespace {

enum class LengtheningOutcome : std::uint8_t {
  NoResourceTraversal,
  Unreachable,
  EndpointLimit,
  RouteConstraint,
  Invalid,
  NoImprovement,
  Committed,
};

llvm::StringRef spelling(LengtheningOutcome outcome) {
  switch (outcome) {
  case LengtheningOutcome::NoResourceTraversal:
    return "no_resource_traversal";
  case LengtheningOutcome::Unreachable:
    return "unreachable";
  case LengtheningOutcome::EndpointLimit:
    return "endpoint_limit";
  case LengtheningOutcome::RouteConstraint:
    return "route_constraint";
  case LengtheningOutcome::Invalid:
    return "invalid";
  case LengtheningOutcome::NoImprovement:
    return "no_improvement";
  case LengtheningOutcome::Committed:
    return "committed";
  }
  llvm_unreachable("unknown route lengthening outcome");
}

} // namespace

llvm::Expected<SpatialActionProbe>
SpatialActionExecutorScratch::probeLengthenedSink(
    SpatialCandidateState &candidate, PnrIndex logicalNet, PnrIndex sink,
    llvm::ArrayRef<PnrIndex> omittedTraversals) {
  beginDependencyClosure();
  auto pending = candidate.beginMove(candidateScratch_);
  if (!pending)
    return pending.takeError();
  auto move = std::move(*pending);
  const auto restore = [&](llvm::Error error) {
    return restoreAfterFailure(move, std::move(error), false);
  };

  if (llvm::Error error = router_.beginConstraintSweep(logicalNet))
    return restore(std::move(error));
  if (llvm::Error error = routeCosts_->selectLogicalNet(logicalNet))
    return restore(std::move(error));
  auto route = router_.routeSingleSinkInMove(
      move, candidate, *routeCosts_, logicalNet, sink,
      candidate.problem()
          .config()
          .policy()
          .search.routing.endpointExpansionLimit,
      std::nullopt, omittedTraversals);
  if (!route)
    return restore(route.takeError());
  if (llvm::Error error = routeCosts_->acceptSelectedLogicalNet())
    return restore(std::move(error));
  if (llvm::Error error = router_.finishConstraintNet(logicalNet))
    return restore(std::move(error));

  // Closing the overlay checks exact affected route domains and relations
  // and recomputes tag and runtime-counterexample projections.
  auto acyclic = move.close();
  if (!acyclic)
    return restore(acyclic.takeError());
  if (!*acyclic)
    return restore(detail::intrinsicTransitionFailure(
        "route lengthening selected a combinational handshake cycle"));
  return finishProbe(candidate, std::move(move), false);
}

llvm::Error SpatialActionExecutorScratch::lengthenRoutes(
    SpatialCandidateState &candidate, std::uint64_t restartOrdinal,
    ExecutionControlView executionControl) {
  if (activeProbe_ || candidate_ != &candidate || !routeCosts_)
    return detail::executorError("route lengthening requires settled costs");
  auto feasible = spatialMappingViolationsAreZero(candidate);
  if (!feasible)
    return feasible.takeError();
  if (!*feasible)
    return llvm::Error::success();

  llvm::SmallVector<std::pair<PnrIndex, PnrIndex>, 16> sinks;
  detail::OperandArrivalScratch localArrival;
  detail::OperandArrivalScratch *arrival =
      candidateScratch_.operandArrivalScratch();
  auto mismatch = detail::projectSpatialOperandArrivalMismatch(
      candidate, arrival ? *arrival : localArrival,
      [&](const detail::OperandArrivalEdge &edge, std::uint64_t) {
        if (!candidate.usesRegisterFifo(edge.net) &&
            candidate.routeTree(edge.net).isRouted())
          sinks.emplace_back(edge.net, edge.sink);
      });
  if (!mismatch)
    return mismatch.takeError();
  llvm::sort(sinks);
  sinks.erase(std::unique(sinks.begin(), sinks.end()), sinks.end());
  mapping_debug::emit(
      mapping_debug::Level::Decision, mapping_debug::Stage::SpatialPnr,
      mapping_debug::Event::Statistics, [&](llvm::json::Object &fields) {
        fields["operation"] = "route_lengthening";
        fields["restart"] = restartOrdinal;
        fields["initial_operand_arrival_mismatch_cycles"] = *mismatch;
        fields["eligible_sinks"] = sinks.size();
      });

  llvm::SmallVector<PnrIndex, 16> omittedTraversals;
  for (const auto &sinkKey : sinks) {
    const auto net = sinkKey.first;
    const auto sink = sinkKey.second;
    if (executionControl.stopRequested())
      return llvm::make_error<SpatialActionTransitionFailure>(
          SpatialActionTransitionFailureKind::Interrupted,
          "execution control requested stop during route lengthening");
    omittedTraversals.clear();
    candidate.routeTree(net).visitPrivateSinkTraversals(
        sink, [&](PnrIndex traversal) {
          if (candidate.problem()
                  .routing()
                  .traversals()[traversal]
                  .reference.kind() !=
              fabric::FabricPhysicalTraversalKind::PointConnection)
            omittedTraversals.push_back(traversal);
        });
    const auto emit = [&](LengtheningOutcome outcome, std::uint64_t queries = 0,
                          std::uint64_t expansions = 0) {
      mapping_debug::emit(
          mapping_debug::Level::Decision, mapping_debug::Stage::SpatialPnr,
          mapping_debug::Event::ActionOutcome, [&](llvm::json::Object &fields) {
            fields["search_scope"] = "route_lengthening";
            fields["restart"] = restartOrdinal;
            fields["logical_net"] = net;
            fields["sink_obligation"] = sink;
            fields["omitted_traversals"] = omittedTraversals.size();
            fields["endpoint_queries"] = queries;
            fields["endpoint_expansions"] = expansions;
            fields["outcome"] = spelling(outcome);
          });
    };
    if (omittedTraversals.empty()) {
      emit(LengtheningOutcome::NoResourceTraversal);
      continue;
    }

    const auto before = endpointExpansionCount();
    const auto queriesBefore = router_.endpointQueryCount();
    auto probe = probeLengthenedSink(candidate, net, sink, omittedTraversals);
    const auto expansions = endpointExpansionCount() - before;
    const auto queries = router_.endpointQueryCount() - queriesBefore;
    if (!probe) {
      std::optional<LengtheningOutcome> outcome;
      if (auto error = llvm::handleErrors(
              probe.takeError(),
              [&](std::unique_ptr<EndpointRouteSearchFailure> failure)
                  -> llvm::Error {
                switch (failure->kind()) {
                case EndpointRouteSearchFailureKind::Unreachable:
                case EndpointRouteSearchFailureKind::CostRangeExhausted:
                  outcome = LengtheningOutcome::Unreachable;
                  return llvm::Error::success();
                case EndpointRouteSearchFailureKind::WorkLimit:
                  outcome = LengtheningOutcome::EndpointLimit;
                  return llvm::Error::success();
                case EndpointRouteSearchFailureKind::Invalid:
                case EndpointRouteSearchFailureKind::ArithmeticOverflow:
                  return llvm::Error(std::move(failure));
                }
                llvm_unreachable("unknown endpoint route failure");
              },
              [&](const detail::SpatialRouteConstraintViolation &) {
                outcome = LengtheningOutcome::RouteConstraint;
              },
              [&](const detail::SpatialTagRelationViolation &) {
                outcome = LengtheningOutcome::RouteConstraint;
              },
              [&](std::unique_ptr<SpatialPathFinderClosureFailure> failure)
                  -> llvm::Error {
                // The net router's non-closure: no alternative path, found
                // from the retained tree or under the omitted private branch,
                // that proves nothing beyond this search.
                if (failure->kind() !=
                    SpatialPathFinderClosureFailure::Kind::NonClosure)
                  return llvm::Error(std::move(failure));
                outcome = LengtheningOutcome::Unreachable;
                return llvm::Error::success();
              },
              [&](const SpatialActionTransitionFailure &) {
                outcome = LengtheningOutcome::Invalid;
              }))
        return error;
      assert(outcome && "a declined route has a typed cause");
      emit(*outcome, queries, expansions);
      if (*outcome == LengtheningOutcome::EndpointLimit)
        break;
      continue;
    }
    auto valid = spatialMappingViolationsAreZero(candidate);
    if (!valid)
      return llvm::joinErrors(valid.takeError(), probe->discard());
    auto comparison =
        candidate.problem().objectiveProgram().compareSelectedRank(
            probe->objective(), {}, currentObjective(), {});
    if (!comparison)
      return llvm::joinErrors(comparison.takeError(), probe->discard());
    if (!*valid || *comparison >= 0) {
      if (llvm::Error error = probe->discard())
        return error;
      emit(*valid ? LengtheningOutcome::NoImprovement
                  : LengtheningOutcome::Invalid,
           queries, expansions);
      continue;
    }
    if (llvm::Error error = probe->commit())
      return error;
    emit(LengtheningOutcome::Committed, queries, expansions);
  }
  return llvm::Error::success();
}
