#include "PnR/SpatialCanonicalSeed.h"

#include "InitializerRelationSolver.h"
#include "PnR/SpatialCandidateInitializer.h"
#include "PnR/SpatialRouteCostState.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Errc.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <utility>

namespace loom::pnr {
namespace {

SpatialPnrWorkLedgerView workLedger(SpatialPathFinderSeedWorkSummary &summary) {
  std::array<SpatialPnrWorkCounterRef, spatialPnrWorkKindCount> counters{};
  counters[static_cast<std::size_t>(SpatialPnrWorkKind::SeedAttempt)] = {
      &summary.plannedSeedAttempts, &summary.seedAttempts};
  counters[static_cast<std::size_t>(
      SpatialPnrWorkKind::InitializerAssignment)] = {
      &summary.plannedInitializerAssignmentAttempts,
      &summary.initializerAssignmentAttempts};
  counters[static_cast<std::size_t>(SpatialPnrWorkKind::EndpointExpansion)] = {
      &summary.plannedEndpointExpansions, &summary.endpointExpansions};
  counters[static_cast<std::size_t>(SpatialPnrWorkKind::NegotiationIteration)] =
      {&summary.plannedNegotiationIterations, &summary.negotiationIterations};
  counters[static_cast<std::size_t>(
      SpatialPnrWorkKind::ConsecutiveNoProgressIteration)] = {
      &summary.plannedConsecutiveNoProgressIterations,
      &summary.consecutiveNoProgressIterations};
  counters[static_cast<std::size_t>(
      SpatialPnrWorkKind::NoProgressTrendTransition)] = {
      &summary.plannedNoProgressTrendTransitions,
      &summary.noProgressTrendTransitions};
  return SpatialPnrWorkLedgerView(counters);
}

std::string errorMessage(const llvm::ErrorInfoBase &error) {
  std::string message;
  llvm::raw_string_ostream stream(message);
  error.log(stream);
  return message;
}

llvm::Error retainSeedFailure(llvm::Error error,
                              SpatialPnrWorkLedgerView ledger,
                              const SpatialAnnealingRouting &router) {
  const bool sequential = std::holds_alternative<SpatialSequentialRouting>(router);
  bool sawCompletedFailure = false;
  bool sawInternalFailure = false;
  llvm::Error retained = llvm::handleErrors(
      std::move(error),
      [&](const detail::InitializerRelationInterrupted &failure)
          -> llvm::Error {
        return llvm::make_error<SpatialPathFinderClosureFailure>(
            SpatialPathFinderClosureFailure::Kind::Interrupted,
            errorMessage(failure));
      },
      [&](std::unique_ptr<detail::InitializerRelationSolveFailure> failure)
          -> llvm::Error {
        sawCompletedFailure = true;
        return llvm::Error(std::move(failure));
      },
      [&](std::unique_ptr<EndpointRouteSearchFailure> failure) -> llvm::Error {
        switch (failure->kind()) {
        case EndpointRouteSearchFailureKind::Invalid:
          sawInternalFailure = true;
          break;
        case EndpointRouteSearchFailureKind::ArithmeticOverflow:
          sawInternalFailure |= sequential;
          sawCompletedFailure |= !sequential;
          break;
        case EndpointRouteSearchFailureKind::Unreachable:
        case EndpointRouteSearchFailureKind::WorkLimit:
        case EndpointRouteSearchFailureKind::CostRangeExhausted:
          sawCompletedFailure = true;
          break;
        }
        return llvm::Error(std::move(failure));
      },
      [&](std::unique_ptr<RoutingNegotiationError> failure) -> llvm::Error {
        const bool completed =
            !sequential && failure->kind() ==
                               RoutingNegotiationError::Kind::ArithmeticOverflow;
        sawCompletedFailure |= completed;
        sawInternalFailure |= !completed;
        return llvm::Error(std::move(failure));
      },
      [&](std::unique_ptr<SpatialPathFinderClosureFailure> failure)
          -> llvm::Error {
        switch (failure->kind()) {
        case SpatialPathFinderClosureFailure::Kind::NonClosure:
        case SpatialPathFinderClosureFailure::Kind::NoProgress:
        case SpatialPathFinderClosureFailure::Kind::RegionalLimit:
        case SpatialPathFinderClosureFailure::Kind::FixedTerminalCapacityCut:
          sawCompletedFailure = true;
          break;
        case SpatialPathFinderClosureFailure::Kind::Interrupted:
          break;
        case SpatialPathFinderClosureFailure::Kind::
            SelectedCombinationalHandshakeCycle:
          sawInternalFailure |= sequential;
          sawCompletedFailure |= !sequential;
          break;
        }
        return llvm::Error(std::move(failure));
      },
      [&](const llvm::ErrorInfoBase &failure) -> llvm::Error {
        sawInternalFailure = true;
        return llvm::make_error<llvm::StringError>(
            errorMessage(failure), failure.convertToErrorCode());
      });
  if (sawCompletedFailure && !sawInternalFailure)
    if (llvm::Error consume = ledger.consume(SpatialPnrWorkKind::SeedAttempt))
      retained = llvm::joinErrors(std::move(retained), std::move(consume));
  return retained;
}

llvm::Expected<bool> retainRolledBackInitializer(llvm::Error error) {
  bool recoverable = false;
  llvm::Error unhandled = llvm::handleErrors(
      std::move(error),
      [&](std::unique_ptr<EndpointRouteSearchFailure> failure) -> llvm::Error {
        switch (failure->kind()) {
        case EndpointRouteSearchFailureKind::Unreachable:
        case EndpointRouteSearchFailureKind::WorkLimit:
        case EndpointRouteSearchFailureKind::CostRangeExhausted:
          recoverable = true;
          return llvm::Error::success();
        case EndpointRouteSearchFailureKind::Invalid:
        case EndpointRouteSearchFailureKind::ArithmeticOverflow:
          return llvm::Error(std::move(failure));
        }
        llvm_unreachable("unknown endpoint route failure kind");
      },
      [&](std::unique_ptr<SpatialPathFinderClosureFailure> failure)
          -> llvm::Error {
        if (failure->kind() == SpatialPathFinderClosureFailure::Kind::Interrupted)
          return llvm::Error(std::move(failure));
        recoverable = true;
        return llvm::Error::success();
      });
  if (unhandled)
    return std::move(unhandled);
  return recoverable;
}

llvm::Expected<SpatialPathFinderSeed>
createSeed(FrozenSpatialPnrProblemHandle problem, std::uint32_t attemptOrdinal,
           SpatialPathFinderSeedWorkSummary &workSummary,
           llvm::ArrayRef<RouteCost> evaluationPriorities,
           ExecutionControlView executionControl,
           SpatialAnnealingRouting selectedRouter) {
  workSummary = {};
  const SpatialPnrWorkLedgerView ledger = workLedger(workSummary);
  if (llvm::Error error = ledger.plan(SpatialPnrWorkKind::SeedAttempt))
    return std::move(error);
  std::uint64_t initializerAssignmentAttempts = 0;
  auto initialized = createSpatialCandidateInitializerAttempt(
      std::move(problem), attemptOrdinal, initializerAssignmentAttempts, ledger,
      executionControl);
  if (!initialized)
    return retainSeedFailure(initialized.takeError(), ledger, selectedRouter);
  if (initializerAssignmentAttempts !=
      workSummary.initializerAssignmentAttempts)
    return llvm::createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "Spatial initializer counters disagree with the work ledger");
  const SpatialCandidateInitializerPreference initializerPreference =
      initialized->preference;
  SpatialCandidateStateHandle candidate = std::move(initialized->candidate);

  SpatialCandidateScratch candidateScratch;
  const SpatialCandidateState &seedCandidate = *candidate;
  std::uint64_t costBytes = 0;
  const auto recordCandidateScratch = llvm::scope_exit([&] {
    if (!std::holds_alternative<SpatialSequentialRouting>(selectedRouter))
      return;
    std::uint64_t bytes = seedCandidate.retainedRoutingStorageBytes();
    const auto add = [&](std::uint64_t amount) {
      bytes +=
          std::min(amount, std::numeric_limits<std::uint64_t>::max() - bytes);
    };
    add(candidateScratch.retainedStorageBytes());
    add(costBytes);
    workSummary.sequentialRoutingStorageBytes = bytes;
  });
  if (llvm::Error error = candidateScratch.prepare(candidate->problem()))
    return std::move(error);

  auto costs = SpatialRouteCostState::create(*candidate);
  if (!costs)
    return costs.takeError();
  const auto recordCostScratch = llvm::scope_exit([&] {
    if (std::holds_alternative<SpatialSequentialRouting>(selectedRouter))
      costBytes = costs->retainedStorageBytes();
  });

  SpatialPathFinderRouterScratch router;
  if (llvm::Error error =
          router.prepare(candidate->problem(), ledger, executionControl))
    return std::move(error);

  const ResolvedPnrRoutingPolicy &policy =
      candidate->problem().config().policy().search.routing;
  auto routing = router.routeToClosure(
      *candidate, candidateScratch, *costs,
      {policy.endpointExpansionLimit, policy.negotiationIterationLimit,
       policy.noProgressIterationLimit, policy.noProgressTrendWindow},
      evaluationPriorities,
      SpatialRoutingClosureRequirement::PolicyAdmittedTemporary,
      selectedRouter);
  const bool routingSucceeded = static_cast<bool>(routing);
  if ((routingSucceeded ||
       std::holds_alternative<SpatialSequentialRouting>(selectedRouter)) &&
      (workSummary.endpointExpansions != router.endpointExpansionCount() ||
       workSummary.negotiationIterations != router.negotiationIterationCount()))
    return llvm::joinErrors(
        routing.takeError(),
        llvm::createStringError(
            std::make_error_code(std::errc::invalid_argument),
            "Spatial seed routing counters disagree with the work ledger"));
  if (!routingSucceeded) {
    const bool admitsUnrouted = llvm::is_contained(
        candidate->problem().config().policy().temporaryViolations.admitted,
        ResolvedPnrViolationKind::UnroutedObligation);
    if (!admitsUnrouted)
      return retainSeedFailure(routing.takeError(), ledger, selectedRouter);
    auto retained = retainRolledBackInitializer(routing.takeError());
    if (!retained)
      return retainSeedFailure(retained.takeError(), ledger, selectedRouter);
    if (!*retained)
      return llvm::createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "initial Spatial routing failure has no classification");
  }
  if (llvm::Error error = candidate->verify())
    return std::move(error);
  if (llvm::Error error = ledger.consume(SpatialPnrWorkKind::SeedAttempt))
    return std::move(error);
  return SpatialPathFinderSeed{std::move(candidate), attemptOrdinal,
                               initializerPreference};
}

} // namespace

llvm::Expected<SpatialPathFinderSeed>
createSpatialRestartSeed(FrozenSpatialPnrProblemHandle problem,
                         std::uint32_t attemptOrdinal,
                         SpatialPathFinderSeedWorkSummary &workSummary,
                         ExecutionControlView executionControl) {
  const auto *options =
      problem ? problem->config().policy().search.spatialAnnealingOptions()
              : nullptr;
  return createSeed(
      std::move(problem), attemptOrdinal, workSummary, {}, executionControl,
      options ? options->routing
              : SpatialAnnealingRouting(SpatialPathFinderRouting{}));
}

llvm::Expected<SpatialPathFinderSeed>
createPathFinderSpatialSeed(FrozenSpatialPnrProblemHandle problem,
                            std::uint32_t attemptOrdinal,
                            SpatialPathFinderSeedWorkSummary &workSummary,
                            llvm::ArrayRef<RouteCost> evaluationPriorities,
                            ExecutionControlView executionControl) {
  if (problem &&
      usesSequentialSpatialRouting(problem->config().policy().search)) {
    workSummary = {};
    return llvm::createStringError(
        llvm::errc::invalid_argument,
        "PathFinder seed requires a configuration that selects PathFinder");
  }
  return createSeed(std::move(problem), attemptOrdinal, workSummary,
                    evaluationPriorities, executionControl,
                    SpatialPathFinderRouting{});
}

llvm::Expected<SpatialPathFinderSeed> createCanonicalPathFinderSpatialSeed(
    FrozenSpatialPnrProblemHandle problem,
    SpatialPathFinderSeedWorkSummary &workSummary,
    llvm::ArrayRef<RouteCost> evaluationPriorities) {
  return createPathFinderSpatialSeed(std::move(problem), 0, workSummary,
                                     evaluationPriorities);
}

} // namespace loom::pnr
