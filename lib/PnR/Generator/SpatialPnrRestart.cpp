#include "SpatialPnrRestart.h"

#include "Common/MappingDebugLog.h"
#include "InitializerRelationSolver.h"
#include "PnR/MappingObjective.h"
#include "PnR/SpatialAnnealingSearch.h"
#include "PnR/SpatialPnrStages.h"
#include "SpatialBindingRelationModel.h"
#include "SpatialPnrAccounting.h"
#include "SpatialProgressIndex.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <ctime>
#include <limits>
#include <system_error>
#include <utility>

namespace loom::pnr {
namespace {

using namespace detail;

using AttemptFailureKind = SpatialRestartSeedFailureKind;

struct AttemptFailure final {
  AttemptFailureKind kind = AttemptFailureKind::Internal;
  std::string diagnostic;
  std::optional<detail::InitializerRelationHallWitness> hallWitness;
};

std::string errorMessage(const llvm::ErrorInfoBase &error) {
  std::string message;
  llvm::raw_string_ostream stream(message);
  error.log(stream);
  return stream.str();
}

AttemptFailure classifyAttemptFailure(llvm::Error error) {
  AttemptFailure result;
  llvm::handleAllErrors(
      std::move(error),
      [&](const detail::InitializerRelationSolveFailure &failure) {
        switch (failure.kind()) {
        case detail::InitializerRelationSolveFailureKind::ProvenInfeasible:
          result.kind = AttemptFailureKind::ProvenInfeasible;
          break;
        case detail::InitializerRelationSolveFailureKind::FixedRootInfeasible:
          result.kind = AttemptFailureKind::Rejected;
          break;
        case detail::InitializerRelationSolveFailureKind::WorkLimit:
          result.kind = AttemptFailureKind::SemanticLimit;
          break;
        }
        result.diagnostic = errorMessage(failure);
        result.hallWitness = failure.hallWitness();
      },
      [&](const EndpointRouteSearchFailure &failure) {
        switch (failure.kind()) {
        case EndpointRouteSearchFailureKind::Unreachable:
          result.kind = AttemptFailureKind::Rejected;
          break;
        case EndpointRouteSearchFailureKind::WorkLimit:
        case EndpointRouteSearchFailureKind::CostRangeExhausted:
          result.kind = AttemptFailureKind::SemanticLimit;
          break;
        case EndpointRouteSearchFailureKind::Invalid:
          result.kind = AttemptFailureKind::Internal;
          break;
        case EndpointRouteSearchFailureKind::ArithmeticOverflow:
          result.kind = AttemptFailureKind::Internal;
          break;
        }
        result.diagnostic = errorMessage(failure);
      },
      [&](const RoutingNegotiationError &failure) {
        result.kind = AttemptFailureKind::Internal;
        result.diagnostic = errorMessage(failure);
      },
      [&](const SpatialPathFinderClosureFailure &failure) {
        switch (failure.kind()) {
        case SpatialPathFinderClosureFailure::Kind::NonClosure:
        case SpatialPathFinderClosureFailure::Kind::NoProgress:
          result.kind = AttemptFailureKind::SemanticLimit;
          break;
        case SpatialPathFinderClosureFailure::Kind::Interrupted:
          result.kind = AttemptFailureKind::Interrupted;
          break;
        case SpatialPathFinderClosureFailure::Kind::RegionalLimit:
        case SpatialPathFinderClosureFailure::Kind::FixedTerminalCapacityCut:
          result.kind = AttemptFailureKind::Rejected;
          break;
        case SpatialPathFinderClosureFailure::Kind::
            SelectedCombinationalHandshakeCycle:
          result.kind = AttemptFailureKind::Internal;
          break;
        }
        result.diagnostic = errorMessage(failure);
      },
      [&](const SpatialActionTransitionFailure &failure) {
        switch (failure.kind()) {
        case SpatialActionTransitionFailureKind::WorkLimit:
          result.kind = AttemptFailureKind::SemanticLimit;
          break;
        case SpatialActionTransitionFailureKind::Interrupted:
          result.kind = AttemptFailureKind::Interrupted;
          break;
        case SpatialActionTransitionFailureKind::IntrinsicInvalid:
          result.kind = AttemptFailureKind::Rejected;
          break;
        }
        result.diagnostic = errorMessage(failure);
      },
      [&](const SpatialGlobalRoutingClosureFailure &failure) {
        result.kind = AttemptFailureKind::Rejected;
        result.diagnostic = errorMessage(failure);
      },
      [&](const llvm::ErrorInfoBase &failure) {
        result.kind = AttemptFailureKind::Internal;
        result.diagnostic = errorMessage(failure);
      });
  return result;
}

void emitActiveHandshakeStatistics(
    const HandshakeActiveDemandStatistics &statistics, std::uint32_t attempt) {
  mapping_debug::emit(
      mapping_debug::Level::Summary, mapping_debug::Stage::SpatialPnr,
      mapping_debug::Event::DerivedContext, [&](llvm::json::Object &fields) {
        fields["context_kind"] = "spatial_active_handshake";
        fields["candidate_attempt"] = attempt;
        fields["cache_hits"] = 0;
        fields["cache_misses"] = statistics.constructionCount;
        fields["construction_count"] = statistics.constructionCount;
        fields["construction_time_ns"] = statistics.constructionNanoseconds;
        fields["retained_bytes"] = statistics.retainedBytes;
        fields["deterministic_work"] = statistics.deterministicWork;
        fields["active_fragment_count"] = statistics.activeFragmentCount;
        fields["materialized_node_count"] = statistics.materializedNodeCount;
        fields["materialized_arc_count"] = statistics.materializedArcCount;
        fields["fabric_unconditional_arc_count"] =
            statistics.fabricUnconditionalArcCount;
        fields["materialized_contribution_count"] =
            statistics.materializedContributionCount;
        fields["transaction_closure_count"] =
            statistics.transactionClosureCount;
        fields["transaction_inserted_arc_count"] =
            statistics.transactionInsertedArcCount;
        fields["transaction_removed_arc_count"] =
            statistics.transactionRemovedArcCount;
        fields["transaction_affected_node_count"] =
            statistics.transactionAffectedNodeCount;
        fields["transaction_affected_rank_span"] =
            statistics.transactionAffectedRankSpan;
        fields["cached_verification_count"] =
            statistics.cachedVerificationCount;
        fields["cold_verification_construction_count"] =
            statistics.coldVerificationConstructionCount;
        fields["cold_verification_construction_time_ns"] =
            statistics.coldVerificationConstructionNanoseconds;
      });
}

llvm::Expected<std::optional<ResolvedPnrViolationKind>>
firstFinalViolation(const SpatialCandidateState &candidate) {
  for (std::uint32_t ordinal = 0; ordinal != resolvedPnrViolationKindCount;
       ++ordinal) {
    const auto kind = static_cast<ResolvedPnrViolationKind>(ordinal);
    auto value = spatialMappingViolationValue(candidate, kind);
    if (!value)
      return value.takeError();
    if (*value != 0)
      return std::optional<ResolvedPnrViolationKind>(kind);
  }
  return std::optional<ResolvedPnrViolationKind>();
}

std::string violationDiagnostic(ResolvedPnrViolationKind kind) {
  const auto violations = mappingViolationDescriptors();
  return (llvm::Twine("candidate retained final Mapping violation ") +
          violations[static_cast<std::uint32_t>(kind)].spelling)
      .str();
}

SpatialRestartResult restartInternal(InternalSpatialPnrGenerationReason reason,
                                     SpatialPnrGenerationAccounting accounting,
                                     const llvm::Twine &diagnostic) {
  return {SpatialRestartDisposition::Internal,
          std::move(accounting),
          nullptr,
          false,
          reason,
          diagnostic.str()};
}

SpatialRestartResult restartInternal(InternalSpatialPnrGenerationReason reason,
                                     SpatialPnrGenerationAccounting accounting,
                                     llvm::Error error) {
  const bool resourceExhausted = error.isA<SpatialAnnealingScratchExhausted>();
  auto result = restartInternal(reason, std::move(accounting),
                                llvm::toString(std::move(error)));
  if (resourceExhausted)
    result.abort = SpatialPnrExecutionAbort::ResourceExhausted;
  return result;
}

SpatialRestartResult restartInterrupted(
    SpatialPnrInterruptionStage stage,
    SpatialPnrGenerationAccounting accounting,
    SpatialCandidateStateHandle candidate = nullptr,
    std::string diagnostic = "execution control requested stop") {
  SpatialRestartResult result;
  result.disposition = SpatialRestartDisposition::Interrupted;
  result.accounting = std::move(accounting);
  result.candidate = std::move(candidate);
  result.diagnostic = std::move(diagnostic);
  result.interruptionStage = stage;
  return result;
}

/// Emits one place-and-route report per restart on scope exit: per-phase
/// elapsed time plus the final resource occupancy and congestion state of the
/// observed candidate. Restart failure diagnostics carry the typed outcome
/// separately; both join on the restart ordinal.
class SpatialRestartReporter final {
public:
  explicit SpatialRestartReporter(std::uint32_t attempt) : attempt_(attempt) {}
  SpatialRestartReporter(const SpatialRestartReporter &) = delete;
  SpatialRestartReporter &operator=(const SpatialRestartReporter &) = delete;

  ~SpatialRestartReporter() {
    mapping_debug::emit(
        mapping_debug::Level::Summary, mapping_debug::Stage::SpatialPnr,
        mapping_debug::Event::Statistics, [&](llvm::json::Object &fields) {
          fields["statistics_kind"] = "spatial_restart_report";
          fields["restart"] = attempt_;
          fields["seed_ns"] = seedNanoseconds;
          fields["annealing_ns"] = annealingNanoseconds;
          fields["exact_repair_ns"] = tailTiming.exactRepairNanoseconds;
          fields["exact_repair_thread_cpu_ns"] =
              tailTiming.exactRepairThreadCpuNanoseconds;
          fields["exact_repair_route_expansions"] =
              tailTiming.exactRepairRouteExpansions;
          fields["exact_repair_replay_expansions"] =
              tailTiming.exactRepairReplayExpansions;
          if (terminationCause)
            fields["termination_cause"] =
                mapping_debug::closureStatusSpelling(*terminationCause);
          fields["final_closure_ns"] = tailTiming.finalClosureNanoseconds;
          fields["verification_ns"] = tailTiming.verificationNanoseconds;
          if (!captured_)
            return;
          for (auto &entry : *captured_)
            fields[entry.first] = std::move(entry.second);
        });
  }

  /// The terminal restart disposition moves the candidate handle into its
  /// result, so the reporter snapshots the candidate-derived fields while the
  /// candidate is still owned instead of reading a handle the caller may have
  /// already emptied.
  void capture(const SpatialCandidateState &candidate,
               const FrozenSpatialPnrProblem &problem) {
    llvm::json::Object fields;
    fields["unrouted_obligations"] = candidate.unroutedObligationCount();
    fields["hard_progress_violation"] = candidate.hardProgressViolation();
    fields["progress_proof_debt_witnesses"] =
        candidate.progressProofDebtWitnessCount();
    fields["progress_capacity_shortfall"] =
        candidate.progressCapacityShortfall();
    fields["progress_route_anchors"] = candidate.progressRouteAnchorCount();
    fields["runtime_counterexample_violations"] =
        candidate.runtimeCounterexampleViolation();
    fields["selected_handshake_violations"] =
        candidate.selectedHandshakeViolation();
    std::uint64_t registerFifoTransfers = 0;
    for (PnrIndex logicalNet = 0;
         logicalNet < problem.transfers().logicalNets().size(); ++logicalNet)
      registerFifoTransfers += candidate.usesRegisterFifo(logicalNet);
    fields["register_fifo_transfers"] = registerFifoTransfers;
    fields["shared_finite_buffer_conflicts"] =
        candidate.progress().sharedFiniteBufferConflictCount();
    fields["route_dependency_violations"] =
        candidate.progress().routeDependencyViolationCount();
    fields["transport_closure_violation"] =
        candidate.hasTransportClosureViolation();
    fields["atomic_capacity_overuse"] = candidate.atomicCapacityOveruse();
    fields["static_schedule_pressure"] = candidate.staticSchedulePressure();
    fields["route_capacity_overuse"] = candidate.routeCapacityOveruse();
    fields["tag_unassigned"] = candidate.tagUnassignedCount();
    fields["tag_conflicts"] = candidate.tagConflictCount();
    fields["tag_resident_overuse"] = candidate.tagResidentCapacityOveruse();
    fields["worst_route_arrival_delay_quanta"] =
        candidate.worstRouteArrivalDelayQuanta();
    fields["total_route_negative_slack_quanta"] =
        candidate.totalRouteNegativeSlackQuanta();
    const auto dimensions = problem.resources().capacityDimensions();
    std::uint64_t usedUnits = 0;
    std::uint64_t totalUnits = 0;
    std::uint64_t overusedDimensions = 0;
    std::uint64_t maximumOveruse = 0;
    for (PnrIndex dimension = 0; dimension < dimensions.size(); ++dimension) {
      usedUnits += candidate.routeCapacityUsageRaw(dimension);
      totalUnits += dimensions[dimension].capacity;
      const std::uint64_t overuse =
          candidate.routeCapacityOveruseRaw(dimension);
      overusedDimensions += overuse != 0;
      maximumOveruse = std::max(maximumOveruse, overuse);
    }
    fields["route_capacity_dimensions"] =
        static_cast<std::uint64_t>(dimensions.size());
    fields["route_capacity_used_units"] = usedUnits;
    fields["route_capacity_total_units"] = totalUnits;
    fields["route_capacity_overused_dimensions"] = overusedDimensions;
    fields["route_capacity_maximum_overuse"] = maximumOveruse;
    const auto contexts = problem.capacity().computeInstructionContextOveruse();
    llvm::DenseSet<PnrIndex> usedContexts;
    const std::size_t realizationCount =
        problem.realizations().computeRealizations().size();
    for (PnrIndex realization = 0; realization < realizationCount;
         ++realization)
      usedContexts.insert(
          candidate.computeBinding(realization).instructionContext);
    fields["compute_realizations"] =
        static_cast<std::uint64_t>(realizationCount);
    fields["compute_contexts_used"] =
        static_cast<std::uint64_t>(usedContexts.size());
    fields["compute_contexts_total"] =
        static_cast<std::uint64_t>(contexts.size());
    fields["finite_buffer_owners"] = static_cast<std::uint64_t>(
        problem.progressIndex().finiteBufferOwners().size());
    if (auto witnesses =
            candidate.progress().finiteBufferConflictWitnesses(candidate)) {
      std::uint64_t routeArcAnchors = 0;
      std::uint64_t attachmentAnchors = 0;
      for (const SpatialFiniteBufferConflictWitness &witness : *witnesses)
        for (const SpatialProgressRouteAnchor &anchor : witness.routeAnchors) {
          if (anchor.kind == SpatialProgressRouteAnchorKind::RouteTreeArc)
            ++routeArcAnchors;
          else
            ++attachmentAnchors;
        }
      fields["conflict_witnesses"] =
          static_cast<std::uint64_t>(witnesses->size());
      fields["conflict_route_arc_anchors"] = routeArcAnchors;
      fields["conflict_attachment_anchors"] = attachmentAnchors;
    } else {
      llvm::consumeError(witnesses.takeError());
    }
    fields["logical_nets"] =
        static_cast<std::uint64_t>(problem.transfers().logicalNets().size());
    captured_ = std::move(fields);
  }

  void phase(std::uint64_t &slot) {
    const auto now = std::chrono::steady_clock::now();
    slot += std::chrono::duration_cast<std::chrono::nanoseconds>(now - mark_)
                .count();
    mark_ = now;
  }

  void restartClock() { mark_ = std::chrono::steady_clock::now(); }

  std::uint64_t seedNanoseconds = 0;
  std::uint64_t annealingNanoseconds = 0;
  SpatialRestartTailTiming tailTiming;
  std::optional<mapping_debug::ClosureStatus> terminationCause;

private:
  std::uint32_t attempt_;
  std::optional<llvm::json::Object> captured_;
  std::chrono::steady_clock::time_point mark_ =
      std::chrono::steady_clock::now();
};

SpatialRestartResult runSpatialRestartImpl(
    const FrozenSpatialPnrProblemHandle &problem, std::uint32_t attempt,
    ExecutionControlView executionControl,
    SpatialAnnealingSearchScratch &annealing, SpatialRestartTailScratch &tail,
    std::uint64_t &seedRoutingStorageBytes,
    SpatialPathFinderSeedHandoffHandle preparedSeedHandoff = nullptr) {
  SpatialPnrGenerationAccounting accounting;
  if (!preparedSeedHandoff && executionControl.stopRequested())
    return restartInterrupted(SpatialPnrInterruptionStage::SeedConstruction,
                              std::move(accounting));
  const SpatialPnrWorkLedgerView workLedger =
      canonicalSpatialWorkLedger(accounting);

  SpatialPathFinderSeedWorkSummary seedWork;
  const auto seedBegin = std::chrono::steady_clock::now();
  llvm::Expected<SpatialPathFinderSeed> seed = [&]() {
    if (!preparedSeedHandoff)
      return createSpatialRestartSeed(problem, attempt, seedWork,
                                      executionControl);
    if (preparedSeedHandoff->consumed)
      return llvm::Expected<SpatialPathFinderSeed>(llvm::createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Spatial seed handoff was consumed more than once"));
    if (preparedSeedHandoff->attemptOrdinal != attempt)
      return llvm::Expected<SpatialPathFinderSeed>(llvm::createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Spatial seed handoff ordinal does not match restart ordinal"));
    preparedSeedHandoff->consumed = true;
    seedWork = preparedSeedHandoff->workSummary;
    if (preparedSeedHandoff->seed) {
      auto prepared = llvm::Expected<SpatialPathFinderSeed>(
          std::move(*preparedSeedHandoff->seed));
      preparedSeedHandoff->seed.reset();
      return prepared;
    }
    if (preparedSeedHandoff->failure) {
      auto failure = llvm::Expected<SpatialPathFinderSeed>(
          std::move(*preparedSeedHandoff->failure));
      preparedSeedHandoff->failure.reset();
      return failure;
    }
    return llvm::Expected<SpatialPathFinderSeed>(llvm::createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "Spatial seed handoff contains neither a seed nor a failure"));
  }();
  seedRoutingStorageBytes = seedWork.sequentialRoutingStorageBytes;
  SpatialRestartReporter reporter(attempt);
  reporter.seedNanoseconds =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - seedBegin)
          .count();
  std::optional<AttemptFailure> seedFailure;
  if (!seed)
    seedFailure.emplace(classifyAttemptFailure(seed.takeError()));
  const bool seedAttemptCompleted =
      !seedFailure || (seedFailure->kind != AttemptFailureKind::Internal &&
                       seedFailure->kind != AttemptFailureKind::Interrupted);
  if (llvm::Error error = checkedSpatialPnrAdd(
          seedWork.plannedSeedAttempts, accounting.plannedSeedAttemptSlots,
          "planned seed attempt slots"))
    return restartInternal(
        InternalSpatialPnrGenerationReason::AccountingOverflow,
        std::move(accounting), std::move(error));
  if (llvm::Error error = checkedSpatialPnrAdd(seedWork.seedAttempts,
                                               accounting.seedAttemptSlots,
                                               "seed attempt slots"))
    return restartInternal(
        InternalSpatialPnrGenerationReason::AccountingOverflow,
        std::move(accounting), std::move(error));
  if (llvm::Error error =
          checkedSpatialPnrAdd(seedWork.plannedInitializerAssignmentAttempts,
                               accounting.plannedInitializerAssignmentAttempts,
                               "planned initializer assignment attempts"))
    return restartInternal(
        InternalSpatialPnrGenerationReason::AccountingOverflow,
        std::move(accounting), std::move(error));
  if (llvm::Error error =
          checkedSpatialPnrAdd(seedWork.initializerAssignmentAttempts,
                               accounting.initializerAssignmentAttempts,
                               "initializer assignment attempts"))
    return restartInternal(
        InternalSpatialPnrGenerationReason::AccountingOverflow,
        std::move(accounting), std::move(error));
  if (llvm::Error error =
          checkedSpatialPnrAdd(seedWork.plannedEndpointExpansions,
                               accounting.plannedEndpointExpansionSlots,
                               "planned seed endpoint expansions"))
    return restartInternal(
        InternalSpatialPnrGenerationReason::AccountingOverflow,
        std::move(accounting), std::move(error));
  if (llvm::Error error = checkedSpatialPnrAdd(
          seedWork.endpointExpansions, accounting.endpointExpansionSlots,
          "seed endpoint expansions"))
    return restartInternal(
        InternalSpatialPnrGenerationReason::AccountingOverflow,
        std::move(accounting), std::move(error));
  if (llvm::Error error =
          checkedSpatialPnrAdd(seedWork.plannedNegotiationIterations,
                               accounting.plannedNegotiationIterationSlots,
                               "planned seed negotiation iterations"))
    return restartInternal(
        InternalSpatialPnrGenerationReason::AccountingOverflow,
        std::move(accounting), std::move(error));
  if (llvm::Error error = checkedSpatialPnrAdd(
          seedWork.negotiationIterations, accounting.negotiationIterationSlots,
          "seed negotiation iterations"))
    return restartInternal(
        InternalSpatialPnrGenerationReason::AccountingOverflow,
        std::move(accounting), std::move(error));
  if (seedWork.plannedSeedAttempts != 1 || seedWork.seedAttempts > 1 ||
      (seedWork.seedAttempts != 0) != seedAttemptCompleted)
    return restartInternal(
        InternalSpatialPnrGenerationReason::SeedConstruction,
        std::move(accounting),
        "canonical seed owner completion disagrees with its typed outcome");
  if ((seedFailure && seedFailure->kind == AttemptFailureKind::Interrupted) ||
      executionControl.stopRequested())
    return restartInterrupted(SpatialPnrInterruptionStage::SeedConstruction,
                              std::move(accounting));
  if (seedFailure) {
    AttemptFailure failure = std::move(*seedFailure);
    if (failure.kind == AttemptFailureKind::ProvenInfeasible) {
      std::optional<SpatialGraphBoundaryEndpointHallDeficit> feedback;
      if (failure.hallWitness) {
        auto projected = problem->bindingRelations().projectGraphBoundaryHall(
            *failure.hallWitness);
        if (!projected)
          return restartInternal(
              InternalSpatialPnrGenerationReason::SeedConstruction,
              std::move(accounting), projected.takeError());
        if (*projected)
          feedback = SpatialGraphBoundaryEndpointHallDeficit{
              (**projected).inputDemandCount, (**projected).inputEndpointCount,
              (**projected).outputDemandCount,
              (**projected).outputEndpointCount};
      }
      SpatialRestartResult result{
          SpatialRestartDisposition::ProvenInfeasible,
          std::move(accounting),
          nullptr,
          false,
          InternalSpatialPnrGenerationReason::SeedConstruction,
          std::move(failure.diagnostic)};
      result.graphBoundaryEndpointHall = std::move(feedback);
      return result;
    }
    if (failure.kind == AttemptFailureKind::Internal)
      return restartInternal(
          InternalSpatialPnrGenerationReason::SeedConstruction,
          std::move(accounting), failure.diagnostic);
    return {SpatialRestartDisposition::Incomplete,
            std::move(accounting),
            nullptr,
            failure.kind == AttemptFailureKind::SemanticLimit,
            InternalSpatialPnrGenerationReason::SeedConstruction,
            std::move(failure.diagnostic)};
  }

  accounting.preparedSeeds = 1;
  reporter.restartClock();
  auto annealed = annealing.run(*seed, executionControl, workLedger);
  reporter.phase(reporter.annealingNanoseconds);
  if (!annealed)
    return restartInternal(InternalSpatialPnrGenerationReason::Annealing,
                           std::move(accounting), annealed.takeError());
  if (llvm::Error error = checkedSpatialPnrAdd(
          annealed->acceptedActionCount, accounting.annealingAcceptedActions,
          "annealing accepted Actions"))
    return restartInternal(
        InternalSpatialPnrGenerationReason::AccountingOverflow,
        std::move(accounting), std::move(error));
  if (annealed->interrupted)
    return restartInterrupted(SpatialPnrInterruptionStage::Annealing,
                              std::move(accounting),
                              std::move(seed->candidate));

  const auto handoff = annealed->repairReadyHandoff
                           ? SpatialSlotHandoff::RepairReady
                           : SpatialSlotHandoff::Ordinary;
  SpatialRestartTailResult finished =
      tail.run(*seed->candidate, attempt, handoff, accounting, executionControl,
               &reporter.tailTiming);
  reporter.terminationCause = finished.terminationCause;
  switch (finished.kind) {
  case SpatialRestartTailResult::Kind::Candidate: {
    reporter.capture(*seed->candidate, *problem);
    SpatialRestartResult result{
        SpatialRestartDisposition::Candidate, std::move(accounting),
        std::move(seed->candidate), finished.semanticLimitReached};
    result.terminationCause = finished.terminationCause;
    return result;
  }
  case SpatialRestartTailResult::Kind::Incomplete: {
    SpatialRestartResult result{SpatialRestartDisposition::Incomplete,
                                std::move(accounting),
                                std::move(seed->candidate),
                                finished.semanticLimitReached,
                                finished.owner,
                                std::move(finished.diagnostic)};
    result.terminationCause = finished.terminationCause;
    return result;
  }
  case SpatialRestartTailResult::Kind::Interrupted:
    return restartInterrupted(finished.interruptionStage, std::move(accounting),
                              std::move(seed->candidate),
                              std::move(finished.diagnostic));
  case SpatialRestartTailResult::Kind::Internal:
    return restartInternal(finished.owner, std::move(accounting),
                           finished.diagnostic);
  }
  llvm_unreachable("unknown restart tail result");
}

using TailKind = SpatialRestartTailResult::Kind;

SpatialRestartTailResult internal(InternalSpatialPnrGenerationReason owner,
                                  const llvm::Twine &diagnostic) {
  return {TailKind::Internal, false, owner, diagnostic.str()};
}

SpatialRestartTailResult internal(InternalSpatialPnrGenerationReason owner,
                                  llvm::Error error) {
  return internal(owner, llvm::toString(std::move(error)));
}

SpatialRestartTailResult incomplete(InternalSpatialPnrGenerationReason owner,
                                    bool semanticLimit,
                                    const llvm::Twine &diagnostic) {
  return {TailKind::Incomplete, semanticLimit, owner, diagnostic.str()};
}

SpatialRestartTailResult
routeExpansionBudgetExhausted(const llvm::Twine &diagnostic) {
  SpatialRestartTailResult result = incomplete(
      InternalSpatialPnrGenerationReason::ExactRepair, true, diagnostic);
  result.terminationCause =
      mapping_debug::ClosureStatus::RouteExpansionBudgetExhausted;
  return result;
}

/// Diagnostic only: CPU time of the calling thread, which runs the restart's
/// exact repair including its one-worker CP-SAT solves.
std::uint64_t threadCpuNanoseconds() {
  timespec now{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) != 0)
    return 0;
  return static_cast<std::uint64_t>(now.tv_sec) * 1000000000u +
         static_cast<std::uint64_t>(now.tv_nsec);
}

SpatialRestartTailResult
interrupted(SpatialPnrInterruptionStage stage,
            std::string diagnostic = "execution control requested stop") {
  SpatialRestartTailResult result;
  result.kind = TailKind::Interrupted;
  result.interruptionStage = stage;
  result.diagnostic = std::move(diagnostic);
  return result;
}

SpatialPnrInterruptionStage
initialTailStage(const SpatialCandidateState &candidate,
                 SpatialSlotHandoff handoff) {
  return candidate.atomicCapacityOveruse() != 0 ||
                 handoff == SpatialSlotHandoff::RepairReady
             ? SpatialPnrInterruptionStage::ExactRepair
             : SpatialPnrInterruptionStage::FinalClosure;
}

} // namespace

std::pair<detail::SpatialRestartSeedFailureKind, std::string>
detail::classifySpatialRestartSeedFailure(llvm::Error error) {
  if (error.isA<llvm::ErrorList>())
    return {SpatialRestartSeedFailureKind::Internal,
            llvm::toString(std::move(error))};
  auto classified = classifyAttemptFailure(std::move(error));
  return {classified.kind, std::move(classified.diagnostic)};
}

SpatialRestartTailResult SpatialRestartTailScratch::run(
    SpatialCandidateState &candidate, std::uint32_t attempt,
    SpatialSlotHandoff handoff, SpatialPnrGenerationAccounting &accounting,
    ExecutionControlView executionControl, SpatialRestartTailTiming *timing) {
  SpatialRestartTailTiming localTiming;
  SpatialRestartTailTiming &time = timing ? *timing : localTiming;
  const auto elapsed = [](std::chrono::steady_clock::time_point begin) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now() - begin)
        .count();
  };
  const SpatialPnrWorkLedgerView workLedger =
      canonicalSpatialWorkLedger(accounting);
  const auto &search = candidate.problem().config().policy().search;

  if (!candidate.isComplete())
    return internal(InternalSpatialPnrGenerationReason::CandidateVerification,
                    llvm::createStringError(
                        std::errc::invalid_argument,
                        "restart handoff requires a complete placement"));

  if (executionControl.stopRequested())
    return interrupted(initialTailStage(candidate, handoff));
  SpatialLocalTransferAdoptionStatistics adoption;
  if (llvm::Error error = localTransferAdoption_.run(
          candidate, attempt, adoption, closure_.actionExecutor_,
          executionControl, workLedger))
    return internal(InternalSpatialPnrGenerationReason::FinalClosure,
                    std::move(error));
  if (llvm::Error error = checkedSpatialPnrAdd(adoption.adopted,
                                               accounting.adoptedLocalTransfers,
                                               "adopted local transfers"))
    return internal(InternalSpatialPnrGenerationReason::AccountingOverflow,
                    std::move(error));
  if (adoption.interrupted)
    return interrupted(SpatialPnrInterruptionStage::FinalClosure);

  const bool exactRepairEnabled =
      search.exactRepair.kind != ResolvedPnrExactRepairKind::Disabled;
  DeterministicPnrRandomStream exactRepairStream =
      DeterministicPnrRandomStream::create(
          candidate.problem().config().policy().determinism.masterSeed, attempt,
          PnrRandomStreamPurpose::ExactRepair);
  bool transportRepairRequested = handoff == SpatialSlotHandoff::RepairReady;
  std::uint64_t routeExpansions = 0;
  bool keptFallbackAtRouteExpansionLimit = false;
  const bool observeCpu = mapping_debug::enabled(mapping_debug::Level::Summary);

  while (true) {
    const bool hasAtomicCapacityOveruse =
        candidate.atomicCapacityOveruse() != 0;
    if (executionControl.stopRequested())
      return interrupted(hasAtomicCapacityOveruse || transportRepairRequested
                             ? SpatialPnrInterruptionStage::ExactRepair
                             : SpatialPnrInterruptionStage::FinalClosure);
    if ((hasAtomicCapacityOveruse || transportRepairRequested) &&
        !exactRepairEnabled)
      return incomplete(
          InternalSpatialPnrGenerationReason::ExactRepair, false,
          hasAtomicCapacityOveruse
              ? "candidate retained atomic CapacityOveruse while exact repair "
                "is disabled"
              : "transport repair requested while exact repair is disabled");

    if (hasAtomicCapacityOveruse || transportRepairRequested) {
      transportRepairRequested = false;
      if (keptFallbackAtRouteExpansionLimit)
        return routeExpansionBudgetExhausted(
            "restart exact repair exhausted its route-expansion budget");
      if (accounting.exactRepairSolverCalls >=
          search.exactRepair.maxSolverCalls)
        return incomplete(
            InternalSpatialPnrGenerationReason::ExactRepair, true,
            "restart exact repair exhausted its solver-call budget");
      if (llvm::Error error = checkedSpatialPnrAdd(
              1, accounting.exactRepairInvocations, "exact-repair invocations"))
        return internal(InternalSpatialPnrGenerationReason::AccountingOverflow,
                        std::move(error));
      const std::uint64_t priorSolverCalls = accounting.exactRepairSolverCalls;
      const std::uint64_t remainingSolverCalls =
          search.exactRepair.maxSolverCalls - priorSolverCalls;
      const std::uint64_t remainingRouteExpansions =
          search.exactRepair.maxRouteExpansions - routeExpansions;
      const auto begin = std::chrono::steady_clock::now();
      const std::uint64_t cpuBegin = observeCpu ? threadCpuNanoseconds() : 0;
      auto repaired = repair_.repair(
          candidate, attempt, remainingSolverCalls, remainingRouteExpansions,
          exactRepairStream, workLedger, std::nullopt, executionControl);
      const std::uint64_t wallNanoseconds = elapsed(begin);
      const std::uint64_t cpuEnd = observeCpu ? threadCpuNanoseconds() : 0;
      const std::uint64_t cpuNanoseconds =
          cpuBegin && cpuEnd >= cpuBegin ? cpuEnd - cpuBegin : 0;
      time.exactRepairNanoseconds += wallNanoseconds;
      time.exactRepairThreadCpuNanoseconds += cpuNanoseconds;
      if (!repaired)
        return internal(InternalSpatialPnrGenerationReason::ExactRepair,
                        repaired.takeError());
      if (llvm::Error error =
              checkedSpatialPnrAdd(repaired->routeExpansions, routeExpansions,
                                   "exact-repair route expansions"))
        return internal(InternalSpatialPnrGenerationReason::AccountingOverflow,
                        std::move(error));
      if (routeExpansions > search.exactRepair.maxRouteExpansions)
        return internal(InternalSpatialPnrGenerationReason::ExactRepair,
                        "exact repair exceeded the route-expansion budget");
      time.exactRepairRouteExpansions = routeExpansions;
      if (llvm::Error error =
              checkedSpatialPnrAdd(repaired->fallbackReplayExpansions,
                                   time.exactRepairReplayExpansions,
                                   "exact-repair replay expansions"))
        return internal(InternalSpatialPnrGenerationReason::AccountingOverflow,
                        std::move(error));
      keptFallbackAtRouteExpansionLimit =
          repaired->keptFallbackAtRouteExpansionLimit;
      mapping_debug::emit(
          mapping_debug::Level::Summary, mapping_debug::Stage::SpatialPnr,
          mapping_debug::Event::Statistics, [&](llvm::json::Object &fields) {
            fields["statistics_kind"] = "spatial_exact_repair_invocation";
            fields["restart"] = attempt;
            fields["invocation"] = accounting.exactRepairInvocations;
            if (keptFallbackAtRouteExpansionLimit ||
                repaired->kind ==
                    SpatialExactRepairResultKind::RouteExpansionBudgetExhausted)
              fields["closure_status"] = mapping_debug::closureStatusSpelling(
                  mapping_debug::ClosureStatus::RouteExpansionBudgetExhausted);
            fields["logical_solver_calls"] = repaired->logicalSolverCalls;
            fields["route_expansions"] = repaired->routeExpansions;
            fields["forward_endpoint_expansions"] =
                repaired->endpointExpansions;
            fields["fallback_replay_expansions"] =
                repaired->fallbackReplayExpansions;
            fields["negotiation_iterations"] = repaired->negotiationIterations;
            fields["restart_route_expansions"] = routeExpansions;
            fields["max_route_expansions"] =
                search.exactRepair.maxRouteExpansions;
            fields["wall_ns"] = wallNanoseconds;
            fields["thread_cpu_ns"] = cpuNanoseconds;
          });
      if (repaired->kind == SpatialExactRepairResultKind::InternalError)
        return internal(InternalSpatialPnrGenerationReason::ExactRepair,
                        repaired->detail);
      if (repaired->logicalSolverCalls !=
              accounting.exactRepairSolverCalls - priorSolverCalls ||
          repaired->logicalSolverCalls > remainingSolverCalls)
        return internal(InternalSpatialPnrGenerationReason::ExactRepair,
                        "exact repair result disagrees with the restart "
                        "solver-call ledger");
      if (repaired->kind == SpatialExactRepairResultKind::TimedOut)
        return interrupted(SpatialPnrInterruptionStage::ExactRepair,
                           std::move(repaired->detail));
      if (executionControl.stopRequested())
        return interrupted(SpatialPnrInterruptionStage::ExactRepair);
      switch (repaired->kind) {
      case SpatialExactRepairResultKind::Repaired:
        if (repaired->logicalSolverCalls == 0)
          return internal(
              InternalSpatialPnrGenerationReason::ExactRepair,
              "successful exact repair consumed no logical solver call");
        mapping_debug::emit(
            mapping_debug::Level::Decision, mapping_debug::Stage::SpatialPnr,
            mapping_debug::Event::ActionOutcome,
            [&](llvm::json::Object &fields) {
              fields["search_scope"] = "restart_exact_repair";
              fields["restart"] = attempt;
              fields["solver_calls"] = repaired->solverCalls;
              fields["logical_solver_calls"] = repaired->logicalSolverCalls;
              fields["remaining_solver_calls"] =
                  remainingSolverCalls - repaired->logicalSolverCalls;
            });
        continue;
      case SpatialExactRepairResultKind::TimedOut:
        llvm_unreachable("exact-repair timeout handled as interruption");
      case SpatialExactRepairResultKind::UnknownBudgetExhausted:
      case SpatialExactRepairResultKind::RoutingIncomplete:
      case SpatialExactRepairResultKind::RegionTooLarge:
        return incomplete(InternalSpatialPnrGenerationReason::ExactRepair, true,
                          std::move(repaired->detail));
      case SpatialExactRepairResultKind::RouteExpansionBudgetExhausted:
        return routeExpansionBudgetExhausted(repaired->detail);
      case SpatialExactRepairResultKind::RegionInfeasibleUnderFixedBoundary:
      case SpatialExactRepairResultKind::ProofNotEstablished:
      case SpatialExactRepairResultKind::UnsupportedEncoding:
        return incomplete(InternalSpatialPnrGenerationReason::ExactRepair,
                          false, std::move(repaired->detail));
      case SpatialExactRepairResultKind::InternalError:
        llvm_unreachable("exact-repair internal failure handled above");
      }
    }

    if (llvm::Error error =
            workLedger.plan(SpatialPnrWorkKind::FinalClosureAttempt))
      return internal(InternalSpatialPnrGenerationReason::AccountingOverflow,
                      std::move(error));
    const auto begin = std::chrono::steady_clock::now();
    llvm::Error closureError =
        closure_.run(candidate, workLedger, executionControl);
    time.finalClosureNanoseconds += elapsed(begin);
    emitFinalClosureHandshakeProjectionStatistics(
        closure_.handshakeProjectionStatistics(), attempt,
        accounting.finalClosureAttempts);
    std::optional<AttemptFailure> closureFailure;
    if (closureError)
      closureFailure.emplace(classifyAttemptFailure(std::move(closureError)));
    const bool closureAttemptCompleted =
        !closureFailure ||
        (closureFailure->kind != AttemptFailureKind::Internal &&
         closureFailure->kind != AttemptFailureKind::Interrupted);
    if (closureAttemptCompleted)
      if (llvm::Error error =
              workLedger.consume(SpatialPnrWorkKind::FinalClosureAttempt))
        return internal(InternalSpatialPnrGenerationReason::AccountingOverflow,
                        std::move(error));
    if (closureFailure && closureFailure->kind == AttemptFailureKind::Internal)
      return internal(InternalSpatialPnrGenerationReason::FinalClosure,
                      std::move(closureFailure->diagnostic));
    if ((closureFailure &&
         closureFailure->kind == AttemptFailureKind::Interrupted) ||
        executionControl.stopRequested()) {
      return interrupted(SpatialPnrInterruptionStage::FinalClosure);
    }
    if (!closureFailure) {
      if (candidate.hasTransportClosureViolation()) {
        if (!exactRepairEnabled)
          return incomplete(
              InternalSpatialPnrGenerationReason::FinalClosure, false,
              "final routing closure retained a transport violation while "
              "exact repair is disabled");
        transportRepairRequested = true;
        continue;
      }
      if (candidate.atomicCapacityOveruse() == 0)
        break;
      continue;
    }

    AttemptFailure failure = std::move(*closureFailure);
    if (!exactRepairEnabled || !candidate.hasTransportClosureViolation()) {
      if (keptFallbackAtRouteExpansionLimit)
        return routeExpansionBudgetExhausted(failure.diagnostic);
      return incomplete(InternalSpatialPnrGenerationReason::FinalClosure,
                        failure.kind == AttemptFailureKind::SemanticLimit,
                        std::move(failure.diagnostic));
    }
    transportRepairRequested = true;
  }

  if (executionControl.stopRequested())
    return interrupted(SpatialPnrInterruptionStage::FinalClosure);
  const auto lengtheningBegin = std::chrono::steady_clock::now();
  auto lengthened =
      closure_.lengthenRoutes(candidate, attempt, executionControl);
  time.finalClosureNanoseconds += elapsed(lengtheningBegin);
  if (lengthened) {
    AttemptFailure failure = classifyAttemptFailure(std::move(lengthened));
    if (failure.kind == AttemptFailureKind::Interrupted)
      return interrupted(SpatialPnrInterruptionStage::FinalClosure);
    return internal(InternalSpatialPnrGenerationReason::FinalClosure,
                    failure.diagnostic);
  }

  if (executionControl.stopRequested())
    return interrupted(SpatialPnrInterruptionStage::CandidateVerification);
  const auto verificationBegin = std::chrono::steady_clock::now();
  if (llvm::Error error = candidate.verify())
    return internal(InternalSpatialPnrGenerationReason::CandidateVerification,
                    std::move(error));
  time.verificationNanoseconds += elapsed(verificationBegin);
  emitActiveHandshakeStatistics(
      candidate.handshake().materializationStatistics(), attempt);
  auto violation = firstFinalViolation(candidate);
  if (!violation)
    return internal(InternalSpatialPnrGenerationReason::CandidateVerification,
                    violation.takeError());
  if (*violation) {
    auto diagnostic = violationDiagnostic(**violation);
    if (keptFallbackAtRouteExpansionLimit)
      return routeExpansionBudgetExhausted(diagnostic);
    return incomplete(InternalSpatialPnrGenerationReason::CandidateVerification,
                      false, std::move(diagnostic));
  }
  if (executionControl.stopRequested())
    return interrupted(SpatialPnrInterruptionStage::CandidateVerification);
  SpatialRestartTailResult completed;
  if (keptFallbackAtRouteExpansionLimit) {
    completed.semanticLimitReached = true;
    completed.terminationCause =
        mapping_debug::ClosureStatus::RouteExpansionBudgetExhausted;
  }
  return completed;
}

std::size_t SpatialRestartTailScratch::retainedStorageBytes() const {
  std::uint64_t total = 0;
  const auto add = [&](std::size_t bytes) {
    total = bytes > std::numeric_limits<std::uint64_t>::max() - total
                ? std::numeric_limits<std::uint64_t>::max()
                : total + bytes;
  };
  add(localTransferAdoption_.retainedStorageBytes());
  add(repair_.retainedStorageBytes());
  add(closure_.retainedStorageBytes());
  return total;
}

SpatialRestartResult detail::runSpatialRestart(
    const FrozenSpatialPnrProblemHandle &problem, std::uint32_t attempt,
    ExecutionControlView executionControl,
    SpatialPathFinderSeedHandoffHandle preparedSeedHandoff) {
  SpatialAnnealingSearchScratch annealing;
  SpatialRestartTailScratch tail;
  std::uint64_t seedRoutingStorageBytes = 0;
  SpatialRestartResult result = runSpatialRestartImpl(
      problem, attempt, executionControl, annealing, tail,
      seedRoutingStorageBytes, std::move(preparedSeedHandoff));
  std::uint64_t candidateAndTailBytes = tail.retainedStorageBytes();
  if (result.candidate &&
      usesSequentialSpatialRouting(problem->config().policy().search))
    candidateAndTailBytes += std::min(
        result.candidate->retainedRoutingStorageBytes(),
        std::numeric_limits<std::uint64_t>::max() - candidateAndTailBytes);
  const auto withCandidateAndTail =
      [candidateAndTailBytes](std::uint64_t searchBytes) {
        return candidateAndTailBytes +
               std::min(searchBytes, std::numeric_limits<std::uint64_t>::max() -
                                         candidateAndTailBytes);
      };
  // Seed-local candidate and cost scratch are gone before annealing begins.
  // A restart that ends during seed construction may never prepare its tail.
  result.workerScratchRetainedBytes =
      std::max(seedRoutingStorageBytes,
               withCandidateAndTail(annealing.retainedStorageBytes()));
  result.workerScratchReservationBytes = std::max(
      seedRoutingStorageBytes,
      withCandidateAndTail(annealing.reservedStorageBytes(
          problem->config().policy().search.annealingSearch().annealing)));
  return result;
}

} // namespace loom::pnr
