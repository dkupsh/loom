#include "SpatialPnrExecution.h"

#include "../SpatialBindingRelationModel.h"
#include "../SpatialTagAssignmentState.h"
#include "Common/MappingDebugLog.h"
#include "Placement/PlacementDistance.h"
#include "Placement/PlacementOrdering.h"
#include "Placement/RealizationNeighborhood.h"
#include "PnR/SpatialPathFinderRouter.h"
#include "PnR/SpatialPnrProblem.h"

#include "llvm/Support/CheckedArithmetic.h"

#include <algorithm>
#include <limits>
#include <system_error>

namespace loom::pnr::detail {

llvm::Expected<std::uint64_t>
boundSpatialAnnealingOptionScratch(const FrozenSpatialPnrProblem &problem) {
  const auto &search = problem.config().policy().search;
  const auto *options = search.spatialAnnealingOptions();
  if (!options)
    return 0;
  const auto placement =
      spatialInitialPlacementScratchBound(problem, options->initialPlacement);
  auto distance = spatialPlacementDistanceScratchBytes(problem);
  if (!distance)
    return distance.takeError();
  auto batches = spatialBindingBatchScratchBytes(problem);
  if (!batches)
    return batches.takeError();
  // A changed realization can release the full attachment closure even when
  // the proposal names only one binding. The retained executor solver's
  // reduced model is temporary and lives before the routing query.
  const auto &bindings = problem.bindingRelations();
  const auto &model = bindings.relations();
  const auto firstAttachment = bindings.portDecisionOffset();
  const auto attachmentSolve =
      search.annealingSearch().actionProposal.realizationBindingWeight
          ? InitializerRelationSolver::releasedChoiceScratchBound(
                model, firstAttachment, model.decisionCount(),
                model.decisionCount() - firstAttachment,
                search.initializer.assignmentAttemptLimitPerSeed,
                [](PnrIndex) { return true; })
          : std::optional<std::uint64_t>{0};
  std::optional<std::uint64_t> routing;
  if (attachmentSolve) {
    if (std::holds_alternative<SpatialPathFinderRouting>(options->routing)) {
      if (const auto tags = spatialTagVerificationScratchBound(problem))
        routing = std::max(*tags, *attachmentSolve);
    } else {
      routing = spatialSequentialRoutingScratchBound(
          problem, options->routing, search.routing.endpointExpansionLimit,
          *attachmentSolve);
    }
  }
  auto total = llvm::checkedAddUnsigned<std::uint64_t>(*distance, *batches);
  if (total && routing)
    total = llvm::checkedAddUnsigned(*total, *routing);
  if (total && placement)
    total = llvm::checkedAddUnsigned(*total, *placement);
  if (!total || !routing || !placement)
    return llvm::createStringError(
        std::errc::value_too_large,
        "Spatial annealing option scratch reservation overflows u64");
  return *total;
}

std::uint32_t memoryLimitedWorkerCount(std::uint64_t workerMemoryBytes,
                                       std::uint64_t workerReservationBytes) {
  if (workerReservationBytes == 0)
    return 1;
  return static_cast<std::uint32_t>(
      std::clamp(workerMemoryBytes / workerReservationBytes, UINT64_C(1),
                 std::uint64_t{std::numeric_limits<std::uint32_t>::max()}));
}

SpatialPnrWorkerAllocation resolveWorkerAllocation(
    std::uint32_t configuredWorkerCount, std::uint32_t restartCount,
    const SpatialActiveProblemStatistics &problemStatistics,
    std::uint64_t workerScratchReservationBytes,
    ExecutionResourceBudget executionBudget, bool memoryCalibrated,
    std::uint64_t sharedPolicyParameterBytes,
    std::uint64_t sharedCorrectionBytes) {
  SpatialPnrWorkerAllocation allocation;
  allocation.configuredWorkerCount = configuredWorkerCount;
  allocation.restartCount = restartCount;
  allocation.sharedPolicyParameterBytes = sharedPolicyParameterBytes;
  const auto saturatingAdd = [](std::uint64_t lhs, std::uint64_t rhs) {
    return rhs > std::numeric_limits<std::uint64_t>::max() - lhs
               ? std::numeric_limits<std::uint64_t>::max()
               : lhs + rhs;
  };
  allocation.sharedProblemRetainedBytes = saturatingAdd(
      problemStatistics.context.retainedBytes, sharedCorrectionBytes);
  allocation.activeRouteGraphUnitCount =
      saturatingAdd(saturatingAdd(problemStatistics.activeEndpointCount,
                                  problemStatistics.activeTraversalCount),
                    problemStatistics.activeRoutingArcCount);
  allocation.activeRouteGraphUnitCount =
      std::max(UINT64_C(1), allocation.activeRouteGraphUnitCount);
  allocation.routeGraphLimitedWorkerCount = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(allocation.activeRouteGraphUnitCount,
                              std::numeric_limits<std::uint32_t>::max()));
  allocation.workerScratchReservationBytes = workerScratchReservationBytes;
  allocation.actualWorkerCount =
      std::min({configuredWorkerCount, restartCount,
                allocation.routeGraphLimitedWorkerCount});
  if (executionBudget.cpuCores) {
    allocation.cpuLimitedWorkerCount = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(*executionBudget.cpuCores,
                                std::numeric_limits<std::uint32_t>::max()));
    allocation.actualWorkerCount = std::min(allocation.actualWorkerCount,
                                            *allocation.cpuLimitedWorkerCount);
  }
  if (executionBudget.memoryBytes) {
    const std::uint64_t sharedBytes = saturatingAdd(
        allocation.sharedProblemRetainedBytes, sharedPolicyParameterBytes);
    const std::uint64_t workerBytes =
        *executionBudget.memoryBytes > sharedBytes
            ? *executionBudget.memoryBytes - sharedBytes
            : 0;
    allocation.memoryLimitedWorkerCount = memoryLimitedWorkerCount(
        workerBytes, allocation.workerScratchReservationBytes);
    allocation.actualWorkerCount = std::min(
        allocation.actualWorkerCount, *allocation.memoryLimitedWorkerCount);
  }
  allocation.memoryCalibrated = memoryCalibrated;
  return allocation;
}

void emitInvocationExecutionStatistics(
    const SpatialPnrWorkerAllocation &allocation,
    const SpatialActiveProblemStatistics &problemStatistics,
    ExecutionResourceBudget executionBudget,
    const ExecutionResourceTracker &resources, bool preparedSeedHandoff,
    bool borrowedInvocationPool) {
  if (!mapping_debug::enabled(mapping_debug::Level::Summary))
    return;
  const ExecutionResourceStatistics observation = resources.observe();
  mapping_debug::emit(
      mapping_debug::Level::Summary, mapping_debug::Stage::SpatialPnr,
      mapping_debug::Event::Statistics, [&](llvm::json::Object &fields) {
        fields["statistics_kind"] = "spatial_pnr_execution";
        fields["prepared_seed_handoff"] = preparedSeedHandoff;
        fields["configured_worker_count"] = allocation.configuredWorkerCount;
        fields["restart_count"] = allocation.restartCount;
        fields["serial_prefix"] = allocation.serialPrefix;
        fields["worker_count"] = allocation.actualWorkerCount;
        fields["thread_count"] = allocation.actualWorkerCount;
        fields["active_route_graph_unit_count"] =
            allocation.activeRouteGraphUnitCount;
        fields["route_graph_limited_worker_count"] =
            allocation.routeGraphLimitedWorkerCount;
        fields["worker_scratch_reservation_bytes"] =
            allocation.workerScratchReservationBytes;
        fields["correction_scratch_reservation_bytes"] =
            allocation.correctionScratchReservationBytes;
        fields["maximum_observed_worker_scratch_bytes"] =
            allocation.maximumObservedWorkerScratchBytes;
        fields["shared_problem_retained_bytes"] =
            allocation.sharedProblemRetainedBytes;
        fields["shared_policy_parameter_bytes"] =
            allocation.sharedPolicyParameterBytes;
        fields["memory_calibrated"] = allocation.memoryCalibrated;
        if (allocation.cpuLimitedWorkerCount)
          fields["cpu_limited_worker_count"] =
              *allocation.cpuLimitedWorkerCount;
        else
          fields["cpu_limited_worker_count"] = nullptr;
        if (allocation.memoryLimitedWorkerCount)
          fields["memory_limited_worker_count"] =
              *allocation.memoryLimitedWorkerCount;
        else
          fields["memory_limited_worker_count"] = nullptr;
        if (executionBudget.memoryBytes)
          fields["memory_budget_bytes"] = *executionBudget.memoryBytes;
        else
          fields["memory_budget_bytes"] = nullptr;
        if (executionBudget.cpuCores)
          fields["cpu_budget_cores"] = *executionBudget.cpuCores;
        else
          fields["cpu_budget_cores"] = nullptr;
        fields["active_endpoint_count"] = problemStatistics.activeEndpointCount;
        fields["active_traversal_count"] =
            problemStatistics.activeTraversalCount;
        fields["active_routing_arc_count"] =
            problemStatistics.activeRoutingArcCount;
        fields["active_wall_time_ns"] = observation.activeWallTimeNanoseconds;
        if (observation.processCpuTimeDeltaNanoseconds)
          fields["process_cpu_time_delta_ns"] =
              *observation.processCpuTimeDeltaNanoseconds;
        else
          fields["process_cpu_time_delta_ns"] = nullptr;
        fields["resource_observation_scope"] = "process";
        fields["overlapping_frontier_process_observation"] =
            borrowedInvocationPool;
        fields["allocated_memory_bytes"] = observation.allocatedMemoryBytes;
        if (observation.peakResidentMemoryBytes)
          fields["peak_resident_memory_bytes"] =
              *observation.peakResidentMemoryBytes;
        else
          fields["peak_resident_memory_bytes"] = nullptr;
      });
}

} // namespace loom::pnr::detail
