#ifndef LOOM_PNR_GENERATOR_SPATIALPNREXECUTION_H
#define LOOM_PNR_GENERATOR_SPATIALPNREXECUTION_H

#include "Common/ExecutionControl.h"

#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>

namespace loom::pnr {
class FrozenSpatialPnrProblem;
struct SpatialActiveProblemStatistics;
namespace detail {

struct SpatialPnrWorkerAllocation final {
  std::uint32_t configuredWorkerCount = 1;
  std::uint32_t restartCount = 1;
  std::uint32_t actualWorkerCount = 1;
  std::uint64_t activeRouteGraphUnitCount = 1;
  std::uint64_t workerScratchReservationBytes = 0;
  std::uint64_t correctionScratchReservationBytes = 0;
  std::uint64_t maximumObservedWorkerScratchBytes = 0;
  std::uint64_t sharedProblemRetainedBytes = 0;
  std::uint64_t sharedPolicyParameterBytes = 0;
  std::optional<std::uint32_t> cpuLimitedWorkerCount;
  std::optional<std::uint32_t> memoryLimitedWorkerCount;
  std::uint32_t routeGraphLimitedWorkerCount = 1;
  bool serialPrefix = false;
  bool memoryCalibrated = false;
};

std::optional<std::uint64_t> spatialAttachmentReconciliationScratchBound(
    const FrozenSpatialPnrProblem &problem);

llvm::Expected<std::uint64_t>
boundSpatialAnnealingOptionScratch(const FrozenSpatialPnrProblem &problem);

std::uint32_t memoryLimitedWorkerCount(std::uint64_t workerMemoryBytes,
                                       std::uint64_t workerReservationBytes);

SpatialPnrWorkerAllocation resolveWorkerAllocation(
    std::uint32_t configuredWorkerCount, std::uint32_t restartCount,
    const SpatialActiveProblemStatistics &problemStatistics,
    std::uint64_t workerScratchReservationBytes,
    ExecutionResourceBudget executionBudget, bool memoryCalibrated,
    std::uint64_t sharedPolicyParameterBytes = 0,
    std::uint64_t sharedCorrectionBytes = 0);

void emitInvocationExecutionStatistics(
    const SpatialPnrWorkerAllocation &allocation,
    const SpatialActiveProblemStatistics &problemStatistics,
    ExecutionResourceBudget executionBudget,
    const ExecutionResourceTracker &resources, bool preparedSeedHandoff,
    bool borrowedInvocationPool);

} // namespace detail
} // namespace loom::pnr

#endif // LOOM_PNR_GENERATOR_SPATIALPNREXECUTION_H
