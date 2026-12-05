#ifndef LOOM_PNR_PLACEMENT_REALIZATIONNEIGHBORHOOD_H
#define LOOM_PNR_PLACEMENT_REALIZATIONNEIGHBORHOOD_H

#include "PnR/SpatialActionDomain.h"

#include "llvm/ADT/SmallVector.h"

#include <array>
#include <tuple>

namespace loom::pnr::detail {

struct SpatialAnnealingProposal final {
  llvm::SmallVector<SpatialMappingAction, 3> actions;
  bool releasedBindings = false;
};

struct SpatialBindingBatchKey final {
  std::array<std::array<std::uint64_t, 6>, 3> actions{};
  std::size_t size = 0;

  friend bool operator<(const SpatialBindingBatchKey &left,
                        const SpatialBindingBatchKey &right) {
    return std::tie(left.size, left.actions) <
           std::tie(right.size, right.actions);
  }
};

SpatialBindingBatchKey
spatialBindingBatchKey(llvm::ArrayRef<SpatialMappingAction> actions);

bool selectsCompositeRealizationNeighborhood(
    const SpatialAnnealingAlgorithm *algorithm);

std::uint64_t
spatialEligibleRealizationCount(const FrozenSpatialPnrProblem &problem,
                                llvm::ArrayRef<PnrIndex> currentChoices);

std::uint32_t spatialUnbindingCap(
    std::uint32_t maximum, std::optional<std::uint64_t> currentTemperature,
    std::uint64_t initialTemperature, std::uint64_t minimumTemperature);

llvm::Expected<std::optional<SpatialAnnealingProposal>>
proposeSpatialNeighborhood(
    const FrozenSpatialPnrProblem &problem,
    const SpatialActionDomainScratch &domain,
    const ResolvedPnrActionProposalPolicy &policy,
    const SpatialAnnealingAlgorithm *algorithm,
    DeterministicPnrRandomStream &stream, ExecutionControlView executionControl,
    SpatialPlacementDistance *distance = nullptr,
    std::optional<std::uint64_t> currentTemperature = std::nullopt,
    std::uint64_t initialTemperature = 0, std::uint64_t minimumTemperature = 0);

llvm::Expected<std::size_t>
spatialBindingBatchScratchBytes(const FrozenSpatialPnrProblem &problem);

} // namespace loom::pnr::detail

#endif // LOOM_PNR_PLACEMENT_REALIZATIONNEIGHBORHOOD_H
