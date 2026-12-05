#ifndef LOOM_LIB_PNR_SPATIALTAGASSIGNMENTSTATE_H
#define LOOM_LIB_PNR_SPATIALTAGASSIGNMENTSTATE_H

#include "Fabric/IR/PhysicalTag.h"
#include "PnR/PhysicalTagKeyedMap.h"
#include "PnR/SpatialTagAssignment.h"

#include "SpatialSwitchRowPacking.h"
#include "SpatialTagColoring.h"

#include "llvm/ADT/DenseMap.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace loom::pnr::detail {

class SpatialTagConstraintModel;

std::optional<std::uint64_t>
spatialTagVerificationScratchBound(const FrozenSpatialPnrProblem &problem);

struct SpatialTagUpdateStorageBound final {
  std::uint64_t liveIndex;
  std::uint64_t journal;
  std::uint64_t tentativeProjection;
  std::uint64_t tentativeSummaries;
  std::uint64_t liveInventory;
};

std::optional<SpatialTagUpdateStorageBound>
spatialTagUpdateStorageBound(const FrozenSpatialPnrProblem &problem);

/// Sorted-by-value occupancy of one match domain: the tag vertices resident
/// under each Physical Tag value.
using SpatialTagDomainOccupancy =
    PhysicalTagKeyedMap<std::vector<SpatialTagVertexRef>>;

struct SpatialTagNetState final {
  SpatialTagContinuityProjection continuity;
  std::vector<std::optional<llvm::APInt>> values;
};

struct SpatialTagAssignmentScratchStorage final {
  const FrozenSpatialPnrProblem *problem = nullptr;
  std::vector<SpatialTagNetState> stagedNets;
  std::vector<std::vector<std::optional<llvm::APInt>>> stagedValues;
  std::vector<PnrIndex> touchedRoutes;
  std::vector<PnrIndex> routedNets;
  std::vector<PnrIndex> valueOnlyNets;
  std::vector<PnrIndex> rebuiltNets;
  std::vector<PnrIndex> synchronizedNets;
  std::vector<PnrIndex> changedDomains;
  std::vector<std::uint8_t> oldNetReadiness;
  SpatialTagContinuityScratch continuityScratch;
  SpatialTagInterferenceUpdateScratch interferenceScratch;
  std::optional<SpatialTagInterferenceProjection> previousInterference;
  SpatialTagColoringCache stagedColoringCache;
  bool coloringCacheActive = false;
  bool active = false;
};

struct SpatialTagAssignmentStateStorage final {
  const FrozenSpatialPnrProblem *problem = nullptr;
  const SpatialTagConstraintModel *constraints = nullptr;
  bool hasTaggedTransport = false;
  std::vector<SpatialTagNetState> nets;
  std::vector<SpatialTagDomainOccupancy> occupancy;
  SpatialTagInterferenceProjection interference;
  SpatialTagColoringCache coloringCache;
  std::vector<PnrIndex> residentCounts;
  std::vector<std::uint8_t> classBuilt;
  std::vector<std::uint8_t> netReadiness;
  std::uint64_t unassignedCount = 0;
  std::uint64_t conflictCount = 0;
  std::uint64_t residentCapacityOveruse = 0;
};

inline llvm::ArrayRef<PnrIndex> tagSegmentDomains(const SpatialTagNetState &net,
                                                  PnrIndex segment) {
  const auto offsets = net.continuity.segmentDomainOffsets();
  assert(segment + 1 < offsets.size());
  return net.continuity.segmentDomains().slice(
      offsets[segment], offsets[segment + 1] - offsets[segment]);
}

inline SpatialTagVertexRef
tagColoringVertexRef(SpatialTagColoringVertexIdentity identity) {
  return {static_cast<PnrIndex>(identity.owner),
          static_cast<SpatialTagContinuityOriginKind>(identity.originKind),
          static_cast<PnrIndex>(identity.origin)};
}

llvm::Error synchronizeIndependentColoringCache(
    SpatialTagAssignmentStateStorage &storage,
    llvm::ArrayRef<SpatialTagValueUpdate> valueUpdates);

inline std::uint64_t
tagDomainResidentOveruse(PnrIndex count,
                         std::optional<std::uint64_t> capacity) {
  return capacity && count > *capacity ? count - *capacity : 0;
}

std::uint64_t
tagDomainConflictCount(llvm::ArrayRef<SpatialTagDomainOccupancy> occupancy,
                       const SpatialTagInterferenceProjection &interference,
                       PnrIndex domain);

llvm::Expected<SpatialTagAssignmentSummary>
summarizeTagAssignmentState(const SpatialTagAssignmentStateStorage &storage,
                            bool includeDomainDetails);
llvm::Expected<SpatialTagAssignmentDelta>
summarizeTagAssignmentDelta(const SpatialTagAssignmentStateStorage &storage,
                            llvm::ArrayRef<PnrIndex> logicalNets,
                            llvm::ArrayRef<PnrIndex> changedDomains);

} // namespace loom::pnr::detail

#endif // LOOM_LIB_PNR_SPATIALTAGASSIGNMENTSTATE_H
