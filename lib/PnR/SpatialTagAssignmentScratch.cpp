#include "SpatialTagAssignmentState.h"

#include "PnR/SpatialPnrProblem.h"

using namespace loom::pnr;

namespace {

using TagNetState = detail::SpatialTagNetState;

std::size_t
retainedTagValues(const std::vector<std::optional<llvm::APInt>> &values) {
  std::size_t bytes = values.capacity() * sizeof(std::optional<llvm::APInt>);
  for (const auto &value : values)
    if (value && !value->isSingleWord())
      bytes += value->getNumWords() * sizeof(std::uint64_t);
  return bytes;
}

std::size_t retainedBytes(const TagNetState &net) {
  return net.continuity.retainedStorageBytes() +
         net.values.capacity() * sizeof(std::optional<llvm::APInt>);
}

std::size_t
retainedBytes(const ::loom::pnr::detail::SpatialTagColoringCache &cache) {
  std::size_t bytes =
      cache.components.capacity() *
      sizeof(::loom::pnr::detail::SpatialTagColoringComponentCache);
  for (const auto &component : cache.components) {
    bytes += component.identities.capacity() *
                 sizeof(::loom::pnr::detail::SpatialTagColoringVertexIdentity) +
             component.vertices.capacity() *
                 sizeof(::loom::pnr::detail::SpatialTagColoringVertex) +
             component.domainOffsets.capacity() * sizeof(PnrIndex) +
             component.domains.capacity() * sizeof(PnrIndex) +
             component.intervalOffsets.capacity() * sizeof(PnrIndex) +
             component.intervals.capacity() *
                 sizeof(::loom::pnr::detail::SpatialTagColoringInterval) +
             component.conflictOffsets.capacity() * sizeof(PnrIndex) +
             component.conflicts.capacity() * sizeof(PnrIndex) +
             component.values.capacity() * sizeof(std::optional<llvm::APInt>);
  }
  return bytes;
}

} // namespace

std::size_t SpatialTagAssignmentState::retainedStorageBytes() const {
  std::size_t bytes =
      sizeof(*storage_) + storage_->nets.capacity() * sizeof(TagNetState) +
      storage_->occupancy.capacity() *
          sizeof(detail::SpatialTagDomainOccupancy) +
      storage_->residentCounts.capacity() * sizeof(PnrIndex) +
      storage_->classBuilt.capacity() + storage_->netReadiness.capacity() +
      storage_->interference.retainedStorageBytes() +
      retainedBytes(storage_->coloringCache);
  for (const auto &net : storage_->nets)
    bytes +=
        net.continuity.retainedStorageBytes() + retainedTagValues(net.values);
  for (const auto &domain : storage_->occupancy) {
    bytes += domain.retainedBytes();
    for (const auto &[tag, vertices] : domain)
      bytes += vertices.capacity() * sizeof(detail::SpatialTagVertexRef);
  }
  for (const auto &component : storage_->coloringCache.components)
    for (const auto &value : component.values)
      if (value && !value->isSingleWord())
        bytes += value->getNumWords() * sizeof(std::uint64_t);
  return bytes;
}

SpatialTagAssignmentScratch::SpatialTagAssignmentScratch()
    : storage_(std::make_unique<detail::SpatialTagAssignmentScratchStorage>()) {
}

SpatialTagAssignmentScratch::~SpatialTagAssignmentScratch() {
  assert(!storage_->active &&
         "destroying Physical Tag scratch during an active transaction");
}

llvm::Error
SpatialTagAssignmentScratch::prepare(const FrozenSpatialPnrProblem &problem) {
  if (storage_->active)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "cannot prepare scratch during an active transaction");
  storage_->problem = &problem;
  storage_->stagedNets.resize(problem.transfers().logicalNets().size());
  storage_->stagedValues.resize(problem.transfers().logicalNets().size());
  storage_->touchedRoutes.clear();
  storage_->touchedRoutes.reserve(problem.transfers().logicalNets().size());
  storage_->routedNets.clear();
  storage_->routedNets.reserve(problem.transfers().logicalNets().size());
  storage_->valueOnlyNets.clear();
  storage_->valueOnlyNets.reserve(problem.transfers().logicalNets().size());
  storage_->rebuiltNets.clear();
  storage_->rebuiltNets.reserve(problem.transfers().logicalNets().size());
  storage_->synchronizedNets.clear();
  storage_->synchronizedNets.reserve(problem.transfers().logicalNets().size());
  storage_->oldNetReadiness.clear();
  storage_->changedDomains.clear();
  storage_->changedDomains.reserve(
      problem.routing().tagContinuity().matchDomains().size());
  storage_->stagedColoringCache.components.clear();
  storage_->coloringCacheActive = false;
  return llvm::Error::success();
}

std::size_t SpatialTagAssignmentScratch::retainedStorageBytes() const {
  std::size_t bytes =
      storage_->stagedNets.capacity() * sizeof(detail::SpatialTagNetState) +
      storage_->stagedValues.capacity() *
          sizeof(std::vector<std::optional<llvm::APInt>>) +
      storage_->touchedRoutes.capacity() * sizeof(PnrIndex) +
      storage_->routedNets.capacity() * sizeof(PnrIndex) +
      storage_->valueOnlyNets.capacity() * sizeof(PnrIndex) +
      storage_->rebuiltNets.capacity() * sizeof(PnrIndex) +
      storage_->synchronizedNets.capacity() * sizeof(PnrIndex) +
      storage_->changedDomains.capacity() * sizeof(PnrIndex) +
      storage_->oldNetReadiness.capacity() * sizeof(std::uint8_t) +
      storage_->continuityScratch.retainedStorageBytes() +
      storage_->interferenceScratch.retainedStorageBytes() +
      retainedBytes(storage_->stagedColoringCache);
  for (const auto &net : storage_->stagedNets)
    bytes += retainedBytes(net);
  for (const auto &values : storage_->stagedValues)
    bytes += values.capacity() * sizeof(std::optional<llvm::APInt>);
  return bytes;
}
