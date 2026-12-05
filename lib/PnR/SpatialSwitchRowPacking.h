#ifndef LOOM_LIB_PNR_SPATIALSWITCHROWPACKING_H
#define LOOM_LIB_PNR_SPATIALSWITCHROWPACKING_H

#include "Fabric/Identity/FabricTemporalSwitchRoute.h"
#include "PnR/RouteTreeState.h"
#include "PnR/SpatialTagContinuity.h"
#include "SpatialTagConflictGraph.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

namespace loom::pnr::detail {

struct SpatialTemporalSwitchInputSignature final {
  ::loom::fabric::FabricSwitchOccurrenceRef occurrence;
  ::loom::fabric::FabricOrdinal input = 0;
  std::vector<::loom::fabric::FabricOrdinal> outputs;
  std::vector<PnrIndex> traversals;

  friend bool operator==(const SpatialTemporalSwitchInputSignature &lhs,
                         const SpatialTemporalSwitchInputSignature &rhs) {
    return lhs.occurrence == rhs.occurrence && lhs.input == rhs.input &&
           lhs.outputs == rhs.outputs && lhs.traversals == rhs.traversals;
  }
};

/// One continuity segment's complete row demand in one Temporal switch table.
/// Multiple input signatures are retained so re-entry cannot be mistaken for
/// one widened crossbar selection.
struct SpatialTemporalSwitchSegmentDemand final {
  PnrIndex domain = 0;
  PnrIndex logicalNet = 0;
  PnrIndex segment = 0;
  std::vector<SpatialTemporalSwitchInputSignature> signatures;

  friend bool operator==(const SpatialTemporalSwitchSegmentDemand &lhs,
                         const SpatialTemporalSwitchSegmentDemand &rhs) {
    return lhs.domain == rhs.domain && lhs.logicalNet == rhs.logicalNet &&
           lhs.segment == rhs.segment && lhs.signatures == rhs.signatures;
  }
};

std::size_t retainedSpatialTemporalSwitchDemandStorageBytes(
    const std::vector<SpatialTemporalSwitchSegmentDemand> &demands);

/// One switch crosspoint of a selected route in frozen-ordinal form; the
/// flat derivation sorts these once and groups them linearly.
struct SpatialTemporalSwitchCrosspoint final {
  PnrIndex domain = 0;
  PnrIndex segment = 0;
  ::loom::fabric::FabricOrdinal input = 0;
  ::loom::fabric::FabricOrdinal output = 0;
  PnrIndex traversal = 0;
  ::loom::fabric::FabricSwitchOccurrenceRef occurrence;
};

/// Worker-local recycling storage for per-net switch demand derivation. It
/// retains crosspoint, view, demand, and signature vector capacity across
/// derivations and owns no semantic state; every derivation result is
/// complete and independent of the scratch it was derived with.
class SpatialTemporalSwitchDemandScratch final {
public:
  SpatialTemporalSwitchDemandScratch() = default;
  SpatialTemporalSwitchDemandScratch(
      const SpatialTemporalSwitchDemandScratch &) = delete;
  SpatialTemporalSwitchDemandScratch &
  operator=(const SpatialTemporalSwitchDemandScratch &) = delete;

  /// Returns exhausted demand storage to the pools so the next derivation
  /// reuses its vector capacity.
  void recycle(std::vector<SpatialTemporalSwitchSegmentDemand> &&demands);
  std::size_t retainedStorageBytes() const;

private:
  std::vector<SpatialTemporalSwitchSegmentDemand> demandPool_;
  std::vector<SpatialTemporalSwitchInputSignature> signaturePool_;
  std::vector<std::vector<SpatialTemporalSwitchSegmentDemand>> vectorPool_;
  std::vector<SpatialTemporalSwitchCrosspoint> crosspoints_;
  std::vector<::loom::fabric::FabricTemporalSwitchRouteSignatureView> views_;

  friend llvm::Expected<std::vector<SpatialTemporalSwitchSegmentDemand>>
  deriveSpatialTemporalSwitchSegmentDemands(
      const FrozenSpatialPnrProblem &problem, PnrIndex logicalNet,
      const RouteTreeState &route,
      const SpatialTagContinuityProjection &continuity,
      SpatialTemporalSwitchDemandScratch &scratch);
};

llvm::Expected<std::vector<SpatialTemporalSwitchSegmentDemand>>
deriveSpatialTemporalSwitchSegmentDemands(
    const FrozenSpatialPnrProblem &problem, PnrIndex logicalNet,
    const RouteTreeState &route,
    const SpatialTagContinuityProjection &continuity,
    SpatialTemporalSwitchDemandScratch &scratch);

struct SpatialTagVertexRef final {
  PnrIndex logicalNet = 0;
  SpatialTagContinuityOriginKind originKind =
      SpatialTagContinuityOriginKind::RouteSource;
  PnrIndex origin = 0;

  friend bool operator==(SpatialTagVertexRef lhs, SpatialTagVertexRef rhs) {
    return lhs.logicalNet == rhs.logicalNet &&
           lhs.originKind == rhs.originKind && lhs.origin == rhs.origin;
  }
  friend bool operator!=(SpatialTagVertexRef lhs, SpatialTagVertexRef rhs) {
    return !(lhs == rhs);
  }
  friend bool operator<(SpatialTagVertexRef lhs, SpatialTagVertexRef rhs) {
    return std::tie(lhs.logicalNet, lhs.originKind, lhs.origin) <
           std::tie(rhs.logicalNet, rhs.originKind, rhs.origin);
  }
};

struct SpatialTagConflictPair final {
  SpatialTagVertexRef lhs;
  SpatialTagVertexRef rhs;

  friend bool operator==(const SpatialTagConflictPair &left,
                         const SpatialTagConflictPair &right) {
    return left.lhs == right.lhs && left.rhs == right.rhs;
  }
  friend bool operator<(const SpatialTagConflictPair &left,
                        const SpatialTagConflictPair &right) {
    return std::tie(left.lhs, left.rhs) < std::tie(right.lhs, right.rhs);
  }
};

class SpatialTagInterferenceUpdateScratch;
struct SpatialTagInterferenceBuilder;

// The older policy calibrates against the capacity of the transaction's
// previous index. Track that capacity in counters for the same admission
// calculation after removing the previous index buffers.
struct SpatialTagInterferenceReservation final {
  std::size_t offsets = 0;
  std::size_t neighbors = 0;
  std::size_t pairs = 0;
};

struct SpatialTagDomainConflicts final {
  // Upper triangle in canonical member order, excluding the diagonal.
  // Trailing zero words are implicit.
  std::vector<std::uint64_t> words;
  std::size_t count = 0;
};

struct SpatialTagConflictWordEdit final {
  std::size_t index;
  std::uint64_t previous;
};

/// Exact segment interference after applying Temporal switch row compatibility.
/// Non-switch match domains remain cliques. The CSR is symmetric and excludes
/// self edges.
class SpatialTagInterferenceProjection final {
public:
  llvm::ArrayRef<PnrIndex> netSegmentOffsets() const {
    return netSegmentOffsets_;
  }
  llvm::ArrayRef<PnrIndex> conflictOffsets() const { return conflictOffsets_; }
  llvm::ArrayRef<PnrIndex> conflicts() const { return conflicts_; }
  const SpatialTagConflictGraph *denseConflicts() const {
    return denseConflicts_.size() == 0 ? nullptr : &denseConflicts_;
  }
  SpatialTagNeighbors conflicts(PnrIndex vertex) const;
  llvm::ArrayRef<SpatialTagVertexRef> domainVertices(PnrIndex domain) const {
    return domainVertices_[domain];
  }
  llvm::ArrayRef<SpatialTemporalSwitchSegmentDemand>
  switchDemands(PnrIndex logicalNet) const {
    return netSwitchDemands_[logicalNet];
  }
  bool interferes(PnrIndex lhs, PnrIndex rhs) const;
  bool interferes(PnrIndex domain, PnrIndex lhs, PnrIndex rhs) const;
  bool interferes(SpatialTagVertexRef lhs, SpatialTagVertexRef rhs) const;
  bool interferes(PnrIndex domain, SpatialTagVertexRef lhs,
                  SpatialTagVertexRef rhs) const;
  SpatialTagVertexRef vertexRef(PnrIndex vertex) const;
  PnrIndex vertexOrdinal(SpatialTagVertexRef vertex) const;
  std::size_t retainedStorageBytes() const;

private:
  SpatialTagInterferenceReservation legacyReservation_;
  std::vector<PnrIndex> netSegmentOffsets_;
  std::vector<SpatialTagVertexRef> vertexRefs_;
  std::vector<PnrIndex> conflictOffsets_;
  std::vector<PnrIndex> conflicts_;
  std::vector<SpatialTagConflictPair> globalConflicts_;
  SpatialTagConflictGraph denseConflicts_;
  std::vector<std::vector<SpatialTagVertexRef>> domainVertices_;
  std::vector<SpatialTagDomainConflicts> domainConflicts_;
  std::vector<std::vector<PnrIndex>> netDomains_;
  std::vector<std::vector<SpatialTemporalSwitchSegmentDemand>>
      netSwitchDemands_;

  friend llvm::Expected<SpatialTagInterferenceProjection>
  deriveSpatialTagInterference(
      const FrozenSpatialPnrProblem &problem,
      llvm::ArrayRef<const RouteTreeState *> routes,
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity);
  friend llvm::Error stageSpatialTagInterferenceUpdate(
      const FrozenSpatialPnrProblem &problem,
      llvm::ArrayRef<const RouteTreeState *> routes,
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
      llvm::ArrayRef<PnrIndex> touchedLogicalNets,
      SpatialTagInterferenceProjection &projection,
      SpatialTagInterferenceUpdateScratch &scratch);
  friend void rollbackSpatialTagInterferenceUpdate(
      SpatialTagInterferenceProjection &projection,
      SpatialTagInterferenceUpdateScratch &scratch) noexcept;
  friend struct SpatialTagInterferenceBuilder;
};

class SpatialTagInterferenceUpdateScratch final {
public:
  SpatialTagInterferenceUpdateScratch() = default;
  SpatialTagInterferenceUpdateScratch(
      const SpatialTagInterferenceUpdateScratch &) = delete;
  SpatialTagInterferenceUpdateScratch &
  operator=(const SpatialTagInterferenceUpdateScratch &) = delete;

  llvm::ArrayRef<PnrIndex> previousNetSegmentOffsets() const {
    return previousNetSegmentOffsets_;
  }
  llvm::ArrayRef<SpatialTagVertexRef> previousVertexRefs() const {
    return previousVertexRefs_;
  }
  llvm::ArrayRef<PnrIndex> affectedDomains() const { return affectedDomains_; }
  bool active() const { return active_; }
  std::size_t retainedStorageBytes() const;

private:
  struct DomainDelta final {
    PnrIndex domain = 0;
    std::vector<SpatialTagVertexRef> vertices;
    std::size_t previousWordCount = 0;
    std::size_t previousPairCount = 0;
    std::vector<SpatialTagConflictWordEdit> words;
  };
  struct NetDemandDelta final {
    PnrIndex logicalNet = 0;
    std::vector<PnrIndex> domains;
    std::vector<SpatialTemporalSwitchSegmentDemand> demands;
  };

  SpatialTemporalSwitchDemandScratch demandScratch_;
  std::vector<PnrIndex> cursorScratch_;
  std::vector<PnrIndex> previousNetSegmentOffsets_;
  std::vector<SpatialTagVertexRef> previousVertexRefs_;
  struct DomainPairCursor final {
    llvm::ArrayRef<SpatialTagVertexRef> members;
    llvm::ArrayRef<std::uint64_t> words;
    std::size_t left = 0;
    std::size_t right = 1;
    std::size_t bit = 0;
    SpatialTagConflictPair pair;

    bool advance();
  };
  // One cursor per nonempty domain streams the union into the live index.
  std::vector<DomainPairCursor> mergeScratch_;
  SpatialTagInterferenceReservation legacyReservation_;
  bool preserveLegacyReservation_ = false;
  bool rebuildUnionOnRollback_ = false;
  bool permitDenseConflicts_ = false;
  std::vector<PnrIndex> affectedDomains_;
  std::vector<DomainDelta> domainDeltas_;
  std::vector<NetDemandDelta> netDemandDeltas_;
  bool active_ = false;

  friend struct SpatialTagInterferenceBuilder;
  friend llvm::Error stageSpatialTagInterferenceUpdate(
      const FrozenSpatialPnrProblem &problem,
      llvm::ArrayRef<const RouteTreeState *> routes,
      llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
      llvm::ArrayRef<PnrIndex> touchedLogicalNets,
      SpatialTagInterferenceProjection &projection,
      SpatialTagInterferenceUpdateScratch &scratch);
  friend void commitSpatialTagInterferenceUpdate(
      SpatialTagInterferenceUpdateScratch &scratch) noexcept;
  friend void rollbackSpatialTagInterferenceUpdate(
      SpatialTagInterferenceProjection &projection,
      SpatialTagInterferenceUpdateScratch &scratch) noexcept;
};

llvm::Expected<std::vector<SpatialTemporalSwitchSegmentDemand>>
deriveSpatialTemporalSwitchSegmentDemands(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity);

llvm::Expected<std::vector<SpatialTemporalSwitchSegmentDemand>>
deriveSpatialTemporalSwitchSegmentDemands(
    const FrozenSpatialPnrProblem &problem, PnrIndex logicalNet,
    const RouteTreeState &route,
    const SpatialTagContinuityProjection &continuity);

bool compatibleSpatialTemporalSwitchDemands(
    const SpatialTemporalSwitchSegmentDemand &lhs,
    const SpatialTemporalSwitchSegmentDemand &rhs);

llvm::Error verifySpatialTagInterference(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
    const SpatialTagInterferenceProjection &cached, bool &matches);

llvm::Expected<SpatialTagInterferenceProjection> deriveSpatialTagInterference(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity);

llvm::Error stageSpatialTagInterferenceUpdate(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<const RouteTreeState *> routes,
    llvm::ArrayRef<const SpatialTagContinuityProjection *> continuity,
    llvm::ArrayRef<PnrIndex> touchedLogicalNets,
    SpatialTagInterferenceProjection &projection,
    SpatialTagInterferenceUpdateScratch &scratch);
void commitSpatialTagInterferenceUpdate(
    SpatialTagInterferenceUpdateScratch &scratch) noexcept;
void rollbackSpatialTagInterferenceUpdate(
    SpatialTagInterferenceProjection &projection,
    SpatialTagInterferenceUpdateScratch &scratch) noexcept;

} // namespace loom::pnr::detail

#endif // LOOM_LIB_PNR_SPATIALSWITCHROWPACKING_H
