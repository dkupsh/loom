#ifndef LOOM_PNR_CORRECTIONOBSERVATION_H
#define LOOM_PNR_CORRECTIONOBSERVATION_H

#include "PnR/SpatialCorrection.h"

#include <array>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace loom::pnr {

enum class CorrectionNodeKind : std::int8_t {
  SpatialPe,
  TemporalPe,
  FunctionUnit,
  MemoryEngine,
  Switch,
  BoundaryPort,
  OtherOccurrence,
  RoutingLink,
  ComputeRealization,
  MemoryRealization,
  LogicalNet,
};

enum class CorrectionArcKind : std::int8_t {
  FabricForward,
  FabricReverse,
  Contains,
  ContainedIn,
  DataflowForward,
  DataflowReverse,
  PlacedOn,
  Hosts,
  RoutedOver,
};

enum class CorrectionTagState : std::int8_t {
  Untagged,
  Assigned,
  Unassigned,
  Conflicting,
};

enum class CorrectionContextState : std::int8_t {
  Memory,
  Free,
  Occupied,
};

using CorrectionNodeIndex = std::int32_t;
using CorrectionContextOrdinal = std::int16_t;

struct CorrectionNodeColumns final {
  std::vector<std::int8_t> kind;
  std::vector<std::int16_t> operation;
  std::vector<std::int32_t> coveredOperations;
  std::vector<std::int16_t> bitWidth;
  std::vector<std::int32_t> contextCapacity;
  std::vector<std::int32_t> contextOccupied;
  std::vector<std::int32_t> overuse;
  std::vector<std::int32_t> routePressure;
  std::vector<std::int32_t> routeHeadroom;
  std::vector<std::int32_t> domainSize;
  std::vector<std::int8_t> movable;
  std::vector<std::int32_t> hardwareClass;
  std::vector<std::int32_t> residentDemand;
  std::vector<std::int8_t> bound;
  std::vector<std::int32_t> fanIn;
  std::vector<std::int32_t> fanOut;
  std::vector<std::int32_t> sinks;
  std::vector<std::int32_t> unroutedSinks;
  std::vector<std::int8_t> tagState;

private:
  template <typename Columns> static auto columnsOf(Columns &c) {
    return std::tie(c.kind, c.operation, c.coveredOperations, c.bitWidth,
                    c.contextCapacity, c.contextOccupied, c.overuse,
                    c.routePressure, c.routeHeadroom, c.domainSize, c.movable,
                    c.hardwareClass, c.residentDemand, c.bound, c.fanIn,
                    c.fanOut, c.sinks, c.unroutedSinks, c.tagState);
  }

public:
  auto columns() { return columnsOf(*this); }
  auto columns() const { return columnsOf(*this); }
};

struct CorrectionArcColumns final {
  std::vector<CorrectionNodeIndex> source;
  std::vector<CorrectionNodeIndex> target;
  std::vector<std::int8_t> kind;
  std::vector<std::int16_t> attribute;

  void append(CorrectionNodeIndex from, CorrectionNodeIndex to,
              CorrectionArcKind arc, std::int16_t attr = -1);
};

struct CorrectionDomainExclusions final {
  std::vector<std::int32_t> anchor;
  std::vector<CorrectionNodeIndex> occurrence;
  std::vector<CorrectionContextOrdinal> context;
};

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct CorrectionObservation final {
  CorrectionNodeColumns nodes;
  CorrectionArcColumns arcs;
  std::array<float, 43> global{};
  /// One byte-aligned row per occurrence, low bit first by class ordinal.
  std::vector<std::uint8_t> classSupport;
  CorrectionDomainExclusions domainExclusions;
};

struct CorrectionCandidateSet final {
  std::vector<CorrectionNodeIndex> occurrence;
  std::vector<CorrectionContextOrdinal> context;
  std::vector<std::array<float, 11>> features;
  std::vector<std::int8_t> contextState;
  std::unique_ptr<bool[]> supported;
};

struct CorrectionOutOfCatalog final {
  SpatialCorrectionAnchor realization;
  std::string operationName;
};

enum class CorrectionObservationMember : std::uint8_t {
  NodeIndex,
  Arcs,
  Operation,
  CoveredOperations,
  BitWidth,
  ContextCapacity,
  ContextOccupied,
  Overuse,
  RoutePressure,
  RouteHeadroom,
  DomainSize,
  HardwareClass,
  ResidentDemand,
  FanIn,
  FanOut,
  Sinks,
  ArcAttribute,
  ClassSupport,
  DomainExclusions,
  CandidateContext,
};

struct CorrectionObservationUnrepresentable final {
  CorrectionObservationMember member;
};

using CorrectionObservationFailure =
    std::variant<CorrectionOutOfCatalog, CorrectionObservationUnrepresentable>;

llvm::StringRef
correctionObservationMemberName(CorrectionObservationMember member);
std::string describeCorrectionObservationFailure(
    const CorrectionObservationFailure &failure);

llvm::ArrayRef<llvm::StringRef> correctionOperationTable();
llvm::StringRef correctionOperationTableDigest();

/// Read the result of the frozen-only check for a learned-correction problem.
const std::optional<CorrectionObservationFailure> &
correctionObservationAdmission(const FrozenSpatialPnrProblem &problem);

/// Uses the admitted frozen projection and the current state of a started run.
CorrectionObservation
buildCorrectionObservation(const SpatialCorrectionRun &run);

/// Projects a settled outcome of this run, including a post-tail candidate.
CorrectionObservation
buildCorrectionObservation(const SpatialCorrectionRun &run,
                           const SpatialCandidateState &outcome);

/// Update the run-dependent global features in an existing observation.
void updateCorrectionObservationGlobal(CorrectionObservation &observation,
                                       const SpatialCorrectionRun &run);

/// Update only the two budget counters after a non-advancing step.
void updateCorrectionObservationCounters(CorrectionObservation &observation,
                                         const SpatialCorrectionRun &run);

/// The ordinal is relative to the Movable nodes in observation order.
CorrectionCandidateSet
buildCorrectionCandidateSet(const CorrectionObservation &observation,
                            std::int32_t anchor);

} // namespace loom::pnr

#endif // LOOM_PNR_CORRECTIONOBSERVATION_H
