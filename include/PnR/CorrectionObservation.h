#ifndef LOOM_PNR_CORRECTIONOBSERVATION_H
#define LOOM_PNR_CORRECTIONOBSERVATION_H

#include "PnR/CorrectionObservationData.h"
#include "PnR/CorrectionOperationTable.h"
#include "PnR/SpatialCorrection.h"

#include <string>
#include <variant>

namespace loom::pnr {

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
