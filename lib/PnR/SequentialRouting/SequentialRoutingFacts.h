#ifndef LOOM_LIB_PNR_SEQUENTIALROUTING_SEQUENTIALROUTINGFACTS_H
#define LOOM_LIB_PNR_SEQUENTIALROUTING_SEQUENTIALROUTINGFACTS_H

#include "../SpatialSwitchRowPacking.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace loom::pnr {
class SpatialCandidateState;
class SpatialTagAssignmentState;

namespace detail {
class SpatialRouteConstraintScratch;
llvm::Error classifySequentialRouteFailure(llvm::Error error);

struct SequentialTagFacts final {
  struct Domain final {
    std::uint64_t residentOveruse = 0;
    std::uint64_t packedRowOveruse = 0;
    std::vector<PnrIndex> logicalNets;
  };

  // A conflict belongs to the match domain and the two continuity origins.
  // Rebuilding segments may renumber them or recolor the pair.
  using Conflict = std::pair<PnrIndex, SpatialTagConflictPair>;
  std::vector<Domain> domains;
  std::set<Conflict> conflicts;
  std::set<SpatialTagVertexRef> unassigned;
};

enum class SequentialRouteConstraintFactKind : std::uint8_t {
  TraversalDomain,
  ResourceStateDomain,
  Equal,
  Disjoint,
};

using SequentialRouteConstraintFact =
    std::tuple<SequentialRouteConstraintFactKind, PnrIndex, PnrIndex, PnrIndex,
               PnrIndex>;

struct SequentialRoutingFacts final {
  SequentialTagFacts tags;
  std::set<SequentialRouteConstraintFact> routeConstraints;
  struct CyclicComponent final {
    std::vector<PnrIndex> arcs;
    std::vector<std::pair<PnrIndex, PnrIndex>> routeTraversals;
  };
  std::vector<CyclicComponent> cyclicComponents;

  static llvm::Expected<SequentialRoutingFacts>
  capture(const SpatialCandidateState &candidate,
          const SpatialTagAssignmentState &tags,
          SpatialRouteConstraintScratch &constraints);

  llvm::Error rejectNewViolations(const SequentialRoutingFacts &staged,
                                  llvm::ArrayRef<PnrIndex> sweptNets) const;
};

struct SequentialRoutingValidation final {
  SequentialRoutingFacts baseline;
  std::vector<PnrIndex> logicalNets;
};

} // namespace detail
} // namespace loom::pnr

#endif // LOOM_LIB_PNR_SEQUENTIALROUTING_SEQUENTIALROUTINGFACTS_H
