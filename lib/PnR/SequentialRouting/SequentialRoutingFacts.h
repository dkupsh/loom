#ifndef LOOM_LIB_PNR_SEQUENTIALROUTING_SEQUENTIALROUTINGFACTS_H
#define LOOM_LIB_PNR_SEQUENTIALROUTING_SEQUENTIALROUTINGFACTS_H

#include "../SpatialSwitchRowPacking.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <map>
#include <optional>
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
  struct TaggedVertex final {
    SpatialTagVertexRef vertex;
    PnrIndex tagGroup;
    std::optional<SpatialTemporalSwitchSegmentDemand> switchDemand;
  };

  struct Domain final {
    std::uint64_t residentOveruse = 0;
    std::uint64_t packedRowOveruse = 0;
    std::vector<PnrIndex> logicalNets;
    // Equality within a tag group is local to this snapshot. A conflict's
    // identity is still the two continuity origins in the same match domain.
    std::vector<TaggedVertex> taggedVertices;

    static bool conflict(const TaggedVertex &lhs, const TaggedVertex &rhs);
    const TaggedVertex *find(SpatialTagVertexRef vertex) const;
  };

  std::vector<Domain> domains;
  std::set<SpatialTagVertexRef> unassigned;
};

struct SequentialRouteConstraintFacts final {
  using Rows = std::map<PnrIndex, std::vector<std::uint64_t>>;

  struct Projection final {
    Rows domainViolations;
    Rows operands;
  };
  struct Relation final {
    llvm::ArrayRef<PnrIndex> members;
    bool resourceStates = false;
    bool equal = false;
  };

  Projection traversals, resourceStates;
  // Only ready relations have members here. Operands are shared by all
  // relations that read the same net and projection.
  std::vector<Relation> relations;

  bool introducesViolation(const SequentialRouteConstraintFacts &staged,
                           llvm::ArrayRef<PnrIndex> sweptNets) const;
};

struct SequentialRoutingFacts final {
  SequentialTagFacts tags;
  SequentialRouteConstraintFacts routeConstraints;
  struct CyclicComponent final {
    std::vector<PnrIndex> arcs;
    bool hasSelectedRoutes = false;
    bool introducesSelectedRoute = false;
  };
  std::vector<CyclicComponent> cyclicComponents;
  // One traversal bitmap per participating net across all cyclic components.
  // The staged snapshot compares its swept contributors as they are visited.
  SequentialRouteConstraintFacts::Rows cyclicRouteTraversals;

  static llvm::Expected<SequentialRoutingFacts>
  capture(const SpatialCandidateState &candidate,
          const SpatialTagAssignmentState &tags,
          SpatialRouteConstraintScratch &constraints,
          llvm::ArrayRef<PnrIndex> sweptNets = {},
          const SequentialRoutingFacts *baseline = nullptr);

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
