#ifndef LOOM_LIB_PNR_SPATIALOPERANDARRIVAL_H
#define LOOM_LIB_PNR_SPATIALOPERANDARRIVAL_H

#include "Dataflow/IR/DataflowStructuralRefs.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace loom::fabric {
class FabricArtifactView;
}

namespace loom::mapping {
class SpatialMappingView;
class TechMappingView;
} // namespace loom::mapping

namespace loom::pnr {
struct FrozenSpatialLogicalNet;
class SpatialCandidateState;

namespace detail {

struct FrozenRecurrenceActor;
struct FrozenRecurrenceEdge;
class FrozenSpatialRecurrenceTimingDemand;

struct OperandArrivalEdge final {
  // Boundary inputs have no producer actor and are ready at cycle zero.
  static constexpr std::size_t boundaryInput = static_cast<std::size_t>(-1);
  std::size_t source;
  std::size_t target;
  std::size_t producerActor;
  std::uint64_t resultOrdinal;
  std::size_t consumerActor;
  std::size_t net;
  std::size_t sink;
};

struct OperandArrivalGraph final {
  std::size_t vertexCount = 0;
  std::size_t maximumInputs = 0;
  // Groups of incoming edges follow the topological order of their targets.
  std::vector<OperandArrivalEdge> edges;
};

struct OperandArrivalScratch final {
  void prepare(const OperandArrivalGraph &graph);
  std::size_t retainedStorageBytes() const;

  struct Incoming final {
    std::uint64_t arrival;
    std::uint64_t buffer;
    const OperandArrivalEdge *edge;
  };
  std::vector<std::uint64_t> starts;
  std::vector<Incoming> inputs;
};

llvm::Expected<OperandArrivalGraph> freezeOperandArrivalGraph(
    llvm::ArrayRef<FrozenRecurrenceActor> actors,
    llvm::ArrayRef<FrozenRecurrenceEdge> actorEdges,
    llvm::ArrayRef<FrozenSpatialLogicalNet> nets,
    llvm::ArrayRef<::dataflow::CanonicalGraphConsumerEndpointRef> sinks);

llvm::Expected<std::uint64_t> projectSpatialOperandArrivalMismatch(
    const SpatialCandidateState &candidate, OperandArrivalScratch &scratch,
    llvm::function_ref<void(const OperandArrivalEdge &, std::uint64_t)>
        onPositive = {});

llvm::Expected<std::uint64_t> projectSpatialMappingGraphOperandArrivalMismatch(
    const FrozenSpatialRecurrenceTimingDemand &demand,
    const ::loom::mapping::TechMappingView &techMapping,
    const ::loom::fabric::FabricArtifactView &fabric,
    const ::loom::mapping::SpatialMappingView &mapping);

} // namespace detail
} // namespace loom::pnr

#endif // LOOM_LIB_PNR_SPATIALOPERANDARRIVAL_H
