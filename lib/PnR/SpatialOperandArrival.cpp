#include "SpatialOperandArrival.h"

#include "Fabric/IR/FifoResourceContract.h"
#include "Fabric/IR/TemporalPeResourceContract.h"
#include "Mapping/Artifact/MappingArtifact.h"
#include "PnR/RouteTreeState.h"
#include "PnR/SpatialCandidateState.h"
#include "PnR/SpatialPnrProblem.h"
#include "SpatialRecurrenceTimingInternal.h"
#include "SpatialRecurrenceTimingPersistent.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <utility>

namespace loom::pnr::detail {
namespace {

using ::dataflow::ActorTokenOperandRef;
using ::dataflow::ActorTokenResultRef;
using ::dataflow::CanonicalGraphConsumerEndpointRef;
using ::dataflow::CanonicalGraphProducerEndpointRef;
using namespace loom::fabric;
using namespace loom::mapping;

llvm::Error invalid(const llvm::Twine &detail) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                 "operand_arrival_mismatch: " + detail);
}

llvm::Error add(std::uint64_t &value, std::uint64_t increment) {
  if (increment > std::numeric_limits<std::uint64_t>::max() - value)
    return invalid("cycle or slot count exceeds u64");
  value += increment;
  return llvm::Error::success();
}

class ArrivalGraphBuilder final {
public:
  ArrivalGraphBuilder(llvm::ArrayRef<FrozenRecurrenceActor> actors,
                      llvm::ArrayRef<FrozenRecurrenceEdge> actorEdges) {
    std::map<std::pair<FrozenRecurrenceActorOwnerKind, PnrIndex>, std::size_t>
        vertices;
    for (auto [ordinal, actor] : llvm::enumerate(actors)) {
      auto [vertex, inserted] =
          vertices.try_emplace({actor.ownerKind, actor.owner}, vertexCount_);
      vertexCount_ += inserted;
      actors_.emplace(actor.actor.entity.value(),
                      ActorVertex{ordinal, vertex->second});
    }
    for (const FrozenRecurrenceEdge &edge : actorEdges)
      if (edge.initializedFeedback)
        feedbackInputs_.emplace(edge.consumer.actor.entity.value(),
                                edge.consumer.ordinal);
  }

  llvm::Error addEdge(const CanonicalGraphProducerEndpointRef &producer,
                      const CanonicalGraphConsumerEndpointRef &consumer,
                      std::size_t net, std::size_t sink) {
    const auto *operand = std::get_if<ActorTokenOperandRef>(&consumer);
    if (!operand)
      return llvm::Error::success();
    const auto target = actors_.find(operand->actor.entity.value());
    // A persistent System projection can visit routes of other covered graphs.
    if (target == actors_.end())
      return llvm::Error::success();
    if (feedbackInputs_.count(
            {operand->actor.entity.value(), operand->ordinal}))
      return llvm::Error::success();

    std::size_t sourceVertex;
    std::size_t sourceActor = OperandArrivalEdge::boundaryInput;
    std::uint64_t resultOrdinal = 0;
    if (const auto *result = std::get_if<ActorTokenResultRef>(&producer)) {
      auto source = actors_.find(result->actor.entity.value());
      if (source == actors_.end())
        return invalid("operand has a producer outside its graph");
      sourceVertex = source->second.vertex;
      sourceActor = source->second.ordinal;
      resultOrdinal = result->ordinal;
    } else {
      // Each logical net names its unique graph-boundary input.
      auto [source, inserted] = boundaryInputs_.try_emplace(net, vertexCount_);
      vertexCount_ += inserted;
      sourceVertex = source->second;
    }
    if (sourceVertex != target->second.vertex)
      edges_.push_back({sourceVertex, target->second.vertex, sourceActor,
                        resultOrdinal, target->second.ordinal, net, sink});
    return llvm::Error::success();
  }

  OperandArrivalGraph freeze() const {
    // Compute SCCs from semantic connectivity before consulting any bindings
    // or routes. An incomplete candidate cannot change edge eligibility.
    std::vector<std::vector<std::size_t>> outgoing(vertexCount_);
    std::vector<std::vector<std::size_t>> incoming(vertexCount_);
    for (auto [ordinal, edge] : llvm::enumerate(edges_)) {
      outgoing[edge.source].push_back(ordinal);
      incoming[edge.target].push_back(ordinal);
    }
    std::vector<bool> visited(vertexCount_, false);
    std::vector<std::size_t> postorder;
    std::vector<std::pair<std::size_t, std::size_t>> dfs;
    for (std::size_t root = 0; root != vertexCount_; ++root) {
      if (visited[root])
        continue;
      visited[root] = true;
      dfs.emplace_back(root, 0);
      while (!dfs.empty()) {
        auto &[vertex, next] = dfs.back();
        if (next == outgoing[vertex].size()) {
          postorder.push_back(vertex);
          dfs.pop_back();
          continue;
        }
        const std::size_t target = edges_[outgoing[vertex][next++]].target;
        if (!visited[target]) {
          visited[target] = true;
          dfs.emplace_back(target, 0);
        }
      }
    }
    const auto unseen = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> components(vertexCount_, unseen);
    std::vector<std::size_t> pending;
    for (std::size_t root : llvm::reverse(postorder)) {
      if (components[root] != unseen)
        continue;
      components[root] = root;
      pending.push_back(root);
      while (!pending.empty()) {
        const auto vertex = pending.back();
        pending.pop_back();
        for (auto ordinal : incoming[vertex]) {
          const auto source = edges_[ordinal].source;
          if (components[source] == unseen) {
            components[source] = root;
            pending.push_back(source);
          }
        }
      }
    }
    std::vector<std::size_t> indegrees(vertexCount_, 0);
    for (const auto &edge : edges_)
      if (components[edge.source] != components[edge.target])
        ++indegrees[edge.target];
    for (std::size_t vertex = 0; vertex != vertexCount_; ++vertex)
      if (indegrees[vertex] == 0)
        pending.push_back(vertex);
    OperandArrivalGraph result{vertexCount_, 0, {}};
    result.edges.reserve(edges_.size());
    for (std::size_t next = 0; next != pending.size(); ++next) {
      const std::size_t vertex = pending[next];
      const std::size_t first = result.edges.size();
      for (auto ordinal : incoming[vertex]) {
        const auto &edge = edges_[ordinal];
        if (components[edge.source] != components[edge.target])
          result.edges.push_back(edge);
      }
      result.maximumInputs =
          std::max(result.maximumInputs, result.edges.size() - first);
      for (auto ordinal : outgoing[vertex]) {
        const auto &edge = edges_[ordinal];
        if (components[edge.source] != components[edge.target] &&
            --indegrees[edge.target] == 0)
          pending.push_back(edge.target);
      }
    }
    return result;
  }

private:
  struct ActorVertex final {
    std::size_t ordinal;
    std::size_t vertex;
  };

  std::size_t vertexCount_ = 0;
  std::map<std::uint64_t, ActorVertex> actors_;
  std::map<std::size_t, std::size_t> boundaryInputs_;
  std::set<std::pair<std::uint64_t, std::uint64_t>> feedbackInputs_;
  std::vector<OperandArrivalEdge> edges_;
};

struct ArrivalPath final {
  std::uint64_t cycles = 0;
  std::uint64_t buffer = 0;
};

struct TimedOperand final {
  std::uint64_t publication;
  ArrivalPath path;
};

using ProjectOperand =
    llvm::function_ref<llvm::Expected<std::optional<TimedOperand>>(
        const OperandArrivalEdge &)>;

llvm::Expected<std::uint64_t>
measure(const OperandArrivalGraph &graph, OperandArrivalScratch &scratch,
        ProjectOperand project,
        llvm::function_ref<void(const OperandArrivalEdge &, std::uint64_t)>
            onPositive = {}) {
  if (graph.edges.empty())
    return 0;
  scratch.prepare(graph);
  auto &starts = scratch.starts;
  auto &inputs = scratch.inputs;
  starts.assign(graph.vertexCount, 0);
  std::uint64_t total = 0;
  for (std::size_t first = 0; first != graph.edges.size();) {
    const std::size_t target = graph.edges[first].target;
    auto &start = starts[target];
    inputs.clear();
    do {
      const auto &edge = graph.edges[first++];
      auto operand = project(edge);
      if (!operand)
        return operand.takeError();
      if (!*operand)
        continue;
      auto arrival = starts[edge.source];
      if (llvm::Error error = add(arrival, (**operand).publication))
        return std::move(error);
      if (llvm::Error error = add(arrival, (**operand).path.cycles))
        return std::move(error);
      start = std::max(start, arrival);
      inputs.push_back({arrival, (**operand).path.buffer, &edge});
    } while (first != graph.edges.size() &&
             graph.edges[first].target == target);
    for (const auto [arrival, buffer, edge] : inputs) {
      const auto early = start - arrival;
      if (early <= buffer)
        continue;
      if (llvm::Error error = add(total, early - buffer))
        return std::move(error);
      if (onPositive)
        onPositive(*edge, early - buffer);
    }
  }
  return total;
}

/// A buffered FIFO contributes its declared queue slots. A register FIFO
/// contributes once, on its selected write traversal.
std::optional<::fabric::CapacityDimensionKey>
bufferDimension(const FabricPhysicalTraversalRef &reference) {
  if (const auto *fifo =
          std::get_if<FabricFifoTraversalPayload>(&reference.payload))
    if (fifo->mode == FabricFifoTraversalMode::Buffered)
      return ::fabric::fifoBufferedCapacity(
          ::fabric::FifoBufferedCapacity::QueueSlot);
  if (const auto *fifo =
          std::get_if<FabricPeRegisterFifoPayload>(&reference.payload))
    if (fifo->role == FabricRegisterFifoPathRole::Write)
      return ::fabric::temporalRegisterFifoCapacity(
          ::fabric::TemporalRegisterFifoCapacity::OccupiedEntry);
  return std::nullopt;
}

llvm::Error addTraversal(ArrivalPath &path,
                         const FrozenSpatialPnrProblem &problem,
                         PnrIndex ordinal) {
  const auto &routing = problem.routing();
  const auto &traversal = routing.traversals()[ordinal];
  if (llvm::Error error =
          add(path.cycles, traversal.architecturalLatencyCycles))
    return error;
  const auto dimension = bufferDimension(traversal.reference);
  if (!dimension)
    return llvm::Error::success();
  if (traversal.resourceStateCount != 1)
    return invalid("selected FIFO traversal has no unique queue state");
  const PnrIndex stateOrdinal =
      routing.traversalResourceStates()[traversal.resourceStateOffset];
  const auto &state = problem.resources().resourceStates()[stateOrdinal];
  if (dimension->ordinal() >= state.capacityCount)
    return invalid("selected FIFO traversal has no queue-slot capacity");
  return add(
      path.buffer,
      problem.resources()
          .capacityDimensions()[state.capacityOffset + dimension->ordinal()]
          .capacity);
}

llvm::Error addTraversal(ArrivalPath &path, const FabricArtifactView &fabric,
                         const FabricPhysicalTraversalRef &reference) {
  const auto *traversal = fabric.physicalTraversal(reference);
  if (!traversal)
    return invalid("selected traversal has no Fabric timing");
  if (llvm::Error error =
          add(path.cycles, traversal->timing.architecturalLatencyCycles))
    return error;
  const auto dimension = bufferDimension(reference);
  if (!dimension)
    return llvm::Error::success();
  if (traversal->resourceStates.size() != 1)
    return invalid("selected FIFO traversal has no unique queue state");
  const auto &state = traversal->resourceStates.front();
  const auto *contract = fabric.resourceContract(state.owner.catalog());
  if (!contract || state.ordinal >= contract->stateCount())
    return invalid("selected FIFO traversal has no resource contract");
  const auto capacities = contract->capacityDimensions(
      ::fabric::StateKey(static_cast<std::uint32_t>(state.ordinal)));
  if (dimension->ordinal() >= capacities.size())
    return invalid("selected FIFO traversal has no queue-slot capacity");
  return add(path.buffer, capacities[dimension->ordinal()].capacity.value());
}

llvm::Expected<std::optional<ArrivalPath>>
candidatePath(const SpatialCandidateState &candidate,
              const OperandArrivalEdge &edge) {
  const auto &problem = candidate.problem();
  const auto net = static_cast<PnrIndex>(edge.net);
  const auto sink = static_cast<PnrIndex>(edge.sink);
  ArrivalPath path;
  const auto local = candidate.registerFifoTransfer(net);
  if (local != getInvalidPnrIndex()) {
    const auto &option = problem.localTransfers().options()[local];
    if (llvm::Error error = addTraversal(path, problem, option.writeTraversal))
      return std::move(error);
    if (llvm::Error error = addTraversal(path, problem, option.readTraversal))
      return std::move(error);
    return path;
  }
  const auto &route = candidate.routeTree(net);
  const auto slot = route.sinkNode(sink);
  if (!slot ||
      route.sourceEndpoint() != candidate.logicalNetSourceEndpoint(net) ||
      route.sinkEndpoint(sink) != candidate.logicalNetSinkEndpoint(net, sink))
    return std::optional<ArrivalPath>{};
  for (PnrIndex current = *slot; current != getInvalidPnrIndex();) {
    const auto &node = route.node(current);
    if (node.parentArc == getInvalidPnrIndex())
      break;
    const auto traversal =
        problem.routing().routingArcs()[node.parentArc].traversal;
    if (llvm::Error error = addTraversal(path, problem, traversal))
      return std::move(error);
    current = node.parentSlot;
  }
  return path;
}

llvm::Expected<ArrivalPath> persistentPath(const FabricArtifactView &fabric,
                                           const SpatialMappingView &mapping,
                                           const OperandArrivalEdge &edge) {
  ArrivalPath path;
  if (edge.net >= mapping.routeTrees().size()) {
    const auto &local =
        mapping.registerFifoTransfers()[edge.net - mapping.routeTrees().size()];
    if (llvm::Error error = addTraversal(path, fabric, local.writeTraversal))
      return std::move(error);
    if (llvm::Error error = addTraversal(path, fabric, local.readTraversal))
      return std::move(error);
    return path;
  }

  const auto &route = mapping.routeTrees()[edge.net];
  std::uint64_t current = route.sinks[edge.sink].nodeOrdinal;
  // Nodes are emitted in ordinal order and strict import verifies the
  // canonical parent-before-child structure.
  while (current < route.nodes.size()) {
    const auto &node = route.nodes[current];
    if (!node.parentOrdinal)
      return path;
    if (!node.incomingTraversal || *node.parentOrdinal >= current)
      return invalid("selected RouteTree has an invalid parent");
    if (llvm::Error error = addTraversal(path, fabric, *node.incomingTraversal))
      return std::move(error);
    current = *node.parentOrdinal;
  }
  return invalid("selected RouteTree has a foreign sink node");
}

} // namespace

void OperandArrivalScratch::prepare(const OperandArrivalGraph &graph) {
  starts.reserve(graph.vertexCount);
  inputs.reserve(graph.maximumInputs);
}

std::size_t OperandArrivalScratch::retainedStorageBytes() const {
  return starts.capacity() * sizeof(std::uint64_t) +
         inputs.capacity() * sizeof(Incoming);
}

llvm::Expected<OperandArrivalGraph> freezeOperandArrivalGraph(
    llvm::ArrayRef<FrozenRecurrenceActor> actors,
    llvm::ArrayRef<FrozenRecurrenceEdge> actorEdges,
    llvm::ArrayRef<FrozenSpatialLogicalNet> nets,
    llvm::ArrayRef<CanonicalGraphConsumerEndpointRef> sinks) {
  ArrivalGraphBuilder builder(actors, actorEdges);
  for (auto [ordinal, net] : llvm::enumerate(nets))
    for (PnrIndex sink = 0; sink != net.sinkCount; ++sink)
      if (llvm::Error error = builder.addEdge(
              net.producer, sinks[net.sinkOffset + sink], ordinal, sink))
        return std::move(error);
  return builder.freeze();
}

llvm::Expected<std::uint64_t> projectSpatialOperandArrivalMismatch(
    const SpatialCandidateState &candidate, OperandArrivalScratch &scratch,
    llvm::function_ref<void(const OperandArrivalEdge &, std::uint64_t)>
        onPositive) {
  const auto &index = candidate.problem().recurrenceTiming();
  return measure(
      index.operandArrivalGraph(), scratch,
      [&](const OperandArrivalEdge &edge)
          -> llvm::Expected<std::optional<TimedOperand>> {
        auto path = candidatePath(candidate, edge);
        if (!path)
          return path.takeError();
        if (!*path)
          return std::optional<TimedOperand>{};
        const auto &sink = index.actors()[edge.consumerActor];
        if (sink.ownerKind == FrozenRecurrenceActorOwnerKind::Compute) {
          const auto placement = candidate.computeBinding(sink.owner).placement;
          if (placement == getInvalidPnrIndex())
            return std::optional<TimedOperand>{};
          if (llvm::Error error =
                  add((**path).buffer, index.operandBufferDepths()[placement]))
            return std::move(error);
        } else if (candidate.memoryBinding(sink.owner).placement ==
                   getInvalidPnrIndex()) {
          return std::optional<TimedOperand>{};
        }
        std::uint64_t latency = 0;
        if (edge.producerActor != OperandArrivalEdge::boundaryInput) {
          auto publication = projectSpatialActorPublication(
              candidate, edge.producerActor, edge.resultOrdinal);
          if (!publication)
            return publication.takeError();
          if (!*publication)
            return std::optional<TimedOperand>{};
          latency = **publication;
        }
        return TimedOperand{latency, **path};
      },
      onPositive);
}

llvm::Expected<std::uint64_t> projectSpatialMappingGraphOperandArrivalMismatch(
    const FrozenSpatialRecurrenceTimingDemand &demand,
    const TechMappingView &techMapping, const FabricArtifactView &fabric,
    const SpatialMappingView &mapping) {
  ArrivalGraphBuilder builder(demand.actors(), demand.edges());
  for (auto [net, route] : llvm::enumerate(mapping.routeTrees()))
    for (auto [sink, selected] : llvm::enumerate(route.sinks))
      if (llvm::Error error =
              builder.addEdge(route.logicalNet, selected.sink, net, sink))
        return std::move(error);
  for (auto [ordinal, local] : llvm::enumerate(mapping.registerFifoTransfers()))
    if (llvm::Error error =
            builder.addEdge(local.logicalNet, local.sink,
                            mapping.routeTrees().size() + ordinal, 0))
      return std::move(error);

  std::map<std::uint64_t, std::uint32_t> operandDepths;
  for (const auto &binding : mapping.computeBindings()) {
    const auto pe = fabric.parentPeOf(binding.occurrence);
    if (!pe)
      return invalid("selected compute binding has no parent PE");
    operandDepths.emplace(binding.realization, fabric.peOperandBufferSize(*pe));
  }
  OperandArrivalScratch scratch;
  return measure(
      builder.freeze(), scratch,
      [&](const OperandArrivalEdge &edge)
          -> llvm::Expected<std::optional<TimedOperand>> {
        std::uint64_t latency = 0;
        if (edge.producerActor != OperandArrivalEdge::boundaryInput) {
          auto publication = projectPersistentSpatialActorPublication(
              demand, edge.producerActor, edge.resultOrdinal);
          if (!publication)
            return publication.takeError();
          if (!*publication)
            return std::optional<TimedOperand>{};
          latency = **publication;
        }
        auto path = persistentPath(fabric, mapping, edge);
        if (!path)
          return path.takeError();
        const auto &sink = demand.actors()[edge.consumerActor];
        if (sink.ownerKind == FrozenRecurrenceActorOwnerKind::Compute) {
          const auto &realization =
              techMapping.computeRealizations()[sink.owner];
          const auto depth = operandDepths.find(realization.entityId);
          if (depth == operandDepths.end())
            return invalid("selected sink compute binding is absent");
          if (llvm::Error error = add(path->buffer, depth->second))
            return std::move(error);
        }
        return TimedOperand{latency, *path};
      });
}

} // namespace loom::pnr::detail
