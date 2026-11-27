#include "WitnessGraph.h"

#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Frontend/Lowering/CanonicalDataflowLowering.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <map>
#include <optional>

namespace loom::synthetic {
namespace {

std::optional<std::size_t>
identifyInstance(llvm::ArrayRef<frontend::StructuredSourceCallLineage> lineages,
                 llvm::ArrayRef<InstanceSource> instances) {
  std::optional<std::size_t> owner;
  for (const auto &lineage : lineages) {
    bool located = false;
    for (const auto &frame : lineage.frames) {
      for (auto [id, instance] : llvm::enumerate(instances)) {
        if (!llvm::any_of(instance.ranges, [&](InstanceSourceRange range) {
              return frame.sourceFile == range.file &&
                     frame.position.line >= range.firstLine &&
                     frame.position.line <= range.lastLine;
            }))
          continue;
        if (owner && *owner != id)
          return std::nullopt;
        owner = id;
        located = true;
      }
    }
    if (!located)
      return std::nullopt;
  }
  return owner;
}

} // namespace

llvm::Expected<std::vector<std::vector<dataflow::ActorRef>>>
attributeWitnessActors(
    const dataflow::CanonicalDataflowProgramView &program,
    llvm::ArrayRef<lowering::DataflowActorSourceProvenance> provenance,
    llvm::ArrayRef<InstanceSource> instances) {
  for (const auto &instance : instances)
    for (InstanceSourceRange range : instance.ranges)
      if (range.file.empty() || !range.firstLine ||
          range.firstLine > range.lastLine)
        return llvm::createStringError(std::errc::invalid_argument,
                                       "invalid instance source range");

  llvm::DenseSet<std::uint64_t> seen;
  std::vector<std::vector<dataflow::ActorRef>> actors(instances.size());
  for (const auto &entry : provenance) {
    auto actor = program.resolve(entry.actor);
    if (!actor)
      return actor.takeError();
    if (!seen.insert(entry.actor.entity.value()).second)
      return llvm::createStringError(std::errc::invalid_argument,
                                     "duplicate actor source provenance");
    if (auto owner = identifyInstance(entry.callLineages, instances))
      actors[*owner].push_back(actor->ref);
  }
  for (auto &instance : actors)
    llvm::sort(instance, [](dataflow::ActorRef lhs, dataflow::ActorRef rhs) {
      return lhs.entity.value() < rhs.entity.value();
    });
  return actors;
}

llvm::Expected<std::optional<ShapeWitness>>
findShapeWitness(const dataflow::CanonicalDataflowProgramView &program,
                 llvm::ArrayRef<dataflow::ActorRef> attributedActors,
                 const ShapeWitnessRequest &request) {
  const bool requiresShape = !std::holds_alternative<RandomDagShape>(request);
  std::map<std::uint64_t, detail::WitnessGraph> graphs;
  for (dataflow::ActorRef ref : attributedActors) {
    auto actor = program.resolve(ref);
    if (!actor)
      return actor.takeError();
    if (!requiresShape)
      continue;
    auto &graph =
        graphs.try_emplace(actor->graph.entity.value(), program).first->second;
    if (graph.references.try_emplace(actor->op, ref).second)
      graph.actors.push_back(actor->op);
  }
  if (!requiresShape)
    return ShapeWitness{};
  for (auto &entry : graphs) {
    auto &graph = entry.second;
    auto matched = std::visit(
        [&](auto shape) { return detail::findWitness(graph, shape); }, request);
    if (!matched)
      continue;
    ShapeWitness result;
    llvm::DenseSet<mlir::Operation *> seen;
    for (mlir::Operation *operation : *matched)
      if (seen.insert(operation).second)
        result.actors.push_back(graph.references.find(operation)->second);
    llvm::sort(result.actors,
               [](dataflow::ActorRef lhs, dataflow::ActorRef rhs) {
                 return lhs.entity.value() < rhs.entity.value();
               });
    return result;
  }
  return std::nullopt;
}

} // namespace loom::synthetic
