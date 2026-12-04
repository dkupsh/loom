#include "Synthetic/Signatures.h"

#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Dataflow/IR/DataflowOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/SHA256.h"

#include <set>

namespace loom::synthetic {
namespace {

struct Vertex {
  std::vector<std::size_t> predecessors;
  std::vector<std::size_t> successors;
};

void appendCount(llvm::SHA256 &hash, std::uint64_t count) {
  std::array<std::uint8_t, sizeof(count)> bytes;
  llvm::support::endian::write64le(bytes.data(), count);
  hash.update(bytes);
}

void appendAdjacentColors(llvm::SHA256 &hash,
                          llvm::ArrayRef<std::size_t> adjacent,
                          llvm::ArrayRef<Digest> colors) {
  appendCount(hash, adjacent.size());
  std::vector<Digest> sorted;
  sorted.reserve(adjacent.size());
  for (std::size_t index : adjacent)
    sorted.push_back(colors[index]);
  llvm::sort(sorted);
  for (const Digest &color : sorted)
    hash.update(color);
}

Digest topologySignature(llvm::ArrayRef<Vertex> vertices) {
  std::vector<Digest> colors;
  colors.reserve(vertices.size());
  for (const Vertex &vertex : vertices) {
    llvm::SHA256 hash;
    appendCount(hash, vertex.predecessors.size());
    appendCount(hash, vertex.successors.size());
    colors.push_back(hash.final());
  }
  std::size_t distinct = std::set<Digest>(colors.begin(), colors.end()).size();
  for (;;) {
    std::vector<Digest> updated;
    updated.reserve(colors.size());
    for (auto [index, vertex] : llvm::enumerate(vertices)) {
      llvm::SHA256 hash;
      hash.update(colors[index]);
      appendAdjacentColors(hash, vertex.predecessors, colors);
      appendAdjacentColors(hash, vertex.successors, colors);
      updated.push_back(hash.final());
    }
    colors = std::move(updated);
    const std::size_t count =
        std::set<Digest>(colors.begin(), colors.end()).size();
    if (count == distinct)
      break;
    distinct = count;
  }
  llvm::sort(colors);
  llvm::SHA256 hash;
  appendCount(hash, colors.size());
  for (const Digest &color : colors)
    hash.update(color);
  return hash.final();
}

void appendGraphBody(dataflow::GraphOp graph, std::vector<Vertex> &vertices) {
  llvm::DenseMap<mlir::Operation *, std::size_t> index;
  for (mlir::Operation &operation : graph.getBody().front()) {
    index.try_emplace(&operation, vertices.size());
    vertices.emplace_back();
  }
  for (mlir::Operation &operation : graph.getBody().front()) {
    const auto consumer = index.lookup(&operation);
    // The Dataflow token endpoint projection excludes memory capabilities.
    // Visit every canonical body operand, including repeated and memory uses.
    for (mlir::Value operand : operation.getOperands()) {
      auto producer = index.find(operand.getDefiningOp());
      if (producer == index.end())
        continue;
      vertices[consumer].predecessors.push_back(producer->second);
      vertices[producer->second].successors.push_back(consumer);
    }
  }
}

} // namespace

std::string hexDigest(const Digest &digest) {
  return llvm::toHex(digest, true);
}

WorkloadSignatures
computeSignatures(const dataflow::CanonicalDataflowProgramView &program) {
  // Size counts the Dataflow owner's actor catalog: the operations of the
  // reachable graph bodies, without terminators or any host code.
  WorkloadSignatures result{
      program.identity(), {}, {}, program.actors().size()};
  std::vector<Vertex> all;
  // The Dataflow owner treats standalone graph definitions as workload roots.
  // Use its finalized inventory once per body, even for a multiply launched
  // body.
  for (const auto &view : program.graphs()) {
    auto graph = llvm::cast<dataflow::GraphOp>(view.op);
    if (graph.isExternal())
      continue;
    std::vector<Vertex> body;
    appendGraphBody(graph, body);
    result.graphs.push_back({view.ref.entity, topologySignature(body)});
    appendGraphBody(graph, all);
  }
  result.topology = topologySignature(all);
  return result;
}

} // namespace loom::synthetic
