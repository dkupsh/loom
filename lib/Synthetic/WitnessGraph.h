#ifndef LOOM_SYNTHETIC_WITNESSGRAPH_H
#define LOOM_SYNTHETIC_WITNESSGRAPH_H

#include "Synthetic/ShapeWitness.h"

#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Dataflow/IR/DataflowOps.h"

#include "llvm/ADT/DenseMap.h"

namespace loom::synthetic::detail {

using mlir::Operation;
using mlir::Value;
using Path = llvm::SmallVector<Operation *>;

/// A single graph body restricted to the exclusively attributed actors.
/// Ports, block arguments and literal operands retain their exact SSA identity.
class WitnessGraph {
public:
  explicit WitnessGraph(const dataflow::CanonicalDataflowProgramView &program)
      : program(program) {}

  const dataflow::CanonicalDataflowProgramView &program;
  Path actors;
  llvm::DenseMap<Operation *, dataflow::ActorRef> references;

  bool owns(Operation *op) const { return references.contains(op); }
  Operation *producer(Value value) const {
    Operation *op = value ? value.getDefiningOp() : nullptr;
    return owns(op) ? op : nullptr;
  }
};

bool isCompute(Operation *op);
bool isAdd(Operation *op);
bool isSub(Operation *op);
bool isMultiply(Operation *op);
Value forwardedOperand(Value value);

/// Follow owned actors that forward a token's payload unchanged. Invariant
/// replay is permitted only when proving a literal, since it can reuse an
/// earlier token rather than forwarding the current iteration's value.
Value traceTransfers(const WitnessGraph &graph, Value value, Path &support);
std::optional<int64_t> forwardedIntegerLiteral(const WitnessGraph &graph,
                                               Value value, Path &support);

/// Walks backwards through owned operations. A payload path follows only the
/// matching result port of forwarding actors, and never follows memory-order
/// tokens from a load to its address. A protocol path follows all operands.
enum class PathKind { Payload, Protocol };
std::optional<Path> findPath(const WitnessGraph &graph, Value from,
                             llvm::function_ref<bool(Value)> match,
                             PathKind kind = PathKind::Payload);

std::optional<int64_t> integerLiteral(Value value);
std::optional<int64_t> staticTripCount(dataflow::StreamOp stream);

#define LOOM_SYNTHETIC_WITNESS(Shape)                                          \
  std::optional<Path> findWitness(const WitnessGraph &graph, Shape request)
LOOM_SYNTHETIC_WITNESS(SerialChainShape);
LOOM_SYNTHETIC_WITNESS(SimdBandShape);
LOOM_SYNTHETIC_WITNESS(ReductionTreeShape);
LOOM_SYNTHETIC_WITNESS(AccumulateShape);
LOOM_SYNTHETIC_WITNESS(BroadcastShape);
LOOM_SYNTHETIC_WITNESS(ReconvergentShape);
LOOM_SYNTHETIC_WITNESS(IrregularFanInShape);
LOOM_SYNTHETIC_WITNESS(StencilWindowShape);
LOOM_SYNTHETIC_WITNESS(LoopCarriedShape);
LOOM_SYNTHETIC_WITNESS(ButterflyShape);
LOOM_SYNTHETIC_WITNESS(SystolicShape);
LOOM_SYNTHETIC_WITNESS(SortNetworkShape);
LOOM_SYNTHETIC_WITNESS(RandomDagShape);
LOOM_SYNTHETIC_WITNESS(PredicatedShape);
LOOM_SYNTHETIC_WITNESS(DataDependentLoopShape);
LOOM_SYNTHETIC_WITNESS(BitSerialShape);
LOOM_SYNTHETIC_WITNESS(StridedShape);
LOOM_SYNTHETIC_WITNESS(GatherShape);
LOOM_SYNTHETIC_WITNESS(ScatterUpdateShape);
LOOM_SYNTHETIC_WITNESS(CompactionShape);
LOOM_SYNTHETIC_WITNESS(TableLookupShape);
LOOM_SYNTHETIC_WITNESS(MemoryCarriedShape);
LOOM_SYNTHETIC_WITNESS(WorklistShape);
#undef LOOM_SYNTHETIC_WITNESS

} // namespace loom::synthetic::detail

#endif
