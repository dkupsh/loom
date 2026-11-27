#ifndef LOOM_SYNTHETIC_SHAPEWITNESS_H
#define LOOM_SYNTHETIC_SHAPEWITNESS_H

#include "Dataflow/IR/DataflowCanonicalEntity.h"
#include "Dataflow/IR/OperationSchema.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <optional>
#include <variant>
#include <vector>

namespace dataflow {
class CanonicalDataflowProgramView;
} // namespace dataflow

namespace loom::lowering {
struct DataflowActorSourceProvenance;
} // namespace loom::lowering

namespace loom::synthetic {

struct InstanceSourceRange {
  llvm::StringRef file;
  unsigned firstLine;
  unsigned lastLine;
};

struct InstanceSource {
  llvm::ArrayRef<InstanceSourceRange> ranges;
};

/// Partition the located, surviving actors among source instances in input
/// order. Each location alternative must identify the same single instance.
/// A helper omitted from source ranges can be identified by its inline call
/// site. Line zero and locations outside the listed ranges claim no instance.
llvm::Expected<std::vector<std::vector<dataflow::ActorRef>>>
attributeWitnessActors(
    const dataflow::CanonicalDataflowProgramView &program,
    llvm::ArrayRef<lowering::DataflowActorSourceProvenance> provenance,
    llvm::ArrayRef<InstanceSource> instances);

struct SerialChainShape {
  unsigned depth;
};
struct SimdBandShape {
  unsigned lanes;
  dataflow::OperationSchemaId operation;
};
enum class ReductionKind { Sum, Max, Min, ArgMax };
struct ReductionTreeShape {
  unsigned lanes;
  ReductionKind kind;
};
struct AccumulateShape {};
struct BroadcastShape {
  unsigned consumers;
};
struct ReconvergentShape {
  unsigned shortDepth;
  unsigned longDepth;
};
struct IrregularFanInShape {
  unsigned minimum;
  unsigned maximum;
};
struct StencilWindowShape {};
struct LoopCarriedShape {
  unsigned distance;
  unsigned bodyDepth;
};
struct ButterflyShape {
  unsigned points;
};
struct SystolicShape {
  unsigned rows;
  unsigned columns;
};
enum class SortNetworkKind { Bitonic, OddEven };
struct SortNetworkShape {
  unsigned width;
  SortNetworkKind kind;
};
struct RandomDagShape {};
struct PredicatedShape {};
struct DataDependentLoopShape {};
struct BitSerialShape {
  unsigned bits;
};
struct StridedShape {
  unsigned stride;
};
struct GatherShape {};
struct ScatterUpdateShape {};
struct CompactionShape {};
struct TableLookupShape {
  unsigned entries;
};
enum class SweepDirection { Forward, Backward };
struct MemoryCarriedShape {
  unsigned distance;
  SweepDirection direction;
};
struct WorklistShape {};

using ShapeWitnessRequest = std::variant<
    SerialChainShape, SimdBandShape, ReductionTreeShape, AccumulateShape,
    BroadcastShape, ReconvergentShape, IrregularFanInShape, StencilWindowShape,
    LoopCarriedShape, ButterflyShape, SystolicShape, SortNetworkShape,
    RandomDagShape, PredicatedShape, DataDependentLoopShape, BitSerialShape,
    StridedShape, GatherShape, ScatterUpdateShape, CompactionShape,
    TableLookupShape, MemoryCarriedShape, WorklistShape>;

struct ShapeWitness {
  std::vector<dataflow::ActorRef> actors;
};

/// Find the requested witness in one graph body, using only actors in the
/// instance's exclusive attribution. A present empty witness represents a
/// shape with no structural requirement.
llvm::Expected<std::optional<ShapeWitness>>
findShapeWitness(const dataflow::CanonicalDataflowProgramView &program,
                 llvm::ArrayRef<dataflow::ActorRef> attributedActors,
                 const ShapeWitnessRequest &request);

} // namespace loom::synthetic

#endif // LOOM_SYNTHETIC_SHAPEWITNESS_H
