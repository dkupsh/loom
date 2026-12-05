#ifndef LOOM_SYNTHETIC_CATALOG_H
#define LOOM_SYNTHETIC_CATALOG_H

#include "Synthetic/ShapeWitness.h"
#include "Synthetic/Signatures.h"

#include "llvm/Support/JSON.h"

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

namespace loom::synthetic {

inline constexpr llvm::StringLiteral generatorVersion =
    "loom.synthetic_workload.generator 1.0-pre.18";

enum class SyntheticArchetype : std::uint8_t {
  SerialChain,
  SimdBand,
  ReductionTree,
  Accumulate,
  Broadcast,
  Reconvergent,
  IrregularFanIn,
  StencilWindow,
  LoopCarried,
  Butterfly,
  Systolic,
  SortNetwork,
  RandomDag,
  Predicated,
  DataDependentLoop,
  BitSerial,
  Strided,
  Gather,
  ScatterUpdate,
  Compaction,
  TableLookup,
  MemoryCarried,
  Worklist,
};

enum class ElementType : std::uint8_t {
  I8,
  I16,
  I32,
  I64,
  F16,
  F32,
  Q7,
  Q15,
  Q31
};
enum class OperationFamily : std::uint8_t {
  IntegerArithmetic,
  FloatArithmetic,
  DivisionAndSquareRoot,
  Transcendental,
  BitwiseAndShift,
  CompareAndSelect,
  ModularArithmetic,
};

enum class StencilBoundary : std::uint8_t { None, Clamp, Predicated };
enum class PredicatedForm : std::uint8_t { Select, IfElse };
enum class DynamicLoopForm : std::uint8_t { While, EarlyExit, VariableBound };
enum class GatherPattern : std::uint8_t { Permutation, Random, Csr };
enum class WorklistForm : std::uint8_t { Queue, Stack };
enum class NestBounds : std::uint8_t { Rectangular, Triangular, Tiled };

struct SimdBandParameters {
  unsigned lanes;
};
struct AccumulateParameters {
  unsigned lanes, tripCount;
};
struct IrregularFanInParameters {
  std::vector<unsigned> fanIns;
};
struct StencilWindowParameters {
  unsigned dimensions, radius;
  StencilBoundary boundary;
};
struct RandomDagParameters {
  unsigned nodes, edgeDensity;
};
struct PredicatedParameters {
  unsigned branches;
  PredicatedForm form;
};
// `lanes` counts independent copies of a loop motif's per-element work in
// one loop body; it is the motif's compiled-size dimension.
struct DataDependentLoopParameters {
  DynamicLoopForm form;
  unsigned lanes;
};
struct BitSerialParameters {
  unsigned bits, lanes;
};
struct StridedParameters {
  unsigned stride, lanes;
};
struct GatherParameters {
  GatherPattern pattern;
  unsigned lanes;
};
struct ScatterUpdateParameters {
  unsigned bins, conflictRate, lanes;
};
struct CompactionParameters {
  unsigned keepRate, lanes;
};
struct TableLookupParameters {
  unsigned entries, lanes;
};
struct MemoryCarriedParameters {
  unsigned distance;
  SweepDirection direction;
  unsigned lanes;
};
struct WorklistParameters {
  WorklistForm form;
  unsigned capacity, lanes;
};

using ArchetypeParameters =
    std::variant<SerialChainShape, SimdBandParameters, ReductionTreeShape,
                 AccumulateParameters, BroadcastShape, ReconvergentShape,
                 IrregularFanInParameters, StencilWindowParameters,
                 LoopCarriedShape, ButterflyShape, SystolicShape,
                 SortNetworkShape, RandomDagParameters, PredicatedParameters,
                 DataDependentLoopParameters, BitSerialParameters,
                 StridedParameters, GatherParameters, ScatterUpdateParameters,
                 CompactionParameters, TableLookupParameters,
                 MemoryCarriedParameters, WorklistParameters>;

struct ArchetypeInstance {
  ArchetypeParameters parameters;
  ElementType element;
  OperationFamily operations;

  SyntheticArchetype archetype() const;
};

struct Sequence {};
struct Nest {
  unsigned depth;
  NestBounds bounds;
  bool perfect;
};
struct ForkJoin {};
struct MultiPass {};

using Composition =
    std::variant<ArchetypeInstance, Sequence, Nest, ForkJoin, MultiPass>;

struct WorkloadTree {
  Composition node;
  std::vector<WorkloadTree> children;
};

struct WorkloadRequest {
  WorkloadTree tree;
  std::uint64_t targetSize;
  std::uint64_t seed;
};

enum class RequestRejection : std::uint8_t {
  InvalidDomain,
  UnsupportedFrontend
};

class InvalidWorkloadRequest final
    : public llvm::ErrorInfo<InvalidWorkloadRequest> {
public:
  static char ID;
  InvalidWorkloadRequest(RequestRejection reason, std::string detail)
      : reason(reason), detail(std::move(detail)) {}

  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

  RequestRejection reason;
  std::string detail;
};

llvm::StringRef toString(SyntheticArchetype archetype);
llvm::StringRef toString(RequestRejection reason);
llvm::Error validateRequest(const WorkloadRequest &request);
llvm::Expected<WorkloadRequest> parseRequest(const llvm::json::Value &json);
llvm::json::Value serializeTree(const WorkloadTree &tree);
llvm::json::Value serializeIdentity(const WorkloadRequest &request);
llvm::json::Value serializeLineage(const WorkloadRequest &request);
std::string canonicalJson(const llvm::json::Value &value);

/// The compiled sizes admitted for a target size `T`: within 20% of it,
/// [ceil(4 T / 5), floor(6 T / 5)].
struct SizeWindow {
  std::uint64_t lowest, highest;
  bool contains(std::uint64_t size) const {
    return lowest <= size && size <= highest;
  }
};
SizeWindow sizeWindow(std::uint64_t target);

/// A realized tree with its observed compiled size.
struct SizedAttempt {
  const WorkloadTree *tree;
  std::uint64_t observed;
};

/// The next attempt after `attempts`, oldest first, whose last attempt
/// missed the window of `target`; none when every tree the sizing rule
/// reaches has already been attempted. Resizes only structural sizes.
/// Operation choice, rates, policies and tree structure remain part of the
/// original request.
std::optional<WorkloadTree> resize(llvm::ArrayRef<SizedAttempt> attempts,
                                   std::uint64_t target);

} // namespace loom::synthetic

#endif // LOOM_SYNTHETIC_CATALOG_H
