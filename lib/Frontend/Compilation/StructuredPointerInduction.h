#ifndef LOOM_FRONTEND_COMPILATION_STRUCTUREDPOINTERINDUCTION_H
#define LOOM_FRONTEND_COMPILATION_STRUCTUREDPOINTERINDUCTION_H

#include "StructuredAddressIndexNarrowing.h"

#include "Frontend/Analysis/MemoryAddressProjection.h"
#include "Frontend/Analysis/PointerLoopProjection.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>
#include <string>

namespace loom::frontend::detail {

struct PointerInductionStride final {
  std::optional<llvm::APInt> constantElements;
  mlir::Value invariantIndex;
  uint64_t elementScale = 1;
  unsigned exactSignedDivideShift = 0;
  std::optional<analysis::ResolvedLinearMemoryAddress> inboundsAdvance;
};

struct PointerInductionLane final {
  unsigned ordinal;
  mlir::Value base;
  mlir::LLVM::GEPOp update;
  mlir::Type accessElementType;
  PointerInductionStride stride;
  mlir::LLVM::GEPNoWrapFlags derivedNoWrapFlags;
  llvm::SmallVector<unsigned, 2> previousResultLanes;
};

struct PointerInductionLoop final {
  mlir::scf::WhileOp operation;
  unsigned iterationStateWidth;
  std::optional<llvm::APInt> maximumIterations;
  llvm::SmallVector<PointerInductionLane, 4> lanes;
  std::optional<analysis::PointerLoopTerminationProjection> pointerTermination;
};

std::optional<PointerInductionLoop>
analyzePointerInductionLoop(mlir::scf::WhileOp loop);

llvm::SmallVector<PointerInductionLoop, 4>
collectPointerInductionLoops(mlir::Operation *operation);

const PointerInductionLane *findPointerLane(const PointerInductionLoop &loop,
                                            unsigned ordinal);

std::optional<std::string> explainPointerIndexNarrowingRejection(
    llvm::ArrayRef<PointerInductionLoop> loops, unsigned width);

void normalizeInferredCountedPointerAddresses(mlir::Operation *selection,
                                              unsigned width);

llvm::Expected<mlir::scf::WhileOp>
rewritePointerInductionLoop(const PointerInductionLoop &plan, unsigned width,
                            BlockReplacementObserver observeReplacement);

} // namespace loom::frontend::detail

#endif
