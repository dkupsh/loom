#ifndef DATAFLOW_IR_DATAFLOWGRAPHVALIDATION_H
#define DATAFLOW_IR_DATAFLOWGRAPHVALIDATION_H

#include "Dataflow/IR/DataflowOps.h"

#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>

namespace dataflow {

/// Retirement-close validation exhausted the graph's witness search budget.
class GraphValidationBudgetExceeded final
    : public llvm::ErrorInfo<GraphValidationBudgetExceeded> {
public:
  static char ID;
  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;
};

/// Witness expansions spent by retirement-close searches against one fixed
/// cap. Validating one graph uses a fresh budget; a caller that proves several
/// candidates may share one budget to bound their total work.
class RetirementCloseBudget final {
public:
  /// Charges one witness expansion. Returns false once the cap is spent, after
  /// which the budget stays exhausted.
  bool charge();
  bool exhausted() const;

private:
  std::uint64_t expansions = 0;
};

/// Whether the completion events causally cover this phase's false close.
/// Ordered phase cardinality alone is not a close witness for another instance.
/// Returns a typed error if the search exhausts the budget.
llvm::Expected<bool> retirementCoversClose(mlir::Value closeSignal,
                                           mlir::ValueRange completion,
                                           RetirementCloseBudget &budget);

llvm::Error validateFinalizedGraph(GraphOp graph);
/// Validates a graph whose retirement-close searches charge `budget`.
llvm::Error validateFinalizedGraph(GraphOp graph,
                                   RetirementCloseBudget &budget);
llvm::Error validateFinalizedProgram(::mlir::ModuleOp module);

/// Whether a pointer is directly defined by an undef or poison operation.
bool isStaticallyExceptionalPointer(mlir::Value value);

/// One producer or consumer binding of a logical channel under a single root
/// thread launch. `site` is the `dataflow.channel.send`/`receive` operation or
/// the `dataflow.graph.launch` operation; `streamOrdinal` and `sourceMap` are
/// set only for a graph stream binding (the map only for a stream input).
struct ChannelEndpointBinding {
  ThreadLaunchOp rootLaunch;
  ThreadOp thread;
  std::optional<unsigned> threadArgumentOrdinal;
  ::mlir::Operation *site = nullptr;
  std::optional<unsigned> streamOrdinal;
  std::optional<::mlir::AffineMap> sourceMap;
};

/// The complete relation of one dynamic channel context. Every producer site
/// belongs to exactly one thread argument or thread-local binding; sequential
/// and structured mutually exclusive sites under that binding contribute to
/// the same ordered event sequence. Consumers remain a non-empty set in
/// program-discovery order.
struct ChannelRelation {
  llvm::SmallVector<ChannelEndpointBinding, 1> producers;
  llvm::SmallVector<ChannelEndpointBinding, 2> consumers;
};

/// Discover every dynamic channel context of `module` and deliver its exact
/// computed relation to `callback`. An externally bound or host-created channel
/// contributes one relation. A channel created inside a dense thread
/// definition contributes one relation for each root launch of that thread.
/// This is the single shared owner of channel discovery: both finalized-program
/// validation and read-only view import route through it.
llvm::Error forEachChannelRelation(
    ::mlir::ModuleOp module,
    llvm::function_ref<llvm::Error(::mlir::Value, const ChannelRelation &)>
        callback);

} // namespace dataflow

#endif // DATAFLOW_IR_DATAFLOWGRAPHVALIDATION_H
