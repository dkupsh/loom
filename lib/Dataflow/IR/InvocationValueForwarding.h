#ifndef LOOM_DATAFLOW_IR_INVOCATIONVALUEFORWARDING_H
#define LOOM_DATAFLOW_IR_INVOCATIONVALUEFORWARDING_H

#include "mlir/Interfaces/ControlFlowInterfaces.h"

namespace dataflow::detail {

/// Visits every SSA destination for an explicitly forwarded branch operand.
template <typename Visit>
bool followBranchOperand(mlir::OpOperand &use, Visit visit) {
  auto *operation = use.getOwner();
  const unsigned ordinal = use.getOperandNumber();
  if (auto branch = llvm::dyn_cast<mlir::BranchOpInterface>(operation)) {
    if (auto argument = branch.getSuccessorBlockArgument(ordinal)) {
      visit(*argument);
      return true;
    }
  }

  auto terminator =
      llvm::dyn_cast<mlir::RegionBranchTerminatorOpInterface>(operation);
  auto branch = llvm::dyn_cast_or_null<mlir::RegionBranchOpInterface>(
      terminator ? operation->getParentOp() : operation);
  if (!branch)
    return false;
  llvm::SmallVector<mlir::RegionSuccessor, 2> successors;
  branch.getSuccessorRegions(terminator ? mlir::RegionBranchPoint(terminator)
                                        : mlir::RegionBranchPoint::parent(),
                             successors);
  bool forwarded = false;
  for (auto successor : successors) {
    auto operands = terminator ? terminator.getSuccessorOperands(successor)
                               : branch.getEntrySuccessorOperands(successor);
    if (operands.empty() || ordinal < operands.getBeginOperandIndex())
      continue;
    const unsigned index = ordinal - operands.getBeginOperandIndex();
    if (index >= operands.size())
      continue;
    auto inputs = branch.getSuccessorInputs(successor);
    if (index >= inputs.size())
      return false;
    visit(inputs[index]);
    forwarded = true;
  }
  return forwarded;
}

} // namespace dataflow::detail

#endif // LOOM_DATAFLOW_IR_INVOCATIONVALUEFORWARDING_H
