#ifndef LOOM_LIB_FRONTEND_COMPILATION_STRUCTUREDOWNERSHIPANALYSIS_H
#define LOOM_LIB_FRONTEND_COMPILATION_STRUCTUREDOWNERSHIPANALYSIS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <optional>
#include <string>
#include <vector>

namespace loom {
class SpatialRegionOp;
namespace fabric {
class FinalizedFabricRoot;
} // namespace fabric
} // namespace loom

namespace loom::frontend::detail {

llvm::Error materializeConstantRotates(
    loom::SpatialRegionOp spatial, const fabric::FinalizedFabricRoot &fabric);

std::optional<std::string>
explainCallableOwnershipRejection(mlir::LLVM::LLVMFuncOp function);

std::optional<std::string>
explainGraphStructuralOwnershipRejection(mlir::ModuleOp module,
                                         mlir::Operation *selection);

bool containsGeneralCall(mlir::Operation *selection);

struct OperationClosure {
  llvm::SmallVector<mlir::Value> liveIns;
  llvm::SmallVector<mlir::Value> liveOuts;
  llvm::SmallVector<mlir::arith::ConstantOp> constants;
};

/// Derives the selected operation's external SSA closure exactly once in
/// deterministic first-use order. Scalar literals remain part of the selected
/// program; only genuinely dynamic values cross its launch boundary.
OperationClosure deriveOperationClosure(mlir::Operation *operation);

/// Specialize an effectful continuation through the original branch arms
/// when a selected pointer is drawn from different service objects.
llvm::Expected<bool> specializePointerServiceContinuations(
    mlir::Operation *selection,
    llvm::function_ref<llvm::Error(const mlir::IRMapping &)> observeClones);

struct CallableOwnershipBoundary final {
  llvm::SmallVector<mlir::LLVM::AddressOfOp, 4> addresses;
  llvm::SmallVector<mlir::LLVM::UndefOp, 4> undefs;
  llvm::SmallVector<mlir::Value, 8> inputs;
  llvm::SmallVector<mlir::Value, 1> outputs;
};

struct CallableSpatialSlice final {
  llvm::SmallVector<mlir::Operation *, 16> body;
  llvm::SmallVector<mlir::Value, 8> liveIns;
  llvm::SmallVector<mlir::Value, 1> liveOuts;
};

CallableOwnershipBoundary
deriveCallableOwnershipBoundary(mlir::LLVM::LLVMFuncOp function);

CallableSpatialSlice
deriveCallableSpatialSlice(mlir::LLVM::LLVMFuncOp function,
                           const CallableOwnershipBoundary &boundary);

std::optional<std::string>
retainAddressIndexDependencies(mlir::ModuleOp module,
                               llvm::ArrayRef<mlir::Operation *> selectedBody,
                               std::vector<mlir::Value> &liveIns,
                               std::vector<mlir::Operation *> &retained);

std::optional<std::string>
explainRootRelativeBoundaryRejection(mlir::Operation *spatial);

std::optional<std::string>
completeMemoryServiceBoundary(llvm::ArrayRef<mlir::Operation *> selectedBody,
                              std::vector<mlir::Value> &liveIns);

std::optional<std::string> explainPointerAddressedMemoryRejection(
    llvm::ArrayRef<mlir::Operation *> selectedBody,
    llvm::ArrayRef<mlir::Value> liveIns);

} // namespace loom::frontend::detail

#endif // LOOM_LIB_FRONTEND_COMPILATION_STRUCTUREDOWNERSHIPANALYSIS_H
