#include "Dataflow/IR/DataflowCanonicalArtifact.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <functional>
#include <system_error>
#include <utility>
#include <vector>

namespace dataflow {
namespace {

llvm::Error invocationPathError(const llvm::Twine &message) {
  return llvm::createStringError(
      llvm::inconvertibleErrorCode(),
      "dataflow_direct_invocation_invalid: " + message);
}

llvm::Error unsupportedInvocation(const llvm::Twine &message) {
  return llvm::createStringError(
      std::make_error_code(std::errc::not_supported),
      "dataflow_direct_invocation_invalid: " + message);
}

class DirectInvocationClosure {
  struct Edge {
    mlir::CallOpInterface call;
    mlir::LLVM::LLVMFuncOp callee;
  };
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<Edge, 4>> edges;
  llvm::SmallPtrSet<mlir::Operation *, 16> active;

public:
  // A completed callable is validated once, even when many paths share it.
  // The active set still detects cycles, including descendants of a root.
  llvm::Error validate(mlir::LLVM::LLVMFuncOp function) {
    if (edges.contains(function.getOperation()))
      return llvm::Error::success();
    if (!active.insert(function.getOperation()).second)
      return unsupportedInvocation("application invocation closure is "
                                   "recursive at '" + function.getSymName() +
                                   "'");
    llvm::SmallVector<Edge, 4> calls;
    llvm::Error error = llvm::Error::success();
    function.walk([&](mlir::Operation *operation) {
      if (error)
        return mlir::WalkResult::interrupt();
      if (!mlir::isa<mlir::LLVM::CallOp, mlir::LLVM::InvokeOp>(operation))
        return mlir::WalkResult::advance();
      auto call = mlir::cast<mlir::CallOpInterface>(operation);
      auto symbol = call.getCallableForCallee().dyn_cast<mlir::SymbolRefAttr>();
      if (!symbol) {
        const llvm::StringRef kind =
            mlir::isa<mlir::LLVM::InvokeOp>(operation) ? "invoke" : "call";
        error = unsupportedInvocation("application invocation closure "
                                      "contains an indirect " + kind + " in '" +
                                      function.getSymName() + "'");
        return mlir::WalkResult::interrupt();
      }
      auto callee =
          mlir::SymbolTable::lookupNearestSymbolFrom<mlir::LLVM::LLVMFuncOp>(
              operation, symbol);
      if (!callee) {
        error = unsupportedInvocation("application invocation closure "
                                      "contains an unresolved callee '" +
                                      symbol.getRootReference().getValue() +
                                      "' in '" + function.getSymName() + "'");
        return mlir::WalkResult::interrupt();
      }
      if (callee.isExternal())
        return mlir::WalkResult::advance();
      calls.push_back({call, callee});
      if (llvm::Error nested = validate(callee))
        error = std::move(nested);
      return error ? mlir::WalkResult::interrupt()
                   : mlir::WalkResult::advance();
    });
    active.erase(function.getOperation());
    if (!error)
      edges.try_emplace(function.getOperation(), std::move(calls));
    return error;
  }

  bool contains(mlir::LLVM::LLVMFuncOp function) const {
    return edges.contains(function.getOperation());
  }

  std::vector<CanonicalDirectInvocationPathView>
  paths(mlir::LLVM::LLVMFuncOp entry, mlir::LLVM::LLVMFuncOp target) const {
    llvm::DenseMap<mlir::Operation *, bool> reachesTarget;
    std::function<bool(mlir::LLVM::LLVMFuncOp)> reaches =
        [&](mlir::LLVM::LLVMFuncOp function) {
      auto known = reachesTarget.find(function.getOperation());
      if (known != reachesTarget.end())
        return known->second;
      bool reachable = function == target;
      for (const Edge &edge : edges.find(function.getOperation())->second)
        reachable |= reaches(edge.callee);
      reachesTarget.try_emplace(function.getOperation(), reachable);
      return reachable;
    };
    if (!reaches(entry))
      return {};

    std::vector<CanonicalDirectInvocationPathView> result;
    std::vector<mlir::CallOpInterface> path;
    std::function<void(mlir::LLVM::LLVMFuncOp)> enumerate =
        [&](mlir::LLVM::LLVMFuncOp function) {
      if (function == target) {
        result.push_back({path});
        return;
      }
      for (Edge edge : edges.find(function.getOperation())->second) {
        if (!reachesTarget.lookup(edge.callee.getOperation()))
          continue;
        path.push_back(edge.call);
        enumerate(edge.callee);
        path.pop_back();
      }
    };
    enumerate(entry);
    return result;
  }
};

} // namespace

llvm::Expected<std::vector<RootThreadLaunchRef>>
CanonicalDataflowProgramView::projectRootThreadLaunchesReachableFromAbiEntry(
    llvm::StringRef entrySymbol) const {
  if (entrySymbol.empty())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "application ABI entry symbol is empty");
  auto entry = mlir::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(
      mlir::SymbolTable::lookupSymbolIn(module_, entrySymbol));
  if (!entry || entry.isExternal())
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "application ABI entry is not a defined LLVM function");

  std::vector<RootThreadLaunchRef> roots;
  DirectInvocationClosure closure;
  // Preserve the empty-root case, which has no invocation to project.
  if (!rootThreadLaunches_.empty())
    if (llvm::Error error = closure.validate(entry))
      return std::move(error);
  for (const CanonicalRootThreadLaunchView &root : rootThreadLaunches_) {
    auto owner = root.op->getParentOfType<mlir::LLVM::LLVMFuncOp>();
    if (!owner || owner.isExternal())
      return invocationPathError(
          "root launch is not owned by a defined LLVM callable");
    if (closure.contains(owner))
      roots.push_back(root.ref);
  }
  return roots;
}

llvm::Expected<std::vector<CanonicalDirectInvocationPathView>>
CanonicalDataflowProgramView::projectRootThreadInvocationPathsFromAbiEntry(
    llvm::StringRef entrySymbol, RootThreadLaunchRef root) const {
  auto resolved = resolve(root);
  if (!resolved)
    return resolved.takeError();
  auto owner = resolved->op
                   ? resolved->op->getParentOfType<mlir::LLVM::LLVMFuncOp>()
                   : mlir::LLVM::LLVMFuncOp{};
  if (!owner || owner.isExternal())
    return invocationPathError(
        "root launch is not owned by a defined LLVM callable");
  auto entry = mlir::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(
      mlir::SymbolTable::lookupSymbolIn(module_, entrySymbol));
  if (!entry || entry.isExternal())
    return invocationPathError("entry or target is not a defined LLVM callable");
  DirectInvocationClosure closure;
  if (llvm::Error error = closure.validate(entry))
    return std::move(error);
  auto paths = closure.paths(entry, owner);
  if (paths.empty())
    return invocationPathError(
        "root owner '" + owner.getSymName() +
        "' has no direct call path from application entry '" + entrySymbol +
        "'");
  return paths;
}

} // namespace dataflow
