#include "Dataflow/IR/DataflowCanonicalArtifact.h"

#include "CallbackHeapStorage.h"
#include "Common/LLVMCallBoundary.h"
#include "InvocationValueForwarding.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <functional>
#include <optional>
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

llvm::Error unsupportedInlineAssembly(mlir::LLVM::LLVMFuncOp function) {
  return unsupportedInvocation(
      "application invocation closure contains inline assembly in '" +
      function.getSymName() + "'");
}

class CallbackEscapeProjection {
  mlir::ModuleOp module;
  mlir::LLVM::LLVMFuncOp entry;
  bool hasOpaqueDeclaration;
  const loom::LLVMCallBoundary &boundary;
  mlir::SymbolTableCollection symbols;
  std::optional<detail::CallbackHeapStorage> heapStorage;
  llvm::SmallPtrSet<mlir::Operation *, 32> reachable;
  llvm::SmallPtrSet<mlir::Operation *, 16> callbackEntries;
  llvm::SmallPtrSet<mlir::Operation *, 32> callbackReachable;

  detail::CallbackHeapStorage *getHeapStorage() {
    if (!boundary.hasAuditedAllocator())
      return nullptr;
    if (!heapStorage)
      heapStorage.emplace(module, entry, reachable, callbackEntries, boundary,
                          symbols);
    return &*heapStorage;
  }

  bool followStorageLoads(mlir::Value address,
                          llvm::SmallVectorImpl<mlir::Value> &values,
                          llvm::SmallPtrSetImpl<mlir::Value> &seen) {
    llvm::SmallVector<mlir::Value> addresses{address};
    while (!addresses.empty()) {
      mlir::Value alias = addresses.pop_back_val();
      if (!seen.insert(alias).second)
        continue;
      for (mlir::Operation *user : alias.getUsers()) {
        if (auto owner = user->getParentOfType<mlir::LLVM::LLVMFuncOp>();
            owner && !reachable.contains(owner))
          continue;
        if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(user);
            load && load.getAddr() == alias && !load.getVolatile_() &&
            load.getOrdering() == mlir::LLVM::AtomicOrdering::not_atomic) {
          values.push_back(load.getResult());
          continue;
        }
        if (auto store = llvm::dyn_cast<mlir::LLVM::StoreOp>(user);
            store && !store.getVolatile_() &&
            store.getOrdering() == mlir::LLVM::AtomicOrdering::not_atomic) {
          if (store.getAddr() == alias && store.getValue() != alias)
            continue;
          if (store.getValue() == alias)
            if (auto *heap = getHeapStorage();
                heap && heap->followStoredAddress(store, addresses))
              continue;
        }
        if (auto gep = llvm::dyn_cast<mlir::LLVM::GEPOp>(user);
            gep && gep.getBase() == alias) {
          addresses.push_back(gep.getResult());
          continue;
        }
        if (llvm::isa<mlir::LLVM::BitcastOp, mlir::LLVM::AddrSpaceCastOp>(user)) {
          addresses.push_back(user->getResult(0));
          continue;
        }
        if (llvm::isa<mlir::LLVM::LifetimeStartOp, mlir::LLVM::LifetimeEndOp>(
                user))
          continue;
        if (boundary.hasAuditedAllocator() &&
            llvm::all_of(user->getOpOperands(), [&](mlir::OpOperand &use) {
              return use.get() != alias ||
                     detail::followBranchOperand(use, [&](mlir::Value target) {
                       addresses.push_back(target);
                     });
            }))
          continue;
        return false;
      }
    }
    return true;
  }

  bool followGlobalLoads(mlir::LLVM::GlobalOp global,
                         llvm::SmallVectorImpl<mlir::Value> &values,
                         llvm::SmallPtrSetImpl<mlir::Value> &seen) {
    if (global.getLinkage() != mlir::LLVM::Linkage::Private &&
        global.getLinkage() != mlir::LLVM::Linkage::Internal)
      return false;
    auto uses = mlir::SymbolTable::getSymbolUses(global, module);
    return uses && llvm::all_of(*uses, [&](const auto &use) {
      auto address = llvm::dyn_cast<mlir::LLVM::AddressOfOp>(use.getUser());
      return address && followStorageLoads(address.getResult(), values, seen);
    });
  }

  bool followStoredValue(mlir::LLVM::StoreOp store, mlir::Value value,
                         llvm::SmallVectorImpl<mlir::Value> &values,
                         llvm::SmallPtrSetImpl<mlir::Value> &seen) {
    if (store.getValue() != value || store.getVolatile_() ||
        store.getOrdering() != mlir::LLVM::AtomicOrdering::not_atomic)
      return false;
    mlir::Value address = store.getAddr();
    for (;;) {
      if (auto gep = address.getDefiningOp<mlir::LLVM::GEPOp>())
        address = gep.getBase();
      else if (auto cast = address.getDefiningOp<mlir::LLVM::BitcastOp>())
        address = cast.getArg();
      else if (auto cast = address.getDefiningOp<mlir::LLVM::AddrSpaceCastOp>())
        address = cast.getArg();
      else
        break;
    }
    if (address.getDefiningOp<mlir::LLVM::AllocaOp>())
      return followStorageLoads(address, values, seen);
    if (auto symbol = address.getDefiningOp<mlir::LLVM::AddressOfOp>())
      if (auto global = symbols.lookupNearestSymbolFrom<mlir::LLVM::GlobalOp>(
              symbol, symbol.getGlobalNameAttr()))
        return followGlobalLoads(global, values, seen);
    auto *heap = getHeapStorage();
    return heap && heap->followStoredCallback(store.getAddr(), values);
  }

  bool followReturns(mlir::LLVM::LLVMFuncOp callee,
                     llvm::SmallVectorImpl<mlir::Value> &values) {
    if (!callee || callee == entry || callbackEntries.contains(callee))
      return false;
    auto uses = mlir::SymbolTable::getSymbolUses(callee, module);
    if (!uses)
      return false;
    for (const auto &use : *uses) {
      auto call = llvm::dyn_cast<mlir::CallOpInterface>(use.getUser());
      if (call && call.resolveCallableInTable(&symbols) == callee &&
          reachable.contains(call->getParentOfType<mlir::LLVM::LLVMFuncOp>()))
        llvm::append_range(values, call->getResults());
    }
    return true;
  }

  bool followInternalAlias(mlir::LLVM::AliasOp alias,
                           llvm::SmallVectorImpl<mlir::Value> &values) {
    if (!boundary.hasAuditedAllocator() ||
        (alias.getLinkage() != mlir::LLVM::Linkage::Internal &&
         alias.getLinkage() != mlir::LLVM::Linkage::Private))
      return false;
    auto uses = mlir::SymbolTable::getSymbolUses(alias, module);
    return uses && llvm::all_of(*uses, [&](const auto &use) {
             auto *user = use.getUser();
             if (auto function =
                     user->template getParentOfType<mlir::LLVM::LLVMFuncOp>();
                 function && !reachable.contains(function))
               return true;
             auto address = llvm::dyn_cast<mlir::LLVM::AddressOfOp>(user);
             if (!address)
               return false;
             values.push_back(address.getResult());
             return true;
           });
  }

  bool canEscapeToCallback(mlir::Value address) {
    llvm::SmallPtrSet<mlir::Value, 16> visited;
    llvm::SmallPtrSet<mlir::Value, 16> followedStorage;
    llvm::SmallVector<mlir::Value> pending{address};
    while (!pending.empty()) {
      mlir::Value value = pending.pop_back_val();
      if (!visited.insert(value).second)
        continue;
      for (mlir::OpOperand &use : value.getUses()) {
        mlir::Operation *user = use.getOwner();
        if (llvm::isa<mlir::LLVM::ICmpOp>(user))
          continue;
        if (llvm::isa<mlir::LLVM::BitcastOp, mlir::LLVM::AddrSpaceCastOp,
                      mlir::LLVM::PtrToIntOp, mlir::LLVM::IntToPtrOp,
                      mlir::LLVM::SelectOp, mlir::LLVM::InsertValueOp,
                      mlir::LLVM::ExtractValueOp>(user)) {
          pending.push_back(user->getResult(0));
          continue;
        }
        if (detail::followBranchOperand(
                use, [&](mlir::Value target) { pending.push_back(target); }))
          continue;
        if (auto store = llvm::dyn_cast<mlir::LLVM::StoreOp>(user)) {
          if (!followStoredValue(store, value, pending, followedStorage))
            return true;
          continue;
        }
        if (llvm::isa<mlir::LLVM::ReturnOp>(user)) {
          if (auto global = user->getParentOfType<mlir::LLVM::GlobalOp>()) {
            if (!followGlobalLoads(global, pending, followedStorage))
              return true;
          } else if (auto alias =
                         user->getParentOfType<mlir::LLVM::AliasOp>()) {
            if (!followInternalAlias(alias, pending))
              return true;
          } else if (!followReturns(
                         user->getParentOfType<mlir::LLVM::LLVMFuncOp>(),
                         pending))
            return true;
          continue;
        }
        auto call = llvm::dyn_cast<mlir::CallOpInterface>(user);
        if (!call)
          return true;
        auto arguments = call.getArgOperands();
        if (arguments.empty() ||
            use.getOperandNumber() < arguments.getBeginOperandIndex())
          return true;
        const unsigned ordinal =
            use.getOperandNumber() - arguments.getBeginOperandIndex();
        if (ordinal >= arguments.size())
          return true;
        auto callee = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(
            call.resolveCallableInTable(&symbols));
        if (!callee)
          return true;
        if (callee.isExternal()) {
          if (!boundary.hasNoCallbackGuarantee(callee))
            return true;
          if (call->getNumResults() != 0)
            llvm::append_range(pending, call->getResults());
          continue;
        }
        mlir::Block &entry = callee.getBody().front();
        if (ordinal >= entry.getNumArguments())
          return true;
        pending.push_back(entry.getArgument(ordinal));
      }
    }
    return false;
  }

  llvm::Error addCallbackEntry(mlir::LLVM::LLVMFuncOp target,
                               llvm::ArrayRef<mlir::Operation *> owners) {
    if (!callbackEntries.insert(target).second)
      return llvm::Error::success();
    heapStorage.reset();
    llvm::SmallVector<mlir::LLVM::LLVMFuncOp> pending{target};
    auto unproved = [&] {
      return unsupportedInvocation("application invocation closure has an "
                                   "unproved callback through '" +
                                   target.getSymName() + "'");
    };
    while (!pending.empty()) {
      auto function = pending.pop_back_val();
      if (llvm::is_contained(owners, function.getOperation()))
        return unproved();
      if (function.isExternal()) {
        hasOpaqueDeclaration |= !boundary.hasNoCallbackGuarantee(function);
        continue;
      }
      if (!callbackReachable.insert(function).second)
        continue;
      reachable.insert(function);
      bool hasInlineAssembly = false;
      auto scanned = function.walk([&](mlir::Operation *operation) {
        if (llvm::isa<mlir::LLVM::InlineAsmOp>(operation)) {
          hasInlineAssembly = true;
          return mlir::WalkResult::interrupt();
        }
        auto call = llvm::dyn_cast<mlir::CallOpInterface>(operation);
        if (!call)
          return mlir::WalkResult::advance();
        auto callee = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(
            call.resolveCallableInTable(&symbols));
        if (!callee)
          return mlir::WalkResult::interrupt();
        pending.push_back(callee);
        return mlir::WalkResult::advance();
      });
      if (scanned.wasInterrupted())
        return hasInlineAssembly ? unsupportedInlineAssembly(function)
                                 : unproved();
    }
    return llvm::Error::success();
  }

  llvm::Error addUntrackedSymbolUses(llvm::ArrayRef<mlir::Operation *> owners) {
    auto uses = mlir::SymbolTable::getSymbolUses(&module.getBodyRegion());
    if (!uses)
      return unsupportedInvocation("application invocation closure has "
                                   "unproved module symbol uses");
    llvm::SmallPtrSet<mlir::Operation *, 32> trackedUsers;
    for (const auto &use : *uses) {
      auto target = symbols.lookupNearestSymbolFrom<mlir::LLVM::LLVMFuncOp>(
          use.getUser(), use.getSymbolRef());
      if (!target)
        continue;
      if (auto call = llvm::dyn_cast<mlir::CallOpInterface>(use.getUser());
          call && call.getCallableForCallee().dyn_cast<mlir::SymbolRefAttr>() ==
                      use.getSymbolRef() &&
          trackedUsers.insert(use.getUser()).second)
        continue;
      if (auto address = llvm::dyn_cast<mlir::LLVM::AddressOfOp>(use.getUser());
          address && address.getGlobalNameAttr() == use.getSymbolRef() &&
          trackedUsers.insert(use.getUser()).second)
        continue;
      // These hooks are invoked independently of the ABI wrapper. A non-call
      // symbol use also gives the target an invocation we cannot project.
      if (llvm::Error error = addCallbackEntry(target, owners))
        return error;
    }
    return llvm::Error::success();
  }

public:
  CallbackEscapeProjection(mlir::ModuleOp module, mlir::LLVM::LLVMFuncOp entry,
                           bool hasOpaqueDeclaration,
                           const loom::LLVMCallBoundary &boundary)
      : module(module), entry(entry),
        hasOpaqueDeclaration(hasOpaqueDeclaration), boundary(boundary) {}

  void addReachable(mlir::Operation *function) { reachable.insert(function); }

  llvm::Error requireProvablePaths(llvm::ArrayRef<mlir::Operation *> owners) {
    if (llvm::Error error = addUntrackedSymbolUses(owners))
      return error;
    while (hasOpaqueDeclaration) {
      bool expanded = false;
      std::optional<llvm::Error> error;
      module.walk([&](mlir::LLVM::AddressOfOp address) {
        auto caller = address->getParentOfType<mlir::LLVM::LLVMFuncOp>();
        if (caller && !reachable.contains(caller))
          return mlir::WalkResult::advance();
        auto target = symbols.lookupNearestSymbolFrom<mlir::LLVM::LLVMFuncOp>(
            address, address.getGlobalNameAttr());
        if (!target || target.isExternal() || callbackEntries.contains(target) ||
            !canEscapeToCallback(address.getResult()))
          return mlir::WalkResult::advance();
        expanded = true;
        if (llvm::Error failure = addCallbackEntry(target, owners)) {
          error.emplace(std::move(failure));
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      });
      if (error)
        return std::move(*error);
      if (!expanded)
        break;
    }
    return llvm::Error::success();
  }
};

class DirectInvocationClosure {
  struct Edge {
    mlir::CallOpInterface call;
    mlir::LLVM::LLVMFuncOp callee;
  };
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<Edge, 4>> edges;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Operation *, 4>>
      callers;
  llvm::SmallPtrSet<mlir::Operation *, 16> active;
  llvm::SmallVector<mlir::LLVM::LLVMFuncOp> recursive;
  bool hasOpaqueDeclaration = false;
  loom::LLVMCallBoundary boundary;

  llvm::SmallPtrSet<mlir::Operation *, 16>
  ancestors(llvm::ArrayRef<mlir::Operation *> owners) const {
    llvm::SmallPtrSet<mlir::Operation *, 16> reached;
    llvm::SmallVector<mlir::Operation *> pending(owners);
    while (!pending.empty()) {
      mlir::Operation *function = pending.pop_back_val();
      if (!reached.insert(function).second)
        continue;
      if (auto found = callers.find(function); found != callers.end())
        llvm::append_range(pending, found->second);
    }
    return reached;
  }

public:
  DirectInvocationClosure(mlir::ModuleOp module,
                          loom::InvocationRuntime runtime)
      : boundary(module, runtime) {}

  // Discover every resolved edge once. An unrelated recursive helper cannot
  // obscure an invocation, but an indirect or unresolved edge still can.
  llvm::Error collect(mlir::LLVM::LLVMFuncOp function) {
    if (edges.contains(function.getOperation()))
      return llvm::Error::success();
    if (!active.insert(function.getOperation()).second) {
      recursive.push_back(function);
      return llvm::Error::success();
    }
    llvm::SmallVector<Edge, 4> calls;
    llvm::Error error = llvm::Error::success();
    function.walk([&](mlir::Operation *operation) {
      if (error)
        return mlir::WalkResult::interrupt();
      if (llvm::isa<mlir::LLVM::InlineAsmOp>(operation)) {
        error = unsupportedInlineAssembly(function);
        return mlir::WalkResult::interrupt();
      }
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
      if (callee.isExternal()) {
        hasOpaqueDeclaration |= !boundary.hasNoCallbackGuarantee(callee);
        return mlir::WalkResult::advance();
      }
      calls.push_back({call, callee});
      callers[callee.getOperation()].push_back(function.getOperation());
      if (llvm::Error nested = collect(callee))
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

  llvm::Error
  requireProvablePathsFor(mlir::ModuleOp module, mlir::LLVM::LLVMFuncOp entry,
                          llvm::ArrayRef<mlir::Operation *> owners) const {
    if (owners.empty())
      return llvm::Error::success();
    if (loom::hasModuleAssembly(module))
      return unsupportedInvocation("application invocation closure contains "
                                   "module assembly");
    {
      CallbackEscapeProjection callbacks(module, entry, hasOpaqueDeclaration,
                                         boundary);
      for (mlir::Operation *function : llvm::make_first_range(edges))
        callbacks.addReachable(function);
      if (llvm::Error error = callbacks.requireProvablePaths(owners))
        return error;
    }
    if (recursive.empty())
      return llvm::Error::success();
    const auto reachingOwners = ancestors(owners);
    llvm::SmallPtrSet<mlir::Operation *, 16> reachedFromOwners;
    llvm::SmallVector<mlir::Operation *> pending(owners);
    while (!pending.empty()) {
      mlir::Operation *function = pending.pop_back_val();
      if (!reachedFromOwners.insert(function).second)
        continue;
      if (auto found = edges.find(function); found != edges.end())
        for (Edge edge : found->second)
          pending.push_back(edge.callee.getOperation());
    }
    // Each reachable directed cycle contributes a DFS back edge in its
    // strongly connected component. Every member has the same reachability
    // to and from a root owner.
    for (mlir::LLVM::LLVMFuncOp function : recursive)
      if (reachingOwners.contains(function.getOperation()) ||
          reachedFromOwners.contains(function.getOperation()))
        return unsupportedInvocation("application invocation closure is "
                                     "recursive at '" + function.getSymName() +
                                     "'");
    return llvm::Error::success();
  }

  std::vector<CanonicalDirectInvocationPathView>
  paths(mlir::LLVM::LLVMFuncOp entry, mlir::LLVM::LLVMFuncOp target) const {
    const auto reachesTarget = ancestors({target.getOperation()});
    if (!reachesTarget.contains(entry.getOperation()))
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
        if (!reachesTarget.contains(edge.callee.getOperation()))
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
    llvm::StringRef entrySymbol, loom::InvocationRuntime runtime) const {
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
  llvm::SmallVector<mlir::Operation *> owners;
  DirectInvocationClosure closure(module_, runtime);
  // Preserve the empty-root case, which has no invocation to project.
  if (!rootThreadLaunches_.empty())
    if (llvm::Error error = closure.collect(entry))
      return error;
  for (const CanonicalRootThreadLaunchView &root : rootThreadLaunches_) {
    auto owner = root.op->getParentOfType<mlir::LLVM::LLVMFuncOp>();
    if (!owner || owner.isExternal())
      return invocationPathError(
          "root launch is not owned by a defined LLVM callable");
    owners.push_back(owner.getOperation());
    if (closure.contains(owner))
      roots.push_back(root.ref);
  }
  if (llvm::Error error =
          closure.requireProvablePathsFor(module_, entry, owners))
    return error;
  return roots;
}

llvm::Expected<std::vector<CanonicalDirectInvocationPathView>>
CanonicalDataflowProgramView::projectRootThreadInvocationPathsFromAbiEntry(
    llvm::StringRef entrySymbol, RootThreadLaunchRef root,
    loom::InvocationRuntime runtime) const {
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
  DirectInvocationClosure closure(module_, runtime);
  if (llvm::Error error = closure.collect(entry))
    return error;
  if (llvm::Error error =
          closure.requireProvablePathsFor(module_, entry,
                                          {owner.getOperation()}))
    return error;
  if (!closure.contains(owner))
    return invocationPathError(
        "root owner '" + owner.getSymName() +
        "' has no direct call path from application entry '" + entrySymbol +
        "'");
  return closure.paths(entry, owner);
}

} // namespace dataflow
