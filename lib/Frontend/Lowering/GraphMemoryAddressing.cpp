#include "Frontend/Lowering/GraphMemoryAddressing.h"

#include "Dataflow/IR/DataflowOps.h"
#include "Frontend/Analysis/MemoryProvenance.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace loom::lowering {
namespace {

enum class PointerProjection { Object, ExactBase };

class PointerServiceRootResolver {
public:
  PointerServiceRootResolver(
      llvm::function_ref<bool(mlir::Value)> isBoundaryRoot,
      const PointerServiceBindings &bindings, PointerProjection projection)
      : isBoundaryRoot(isBoundaryRoot), bindings(bindings),
        projection(projection) {}

  mlir::Value resolve(mlir::Value pointer) const {
    llvm::DenseSet<mlir::Value> visiting;
    return resolve(pointer, visiting, LoopRoots{});
  }

private:
  using LoopRoots = llvm::DenseMap<mlir::Value, mlir::Value>;

  mlir::Value resolveLoopRoot(mlir::Value lane, mlir::Value initial,
                              mlir::Value backedge,
                              llvm::DenseSet<mlir::Value> &visiting,
                              const LoopRoots &loopRoots) const {
    auto initialPath = visiting;
    mlir::Value root = resolve(initial, initialPath, loopRoots);
    if (!root)
      return {};

    auto assumptions = loopRoots;
    assumptions.try_emplace(lane, root);
    // The backedge is a separate induction obligation with this lane bound to
    // its initial root. It can revisit nested loop results from the use path.
    llvm::DenseSet<mlir::Value> backedgePath;
    return resolve(backedge, backedgePath, assumptions) == root ? root
                                                                : mlir::Value{};
  }

  mlir::Value resolve(mlir::Value pointer,
                      llvm::DenseSet<mlir::Value> &visiting,
                      const LoopRoots &loopRoots) const {
    if (!pointer)
      return {};
    if (mlir::Value root = loopRoots.lookup(pointer))
      return root;
    if (isBoundaryRoot(pointer))
      return pointer;
    if (!visiting.insert(pointer).second)
      return {};

    auto follow = [&](mlir::Value value) {
      return resolve(value, visiting, loopRoots);
    };
    auto alternative = [&](mlir::Value value) {
      auto path = visiting;
      return resolve(value, path, loopRoots);
    };
    if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(pointer)) {
      mlir::Operation *parent = argument.getOwner()->getParentOp();
      if (auto loop = llvm::dyn_cast_or_null<mlir::scf::ForOp>(parent)) {
        if (argument.getOwner() == loop.getBody() &&
            argument.getArgNumber() > 0) {
          unsigned ordinal = argument.getArgNumber() - 1;
          if (ordinal < loop.getInitArgs().size() &&
              ordinal < loop.getYieldedValues().size())
            return resolveLoopRoot(argument, loop.getInitArgs()[ordinal],
                                   loop.getYieldedValues()[ordinal], visiting,
                                   loopRoots);
        }
      }
      if (auto loop = llvm::dyn_cast_or_null<mlir::scf::WhileOp>(parent)) {
        unsigned ordinal = argument.getArgNumber();
        if (argument.getOwner() == loop.getBeforeBody() &&
            ordinal < loop.getInits().size() &&
            ordinal < loop.getYieldOp().getNumOperands())
          return resolveLoopRoot(argument, loop.getInits()[ordinal],
                                 loop.getYieldOp().getOperand(ordinal),
                                 visiting, loopRoots);
        if (argument.getOwner() == loop.getAfterBody() &&
            ordinal < loop.getConditionOp().getArgs().size())
          return follow(loop.getConditionOp().getArgs()[ordinal]);
      }
      return {};
    }

    mlir::Value descriptor;
    if (auto read = pointer.getDefiningOp<mlir::LLVM::LoadOp>())
      descriptor = follow(read.getAddr());
    else if (auto read = pointer.getDefiningOp<dataflow::LoadOp>()) {
      if (llvm::isa<mlir::LLVM::LLVMPointerType>(read.getAddr().getType()))
        descriptor = follow(read.getAddr());
      else
        descriptor = read.getMem();
    }
    if (descriptor && projection == PointerProjection::Object) {
      mlir::Value target = bindings.lookup(descriptor);
      return target && isBoundaryRoot(target) ? target : mlir::Value{};
    }

    if (auto gep = pointer.getDefiningOp<mlir::LLVM::GEPOp>()) {
      if (projection == PointerProjection::ExactBase &&
          !llvm::all_of(gep.getIndices(), [](auto index) {
            if (auto attr = llvm::dyn_cast_if_present<mlir::IntegerAttr>(index))
              return attr.getValue().isZero();
            auto value = llvm::cast<mlir::Value>(index);
            llvm::APInt constant;
            return mlir::matchPattern(value, mlir::m_ConstantInt(&constant)) &&
                   constant.isZero();
          }))
        return {};
      return follow(gep.getBase());
    }
    if (auto carry = pointer.getDefiningOp<dataflow::CarryOp>()) {
      if (projection == PointerProjection::Object)
        return follow(carry.getInit());
      return {};
    }
    if (auto invariant = pointer.getDefiningOp<dataflow::InvariantOp>())
      return follow(invariant.getInit());
    if (auto gate = pointer.getDefiningOp<dataflow::GateOp>())
      return follow(gate.getBeforeValue());
    if (auto sync = pointer.getDefiningOp<dataflow::SyncOp>()) {
      unsigned ordinal = llvm::cast<mlir::OpResult>(pointer).getResultNumber();
      if (ordinal < sync.getInputs().size())
        return follow(sync.getInputs()[ordinal]);
    }
    if (auto select = pointer.getDefiningOp<mlir::arith::SelectOp>()) {
      mlir::Value root = alternative(select.getTrueValue());
      return root && root == alternative(select.getFalseValue())
                 ? root
                 : mlir::Value{};
    }

    auto result = llvm::dyn_cast<mlir::OpResult>(pointer);
    if (!result)
      return {};
    const unsigned ordinal = result.getResultNumber();
    if (auto loop = llvm::dyn_cast<mlir::scf::ForOp>(result.getOwner())) {
      if (ordinal < loop.getRegionIterArgs().size())
        return follow(loop.getRegionIterArgs()[ordinal]);
      return {};
    }
    if (auto loop = llvm::dyn_cast<mlir::scf::WhileOp>(result.getOwner())) {
      if (ordinal < loop.getConditionOp().getArgs().size())
        return follow(loop.getConditionOp().getArgs()[ordinal]);
      return {};
    }

    if (!llvm::isa<mlir::scf::IfOp, mlir::scf::IndexSwitchOp>(
            result.getOwner()))
      return {};
    mlir::Value root;
    for (mlir::Region &region : result.getOwner()->getRegions()) {
      if (region.empty())
        return {};
      auto yield =
          llvm::dyn_cast<mlir::scf::YieldOp>(region.front().getTerminator());
      if (!yield || ordinal >= yield.getNumOperands())
        return {};
      mlir::Value incoming = alternative(yield.getOperand(ordinal));
      if (!incoming || (root && root != incoming))
        return {};
      root = incoming;
    }
    return root;
  }

  llvm::function_ref<bool(mlir::Value)> isBoundaryRoot;
  const PointerServiceBindings &bindings;
  PointerProjection projection;
};

} // namespace

mlir::Value resolveMemoryServiceBoundaryRoot(
    mlir::Value pointer, llvm::function_ref<bool(mlir::Value)> isBoundaryRoot,
    const PointerServiceBindings &bindings) {
  return PointerServiceRootResolver(isBoundaryRoot, bindings,
                                    PointerProjection::Object)
      .resolve(pointer);
}

mlir::Value resolveFixedMemoryServiceBase(
    mlir::Value pointer, llvm::function_ref<bool(mlir::Value)> isBoundaryRoot) {
  const PointerServiceBindings bindings;
  return PointerServiceRootResolver(isBoundaryRoot, bindings,
                                    PointerProjection::ExactBase)
      .resolve(pointer);
}

bool usesLoadedPointerService(mlir::Value pointer) {
  return static_cast<bool>(resolveMemoryServiceBoundaryRoot(
      pointer, [](mlir::Value value) {
        auto read = value.getDefiningOp<mlir::LLVM::LoadOp>();
        return read && llvm::isa<mlir::LLVM::LLVMPointerType>(read.getType());
      }));
}

PointerServiceBindingsOutcome projectPointerServiceBindings(
    llvm::ArrayRef<mlir::Operation *> selectedBody,
    llvm::ArrayRef<mlir::Value> boundaryValues,
    frontend::analysis::StoredMemoryProvenance &provenance) {
  PointerServiceBindings bindings;
  std::optional<frontend::analysis::StoredPointerRefusal> refusal;
  auto isBoundary = [&](mlir::Value value) {
    return llvm::is_contained(boundaryValues, value);
  };
  for (mlir::Operation *topLevel : selectedBody) {
    topLevel->walk([&](mlir::LLVM::LoadOp read) {
      if (refusal || !llvm::isa<mlir::LLVM::LLVMPointerType>(read.getType()))
        return;
      auto projected =
          provenance.projectPointerTarget(read.getResult(), boundaryValues);
      if (auto failed = std::get_if<frontend::analysis::StoredPointerRefusal>(
              &projected)) {
        refusal = *failed;
        return;
      }
      mlir::Value target =
          std::get<frontend::analysis::StoredPointerTarget>(projected).root;
      mlir::Value descriptor = resolveMemoryServiceBoundaryRoot(
          read.getAddr(), isBoundary, bindings);
      if (!descriptor) {
        refusal = frontend::analysis::StoredPointerRefusal::OriginNotInBoundary;
        return;
      }
      auto [entry, inserted] = bindings.try_emplace(descriptor, target);
      if (!inserted && entry->second != target)
        refusal =
            frontend::analysis::StoredPointerRefusal::DistinctPointerOrigins;
    });
    if (refusal)
      return *refusal;
  }
  return bindings;
}

ExactPointerPointAccessOutcome projectExactPointerPointAccess(
    mlir::Operation *operation, mlir::Operation *enclosingRoot,
    llvm::function_ref<bool(mlir::Value)> isPointCoordinate) {
  mlir::Value pointer;
  mlir::Type accessType;
  bool writes = false;
  if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(operation)) {
    if (load.getVolatile_() ||
        load.getOrdering() != mlir::LLVM::AtomicOrdering::not_atomic)
      return ExactPointerPointAccessRefusal::UnsupportedEffect;
    pointer = load.getAddr();
    accessType = load.getType();
  } else if (auto store = llvm::dyn_cast<mlir::LLVM::StoreOp>(operation)) {
    if (store.getVolatile_() ||
        store.getOrdering() != mlir::LLVM::AtomicOrdering::not_atomic)
      return ExactPointerPointAccessRefusal::UnsupportedEffect;
    pointer = store.getAddr();
    accessType = store.getValue().getType();
    writes = true;
  } else {
    return ExactPointerPointAccessRefusal::NotMemoryAccess;
  }
  if (!accessType.isIntOrFloat())
    return ExactPointerPointAccessRefusal::UnsupportedElementType;

  auto address = pointer.getDefiningOp<mlir::LLVM::GEPOp>();
  if (!address ||
      !mlir::LLVM::bitEnumContainsAny(
          address.getNoWrapFlags(), mlir::LLVM::GEPNoWrapFlags::inboundsFlag) ||
      address.getRawConstantIndices().size() != 1 ||
      address.getRawConstantIndices().front() !=
          mlir::LLVM::GEPOp::kDynamicIndex ||
      !llvm::hasSingleElement(address.getDynamicIndices()))
    return ExactPointerPointAccessRefusal::NonDirectInboundsAddress;

  // A direct GEP may start at a row base computed by an enclosing loop. That
  // invariant pointer owns this loop's point partition; resolving through it
  // would mix the enclosing coordinate into an otherwise exact local proof.
  // Cross-root alias analysis still traces the base to its allocation owner.
  mlir::Value root = address.getBase();
  mlir::Region *rootRegion = root.getParentRegion();
  if (enclosingRoot && enclosingRoot->getNumRegions() != 0 && rootRegion) {
    mlir::Region &enclosingRegion = enclosingRoot->getRegion(0);
    if (rootRegion == &enclosingRegion ||
        enclosingRegion.isAncestor(rootRegion))
      return ExactPointerPointAccessRefusal::NonLocalRoot;
  }
  auto resolved = frontend::analysis::resolveLinearPointerAddress(
      pointer, accessType,
      [&](mlir::Value candidate) { return candidate == root; });
  if (!resolved || resolved->addressBitWidth != 64 ||
      resolved->terms.size() != 1 ||
      !isPointCoordinate(resolved->terms.front().index) ||
      resolved->terms.front().byteStride <= 0 || resolved->byteBias != 0 ||
      resolved->elementBias != 0 ||
      resolved->elementAllocByteCount != resolved->accessByteCount ||
      static_cast<std::uint64_t>(resolved->terms.front().byteStride) !=
          resolved->elementAllocByteCount)
    return ExactPointerPointAccessRefusal::AddressRelationNotEstablished;

  return ExactPointerPointAccess{operation, root, address, writes,
                                 resolved->elementAllocByteCount};
}

ExactPointerPointAccessPairKind
classifyExactPointerPointAccessPair(const ExactPointerPointAccess &lhs,
                                    const ExactPointerPointAccess &rhs) {
  if (!lhs.writes && !rhs.writes)
    return ExactPointerPointAccessPairKind::NoDependence;
  if (lhs.root == rhs.root)
    return lhs.elementBytes == rhs.elementBytes
               ? ExactPointerPointAccessPairKind::SameRootIterationLocal
               : ExactPointerPointAccessPairKind::ByteRelationNotEstablished;
  return frontend::analysis::haveProvenDistinctMemoryRoots(lhs.root, rhs.root)
             ? ExactPointerPointAccessPairKind::NoDependence
             : ExactPointerPointAccessPairKind::AliasNotEstablished;
}

} // namespace loom::lowering
