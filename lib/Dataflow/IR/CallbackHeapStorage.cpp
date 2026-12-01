#include "CallbackHeapStorage.h"

#include "InvocationValueForwarding.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/TypeBasedAliasAnalysis.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/TargetParser/Triple.h"

namespace dataflow::detail {
namespace {

constexpr unsigned maxOffsetsPerObject = 12;

bool isPointer(mlir::Type type) {
  auto pointer = llvm::dyn_cast<mlir::LLVM::LLVMPointerType>(type);
  return pointer && pointer.getAddressSpace() == 0;
}

template <typename Access> bool isOrdinary(Access access) {
  return !access.getVolatile_() &&
         access.getOrdering() == mlir::LLVM::AtomicOrdering::not_atomic;
}

std::optional<int64_t> constantInt(mlir::Value value) {
  llvm::APInt integer;
  if (!mlir::matchPattern(value, mlir::m_ConstantInt(&integer)) ||
      !integer.isSignedIntN(64))
    return std::nullopt;
  return integer.getSExtValue();
}

std::optional<int64_t> constantByteOffset(mlir::LLVM::GEPOp gep,
                                          const mlir::DataLayout &layout) {
  if (gep.getRawConstantIndices().size() != 1)
    return std::nullopt;
  int64_t raw = gep.getRawConstantIndices().front();
  auto index = raw == mlir::LLVM::GEPOp::kDynamicIndex
                   ? constantInt(gep.getDynamicIndices().front())
                   : std::optional<int64_t>(raw);
  auto size = layout.getTypeSize(gep.getElemType());
  if (!index || size.isScalable() || size.getFixedValue() > INT64_MAX)
    return std::nullopt;
  const uint64_t alignment = layout.getTypeABIAlignment(gep.getElemType());
  const uint64_t stride = llvm::alignTo(size.getFixedValue(), alignment);
  int64_t offset;
  if (stride > INT64_MAX ||
      llvm::MulOverflow(*index, static_cast<int64_t>(stride), offset))
    return std::nullopt;
  return offset;
}

// A branch or selection condition chooses control flow. It forwards none of
// its bits into a value.
bool isCondition(mlir::OpOperand &use) {
  return use.getOperandNumber() == 0 &&
         llvm::isa<mlir::cf::CondBranchOp, mlir::LLVM::CondBrOp,
                   mlir::scf::IfOp, mlir::scf::ConditionOp,
                   mlir::arith::SelectOp, mlir::LLVM::SelectOp>(
             use.getOwner());
}

bool isTransfer(mlir::Operation *op) {
  if (auto copy = llvm::dyn_cast<mlir::LLVM::MemcpyOp>(op))
    return !copy.getIsVolatile();
  if (auto move = llvm::dyn_cast<mlir::LLVM::MemmoveOp>(op))
    return !move.getIsVolatile();
  return false;
}

mlir::LLVM::LoadOp byteCopySource(mlir::LLVM::StoreOp store) {
  auto load = store.getValue().getDefiningOp<mlir::LLVM::LoadOp>();
  if (!load || !load.getType().isInteger(8) || !isOrdinary(load) ||
      !isOrdinary(store))
    return {};
  auto from = load.getAddr().getDefiningOp<mlir::LLVM::GEPOp>();
  auto to = store.getAddr().getDefiningOp<mlir::LLVM::GEPOp>();
  if (!from || !to || !from.getElemType().isInteger(8) ||
      from.getElemType() != to.getElemType() ||
      from.getRawConstantIndices().size() != 1 ||
      from.getRawConstantIndices() != to.getRawConstantIndices() ||
      !llvm::equal(from.getDynamicIndices(), to.getDynamicIndices()))
    return {};
  return load;
}

bool rangesOverlap(std::optional<int64_t> first, uint64_t firstSize,
                   std::optional<int64_t> second, uint64_t secondSize) {
  if (!first || !second)
    return true;
  if (*first <= *second)
    return static_cast<uint64_t>(*second) - static_cast<uint64_t>(*first) <
           firstSize;
  return static_cast<uint64_t>(*first) - static_cast<uint64_t>(*second) <
         secondSize;
}

bool canPropagatePointer(mlir::LLVM::LoadOp load, mlir::LLVM::StoreOp store,
                         std::optional<int64_t> readOffset,
                         std::optional<int64_t> writeOffset,
                         uint64_t pointerBytes) {
  return isOrdinary(load) && isOrdinary(store) && isPointer(load.getType()) &&
         isPointer(store.getValue().getType()) &&
         ((readOffset && readOffset == writeOffset) ||
          (load.getAlignment().value_or(0) >= pointerBytes &&
           store.getAlignment().value_or(0) >= pointerBytes));
}

} // namespace

// Use LLVM's TBAA query on the LLVM dialect's struct-path metadata. A widened
// byte offset alone cannot distinguish overlapping abstract descriptor slots.
class CallbackHeapStorage::AliasTags {
  llvm::LLVMContext context;
  llvm::MDBuilder metadata{context};
  llvm::TargetLibraryInfoImpl libraryInfoImpl{llvm::Triple()};
  llvm::TargetLibraryInfo libraryInfo{libraryInfoImpl};
  llvm::AAResults aliases{libraryInfo};
  llvm::TypeBasedAAResult tbaa{/*UsingTypeSanitizer=*/false};
  llvm::SimpleAAQueryInfo query{aliases};
  llvm::DenseMap<mlir::Attribute, llvm::MDNode *> nodes;
  llvm::DenseMap<std::pair<mlir::Attribute, mlir::Attribute>, bool> disjoint;

  llvm::MDNode *translate(mlir::Attribute attr) {
    if (auto found = nodes.find(attr); found != nodes.end())
      return found->second;
    llvm::MDNode *node = nullptr;
    if (auto root = llvm::dyn_cast<mlir::LLVM::TBAARootAttr>(attr)) {
      if (auto name = root.getId())
        node = metadata.createTBAARoot(name.getValue());
    } else if (auto type =
                   llvm::dyn_cast<mlir::LLVM::TBAATypeDescriptorAttr>(attr)) {
      llvm::SmallVector<std::pair<llvm::MDNode *, uint64_t>> fields;
      for (auto member : type.getMembers()) {
        auto *field = translate(member.getTypeDesc());
        if (!field)
          return nullptr;
        fields.push_back({field, member.getOffset()});
      }
      node = metadata.createTBAAStructTypeNode(type.getId(), fields);
    } else if (auto tag = llvm::dyn_cast<mlir::LLVM::TBAATagAttr>(attr)) {
      auto *base = translate(tag.getBaseType());
      auto *access = translate(tag.getAccessType());
      if (base && access)
        node = metadata.createTBAAStructTagNode(base, access, tag.getOffset(),
                                                tag.getConstant());
    }
    nodes.try_emplace(attr, node);
    return node;
  }

public:
  bool areDisjoint(mlir::ArrayAttr read, mlir::ArrayAttr write) {
    if (!read || !write || read.size() != 1 || write.size() != 1 ||
        read == write)
      return false;
    auto [cached, inserted] = disjoint.try_emplace({read[0], write[0]}, false);
    if (inserted) {
      auto *a = translate(read[0]);
      auto *b = translate(write[0]);
      if (a && b) {
        llvm::MemoryLocation first(
            nullptr, llvm::LocationSize::beforeOrAfterPointer(),
            llvm::AAMDNodes(a, nullptr, nullptr, nullptr, nullptr));
        llvm::MemoryLocation second(
            nullptr, llvm::LocationSize::beforeOrAfterPointer(),
            llvm::AAMDNodes(b, nullptr, nullptr, nullptr, nullptr));
        cached->second = tbaa.alias(first, second, query, nullptr) ==
                         llvm::AliasResult::NoAlias;
      }
    }
    return cached->second;
  }
};

CallbackHeapStorage::Origins CallbackHeapStorage::get(mlir::Value value) const {
  auto found = origins.find(value);
  return found == origins.end() ? Origins{} : found->second;
}

bool CallbackHeapStorage::mergeOrigins(Origins &current,
                                       const Origins &incoming) {
  bool changed = incoming.unknown && !current.unknown;
  current.unknown |= incoming.unknown;
  for (const Location &location : incoming.locations) {
    unsigned exactOffsets = 0;
    bool represented = false;
    for (const Location &existing : current.locations) {
      if (existing.object != location.object)
        continue;
      represented |= !existing.offset || existing.offset == location.offset;
      ++exactOffsets;
    }
    if (represented)
      continue;
    if (!location.offset || exactOffsets == maxOffsetsPerObject) {
      llvm::erase_if(current.locations, [&](const Location &existing) {
        return existing.object == location.object;
      });
      current.locations.push_back({location.object, std::nullopt});
    } else {
      current.locations.push_back(location);
    }
    changed = true;
  }
  return changed;
}

bool CallbackHeapStorage::merge(mlir::Value result, const Origins &incoming) {
  if (!isPointer(result.getType()) || !mergeOrigins(origins[result], incoming))
    return false;
  if (pending)
    for (mlir::Operation *user : result.getUsers())
      if (auto found = operationOrder.find(user); found != operationOrder.end())
        pending->insert(found->second);
  return true;
}

CallbackHeapStorage::Origins
CallbackHeapStorage::read(mlir::LLVM::LoadOp load,
                          const Origins &address) const {
  Origins result;
  result.unknown = !isOrdinary(load) || address.unknown;
  const auto pointerBytes = layout.getTypeSize(load.getType()).getFixedValue();
  for (const Location &location : address.locations) {
    result.unknown |= copiedObjects.contains(location.object);
    auto found = writes.find(location.object);
    if (found == writes.end())
      continue;
    for (auto [offset, store] : found->second) {
      auto size = layout.getTypeSize(store.getValue().getType());
      if (!size.isScalable() && !rangesOverlap(location.offset, pointerBytes,
                                               offset, size.getFixedValue()))
        continue;
      if (aliasTags->areDisjoint(load.getTbaaAttr(), store.getTbaaAttr()))
        continue;
      if (!size.isScalable() && size.getFixedValue() == pointerBytes &&
          canPropagatePointer(load, store, location.offset, offset,
                              pointerBytes)) {
        mergeOrigins(result, get(store.getValue()));
      } else if (!byteCopySource(store) && constantInt(store.getValue()) != 0) {
        result.unknown = true;
      }
    }
  }
  return result;
}

CallbackHeapStorage::Origins CallbackHeapStorage::shift(mlir::LLVM::GEPOp gep,
                                                        Origins base) const {
  auto relative = constantByteOffset(gep, layout);
  for (auto &location : base.locations) {
    int64_t offset;
    if (location.offset && relative &&
        !llvm::AddOverflow(*location.offset, *relative, offset))
      location.offset = offset;
    else
      location.offset.reset();
  }
  return base;
}

std::optional<CallbackHeapStorage::Origins>
CallbackHeapStorage::evaluateAccessor(mlir::Value value,
                                      mlir::CallOpInterface call,
                                      mlir::LLVM::LLVMFuncOp callee,
                                      unsigned depth) const {
  if (depth == 8)
    return std::nullopt;
  if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value)) {
    if (argument.getOwner() == &callee.getBody().front() &&
        argument.getArgNumber() < call.getArgOperands().size())
      return get(call.getArgOperands()[argument.getArgNumber()]);
    return std::nullopt;
  }
  if (auto gep = value.getDefiningOp<mlir::LLVM::GEPOp>()) {
    if (auto base = evaluateAccessor(gep.getBase(), call, callee, depth + 1))
      return shift(gep, std::move(*base));
    return std::nullopt;
  }
  if (auto load = value.getDefiningOp<mlir::LLVM::LoadOp>()) {
    if (isPointer(load.getType()))
      if (auto address =
              evaluateAccessor(load.getAddr(), call, callee, depth + 1))
        return read(load, *address);
  }
  return std::nullopt;
}

bool CallbackHeapStorage::copiesWithinHeap(mlir::LLVM::StoreOp store) const {
  auto load = byteCopySource(store);
  if (!load)
    return false;
  auto from = get(load.getAddr().getDefiningOp<mlir::LLVM::GEPOp>().getBase());
  auto to = get(store.getAddr().getDefiningOp<mlir::LLVM::GEPOp>().getBase());
  return !from.unknown && !to.unknown && from.locations.size() == 1 &&
         from.locations == to.locations && from.locations.front().offset == 0 &&
         heapObjects.contains(from.locations.front().object);
}

bool CallbackHeapStorage::tracksStoredPointerLoads(
    mlir::LLVM::StoreOp store, const Location &destination,
    llvm::SmallVectorImpl<mlir::Value> &bases) const {
  const auto pointerBytes =
      layout.getTypeSize(store.getValue().getType()).getFixedValue();
  auto found = aliases.find(destination.object);
  if (found == aliases.end())
    return false;
  for (auto alias : found->second)
    for (auto *user : alias.getUsers()) {
      auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(user);
      if (!load || load.getAddr() != alias ||
          aliasTags->areDisjoint(load.getTbaaAttr(), store.getTbaaAttr()))
        continue;
      const auto size = layout.getTypeSize(load.getType());
      for (const auto &location : get(alias).locations) {
        if (location.object != destination.object ||
            (!size.isScalable() &&
             !rangesOverlap(location.offset, size.getFixedValue(),
                            destination.offset, pointerBytes)))
          continue;
        // A byte-for-byte relocation inside the same tracked allocation site
        // preserves the abstract location of the stored pointer. The loads
        // that can observe its new copy are already checked in this object.
        if (isOrdinary(load) && load.getType().isInteger(8) &&
            llvm::all_of(load.getResult().getUses(), [&](auto &use) {
              auto copy = llvm::dyn_cast<mlir::LLVM::StoreOp>(use.getOwner());
              return copy && use.getOperandNumber() == 0 &&
                     copiesWithinHeap(copy);
            }))
          continue;
        if (readsAddressOnly(load, bases))
          continue;
        if (size.isScalable() || size.getFixedValue() != pointerBytes ||
            !canPropagatePointer(load, store, location.offset,
                                 destination.offset, pointerBytes))
          return false;
      }
    }
  return true;
}

bool CallbackHeapStorage::propagate(mlir::Operation *operation) {
  if (auto gep = llvm::dyn_cast<mlir::LLVM::GEPOp>(operation))
    return merge(gep.getResult(), shift(gep, get(gep.getBase())));
  if (auto select = llvm::dyn_cast<mlir::LLVM::SelectOp>(operation)) {
    bool changed = merge(select.getResult(), get(select.getTrueValue()));
    return merge(select.getResult(), get(select.getFalseValue())) || changed;
  }
  if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(operation))
    return isPointer(load.getType()) &&
           merge(load.getResult(), read(load, get(load.getAddr())));
  if (llvm::isa<mlir::LLVM::BitcastOp>(operation) &&
      isPointer(operation->getOperand(0).getType()))
    return merge(operation->getResult(0), get(operation->getOperand(0)));
  bool changed = false;
  for (auto &operand : operation->getOpOperands())
    if (isPointer(operand.get().getType()))
      followBranchOperand(operand, [&](mlir::Value destination) {
        changed |= merge(destination, get(operand.get()));
      });
  if (auto ret = llvm::dyn_cast<mlir::LLVM::ReturnOp>(operation)) {
    auto owner = ret->getParentOfType<mlir::LLVM::LLVMFuncOp>();
    if (ret.getNumOperands() == 1)
      for (auto result : callResults.lookup(owner))
        if (!projectedAccessors.contains(result.getDefiningOp()))
          changed |= merge(result, get(ret.getOperand(0)));
    return changed;
  }
  if (auto call = llvm::dyn_cast<mlir::CallOpInterface>(operation)) {
    auto callee = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(
        call.resolveCallableInTable(&symbols));
    if (callee && !callee.isExternal()) {
      for (auto [argument, operand] :
           llvm::zip(callee.getArguments(), call.getArgOperands()))
        changed |= merge(argument, get(operand));
      if (projectedAccessors.contains(operation)) {
        auto ret = llvm::cast<mlir::LLVM::ReturnOp>(
            callee.getBody().front().getTerminator());
        auto points = evaluateAccessor(ret.getOperand(0), call, callee);
        changed |= merge(operation->getResult(0), *points);
      }
      return changed;
    }
  }
  for (auto result : operation->getResults()) {
    if (heapObjects.contains(result) ||
        llvm::isa<mlir::LLVM::AllocaOp, mlir::LLVM::ZeroOp,
                  mlir::RegionBranchOpInterface>(operation))
      continue;
    changed |= merge(result, {{}, true});
  }
  return changed;
}

CallbackHeapStorage::CallbackHeapStorage(
    mlir::ModuleOp module, mlir::LLVM::LLVMFuncOp entry,
    const llvm::SmallPtrSetImpl<mlir::Operation *> &reachable,
    const llvm::SmallPtrSetImpl<mlir::Operation *> &callbackEntries,
    const loom::LLVMCallBoundary &boundary,
    mlir::SymbolTableCollection &symbols)
    : aliasTags(std::make_unique<AliasTags>()), boundary(boundary),
      symbols(symbols), layout(module) {
  returnsToUnknown.insert(entry);
  returnsToUnknown.insert(callbackEntries.begin(), callbackEntries.end());
  llvm::SmallVector<mlir::Operation *> operations;
  for (auto function : module.getOps<mlir::LLVM::LLVMFuncOp>()) {
    if (!reachable.contains(function))
      continue;
    if (returnsToUnknown.contains(function))
      for (auto argument : function.getArguments())
        merge(argument, {{}, true});
    function.walk([&](mlir::Operation *op) {
      operationOrder.try_emplace(op, operations.size());
      operations.push_back(op);
      if (auto store = llvm::dyn_cast<mlir::LLVM::StoreOp>(op))
        stores.push_back(store);
      if (isTransfer(op))
        transfers.push_back(op);
      if (auto alloca = llvm::dyn_cast<mlir::LLVM::AllocaOp>(op))
        merge(alloca.getResult(), {{{alloca.getResult(), 0}}, false});
      if (auto call = llvm::dyn_cast<mlir::CallOpInterface>(op))
        if (auto callee = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(
                call.resolveCallableInTable(&symbols))) {
          if (!callee.isExternal()) {
            llvm::append_range(callResults[callee], op->getResults());
            if (op->getNumResults() == 1 &&
                isPointer(op->getResult(0).getType()) &&
                llvm::hasSingleElement(callee.getBody()))
              if (auto ret = llvm::dyn_cast<mlir::LLVM::ReturnOp>(
                      callee.getBody().front().getTerminator());
                  ret && ret.getNumOperands() == 1 &&
                  evaluateAccessor(ret.getOperand(0), call, callee))
                projectedAccessors.insert(op);
          } else if (boundary.isAllocator(callee) && op->getNumResults() == 1) {
            auto result = op->getResult(0);
            heapObjects.insert(result);
            merge(result, {{{result, 0}}, false});
          }
        }
    });
  }
  std::set<unsigned> worklist;
  for (unsigned ordinal = 0; ordinal != operations.size(); ++ordinal)
    worklist.insert(ordinal);
  pending = &worklist;
  bool memoryChanged = true;
  // Store addresses, stored pointer values, and transfer destinations are
  // dependencies of pointer loads and call-site accessor projections.
  // Rebuild that index after draining scalar SSA dependencies.
  while (memoryChanged) {
    memoryChanged = false;
    writes.clear();
    for (auto store : stores)
      for (auto location : get(store.getAddr()).locations)
        writes[location.object].push_back({location.offset, store});
    copiedObjects.clear();
    for (auto *transfer : transfers)
      for (auto location : get(transfer->getOperand(0)).locations)
        copiedObjects.insert(location.object);
    for (auto [ordinal, op] : llvm::enumerate(operations)) {
      auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(op);
      if ((load && isPointer(load.getType())) ||
          projectedAccessors.contains(op))
        worklist.insert(ordinal);
    }
    while (!worklist.empty()) {
      auto first = worklist.begin();
      auto *op = operations[*first];
      worklist.erase(first);
      // Memory operations already queued at the start may also have been
      // affected by an earlier value update during this same drain.
      memoryChanged |= llvm::isa<mlir::LLVM::StoreOp>(op) || isTransfer(op);
      propagate(op);
    }
  }
  pending = nullptr;
  operationOrder.clear();

  auto record = [&](mlir::Value value) {
    llvm::SmallPtrSet<mlir::Value, 4> seen;
    for (const Location &location : get(value).locations)
      if (seen.insert(location.object).second)
        aliases[location.object].push_back(value);
  };
  for (auto *op : operations) {
    for (auto result : op->getResults())
      record(result);
    for (auto &region : op->getRegions())
      for (auto &block : region)
        for (auto argument : block.getArguments())
          record(argument);
  }
}

CallbackHeapStorage::~CallbackHeapStorage() = default;

bool CallbackHeapStorage::isDistanceOnly(
    mlir::Value distance, llvm::SmallVectorImpl<mlir::Value> &bases,
    bool address) const {
  // Bases are reported only for an accepted distance.
  llvm::SmallVector<mlir::Value> indexed;
  llvm::SmallPtrSet<mlir::Value, 16> seen;
  llvm::SmallPtrSet<mlir::Value, 4> addresses;
  if (address)
    addresses.insert(distance);
  llvm::SmallVector<mlir::Value> pending{distance};
  while (!pending.empty()) {
    auto value = pending.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (auto &use : value.getUses()) {
      auto *op = use.getOwner();
      if (llvm::isa<mlir::LLVM::ICmpOp, mlir::arith::CmpIOp>(op) ||
          isCondition(use))
        continue;
      if (addresses.contains(value)) {
        // Address bits keep their restricted uses through width changes and
        // selection between values. A result first reached as a distance is
        // checked again under the address restriction.
        if (llvm::isa<mlir::arith::TruncIOp, mlir::arith::ExtUIOp,
                      mlir::arith::ExtSIOp, mlir::arith::SelectOp,
                      mlir::LLVM::TruncOp, mlir::LLVM::ZExtOp,
                      mlir::LLVM::SExtOp, mlir::LLVM::SelectOp>(op)) {
          if (addresses.insert(op->getResult(0)).second)
            seen.erase(op->getResult(0));
          pending.push_back(op->getResult(0));
          continue;
        }
        if (!llvm::isa<mlir::LLVM::SubOp, mlir::arith::SubIOp>(op))
          return false;
        auto opposite = op->getOperand(1 - use.getOperandNumber());
        if (!opposite.getDefiningOp<mlir::LLVM::PtrToAddrOp>() &&
            !opposite.getDefiningOp<mlir::LLVM::PtrToIntOp>())
          return false;
      }
      // An index can rebuild any address from its base. The result stays
      // inside the proof only when the base addresses objects that the same
      // proof closes, which closeObjects checks once its closure is complete.
      if (auto gep = llvm::dyn_cast<mlir::LLVM::GEPOp>(op)) {
        const Origins base = get(gep.getBase());
        if (!isPointer(gep.getType()) || base.unknown ||
            base.locations.empty())
          return false;
        indexed.push_back(gep.getBase());
        continue;
      }
      if (llvm::isa<
              mlir::LLVM::SubOp, mlir::arith::SubIOp, mlir::arith::AddIOp,
              mlir::arith::ShLIOp, mlir::arith::ShRSIOp, mlir::arith::ShRUIOp,
              mlir::arith::MaxUIOp, mlir::arith::MinUIOp, mlir::arith::SelectOp,
              mlir::arith::TruncIOp, mlir::arith::ExtUIOp, mlir::arith::ExtSIOp,
              mlir::LLVM::TruncOp, mlir::LLVM::ZExtOp, mlir::LLVM::SExtOp,
              mlir::LLVM::SelectOp>(op)) {
        pending.push_back(op->getResult(0));
        continue;
      }
      if (auto loop = llvm::dyn_cast<mlir::scf::ForOp>(op);
          loop && use.getOperandNumber() == 1)
        continue;
      if (followBranchOperand(
              use, [&](mlir::Value target) { pending.push_back(target); }))
        continue;
      if (isTransfer(op) && use.getOperandNumber() == 2)
        continue;
      if (llvm::isa<mlir::LLVM::ReturnOp>(op)) {
        auto owner = op->getParentOfType<mlir::LLVM::LLVMFuncOp>();
        if (!owner || returnsToUnknown.contains(owner) ||
            (owner.getLinkage() != mlir::LLVM::Linkage::Internal &&
             owner.getLinkage() != mlir::LLVM::Linkage::Private))
          return false;
        auto uses =
            mlir::SymbolTable::getSymbolUses(owner, owner->getParentOp());
        if (!uses || !llvm::all_of(*uses, [&](const auto &use) {
              auto call = llvm::dyn_cast<mlir::CallOpInterface>(use.getUser());
              return call && call.resolveCallableInTable(&symbols) == owner;
            }))
          return false;
        llvm::append_range(pending, callResults.lookup(owner));
        continue;
      }
      if (auto call = llvm::dyn_cast<mlir::CallOpInterface>(op)) {
        auto callee = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(
            call.resolveCallableInTable(&symbols));
        const auto arguments = call.getArgOperands();
        if (!arguments.empty() &&
            use.getOperandNumber() >= arguments.getBeginOperandIndex() &&
            (boundary.isAllocator(callee) ||
             (boundary.isDeallocator(callee) &&
              use.getOperandNumber() != arguments.getBeginOperandIndex())))
          continue;
      }
      return false;
    }
  }
  llvm::append_range(bases, indexed);
  return true;
}

// An integer read of a pointer slot observes only address bits. They cannot
// reach the pointee unless they are reconstituted into a pointer.
bool CallbackHeapStorage::readsAddressOnly(
    mlir::LLVM::LoadOp load, llvm::SmallVectorImpl<mlir::Value> &bases) const {
  return isOrdinary(load) && llvm::isa<mlir::IntegerType>(load.getType()) &&
         isDistanceOnly(load.getResult(), bases, /*address=*/true);
}

bool CallbackHeapStorage::isClosedAddressUse(
    mlir::OpOperand &use, bool containsCallback,
    llvm::SmallVectorImpl<mlir::Value> &bases,
    llvm::SmallVectorImpl<mlir::Value> &objects) const {
  auto *op = use.getOwner();
  const unsigned ordinal = use.getOperandNumber();
  if (llvm::isa<mlir::LLVM::ICmpOp, mlir::LLVM::LifetimeStartOp,
                mlir::LLVM::LifetimeEndOp>(op))
    return true;
  if (auto address = llvm::dyn_cast<mlir::LLVM::PtrToAddrOp>(op))
    return isDistanceOnly(address.getResult(), bases, /*address=*/true);
  if (auto integer = llvm::dyn_cast<mlir::LLVM::PtrToIntOp>(op))
    return llvm::all_of(integer.getResult().getUsers(), [&](mlir::Operation
                                                                *user) {
      // A vector's exposed end pointer is used only to compute a distance
      // from an address-only projection of the corresponding start pointer.
      if (!llvm::isa<mlir::LLVM::SubOp, mlir::arith::SubIOp>(user) ||
          user->getOperand(0) != integer.getResult())
        return false;
      auto rhs = user->getOperand(1).getDefiningOp<mlir::LLVM::PtrToAddrOp>();
      if (!rhs)
        return false;
      const auto left = get(use.get()).locations;
      const auto right = get(rhs.getArg()).locations;
      return !left.empty() && llvm::all_of(left, [&](const Location &location) {
        return heapObjects.contains(location.object) &&
               llvm::any_of(right, [&](const Location &other) {
                 return other.object == location.object;
               });
      }) && isDistanceOnly(user->getResult(0), bases);
    });
  // A vector of pointers would carry the address without tracked origins.
  if (auto gep = llvm::dyn_cast<mlir::LLVM::GEPOp>(op))
    return gep.getBase() == use.get() && isPointer(gep.getType());
  if (llvm::isa<mlir::LLVM::BitcastOp, mlir::LLVM::SelectOp>(op))
    return true;
  if (followBranchOperand(use, [](mlir::Value) {}))
    return true;
  if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(op))
    return isOrdinary(load) && load.getAddr() == use.get();
  if (auto store = llvm::dyn_cast<mlir::LLVM::StoreOp>(op)) {
    if (!isOrdinary(store))
      return false;
    if (ordinal == 1)
      return !byteCopySource(store) || copiesWithinHeap(store);
    auto destination = get(store.getAddr());
    if (destination.unknown || destination.locations.empty())
      return false;
    for (const Location &location : destination.locations) {
      if (!tracksStoredPointerLoads(store, location, bases))
        return false;
      objects.push_back(location.object);
    }
    return true;
  }
  if (auto set = llvm::dyn_cast<mlir::LLVM::MemsetOp>(op))
    return ordinal == 0 && !set.getIsVolatile() &&
           constantInt(set.getVal()) == 0;
  if (isTransfer(op))
    return ordinal == 0 || (ordinal == 1 && containsCallback);
  if (llvm::isa<mlir::LLVM::ReturnOp>(op))
    return !returnsToUnknown.contains(
        op->getParentOfType<mlir::LLVM::LLVMFuncOp>());
  auto call = llvm::dyn_cast<mlir::CallOpInterface>(op);
  if (!call)
    return false;
  auto callee = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(
      call.resolveCallableInTable(&symbols));
  auto arguments = call.getArgOperands();
  if (!callee || arguments.empty() ||
      ordinal < arguments.getBeginOperandIndex())
    return false;
  const unsigned argument = ordinal - arguments.getBeginOperandIndex();
  return argument < callee.getNumArguments() &&
         (!callee.isExternal() ||
          (argument == 0 && boundary.isDeallocator(callee)));
}

bool CallbackHeapStorage::followContent(
    mlir::Value object, llvm::SmallVectorImpl<mlir::Value> &objects,
    llvm::SmallVectorImpl<mlir::Value> &values) const {
  auto found = aliases.find(object);
  if (found == aliases.end())
    return false;
  for (mlir::Value alias : found->second) {
    for (auto &use : alias.getUses()) {
      auto *operation = use.getOwner();
      if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(operation)) {
        if (!isOrdinary(load))
          return false;
        values.push_back(load.getResult());
      } else if (isTransfer(operation) && use.getOperandNumber() == 1) {
        auto destination = get(operation->getOperand(0));
        if (destination.unknown || destination.locations.empty())
          return false;
        for (const Location &location : destination.locations) {
          if (!heapObjects.contains(location.object))
            return false;
          objects.push_back(location.object);
        }
      }
    }
  }
  return true;
}

bool CallbackHeapStorage::followStoredCallback(
    mlir::Value address, llvm::SmallVectorImpl<mlir::Value> &values) const {
  auto storage = get(address);
  if (storage.unknown || storage.locations.empty())
    return false;
  llvm::SetVector<mlir::Value> content;
  for (const Location &location : storage.locations) {
    if (!heapObjects.contains(location.object))
      return false;
    content.insert(location.object);
  }
  for (unsigned i = 0; i != content.size(); ++i) {
    llvm::SmallVector<mlir::Value> destinations;
    if (!followContent(content[i], destinations, values))
      return false;
    content.insert(destinations.begin(), destinations.end());
  }
  return closeObjects(content.getArrayRef(), /*followTransfers=*/true);
}

bool CallbackHeapStorage::closeObjects(
    llvm::ArrayRef<mlir::Value> contents, bool followTransfers,
    llvm::ArrayRef<mlir::Value> indexedBases) const {
  llvm::SmallVector<mlir::Value> bases(indexedBases);
  llvm::SetVector<mlir::Value> closed;
  closed.insert(contents.begin(), contents.end());
  for (unsigned i = 0; i != closed.size(); ++i) {
    auto found = aliases.find(closed[i]);
    if (found == aliases.end())
      return false;
    for (auto alias : found->second)
      for (auto &use : alias.getUses()) {
        llvm::SmallVector<mlir::Value> destinations;
        if (!isClosedAddressUse(
                use, followTransfers && llvm::is_contained(contents, closed[i]),
                bases, destinations))
          return false;
        closed.insert(destinations.begin(), destinations.end());
      }
  }
  // A distance may index only from storage closed by this proof, so the
  // indexed pointer is an alias whose uses were checked above.
  return llvm::all_of(bases, [&](mlir::Value base) {
    return llvm::all_of(get(base).locations, [&](const Location &location) {
      return closed.contains(location.object);
    });
  });
}

bool CallbackHeapStorage::followStoredAddress(
    mlir::LLVM::StoreOp store,
    llvm::SmallVectorImpl<mlir::Value> &addresses) const {
  if (!isOrdinary(store) || !isPointer(store.getValue().getType()))
    return false;
  auto destination = get(store.getAddr());
  if (destination.unknown || destination.locations.empty())
    return false;
  const auto pointerBytes =
      layout.getTypeSize(store.getValue().getType()).getFixedValue();
  llvm::SmallVector<mlir::Value> objects;
  llvm::SmallVector<mlir::Value> bases;
  for (const Location &location : destination.locations) {
    if (!location.offset ||
        !location.object.getDefiningOp<mlir::LLVM::AllocaOp>())
      return false;
    objects.push_back(location.object);
    for (auto alias : aliases.lookup(location.object))
      for (auto *user : alias.getUsers()) {
        auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(user);
        if (!load || load.getAddr() != alias)
          continue;
        auto size = layout.getTypeSize(load.getType());
        if (aliasTags->areDisjoint(load.getTbaaAttr(), store.getTbaaAttr()))
          continue;
        for (const Location &read : get(alias).locations) {
          if (read.object != location.object ||
              (!size.isScalable() &&
               !rangesOverlap(read.offset, size.getFixedValue(),
                              location.offset, pointerBytes)))
            continue;
          if (readsAddressOnly(load, bases))
            continue;
          if (!isOrdinary(load) || !isPointer(load.getType()) ||
              read.offset != location.offset)
            return false;
          addresses.push_back(load.getResult());
        }
      }
  }
  return closeObjects(objects, /*followTransfers=*/false, bases);
}

} // namespace dataflow::detail
