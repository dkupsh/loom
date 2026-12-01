#include "StructuredHostSpecialMath.h"
#include "../Raising/ExactStandardSpelling.h"
#include "StructuredAddressIndexNarrowing.h"

#include "Common/LLVMCallBoundary.h"
#include "Common/SpecialMathAccuracy.h"
#include "Dataflow/IR/DataflowOps.h"
#include "Frontend/Analysis/CountedLoopProjection.h"
#include "Frontend/Analysis/MemoryAddressProjection.h"
#include "Frontend/Analysis/MemoryProvenance.h"
#include "Frontend/Compilation/FabricCapabilityIndex.h"
#include "Frontend/IR/HostSpecialMathStaging.h"
#include "Frontend/IR/LoomDialect.h"
#include "Frontend/IR/LoomOps.h"
#include "Runtime/GuestStackABI.h"
#include "Runtime/StrictHostSpecialMath.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/MathExtras.h"

namespace loom::frontend::detail {
namespace {

llvm::Error refuse(const llvm::Twine &reason,
                   mlir::Operation *actor = nullptr) {
  std::string message = reason.str();
  if (actor)
    message = ("exact Fabric admits no operation resource for actor " +
               actor->getName().getStringRef() + ": " + message)
                  .str();
  return llvm::make_error<SpatialOwnershipCandidateRejection>(
      SpatialOwnershipCandidateRejectionKind::ExactFabricInadmissible,
      std::move(message));
}

// Align every object to the largest staging element alignment so padding
// between binary32 and binary64 objects also fits inside the budget.
bool addStagingBytes(std::uint64_t &used, std::uint64_t bytes) {
  constexpr std::uint64_t alignment = sizeof(std::uint64_t);
  auto rounded = llvm::checkedAddUnsigned(bytes, alignment - 1);
  auto total = rounded ? llvm::checkedAddUnsigned(
                             used, *rounded - *rounded % alignment)
                       : std::nullopt;
  if (!total || *total > runtime::hostPrepassStagingBytes)
    return false;
  used = *total;
  return true;
}

llvm::Error exceedsStagingCapacity(mlir::Operation *actor = nullptr) {
  return refuse(
      llvm::Twine(
          "special-math staging exceeds the HostCore module capacity of ") +
          llvm::Twine(runtime::hostPrepassStagingBytes) + " bytes",
      actor);
}

// The module total bounds live staging storage only when each staging frame
// can appear once on a call stack. Prove the same property for its callers.
bool hasClosedAcyclicCallers(mlir::ModuleOp module,
                             llvm::ArrayRef<mlir::LLVM::LLVMFuncOp> hosts,
                             llvm::StringRef entrySymbol,
                             InvocationRuntime runtime) {
  if (hasModuleAssembly(module))
    return false;
  const LLVMCallBoundary boundary(module, runtime);
  const mlir::CallGraph graph(module);
  using Node = mlir::CallGraphNode;
  llvm::DenseMap<Node *, llvm::SmallVector<Node *, 2>> callers;
  for (Node *node : graph)
    for (const auto &edge : *node)
      if (edge.isCall() && !edge.getTarget()->isExternal())
        callers[edge.getTarget()].push_back(node);

  llvm::SmallSetVector<Node *, 8> ancestors;
  for (auto host : hosts) {
    auto *node = graph.lookupNode(&host.getBody());
    if (!node)
      return false;
    ancestors.insert(node);
  }
  for (unsigned index = 0; index < ancestors.size(); ++index) {
    Node *node = ancestors[index];
    auto function = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(
        node->getCallableRegion()->getParentOp());
    if (!function)
      return false;
    // Only the bound source invocation entry may be externally visible.
    using Linkage = mlir::LLVM::linkage::Linkage;
    if (function.getLinkage() != Linkage::Internal &&
        function.getLinkage() != Linkage::Private &&
        function.getSymName() != entrySymbol)
      return false;
    auto uses = mlir::SymbolTable::getSymbolUses(function, module);
    if (!uses || !llvm::all_of(*uses, [&](const auto &use) {
          auto call = llvm::dyn_cast<mlir::CallOpInterface>(use.getUser());
          return call && call.getCallableForCallee().template dyn_cast<
                             mlir::SymbolRefAttr>() == use.getSymbolRef();
        }))
      return false;
    ancestors.insert(callers[node].begin(), callers[node].end());
  }
  for (auto scc = llvm::scc_begin(&graph); !scc.isAtEnd(); ++scc)
    if (scc.hasCycle() && llvm::any_of(*scc, [&](Node *node) {
          return ancestors.contains(node);
        }))
      return false;

  // A descendant with an opaque call could re-enter an ancestor. Verify its
  // outbound calls as well, while allowing declarations that forbid callbacks.
  mlir::SymbolTableCollection symbols;
  auto reachable = ancestors;
  for (unsigned index = 0; index < reachable.size(); ++index) {
    Node *node = reachable[index];
    auto result = node->getCallableRegion()->walk([&](mlir::Operation *op) {
      if (llvm::isa<mlir::LLVM::InlineAsmOp>(op))
        return mlir::WalkResult::interrupt();
      auto call = llvm::dyn_cast<mlir::CallOpInterface>(op);
      if (!call)
        return mlir::WalkResult::advance();
      if (!llvm::isa<mlir::SymbolRefAttr>(call.getCallableForCallee()))
        return mlir::WalkResult::interrupt();
      if (auto *callee = graph.resolveCallable(call, symbols);
          !callee->isExternal()) {
        reachable.insert(callee);
        return mlir::WalkResult::advance();
      }
      return boundary.hasNoCallbackGuarantee(
                 call.resolveCallableInTable(&symbols))
                 ? mlir::WalkResult::advance()
                 : mlir::WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      return false;
  }
  return true;
}

std::optional<int64_t> constantSignedValue(mlir::Value value) {
  auto bits = mlir::getConstantAPIntValue(value);
  if (bits && bits->first.isSignedIntN(64))
    return bits->first.getSExtValue();
  return std::nullopt;
}

template <typename Access> bool isOrdinaryAccess(Access op) {
  return !op.getVolatile_() &&
         op.getOrdering() == mlir::LLVM::AtomicOrdering::not_atomic;
}

enum class IterationOrder { Ascending, Descending };

struct StagingDomain final {
  mlir::Value induction;
  mlir::Value extent;
  std::optional<int64_t> constantExtent;
  IterationOrder order = IterationOrder::Ascending;

  mlir::Value guard;
  bool inThenRegion = true;
  bool unsignedExtent = false;
};

bool hasIdentityFeedback(mlir::scf::WhileOp loop) {
  auto *after = loop.getAfterBody();
  return after->without_terminator().empty() &&
         llvm::equal(after->getArguments(), loop.getYieldOp().getResults()) &&
         loop.getInits().size() == loop.getConditionOp().getArgs().size();
}

// A countdown tests the decremented lane against zero. On nonzero entries,
// the unsigned initial value is the exact number of evaluations. Callers
// must separately prove that the zero entry never takes this loop.
std::optional<StagingDomain> projectCountdown(mlir::scf::WhileOp loop) {
  if (!hasIdentityFeedback(loop))
    return std::nullopt;
  auto comparison =
      loop.getConditionOp().getCondition().getDefiningOp<mlir::arith::CmpIOp>();
  if (!comparison || comparison->getBlock() != loop.getBeforeBody() ||
      comparison.getPredicate() != mlir::arith::CmpIPredicate::ne)
    return std::nullopt;
  mlir::Value tested;
  if (constantSignedValue(comparison.getRhs()) == 0)
    tested = comparison.getLhs();
  else if (constantSignedValue(comparison.getLhs()) == 0)
    tested = comparison.getRhs();
  auto decrement = tested ? tested.getDefiningOp<mlir::arith::AddIOp>()
                          : mlir::arith::AddIOp{};
  if (!decrement || decrement->getBlock() != loop.getBeforeBody())
    return std::nullopt;
  mlir::Value counter;
  if (constantSignedValue(decrement.getRhs()) == -1)
    counter = decrement.getLhs();
  else if (constantSignedValue(decrement.getLhs()) == -1)
    counter = decrement.getRhs();
  auto lane = llvm::dyn_cast_if_present<mlir::BlockArgument>(counter);
  if (!lane || lane.getOwner() != loop.getBeforeBody() ||
      loop.getConditionOp().getArgs()[lane.getArgNumber()] != tested)
    return std::nullopt;
  mlir::Value extent = loop.getInits()[lane.getArgNumber()];
  auto constant = constantSignedValue(extent);
  if (constant && *constant < 0)
    constant.reset();
  return StagingDomain{counter, extent, constant, IterationOrder::Descending,
                       {},      true,   true};
}

std::optional<StagingDomain> projectStagingDomain(mlir::Block *body,
                                                  mlir::Block *spatialEntry) {
  auto *operation = body->getParentOp();
  std::optional<StagingDomain> domain;
  if (auto loop = llvm::dyn_cast<mlir::scf::ForOp>(operation)) {
    auto upper = constantSignedValue(loop.getUpperBound());
    // Positive constant bounds have the same signed and unsigned extent.
    if (constantSignedValue(loop.getLowerBound()) == 0 &&
        constantSignedValue(loop.getStep()) == 1 &&
        (!upper || (*upper > 0 && llvm::isInt<32>(*upper))))
      domain = StagingDomain{loop.getInductionVar(),
                             loop.getUpperBound(),
                             upper,
                             IterationOrder::Ascending,
                             {},
                             true,
                             !upper && loop.getUnsignedCmp()};
  } else if (auto loop = llvm::dyn_cast<mlir::scf::WhileOp>(operation);
             loop && loop.getBeforeBody() == body) {
    auto counted = analysis::projectExactPostTestedCountedLoop(loop);
    if (counted && counted->lowerBoundValue->isZero() &&
        counted->stepValue->isOne() &&
        (!counted->upperBoundValue ||
         counted->upperBoundValue->isSignedIntN(32))) {
      auto upper = constantSignedValue(counted->upperBound);
      domain = StagingDomain{body->getArgument(counted->inductionLane),
                             counted->upperBound,
                             upper,
                             IterationOrder::Ascending,
                             {},
                             true};
    } else {
      domain = projectCountdown(loop);
    }
  }
  if (!domain || operation->getBlock() == spatialEntry)
    return domain;
  auto guard = llvm::dyn_cast<mlir::scf::IfOp>(operation->getParentOp());
  if (!guard || guard->getBlock() != spatialEntry)
    return std::nullopt;
  domain->guard = guard.getCondition();
  domain->inThenRegion = operation->getParentRegion() == &guard.getThenRegion();
  return domain;
}

bool branchExcludesZero(mlir::Value extent, mlir::Value guard, bool inThen) {
  auto compare = guard.getDefiningOp<mlir::arith::CmpIOp>();
  if (!compare)
    return false;
  using Predicate = mlir::arith::CmpIPredicate;
  if (compare.getPredicate() != (inThen ? Predicate::ne : Predicate::eq))
    return false;
  return (compare.getLhs() == extent &&
          constantSignedValue(compare.getRhs()) == 0) ||
         (compare.getRhs() == extent &&
          constantSignedValue(compare.getLhs()) == 0);
}

bool launchExcludesZero(mlir::Value extent, dataflow::ThreadLaunchOp launch) {
  if (!extent)
    return false;
  for (auto *nested = launch.getOperation(); nested->getParentOp();
       nested = nested->getParentOp())
    if (auto branch = llvm::dyn_cast<mlir::scf::IfOp>(nested->getParentOp());
        branch && branchExcludesZero(extent, branch.getCondition(),
                                     nested->getParentRegion() ==
                                         &branch.getThenRegion()))
      return true;
  return false;
}

struct ExtentRange final {
  std::uint64_t minimum;
  std::uint64_t maximum;
};

// Only private formals can inherit a bound, and every symbol use must pass
// a provable actual. Read-only integer tables contribute their full range.
class StagingExtentProof final {
public:
  StagingExtentProof(llvm::StringRef entry, const mlir::IRMapping &boundary)
      : entry(entry), boundary(boundary) {}

  std::optional<ExtentRange> range(mlir::Value count) {
    if (auto source = boundary.lookupOrNull(count); source && source != count)
      return range(source);
    if (auto constant = mlir::getConstantAPIntValue(count);
        constant && constant->first.getActiveBits() <= 64) {
      auto value = constant->first.getZExtValue();
      return ExtentRange{value, value};
    }
    if (auto extension = count.getDefiningOp<mlir::arith::ExtUIOp>())
      return range(extension.getIn());
    if (auto extension = count.getDefiningOp<mlir::arith::ExtSIOp>()) {
      auto source = range(extension.getIn());
      auto type = llvm::cast<mlir::IntegerType>(extension.getIn().getType());
      if (source && llvm::isUIntN(type.getWidth() - 1, source->maximum))
        return source;
    }
    if (auto andOp = count.getDefiningOp<mlir::arith::AndIOp>()) {
      for (auto operand : andOp->getOperands())
        if (auto mask = constantSignedValue(operand); mask && *mask >= 0)
          return ExtentRange{0, static_cast<std::uint64_t>(*mask)};
    }
    if (auto load = count.getDefiningOp<mlir::LLVM::LoadOp>();
        load && isOrdinaryAccess(load))
      if (auto source = constantMemoryRange(load.getAddr(), count.getType()))
        return source;
    if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(count))
      if (auto actuals = joinedActualRanges(
              argument, [&](mlir::Value actual) { return range(actual); }))
        return actuals;

    if (auto type = llvm::dyn_cast<mlir::IntegerType>(count.getType());
        type && type.getWidth() < 64)
      return ExtentRange{
          0, llvm::maskTrailingOnes<std::uint64_t>(type.getWidth())};
    return std::nullopt;
  }

private:
  template <typename Project>
  std::optional<ExtentRange> joinedActualRanges(mlir::BlockArgument argument,
                                                Project project) {
    auto function = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(
        argument.getOwner()->getParentOp());
    using Linkage = mlir::LLVM::linkage::Linkage;
    if (!function || argument.getOwner() != &function.getBody().front() ||
        function.getSymName() == entry ||
        (function.getLinkage() != Linkage::Internal &&
         function.getLinkage() != Linkage::Private))
      return std::nullopt;
    auto module = function->getParentOfType<mlir::ModuleOp>();
    auto uses = mlir::SymbolTable::getSymbolUses(function, module);
    if (!uses)
      return std::nullopt;
    std::optional<ExtentRange> combined;
    for (const auto &use : *uses) {
      auto call = llvm::dyn_cast<mlir::LLVM::CallOp>(use.getUser());
      if (!call || call.getCalleeAttr() != use.getSymbolRef() ||
          argument.getArgNumber() >= call.getArgOperands().size() ||
          symbols.lookupNearestSymbolFrom<mlir::LLVM::LLVMFuncOp>(
              call, call.getCalleeAttr()) != function)
        return std::nullopt;
      auto found = project(call.getArgOperands()[argument.getArgNumber()]);
      if (!found)
        return std::nullopt;
      combined = combined
                     ? ExtentRange{std::min(combined->minimum, found->minimum),
                                   std::max(combined->maximum, found->maximum)}
                     : *found;
    }
    return combined;
  }

  std::optional<ExtentRange> constantMemoryRange(mlir::Value pointer,
                                                 mlir::Type element) {
    auto address = analysis::resolveLinearPointerAddress(pointer, element);
    if (!address || !address->accessByteCount ||
        address->byteBias % static_cast<int64_t>(address->accessByteCount) ||
        !llvm::all_of(address->terms,
                      [&](const auto &term) {
                        return term.byteStride %
                                   static_cast<int64_t>(
                                       address->accessByteCount) ==
                               0;
                      }) ||
        !llvm::all_of(address->gepsLeafToRoot, [](mlir::Operation *op) {
          return mlir::LLVM::bitEnumContainsAny(
              llvm::cast<mlir::LLVM::GEPOp>(op).getNoWrapFlags(),
              mlir::LLVM::GEPNoWrapFlags::inboundsFlag);
        }))
      return std::nullopt;
    if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(address->root))
      return joinedActualRanges(argument, [&](mlir::Value actual) {
        return constantMemoryRange(actual, element);
      });
    auto base = address->root.getDefiningOp<mlir::LLVM::AddressOfOp>();
    if (!base)
      return std::nullopt;
    auto global = symbols.lookupNearestSymbolFrom<mlir::LLVM::GlobalOp>(
        base, base.getGlobalNameAttr());
    using Linkage = mlir::LLVM::linkage::Linkage;
    if (!global || !global.getConstant() ||
        (global.getLinkage() != Linkage::Internal &&
         global.getLinkage() != Linkage::Private))
      return std::nullopt;
    auto array =
        llvm::dyn_cast<mlir::LLVM::LLVMArrayType>(global.getGlobalType());
    auto initial = llvm::dyn_cast_if_present<mlir::DenseIntElementsAttr>(
        global.getValueAttr());
    if (!array || !initial || initial.empty() ||
        array.getElementType() != element ||
        initial.getElementType() != element ||
        static_cast<uint64_t>(initial.getNumElements()) !=
            array.getNumElements() ||
        address->elementAllocByteCount != address->accessByteCount)
      return std::nullopt;
    ExtentRange found{UINT64_MAX, 0};
    for (auto value : initial.getValues<llvm::APInt>()) {
      if (value.getActiveBits() > 64)
        return std::nullopt;
      found.minimum = std::min(found.minimum, value.getZExtValue());
      found.maximum = std::max(found.maximum, value.getZExtValue());
    }
    return found;
  }

  llvm::StringRef entry;
  const mlir::IRMapping &boundary;
  mlir::SymbolTableCollection symbols;
};

std::optional<int64_t> projectLinearInductionStride(mlir::Value state,
                                                    mlir::Block *body) {
  auto argument = llvm::dyn_cast<mlir::BlockArgument>(state);
  auto loop = llvm::dyn_cast<mlir::scf::WhileOp>(body->getParentOp());
  if (!argument || argument.getOwner() != body || !loop ||
      !hasIdentityFeedback(loop) || !state.getType().isSignlessInteger())
    return std::nullopt;
  unsigned lane = argument.getArgNumber();
  if (constantSignedValue(loop.getInits()[lane]) != 0)
    return std::nullopt;
  auto update = loop.getConditionOp()
                    .getArgs()[lane]
                    .getDefiningOp<mlir::arith::AddIOp>();
  if (!update || update->getBlock() != body)
    return std::nullopt;
  if (update.getLhs() == state)
    return constantSignedValue(update.getRhs());
  if (update.getRhs() == state)
    return constantSignedValue(update.getLhs());
  return std::nullopt;
}

enum class StagingSliceKind { Extent, Argument };

bool collectStagingSlice(mlir::Value value, const mlir::IRMapping &boundary,
                         mlir::DominanceInfo &dominance, mlir::Operation *loop,
                         mlir::Block *body, StagingSliceKind kind,
                         llvm::SetVector<mlir::Operation *> &slice,
                         llvm::MapVector<mlir::Value, int64_t> &inductions) {
  if (boundary.contains(value) || inductions.contains(value))
    return true;
  const bool argument = kind == StagingSliceKind::Argument;
  if (argument)
    if (auto stride = projectLinearInductionStride(value, body)) {
      inductions.insert({value, *stride});
      return true;
    }
  mlir::Operation *producer = value.getDefiningOp();
  if (producer && slice.contains(producer))
    return true;
  if (!producer || producer->getNumRegions() ||
      (producer->getBlock() != body &&
       !dominance.properlyDominates(producer, loop)))
    return false;
  // The extent slice runs before the launch, outside any Spatial guard.
  if (!argument && producer->getBlock() != body && !mlir::isPure(producer))
    return false;
  if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(producer)) {
    if (!argument || producer->getBlock() != body || !isOrdinaryAccess(load))
      return false;
  } else if (!mlir::isMemoryEffectFree(producer) ||
             (producer->getName().getDialectNamespace() !=
                  mlir::arith::ArithDialect::getDialectNamespace() &&
              !(argument &&
                llvm::isa<mlir::LLVM::GEPOp, mlir::LLVM::ConstantOp>(
                    producer)))) {
    return false;
  }
  for (mlir::Value operand : producer->getOperands())
    if (!collectStagingSlice(operand, boundary, dominance, loop, body, kind,
                             slice, inductions))
      return false;
  slice.insert(producer);
  return true;
}

mlir::Value stageElementAddress(mlir::OpBuilder &builder, mlir::Location loc,
                                mlir::Value base, mlir::Type element,
                                mlir::Value index) {
  if (index.getType().isIndex())
    index = mlir::arith::IndexCastOp::create(builder, loc, builder.getI64Type(),
                                             index);
  return mlir::LLVM::GEPOp::create(builder, loc, base.getType(), element, base,
                                   mlir::ValueRange{index},
                                   mlir::LLVM::GEPNoWrapFlags::inbounds)
      .getResult();
}

bool provesReadMotion(loom::SpatialRegionOp spatial,
                      const llvm::SetVector<mlir::Operation *> &slice,
                      const mlir::IRMapping &boundary,
                      mlir::Operation *independentEntry) {
  llvm::SmallVector<mlir::Value> readRoots;
  for (mlir::Operation *operation : slice) {
    auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(operation);
    if (!load)
      continue;
    auto address = analysis::resolveLinearPointerAddress(
        load.getAddr(), load.getResult().getType());
    if (!address || !boundary.contains(address->root))
      return false;
    readRoots.push_back(boundary.lookup(address->root));
  }
  if (readRoots.empty())
    return true;

  // Loads advance across the graph's effects. Every store must address a
  // distinct object, and synchronization or opaque effects prevent motion.
  return !spatial.getBody()
              .walk([&](mlir::Operation *operation) {
                if (llvm::isa<mlir::scf::ForOp, mlir::scf::WhileOp,
                              mlir::scf::IfOp, mlir::scf::ConditionOp,
                              mlir::scf::YieldOp, loom::SpatialYieldOp>(
                        operation))
                  return mlir::WalkResult::advance();
                if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(operation);
                    load && isOrdinaryAccess(load))
                  return mlir::WalkResult::advance();
                if (auto store = llvm::dyn_cast<mlir::LLVM::StoreOp>(operation);
                    store && isOrdinaryAccess(store)) {
                  auto address = analysis::resolveLinearPointerAddress(
                      store.getAddr(), store.getValue().getType());
                  if (address && boundary.contains(address->root) &&
                      llvm::all_of(readRoots, [&](mlir::Value readRoot) {
                        return analysis::haveProvenDistinctMemoryRoots(
                            readRoot, boundary.lookup(address->root),
                            independentEntry);
                      }))
                    return mlir::WalkResult::advance();
                }
                return operation->getNumRegions() == 0 &&
                               mlir::isMemoryEffectFree(operation)
                           ? mlir::WalkResult::advance()
                           : mlir::WalkResult::interrupt();
              })
              .wasInterrupted();
}

unsigned elementBytes(mlir::Operation *actor) {
  return actor->getResult(0).getType().getIntOrFloatBitWidth() / 8;
}

void appendStageBuffer(dataflow::ThreadLaunchOp launch,
                       dataflow::ThreadOp thread, loom::SpatialRegionOp spatial,
                       mlir::Value buffer, unsigned alignment,
                       mlir::BlockArgument &spatialBuffer) {
  auto type = buffer.getType();
  auto loc = buffer.getLoc();
  llvm::SmallVector<mlir::Type> inputs(thread.getFunctionType().getInputs());
  unsigned ordinal = inputs.size();
  inputs.push_back(type);
  llvm::SmallVector<mlir::DictionaryAttr> arguments;
  for (unsigned i = 0; i < ordinal; ++i)
    arguments.push_back(
        mlir::function_interface_impl::getArgAttrDict(thread, i));
  mlir::Builder builder(thread.getContext());
  using LLVM = mlir::LLVM::LLVMDialect;
  arguments.push_back(builder.getDictionaryAttr({
      builder.getNamedAttr(LLVM::getNoAliasAttrName(), builder.getUnitAttr()),
      builder.getNamedAttr(LLVM::getReadonlyAttrName(), builder.getUnitAttr()),
      builder.getNamedAttr(LLVM::getAlignAttrName(),
                           builder.getI64IntegerAttr(alignment)),
  }));
  thread.setFunctionType(builder.getFunctionType(inputs, {}));
  mlir::function_interface_impl::setAllArgAttrDicts(thread, arguments);
  mlir::BlockArgument formal =
      thread.getBody().front().insertArgument(ordinal, type, loc);
  launch.getBodyOperandsMutable().append(buffer);
  unsigned spatialOrdinal = spatial.getValueInputs().size();
  spatial.getValueInputsMutable().append(formal);
  spatialBuffer =
      spatial.getBody().front().insertArgument(spatialOrdinal, type, loc);
}

} // namespace

bool containsHostSpecialMathStagingWrites(mlir::Operation *scope) {
  return scope
      ->walk([](mlir::LLVM::StoreOp store) {
        auto root = analysis::projectMemoryDerivationRoot(store.getAddr());
        auto allocation = root.getDefiningOp<mlir::LLVM::AllocaOp>();
        return allocation && allocation->hasAttr(hostSpecialMathStagingAttrName)
                   ? mlir::WalkResult::interrupt()
                   : mlir::WalkResult::advance();
      })
      .wasInterrupted();
}

llvm::Error
materializeConstantRotates(loom::SpatialRegionOp spatial,
                           const fabric::FinalizedFabricRoot &fabric) {
  std::optional<FabricCapabilityIndex> capabilities;
  llvm::Error admissionError = llvm::Error::success();
  spatial.walk([&](mlir::LLVM::FshlOp rotate) {
    auto type = llvm::dyn_cast<mlir::IntegerType>(rotate.getType());
    llvm::APInt amount;
    if (!type || !type.isSignless() || rotate.getA() != rotate.getB() ||
        !mlir::matchPattern(rotate.getC(), mlir::m_ConstantInt(&amount)))
      return mlir::WalkResult::advance();

    const unsigned width = type.getWidth();
    const unsigned leftAmount = amount.urem(width);
    if (!capabilities)
      capabilities.emplace(fabric.view());
    auto resourceCount = capabilities->admittingOperationResourceCount(rotate);
    if (!resourceCount) {
      admissionError = resourceCount.takeError();
      return mlir::WalkResult::interrupt();
    }
    if (*resourceCount != 0)
      return mlir::WalkResult::advance();
    if (leftAmount == 0) {
      rotate.getResult().replaceAllUsesWith(rotate.getA());
      rotate.erase();
      return mlir::WalkResult::advance();
    }

    // A nonzero residue gives two shifts strictly below the width. Neither
    // shift introduces overflow promises or replaces poison with data.
    mlir::OpBuilder builder(rotate);
    auto location = rotate.getLoc();
    auto leftShift =
        mlir::arith::ConstantIntOp::create(builder, location, type, leftAmount);
    auto rightShift = mlir::arith::ConstantIntOp::create(
        builder, location, type, width - leftAmount);
    auto left = mlir::arith::ShLIOp::create(builder, location, rotate.getA(),
                                            leftShift);
    auto right = mlir::arith::ShRUIOp::create(builder, location, rotate.getB(),
                                              rightShift);
    auto result = mlir::arith::OrIOp::create(builder, location, left, right);
    rotate.getResult().replaceAllUsesWith(result.getResult());
    rotate.erase();
    return mlir::WalkResult::advance();
  });
  return admissionError;
}

llvm::Error stageHostSpecialMath(PreparedSpatialOwnershipSelection &prepared,
                                 const fabric::FinalizedFabricRoot &fabric,
                                 llvm::StringRef entrySymbol,
                                 InvocationRuntime runtime) {
  auto spatial =
      llvm::cast<loom::SpatialRegionOp>(prepared.materializedSpatialRegion);
  mlir::Block *spatialEntry = &spatial.getBody().front();
  llvm::SmallSetVector<mlir::Operation *, 4> stagedActors;
  std::optional<FabricCapabilityIndex> capabilities;
  llvm::Error admissionError = llvm::Error::success();
  mlir::Builder builder(spatial.getContext());
  auto exact = builder.getStringAttr(stringifySpecialMathAccuracyTier(
      SpecialMathAccuracyTier::CorrectlyRounded));
  spatial.walk([&](mlir::Operation *actor) {
    auto fastMath = llvm::dyn_cast<mlir::arith::ArithFastMathInterface>(actor);
    const auto *operation =
        fastMath
            ? lookupHostSpecialMathOperation(actor->getName().getStringRef())
            : nullptr;
    if (!operation || actor->getBlock() == spatialEntry)
      return mlir::WalkResult::advance();
    auto type = actor->getResult(0).getType();
    auto flags = fastMath.getFastMathFlagsAttr();
    if ((!type.isF32() && !(type.isF64() && operation->providesBinary64())) ||
        (flags && mlir::arith::bitEnumContainsAny(
                      flags.getValue(), mlir::arith::FastMathFlags::afn)))
      return mlir::WalkResult::advance();
    auto original = actor->getDiscardableAttr(kSpecialMathAccuracyAttrName);
    if (original && original != exact)
      return mlir::WalkResult::advance();
    if (!capabilities)
      capabilities.emplace(fabric.view());
    actor->setDiscardableAttr(kSpecialMathAccuracyAttrName, exact);
    auto count = capabilities->admittingOperationResourceCount(actor);
    if (!original)
      actor->removeDiscardableAttr(kSpecialMathAccuracyAttrName);
    if (!count) {
      admissionError = count.takeError();
      return mlir::WalkResult::interrupt();
    }
    if (*count == 0)
      stagedActors.insert(actor);
    return mlir::WalkResult::advance();
  });
  if (admissionError)
    return admissionError;
  auto reject = [&](const llvm::Twine &reason) {
    return refuse(reason,
                  stagedActors.empty() ? nullptr : stagedActors.front());
  };
  std::uint64_t stagingBytes = 0;
  llvm::SmallSetVector<mlir::Operation *, 4> stagingCallables;
  llvm::Error stagingError = llvm::Error::success();
  prepared.module->walk([&](mlir::LLVM::AllocaOp buffer) {
    if (!buffer->hasAttr(hostSpecialMathStagingAttrName))
      return mlir::WalkResult::advance();
    auto host = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(buffer->getParentOp());
    if (!host || buffer->getBlock() != &host.getBody().front()) {
      stagingError = llvm::make_error<SpatialOwnershipCandidateRejection>(
          SpatialOwnershipCandidateRejectionKind::NonFinalizable,
          "special-math staging allocation left its HostCore entry block");
      return mlir::WalkResult::interrupt();
    }
    stagingCallables.insert(host);
    auto bytes = analysis::projectFixedAllocationByteCount(buffer);
    if (!bytes || !addStagingBytes(stagingBytes, *bytes)) {
      stagingError = exceedsStagingCapacity();
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  if (stagingError)
    return stagingError;
  auto requireClosedCallers = [&]() -> llvm::Error {
    if (stagingCallables.empty())
      return llvm::Error::success();
    auto hosts = llvm::map_to_vector(stagingCallables, [](auto *op) {
      return llvm::cast<mlir::LLVM::LLVMFuncOp>(op);
    });
    if (!hasClosedAcyclicCallers(prepared.module.get(), hosts, entrySymbol,
                                 runtime))
      return reject(
          "special-math staging requires closed, acyclic HostCore callers");
    return llvm::Error::success();
  };
  if (stagedActors.empty())
    return requireClosedCallers();

  auto thread = spatial->getParentOfType<dataflow::ThreadOp>();
  auto uses = mlir::SymbolTable::getSymbolUses(thread, prepared.module.get());
  dataflow::ThreadLaunchOp launch;
  if (uses && llvm::hasSingleElement(*uses))
    launch = llvm::dyn_cast<dataflow::ThreadLaunchOp>(uses->begin()->getUser());
  auto host = launch ? launch->getParentOfType<mlir::LLVM::LLVMFuncOp>()
                     : mlir::LLVM::LLVMFuncOp{};
  if (!host || !launch.getGridUpperBounds().empty() ||
      !spatial.getStreamInputs().empty() ||
      !spatial.getStreamOutputs().empty() ||
      !launch.getAsyncToken().hasOneUse() ||
      !llvm::isa_and_nonnull<dataflow::ThreadWaitOp>(launch->getNextNode()) ||
      launch.getAsyncToken().use_begin()->getOwner() != launch->getNextNode())
    return reject("special-math staging requires one synchronous rank-zero "
                  "caller boundary");
  if (raising::enclosingFloatingPolicyBlocksRewrite(launch))
    return reject(
        "the caller observes a nondefault floating-point environment");
  stagingCallables.insert(host);
  if (llvm::Error error = requireClosedCallers())
    return error;

  mlir::Block *body = stagedActors.front()->getBlock();
  auto domain = projectStagingDomain(body, spatialEntry);
  if (!domain || !llvm::all_of(stagedActors, [body](mlir::Operation *actor) {
        return actor->getBlock() == body;
      }))
    return reject(
        "special-math staging requires one exact ordered iteration domain");

  mlir::IRMapping mapping;
  auto &threadBody = thread.getBody().front();
  for (auto [argument, operand] :
       llvm::zip_equal(spatialEntry->getArguments(), spatial->getOperands())) {
    auto formal = llvm::dyn_cast<mlir::BlockArgument>(operand);
    if (formal && formal.getOwner() == &threadBody &&
        formal.getArgNumber() < launch.getBodyOperands().size())
      mapping.map(argument, launch.getBodyOperands()[formal.getArgNumber()]);
  }
  mlir::DominanceInfo dominance(spatial);
  auto *loop = body->getParentOp();
  llvm::SetVector<mlir::Operation *> extentSlice;
  llvm::MapVector<mlir::Value, int64_t> inductions;
  std::optional<ExtentRange> extentRange;
  if (domain->constantExtent && *domain->constantExtent >= 0) {
    auto count = static_cast<std::uint64_t>(*domain->constantExtent);
    extentRange = ExtentRange{count, count};
  } else {
    extentRange =
        StagingExtentProof(entrySymbol, mapping).range(domain->extent);
  }
  if (!extentRange || !extentRange->maximum)
    return reject("special-math staging has no proved positive capacity");
  if (domain->order == IterationOrder::Descending &&
      extentRange->minimum == 0 &&
      !(domain->guard && branchExcludesZero(domain->extent, domain->guard,
                                            domain->inThenRegion)) &&
      !launchExcludesZero(mapping.lookupOrNull(domain->extent), launch))
    return reject("special-math staging cannot prove that a zero count skips "
                  "the countdown");
  for (auto *actor : stagedActors) {
    auto stride = analysis::getFixedAllocationStride(
        actor, actor->getResult(0).getType());
    if (stride != elementBytes(actor))
      return refuse("staging element does not have a natural allocation stride",
                    actor);
    auto bytes = llvm::checkedMulUnsigned(extentRange->maximum, *stride);
    if (!bytes || !addStagingBytes(stagingBytes, *bytes))
      return exceedsStagingCapacity(actor);
  }

  auto collectExtentValue = [&](mlir::Value value) {
    return collectStagingSlice(value, mapping, dominance, loop, spatialEntry,
                               StagingSliceKind::Extent, extentSlice,
                               inductions);
  };
  if ((!domain->constantExtent && !collectExtentValue(domain->extent)) ||
      (domain->guard && !collectExtentValue(domain->guard)))
    return reject(
        "special-math staging extent cannot be evaluated safely at the "
        "host boundary");

  mapping.map(domain->induction, domain->induction);
  llvm::SetVector<mlir::Operation *> slice;
  for (auto *actor : stagedActors) {
    for (mlir::Value operand : actor->getOperands())
      if (!collectStagingSlice(operand, mapping, dominance, loop, body,
                               StagingSliceKind::Argument, slice, inductions))
        return refuse(
            "special-math argument depends on work outside the host slice",
            actor);
    slice.insert(actor);
  }
  auto *independentEntry =
      mlir::SymbolTable::lookupSymbolIn(prepared.module.get(), entrySymbol);
  if (!provesReadMotion(spatial, slice, mapping, independentEntry))
    return reject("special-math source reads may overlap graph writes or cross "
                  "opaque effects");
  auto activity = llvm::find_if(prepared.sourceBlocks, [body](const auto &b) {
    return b.candidateBlock == body;
  });
  if (activity == prepared.sourceBlocks.end())
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "special-math loop has no source block lineage");
  auto sourceBlock = activity->parentBlock;

  mlir::OpBuilder hostBuilder(launch);
  auto loc = launch.getLoc();
  mlir::OpBuilder allocations =
      mlir::OpBuilder::atBlockBegin(&host.getBody().front());
  mlir::Value count = mlir::arith::ConstantIntOp::create(
      allocations, loc, extentRange->maximum, 64);
  auto addressType = mlir::LLVM::LLVMPointerType::get(host.getContext());
  llvm::DenseMap<mlir::Operation *, mlir::Value> buffers;
  for (auto *actor : stagedActors) {
    auto buffer = mlir::LLVM::AllocaOp::create(allocations, loc, addressType,
                                               actor->getResult(0).getType(),
                                               count, elementBytes(actor));
    buffer->setDiscardableAttr(hostSpecialMathStagingAttrName,
                               builder.getUnitAttr());
    buffers.try_emplace(actor, buffer);
    if (!domain->constantExtent || domain->guard) {
      // Capture observes the finite backing object. Define the unused tail
      // while evaluating each transcendental only on the source domain.
      auto fill = mlir::arith::ConstantIntOp::create(hostBuilder, loc, 0, 8);
      auto bytes = mlir::arith::ConstantIntOp::create(
          hostBuilder, loc, extentRange->maximum * elementBytes(actor), 64);
      mlir::LLVM::MemsetOp::create(hostBuilder, loc, buffer, fill, bytes,
                                   false);
    }
  }
  for (auto *operation : extentSlice)
    hostBuilder.clone(*operation, mapping);
  mlir::Value zero = mlir::arith::ConstantIndexOp::create(hostBuilder, loc, 0);
  mlir::Value extent;
  if (domain->constantExtent)
    extent = mlir::arith::ConstantIndexOp::create(hostBuilder, loc,
                                                  *domain->constantExtent);
  else {
    extent = mapping.lookup(domain->extent);
    if (!extent.getType().isIndex()) {
      auto indexType = hostBuilder.getIndexType();
      if (domain->unsignedExtent)
        extent = mlir::arith::IndexCastUIOp::create(hostBuilder, loc, indexType,
                                                    extent);
      else
        extent = mlir::arith::IndexCastOp::create(hostBuilder, loc, indexType,
                                                  extent);
    }
  }
  mlir::Value end = extent;
  if (domain->guard) {
    auto guard = mapping.lookup(domain->guard);
    end = mlir::arith::SelectOp::create(hostBuilder, loc, guard,
                                        domain->inThenRegion ? extent : zero,
                                        domain->inThenRegion ? zero : extent);
  }
  mlir::Value one = mlir::arith::ConstantIndexOp::create(hostBuilder, loc, 1);
  auto stage = mlir::scf::ForOp::create(hostBuilder, loc, zero, end, one);
  mlir::OpBuilder stageBuilder(stage.getBody()->getTerminator());
  mlir::Value ordinal = stage.getInductionVar();
  mlir::Value induction = ordinal;
  if (domain->order == IterationOrder::Descending)
    induction = mlir::arith::SubIOp::create(stageBuilder, loc, extent, ordinal);
  if (!domain->induction.getType().isIndex())
    induction = mlir::arith::IndexCastOp::create(
        stageBuilder, loc, domain->induction.getType(), induction);
  mapping.map(domain->induction, induction);
  for (auto [state, stride] : inductions) {
    auto type = llvm::cast<mlir::IntegerType>(state.getType());
    mlir::Value value =
        mlir::arith::IndexCastOp::create(stageBuilder, loc, type, ordinal);
    if (stride != 1)
      value = mlir::arith::MulIOp::create(
          stageBuilder, loc, value,
          mlir::arith::ConstantIntOp::create(stageBuilder, loc, type, stride));
    mapping.map(state, value);
  }
  for (auto *operation : slice) {
    auto *clone = stageBuilder.clone(*operation, mapping);
    if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(clone)) {
      load.removeAliasScopesAttr();
      load.removeNoaliasScopesAttr();
      load.removeAccessGroupsAttr();
      load->removeAttr(rootRelativeAddressAttrName);
    }
    if (auto buffer = buffers.lookup(operation)) {
      clone->setDiscardableAttr(kSpecialMathAccuracyAttrName, exact);
      auto value = clone->getResult(0);
      auto index = domain->unsignedExtent ? ordinal : induction;
      auto address = stageElementAddress(stageBuilder, clone->getLoc(), buffer,
                                         value.getType(), index);
      mlir::LLVM::StoreOp::create(stageBuilder, clone->getLoc(), value,
                                  address);
    }
  }
  mlir::Block *stageBody = stage.getBody();
  // Outlining can retire a source block before allocating this body. A
  // retired pointer reused for this new block is not a live binding.
  llvm::erase_if(prepared.sourceBlocks, [stageBody](const auto &binding) {
    return binding.candidateBlock == stageBody;
  });
  prepared.sourceBlocks.push_back({stageBody, sourceBlock});

  for (auto *actor : stagedActors) {
    mlir::BlockArgument argument;
    appendStageBuffer(launch, thread, spatial, buffers.lookup(actor),
                      elementBytes(actor), argument);
    mlir::OpBuilder graphBuilder(actor);
    auto graphLoc = actor->getLoc();
    mlir::Value index = domain->induction;
    if (domain->order == IterationOrder::Descending)
      index = mlir::arith::SubIOp::create(graphBuilder, graphLoc,
                                          domain->extent, domain->induction);
    if (auto integer = llvm::dyn_cast<mlir::IntegerType>(index.getType());
        domain->unsignedExtent && integer && integer.getWidth() < 32)
      index = mlir::arith::ExtUIOp::create(graphBuilder, graphLoc,
                                           graphBuilder.getI32Type(), index);
    auto type = actor->getResult(0).getType();
    auto address =
        stageElementAddress(graphBuilder, graphLoc, argument, type, index);
    auto load =
        mlir::LLVM::LoadOp::create(graphBuilder, graphLoc, type, address);
    if (getExplicitFixedAddressIndexWidth(prepared.module.get()))
      load->setAttr(rootRelativeAddressAttrName, builder.getUnitAttr());
    actor->getResult(0).replaceAllUsesWith(load.getResult());
  }
  for (mlir::Operation *operation : llvm::reverse(slice.getArrayRef()))
    if (operation->use_empty())
      operation->erase();
  return llvm::Error::success();
}

} // namespace loom::frontend::detail
