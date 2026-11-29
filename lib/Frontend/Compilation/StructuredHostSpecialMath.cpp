#include "StructuredHostSpecialMath.h"
#include "../Raising/ExactStandardSpelling.h"
#include "StructuredAddressIndexNarrowing.h"

#include "Common/SpecialMathAccuracy.h"
#include "Dataflow/IR/DataflowOps.h"
#include "Dataflow/IR/OperationSchema.h"
#include "Frontend/Analysis/CountedLoopProjection.h"
#include "Frontend/Analysis/MemoryAddressProjection.h"
#include "Frontend/Compilation/FabricCapabilityIndex.h"
#include "Frontend/IR/HostCosineStaging.h"
#include "Frontend/IR/LoomDialect.h"
#include "Frontend/IR/LoomOps.h"
#include "Runtime/GuestStackABI.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/CheckedArithmetic.h"

namespace loom::frontend::detail {
namespace {

llvm::Error refuse(const llvm::Twine &reason) {
  return llvm::make_error<SpatialOwnershipCandidateRejection>(
      SpatialOwnershipCandidateRejectionKind::ExactFabricInadmissible,
      (llvm::Twine("exact Fabric admits no operation resource for actor ") +
       dataflow::operationSchemaSpelling(dataflow::OperationSchemaId::MathCos) +
       ": " + reason)
          .str());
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

llvm::Error exceedsStagingCapacity() {
  return refuse(llvm::Twine("cosine staging exceeds the HostCore module capacity of ") +
                llvm::Twine(runtime::hostPrepassStagingBytes) + " bytes");
}

// The module total bounds live staging storage only when each staging frame
// can appear once on a call stack. Prove the same property for its callers.
bool hasClosedAcyclicCallers(mlir::ModuleOp module,
                            llvm::ArrayRef<mlir::LLVM::LLVMFuncOp> hosts,
                            llvm::StringRef entrySymbol) {
  if (auto assembly = module->getAttrOfType<mlir::ArrayAttr>("llvm.module_asm");
      assembly && !assembly.empty())
    return false;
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
      auto declaration = llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(
          call.resolveCallableInTable(&symbols));
      return declaration && declaration.getNocallbackAttr()
                 ? mlir::WalkResult::advance()
                 : mlir::WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      return false;
  }
  return true;
}

struct StagingDomain final {
  mlir::Value induction;
  int64_t extent;
};

std::optional<StagingDomain> projectStagingDomain(mlir::Block *body) {
  if (auto loop = llvm::dyn_cast<mlir::scf::ForOp>(body->getParentOp())) {
    auto upper = mlir::getConstantIntValue(loop.getUpperBound());
    if (mlir::getConstantIntValue(loop.getLowerBound()) == 0 &&
        mlir::getConstantIntValue(loop.getStep()) == 1 && upper && *upper > 0 &&
        llvm::isInt<32>(*upper))
      return StagingDomain{loop.getInductionVar(), *upper};
    return std::nullopt;
  }
  auto loop = llvm::dyn_cast<mlir::scf::WhileOp>(body->getParentOp());
  if (!loop || loop.getBeforeBody() != body)
    return std::nullopt;
  auto counted = analysis::projectExactPostTestedCountedLoop(loop);
  if (!counted || !counted->lowerBoundValue->isZero() ||
      !counted->stepValue->isOne() || !counted->upperBoundValue ||
      !counted->upperBoundValue->isSignedIntN(32))
    return std::nullopt;
  return StagingDomain{body->getArgument(counted->inductionLane),
                       counted->upperBoundValue->getSExtValue()};
}

// Resolve only values whose computation can be lifted into the caller. The
// source induction and graph input formals are already bound by the caller.
// Additional loop state, memory reads and other effects require a separate
// dependence proof before they can join this slice.
bool collectAngleSlice(mlir::Value value, mlir::IRMapping &boundary,
                       mlir::DominanceInfo &dominance, mlir::Operation *loop,
                       mlir::Block *body,
                       llvm::SetVector<mlir::Operation *> &slice) {
  if (boundary.contains(value))
    return true;
  mlir::Operation *producer = value.getDefiningOp();
  if (!producer ||
      producer->getName().getDialectNamespace() !=
          mlir::arith::ArithDialect::getDialectNamespace() ||
      producer->getNumRegions() || !mlir::isMemoryEffectFree(producer) ||
      (producer->getBlock() != body &&
       !dominance.properlyDominates(producer, loop)))
    return false;
  if (slice.contains(producer))
    return true;
  for (mlir::Value operand : producer->getOperands())
    if (!collectAngleSlice(operand, boundary, dominance, loop, body, slice))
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

llvm::Error stageHostCosines(PreparedSpatialOwnershipSelection &prepared,
                             const fabric::FinalizedFabricRoot &fabric,
                             llvm::StringRef entrySymbol) {
  auto spatial =
      llvm::cast<loom::SpatialRegionOp>(prepared.materializedSpatialRegion);
  llvm::SmallVector<mlir::math::CosOp> cosines;
  std::optional<FabricCapabilityIndex> capabilities;
  llvm::Error admissionError = llvm::Error::success();
  mlir::Builder builder(spatial.getContext());
  auto exact = builder.getStringAttr(stringifySpecialMathAccuracyTier(
      SpecialMathAccuracyTier::CorrectlyRounded));
  spatial.walk([&](mlir::math::CosOp cosine) {
    if ((!cosine.getType().isF32() && !cosine.getType().isF64()) ||
        mlir::arith::bitEnumContainsAny(cosine.getFastmath(),
                                        mlir::arith::FastMathFlags::afn))
      return mlir::WalkResult::advance();
    if (!capabilities)
      capabilities.emplace(fabric.view());
    auto original = cosine->getDiscardableAttr(kSpecialMathAccuracyAttrName);
    if (original && original != exact)
      return mlir::WalkResult::advance();
    cosine->setDiscardableAttr(kSpecialMathAccuracyAttrName, exact);
    auto count = capabilities->admittingOperationResourceCount(cosine);
    if (!original)
      cosine->removeDiscardableAttr(kSpecialMathAccuracyAttrName);
    if (!count) {
      admissionError = count.takeError();
      return mlir::WalkResult::interrupt();
    }
    if (*count == 0)
      cosines.push_back(cosine);
    return mlir::WalkResult::advance();
  });
  if (admissionError)
    return admissionError;
  std::uint64_t stagingBytes = 0;
  llvm::SmallSetVector<mlir::Operation *, 4> stagingCallables;
  llvm::Error stagingError = llvm::Error::success();
  prepared.module->walk([&](mlir::LLVM::AllocaOp buffer) {
    if (!buffer->hasAttr(hostCosineStagingAttrName))
      return mlir::WalkResult::advance();
    auto host = llvm::dyn_cast<mlir::LLVM::LLVMFuncOp>(buffer->getParentOp());
    if (!host || buffer->getBlock() != &host.getBody().front()) {
      stagingError = llvm::make_error<SpatialOwnershipCandidateRejection>(
          SpatialOwnershipCandidateRejectionKind::NonFinalizable,
          "cosine staging allocation left its HostCore entry block");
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
    if (!hasClosedAcyclicCallers(prepared.module.get(), hosts, entrySymbol))
      return refuse("cosine staging requires closed, acyclic HostCore callers");
    return llvm::Error::success();
  };
  if (cosines.empty())
    return requireClosedCallers();

  auto thread = spatial->getParentOfType<dataflow::ThreadOp>();
  auto uses = mlir::SymbolTable::getSymbolUses(thread, prepared.module.get());
  dataflow::ThreadLaunchOp launch;
  if (uses && llvm::hasSingleElement(*uses))
    launch = llvm::dyn_cast<dataflow::ThreadLaunchOp>(uses->begin()->getUser());
  auto host = launch ? launch->getParentOfType<mlir::LLVM::LLVMFuncOp>()
                     : mlir::LLVM::LLVMFuncOp{};
  if (!host || launch->getBlock() != &host.getBody().front() ||
      !launch.getGridUpperBounds().empty() ||
      !spatial.getStreamInputs().empty() || !spatial.getStreamOutputs().empty())
    return refuse("cosine staging requires one rank-zero caller boundary");
  if (raising::enclosingFloatingPolicyBlocksRewrite(launch))
    return refuse(
        "the caller observes a nondefault floating-point environment");
  stagingCallables.insert(host);
  if (llvm::Error error = requireClosedCallers())
    return error;

  mlir::Block *body = cosines.front()->getBlock();
  auto domain = projectStagingDomain(body);
  if (!domain || body->getParentOp()->getBlock() != &spatial.getBody().front())
    return refuse("cosine staging requires a proved constant iteration domain");
  if (!llvm::all_of(cosines, [body](mlir::math::CosOp cosine) {
        return cosine->getBlock() == body;
      }))
    return refuse("cosines do not share one exact ordered iteration domain");

  for (auto cosine : cosines) {
    const auto bytes = llvm::checkedMulUnsigned(
        static_cast<std::uint64_t>(domain->extent),
        static_cast<std::uint64_t>(cosine.getType().getIntOrFloatBitWidth() / 8));
    if (!bytes || !addStagingBytes(stagingBytes, *bytes))
      return exceedsStagingCapacity();
  }

  mlir::IRMapping mapping;
  auto &threadBody = thread.getBody().front();
  for (auto [argument, operand] : llvm::zip_equal(
           spatial.getBody().front().getArguments(), spatial->getOperands())) {
    auto formal = llvm::dyn_cast<mlir::BlockArgument>(operand);
    if (formal && formal.getOwner() == &threadBody &&
        formal.getArgNumber() < launch.getBodyOperands().size())
      mapping.map(argument, launch.getBodyOperands()[formal.getArgNumber()]);
  }
  mapping.map(domain->induction, domain->induction);
  llvm::SetVector<mlir::Operation *> slice;
  mlir::DominanceInfo dominance(spatial);
  for (auto cosine : cosines) {
    if (!collectAngleSlice(cosine.getOperand(), mapping, dominance,
                           body->getParentOp(), body, slice))
      return refuse("cosine argument depends on work outside the host slice");
    slice.insert(cosine);
  }
  for (mlir::Operation *producer : slice) {
    if (llvm::isa<mlir::arith::ConstantOp, mlir::math::CosOp>(producer))
      continue;
    if (!llvm::all_of(producer->getUsers(), [&](mlir::Operation *user) {
          return slice.contains(user);
        }))
      return refuse("cosine angle computation also feeds the Fabric region");
  }

  auto activity = llvm::find_if(prepared.sourceBlocks, [body](const auto &b) {
    return b.candidateBlock == body;
  });
  if (activity == prepared.sourceBlocks.end())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "cosine loop has no source block lineage");
  auto sourceBlock = activity->parentBlock;

  mlir::OpBuilder hostBuilder(launch);
  auto loc = launch.getLoc();
  mlir::OpBuilder allocations =
      mlir::OpBuilder::atBlockBegin(&host.getBody().front());
  mlir::Value count =
      mlir::arith::ConstantIntOp::create(allocations, loc, domain->extent, 64);
  auto addressType = mlir::LLVM::LLVMPointerType::get(host.getContext());
  llvm::DenseMap<mlir::Operation *, mlir::Value> buffers;
  for (auto cosine : cosines) {
    auto buffer = mlir::LLVM::AllocaOp::create(
        allocations, loc, addressType, cosine.getType(), count,
        cosine.getType().getIntOrFloatBitWidth() / 8);
    buffer->setDiscardableAttr(hostCosineStagingAttrName, builder.getUnitAttr());
    buffers.try_emplace(cosine, buffer);
  }
  mlir::Value zero = mlir::arith::ConstantIndexOp::create(hostBuilder, loc, 0);
  mlir::Value end =
      mlir::arith::ConstantIndexOp::create(hostBuilder, loc, domain->extent);
  mlir::Value one = mlir::arith::ConstantIndexOp::create(hostBuilder, loc, 1);
  auto stage = mlir::scf::ForOp::create(hostBuilder, loc, zero, end, one);
  mlir::OpBuilder stageBuilder(stage.getBody()->getTerminator());
  mlir::Value induction = stage.getInductionVar();
  if (!domain->induction.getType().isIndex())
    induction = mlir::arith::IndexCastOp::create(
        stageBuilder, loc, domain->induction.getType(), induction);
  mapping.map(domain->induction, induction);
  for (mlir::Operation *operation : slice) {
    auto *clone = stageBuilder.clone(*operation, mapping);
    if (auto cosine = llvm::dyn_cast<mlir::math::CosOp>(clone)) {
      cosine->setDiscardableAttr(kSpecialMathAccuracyAttrName, exact);
      auto address = stageElementAddress(stageBuilder, cosine.getLoc(),
                                         buffers.lookup(operation),
                                         cosine.getType(), induction);
      mlir::LLVM::StoreOp::create(stageBuilder, cosine.getLoc(), cosine,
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

  for (auto cosine : cosines) {
    mlir::BlockArgument argument;
    appendStageBuffer(launch, thread, spatial, buffers.lookup(cosine),
                      cosine.getType().getIntOrFloatBitWidth() / 8, argument);
    mlir::OpBuilder graphBuilder(cosine);
    auto address = stageElementAddress(graphBuilder, cosine.getLoc(), argument,
                                       cosine.getType(), domain->induction);
    auto load = mlir::LLVM::LoadOp::create(graphBuilder, cosine.getLoc(),
                                           cosine.getType(), address);
    if (getExplicitFixedAddressIndexWidth(prepared.module.get()))
      load->setAttr(rootRelativeAddressAttrName, builder.getUnitAttr());
    cosine.replaceAllUsesWith(load.getResult());
  }
  for (mlir::Operation *operation : llvm::reverse(slice.getArrayRef()))
    if (operation->use_empty())
      operation->erase();
  return llvm::Error::success();
}

} // namespace loom::frontend::detail
