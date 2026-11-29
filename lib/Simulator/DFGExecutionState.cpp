#include "DFGSimulatorInternal.h"
#include "SimulationWireInternal.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"

#include <limits>
#include <system_error>
#include <utility>

namespace loom::sim {
namespace LLVM_LIBRARY_VISIBILITY_NAMESPACE detail {
namespace {

llvm::Expected<std::int64_t>
resolveViewIndex(mlir::Value value, const SimulatorState &state,
                 llvm::StringRef operand) {
  llvm::APInt bits;
  bool isConstant = mlir::matchPattern(value, mlir::m_ConstantInt(&bits));
  if (auto constant = value.getDefiningOp<dataflow::ConstantOp>()) {
    // The trigger controls emission, while the actor schema fixes the value.
    if (auto attr = llvm::dyn_cast<mlir::IntegerAttr>(constant.getConstValue())) {
      bits = attr.getValue();
      isConstant = true;
    }
  }
  if (isConstant) {
    auto width = resolvedTokenTypeBitWidth(value.getType(), state.graphScope);
    if (!width)
      return width.takeError();
    if (!bits.isIntN(*width) && !bits.isSignedIntN(*width))
      return llvm::createStringError(
          std::errc::invalid_argument,
          "memref.view %s is not representable at the graph index width",
          operand.str().c_str());
    bits = bits.sextOrTrunc(*width);
  } else {
    auto argument = llvm::dyn_cast<mlir::BlockArgument>(value);
    auto graph = llvm::cast<dataflow::GraphOp>(state.graphScope);
    auto observed = state.observedOutputs.find(value);
    if (!argument || argument.getOwner() != &graph.getBody().front() ||
        argument.getArgNumber() == 0 ||
        graph.getInputPortKind(argument.getArgNumber() - 1) !=
            dataflow::GraphPortKind::Value ||
        observed == state.observedOutputs.end() || observed->second.size() != 1)
      return llvm::createStringError(
          std::errc::not_supported,
          "memref.view %s is not an exact-one launch value",
          operand.str().c_str());
    const Token &token = observed->second.front();
    if (token.kind != TokenKind::Integer ||
        token.valueState != PrimitiveValueState::Defined ||
        !token.hasExactBitPattern())
      return llvm::createStringError(
          std::errc::invalid_argument,
          "memref.view %s is not a defined integer", operand.str().c_str());
    bits = token.exactBitPattern();
  }
  if (bits.isNegative())
    return llvm::createStringError(std::errc::invalid_argument,
                                   "memref.view %s is negative",
                                   operand.str().c_str());
  if (!bits.isSignedIntN(64))
    return llvm::createStringError(
        std::errc::value_too_large,
        "memref.view %s exceeds the signed runtime domain",
        operand.str().c_str());
  return bits.getSExtValue();
}

llvm::Error applyMemrefView(mlir::memref::ViewOp op, const SimulatorState &state,
                            MemoryView &view) {
  auto shift = resolveViewIndex(op.getByteShift(), state, "byte shift");
  if (!shift)
    return shift.takeError();
  if (view.byteOffset < 0 ||
      view.byteOffset > std::numeric_limits<std::int64_t>::max() - *shift)
    return llvm::createStringError(
        std::errc::value_too_large,
        "memref.view byte offset exceeds the signed runtime domain");
  const auto base = static_cast<std::uint64_t>(view.byteOffset);
  const auto offset = static_cast<std::uint64_t>(view.byteOffset + *shift);
  const std::uint64_t backingBytes = view.memory->bytes.size();
  if (offset > backingBytes)
    return llvm::createStringError(std::errc::invalid_argument,
                                   "memref.view starts outside its storage");

  const mlir::MemRefType sourceType = op.getSource().getType();
  std::uint64_t availableBytes = backingBytes - base;
  if (!sourceType.isDynamicDim(0))
    availableBytes = std::min(
        availableBytes, static_cast<std::uint64_t>(sourceType.getDimSize(0)));
  if (static_cast<std::uint64_t>(*shift) > availableBytes)
    return llvm::createStringError(std::errc::invalid_argument,
                                   "memref.view starts outside its source");
  availableBytes -= static_cast<std::uint64_t>(*shift);

  auto elementBytes = byteSizeOfType(op.getType().getElementType(),
                                      state.graphScope);
  if (!elementBytes)
    return elementBytes.takeError();
  // Continue resolving extents after a zero dimension so every dynamic
  // operand is validated. A zero extent requires no storage.
  llvm::SmallVector<std::uint64_t> extents;
  auto dynamic = op.getSizes().begin();
  for (std::int64_t dimension : op.getType().getShape()) {
    if (mlir::ShapedType::isDynamic(dimension)) {
      auto extent = resolveViewIndex(*dynamic++, state, "dynamic extent");
      if (!extent)
        return extent.takeError();
      dimension = *extent;
    }
    extents.push_back(static_cast<std::uint64_t>(dimension));
  }
  if (!llvm::is_contained(extents, 0)) {
    std::uint64_t bytes = static_cast<std::uint64_t>(*elementBytes);
    for (std::uint64_t extent : extents) {
      if (bytes > availableBytes / extent)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "memref.view extent exceeds its source storage");
      bytes *= extent;
    }
    if (bytes > availableBytes)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "memref.view extent exceeds its source storage");
  }
  view.byteOffset = static_cast<std::int64_t>(offset);
  return llvm::Error::success();
}

llvm::Expected<std::size_t> allocationElementCount(mlir::memref::AllocOp alloc,
                                                   SimulatorState &state) {
  mlir::MemRefType type = alloc.getType();
  mlir::ValueRange dynamicSizes = alloc.getDynamicSizes();
  std::uint64_t count = 1;
  unsigned dynamicIndex = 0;
  for (unsigned dimension = 0; dimension < type.getRank(); ++dimension) {
    std::uint64_t extent = 0;
    if (type.isDynamicDim(dimension)) {
      if (dynamicIndex == dynamicSizes.size())
        return llvm::createStringError(
            std::errc::invalid_argument,
            "memref.alloc has fewer dynamic extents than its result type");
      auto observed = state.observedOutputs.find(dynamicSizes[dynamicIndex++]);
      if (observed == state.observedOutputs.end() ||
          observed->second.size() != 1 ||
          observed->second.front().kind != TokenKind::Integer)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "memref.alloc dynamic extent is not an exact-one launch value");
      const std::int64_t dynamicExtent = integerToken(observed->second.front());
      if (dynamicExtent < 0)
        return llvm::createStringError(
            std::errc::invalid_argument,
            "memref.alloc dynamic extent is negative");
      extent = static_cast<std::uint64_t>(dynamicExtent);
    } else {
      extent = static_cast<std::uint64_t>(type.getDimSize(dimension));
    }
    if (extent != 0 && count > std::numeric_limits<std::size_t>::max() / extent)
      return llvm::createStringError(std::errc::value_too_large,
                                     "memref.alloc is too large for DFG-sim");
    count *= extent;
  }
  if (dynamicIndex != dynamicSizes.size())
    return llvm::createStringError(
        std::errc::invalid_argument,
        "memref.alloc has more dynamic extents than its result type");
  if (count > std::numeric_limits<unsigned>::max())
    return llvm::createStringError(std::errc::value_too_large,
                                   "memref.alloc is too large for DFG-sim");
  return static_cast<std::size_t>(count);
}

} // namespace

void initializeRunState(SimulatorState &state,
                        const PreparedGraphExecution &execution) {
  state.execution = &execution;
  state.channelSlots.reserve(execution.channels.size());
  for (const PreparedGraphExecution::Channel &channel : execution.channels)
    state.channelSlots.push_back(
        ChannelSlot{channel.operand, channel.ownerActorOrdinal, {}, {}});
  state.nextActorCandidates.resize(execution.actorPlans.size(), true);
  state.plainMemoryCandidates = execution.initialPlainMemoryCandidates;
}

llvm::Error initializeFreshMemoryRoots(mlir::Block &entry,
                                       SimulatorState &state) {
  for (mlir::Operation &op : entry.getOperations()) {
    auto alloc = llvm::dyn_cast<mlir::memref::AllocOp>(op);
    if (!alloc)
      continue;
    if (state.memories.contains(alloc.getResult()))
      return llvm::createStringError(std::errc::invalid_argument,
                                     "memref.alloc root is repeated");
    auto countOrErr = allocationElementCount(alloc, state);
    if (!countOrErr)
      return countOrErr.takeError();
    auto zeroOrErr = zeroToken(alloc.getType().getElementType());
    if (!zeroOrErr)
      return zeroOrErr.takeError();
    auto elementBytes = encodeMemoryElement(
        *zeroOrErr, alloc.getType().getElementType(), state.graphScope);
    if (!elementBytes)
      return elementBytes.takeError();
    if (*countOrErr >
        std::numeric_limits<std::size_t>::max() / elementBytes->size())
      return llvm::createStringError(std::errc::value_too_large,
                                     "memref.alloc is too large for DFG-sim");
    llvm::SmallVector<SemanticMemoryByte> bytes;
    bytes.reserve(*countOrErr * elementBytes->size());
    for (std::size_t index = 0; index < *countOrErr; ++index)
      bytes.append(elementBytes->begin(), elementBytes->end());
    auto [rootIt, inserted] = state.memoryRootIds.try_emplace(
        alloc.getResult(), state.nextMemoryRootId);
    if (inserted)
      ++state.nextMemoryRootId;
    const std::size_t totalBytes = *countOrErr * elementBytes->size();
    if (totalBytes > std::numeric_limits<unsigned>::max())
      return llvm::createStringError(std::errc::value_too_large,
                                     "memref.alloc is too large for DFG-sim");
    auto memory = std::make_shared<MemoryValue>(
        MemoryValue{rootIt->second,
                    std::move(bytes),
                    llvm::SmallBitVector(static_cast<unsigned>(totalBytes),
                                         /*t=*/false),
                    {}});
    state.memories[alloc.getResult()] = memory;
    state.memoryViews[alloc.getResult()] = MemoryView{
        memory, alloc.getResult(), 0, alloc.getType().getElementType()};
  }
  return llvm::Error::success();
}

llvm::Error propagateMemoryAliases(mlir::Block &entry, SimulatorState &state) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (mlir::Operation &op : entry.getOperations()) {
      mlir::Value source;
      mlir::Value target;
      auto memrefView = llvm::dyn_cast<mlir::memref::ViewOp>(op);
      if (auto cast = llvm::dyn_cast<mlir::memref::CastOp>(op)) {
        source = cast.getSource();
        target = cast.getDest();
      } else if (memrefView) {
        source = memrefView.getSource();
        target = memrefView.getResult();
      } else {
        continue;
      }
      if (auto rootIt = state.memoryRootIds.find(source);
          rootIt != state.memoryRootIds.end())
        state.memoryRootIds.try_emplace(target, rootIt->second);
      if (state.memoryViews.contains(target))
        continue;
      auto viewIt = state.memoryViews.find(source);
      if (viewIt != state.memoryViews.end()) {
        MemoryView view = viewIt->second;
        auto targetMemref = mlir::dyn_cast<mlir::MemRefType>(target.getType());
        if (memrefView)
          if (llvm::Error error = applyMemrefView(memrefView, state, view))
            return error;
        if (targetMemref) {
          view.elementType = targetMemref.getElementType();
          MemoryView &sourceView = viewIt->second;
          if (!sourceView.elementType)
            sourceView.elementType = view.elementType;
          else if (sourceView.elementType != view.elementType)
            sourceView.elementType = {};
        }
        state.memories[target] = view.memory;
        state.memoryViews[target] = view;
        state.memoryRootIds.try_emplace(target, view.memory->logicalRootId);
        changed = true;
        continue;
      }
      auto memoryIt = state.memories.find(source);
      if (memoryIt != state.memories.end()) {
        auto targetMemref = mlir::dyn_cast<mlir::MemRefType>(target.getType());
        MemoryView view{memoryIt->second, source, 0,
                        targetMemref ? targetMemref.getElementType()
                                     : mlir::Type{}};
        if (memrefView)
          if (llvm::Error error = applyMemrefView(memrefView, state, view))
            return error;
        state.memoryRootIds.try_emplace(target,
                                        memoryIt->second->logicalRootId);
        state.memories[target] = memoryIt->second;
        state.memoryViews[target] = view;
        changed = true;
        continue;
      }
      auto rawIt = state.rawMemoryFixtures.find(source);
      auto targetMemref = mlir::dyn_cast<mlir::MemRefType>(target.getType());
      if (rawIt == state.rawMemoryFixtures.end() || !targetMemref)
        continue;
      auto memoryOrErr = materializeMemory(state, source, rawIt->second.values,
                                           targetMemref.getElementType());
      if (!memoryOrErr)
        return memoryOrErr.takeError();
      auto memory = *memoryOrErr;
      MemoryView view{memory, source, rawIt->second.byteOffset,
                      targetMemref.getElementType()};
      state.memories[source] = memory;
      state.memoryViews[source] = view;
      if (memrefView)
        if (llvm::Error error = applyMemrefView(memrefView, state, view))
          return error;
      state.memories[target] = memory;
      state.memoryViews[target] = view;
      state.memoryRootIds.try_emplace(target, memory->logicalRootId);
      state.rawMemoryFixtures[target] = rawIt->second;
      changed = true;
    }
  }
  return llvm::Error::success();
}

llvm::Error initializeTypedGraphExecutionState(
    SimulatorState &state, const PreparedGraphExecution &execution,
    dataflow::GraphOp graph, const CanonicalSimulationWorkload &workload,
    const CanonicalSimulationRuntimeInput &runtimeInput,
    const ResolvedLaunchContext &context) {
  state.graphScope = graph.getOperation();
  initializeRunState(state, execution);
  seedBlockArgument(state, graph.getStart(), noneToken());
  if (llvm::Error error =
          seedTypedDfgInputs(state, graph, workload, runtimeInput, context))
    return error;
  mlir::Block &entry = graph.getBody().front();
  if (llvm::Error error = initializeFreshMemoryRoots(entry, state))
    return error;
  return propagateMemoryAliases(entry, state);
}

} // namespace LLVM_LIBRARY_VISIBILITY_NAMESPACE detail
} // namespace loom::sim
