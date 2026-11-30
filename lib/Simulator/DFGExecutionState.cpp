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

llvm::Expected<std::optional<std::int64_t>>
resolveViewIndex(mlir::OpOperand &input, SimulatorState &state,
                 llvm::StringRef operand) {
  mlir::Value value = input.get();
  auto width = resolvedTokenTypeBitWidth(value.getType(), state.graphScope);
  if (!width)
    return width.takeError();
  llvm::APInt bits;
  if (mlir::matchPattern(value, mlir::m_ConstantInt(&bits))) {
    if (!bits.isIntN(*width) && !bits.isSignedIntN(*width))
      return llvm::createStringError(
          std::errc::invalid_argument,
          "memref.view %s is not representable at the graph index width",
          operand.str().c_str());
    bits = bits.sextOrTrunc(*width);
  } else {
    const Token *token = nullptr;
    if (value.getDefiningOp<dataflow::ConstantOp>()) {
      const TokenQueue &queue = channelQueue(state, input);
      if (queue.empty())
        return std::nullopt;
      token = &queue.front();
    } else {
      auto argument = llvm::dyn_cast<mlir::BlockArgument>(value);
      auto graph = llvm::cast<dataflow::GraphOp>(state.graphScope);
      auto observed = state.observedOutputs.find(value);
      if (!argument || argument.getOwner() != &graph.getBody().front() ||
          argument.getArgNumber() == 0 ||
          graph.getInputPortKind(argument.getArgNumber() - 1) !=
              dataflow::GraphPortKind::Value ||
          observed == state.observedOutputs.end() ||
          observed->second.size() != 1)
        return llvm::createStringError(
            std::errc::not_supported,
            "memref.view %s is not an exact-one launch value or constant",
            operand.str().c_str());
      token = &observed->second.front();
    }
    if (token->kind != TokenKind::Integer ||
        token->valueState != PrimitiveValueState::Defined)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "memref.view %s is not a defined integer", operand.str().c_str());
    auto index = indexTokenBitPattern(*token, *width);
    if (!index)
      return index.takeError();
    bits = std::move(*index);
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
  return std::optional<std::int64_t>(bits.getSExtValue());
}

llvm::Expected<bool> applyMemrefView(mlir::memref::ViewOp op,
                                     SimulatorState &state, MemoryView &view) {
  auto resolvedShift =
      resolveViewIndex(op.getByteShiftMutable(), state, "byte shift");
  if (!resolvedShift)
    return resolvedShift.takeError();
  if (!*resolvedShift)
    return false;
  const std::int64_t shift = **resolvedShift;
  if (view.byteOffset < 0 ||
      view.byteOffset > std::numeric_limits<std::int64_t>::max() - shift)
    return llvm::createStringError(
        std::errc::value_too_large,
        "memref.view byte offset exceeds the signed runtime domain");
  const auto base = static_cast<std::uint64_t>(view.byteOffset);
  const auto offset = static_cast<std::uint64_t>(view.byteOffset + shift);
  const std::uint64_t backingBytes = view.memory->bytes.size();
  if (offset > backingBytes)
    return llvm::createStringError(std::errc::invalid_argument,
                                   "memref.view starts outside its storage");

  const mlir::MemRefType sourceType = op.getSource().getType();
  std::uint64_t availableBytes = backingBytes - base;
  if (view.byteCount)
    availableBytes = std::min(availableBytes, *view.byteCount);
  if (!sourceType.isDynamicDim(0))
    availableBytes = std::min(
        availableBytes, static_cast<std::uint64_t>(sourceType.getDimSize(0)));
  if (static_cast<std::uint64_t>(shift) > availableBytes)
    return llvm::createStringError(std::errc::invalid_argument,
                                   "memref.view starts outside its source");
  availableBytes -= static_cast<std::uint64_t>(shift);

  auto elementBytes = byteSizeOfType(op.getType().getElementType(),
                                      state.graphScope);
  if (!elementBytes)
    return elementBytes.takeError();
  // Continue resolving extents after a zero dimension so every dynamic
  // operand is validated. A zero extent requires no storage.
  llvm::SmallVector<std::uint64_t> extents;
  auto dynamic = op.getSizesMutable().begin();
  for (std::int64_t dimension : op.getType().getShape()) {
    if (mlir::ShapedType::isDynamic(dimension)) {
      auto extent = resolveViewIndex(*dynamic++, state, "dynamic extent");
      if (!extent)
        return extent.takeError();
      if (!*extent)
        return false;
      dimension = **extent;
    }
    extents.push_back(static_cast<std::uint64_t>(dimension));
  }
  std::uint64_t bytes = 0;
  if (!llvm::is_contained(extents, 0)) {
    bytes = static_cast<std::uint64_t>(*elementBytes);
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
  view.byteCount = bytes;
  return true;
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

llvm::Error initializeMemoryAliases(mlir::Block &entry, SimulatorState &state) {
  for (mlir::Operation &op : entry.getOperations())
    if (mlir::isa<mlir::memref::CastOp, mlir::memref::ViewOp>(op))
      state.pendingMemoryAliases.push_back(&op);
  return propagateMemoryAliases(state);
}

llvm::Error propagateMemoryAliases(SimulatorState &state) {
  // Graph-region aliases can precede their sources in textual order.
  std::size_t previousCount;
  do {
    previousCount = state.pendingMemoryAliases.size();
    std::size_t pending = 0;
    for (mlir::Operation *op : state.pendingMemoryAliases) {
      auto viewOp = llvm::dyn_cast<mlir::memref::ViewOp>(op);
      mlir::Value source =
          viewOp ? viewOp.getSource()
                 : llvm::cast<mlir::memref::CastOp>(op).getSource();
      mlir::Value target = op->getResult(0);
      auto targetMemref = mlir::cast<mlir::MemRefType>(target.getType());

      auto sourceView = state.memoryViews.find(source);
      if (sourceView == state.memoryViews.end()) {
        if (auto memory = state.memories.find(source);
            memory != state.memories.end()) {
          sourceView =
              state.memoryViews
                  .try_emplace(source,
                               MemoryView{memory->second, source, 0, {}})
                  .first;
        } else if (auto fixture = state.rawMemoryFixtures.find(source);
                   fixture != state.rawMemoryFixtures.end()) {
          auto memory = materializeMemory(state, source, fixture->second.values,
                                          targetMemref.getElementType());
          if (!memory)
            return memory.takeError();
          sourceView =
              state.memoryViews
                  .try_emplace(source,
                               MemoryView{*memory, source,
                                          fixture->second.byteOffset,
                                          targetMemref.getElementType()})
                  .first;
        } else {
          state.pendingMemoryAliases[pending++] = op;
          continue;
        }
      }

      MemoryView view = sourceView->second;
      if (viewOp) {
        auto applied = applyMemrefView(viewOp, state, view);
        if (!applied)
          return applied.takeError();
        if (!*applied) {
          state.pendingMemoryAliases[pending++] = op;
          continue;
        }
      }
      view.elementType = targetMemref.getElementType();
      if (!sourceView->second.elementType)
        sourceView->second.elementType = view.elementType;
      else if (sourceView->second.elementType != view.elementType)
        sourceView->second.elementType = {};
      state.memories[target] = view.memory;
      state.memoryViews[target] = view;
      state.memoryRootIds.try_emplace(target, view.memory->logicalRootId);
      for (mlir::OpOperand &use : target.getUses()) {
        auto channel = state.execution->channelOrdinals.find(&use);
        if (channel != state.execution->channelOrdinals.end())
          scheduleActor(state,
                        state.channelSlots[channel->second].ownerActorOrdinal);
      }
    }
    state.pendingMemoryAliases.resize(pending);
  } while (!state.pendingMemoryAliases.empty() &&
           state.pendingMemoryAliases.size() < previousCount);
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
  return initializeMemoryAliases(entry, state);
}

} // namespace LLVM_LIBRARY_VISIBILITY_NAMESPACE detail
} // namespace loom::sim
