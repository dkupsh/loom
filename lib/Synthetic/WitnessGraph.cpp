#include "WitnessGraph.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"

namespace loom::synthetic::detail {

using namespace mlir;
using namespace mlir::arith;
using namespace dataflow;

bool isCompute(Operation *op) {
  return op &&
         isCanonicalDataflowActor(op, CanonicalDataflowActorKind::Compute) &&
         op->getNumOperands() && op->getNumResults() == 1 &&
         !isa<LLVM::GEPOp, IndexCastOp, IndexCastUIOp, ExtSIOp, ExtUIOp,
              TruncIOp>(op) &&
         !isa<IndexType, LLVM::LLVMPointerType>(op->getResult(0).getType());
}

bool isAdd(Operation *op) { return isa_and_nonnull<AddIOp, AddFOp>(op); }
bool isSub(Operation *op) { return isa_and_nonnull<SubIOp, SubFOp>(op); }
bool isMultiply(Operation *op) { return isa_and_nonnull<MulIOp, MulFOp>(op); }

Value forwardedOperand(Value value) {
  auto result = dyn_cast<OpResult>(value);
  if (!result)
    return {};
  Operation *op = result.getOwner();
  if (auto sync = dyn_cast<SyncOp>(op))
    return sync.getInputs()[result.getResultNumber()];
  if (auto gate = dyn_cast<GateOp>(op))
    return value == gate.getAfterValue() ? gate.getBeforeValue() : Value{};
  if (auto invariant = dyn_cast<InvariantOp>(op))
    return invariant.getInit();
  if (auto demux = dyn_cast<DemuxOp>(op))
    return demux.getInput();
  return {};
}

namespace {

enum class ForwardingKind { Transfer, Literal };

Value traceForwarding(const WitnessGraph &graph, Value value, Path &support,
                      ForwardingKind kind) {
  llvm::DenseSet<Value> seen;
  while (value && seen.insert(value).second) {
    Operation *op = value.getDefiningOp();
    if (kind == ForwardingKind::Transfer && isa_and_nonnull<InvariantOp>(op))
      return value;
    Value forwarded = forwardedOperand(value);
    if (!forwarded)
      return value;
    if (!graph.owns(op))
      return {};
    support.push_back(op);
    value = forwarded;
  }
  return {};
}

std::optional<int64_t> directIntegerLiteral(Value value) {
  if (auto c = value.getDefiningOp<dataflow::ConstantOp>()) {
    if (auto integer = dyn_cast<IntegerAttr>(c.getConstValue()))
      if (integer.getValue().isSignedIntN(64))
        return integer.getValue().getSExtValue();
    return std::nullopt;
  }
  APInt integer;
  if (matchPattern(value, m_ConstantInt(&integer)) && integer.isSignedIntN(64))
    return integer.getSExtValue();
  return std::nullopt;
}

} // namespace

Value traceTransfers(const WitnessGraph &graph, Value value, Path &support) {
  return traceForwarding(graph, value, support, ForwardingKind::Transfer);
}

std::optional<int64_t> forwardedIntegerLiteral(const WitnessGraph &graph,
                                               Value value, Path &support) {
  value = traceForwarding(graph, value, support, ForwardingKind::Literal);
  return value ? directIntegerLiteral(value) : std::nullopt;
}

std::optional<Path> findPath(const WitnessGraph &graph, Value from,
                             llvm::function_ref<bool(Value)> match,
                             PathKind kind) {
  llvm::DenseSet<Value> seen;
  llvm::DenseMap<Value, Value> next;
  llvm::SmallVector<Value> queue;
  if (from) {
    queue.push_back(from);
    seen.insert(from);
  }
  for (std::size_t index = 0; index < queue.size(); ++index) {
    Value current = queue[index];
    Operation *op = graph.producer(current);
    if ((!current.getDefiningOp() || op) && match(current)) {
      Path path;
      for (Value value = current; value; value = next.lookup(value))
        if (Operation *step = graph.producer(value))
          path.push_back(step);
      return path;
    }
    if (!op)
      continue;
    auto enqueue = [&](Value operand) {
      if (seen.insert(operand).second) {
        next[operand] = current;
        queue.push_back(operand);
      }
    };
    if (kind == PathKind::Payload) {
      if (auto forwarded = forwardedOperand(current)) {
        enqueue(forwarded);
        continue;
      }
      if (auto mux = dyn_cast<MuxOp>(op)) {
        for (Value input : mux.getInputs())
          enqueue(input);
        continue;
      }
      if (isa<LoadOp, StreamOp, CarryOp, dataflow::ConstantOp>(op) ||
          isa<NoneType>(current.getType()))
        continue;
    }
    for (Value operand : op->getOperands())
      if (kind == PathKind::Protocol ||
          !isa<NoneType, MemRefType>(operand.getType()))
        enqueue(operand);
  }
  return std::nullopt;
}

std::optional<int64_t> integerLiteral(Value value) {
  llvm::DenseSet<Value> seen;
  while (value && seen.insert(value).second) {
    if (auto literal = directIntegerLiteral(value))
      return literal;
    value = forwardedOperand(value);
  }
  return std::nullopt;
}

std::optional<int64_t> staticTripCount(StreamOp stream) {
  auto init = integerLiteral(stream.getInit());
  auto limit = integerLiteral(stream.getLimit());
  auto step = integerLiteral(stream.getStep());
  if (!init || !limit || !step || *step <= 0)
    return std::nullopt;
  int64_t difference;
  if (stream.getStepKind() == StreamStepKind::Add &&
      stream.getPredicate() == CmpIPredicate::slt &&
      !llvm::SubOverflow(*limit, *init, difference) && difference >= 0)
    return difference / *step + (difference % *step != 0);
  if (stream.getStepKind() == StreamStepKind::Sub &&
      stream.getPredicate() == CmpIPredicate::sgt &&
      !llvm::SubOverflow(*init, *limit, difference) && difference >= 0)
    return difference / *step + (difference % *step != 0);
  return std::nullopt;
}

} // namespace loom::synthetic::detail
