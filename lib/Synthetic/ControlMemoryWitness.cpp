#include "WitnessGraph.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

namespace loom::synthetic::detail {
namespace {

using namespace mlir;
using namespace mlir::arith;
using namespace dataflow;

bool isLoadData(Value value) {
  auto load = value.getDefiningOp<LoadOp>();
  return load && value == load.getData();
}

bool isDecision(Value v) {
  return v.getDefiningOp<SelectOp>() || v.getDefiningOp<MuxOp>();
}

std::optional<Path> loadToValue(const WitnessGraph &graph, Value value) {
  return findPath(graph, value, isLoadData);
}

struct DynamicLoop {
  Value phase;
  Path proof;
};

SmallVector<DynamicLoop> dynamicLoops(const WitnessGraph &graph) {
  SmallVector<DynamicLoop> loops;
  llvm::DenseSet<Value> seen;
  for (Operation *op : graph.actors) {
    if (auto stream = dyn_cast<StreamOp>(op)) {
      // An inability to evaluate the bound is not evidence of a dynamic
      // loop. Require an actual dependency on a data input or loaded value.
      auto dynamicBound = findPath(graph, stream.getLimit(), [](Value value) {
        return isa<BlockArgument>(value) || isLoadData(value);
      });
      if (dynamicBound && !integerLiteral(stream.getLimit())) {
        dynamicBound->push_back(stream);
        loops.push_back({stream.getPhase(), std::move(*dynamicBound)});
      }
      continue;
    }
    auto carry = dyn_cast<CarryOp>(op);
    if (!carry || !isa<NoneType>(carry.getOutput().getType()) ||
        seen.contains(carry.getCond()))
      continue;
    auto feedback = findPath(
        graph, carry.getCarry(),
        [&](Value value) { return value == carry.getOutput(); },
        PathKind::Protocol);
    if (!feedback)
      continue;
    auto conditional = loadToValue(graph, carry.getCond());
    if (!conditional) {
      // A loop exit may inspect an updated recurrence. Follow the data
      // carries, without following control or physical access-order tokens.
      for (Operation *candidate : graph.actors) {
        auto state = dyn_cast<CarryOp>(candidate);
        if (!state || state.getCond() != carry.getCond() ||
            isa<NoneType>(state.getOutput().getType()))
          continue;
        conditional = findPath(graph, carry.getCond(), [&](Value value) {
          return value == state.getOutput();
        });
        auto loadedUpdate = loadToValue(graph, state.getCarry());
        auto loadedInit = loadToValue(graph, state.getInit());
        if (conditional && (loadedUpdate || loadedInit)) {
          llvm::append_range(*conditional,
                             loadedUpdate ? *loadedUpdate : *loadedInit);
          break;
        }
        conditional.reset();
      }
    }
    if (!conditional)
      continue;
    seen.insert(carry.getCond());
    llvm::append_range(*conditional, *feedback);
    loops.push_back({carry.getCond(), std::move(*conditional)});
  }
  return loops;
}

struct LinearAddress {
  Value base;
  Value induction;
  std::int64_t scale = 0;
  std::int64_t offset = 0;
  Path proof;
};

std::optional<LinearAddress> matchLinearAddress(const WitnessGraph &graph,
                                                Value value, Value induction,
                                                Path &trail) {
  if (value == induction)
    return LinearAddress{{}, value, 1, 0, {}};
  if (auto literal = integerLiteral(value))
    return LinearAddress{{}, {}, 0, *literal, {}};
  if (isa<BlockArgument>(value) && isa<LLVM::LLVMPointerType>(value.getType()))
    return LinearAddress{value, {}, 0, 0, {}};
  Operation *op = graph.producer(value);
  if (!op || llvm::is_contained(trail, op))
    return std::nullopt;
  trail.push_back(op);
  auto pop = llvm::scope_exit([&] { trail.pop_back(); });

  auto scaleBy = [](LinearAddress &form, std::int64_t multiplier) {
    return !llvm::MulOverflow(form.scale, multiplier, form.scale) &&
           !llvm::MulOverflow(form.offset, multiplier, form.offset);
  };
  auto combine = [&](Value left, Value right,
                     std::int64_t multiplier) -> std::optional<LinearAddress> {
    auto a = matchLinearAddress(graph, left, induction, trail);
    auto b = matchLinearAddress(graph, right, induction, trail);
    if (!a || !b || b->base || !scaleBy(*b, multiplier) ||
        llvm::AddOverflow(a->scale, b->scale, a->scale) ||
        llvm::AddOverflow(a->offset, b->offset, a->offset))
      return std::nullopt;
    if (b->induction)
      a->induction = b->induction;
    llvm::append_range(a->proof, b->proof);
    return a;
  };

  std::optional<LinearAddress> result;
  if (auto forwarded = forwardedOperand(value)) {
    result = matchLinearAddress(graph, forwarded, induction, trail);
  } else if (isa<IndexCastOp, IndexCastUIOp, ExtSIOp, ExtUIOp>(op)) {
    result = matchLinearAddress(graph, op->getOperand(0), induction, trail);
  } else if (isAdd(op) || isSub(op)) {
    result = combine(op->getOperand(0), op->getOperand(1), isAdd(op) ? 1 : -1);
  } else if (auto shift = dyn_cast<ShLIOp>(op)) {
    auto count = integerLiteral(shift.getRhs());
    if (count && *count >= 0 && *count < 63) {
      result = matchLinearAddress(graph, shift.getLhs(), induction, trail);
      if (result &&
          (result->base || !scaleBy(*result, std::int64_t{1} << *count)))
        result.reset();
    }
  } else if (auto mul = dyn_cast<MulIOp>(op)) {
    auto factor = integerLiteral(mul.getRhs());
    Value varying = mul.getLhs();
    if (!factor) {
      factor = integerLiteral(mul.getLhs());
      varying = mul.getRhs();
    }
    if (factor) {
      result = matchLinearAddress(graph, varying, induction, trail);
      if (result && (result->base || !scaleBy(*result, *factor)))
        result.reset();
    }
  } else if (auto gep = dyn_cast<LLVM::GEPOp>(op)) {
    auto offsets = gep.getRawConstantIndices();
    if (offsets.size() != 1)
      return std::nullopt;
    auto bytes = DataLayout::closest(op).getTypeSize(gep.getElemType());
    if (bytes.isScalable() || bytes.getFixedValue() > INT64_MAX)
      return std::nullopt;
    auto scale = static_cast<std::int64_t>(bytes.getFixedValue());
    if (offsets.front() == LLVM::GEPOp::kDynamicIndex) {
      result = combine(gep.getBase(), gep.getDynamicIndices().front(), scale);
    } else {
      result = matchLinearAddress(graph, gep.getBase(), induction, trail);
      std::int64_t offset;
      if (result &&
          (llvm::MulOverflow(scale, static_cast<std::int64_t>(offsets.front()),
                             offset) ||
           llvm::AddOverflow(result->offset, offset, result->offset)))
        result.reset();
    }
  }
  if (result)
    result->proof.push_back(op);
  return result;
}

std::optional<LinearAddress> linearAddress(const WitnessGraph &graph,
                                           Value value, Value induction) {
  Path trail;
  return matchLinearAddress(graph, value, induction, trail);
}

struct LoopInduction {
  Value index;
  Value phase;
  std::int64_t step;
  std::int64_t iterations;
  Path proof;
};

SmallVector<LoopInduction> constantInductions(const WitnessGraph &graph) {
  SmallVector<LoopInduction> inductions;
  for (Operation *op : graph.actors) {
    if (auto stream = dyn_cast<StreamOp>(op)) {
      auto iterations = staticTripCount(stream);
      if (iterations)
        inductions.push_back(
            {stream.getIv(),
             stream.getPhase(),
             *integerLiteral(stream.getStep()) *
                 (stream.getStepKind() == StreamStepKind::Add ? 1 : -1),
             *iterations,
             {op}});
      continue;
    }
    auto carry = dyn_cast<CarryOp>(op);
    if (!carry || !isa<IntegerType, IndexType>(carry.getOutput().getType()))
      continue;
    auto compare = dyn_cast_or_null<CmpIOp>(graph.producer(carry.getCond()));
    if (!compare || compare.getPredicate() != CmpIPredicate::ne)
      continue;
    Value update = carry.getCarry();
    llvm::DenseSet<Value> seen;
    Path proof{carry, compare};
    while (auto forwarded = forwardedOperand(update)) {
      Operation *owner = graph.producer(update);
      if (!owner || !seen.insert(update).second) {
        update = {};
        break;
      }
      proof.push_back(owner);
      update = forwarded;
    }
    if (!update)
      continue;
    auto recurrence = linearAddress(graph, update, carry.getOutput());
    auto init = integerLiteral(carry.getInit());
    auto limit = compare.getLhs() == update   ? integerLiteral(compare.getRhs())
                 : compare.getRhs() == update ? integerLiteral(compare.getLhs())
                                              : std::nullopt;
    if (!recurrence || !recurrence->induction || recurrence->scale != 1 ||
        !recurrence->offset || !init || !limit)
      continue;
    std::int64_t distance;
    if (llvm::SubOverflow(*limit, *init, distance) || !distance ||
        (distance > 0) != (recurrence->offset > 0) ||
        (distance == INT64_MIN && recurrence->offset == -1) ||
        distance % recurrence->offset)
      continue;
    llvm::append_range(proof, recurrence->proof);
    inductions.push_back({carry.getOutput(), carry.getCond(),
                          recurrence->offset, distance / recurrence->offset,
                          std::move(proof)});
  }
  return inductions;
}

std::optional<std::int64_t> accessUnits(Value address, Value memory,
                                        std::int64_t displacement) {
  if (isa<IndexType>(address.getType()))
    return displacement;
  auto memref = dyn_cast<MemRefType>(memory.getType());
  if (!memref || !address.getDefiningOp())
    return std::nullopt;
  auto bytes = DataLayout::closest(address.getDefiningOp())
                   .getTypeSize(memref.getElementType());
  if (!bytes.isScalable() && bytes.getFixedValue() &&
      bytes.getFixedValue() <= INT64_MAX) {
    auto width = static_cast<std::int64_t>(bytes.getFixedValue());
    if (displacement % width == 0)
      return displacement / width;
  }
  return std::nullopt;
}

/// A unit increment in one arm and the unchanged carried value in the
/// other. The same definition covers an update lowered to two selective lanes.
std::optional<Path> predicatedIncrement(const WitnessGraph &graph,
                                        CarryOp carry) {
  auto unchanged = [&](Value value) {
    llvm::DenseSet<Value> seen;
    while (value && seen.insert(value).second) {
      if (value == carry.getOutput())
        return true;
      if (!graph.producer(value))
        return false;
      value = forwardedOperand(value);
    }
    return false;
  };
  auto plusOne = [&](Value value) {
    return findPath(graph, value, [&](Value current) {
      auto add = current.getDefiningOp<AddIOp>();
      return add &&
             ((unchanged(add.getLhs()) && integerLiteral(add.getRhs()) == 1) ||
              (unchanged(add.getRhs()) && integerLiteral(add.getLhs()) == 1));
    });
  };
  std::optional<Path> branches;
  auto selected = findPath(graph, carry.getCarry(), [&](Value value) {
    Value first, second, decision;
    if (auto select = value.getDefiningOp<SelectOp>()) {
      first = select.getTrueValue();
      second = select.getFalseValue();
      decision = select.getCondition();
    } else if (auto mux = value.getDefiningOp<MuxOp>();
               mux && mux.getInputs().size() == 2) {
      first = mux.getInputs()[0];
      second = mux.getInputs()[1];
      decision = mux.getSel();
    } else {
      return false;
    }
    auto predicate = loadToValue(graph, decision);
    if (!predicate)
      return false;
    if (auto changed = plusOne(first); unchanged(second) && changed)
      branches = std::move(changed);
    else if (auto changed = plusOne(second); unchanged(first) && changed)
      branches = std::move(changed);
    if (!branches)
      return false;
    llvm::append_range(*branches, *predicate);
    return true;
  });
  if (!selected)
    return std::nullopt;
  llvm::append_range(*selected, *branches);
  return selected;
}

Value stripForwarding(Value value) {
  llvm::DenseSet<Value> seen;
  while (value && seen.insert(value).second) {
    Value forwarded = forwardedOperand(value);
    if (!forwarded)
      return value;
    value = forwarded;
  }
  return {};
}

LLVM::GlobalOp constantArray(Value value) {
  auto address = stripForwarding(value).getDefiningOp<LLVM::AddressOfOp>();
  if (!address)
    return {};
  auto global = SymbolTable::lookupNearestSymbolFrom<LLVM::GlobalOp>(
      address, address.getGlobalNameAttr());
  return global && global.getConstant() ? global : LLVM::GlobalOp{};
}

bool reachesConstantArray(const WitnessGraph &graph, Value base,
                          unsigned entries) {
  auto matches = [entries](LLVM::GlobalOp global) {
    auto array = global ? dyn_cast<LLVM::LLVMArrayType>(global.getGlobalType())
                        : LLVM::LLVMArrayType{};
    return array && array.getNumElements() == entries;
  };
  if (matches(constantArray(base)))
    return true;
  auto argument = dyn_cast<BlockArgument>(stripForwarding(base));
  if (!argument || argument.getArgNumber() == 0)
    return false;
  auto graphOwner = dyn_cast<GraphOp>(argument.getOwner()->getParentOp());
  if (!graphOwner)
    return false;
  bool proved = false;
  for (const auto &site : graph.program.staticGraphLaunches()) {
    auto callee = graph.program.resolve(site.callee);
    if (!callee) {
      llvm::consumeError(callee.takeError());
      return false;
    }
    if (callee->op != graphOwner)
      continue;
    auto launch = cast<GraphLaunchOp>(site.op);
    auto ordinal = argument.getArgNumber() - 1;
    if (ordinal >= launch.getValueInputs().size())
      return false;
    Value actual = launch.getValueInputs()[ordinal];
    if (matches(constantArray(actual))) {
      proved = true;
      continue;
    }
    auto formal = dyn_cast<BlockArgument>(stripForwarding(actual));
    auto thread = launch->getParentOfType<ThreadOp>();
    if (!formal || !thread || formal.getOwner()->getParentOp() != thread)
      return false;
    bool oneThreadSite = false;
    for (const auto &root : graph.program.rootThreadLaunches()) {
      if (root.callee != thread)
        continue;
      auto threadLaunch = cast<ThreadLaunchOp>(root.op);
      if (formal.getArgNumber() >= threadLaunch.getBodyOperands().size() ||
          !matches(constantArray(
              threadLaunch.getBodyOperands()[formal.getArgNumber()])))
        return false;
      oneThreadSite = true;
    }
    if (!oneThreadSite)
      return false;
    proved = true;
  }
  return proved;
}

} // namespace

std::optional<Path> findWitness(const WitnessGraph &graph, PredicatedShape) {
  auto dataCondition = [&](Value predicate) {
    return findPath(graph, predicate, [](Value value) {
      return isLoadData(value) ||
             (isa<BlockArgument>(value) &&
              isa<IntegerType, FloatType>(value.getType()));
    });
  };
  for (Operation *op : graph.actors) {
    if (auto choose = dyn_cast<SelectOp>(op);
        choose && !choose.getResult().use_empty() &&
        choose.getTrueValue() != choose.getFalseValue()) {
      if (auto condition = dataCondition(choose.getCondition())) {
        condition->push_back(op);
        return condition;
      }
    }
    if (auto mux = dyn_cast<MuxOp>(op);
        mux && !mux.getOutput().use_empty() &&
        !isa<NoneType>(mux.getOutput().getType())) {
      if (auto condition = dataCondition(mux.getSel())) {
        condition->push_back(op);
        return condition;
      }
    }
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                DataDependentLoopShape) {
  auto loops = dynamicLoops(graph);
  if (!loops.empty())
    return std::move(loops.front().proof);
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                BitSerialShape request) {
  for (Operation *op : graph.actors) {
    auto bits = dyn_cast<StreamOp>(op);
    if (!bits || staticTripCount(bits) != request.bits)
      continue;
    auto outer = findPath(
        graph, bits.getInit(),
        [&](Value value) {
          auto stream = value.getDefiningOp<StreamOp>();
          return stream && stream != bits && value == stream.getPhase();
        },
        PathKind::Protocol);
    if (!outer)
      continue;
    for (Operation *candidate : graph.actors) {
      auto carry = dyn_cast<CarryOp>(candidate);
      if (!carry || carry.getCond() != bits.getPhase())
        continue;
      auto select = findPath(graph, carry.getCarry(), isDecision);
      if (!select)
        continue;
      auto predicate = isa<SelectOp>(select->front())
                           ? cast<SelectOp>(select->front()).getCondition()
                           : cast<MuxOp>(select->front()).getSel();
      auto bit = findPath(graph, predicate, [&](Value value) {
        Operation *op = graph.producer(value);
        return isa_and_nonnull<ShRUIOp, ShRSIOp, ShLIOp, AndIOp>(op);
      });
      auto bitState = findPath(graph, predicate, [&](Value value) {
        return value == bits.getIv() || value == carry.getOutput();
      });
      if (!bit || !bitState)
        continue;
      llvm::append_range(*outer, *select);
      llvm::append_range(*outer, *bit);
      llvm::append_range(*outer, *bitState);
      outer->push_back(bits);
      outer->push_back(carry);
      return outer;
    }
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                StridedShape request) {
  if (request.stride <= 1)
    return std::nullopt;
  for (Operation *op : graph.actors) {
    auto stream = dyn_cast<StreamOp>(op);
    auto step = stream ? integerLiteral(stream.getStep()) : std::nullopt;
    if (!step || *step <= 0 ||
        (stream.getStepKind() != StreamStepKind::Add &&
         stream.getStepKind() != StreamStepKind::Sub))
      continue;
    for (Operation *access : graph.actors) {
      auto load = dyn_cast<LoadOp>(access);
      auto store = dyn_cast<StoreOp>(access);
      if (!load && !store)
        continue;
      Value address = load ? load.getAddr() : store.getAddr();
      auto form = linearAddress(graph, address, stream.getIv());
      if (!form || !form->induction || form->scale <= 0)
        continue;
      std::int64_t displacement;
      if (llvm::MulOverflow(form->scale, *step, displacement) ||
          accessUnits(address, load ? load.getMem() : store.getMem(),
                      displacement) != request.stride)
        continue;
      form->proof.push_back(op);
      form->proof.push_back(access);
      return std::move(form->proof);
    }
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph, GatherShape) {
  for (Operation *op : graph.actors)
    if (auto load = dyn_cast<LoadOp>(op))
      if (auto indexed = loadToValue(graph, load.getAddr())) {
        indexed->push_back(op);
        return indexed;
      }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph, ScatterUpdateShape) {
  for (Operation *op : graph.actors) {
    auto store = dyn_cast<StoreOp>(op);
    if (!store)
      continue;
    auto index = loadToValue(graph, store.getAddr());
    if (!index)
      continue;
    for (Operation *source : graph.actors) {
      auto load = dyn_cast<LoadOp>(source);
      if (!load || load.getMem() != store.getMem() ||
          load.getAddr() != store.getAddr())
        continue;
      auto data = findPath(graph, store.getData(), [&](Value value) {
        return value == load.getData();
      });
      auto order = findPath(
          graph, store.getCtrl(),
          [&](Value value) { return value == load.getDone(); },
          PathKind::Protocol);
      if (!data || !order)
        continue;
      llvm::append_range(*index, *data);
      llvm::append_range(*index, *order);
      index->push_back(op);
      return index;
    }
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph, CompactionShape) {
  for (Operation *op : graph.actors) {
    auto carry = dyn_cast<CarryOp>(op);
    if (!carry || !isa<IntegerType, IndexType>(carry.getOutput().getType()))
      continue;
    auto update = predicatedIncrement(graph, carry);
    if (!update)
      continue;
    for (Operation *access : graph.actors)
      if (auto store = dyn_cast<StoreOp>(access))
        if (auto index = findPath(graph, store.getAddr(), [&](Value value) {
              return value == carry.getOutput();
            })) {
          llvm::append_range(*update, *index);
          update->push_back(access);
          return update;
        }
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                TableLookupShape request) {
  for (Operation *op : graph.actors) {
    auto load = dyn_cast<LoadOp>(op);
    auto gep =
        load ? load.getAddr().getDefiningOp<LLVM::GEPOp>() : LLVM::GEPOp{};
    if (!gep || !graph.owns(gep) ||
        !reachesConstantArray(graph, gep.getBase(), request.entries))
      continue;
    for (Value index : gep.getDynamicIndices()) {
      auto computed = findPath(graph, index, [&](Value value) {
        return isCompute(graph.producer(value));
      });
      if (computed && !integerLiteral(index)) {
        computed->push_back(gep);
        computed->push_back(op);
        return computed;
      }
    }
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                MemoryCarriedShape request) {
  if (!request.distance)
    return std::nullopt;
  for (const LoopInduction &loop : constantInductions(graph)) {
    if (loop.iterations <= request.distance)
      continue;
    for (Operation *write : graph.actors) {
      auto store = dyn_cast<StoreOp>(write);
      if (!store)
        continue;
      auto dst = linearAddress(graph, store.getAddr(), loop.index);
      if (!dst || !dst->induction || !dst->scale)
        continue;
      for (Operation *read : graph.actors) {
        auto load = dyn_cast<LoadOp>(read);
        if (!load || store.getMem() != load.getMem())
          continue;
        auto src = linearAddress(graph, load.getAddr(), loop.index);
        if (!src || src->base != dst->base || src->scale != dst->scale)
          continue;
        std::int64_t displacement, distance;
        if (llvm::MulOverflow(dst->scale, loop.step, displacement) ||
            (displacement > 0) !=
                (request.direction == SweepDirection::Forward) ||
            llvm::MulOverflow(displacement,
                              static_cast<std::int64_t>(request.distance),
                              displacement) ||
            llvm::SubOverflow(dst->offset, src->offset, distance) ||
            distance != displacement)
          continue;
        for (Operation *candidate : graph.actors) {
          auto carry = dyn_cast<CarryOp>(candidate);
          if (!carry || carry.getCond() != loop.phase ||
              !isa<NoneType>(carry.getOutput().getType()))
            continue;
          auto fromStore = findPath(
              graph, carry.getCarry(),
              [&](Value value) { return value == store.getDone(); },
              PathKind::Protocol);
          auto toLoad = findPath(
              graph, load.getCtrl(),
              [&](Value value) { return value == carry.getOutput(); },
              PathKind::Protocol);
          if (!fromStore || !toLoad)
            continue;
          Path support{carry, write, read};
          llvm::append_range(support, loop.proof);
          llvm::append_range(support, dst->proof);
          llvm::append_range(support, src->proof);
          llvm::append_range(support, *fromStore);
          llvm::append_range(support, *toLoad);
          return support;
        }
      }
    }
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph, WorklistShape) {
  for (auto &loop : dynamicLoops(graph))
    for (Operation *op : graph.actors) {
      auto load = dyn_cast<LoadOp>(op);
      if (!load || !isa<LLVM::LLVMPointerType>(load.getAddr().getType()))
        continue;
      auto index = findPath(graph, load.getAddr(), [&](Value value) {
        if (!isa<IntegerType, IndexType>(value.getType()))
          return false;
        auto carry = value.getDefiningOp<CarryOp>();
        auto stream = value.getDefiningOp<StreamOp>();
        return (carry && carry.getCond() == loop.phase) ||
               (stream && stream.getPhase() == loop.phase &&
                value == stream.getIv());
      });
      auto controlled = findPath(
          graph, load.getCtrl(),
          [&](Value value) { return value == loop.phase; }, PathKind::Protocol);
      if (!index || !controlled)
        continue;
      llvm::append_range(loop.proof, *index);
      llvm::append_range(loop.proof, *controlled);
      loop.proof.push_back(op);
      return std::move(loop.proof);
    }
  return std::nullopt;
}

} // namespace loom::synthetic::detail
