#include "WitnessGraph.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <limits>

namespace loom::synthetic::detail {
namespace {

using namespace mlir;
using namespace mlir::arith;
using namespace dataflow;

bool hasOperand(Operation *op, Value value) {
  return llvm::is_contained(op->getOperands(), value);
}

Path longestChain(const WitnessGraph &graph, Operation *op,
                  llvm::DenseMap<Operation *, Path> &memo) {
  if (!isCompute(op))
    return {};
  if (auto known = memo.find(op); known != memo.end())
    return known->second;
  // Combinational paths cannot go through a stateful carry.
  memo.try_emplace(op, Path{});
  Path longest;
  for (Value operand : op->getOperands()) {
    Path path = longestChain(graph, graph.producer(operand), memo);
    if (path.size() > longest.size())
      longest = std::move(path);
  }
  longest.push_back(op);
  memo[op] = longest;
  return longest;
}

// An edge means the two candidates cannot both be lanes. Solve maximum
// independent set up to the requested cardinality.
class LaneConflicts {
public:
  explicit LaneConflicts(ArrayRef<Operation *> candidates)
      : neighbors(candidates.size()) {
    llvm::DenseMap<Operation *, unsigned> indices;
    for (auto [index, op] : llvm::enumerate(candidates))
      indices.try_emplace(op, index);
    for (auto [index, op] : llvm::enumerate(candidates))
      for (Value operand : op->getOperands()) {
        auto peer = indices.find(operand.getDefiningOp());
        if (peer == indices.end() || peer->second == index ||
            llvm::is_contained(neighbors[index], peer->second))
          continue;
        neighbors[index].push_back(peer->second);
        neighbors[peer->second].push_back(index);
      }
  }

  using Lanes = SmallVector<unsigned>;

  Lanes take(unsigned count) {
    return solve(llvm::BitVector(neighbors.size(), true), count);
  }

private:
  llvm::BitVector component(const llvm::BitVector &available) const {
    llvm::BitVector visited(available.size());
    SmallVector<unsigned> queue{static_cast<unsigned>(available.find_first())};
    visited.set(queue.front());
    for (std::size_t i = 0; i < queue.size(); ++i)
      for (unsigned peer : neighbors[queue[i]])
        if (available[peer] && !visited.test(peer)) {
          visited.set(peer);
          queue.push_back(peer);
        }
    return visited;
  }

  unsigned cliqueBound(llvm::BitVector available) const {
    // Partition the conflict graph into disjoint cliques. An independent
    // set can use at most one candidate from each clique.
    unsigned count = 0;
    while (available.any()) {
      unsigned first = available.find_first();
      Lanes clique{first};
      available.reset(first);
      for (unsigned peer : neighbors[first])
        if (available[peer] && llvm::all_of(clique, [&](unsigned member) {
              return llvm::is_contained(neighbors[peer], member);
            })) {
          clique.push_back(peer);
          available.reset(peer);
        }
      ++count;
    }
    return count;
  }

  void takeLane(llvm::BitVector &available, unsigned lane) const {
    available.reset(lane);
    for (unsigned peer : neighbors[lane])
      available.reset(peer);
  }

  Lanes solve(llvm::BitVector available, unsigned count) {
    if (!count || available.none())
      return {};
    auto key = std::make_pair(available, count);
    if (auto known = memo.find(key); known != memo.end())
      return known->second;
    Lanes chosen;
    while (chosen.size() < count && available.any()) {
      unsigned pivot = available.find_first();
      unsigned highest = 0;
      bool reduced = false;
      for (unsigned lane : available.set_bits()) {
        unsigned degree = llvm::count_if(
            neighbors[lane], [&](unsigned peer) { return available[peer]; });
        // A leaf can replace its sole neighbor in any optimum that
        // excludes it. An isolated vertex can always be added.
        if (degree <= 1) {
          chosen.push_back(lane);
          takeLane(available, lane);
          reduced = true;
          break;
        }
        if (degree > highest) {
          highest = degree;
          pivot = lane;
        }
      }
      if (reduced)
        continue;

      unsigned needed = count - chosen.size();
      auto connected = component(available);
      if (connected != available) {
        auto part = solve(connected, needed);
        llvm::append_range(chosen, part);
        available.reset(connected);
        continue;
      }

      // Every optimum either contains the pivot or excludes it.
      unsigned bound = std::min(needed, cliqueBound(available));
      llvm::BitVector withPivot = available;
      takeLane(withPivot, pivot);
      auto best = solve(std::move(withPivot), bound - 1);
      best.push_back(pivot);
      available.reset(pivot);
      if (best.size() < bound && cliqueBound(available) > best.size()) {
        auto without = solve(std::move(available), bound);
        if (without.size() > best.size())
          best = std::move(without);
      }
      llvm::append_range(chosen, best);
      break;
    }
    memo.try_emplace(std::move(key), chosen);
    return chosen;
  }

  SmallVector<SmallVector<unsigned>> neighbors;
  llvm::DenseMap<std::pair<llvm::BitVector, unsigned>, Lanes> memo;
};

bool isMaximum(Operation *op) {
  return isa_and_nonnull<MaxSIOp, MaxUIOp, MaximumFOp, MaxNumFOp>(op);
}
bool isMinimum(Operation *op) {
  return isa_and_nonnull<MinSIOp, MinUIOp, MinimumFOp, MinNumFOp>(op);
}

bool isReduction(Operation *op, ReductionKind kind) {
  switch (kind) {
  case ReductionKind::Sum:
    return isAdd(op);
  case ReductionKind::Max:
  case ReductionKind::ArgMax:
    return isMaximum(op);
  case ReductionKind::Min:
    return isMinimum(op);
  }
  llvm_unreachable("unknown reduction operation");
}

SmallVector<Value, 2> reductionInputs(Operation *op, ReductionKind kind,
                                      const WitnessGraph &graph,
                                      Path &support) {
  if (isReduction(op, kind))
    return {op->getOperand(0), op->getOperand(1)};
  auto select = dyn_cast_or_null<SelectOp>(op);
  if (!select || kind == ReductionKind::Sum)
    return {};
  auto compare =
      dyn_cast_or_null<CmpIOp>(graph.producer(select.getCondition()));
  if (!compare)
    return {};
  const bool direct = compare.getLhs() == select.getTrueValue() &&
                      compare.getRhs() == select.getFalseValue();
  const bool reverse = compare.getRhs() == select.getTrueValue() &&
                       compare.getLhs() == select.getFalseValue();
  if (!direct && !reverse)
    return {};
  switch (compare.getPredicate()) {
  case CmpIPredicate::slt:
  case CmpIPredicate::sle:
  case CmpIPredicate::ult:
  case CmpIPredicate::ule:
    if (direct != (kind == ReductionKind::Min))
      return {};
    break;
  case CmpIPredicate::sgt:
  case CmpIPredicate::sge:
  case CmpIPredicate::ugt:
  case CmpIPredicate::uge:
    if (direct == (kind == ReductionKind::Min))
      return {};
    break;
  default:
    return {};
  }
  support.push_back(compare);
  return {select.getTrueValue(), select.getFalseValue()};
}

bool reductionLeaves(const WitnessGraph &graph, Value value, ReductionKind kind,
                     llvm::DenseSet<Value> &seen, llvm::DenseSet<Value> &leaves,
                     Path &support) {
  if (!seen.insert(value).second)
    return false;
  Operation *op = graph.producer(value);
  auto inputs = reductionInputs(op, kind, graph, support);
  if (inputs.empty()) {
    if ((!op && value.getDefiningOp()) || integerLiteral(value))
      return false;
    leaves.insert(value);
    if (op)
      support.push_back(op);
    return true;
  }
  support.push_back(op);
  return llvm::all_of(inputs, [&](Value operand) {
    return reductionLeaves(graph, operand, kind, seen, leaves, support);
  });
}

/// A compare of the two winning values controls the winning-index select.
/// The leaves of the index tree are constants, which LLVM can represent as an
/// extension/complement of a comparison at the first level.
bool samePair(Value a, Value b, Value x, Value y) {
  return (a == x && b == y) || (a == y && b == x);
}

// Positive means true selects the left winner, negative the right winner.
int maxComparison(CmpIPredicate predicate) {
  switch (predicate) {
  case CmpIPredicate::sgt:
  case CmpIPredicate::sge:
  case CmpIPredicate::ugt:
  case CmpIPredicate::uge:
    return 1;
  case CmpIPredicate::slt:
  case CmpIPredicate::sle:
  case CmpIPredicate::ult:
  case CmpIPredicate::ule:
    return -1;
  default:
    return 0;
  }
}

std::optional<llvm::APInt>
constantIndexForComparison(const WitnessGraph &graph, Value value,
                           Value comparison, bool outcome, Path &support) {
  if (value == comparison)
    return llvm::APInt(1, outcome);
  auto type = dyn_cast<IntegerType>(value.getType());
  if (!type)
    return std::nullopt;
  if (auto constant = integerLiteral(value))
    return llvm::APInt(type.getWidth(), *constant, true);
  Operation *op = graph.producer(value);
  if (!isa_and_nonnull<ExtUIOp, ExtSIOp, XOrIOp, OrIOp, AndIOp, AddIOp, SubIOp,
                       SelectOp>(op))
    return std::nullopt;
  auto evaluate = [&](Value operand) {
    return constantIndexForComparison(graph, operand, comparison, outcome,
                                      support);
  };
  auto lhs = evaluate(op->getOperand(0));
  if (!lhs)
    return std::nullopt;
  support.push_back(op);
  if (isa<ExtUIOp>(op))
    return lhs->zext(type.getWidth());
  if (isa<ExtSIOp>(op))
    return lhs->sext(type.getWidth());
  if (auto select = dyn_cast<SelectOp>(op))
    return evaluate(lhs->isZero() ? select.getFalseValue()
                                  : select.getTrueValue());
  auto rhs = evaluate(op->getOperand(1));
  if (!rhs)
    return std::nullopt;
  if (isa<XOrIOp>(op))
    return *lhs ^ *rhs;
  if (isa<OrIOp>(op))
    return *lhs | *rhs;
  if (isa<AndIOp>(op))
    return *lhs & *rhs;
  if (isa<AddIOp>(op))
    return *lhs + *rhs;
  return *lhs - *rhs;
}

bool argMaxTree(const WitnessGraph &graph, Value best, Value index,
                llvm::DenseSet<std::int64_t> &indices, Path &support) {
  Path candidate;
  auto inputs = reductionInputs(graph.producer(best), ReductionKind::ArgMax,
                                graph, candidate);
  if (inputs.empty()) {
    auto literal = integerLiteral(index);
    return literal && indices.insert(*literal).second;
  }
  Operation *indexOp = graph.producer(index);
  if (!indexOp)
    return false;
  if (auto select = dyn_cast<SelectOp>(indexOp)) {
    auto compare =
        dyn_cast_or_null<CmpIOp>(graph.producer(select.getCondition()));
    if (!compare ||
        !samePair(compare.getLhs(), compare.getRhs(), inputs[0], inputs[1]))
      return false;
    int ordering = maxComparison(compare.getPredicate());
    if (!ordering)
      return false;
    Value trueWinner = ordering > 0 ? compare.getLhs() : compare.getRhs();
    Value falseWinner = ordering > 0 ? compare.getRhs() : compare.getLhs();
    if (!argMaxTree(graph, trueWinner, select.getTrueValue(), indices,
                    candidate) ||
        !argMaxTree(graph, falseWinner, select.getFalseValue(), indices,
                    candidate))
      return false;
    candidate.push_back(compare);
  } else {
    // A two-leaf index decision can fold to arithmetic on the comparison.
    // Evaluate both outcomes and require distinct literal lane indices.
    Path ignored;
    if (!reductionInputs(graph.producer(inputs[0]), ReductionKind::ArgMax,
                         graph, ignored)
             .empty() ||
        !reductionInputs(graph.producer(inputs[1]), ReductionKind::ArgMax,
                         graph, ignored)
             .empty())
      return false;
    auto comparison = findPath(graph, index, [&](Value current) {
      auto cmp = current.getDefiningOp<CmpIOp>();
      return cmp && maxComparison(cmp.getPredicate()) &&
             samePair(cmp.getLhs(), cmp.getRhs(), inputs[0], inputs[1]);
    });
    if (!comparison)
      return false;
    Value condition = comparison->front()->getResult(0);
    for (bool outcome : {false, true}) {
      auto lane = constantIndexForComparison(graph, index, condition, outcome,
                                             candidate);
      if (!lane || !lane->isSignedIntN(64) ||
          !indices.insert(lane->getSExtValue()).second)
        return false;
    }
    llvm::append_range(candidate, *comparison);
  }
  candidate.push_back(indexOp);
  llvm::append_range(support, candidate);
  return true;
}

class ReconvergentPaths {
public:
  explicit ReconvergentPaths(const WitnessGraph &graph) : graph(graph) {
    // Only compute actors extend a path. Other owned producers can be splits.
    llvm::DenseMap<Operation *, unsigned> dependencies;
    Path ready;
    for (Operation *op : graph.actors) {
      unsigned count =
          isCompute(op)
              ? llvm::count_if(op->getOperands(),
                               [&](Value value) {
                                 return graph.producer(value) != nullptr;
                               })
              : 0;
      if (count)
        dependencies.try_emplace(op, count);
      else
        ready.push_back(op);
    }
    for (std::size_t i = 0; i < ready.size(); ++i) {
      Operation *op = ready[i];
      ranks.try_emplace(op, i + 1);
      for (Value result : op->getResults())
        for (Operation *user : result.getUsers())
          if (auto pending = dependencies.find(user);
              pending != dependencies.end() && --pending->second == 0)
            ready.push_back(user);
    }
  }

  std::optional<Path> match(Operation *join, Value shorter, Value longer,
                            ReconvergentShape request) {
    if (!graph.producer(shorter) || !graph.producer(longer))
      return std::nullopt;
    Cursor first{shorter, request.shortDepth},
        second{longer, request.longDepth};
    Path support{join};
    if (ranks.contains(graph.producer(shorter)) &&
        ranks.contains(graph.producer(longer))) {
      if (matchRanked(first, second, support))
        return support;
    } else {
      // Graph regions can have cycles. For inputs reaching a compute-only
      // cycle, retain exact simple-path checking with explicit membership.
      llvm::DenseSet<Operation *> used{join};
      if (matchCyclic(first, second, used, support))
        return support;
    }
    return std::nullopt;
  }

private:
  using Cursor = std::pair<Value, unsigned>;

  bool matchRanked(Cursor first, Cursor second, Path &support) {
    auto [left, leftDepth] = first;
    auto [right, rightDepth] = second;
    Operation *leftOp = graph.producer(left);
    Operation *rightOp = graph.producer(right);
    if (!leftOp || !rightOp)
      return false;
    if (leftOp == rightOp) {
      if (left != right || leftDepth || rightDepth)
        return false;
      support.push_back(leftOp);
      return true;
    }

    // Advance the later actor first. It cannot appear on either remaining
    // path, so only the two current values and depths determine feasibility.
    if (ranks.lookup(leftOp) < ranks.lookup(rightOp))
      return matchRanked(second, first, support);
    if (!leftDepth || !isCompute(leftOp) ||
        (rightDepth && !isCompute(rightOp)) ||
        !visited.insert({first, second}).second)
      return false;
    for (Value operand : leftOp->getOperands())
      if (matchRanked({operand, leftDepth - 1}, second, support)) {
        support.push_back(leftOp);
        return true;
      }
    return false;
  }

  bool matchCyclic(Cursor first, Cursor second,
                   llvm::DenseSet<Operation *> &used, Path &support) {
    auto [value, depth] = first;
    Operation *op = graph.producer(value);
    if (!op || used.contains(op))
      return false;
    if (!depth) {
      if (second.second)
        return matchCyclic(second, first, used, support);
      if (value != second.first)
        return false;
      support.push_back(op);
      return true;
    }
    if (!isCompute(op))
      return false;
    used.insert(op);
    llvm::DenseSet<Value> operands;
    for (Value operand : op->getOperands())
      if (operands.insert(operand).second &&
          matchCyclic({operand, depth - 1}, second, used, support)) {
        support.push_back(op);
        return true;
      }
    used.erase(op);
    return false;
  }

  const WitnessGraph &graph;
  llvm::DenseMap<Operation *, std::size_t> ranks;
  llvm::DenseSet<std::pair<Cursor, Cursor>> visited;
};

void windowLoads(const WitnessGraph &graph, Value value,
                 llvm::DenseSet<Operation *> &seen,
                 llvm::DenseSet<Operation *> &loads) {
  Operation *op = graph.producer(value);
  if (!op || !seen.insert(op).second)
    return;
  if (auto load = dyn_cast<LoadOp>(op)) {
    if (value == load.getData())
      loads.insert(op);
    return;
  }
  if (auto forwarded = forwardedOperand(value)) {
    windowLoads(graph, forwarded, seen, loads);
    return;
  }
  if (isCompute(op))
    for (Value operand : op->getOperands())
      windowLoads(graph, operand, seen, loads);
}

bool forwardOnly(Value from, Value to, const WitnessGraph &graph, Path &path) {
  llvm::DenseSet<Value> seen;
  while (from && seen.insert(from).second) {
    if (from == to)
      return true;
    Operation *op = graph.producer(from);
    if (!op)
      return false;
    path.push_back(op);
    from = forwardedOperand(from);
  }
  return false;
}

struct MultiplyAccumulate {
  Value left;
  Value right;
  Path operations;
};

std::optional<MultiplyAccumulate> matchAccumulation(const WitnessGraph &graph,
                                                    CarryOp carry) {
  if (!carry || isa<NoneType>(carry.getOutput().getType()))
    return std::nullopt;
  Path feedback;
  Operation *update =
      graph.producer(traceTransfers(graph, carry.getCarry(), feedback));
  if (auto fma = dyn_cast_or_null<math::FmaOp>(update)) {
    if (traceTransfers(graph, fma.getC(), feedback) != carry.getOutput())
      return std::nullopt;
    feedback.append({update, carry});
    return MultiplyAccumulate{fma.getA(), fma.getB(), std::move(feedback)};
  }
  if (!isAdd(update))
    return std::nullopt;
  for (unsigned sumInput : {0u, 1u}) {
    Path transfers;
    if (traceTransfers(graph, update->getOperand(sumInput), transfers) !=
        carry.getOutput())
      continue;
    Operation *mul = graph.producer(
        traceTransfers(graph, update->getOperand(1 - sumInput), transfers));
    if (!isMultiply(mul))
      continue;
    llvm::append_range(feedback, transfers);
    feedback.append({mul, update, carry});
    return MultiplyAccumulate{mul->getOperand(0), mul->getOperand(1),
                              std::move(feedback)};
  }
  return std::nullopt;
}

struct LanePair {
  Value firstInput;
  Value secondInput;
  Value firstOutput;
  Value secondOutput;
  Path operations;
};

// Assign each pair to its earliest dependency layer. A value can occupy only
// one input slot across the entire network. An unconsumed lane is a network
// output, including the lanes skipped by an odd-even exchange layer.
std::optional<SmallVector<unsigned>> laneStages(ArrayRef<LanePair> pairs,
                                                unsigned width) {
  llvm::DenseMap<Value, unsigned> producer;
  llvm::DenseSet<Value> consumed;
  llvm::DenseSet<Value> inputs;
  for (auto [index, pair] : llvm::enumerate(pairs))
    if (!producer.try_emplace(pair.firstOutput, index).second ||
        !producer.try_emplace(pair.secondOutput, index).second)
      return std::nullopt;
  for (const auto &pair : pairs)
    for (Value value : {pair.firstInput, pair.secondInput}) {
      if (!consumed.insert(value).second)
        return std::nullopt;
      if (!producer.contains(value))
        inputs.insert(value);
    }
  if (inputs.size() != width)
    return std::nullopt;
  SmallVector<unsigned> depths(pairs.size());
  SmallVector<unsigned> counts;
  auto depthOf = [&](auto &self, unsigned index) -> unsigned {
    if (depths[index] == std::numeric_limits<unsigned>::max())
      return 0;
    if (depths[index])
      return depths[index];
    depths[index] = std::numeric_limits<unsigned>::max();
    unsigned depth = 1;
    for (Value input : {pairs[index].firstInput, pairs[index].secondInput}) {
      auto previous = producer.find(input);
      if (previous == producer.end())
        continue;
      unsigned parentDepth = self(self, previous->second);
      if (!parentDepth)
        return 0;
      depth = std::max(depth, parentDepth + 1);
    }
    return depths[index] = depth;
  };
  for (unsigned i = 0; i < pairs.size(); ++i) {
    unsigned stage = depthOf(depthOf, i);
    if (!stage)
      return std::nullopt;
    counts.resize(std::max<std::size_t>(counts.size(), stage));
    ++counts[stage - 1];
  }
  return counts;
}

SmallVector<unsigned> exchangeStageCounts(SortNetworkShape request) {
  SmallVector<unsigned> depths(request.width);
  SmallVector<unsigned> counts;
  auto exchange = [&](unsigned a, unsigned b) {
    unsigned next = std::max(depths[a], depths[b]) + 1;
    depths[a] = depths[b] = next;
    counts.resize(std::max<std::size_t>(counts.size(), next));
    ++counts[next - 1];
  };
  if (request.kind == SortNetworkKind::Bitonic) {
    for (unsigned block = 2; block <= request.width; block *= 2)
      for (unsigned stride = block / 2; stride; stride /= 2)
        for (unsigned lane = 0; lane < request.width; ++lane)
          if ((lane ^ stride) > lane)
            exchange(lane, lane ^ stride);
    return counts;
  }
  auto merge = [&](auto &self, unsigned start, unsigned count,
                   unsigned stride) -> void {
    if (2 * stride >= count) {
      exchange(start, start + stride);
      return;
    }
    self(self, start, count, 2 * stride);
    self(self, start + stride, count, 2 * stride);
    for (unsigned lane = start + stride; lane + stride < start + count;
         lane += 2 * stride)
      exchange(lane, lane + stride);
  };
  auto sort = [&](auto &self, unsigned start, unsigned count) -> void {
    if (count == 1)
      return;
    self(self, start, count / 2);
    self(self, start + count / 2, count / 2);
    merge(merge, start, count, 1);
  };
  sort(sort, 0, request.width);
  return counts;
}

Path pairOperations(ArrayRef<LanePair> pairs) {
  Path operations;
  for (const auto &pair : pairs)
    llvm::append_range(operations, pair.operations);
  return operations;
}

} // namespace

std::optional<Path> findWitness(const WitnessGraph &graph,
                                SerialChainShape request) {
  if (request.depth < 2)
    return std::nullopt;
  llvm::DenseMap<Operation *, Path> memo;
  for (Operation *op : graph.actors) {
    Path path = longestChain(graph, op, memo);
    if (path.size() >= request.depth) {
      path.erase(path.begin(), path.end() - request.depth);
      return path;
    }
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                SimdBandShape request) {
  if (request.lanes < 2)
    return std::nullopt;
  Path candidates;
  for (Operation *op : graph.actors)
    if (isCompute(op) && operationSchemaOf(op) == request.operation)
      candidates.push_back(op);
  if (candidates.size() < request.lanes)
    return std::nullopt;
  auto indices = LaneConflicts(candidates).take(request.lanes);
  if (indices.size() != request.lanes)
    return std::nullopt;
  Path lanes;
  for (unsigned index : indices)
    lanes.push_back(candidates[index]);
  return lanes;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                ReductionTreeShape request) {
  if (request.lanes < 2)
    return std::nullopt;
  for (Operation *op : graph.actors) {
    Path support;
    if (reductionInputs(op, request.kind, graph, support).empty())
      continue;
    llvm::DenseSet<Value> seen, leaves;
    if (!reductionLeaves(graph, op->getResult(0), request.kind, seen, leaves,
                         support) ||
        leaves.size() != request.lanes)
      continue;
    if (request.kind != ReductionKind::ArgMax)
      return support;
    for (Operation *index : graph.actors) {
      if (!isCompute(index))
        continue;
      Path indexProof;
      llvm::DenseSet<std::int64_t> indices;
      if (!argMaxTree(graph, op->getResult(0), index->getResult(0), indices,
                      indexProof) ||
          indices.size() != request.lanes ||
          !llvm::all_of(indices, [&](std::int64_t lane) {
            return lane >= 0 &&
                   static_cast<std::uint64_t>(lane) < request.lanes;
          }))
        continue;
      llvm::append_range(support, indexProof);
      return support;
    }
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph, AccumulateShape) {
  for (Operation *op : graph.actors)
    if (auto update = matchAccumulation(graph, dyn_cast<CarryOp>(op)))
      return std::move(update->operations);
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                BroadcastShape request) {
  if (request.consumers < 2)
    return std::nullopt;
  for (Operation *op : graph.actors)
    for (Value result : op->getResults()) {
      if (isa<NoneType, MemRefType>(result.getType()))
        continue;
      Path consumers{op};
      llvm::DenseSet<Operation *> seen{op};
      for (Operation *user : result.getUsers())
        if (graph.owns(user) && seen.insert(user).second)
          consumers.push_back(user);
      if (consumers.size() > request.consumers)
        return consumers;
    }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                ReconvergentShape request) {
  if (!request.shortDepth || request.shortDepth >= request.longDepth)
    return std::nullopt;
  ReconvergentPaths paths(graph);
  for (Operation *join : graph.actors) {
    if (!isCompute(join) || join->getNumOperands() != 2)
      continue;
    for (unsigned shortOperand : {0u, 1u})
      if (auto support =
              paths.match(join, join->getOperand(shortOperand),
                          join->getOperand(1 - shortOperand), request))
        return support;
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                IrregularFanInShape request) {
  if (!request.minimum || request.minimum >= request.maximum)
    return std::nullopt;
  std::size_t least = std::numeric_limits<std::size_t>::max(), most = 0;
  Operation *low = nullptr, *high = nullptr;
  for (Operation *op : graph.actors) {
    std::size_t degree = llvm::count_if(op->getOperands(), [&](Value operand) {
      return graph.producer(operand) != nullptr;
    });
    if (degree <= least) {
      least = degree;
      low = op;
    }
    if (degree > most) {
      most = degree;
      high = op;
    }
  }
  if (!low || !high || most < request.maximum ||
      most - least < request.maximum - request.minimum)
    return std::nullopt;
  Path support{low, high};
  for (Operation *op : {low, high})
    for (Value operand : op->getOperands())
      if (Operation *source = graph.producer(operand))
        support.push_back(source);
  return support;
}

std::optional<Path> findWitness(const WitnessGraph &graph, StencilWindowShape) {
  struct Window {
    StoreOp output;
    Operation *operation;
    llvm::DenseSet<Operation *> data;
    llvm::DenseSet<Operation *> reads;
  };
  SmallVector<Window> windows;
  for (Operation *op : graph.actors) {
    auto store = dyn_cast<StoreOp>(op);
    if (!store || !isCompute(graph.producer(store.getData())))
      continue;
    Window window{store, graph.producer(store.getData()), {}, {}};
    windowLoads(graph, store.getData(), window.data, window.reads);
    if (window.reads.size() < 2)
      continue;
    for (Window &other : windows) {
      if (window.output.getMem() != other.output.getMem() ||
          window.output.getAddr() == other.output.getAddr() ||
          window.operation == other.operation || window.reads == other.reads ||
          !llvm::any_of(window.reads, [&](Operation *load) {
            return other.reads.contains(load);
          }))
        continue;
      Path support{window.output.getOperation(), other.output.getOperation()};
      llvm::append_range(support, window.data);
      llvm::append_range(support, other.data);
      return support;
    }
    windows.push_back(std::move(window));
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                LoopCarriedShape request) {
  if (!request.distance || !request.bodyDepth)
    return std::nullopt;
  for (Operation *op : graph.actors) {
    auto first = dyn_cast<CarryOp>(op);
    if (!first || isa<NoneType>(first.getOutput().getType()))
      continue;
    SmallVector<CarryOp> chain{first};
    Path support{op};
    while (chain.size() < request.distance) {
      auto next = llvm::find_if(graph.actors, [&](Operation *candidate) {
        auto carry = dyn_cast<CarryOp>(candidate);
        Path transfers;
        if (!carry || carry.getCond() != first.getCond() ||
            llvm::is_contained(chain, carry) ||
            !forwardOnly(carry.getCarry(), chain.back().getOutput(), graph,
                         transfers))
          return false;
        llvm::append_range(support, transfers);
        return true;
      });
      if (next == graph.actors.end())
        break;
      chain.push_back(cast<CarryOp>(*next));
      support.push_back(*next);
    }
    if (chain.size() != request.distance)
      continue;
    auto body = findPath(graph, first.getCarry(), [&](Value value) {
      return value == chain.back().getOutput();
    });
    if (body && llvm::count_if(*body, isCompute) >= request.bodyDepth) {
      llvm::append_range(support, *body);
      return support;
    }
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                ButterflyShape request) {
  if (request.points < 4 || !llvm::isPowerOf2_32(request.points))
    return std::nullopt;
  struct Combination {
    Operation *sum;
    Operation *difference;
    Operation *multiply;
  };
  SmallVector<Combination> combinations;
  llvm::DenseSet<Value> results;
  SmallVector<LanePair> pairs;
  for (Operation *difference : graph.actors) {
    if (!isSub(difference))
      continue;
    Value direct = difference->getOperand(0),
          weighted = difference->getOperand(1);
    Operation *multiply = graph.producer(weighted);
    if (!isMultiply(multiply))
      continue;
    for (Operation *sum : direct.getUsers()) {
      if (!graph.owns(sum) || !isAdd(sum) || !hasOperand(sum, weighted))
        continue;
      combinations.push_back({sum, difference, multiply});
      results.insert(sum->getResult(0));
      results.insert(difference->getResult(0));
      break;
    }
  }
  for (auto [sum, difference, multiply] : combinations) {
    Value direct = difference->getOperand(0);
    auto firstRead = dyn_cast_or_null<LoadOp>(graph.producer(direct));
    auto lane = [&](Value factor) {
      if (results.contains(direct))
        return results.contains(factor);
      auto candidateRead = dyn_cast_or_null<LoadOp>(graph.producer(factor));
      return firstRead && candidateRead &&
             firstRead.getMem() == candidateRead.getMem();
    };
    Value x = multiply->getOperand(0), y = multiply->getOperand(1);
    if (lane(x) == lane(y))
      return std::nullopt;
    pairs.push_back({direct,
                     lane(x) ? x : y,
                     sum->getResult(0),
                     difference->getResult(0),
                     {sum, difference, multiply}});
  }
  auto counts = laneStages(pairs, request.points);
  auto expectedStages = llvm::Log2_32(request.points);
  if (counts && counts->size() == expectedStages &&
      llvm::all_of(*counts,
                   [&](unsigned n) { return n == request.points / 2; }))
    return pairOperations(pairs);
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                SystolicShape request) {
  if (request.rows < 2 || request.columns < 2)
    return std::nullopt;
  struct Cell {
    Value x, y;
    Path operations;
  };
  llvm::DenseMap<Value, SmallVector<Cell>> phases;
  for (Operation *op : graph.actors) {
    auto carry = dyn_cast<CarryOp>(op);
    if (auto update = matchAccumulation(graph, carry))
      phases[carry.getCond()].push_back(
          {update->left, update->right, std::move(update->operations)});
  }
  for (auto &item : phases) {
    auto &cells = item.second;
    if (cells.size() != std::size_t(request.rows) * request.columns)
      continue;
    llvm::DenseMap<Value, SmallVector<Value>> neighbors;
    for (const Cell &cell : cells) {
      neighbors[cell.x].push_back(cell.y);
      neighbors[cell.y].push_back(cell.x);
    }
    if (neighbors.size() != request.rows + request.columns)
      continue;
    llvm::DenseSet<Value> rows, columns;
    SmallVector<Value> queue{cells.front().x};
    rows.insert(queue.front());
    bool valid = true;
    for (std::size_t i = 0; i < queue.size() && valid; ++i) {
      Value value = queue[i];
      auto &same = rows.contains(value) ? rows : columns;
      auto &opposite = rows.contains(value) ? columns : rows;
      llvm::DenseSet<Value> unique;
      for (Value neighbor : neighbors.find(value)->second) {
        if (same.contains(neighbor) || !unique.insert(neighbor).second) {
          valid = false;
          break;
        }
        if (opposite.insert(neighbor).second)
          queue.push_back(neighbor);
      }
    }
    if (!valid ||
        !((rows.size() == request.rows && columns.size() == request.columns) ||
          (rows.size() == request.columns && columns.size() == request.rows)))
      continue;
    Path support;
    for (const Cell &cell : cells)
      llvm::append_range(support, cell.operations);
    return support;
  }
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &graph,
                                SortNetworkShape request) {
  if (request.width < 4 || !llvm::isPowerOf2_32(request.width))
    return std::nullopt;
  SmallVector<LanePair> pairs;
  llvm::DenseSet<Operation *> paired;
  for (Operation *op : graph.actors) {
    auto one = dyn_cast<SelectOp>(op);
    if (!one || paired.contains(op))
      continue;
    Value x = one.getTrueValue(), y = one.getFalseValue();
    Operation *condition = graph.producer(one.getCondition());
    if (!isa_and_nonnull<CmpIOp, CmpFOp>(condition))
      continue;
    for (Operation *user : one.getCondition().getUsers()) {
      auto two = dyn_cast<SelectOp>(user);
      if (!two || user == op || !graph.owns(user) || paired.contains(user) ||
          two.getCondition() != one.getCondition() || two.getTrueValue() != y ||
          two.getFalseValue() != x)
        continue;
      auto keyPath = [&](unsigned operand, Value lane) {
        return findPath(graph, condition->getOperand(operand),
                        [lane](Value value) { return value == lane; });
      };
      auto left = keyPath(0, x), right = keyPath(1, y);
      if (!left || !right) {
        left = keyPath(1, x);
        right = keyPath(0, y);
      }
      if (!left || !right)
        continue;
      Path support{op, user, condition};
      llvm::append_range(support, *left);
      llvm::append_range(support, *right);
      paired.insert(op);
      paired.insert(user);
      pairs.push_back(
          {x, y, one.getResult(), two.getResult(), std::move(support)});
      break;
    }
  }
  auto counts = laneStages(pairs, request.width);
  if (counts && *counts == exchangeStageCounts(request))
    return pairOperations(pairs);
  return std::nullopt;
}

std::optional<Path> findWitness(const WitnessGraph &, RandomDagShape) {
  return Path{};
}

} // namespace loom::synthetic::detail
