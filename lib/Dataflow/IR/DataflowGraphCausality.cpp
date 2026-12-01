#include "DataflowGraphCausality.h"

#include "Dataflow/IR/DataflowActorSemantics.h"
#include "Dataflow/IR/DataflowOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>

namespace {

template <typename... Ts> unsigned denseMapKeyHash(const Ts &...values) {
  using Key = std::tuple<Ts...>;
  return llvm::DenseMapInfo<Key>::getHashValue(Key(values...));
}

struct CausalConstraintTransition {
  unsigned parent;
  mlir::Value selector;
  unsigned lane;

  bool operator==(const CausalConstraintTransition &other) const {
    return parent == other.parent && selector == other.selector &&
           lane == other.lane;
  }
};

struct CausalConstraintTransitionInfo {
  static CausalConstraintTransition getEmptyKey() {
    return {std::numeric_limits<unsigned>::max(), {}, 0};
  }
  static CausalConstraintTransition getTombstoneKey() {
    return {std::numeric_limits<unsigned>::max() - 1, {}, 0};
  }
  static unsigned getHashValue(const CausalConstraintTransition &key) {
    return denseMapKeyHash(key.parent, key.selector.getAsOpaquePointer(),
                           key.lane);
  }
  static bool isEqual(const CausalConstraintTransition &lhs,
                      const CausalConstraintTransition &rhs) {
    return lhs == rhs;
  }
};

struct CausalMemoKey {
  mlir::Value value;
  unsigned constraints;

  bool operator==(const CausalMemoKey &other) const {
    return value == other.value && constraints == other.constraints;
  }
};

struct CausalMemoKeyInfo {
  static CausalMemoKey getEmptyKey() {
    return {{}, std::numeric_limits<unsigned>::max()};
  }
  static CausalMemoKey getTombstoneKey() {
    return {{}, std::numeric_limits<unsigned>::max() - 1};
  }
  static unsigned getHashValue(const CausalMemoKey &key) {
    return denseMapKeyHash(key.value.getAsOpaquePointer(), key.constraints);
  }
  static bool isEqual(const CausalMemoKey &lhs, const CausalMemoKey &rhs) {
    return lhs == rhs;
  }
};

// Lane assignments of one event's searches. A state is a sorted set of
// (selector, lane) choices; equal sets share one ordinal.
class LaneAssignments {
public:
  LaneAssignments() {
    states.emplace_back();
    statesByHash[hash(states.front())].push_back(0);
  }

  // The state that also chooses lane on selector, or nothing when the state
  // already chose another lane for it.
  std::optional<unsigned> constrain(unsigned state, mlir::Value selector,
                                    unsigned lane) {
    unsigned selectorId =
        selectorIds.try_emplace(selector, selectorIds.size()).first->second;
    std::uint64_t assignment =
        (static_cast<std::uint64_t>(selectorId) << 32) | lane;
    const auto &current = states[state];
    unsigned position = 0;
    while (position != current.size() && (current[position] >> 32) < selectorId)
      ++position;
    if (position != current.size() && (current[position] >> 32) == selectorId)
      return current[position] == assignment ? std::optional<unsigned>(state)
                                             : std::nullopt;

    CausalConstraintTransition transition{state, selector, lane};
    auto known = transitions.find(transition);
    if (known != transitions.end())
      return known->second;
    llvm::SmallVector<std::uint64_t, 4> next(current);
    next.insert(next.begin() + position, assignment);
    unsigned ordinal = intern(std::move(next));
    transitions.try_emplace(transition, ordinal);
    return ordinal;
  }

private:
  llvm::DenseMap<mlir::Value, unsigned> selectorIds;
  llvm::SmallVector<llvm::SmallVector<std::uint64_t, 4>, 8> states;
  llvm::DenseMap<std::uint64_t, llvm::SmallVector<unsigned, 1>> statesByHash;
  llvm::DenseMap<CausalConstraintTransition, unsigned,
                 CausalConstraintTransitionInfo>
      transitions;

  static std::uint64_t hash(llvm::ArrayRef<std::uint64_t> assignments) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::uint64_t assignment : assignments) {
      hash ^= assignment;
      hash *= 1099511628211ULL;
    }
    if (hash >= std::numeric_limits<std::uint64_t>::max() - 1)
      hash -= 2;
    return hash;
  }

  unsigned intern(llvm::SmallVector<std::uint64_t, 4> assignments) {
    auto &bucket = statesByHash[hash(assignments)];
    for (unsigned candidate : bucket)
      if (states[candidate] == assignments)
        return candidate;
    unsigned next = states.size();
    states.push_back(std::move(assignments));
    bucket.push_back(next);
    return next;
  }
};

enum class SearchOrder : std::uint8_t { UseList, TowardEvent };

// One resumable depth-first search over (value, lane assignment) states. A
// path reaches the event only if every Demux result and Mux data lane on it
// agrees with the lanes chosen earlier on the same path. The memo outlives a
// query: a reached state stays reached, and a failed query proves its whole
// explored closure unreachable. Values with no route to the event, ignoring
// lanes, are never entered.
class LaneConsistentSearch {
public:
  LaneConsistentSearch(mlir::Value event, SearchOrder order,
                       LaneAssignments &lanes,
                       const llvm::DenseMap<mlir::Value, unsigned> &distance)
      : event(event), order(order), lanes(lanes), distance(distance) {}

  void begin(mlir::Value value) {
    if (++generation == 0) {
      memo.clear();
      generation = 1;
    }
    queryKeys.clear();
    frames.clear();
    decided.reset();
    switch (enter(value, 0)) {
    case Entry::Found:
      finish(true);
      break;
    case Entry::Skipped:
      finish(false);
      break;
    case Entry::Pushed:
      break;
    }
  }

  // Examines one successor, or retires one exhausted state. Returns the
  // query's answer once it is decided.
  std::optional<bool> step() {
    if (decided)
      return decided;
    Frame &frame = frames.back();
    if (frame.next != frame.successors.size()) {
      Successor successor = frame.successors[frame.next++];
      if (enter(successor.value, successor.state) == Entry::Found)
        finish(true);
      return decided;
    }
    memo[frame.key] = MemoEntry{generation, MemoState::ProvisionalFalse};
    frames.pop_back();
    if (frames.empty())
      finish(false);
    return decided;
  }

private:
  enum class MemoState : std::uint8_t {
    Visiting,
    ProvisionalFalse,
    StableFalse,
    True
  };
  struct MemoEntry {
    std::uint64_t generation;
    MemoState state;
  };
  struct Successor {
    mlir::Value value;
    unsigned state;
  };
  struct Frame {
    CausalMemoKey key;
    llvm::SmallVector<Successor, 4> successors;
    unsigned next = 0;
  };
  enum class Entry { Found, Skipped, Pushed };

  mlir::Value event;
  SearchOrder order;
  LaneAssignments &lanes;
  const llvm::DenseMap<mlir::Value, unsigned> &distance;
  std::uint64_t generation = 0;
  llvm::DenseMap<CausalMemoKey, MemoEntry, CausalMemoKeyInfo> memo;
  llvm::SmallVector<CausalMemoKey, 64> queryKeys;
  llvm::SmallVector<Frame, 16> frames;
  std::optional<bool> decided;

  Entry enter(mlir::Value value, unsigned state) {
    if (!value || !distance.count(value))
      return Entry::Skipped;
    if (auto result = llvm::dyn_cast<mlir::OpResult>(value)) {
      if (auto demux = llvm::dyn_cast<dataflow::DemuxOp>(result.getOwner())) {
        auto constrained =
            lanes.constrain(state, demux.getSel(), result.getResultNumber());
        if (!constrained)
          return Entry::Skipped;
        state = *constrained;
      }
    }

    CausalMemoKey key{value, state};
    auto known = memo.find(key);
    if (known != memo.end()) {
      if (known->second.state == MemoState::True)
        return Entry::Found;
      if (known->second.state == MemoState::StableFalse ||
          known->second.generation == generation)
        return Entry::Skipped;
    }
    queryKeys.push_back(key);
    if (value == event) {
      memo[key] = MemoEntry{generation, MemoState::True};
      return Entry::Found;
    }
    memo[key] = MemoEntry{generation, MemoState::Visiting};

    Frame frame{key, {}, 0};
    for (mlir::OpOperand &use : value.getUses()) {
      mlir::Operation *user = use.getOwner();
      std::optional<unsigned> edgeState = state;
      if (auto mux = llvm::dyn_cast<dataflow::MuxOp>(user);
          mux && use.getOperandNumber() != 0)
        edgeState =
            lanes.constrain(state, mux.getSel(), use.getOperandNumber() - 1);
      if (!edgeState)
        continue;
      for (mlir::Value next : user->getResults())
        if (distance.count(next))
          frame.successors.push_back({next, *edgeState});
    }
    if (order == SearchOrder::TowardEvent)
      llvm::stable_sort(frame.successors,
                        [&](const Successor &lhs, const Successor &rhs) {
                          return distance.lookup(lhs.value) <
                                 distance.lookup(rhs.value);
                        });
    frames.push_back(std::move(frame));
    return Entry::Pushed;
  }

  void finish(bool result) {
    if (result)
      for (const Frame &frame : frames)
        memo[frame.key] = MemoEntry{generation, MemoState::True};
    // A successful query proves only its positive path: a provisional
    // failure may have observed an ancestor before that ancestor reached the
    // event.
    for (const CausalMemoKey &key : queryKeys) {
      auto known = memo.find(key);
      if (known == memo.end() || known->second.generation != generation ||
          known->second.state == MemoState::True)
        continue;
      if (result)
        memo.erase(known);
      else
        known->second.state = MemoState::StableFalse;
    }
    frames.clear();
    decided = result;
  }
};

// Decides whether a value causally precedes one event. Two exact searches of
// the same lane-consistent state space advance in lockstep: one follows
// use-list order, and one first follows the uses closest to the event. The
// first to decide answers, so neither order's worst case can cost more than
// twice the other's.
class CausalDependencyAnalysis {
public:
  explicit CausalDependencyAnalysis(mlir::Value event)
      : useList(event, SearchOrder::UseList, lanes, distance),
        towardEvent(event, SearchOrder::TowardEvent, lanes, distance) {
    // Shortest route lengths to the event, ignoring lanes.
    distance.try_emplace(event, 0);
    std::deque<mlir::Value> queue{event};
    while (!queue.empty()) {
      mlir::Value value = queue.front();
      queue.pop_front();
      mlir::Operation *owner = value.getDefiningOp();
      if (!owner)
        continue;
      const unsigned next = distance.lookup(value) + 1;
      for (mlir::Value operand : owner->getOperands())
        if (distance.try_emplace(operand, next).second)
          queue.push_back(operand);
    }
  }

  bool dependsOn(mlir::Value prerequisite) {
    if (reaches(prerequisite))
      return true;

    auto result = llvm::dyn_cast<mlir::OpResult>(prerequisite);
    if (!result)
      return false;
    mlir::Operation *owner = result.getOwner();
    if (llvm::isa<dataflow::SyncOp>(owner) &&
        llvm::any_of(owner->getResults(),
                     [&](mlir::Value value) { return reaches(value); }))
      return true;
    mlir::Value done = dataflow::semantics::getMemoryActorDone(owner);
    return done && prerequisite != done && reaches(done);
  }

private:
  llvm::DenseMap<mlir::Value, unsigned> distance;
  LaneAssignments lanes;
  LaneConsistentSearch useList;
  LaneConsistentSearch towardEvent;
  llvm::DenseMap<mlir::Value, bool> answers;

  bool reaches(mlir::Value start) {
    if (!start)
      return false;
    if (auto known = answers.find(start); known != answers.end())
      return known->second;
    useList.begin(start);
    towardEvent.begin(start);
    std::optional<bool> answer;
    while (!answer && !(answer = useList.step()))
      answer = towardEvent.step();
    answers.try_emplace(start, *answer);
    return *answer;
  }
};

} // namespace

namespace dataflow::detail {

class GraphCausalDependencyCache::Impl {
public:
  bool dependsOn(mlir::Value event, mlir::Value prerequisite) {
    if (!event || !prerequisite)
      return false;
    auto [it, inserted] = analyses.try_emplace(event);
    if (inserted)
      it->second = std::make_unique<CausalDependencyAnalysis>(event);
    return it->second->dependsOn(prerequisite);
  }

private:
  llvm::DenseMap<mlir::Value, std::unique_ptr<CausalDependencyAnalysis>>
      analyses;
};

GraphCausalDependencyCache::GraphCausalDependencyCache()
    : impl(std::make_unique<Impl>()) {}

GraphCausalDependencyCache::~GraphCausalDependencyCache() = default;

bool GraphCausalDependencyCache::dependsOn(mlir::Value event,
                                           mlir::Value prerequisite) {
  return impl->dependsOn(event, prerequisite);
}

} // namespace dataflow::detail
