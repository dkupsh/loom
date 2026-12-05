#include "DataflowGraphCausality.h"

#include "Dataflow/IR/DataflowActorSemantics.h"
#include "Dataflow/IR/DataflowOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <deque>
#include <limits>
#include <map>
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
  unsigned selector;
  unsigned lane;

  bool operator==(const CausalConstraintTransition &other) const {
    return parent == other.parent && selector == other.selector &&
           lane == other.lane;
  }
};

struct CausalConstraintTransitionInfo {
  static CausalConstraintTransition getEmptyKey() {
    return {std::numeric_limits<unsigned>::max(), 0, 0};
  }
  static CausalConstraintTransition getTombstoneKey() {
    return {std::numeric_limits<unsigned>::max() - 1, 0, 0};
  }
  static unsigned getHashValue(const CausalConstraintTransition &key) {
    return denseMapKeyHash(key.parent, key.selector, key.lane);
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

// Selectors that a path may still consult after it reaches a value. A path
// leaving a value passes only through its users and the operations reachable
// from them, so it can constrain only the selectors of the Mux and Demux
// operations among those.
//
// The strongly connected components of the use graph are ranked in the order
// an iterative Tarjan search completes them, which is reverse topological: an
// operation reaches only operations of its own rank or lower. A path leaving
// a value therefore reaches no operation ranked above the highest-ranked user
// of that value, its horizon, and a selector whose lowest-ranked consumer lies
// above the horizon is dead there. The test may keep a selector that no path
// reaches but never drops one that a path may consult. Components are ranked
// once per graph, on first need, and the analysis keeps one rank per
// operation, one horizon per value, and one lowest consumer rank per
// selector.
class SelectorLiveness {
public:
  unsigned selector(mlir::Value selector) {
    unsigned id =
        selectorIds.try_emplace(selector, selectorIds.size()).first->second;
    if (id == lowestConsumer.size())
      lowestConsumer.push_back(unranked);
    return id;
  }

  // One more than the highest rank a path leaving value may reach, or zero
  // when value has no user.
  unsigned horizon(mlir::Value value) {
    if (auto known = horizons.find(value); known != horizons.end())
      return known->second;
    unsigned bound = 0;
    for (mlir::Operation *user : value.getUsers())
      bound = std::max(bound, rank(user) + 1);
    horizons.try_emplace(value, bound);
    return bound;
  }

  bool isLive(unsigned horizon, unsigned selector) const {
    return lowestConsumer[selector] < horizon;
  }

private:
  static constexpr unsigned unranked = std::numeric_limits<unsigned>::max();

  // An operation whose users are being walked: each result in turn, then
  // each use of that result.
  struct Visit {
    mlir::Operation *op;
    unsigned result = 0;
    mlir::Value::use_iterator use;
  };

  llvm::DenseMap<mlir::Value, unsigned> selectorIds;
  llvm::SmallVector<unsigned> lowestConsumer;
  llvm::DenseMap<mlir::Value, unsigned> horizons;
  llvm::DenseMap<mlir::Operation *, unsigned> ranks;
  unsigned components = 0;

  // The rank of root's component, ranking every unranked operation reachable
  // from root.
  unsigned rank(mlir::Operation *root) {
    if (auto known = ranks.find(root); known != ranks.end())
      return known->second;
    llvm::DenseMap<mlir::Operation *, unsigned> order;
    llvm::SmallVector<unsigned> lowLink;
    llvm::SmallVector<mlir::Operation *> stack;
    llvm::SmallVector<Visit> visits;
    auto discover = [&](mlir::Operation *op) {
      order.try_emplace(op, lowLink.size());
      lowLink.push_back(lowLink.size());
      stack.push_back(op);
      Visit visit{op, 0, {}};
      if (op->getNumResults() != 0)
        visit.use = op->getResult(0).use_begin();
      visits.push_back(visit);
    };
    // The next user of the visited operation's results, if any remains.
    auto next = [](Visit &visit) -> mlir::Operation * {
      while (visit.result != visit.op->getNumResults()) {
        if (visit.use != visit.op->getResult(visit.result).use_end())
          return (visit.use++)->getOwner();
        if (++visit.result != visit.op->getNumResults())
          visit.use = visit.op->getResult(visit.result).use_begin();
      }
      return nullptr;
    };

    discover(root);
    while (!visits.empty()) {
      Visit &visit = visits.back();
      if (mlir::Operation *user = next(visit)) {
        if (ranks.contains(user))
          continue;
        if (auto seen = order.find(user); seen != order.end()) {
          unsigned &low = lowLink[order.lookup(visit.op)];
          low = std::min(low, seen->second);
          continue;
        }
        discover(user);
        continue;
      }
      mlir::Operation *op = visit.op;
      visits.pop_back();
      unsigned index = order.lookup(op);
      if (!visits.empty()) {
        unsigned &parentLow = lowLink[order.lookup(visits.back().op)];
        parentLow = std::min(parentLow, lowLink[index]);
      }
      if (lowLink[index] != index)
        continue;

      // The component is op and every operation above it on the stack. Ranks
      // only grow, so the first ranked consumer of a selector is its lowest.
      size_t begin = stack.size() - 1;
      while (stack[begin] != op)
        --begin;
      unsigned component = components++;
      for (mlir::Operation *member : llvm::drop_begin(stack, begin)) {
        ranks.try_emplace(member, component);
        mlir::Value sel;
        if (auto mux = llvm::dyn_cast<dataflow::MuxOp>(member))
          sel = mux.getSel();
        else if (auto demux = llvm::dyn_cast<dataflow::DemuxOp>(member))
          sel = demux.getSel();
        if (sel) {
          unsigned &lowest = lowestConsumer[selector(sel)];
          lowest = std::min(lowest, component);
        }
      }
      stack.truncate(begin);
    }
    return ranks.lookup(root);
  }
};

// Lane assignments of one event's searches. A state is a sorted set of
// (selector, lane) choices; equal sets share one ordinal.
class LaneAssignments {
public:
  explicit LaneAssignments(SelectorLiveness &liveness) : liveness(liveness) {
    states.emplace_back();
    statesByHash[hash(states.front())].push_back(0);
  }

  // The state that also chooses lane on selector, or nothing when the state
  // already chose another lane for it.
  std::optional<unsigned> constrain(unsigned state, mlir::Value selector,
                                    unsigned lane) {
    unsigned selectorId = liveness.selector(selector);
    std::uint64_t assignment =
        (static_cast<std::uint64_t>(selectorId) << 32) | lane;
    const auto &current = states[state];
    unsigned position = 0;
    while (position != current.size() && (current[position] >> 32) < selectorId)
      ++position;
    if (position != current.size() && (current[position] >> 32) == selectorId)
      return current[position] == assignment ? std::optional<unsigned>(state)
                                             : std::nullopt;

    CausalConstraintTransition transition{state, selectorId, lane};
    auto known = transitions.find(transition);
    if (known != transitions.end())
      return known->second;
    llvm::SmallVector<std::uint64_t, 4> next(current);
    next.insert(next.begin() + position, assignment);
    unsigned ordinal = intern(std::move(next));
    transitions.try_emplace(transition, ordinal);
    return ordinal;
  }

  // The canonical state of a path at value: the choices of state whose
  // selectors a path leaving value may still consult. Two paths that reach
  // value with the same canonical state have the same continuations.
  unsigned live(unsigned state, mlir::Value value) {
    if (states[state].empty())
      return state;
    unsigned horizon = liveness.horizon(value);
    auto [known, inserted] = restrictions.try_emplace({state, horizon}, state);
    if (!inserted)
      return known->second;
    llvm::SmallVector<std::uint64_t, 4> kept;
    for (std::uint64_t assignment : states[state])
      if (liveness.isLive(horizon, assignment >> 32))
        kept.push_back(assignment);
    if (kept.size() == states[state].size())
      return state;
    unsigned ordinal = intern(std::move(kept));
    restrictions[{state, horizon}] = ordinal;
    return ordinal;
  }

private:
  SelectorLiveness &liveness;
  llvm::SmallVector<llvm::SmallVector<std::uint64_t, 4>, 8> states;
  llvm::DenseMap<std::uint64_t, llvm::SmallVector<unsigned, 1>> statesByHash;
  llvm::DenseMap<CausalConstraintTransition, unsigned,
                 CausalConstraintTransitionInfo>
      transitions;
  llvm::DenseMap<std::pair<unsigned, unsigned>, unsigned> restrictions;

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

// Shortest route lengths to one event, ignoring lanes. The reverse cone is
// built one operand at a time, so its construction is work of the search
// that consults it. Breadth-first order reaches an operation's closest
// result first, so each defining operation is scanned once.
class EventDistance {
public:
  explicit EventDistance(mlir::Value event) : queue{event} {
    distance.try_emplace(event, 0);
  }

  bool complete() const { return queue.empty() && !owner; }

  // Records one operand of the value at the queue front.
  void advance() {
    if (!owner) {
      mlir::Value value = queue.front();
      queue.pop_front();
      owner = value.getDefiningOp();
      operand = 0;
      next = distance.lookup(value) + 1;
      if (!owner || !scanned.insert(owner).second)
        owner = nullptr;
      return;
    }
    if (operand != owner->getNumOperands()) {
      mlir::Value value = owner->getOperand(operand++);
      if (distance.try_emplace(value, next).second)
        queue.push_back(value);
      return;
    }
    owner = nullptr;
  }

  std::optional<unsigned> lookup(mlir::Value value) const {
    auto it = distance.find(value);
    if (it == distance.end())
      return std::nullopt;
    return it->second;
  }

private:
  llvm::DenseMap<mlir::Value, unsigned> distance;
  llvm::DenseSet<mlir::Operation *> scanned;
  std::deque<mlir::Value> queue;
  mlir::Operation *owner = nullptr;
  unsigned operand = 0;
  unsigned next = 0;
};

// One resumable depth-first search over (value, lane assignment) states. A
// path reaches the event only if every Demux result and Mux data lane on it
// agrees with the lanes chosen earlier on the same path. A state keeps only
// the choices that a continuation may consult, so paths that differ only in
// the lanes of selectors they left behind share one state and one future.
// The memo outlives a query: a reached state stays reached, and a failed
// query proves its whole explored closure unreachable.
//
// Without a distance, the search follows use-list order and walks each
// state's uses lazily. With a distance, it first completes the event's
// reverse cone, never enters a value outside it, and visits each state's
// successors closest to the event first. It gathers those successors into
// buckets keyed by distance, expanding each user operation once per edge
// lane state, since repeated uses of one operation reach the same results.
// Every step does bounded work, apart from the component ranks that the
// first step to need them computes once for each operation of the graph.
class LaneConsistentSearch {
public:
  LaneConsistentSearch(mlir::Value event, LaneAssignments &lanes,
                       EventDistance *distance)
      : event(event), lanes(lanes), distance(distance) {}

  void begin(mlir::Value value) {
    if (++generation == 0) {
      memo.clear();
      generation = 1;
    }
    queryKeys.clear();
    frames.clear();
    decided.reset();
    root = value;
    if (!distance || distance->complete())
      start();
  }

  // Performs one unit of work. Returns the query's answer once it is
  // decided.
  std::optional<bool> step() {
    if (decided)
      return decided;
    if (root) {
      distance->advance();
      if (distance->complete())
        start();
      return decided;
    }
    Frame &frame = frames.back();
    if (frame.use != frame.uses) {
      advanceUse(frame);
      return decided;
    }
    if (auto bucket = frame.buckets.lower_bound(frame.nextDistance);
        bucket != frame.buckets.end()) {
      if (frame.next == bucket->second.size()) {
        frame.nextDistance = bucket->first + 1;
        frame.next = 0;
        return decided;
      }
      Successor successor = bucket->second[frame.next++];
      visit(successor.value, successor.state);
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
  // A state whose uses are walked one result at a time. A use-list search
  // enters each result as it is reached; an event-directed search gathers
  // the results into distance buckets first and then visits the buckets in
  // increasing distance.
  struct Frame {
    CausalMemoKey key;
    mlir::Value::use_iterator use;
    mlir::Value::use_iterator uses;
    std::optional<unsigned> edge;
    unsigned result = 0;
    bool edgeKnown = false;
    llvm::DenseSet<std::pair<mlir::Operation *, unsigned>> expanded;
    std::map<unsigned, llvm::SmallVector<Successor, 2>> buckets;
    unsigned nextDistance = 0;
    unsigned next = 0;
  };
  enum class Entry { Found, Skipped, Pushed };

  mlir::Value event;
  LaneAssignments &lanes;
  EventDistance *distance;
  std::uint64_t generation = 0;
  llvm::DenseMap<CausalMemoKey, MemoEntry, CausalMemoKeyInfo> memo;
  llvm::SmallVector<CausalMemoKey, 64> queryKeys;
  llvm::SmallVector<Frame, 16> frames;
  mlir::Value root;
  std::optional<bool> decided;

  void start() {
    mlir::Value value = root;
    root = {};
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

  void visit(mlir::Value value, unsigned state) {
    if (enter(value, state) == Entry::Found)
      finish(true);
  }

  void advanceUse(Frame &frame) {
    mlir::OpOperand &use = *frame.use;
    mlir::Operation *user = use.getOwner();
    if (!frame.edgeKnown) {
      frame.edgeKnown = true;
      frame.result = 0;
      frame.edge = frame.key.constraints;
      if (auto mux = llvm::dyn_cast<dataflow::MuxOp>(user);
          mux && use.getOperandNumber() != 0)
        frame.edge = lanes.constrain(frame.key.constraints, mux.getSel(),
                                     use.getOperandNumber() - 1);
      if (distance && frame.edge &&
          !frame.expanded.insert({user, *frame.edge}).second)
        frame.edge.reset();
      return;
    }
    if (!frame.edge || frame.result == user->getNumResults()) {
      ++frame.use;
      frame.edgeKnown = false;
      return;
    }
    mlir::Value next = user->getResult(frame.result++);
    const unsigned state = *frame.edge;
    if (!distance) {
      // Entering may grow the frame stack and invalidate the frame.
      visit(next, state);
      return;
    }
    if (std::optional<unsigned> length = distance->lookup(next))
      frame.buckets[*length].push_back({next, state});
  }

  Entry enter(mlir::Value value, unsigned state) {
    if (!value || (distance && !distance->lookup(value)))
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

    CausalMemoKey key{value, lanes.live(state, value)};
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
    Frame frame;
    frame.key = key;
    frame.use = value.use_begin();
    frame.uses = value.use_end();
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
    root = {};
    decided = result;
  }
};

// Decides whether a value causally precedes one event. Two exact searches of
// the same lane-consistent state space advance in lockstep, one unit of work
// each: one follows use-list order, and one first builds the event's reverse
// cone and follows the uses closest to the event. The first to decide
// answers, so neither order's worst case costs more than about twice the
// other's.
class CausalDependencyAnalysis {
public:
  CausalDependencyAnalysis(mlir::Value event, SelectorLiveness &liveness)
      : distance(event), lanes(liveness), useList(event, lanes, nullptr),
        towardEvent(event, lanes, &distance) {}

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
  EventDistance distance;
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
      it->second = std::make_unique<CausalDependencyAnalysis>(event, liveness);
    return it->second->dependsOn(prerequisite);
  }

private:
  SelectorLiveness liveness;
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
