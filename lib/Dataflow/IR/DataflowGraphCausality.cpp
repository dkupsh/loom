#include "DataflowGraphCausality.h"

#include "Dataflow/IR/DataflowActorSemantics.h"
#include "Dataflow/IR/DataflowOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <deque>
#include <memory>
#include <optional>
#include <vector>

namespace {

// A Demux result exists only on its selector lane, and a Mux data operand
// reaches the result only on its selector lane.
struct LaneRequirement {
  mlir::Value selector;
  unsigned lane;
};

std::optional<LaneRequirement> valueRequirement(mlir::Value value) {
  auto result = llvm::dyn_cast<mlir::OpResult>(value);
  if (!result)
    return std::nullopt;
  auto demux = llvm::dyn_cast<dataflow::DemuxOp>(result.getOwner());
  if (!demux)
    return std::nullopt;
  return LaneRequirement{demux.getSel(), result.getResultNumber()};
}

std::optional<LaneRequirement> useRequirement(mlir::OpOperand &use) {
  auto mux = llvm::dyn_cast<dataflow::MuxOp>(use.getOwner());
  if (!mux || use.getOperandNumber() == 0)
    return std::nullopt;
  return LaneRequirement{mux.getSel(), use.getOperandNumber() - 1};
}

unsigned laneCount(mlir::Value selector) {
  unsigned lanes = 0;
  for (mlir::OpOperand &use : selector.getUses()) {
    if (use.getOperandNumber() != 0)
      continue;
    if (auto demux = llvm::dyn_cast<dataflow::DemuxOp>(use.getOwner()))
      lanes = std::max(lanes, demux->getNumResults());
    else if (auto mux = llvm::dyn_cast<dataflow::MuxOp>(use.getOwner()))
      lanes = std::max(lanes, mux->getNumOperands() - 1);
  }
  return lanes;
}

using LaneAssignment = llvm::SmallDenseMap<mlir::Value, unsigned, 8>;

bool admits(const LaneAssignment &fixed,
            const std::optional<LaneRequirement> &requirement) {
  if (!requirement)
    return true;
  auto it = fixed.find(requirement->selector);
  return it == fixed.end() || it->second == requirement->lane;
}

// Decides whether some path from a value reaches the event while every
// selector keeps one lane along the whole path. Each search finds a path that
// respects the lanes fixed so far and ignores the others. A path whose free
// selectors never disagree is a witness. Otherwise the search branches over
// the lanes of one conflicting selector. Each branch fixes one more selector,
// and a consistent path survives in the branch that fixes its own lanes, so
// the search is exact and terminates.
class CausalDependencyAnalysis {
public:
  explicit CausalDependencyAnalysis(mlir::Value event) : event(event) {
    // A value can reach the event only through the defining operations'
    // operands, regardless of lanes.
    llvm::SmallVector<mlir::Value, 32> worklist{event};
    reachesEvent.insert(event);
    while (!worklist.empty()) {
      mlir::Operation *owner = worklist.pop_back_val().getDefiningOp();
      if (!owner)
        continue;
      for (mlir::Value operand : owner->getOperands())
        if (reachesEvent.insert(operand).second)
          worklist.push_back(operand);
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
  mlir::Value event;
  llvm::DenseSet<mlir::Value> reachesEvent;
  llvm::DenseMap<mlir::Value, bool> answers;

  bool reaches(mlir::Value start) {
    if (!start)
      return false;
    auto [known, inserted] = answers.try_emplace(start, false);
    if (!inserted)
      return known->second;
    bool result = search(start);
    answers[start] = result;
    return result;
  }

  bool search(mlir::Value start) {
    if (!reachesEvent.contains(start))
      return false;
    std::vector<LaneAssignment> branches(1);
    while (!branches.empty()) {
      LaneAssignment fixed = std::move(branches.back());
      branches.pop_back();
      std::optional<mlir::Value> conflict = findPath(start, fixed);
      if (!conflict)
        continue;
      if (!*conflict)
        return true;
      for (unsigned lane = laneCount(*conflict); lane-- != 0;) {
        LaneAssignment child = fixed;
        child.try_emplace(*conflict, lane);
        branches.push_back(std::move(child));
      }
    }
    return false;
  }

  // Returns std::nullopt when no path respects the fixed lanes, a null value
  // for a consistent path, or the first free selector that the path assigns
  // two lanes.
  std::optional<mlir::Value> findPath(mlir::Value start,
                                      const LaneAssignment &fixed) {
    if (!admits(fixed, valueRequirement(start)))
      return std::nullopt;
    struct Step {
      mlir::Value predecessor;
      std::optional<LaneRequirement> edge;
    };
    llvm::DenseMap<mlir::Value, Step> parent;
    parent.try_emplace(start, Step{});
    std::deque<mlir::Value> queue{start};
    bool found = start == event;
    while (!queue.empty() && !found) {
      mlir::Value value = queue.front();
      queue.pop_front();
      for (mlir::OpOperand &use : value.getUses()) {
        std::optional<LaneRequirement> edge = useRequirement(use);
        if (!admits(fixed, edge))
          continue;
        for (mlir::Value next : use.getOwner()->getResults()) {
          if (!reachesEvent.contains(next) ||
              !admits(fixed, valueRequirement(next)) ||
              !parent.try_emplace(next, Step{value, edge}).second)
            continue;
          if (next == event) {
            found = true;
            break;
          }
          queue.push_back(next);
        }
        if (found)
          break;
      }
    }
    if (!found)
      return std::nullopt;

    llvm::SmallDenseMap<mlir::Value, unsigned, 8> lanes;
    auto conflicts = [&](const std::optional<LaneRequirement> &requirement) {
      if (!requirement || fixed.count(requirement->selector))
        return false;
      auto [it, inserted] =
          lanes.try_emplace(requirement->selector, requirement->lane);
      return !inserted && it->second != requirement->lane;
    };
    for (mlir::Value value = event; value;) {
      if (conflicts(valueRequirement(value)))
        return valueRequirement(value)->selector;
      const Step &step = parent.find(value)->second;
      if (conflicts(step.edge))
        return step.edge->selector;
      value = step.predecessor;
    }
    return mlir::Value();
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
