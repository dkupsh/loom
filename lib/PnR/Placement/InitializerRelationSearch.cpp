#include "../InitializerRelationSolver.h"

#include "Common/MappingDebugLog.h"
#include "../InitializerChoiceOrder.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <system_error>

using namespace loom::pnr;
using namespace loom::pnr::detail;

char InitializerRelationInterrupted::ID;

void InitializerRelationInterrupted::log(llvm::raw_ostream &stream) const {
  stream << "Spatial initializer assignment interrupted";
}

std::error_code InitializerRelationInterrupted::convertToErrorCode() const {
  return std::make_error_code(std::errc::operation_canceled);
}

namespace {

llvm::Error modelError(const llvm::Twine &message) {
  return llvm::make_error<llvm::StringError>(
      ("invalid initializer relation model: " + message).str(),
      std::make_error_code(std::errc::invalid_argument));
}

llvm::Error assignmentError(const llvm::Twine &message) {
  return llvm::make_error<llvm::StringError>(
      ("invalid initializer relation assignment: " + message).str(),
      std::make_error_code(std::errc::invalid_argument));
}

} // namespace

std::string InitializerRelationSolver::allDifferentHallFailureMessage() const {
  assert(allDifferentFailureRelation_ < allDifferentSupports_.size());
  return "initializer all-different relation " +
         std::to_string(allDifferentFailureRelation_) +
         " has a Hall deficit: maximum matching " +
         std::to_string(allDifferentFailureMatched_) + "/" +
         std::to_string(
             allDifferentSupports_[allDifferentFailureRelation_].memberCount) +
         ", witness members " +
         std::to_string(allDifferentFailureMemberCount_) + ", witness values " +
         std::to_string(allDifferentFailureValueCount_);
}

InitializerRelationHallWitness
InitializerRelationSolver::allDifferentHallFailureWitness() const {
  assert(allDifferentFailureRelation_ < allDifferentSupports_.size());
  return {allDifferentFailureRelation_, allDifferentFailureMemberDecisions_,
          allDifferentFailureProjectedValues_};
}

PnrIndex InitializerRelationSolver::soleChoice(PnrIndex decision) const {
  assert(domainCounts_[decision] == 1);
  const PnrIndex count =
      decisionChoiceOffsets_[decision + 1] - decisionChoiceOffsets_[decision];
  for (PnrIndex choice = 0; choice < count; ++choice)
    if (choiceActive(decision, choice))
      return choice;
  llvm_unreachable("singleton initializer domain has no active choice");
}

void InitializerRelationSolver::rollback(std::size_t journalMark) {
  clearQueue();
  while (removalJournal_.size() > journalMark) {
    const RemovedChoice removed = removalJournal_.back();
    removalJournal_.pop_back();
    const PnrIndex choice =
        decisionChoiceOffsets_[removed.decision] + removed.localChoice;
    assert(!activeChoices_[choice]);
    activeChoices_[choice] = 1;
    updateBinaryEqualSupport(removed.decision, removed.localChoice, true);
    updateAllDifferentSupport(removed.decision, removed.localChoice, true);
    ++domainCounts_[removed.decision];
  }
}

llvm::Expected<InitializerRelationSolver::SearchResult>
InitializerRelationSolver::search(
    std::uint64_t assignmentLimit, const InitializerChoiceOrdering &ordering,
    ExecutionControlView executionControl,
    llvm::function_ref<llvm::Expected<bool>(llvm::ArrayRef<PnrIndex>)>
        validateCompleteAssignment) {
  if (executionControl.stopRequested())
    return llvm::make_error<InitializerRelationInterrupted>();
  if (!propagate())
    return SearchResult::Contradiction;

  PnrIndex selected = getInvalidPnrIndex();
  PnrIndex selectedCount = getInvalidPnrIndex();
  for (PnrIndex decision = 0; decision < domainCounts_.size(); ++decision) {
    if (decision == ordering.placementOrders.size() &&
        selected != getInvalidPnrIndex())
      break;
    if (domainCounts_[decision] > 1 &&
        domainCounts_[decision] < selectedCount) {
      selected = decision;
      selectedCount = domainCounts_[decision];
    }
  }
  if (selected == getInvalidPnrIndex()) {
    for (const InitializerRelationRecord &relation : model_->relations())
      if (!activeRelationSatisfied(relation))
        return SearchResult::Contradiction;
    for (PnrIndex decision = 0; decision < domainCounts_.size(); ++decision)
      completeAssignment_[decision] = soleChoice(decision);
    auto accepted = validateCompleteAssignment(completeAssignment_);
    if (!accepted)
      return accepted.takeError();
    return *accepted ? SearchResult::Solved : SearchResult::Contradiction;
  }

  const PnrIndex choiceOffset = decisionChoiceOffsets_[selected];
  const PnrIndex choiceCount =
      decisionChoiceOffsets_[selected + 1] - choiceOffset;
  const bool lazy =
      ordering.lazyAttachments && selected >= ordering.placementOrders.size();
  const auto choiceOrder = buildChoiceOrder(selected, ordering, lazy);
  InitializerChoiceCursor cursor(
      choiceOrder, lazy ? ordering.stream : nullptr,
      llvm::MutableArrayRef(choiceFenwick_).slice(choiceOffset, selectedCount));
  for (PnrIndex position = 0; position < selectedCount; ++position) {
    if (assignmentAttempts_ == assignmentLimit)
      return SearchResult::WorkLimit;
    if (llvm::Error error =
            workLedger_.plan(SpatialPnrWorkKind::InitializerAssignment))
      return error;
    if (executionControl.stopRequested())
      return llvm::make_error<InitializerRelationInterrupted>();
    auto selectedChoice = cursor.next();
    if (!selectedChoice)
      return selectedChoice.takeError();
    const std::size_t journalMark = removalJournal_.size();
    bool retainedChoice = true;
    for (PnrIndex choice = 0; choice < choiceCount; ++choice)
      if (choice != *selectedChoice && choiceActive(selected, choice))
        retainedChoice &= removeChoice(selected, choice);
    ++assignmentAttempts_;
    auto result =
        retainedChoice
            ? search(assignmentLimit, ordering, executionControl,
                     validateCompleteAssignment)
            : llvm::Expected<SearchResult>(SearchResult::Contradiction);
    if (!result) {
      auto error = result.takeError();
      if (error.isA<InitializerRelationInterrupted>()) {
        --assignmentAttempts_;
        rollback(journalMark);
      }
      return error;
    }
    if (llvm::Error error =
            workLedger_.consume(SpatialPnrWorkKind::InitializerAssignment))
      return error;
    if (*result != SearchResult::Contradiction)
      return *result;
    rollback(journalMark);
  }
  return SearchResult::Contradiction;
}

llvm::ArrayRef<PnrIndex> InitializerRelationSolver::buildChoiceOrder(
    PnrIndex decision, const InitializerChoiceOrdering &ordering, bool lazy) {
  const PnrIndex choiceOffset = decisionChoiceOffsets_[decision];
  const PnrIndex choiceCount =
      decisionChoiceOffsets_[decision + 1] - choiceOffset;
  PnrIndex activeCount = 0;
  if (decision < ordering.placementOrders.size()) {
    for (PnrIndex choice : ordering.placementOrders[decision])
      if (choiceActive(decision, choice))
        choiceOrder_[choiceOffset + activeCount++] = choice;
    assert(activeCount == domainCounts_[decision]);
    return llvm::ArrayRef(choiceOrder_).slice(choiceOffset, activeCount);
  }
  for (PnrIndex choice = 0; choice < choiceCount; ++choice)
    if (choiceActive(decision, choice))
      canonicalActiveChoices_[choiceOffset + activeCount++] = choice;
  assert(activeCount == domainCounts_[decision]);
  const auto canonical =
      llvm::ArrayRef(canonicalActiveChoices_).slice(choiceOffset, activeCount);
  if (lazy)
    return canonical;

  auto order =
      llvm::MutableArrayRef(choiceOrder_).slice(choiceOffset, activeCount);
  llvm::cantFail(buildInitializerChoiceOrder(
      canonical, ordering.stream, order,
      llvm::MutableArrayRef(choiceFenwick_).slice(choiceOffset, activeCount)));
  if (!ordering.stream && !ordering.preferredChoices.empty()) {
    const PnrIndex preferred = ordering.preferredChoices[decision];
    const auto found = llvm::find(order, preferred);
    if (preferred != getInvalidPnrIndex() && found != order.end()) {
      if (ordering.preference == InitializerChoicePreference::First)
        std::rotate(order.begin(), found, std::next(found));
      else
        std::rotate(found, std::next(found), order.end());
    }
  }
  return order;
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveCanonical(std::uint64_t assignmentLimit) {
  return solve(
      assignmentLimit, {}, {}, {},
      [](llvm::ArrayRef<PnrIndex>) -> llvm::Expected<bool> { return true; });
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveCanonical(
    std::uint64_t assignmentLimit,
    llvm::function_ref<llvm::Expected<bool>(llvm::ArrayRef<PnrIndex>)>
        validateCompleteAssignment) {
  return solve(assignmentLimit, {}, {}, {}, validateCompleteAssignment);
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveCanonicalWithFixedChoices(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> fixedChoices) {
  return solveCanonicalWithFixedChoices(
      assignmentLimit, fixedChoices,
      [](llvm::ArrayRef<PnrIndex>) -> llvm::Expected<bool> { return true; });
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveCanonicalWithReleasedChoices(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> fixedChoices,
    llvm::ArrayRef<PnrIndex> releasedDecisions) {
  return solveCanonicalWithReleasedChoices(
      assignmentLimit, fixedChoices, releasedDecisions,
      [](llvm::ArrayRef<PnrIndex>) -> llvm::Expected<bool> { return true; });
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveCanonicalWithReleasedChoices(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> fixedChoices,
    llvm::ArrayRef<PnrIndex> releasedDecisions,
    llvm::function_ref<llvm::Expected<bool>(llvm::ArrayRef<PnrIndex>)>
        validateCompleteAssignment) {
  return solveReleasedChoices(assignmentLimit, fixedChoices, releasedDecisions,
                              validateCompleteAssignment, nullptr);
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solvePartialWithReleasedChoices(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> fixedChoices,
    llvm::ArrayRef<PnrIndex> releasedDecisions,
    llvm::function_ref<bool(PnrIndex)> checkBoundSubset) {
  return solveReleasedChoices(
      assignmentLimit, fixedChoices, releasedDecisions,
      [](llvm::ArrayRef<PnrIndex>) -> llvm::Expected<bool> { return true; },
      checkBoundSubset);
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveReleasedWithCurrentLast(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> currentChoices,
    llvm::ArrayRef<PnrIndex> releasedDecisions,
    llvm::function_ref<bool(PnrIndex)> includeRelation,
    ExecutionControlView executionControl) {
  return solveReleasedChoices(
      assignmentLimit, currentChoices, releasedDecisions,
      [](llvm::ArrayRef<PnrIndex>) -> llvm::Expected<bool> { return true; },
      nullptr, includeRelation, executionControl);
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveReleasedChoices(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> fixedChoices,
    llvm::ArrayRef<PnrIndex> releasedDecisions,
    llvm::function_ref<llvm::Expected<bool>(llvm::ArrayRef<PnrIndex>)>
        validateCompleteAssignment,
    llvm::function_ref<bool(PnrIndex)> checkBoundSubset,
    llvm::function_ref<bool(PnrIndex)> includeRelation,
    ExecutionControlView executionControl) {
  assignmentAttempts_ = 0;
  if (fixedChoices.size() != domainCounts_.size())
    return assignmentError(
        "fixed choice count does not match the decision domain");

  std::vector<PnrIndex> released(releasedDecisions.begin(),
                                 releasedDecisions.end());
  llvm::sort(released);
  released.erase(std::unique(released.begin(), released.end()), released.end());
  std::vector<std::uint8_t> releasedMarks(domainCounts_.size(), 0);
  for (PnrIndex decision : released) {
    if (decision >= domainCounts_.size())
      return assignmentError("a released decision is outside the domain");
    releasedMarks[decision] = 1;
  }

  for (PnrIndex decision = 0; decision < fixedChoices.size(); ++decision) {
    const PnrIndex fixed = fixedChoices[decision];
    if (fixed == getInvalidPnrIndex()) {
      if (!releasedMarks[decision] && !checkBoundSubset)
        return assignmentError("a retained decision has no fixed choice");
      continue;
    }
    const PnrIndex choiceCount =
        decisionChoiceOffsets_[decision + 1] - decisionChoiceOffsets_[decision];
    if (fixed >= choiceCount)
      return assignmentError("a fixed choice is outside its decision domain");
  }

  std::vector<PnrIndex> reducedDecision(releasedMarks.size(),
                                        getInvalidPnrIndex());
  std::vector<PnrIndex> reducedChoiceCounts;
  reducedChoiceCounts.reserve(released.size());
  for (PnrIndex decision : released) {
    reducedDecision[decision] =
        static_cast<PnrIndex>(reducedChoiceCounts.size());
    reducedChoiceCounts.push_back(decisionChoiceOffsets_[decision + 1] -
                                  decisionChoiceOffsets_[decision]);
  }

  const auto appendReleasedMember = [&](const InitializerRelationMember &member,
                                        InitializerRelationInput &relation) {
    std::vector<PnrIndex> projectedValues;
    const PnrIndex choiceCount = decisionChoiceOffsets_[member.decision + 1] -
                                 decisionChoiceOffsets_[member.decision];
    projectedValues.reserve(choiceCount);
    for (PnrIndex choice = 0; choice < choiceCount; ++choice)
      projectedValues.push_back(model_->projectedValue(member, choice));
    relation.members.push_back({reducedDecision[member.decision],
                                std::move(projectedValues), member.demand});
  };
  const auto appendFixedValue =
      [&](PnrIndex value, InitializerRelationInput &relation) -> llvm::Error {
    if (reducedChoiceCounts.size() == getPnrIndexMax())
      return modelError("projected decision count overflows PnrIndex");
    const PnrIndex decision = static_cast<PnrIndex>(reducedChoiceCounts.size());
    reducedChoiceCounts.push_back(1);
    relation.members.push_back({decision, {value}});
    return llvm::Error::success();
  };
  const auto fixedInfeasible = [](const llvm::Twine &message) -> llvm::Error {
    return llvm::make_error<InitializerRelationSolveFailure>(
        InitializerRelationSolveFailureKind::FixedRootInfeasible,
        message.str());
  };

  std::vector<InitializerRelationInput> reducedRelations;
  reducedRelations.reserve(model_->relations().size());
  const auto modelFixedChoices =
      fixedChoices.take_front(model_->decisionCount());
  for (PnrIndex relationOrdinal = 0;
       relationOrdinal < model_->relations().size(); ++relationOrdinal) {
    if (includeRelation && !includeRelation(relationOrdinal))
      continue;
    const InitializerRelationRecord &record =
        model_->relations()[relationOrdinal];
    const auto members = model_->members(record);
    const auto absent = [&](const InitializerRelationMember &member) {
      return !releasedMarks[member.decision] &&
             fixedChoices[member.decision] == getInvalidPnrIndex();
    };
    if (checkBoundSubset && !checkBoundSubset(relationOrdinal) &&
        llvm::any_of(members, absent))
      continue;
    const bool hasReleasedMember =
        llvm::any_of(members, [&](const InitializerRelationMember &member) {
          return releasedMarks[member.decision] != 0;
        });
    if (!hasReleasedMember) {
      if (!model_->relationSatisfied(relationOrdinal, modelFixedChoices,
                                     bool(checkBoundSubset)))
        return fixedInfeasible(
            "retained initializer choices violate a hard relation");
      continue;
    }

    InitializerRelationInput reduced;
    reduced.kind = record.kind;
    if (record.kind == InitializerRelationKind::Capacity) {
      const auto capacities = model_->valueCapacities(record);
      reduced.valueCapacities.assign(capacities.begin(), capacities.end());
      for (const InitializerRelationMember &member : members) {
        if (absent(member))
          continue;
        if (releasedMarks[member.decision]) {
          appendReleasedMember(member, reduced);
          continue;
        }
        const PnrIndex value =
            model_->projectedValue(member, fixedChoices[member.decision]);
        if (member.demand > reduced.valueCapacities[value])
          return fixedInfeasible(
              "retained initializer choices exceed relation capacity");
        reduced.valueCapacities[value] -= member.demand;
      }
      reducedRelations.push_back(std::move(reduced));
      continue;
    }

    std::optional<PnrIndex> equalFixedValue;
    std::vector<PnrIndex> disjointFixedValues;
    if (record.kind == InitializerRelationKind::Disjoint)
      disjointFixedValues.reserve(members.size());
    for (const InitializerRelationMember &member : members) {
      if (absent(member))
        continue;
      if (releasedMarks[member.decision]) {
        appendReleasedMember(member, reduced);
        continue;
      }
      const PnrIndex value =
          model_->projectedValue(member, fixedChoices[member.decision]);
      if (record.kind == InitializerRelationKind::Equal) {
        if (equalFixedValue && *equalFixedValue != value)
          return fixedInfeasible(
              "retained initializer choices violate equality");
        equalFixedValue = value;
        continue;
      }
      if (llvm::is_contained(disjointFixedValues, value))
        return fixedInfeasible(
            "retained initializer choices violate disjointness");
      disjointFixedValues.push_back(value);
    }
    if (equalFixedValue) {
      if (llvm::Error error = appendFixedValue(*equalFixedValue, reduced))
        return std::move(error);
    } else {
      for (PnrIndex value : disjointFixedValues)
        if (llvm::Error error = appendFixedValue(value, reduced))
          return std::move(error);
    }
    reducedRelations.push_back(std::move(reduced));
  }

  auto reducedModel = InitializerRelationModel::create(
      std::move(reducedChoiceCounts), std::move(reducedRelations));
  if (!reducedModel)
    return reducedModel.takeError();
  const auto projectChoices = [&](llvm::ArrayRef<PnrIndex> reducedChoices) {
    std::vector<PnrIndex> projected(fixedChoices.begin(), fixedChoices.end());
    for (auto [local, decision] : llvm::enumerate(released))
      projected[decision] = reducedChoices[local];
    return projected;
  };
  InitializerRelationSolver reducedSolver(*reducedModel, {}, workLedger_);
  std::vector<PnrIndex> currentChoices;
  if (includeRelation) {
    currentChoices.assign(reducedModel->decisionCount(), getInvalidPnrIndex());
    for (auto [local, decision] : llvm::enumerate(released))
      currentChoices[local] = fixedChoices[decision];
  }
  auto reducedResult = reducedSolver.solve(
      assignmentLimit,
      {.preferredChoices = currentChoices,
       .preference = InitializerChoicePreference::Last},
      executionControl, {},
      [&](llvm::ArrayRef<PnrIndex> reducedChoices) -> llvm::Expected<bool> {
        return validateCompleteAssignment(projectChoices(reducedChoices));
      });
  assignmentAttempts_ = reducedSolver.assignmentAttempts();
  if (!reducedResult) {
    llvm::Error translated = llvm::handleErrors(
        reducedResult.takeError(),
        [&](const InitializerRelationSolveFailure &failure) -> llvm::Error {
          std::string message;
          llvm::raw_string_ostream stream(message);
          failure.log(stream);
          return llvm::make_error<InitializerRelationSolveFailure>(
              failure.kind() == InitializerRelationSolveFailureKind::WorkLimit
                  ? InitializerRelationSolveFailureKind::WorkLimit
                  : InitializerRelationSolveFailureKind::FixedRootInfeasible,
              stream.str());
        });
    return std::move(translated);
  }

  InitializerRelationSolveResult solved;
  solved.choices = projectChoices(reducedResult->choices);
  if (!checkBoundSubset && !includeRelation)
    if (llvm::Error error = model_->verifyChoices(
            llvm::ArrayRef(solved.choices).take_front(model_->decisionCount())))
      return std::move(error);
  solved.assignmentAttempts = reducedResult->assignmentAttempts;
  return solved;
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveCanonicalWithFixedChoices(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> fixedChoices,
    llvm::function_ref<llvm::Expected<bool>(llvm::ArrayRef<PnrIndex>)>
        validateCompleteAssignment) {
  return solveCanonicalWithFixedAndPreferredChoices(
      assignmentLimit, fixedChoices, {}, validateCompleteAssignment);
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveCanonicalWithPreferredChoices(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> preferredChoices) {
  return solveCanonicalWithPreferredChoices(
      assignmentLimit, preferredChoices,
      [](llvm::ArrayRef<PnrIndex>) -> llvm::Expected<bool> { return true; });
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveCanonicalWithPreferredChoices(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> preferredChoices,
    llvm::function_ref<llvm::Expected<bool>(llvm::ArrayRef<PnrIndex>)>
        validateCompleteAssignment) {
  std::vector<PnrIndex> fixed(domainCounts_.size(), getInvalidPnrIndex());
  return solveCanonicalWithFixedAndPreferredChoices(
      assignmentLimit, fixed, preferredChoices, validateCompleteAssignment);
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveCanonicalWithFixedAndPreferredChoices(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> fixedChoices,
    llvm::ArrayRef<PnrIndex> preferredChoices) {
  return solveCanonicalWithFixedAndPreferredChoices(
      assignmentLimit, fixedChoices, preferredChoices,
      [](llvm::ArrayRef<PnrIndex>) -> llvm::Expected<bool> { return true; });
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveCanonicalWithFixedAndPreferredChoices(
    std::uint64_t assignmentLimit, llvm::ArrayRef<PnrIndex> fixedChoices,
    llvm::ArrayRef<PnrIndex> preferredChoices,
    llvm::function_ref<llvm::Expected<bool>(llvm::ArrayRef<PnrIndex>)>
        validateCompleteAssignment) {
  return solve(assignmentLimit, {.preferredChoices = preferredChoices}, {},
               fixedChoices, validateCompleteAssignment, true);
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveWithOrdering(
    std::uint64_t assignmentLimit, const InitializerChoiceOrdering &ordering,
    ExecutionControlView executionControl,
    llvm::ArrayRef<PnrIndex> fixedChoices) {
  return solve(
      assignmentLimit, ordering, executionControl, fixedChoices,
      [](llvm::ArrayRef<PnrIndex>) -> llvm::Expected<bool> { return true; },
      !fixedChoices.empty());
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveDiversified(
    std::uint64_t assignmentLimit,
    DeterministicPnrRandomStream &diversificationStream) {
  return solveDiversified(
      assignmentLimit, diversificationStream,
      [](llvm::ArrayRef<PnrIndex>) -> llvm::Expected<bool> { return true; });
}

llvm::Expected<InitializerRelationSolveResult>
InitializerRelationSolver::solveDiversified(
    std::uint64_t assignmentLimit,
    DeterministicPnrRandomStream &diversificationStream,
    llvm::function_ref<llvm::Expected<bool>(llvm::ArrayRef<PnrIndex>)>
        validateCompleteAssignment) {
  return solve(assignmentLimit, {.stream = &diversificationStream}, {}, {},
               validateCompleteAssignment);
}

llvm::Expected<InitializerRelationSolveResult> InitializerRelationSolver::solve(
    std::uint64_t assignmentLimit, const InitializerChoiceOrdering &ordering,
    ExecutionControlView executionControl,
    llvm::ArrayRef<PnrIndex> fixedChoices,
    llvm::function_ref<llvm::Expected<bool>(llvm::ArrayRef<PnrIndex>)>
        validateCompleteAssignment,
    bool fixedRoot) {
  assignmentAttempts_ = 0;
  if (fixedRoot && fixedChoices.size() != domainCounts_.size())
    return assignmentError(
        "fixed choice count does not match the decision domain");
  if (ordering.placementOrders.size() > domainCounts_.size())
    return assignmentError("placement ordering exceeds the decision domain");
  std::vector<std::uint8_t> seen;
  for (auto [decision, order] : llvm::enumerate(ordering.placementOrders)) {
    const PnrIndex count =
        decisionChoiceOffsets_[decision + 1] - decisionChoiceOffsets_[decision];
    if (order.size() != count)
      return assignmentError(
          "placement ordering does not cover the choice domain");
    seen.assign(count, 0);
    for (PnrIndex choice : order) {
      if (choice >= count || seen[choice])
        return assignmentError(
            "placement ordering repeats or has a foreign choice");
      seen[choice] = 1;
    }
  }
  const auto preferredChoices = ordering.preferredChoices;
  if (!preferredChoices.empty() &&
      preferredChoices.size() != domainCounts_.size())
    return assignmentError(
        "preferred choice count does not match the decision domain");
  for (PnrIndex decision = 0; decision < preferredChoices.size(); ++decision) {
    const PnrIndex preferred = preferredChoices[decision];
    if (preferred != getInvalidPnrIndex() &&
        preferred >= decisionChoiceOffsets_[decision + 1] -
                         decisionChoiceOffsets_[decision])
      return assignmentError(
          "a preferred choice is outside its decision domain");
  }
  if (executionControl.stopRequested())
    return llvm::make_error<InitializerRelationInterrupted>();
  if (rootCardinalityContradiction_)
    return llvm::make_error<InitializerRelationSolveFailure>(
        InitializerRelationSolveFailureKind::ProvenInfeasible,
        "initializer all-different relation has fewer values than members",
        rootCardinalityFailure_);

  reset();
  for (PnrIndex decision = 0; decision < fixedChoices.size(); ++decision) {
    const PnrIndex fixed = fixedChoices[decision];
    if (fixed == getInvalidPnrIndex())
      continue;
    const PnrIndex choiceCount =
        decisionChoiceOffsets_[decision + 1] - decisionChoiceOffsets_[decision];
    if (fixed >= choiceCount)
      return assignmentError("a fixed choice is outside its decision domain");
    for (PnrIndex choice = 0; choice < choiceCount; ++choice)
      if (choice != fixed && !removeChoice(decision, choice))
        return llvm::make_error<InitializerRelationSolveFailure>(
            InitializerRelationSolveFailureKind::FixedRootInfeasible,
            "Spatial initializer fixed choices are infeasible");
  }
  auto result = search(assignmentLimit, ordering, executionControl,
                       validateCompleteAssignment);
  if (!result)
    return result.takeError();
  if (*result == SearchResult::WorkLimit)
    return llvm::make_error<InitializerRelationSolveFailure>(
        InitializerRelationSolveFailureKind::WorkLimit,
        "Spatial initializer exhausted its assignment work limit");
  if (*result == SearchResult::Contradiction) {
    const auto kind =
        fixedRoot ? InitializerRelationSolveFailureKind::FixedRootInfeasible
                  : InitializerRelationSolveFailureKind::ProvenInfeasible;
    if (allDifferentFailureAtInitialPropagation_)
      return llvm::make_error<InitializerRelationSolveFailure>(
          kind, allDifferentHallFailureMessage(),
          allDifferentHallFailureWitness());
    return llvm::make_error<InitializerRelationSolveFailure>(
        kind, fixedRoot ? "Spatial initializer fixed choices are infeasible"
                        : "initializer assignment domain is infeasible");
  }

  InitializerRelationSolveResult solved;
  solved.choices.reserve(domainCounts_.size());
  for (PnrIndex decision = 0; decision < domainCounts_.size(); ++decision)
    solved.choices.push_back(soleChoice(decision));
  solved.assignmentAttempts = assignmentAttempts_;
  return solved;
}
