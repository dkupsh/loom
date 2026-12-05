#include "PnR/SpatialCorrection.h"

#include "Observation/CorrectionObservationInternal.h"

#include "SpatialBindingRelationModel.h"
#include "SpatialCorrectionInternal.h"

#include "PnR/MappingObjective.h"

#include "llvm/Support/CheckedArithmetic.h"

namespace loom::pnr {
namespace {

llvm::Error correctionError(const llvm::Twine &message) {
  return llvm::createStringError(
      std::make_error_code(std::errc::invalid_argument),
      "Spatial correction: " + message);
}

llvm::Expected<bool> strictlyBetter(const SpatialCandidateState &candidate,
                                    const dse::ObjectiveVector &objective,
                                    const dse::ObjectiveVector &previous) {
  auto compared = candidate.problem().objectiveProgram().compareSelectedRank(
      objective, {}, previous, {});
  if (!compared)
    return compared.takeError();
  return *compared < 0;
}

} // namespace

char SpatialUnsupportedCorrectionAction::ID;

void SpatialUnsupportedCorrectionAction::log(llvm::raw_ostream &stream) const {
  stream << "unsupported Spatial correction action (" << action_.anchor << ", "
         << action_.value << ')';
}

std::error_code SpatialUnsupportedCorrectionAction::convertToErrorCode() const {
  return std::make_error_code(std::errc::invalid_argument);
}

llvm::Expected<std::uint64_t>
spatialCorrectionStepLimit(const ResolvedPnrCorrectionPolicy &policy,
                           std::uint64_t count) {
  if (policy.stepLimitFloor == 0 || policy.noProgressStepLimit == 0)
    return correctionError("step floor and no-progress limit must be positive");
  const auto scaled = llvm::checkedMulUnsigned(policy.stepsPerAnchor, count);
  if (!scaled)
    return correctionError(
        "steps per anchor times realization count overflows");
  return std::max(policy.stepLimitFloor, *scaled);
}

std::optional<SpatialCorrectionEnding>
spatialCorrectionStepEnding(const ResolvedPnrSearchPolicy &search,
                            std::uint64_t steps, std::uint64_t stepLimit,
                            std::uint64_t nonImprovingSteps,
                            bool committedFeasible) {
  if (committedFeasible &&
      search.completionGoal == ResolvedPnrCompletionGoal::FirstVerifiedCandidate)
    return SpatialCorrectionEnding::FirstFeasible;
  if (steps == stepLimit)
    return SpatialCorrectionEnding::StepLimitReached;
  if (nonImprovingSteps == search.correctionPolicy()->noProgressStepLimit)
    return SpatialCorrectionEnding::NoProgressLimitReached;
  return std::nullopt;
}

llvm::Expected<std::uint64_t>
spatialCorrectionShortestRun(const ResolvedPnrSearchPolicy &search,
                             std::uint64_t anchors) {
  const auto *policy = search.correctionPolicy();
  if (!policy)
    return correctionError("slot search does not select learned correction");
  auto limit = spatialCorrectionStepLimit(*policy, anchors);
  if (!limit)
    return limit.takeError();
  // The earliest step at which each ending of spatialCorrectionStepEnding
  // can hold: a feasible commit ends the first step under the first-verified
  // goal; otherwise the step limit, or a non-improving streak, which grows by
  // at most one per step, reaching the no-progress limit.
  if (search.completionGoal == ResolvedPnrCompletionGoal::FirstVerifiedCandidate)
    return 1;
  return std::min(*limit, policy->noProgressStepLimit);
}

llvm::Expected<std::uint64_t> spatialCorrectionInputStepLimit(
    const ResolvedPnrCorrectionPolicy &policy,
    const mapping::TechMappingView &techMapping) {
  const auto count = llvm::checkedAddUnsigned<std::uint64_t>(
      techMapping.computeRealizations().size(),
      techMapping.memoryRealizations().size());
  if (!count)
    return correctionError("correction realization count overflows");
  return spatialCorrectionStepLimit(policy, *count);
}

llvm::Expected<SpatialCorrectionStartKind>
SpatialCorrectionRun::start(FrozenSpatialPnrProblemHandle problem,
                            SpatialPnrWorkLedgerView work,
                            ExecutionControlView control) {
  if (started_ || candidate_ || !problem)
    return correctionError("cannot start a correction run with this problem");
  const auto *policy = problem->config().policy().search.correctionPolicy();
  if (!policy)
    return correctionError("slot search does not select learned correction");
  if (auto limit = spatialCorrectionStepLimit(
          *policy, problem->bindingRelations().realizationDecisionCount());
      !limit)
    return limit.takeError();
  work_ = work;
  control_ = control;
  auto start = createSpatialCorrectionStart(problem, executor_, work, control);
  if (!start)
    return start.takeError();
  candidate_ = std::move(start->candidate);
  startSemanticLimitReached_ = start->semanticLimitReached;
  statistics_.unplaced =
      candidate_ ? candidate_->unplacedCount()
                 : problem->bindingRelations().realizationDecisionCount();
  if (start->kind != SpatialCorrectionStartKind::Ready)
    return start->kind;
  if (llvm::Error error = begin())
    return std::move(error);
  return start->kind;
}

llvm::Error SpatialCorrectionRun::start(const SpatialCandidateCapture &root,
                                        SpatialPnrWorkLedgerView work,
                                        ExecutionControlView control) {
  if (started_ || candidate_)
    return correctionError("a correction run has already started");
  const auto *problem = root.problem();
  if (!problem || !problem->config().policy().search.correctionPolicy())
    return correctionError("capture does not select learned correction");
  if (const auto &failure = correctionObservationAdmission(*problem))
    return correctionError(describeCorrectionObservationFailure(*failure));
  auto restored = executor_.restoreCandidate(root, work, control);
  if (!restored)
    return restored.takeError();
  candidate_ = std::move(*restored);
  if (llvm::Error error = candidate_->enableUnbinding())
    return error;
  work_ = work;
  control_ = control;
  return begin();
}

llvm::Error SpatialCorrectionRun::begin() {
  const auto &search = candidate().problem().config().policy().search;
  const auto *policy = search.correctionPolicy();
  if (!policy)
    return correctionError("slot search does not select learned correction");

  const auto &model = candidate().problem().bindingRelations();
  anchors_ = detail::spatialCorrectionAnchors(candidate().problem());

  auto limit = spatialCorrectionStepLimit(*policy, anchors_.size());
  if (!limit)
    return limit.takeError();
  if (!anchors_.empty() && *limit > decisions_.max_size())
    return correctionError("step limit exceeds native decision capacity");
  stepLimit_ = *limit;
  for (PnrIndex decision = 0; decision < model.computeDecisionCount();
       ++decision)
    if (model.computeChoices(decision).size() <= 1 &&
        !currentValue({SpatialRealizationKind::Compute, decision}))
      return correctionError(
          "correction root omits a fixed compute realization");
  for (PnrIndex decision = 0; decision < model.memoryDecisionCount();
       ++decision)
    if (model.memoryChoices(decision).size() <= 1 &&
        !currentValue({SpatialRealizationKind::Memory, decision}))
      return correctionError(
          "correction root omits a fixed memory realization");

  auto measures = detail::projectCorrectionMeasures(candidate());
  if (!measures)
    return measures.takeError();
  startMeasures_ = *measures;
  statistics_.startObjective = objective();
  statistics_.unplaced = candidate().unplacedCount();
  fewestUnplaced_ = statistics_.unplaced;
  bestObjective_ = objective();
  if (llvm::Error error = retainIncumbents())
    return error;
  if (anchors_.empty())
    statistics_.ending = SpatialCorrectionEnding::NoAnchors;
  started_ = true;
  return llvm::Error::success();
}

llvm::Error SpatialCorrectionRun::retainIncumbents() {
  if (!candidate().isComplete())
    return llvm::Error::success();
  const auto improves = [&](const auto &entry) -> llvm::Expected<bool> {
    return entry ? strictlyBetter(candidate(), objective(), entry->objective)
                 : llvm::Expected<bool>(true);
  };
  auto improvesComplete = improves(complete_);
  if (!improvesComplete)
    return improvesComplete.takeError();
  if (*improvesComplete) {
    auto capture = executor_.captureCandidate();
    if (!capture)
      return capture.takeError();
    complete_.emplace(CompleteIncumbent{std::move(*capture), objective()});
  }
  if (candidate().unroutedObligationCount() != 0)
    return llvm::Error::success();
  auto improvesRouted = improves(routed_);
  if (!improvesRouted)
    return improvesRouted.takeError();
  auto feasible = spatialMappingViolationsAreZero(candidate());
  if (!feasible)
    return feasible.takeError();
  bool improvesFeasible = false;
  if (*feasible) {
    auto improvement = improves(feasible_);
    if (!improvement)
      return improvement.takeError();
    improvesFeasible = *improvement;
  }
  if (*improvesRouted || improvesFeasible) {
    auto snapshot = candidate().snapshot();
    if (!snapshot)
      return snapshot.takeError();
    RoutedIncumbent retained{std::make_shared<const SpatialCandidateSnapshot>(
                                 std::move(*snapshot)),
                             objective()};
    if (*improvesRouted)
      routed_ = retained;
    if (improvesFeasible)
      feasible_ = std::move(retained);
  }
  return llvm::Error::success();
}

llvm::Expected<bool> SpatialCorrectionRun::recordImprovement() {
  statistics_.unplaced = candidate().unplacedCount();
  bool improved = statistics_.unplaced < fewestUnplaced_;
  if (statistics_.unplaced == fewestUnplaced_) {
    auto better = strictlyBetter(candidate(), objective(), *bestObjective_);
    if (!better)
      return better.takeError();
    improved = *better;
  }
  if (improved) {
    bestObjective_ = objective();
    fewestUnplaced_ = statistics_.unplaced;
  }
  return improved;
}

llvm::Expected<SpatialCorrectionStep> SpatialCorrectionRun::apply(
    SpatialCorrectionAction action,
    std::optional<SpatialCorrectionResolution> &resolution) {
  using Resolution = SpatialCorrectionResolution;
  using Outcome = SpatialCorrectionProbeOutcome;
  auto mutation = detail::resolveSpatialCorrectionMutation(*this, action);
  resolution = mutation.resolution;
  if (mutation.resolution == Resolution::Refusal)
    return SpatialCorrectionStep{Resolution::Refusal, Outcome::NotProbed, {}};

  if (llvm::Error error =
          executor_.verifyRealizationOverlay(candidate(), mutation.actions)) {
    auto unhandled = llvm::handleErrors(
        std::move(error),
        [&](std::unique_ptr<SpatialActionTransitionFailure> e) -> llvm::Error {
          if (e->kind() != SpatialActionTransitionFailureKind::IntrinsicInvalid)
            return llvm::Error(std::move(e));
          return llvm::Error::success();
        });
    if (unhandled)
      return std::move(unhandled);
    resolution = Resolution::Refusal;
    return SpatialCorrectionStep{Resolution::Refusal, Outcome::NotProbed, {}};
  }

  constexpr auto context = SpatialActionExecutionContext::LearnedCorrection;
  auto probe = mutation.resolution == Resolution::Move
                   ? executor_.probe(*candidate_, mutation.actions.front(),
                                     context)
                   : executor_.probeBatch(*candidate_, mutation.actions,
                                          context);
  if (!probe) {
    Outcome outcome = Outcome::Internal;
    auto unhandled = llvm::handleErrors(
        probe.takeError(), [&](const SpatialActionTransitionFailure &failure) {
          switch (failure.kind()) {
          case SpatialActionTransitionFailureKind::IntrinsicInvalid:
            outcome = Outcome::IntrinsicInvalid;
            break;
          case SpatialActionTransitionFailureKind::WorkLimit:
            outcome = Outcome::WorkLimit;
            break;
          case SpatialActionTransitionFailureKind::Interrupted:
            outcome = Outcome::Interrupted;
            break;
          }
        });
    if (unhandled)
      return std::move(unhandled);
    return SpatialCorrectionStep{mutation.resolution, outcome, {}};
  }
  const auto difference = probe->energyDifference();
  if (llvm::Error error = probe->commit())
    return std::move(error);
  return SpatialCorrectionStep{mutation.resolution, Outcome::Committed,
                               difference};
}

llvm::Expected<SpatialCorrectionStep>
SpatialCorrectionRun::step(SpatialCorrectionAction action) {
  using Outcome = SpatialCorrectionProbeOutcome;
  using Resolution = SpatialCorrectionResolution;
  if (!started_ || statistics_.ending || interrupted_)
    return correctionError("no active step boundary");
  if (!supports(action))
    return llvm::make_error<SpatialUnsupportedCorrectionAction>(action);
  if (llvm::Error error = work_.plan(SpatialPnrWorkKind::CorrectionStep))
    return std::move(error);

  const auto ordinal = decisions_.size();
  std::optional<SpatialCorrectionResolution> resolution;
  auto result = apply(action, resolution);
  detail::emitSpatialCorrectionStep(
      restartOrdinal_, ordinal, action, anchors_[action.anchor], resolution,
      result ? result->outcome : Outcome::Internal,
      result ? result->energyDifference : dse::ObjectiveSignedDifference{});
  if (!result)
    return result.takeError();
  if (result->outcome == Outcome::Interrupted) {
    interrupted_ = true;
    return *result;
  }
  if (llvm::Error error = work_.consume(SpatialPnrWorkKind::CorrectionStep))
    return std::move(error);
  decisions_.push_back(action);

  statistics_.committed += result->outcome == Outcome::Committed;
  statistics_.refused += result->outcome != Outcome::Committed;
  statistics_.moves += result->resolution == Resolution::Move;
  statistics_.exchanges += result->resolution == Resolution::Exchange;
  statistics_.displacements += result->resolution == Resolution::Displace;
  if (result->outcome == Outcome::Committed) {
    auto improved = recordImprovement();
    if (!improved)
      return improved.takeError();
    result->improving = *improved;
    if (llvm::Error error = retainIncumbents())
      return std::move(error);
  }
  nonImprovingSteps_ = result->improving ? 0 : nonImprovingSteps_ + 1;

  statistics_.ending = spatialCorrectionStepEnding(
      candidate().problem().config().policy().search, decisions_.size(),
      stepLimit_, nonImprovingSteps_,
      result->outcome == Outcome::Committed && feasible_);
  return *result;
}

llvm::Error SpatialCorrectionRun::run(DecisionSource decode) {
  if (!started_ || interrupted_)
    return correctionError("no active correction run");
  while (!statistics_.ending) {
    if (control_.stopRequested()) {
      interrupted_ = true;
      break;
    }
    auto action = decode(*this);
    if (!action)
      return action.takeError();
    auto result = step(*action);
    if (!result)
      return result.takeError();
    if (interrupted_)
      break;
  }
  return llvm::Error::success();
}

llvm::Expected<std::optional<SpatialCorrectionHandoff>>
SpatialCorrectionRun::handoff() {
  if (!statistics_.ending)
    return correctionError("incumbent handoff requires a correction ending");

  using Kind = SpatialCorrectionHandoffKind;
  const auto materialize = [&](Kind kind, const RoutedIncumbent &incumbent)
      -> llvm::Expected<std::optional<SpatialCorrectionHandoff>> {
    auto state =
        SpatialCandidateState::materialize(*incumbent.snapshot);
    if (!state)
      return state.takeError();
    auto recomputed = (*state)->problem().objectiveProgram().evaluate(**state);
    if (!recomputed)
      return recomputed.takeError();
    if (recomputed->codes() != incumbent.objective.codes())
      return correctionError("routed incumbent objective changed at handoff");
    return SpatialCorrectionHandoff{kind, std::move(*state),
                                    incumbent.objective};
  };
  if (feasible_)
    return materialize(Kind::Feasible, *feasible_);
  if (routed_)
    return materialize(Kind::Routed, *routed_);
  if (!complete_)
    return std::nullopt;
  SpatialActionExecutorScratch restorer;
  auto state = restorer.restoreCandidate(complete_->capture);
  if (!state)
    return state.takeError();
  if (restorer.currentObjective().codes() != complete_->objective.codes())
    return correctionError("captured incumbent objective changed at handoff");
  return SpatialCorrectionHandoff{Kind::Complete, std::move(*state),
                                  complete_->objective};
}

} // namespace loom::pnr
