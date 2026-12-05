#include "CorrectionEnvironmentInternal.h"
#include "CorrectionReward.h"

#include "Generator/SpatialPnrAccounting.h"
#include "PnR/SpatialAnnealingSearch.h"
#include "PnR/SpatialPnrStages.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/SHA256.h"

#include <cmath>
#include <limits>

namespace loom::pnr {
namespace {

using namespace correction_detail;
using Failure = CorrectionEnvironmentFailure;
using Owner = InternalSpatialPnrGenerationReason;

bool validSplit(CorrectionSplit split) {
  switch (split) {
  case CorrectionSplit::Train:
  case CorrectionSplit::Validation:
  case CorrectionSplit::Test:
    return true;
  }
  return false;
}

llvm::Expected<std::vector<dse::ObjectiveWideValue>>
scoringTuple(const ResolvedCorrectionEnvironmentView &view,
             const SpatialCandidateState &candidate,
             const dse::ObjectiveVector &objective, bool feasible) {
  const auto &program = candidate.problem().objectiveProgram();
  auto measures = weightedLevels(program, objective, view.measureLevels());
  if (!measures)
    return measures.takeError();
  if (feasible)
    return measures;
  auto violations = weightedLevels(program, objective, view.violationLevels());
  if (!violations)
    return violations.takeError();
  std::vector<dse::ObjectiveWideValue> tuple{{0, candidate.unplacedCount()}};
  llvm::append_range(tuple, *violations);
  llvm::append_range(tuple, *measures);
  return tuple;
}

} // namespace

llvm::Expected<std::vector<dse::ObjectiveWideValue>>
correction_detail::weightedLevels(const MappingObjectiveProgram &program,
                                  const dse::ObjectiveVector &objective,
                                  llvm::ArrayRef<std::uint32_t> ordinals) {
  std::vector<dse::ObjectiveWideValue> values;
  values.reserve(ordinals.size());
  for (auto ordinal : ordinals) {
    auto value = program.weightedLevelValue(objective, ordinal);
    if (!value)
      return value.takeError();
    values.push_back(*value);
  }
  return values;
}

CorrectionCorpusReplay CorrectionCorpusReplay::current() {
  return {spatialCorrectionDescriptor, spatialAnnealingDescriptor};
}

llvm::Error CorrectionCorpusReplay::validate() const {
  const auto expected = current();
  if (correction != expected.correction || annealing != expected.annealing)
    return fail(Failure::ReplayDescriptor,
                "recorded corpus replay does not match");
  return llvm::Error::success();
}

llvm::Expected<std::shared_ptr<const CorrectionCorpus>> CorrectionCorpus::admit(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionEnvironmentIdentity &identity, CorrectionConfigBytes config,
    CorrectionConfigBytes counterpart, CorrectionSplit split,
    CorrectionCorpusReplay replay,
    llvm::ArrayRef<CorrectionAdmittedRootFile> files,
    CorrectionRootDecoder decode, Admission prepare) {
  if (auto error = view.validateIdentity(identity))
    return std::move(error);
  if (!validSplit(split))
    return fail(Failure::SplitMismatch, "invalid correction corpus split");
  if (config.digest != view.config().digest() ||
      config.descriptor != view.config().schemaDescriptorBytes() ||
      config.bytes != view.config().canonicalViewBytes())
    return fail(Failure::ConfigMismatch, "corpus does not carry exact C");
  // The view has already strictly adopted these exact config bytes.
  auto annealing = view.adoptCounterpart(counterpart);
  if (!annealing)
    return annealing.takeError();
  if (auto error = replay.validate())
    return std::move(error);
  if (!decode && !files.empty())
    return fail(Failure::Precondition, "no correction root decoder supplied");

  auto corpus =
      std::shared_ptr<CorrectionCorpus>(new CorrectionCorpus(identity, split));
  for (const auto &file : files) {
    if (llvm::SHA256::hash(file.bytes) != file.fileSha256)
      return fail(Failure::RootDigest, "root file SHA-256 mismatch");
    if (corpus->roots_.count(file.fileSha256))
      return fail(Failure::RootMembership, "corpus repeats an admitted root");
    auto record = decode(file.bytes);
    if (!record)
      return fail(Failure::MalformedRoot, llvm::toString(record.takeError()));
    auto prepared = prepare(*record, file, *annealing);
    if (!prepared)
      return prepared.takeError();
    corpus->roots_.emplace(
        file.fileSha256,
        Entry{{record->problem, std::move(record->recipe), file.fileSha256},
              std::move(*prepared)});
  }
  return std::shared_ptr<const CorrectionCorpus>(std::move(corpus));
}

llvm::Expected<std::shared_ptr<const CorrectionCorpus>>
CorrectionCorpus::replay(const ResolvedCorrectionEnvironmentView &view,
                         const CorrectionEnvironmentIdentity &identity,
                         CorrectionConfigBytes config,
                         CorrectionConfigBytes counterpart,
                         CorrectionSplit split, CorrectionCorpusReplay replay,
                         llvm::ArrayRef<CorrectionAdmittedRootFile> files,
                         CorrectionRootDecoder decode,
                         const ArtifactStore &store,
                         CorrectionRootCache &cache) {
  return admit(
      view, identity, config, counterpart, split, replay, files, decode,
      [&](const CorrectionRoot &record, const CorrectionAdmittedRootFile &,
          const ResolvedPnrConfigView &annealing) {
        return cache.validate(view, identity, record, store, &annealing);
      });
}

llvm::Expected<std::shared_ptr<const CorrectionCorpus>> CorrectionCorpus::adopt(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionEnvironmentIdentity &identity, CorrectionConfigBytes config,
    CorrectionConfigBytes counterpart, CorrectionSplit split,
    CorrectionCorpusReplay replay,
    llvm::ArrayRef<CorrectionAdmittedRootFile> files,
    CorrectionRootDecoder decode, const ArtifactStore &store,
    CorrectionRootCache &cache) {
  return admit(
      view, identity, config, counterpart, split, replay, files, decode,
      [&](const CorrectionRoot &record, const CorrectionAdmittedRootFile &file,
          const ResolvedPnrConfigView &) {
        return cache.restore(view, identity, record, file.start, store);
      });
}

const PreparedCorrectionRootHandle *
CorrectionCorpus::root(const CorrectionFileSha256 &fileSha256) const {
  const auto found = roots_.find(fileSha256);
  return found == roots_.end() ? nullptr : &found->second.prepared;
}

CorrectionRootRandomStream::CorrectionRootRandomStream(
    const CorrectionEpisodeId &id) {
  std::array<std::uint8_t, 32> bytes;
  llvm::support::endian::write64be(bytes.data(), id.runSeed);
  llvm::support::endian::write64be(bytes.data() + 8, id.envRunnerIndex);
  llvm::support::endian::write64be(bytes.data() + 16, id.vectorIndex);
  llvm::support::endian::write64be(bytes.data() + 24, id.localEpisodeIndex);
  llvm::SHA256 hash;
  hash.update("loom.ml.correction_environment.root_draw.1.0");
  hash.update(bytes);
  key_ = hash.final();
}

std::uint64_t CorrectionRootRandomStream::nextU64() {
  std::array<std::uint8_t, 8> counter;
  llvm::support::endian::write64be(counter.data(), words_++);
  llvm::SHA256 hash;
  hash.update(key_);
  hash.update(counter);
  const auto word = hash.final();
  return llvm::support::endian::read64be(word.data());
}

llvm::Expected<std::uint64_t>
CorrectionRootRandomStream::nextBounded(std::uint64_t upperBound) {
  if (!upperBound)
    return fail(Failure::Distribution, "root draw bound must be positive");
  const auto threshold = -upperBound % upperBound;
  std::uint64_t word;
  do {
    word = nextU64();
  } while (word < threshold);
  return word % upperBound;
}

struct CorrectionEnvironment::Episode final {
  explicit Episode(const CorrectionCorpus::Entry &root)
      : root(root), run(restartOrdinal(root.identity.recipe)) {}

  void updateClock(CorrectionEnvironmentClock &clock) {
    const auto steps = run.decisions().size();
    if (!firstFeasibleStep && run.hasFeasibleIncumbent())
      firstFeasibleStep = steps;
    const auto *policy = run.candidate().problem().config().policy()
                             .search.correctionPolicy();
    const auto logCount = [](std::uint64_t count) {
      return static_cast<float>(std::log1p(static_cast<long double>(count)));
    };
    clock = {logCount(steps), logCount(run.stepLimit() - steps),
             logCount(policy->noProgressStepLimit - run.nonImprovingSteps()),
             logCount(firstFeasibleStep.value_or(0))};
  }

  const CorrectionCorpus::Entry &root;
  SpatialPnrGenerationAccounting accounting;
  SpatialCorrectionRun run;
  std::vector<dse::ObjectiveWideValue> infeasibleAnchors;
  std::int32_t phi = 0;
  std::optional<std::uint64_t> firstFeasibleStep;
  bool active = true;
};

CorrectionEnvironment::CorrectionEnvironment(
    ResolvedCorrectionEnvironmentView view,
    std::shared_ptr<const CorrectionCorpus> corpus,
    CorrectionEpisodeId nextEpisode)
    : view_(std::move(view)), corpus_(std::move(corpus)),
      nextEpisode_(nextEpisode) {}

CorrectionEnvironment::~CorrectionEnvironment() = default;

llvm::Expected<std::unique_ptr<CorrectionEnvironment>>
CorrectionEnvironment::create(
    ResolvedCorrectionEnvironmentView view,
    std::shared_ptr<const CorrectionCorpus> corpus, CorrectionSplit split,
    CorrectionEpisodeId nextEpisode,
    const CorrectionEnvironmentIdentity &checkpointIdentity) {
  if (auto error = view.validateIdentity(checkpointIdentity))
    return std::move(error);
  if (!corpus)
    return fail(Failure::Precondition,
                "environment requires an admitted corpus");
  if (auto error = view.validateIdentity(corpus->identity()))
    return std::move(error);
  if (corpus->split() != split)
    return fail(Failure::SplitMismatch, "corpus belongs to another split");
  return std::unique_ptr<CorrectionEnvironment>(new CorrectionEnvironment(
      std::move(view), std::move(corpus), nextEpisode));
}

llvm::Error CorrectionEnvironment::installDistribution(
    CorrectionRootDistribution distribution) {
  if (auto error = view_.validateIdentity(distribution.identity))
    return error;
  if (distribution.split != corpus_->split())
    return fail(Failure::SplitMismatch,
                "distribution belongs to another split");
  if (!distribution.draw || distribution.support.empty())
    return fail(Failure::Distribution,
                "distribution has no root draw or support");
  llvm::sort(distribution.support);
  if (std::adjacent_find(distribution.support.begin(),
                         distribution.support.end()) !=
      distribution.support.end())
    return fail(Failure::Distribution, "distribution support repeats a root");
  for (const auto &digest : distribution.support)
    if (!corpus_->roots_.count(digest))
      return fail(Failure::RootMembership,
                  "distribution references a non-admitted or foreign root");
  distribution_.emplace(std::move(distribution));
  return llvm::Error::success();
}

llvm::Expected<CorrectionResetResult>
CorrectionEnvironment::reset(std::optional<CorrectionFileSha256> overrideRoot) {
  if (nextEpisode_.localEpisodeIndex ==
      std::numeric_limits<std::uint64_t>::max())
    return fail(Failure::EpisodeIndexExhausted,
                "local episode index exhausted");
  auto digest = overrideRoot;
  if (!digest) {
    if (!distribution_)
      return fail(Failure::Precondition, "no root distribution is installed");
    CorrectionRootRandomStream stream(nextEpisode_);
    ++statistics_.draws;
    auto selected = distribution_->draw(stream);
    statistics_.randomWords += stream.words_;
    if (!selected)
      return selected.takeError();
    if (!llvm::binary_search(distribution_->support, *selected))
      return fail(Failure::Distribution,
                  "root draw escaped its declared support");
    digest = *selected;
  }
  const auto found = corpus_->roots_.find(*digest);
  if (found == corpus_->roots_.end())
    return fail(Failure::RootMembership,
                "start override is not admitted to this split");

  const auto &root = found->second;
  if (auto error = view_.validateIdentity(root.prepared->identity()))
    return std::move(error);
  auto episode = std::make_unique<Episode>(root);
  ++statistics_.restores;
  if (auto error = episode->run.start(
          root.prepared->capture_,
          detail::canonicalSpatialWorkLedger(episode->accounting)))
    return ownerError(Owner::Correction, std::move(error));
  const auto &run = episode->run;
  if (auto error = run.candidate().verify())
    return ownerError(Owner::CandidateVerification, std::move(error));
  if (run.statistics().ending ||
      run.objective().codes() !=
          llvm::ArrayRef(root.prepared->record_.objectiveCodes))
    return llvm::make_error<CorrectionEnvironmentError>(
        Failure::OwnerInternal, "restored correction root is inconsistent",
        Owner::Correction);

  const auto &facts = root.prepared->facts();
  episode->phi =
      potential(run.anchors().size(), facts.unplaced, facts.violations);
  auto violations = weightedLevels(run.candidate().problem().objectiveProgram(),
                                   run.objective(), view_.violationLevels());
  if (!violations)
    return ownerError(Owner::Correction, violations.takeError());
  episode->infeasibleAnchors.push_back({0, facts.unplaced});
  llvm::append_range(episode->infeasibleAnchors, *violations);
  llvm::append_range(episode->infeasibleAnchors,
                     root.prepared->record_.qualityAnchor);
  observation_ = buildCorrectionObservation(run);
  episode->updateClock(clock_);
  episode_ = std::move(episode);
  ++nextEpisode_.localEpisodeIndex;
  return CorrectionResetResult{&observation_, &clock_, {root.identity}};
}

const CorrectionObservation *CorrectionEnvironment::activeObservation() const {
  return episode_ && episode_->active ? &observation_ : nullptr;
}

llvm::Expected<CorrectionStepResult>
CorrectionEnvironment::step(SpatialCorrectionAction action) {
  if (!episode_ || !episode_->active)
    return fail(Failure::Precondition,
                "step requires an active correction episode");
  auto &episode = *episode_;
  auto &run = episode.run;
  auto transition = run.step(action);
  if (!transition) {
    auto error = transition.takeError();
    if (error.isA<SpatialUnsupportedCorrectionAction>())
      return std::move(error);
    episode.active = false;
    return ownerError(Owner::Correction, std::move(error));
  }
  if (run.interrupted()) {
    episode.active = false;
    return llvm::make_error<CorrectionEnvironmentError>(
        Failure::OwnerInternal, "uncontrolled correction step was interrupted",
        Owner::Correction);
  }
  episode.updateClock(clock_);
  const auto ending = run.statistics().ending;
  const bool committed =
      transition->outcome == SpatialCorrectionProbeOutcome::Committed;
  CorrectionStepInfo info{transition->outcome,
                          transition->resolution,
                          transition->energyDifference.sign,
                          ending,
                          std::nullopt,
                          std::nullopt};
  if (!ending) {
    double reward = 0;
    if (committed) {
      auto violations = projectViolations(run.candidate());
      if (!violations) {
        episode.active = false;
        return ownerError(Owner::Correction, violations.takeError());
      }
      const auto next = potential(run.anchors().size(),
                                  run.candidate().unplacedCount(), *violations);
      reward = shapingReward(episode.phi, next);
      episode.phi = next;
      observation_ = buildCorrectionObservation(run);
    }
    return CorrectionStepResult{&observation_, &clock_, reward, false, false,
                                std::move(info)};
  }

  episode.active = false;
  auto handoff = run.handoff();
  if (!handoff)
    return ownerError(Owner::Correction, handoff.takeError());
  const SpatialCandidateState *outcome = &run.candidate();
  if (*handoff) {
    info.handoff = (**handoff).kind;
    auto &candidate = *(**handoff).candidate;
    SpatialRestartTailScratch tail;
    const auto result =
        tail.run(candidate, restartOrdinal(episode.root.identity.recipe),
                 SpatialSlotHandoff::Ordinary, episode.accounting);
    using Kind = SpatialRestartTailResult::Kind;
    if (result.kind == Kind::Internal || result.kind == Kind::Interrupted)
      return llvm::make_error<CorrectionEnvironmentError>(
          Failure::OwnerInternal, result.diagnostic, result.owner);
    outcome = &candidate;
  }

  auto objective = outcome->problem().objectiveProgram().evaluate(*outcome);
  if (!objective)
    return ownerError(Owner::Correction, objective.takeError());
  auto violations = projectViolations(*outcome);
  if (!violations)
    return ownerError(Owner::Correction, violations.takeError());
  const bool feasible =
      outcome->isComplete() &&
      llvm::all_of(*violations, [](auto count) { return count == 0; });
  auto values = scoringTuple(view_, *outcome, *objective, feasible);
  if (!values)
    return ownerError(Owner::Correction, values.takeError());
  const auto &anchors = feasible ? episode.root.prepared->record_.qualityAnchor
                                 : episode.infeasibleAnchors;
  auto saturation = nestedSaturation(*values, anchors);
  if (!saturation)
    return saturation.takeError();
  const auto reward =
      endingReward(*saturation, feasible, episode.phi, run.anchors().size(),
                   episode.firstFeasibleStep.value_or(run.decisions().size()));
  observation_ = buildCorrectionObservation(run, *outcome);
  info.terminal.emplace(CorrectionTerminalInfo{
      std::move(*objective), *violations,
      feasible ? std::optional(saturation->binary64()) : std::nullopt});
  return CorrectionStepResult{&observation_, &clock_, reward, true, false,
                              std::move(info)};
}

} // namespace loom::pnr
