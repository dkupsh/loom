#include "CorrectionEnvironmentTestSupport.h"
#include "SystemCandidateFixture.h"

#include "Common/BlobStore.h"
#include "Config/ResolvedConfig.h"
#include "Fabric/Artifact/FabricArtifact.h"
#include "LearnedPolicy/CorrectionPolicyContract.h"
#include "PnR/CorrectionEnvironment/CorrectionReward.h"
#include "PnR/Generator/SpatialCorrectionStorage.h"
#include "PnR/Generator/SpatialPnrRestart.h"
#include "PnR/SpatialAnnealingSearch.h"
#include "PnR/SpatialCanonicalSeed.h"
#include "PnR/SpatialCorrectionTrace.h"
#include "PnR/SpatialPnrStages.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/raw_ostream.h"

#include <cfenv>
#include <cmath>
#include <thread>

namespace loom::pnr::test {
namespace {

using fixture::require;
using fixture::take;
using Failure = CorrectionEnvironmentFailure;

ResolvedPnrConfigView counterpartFor(const ResolvedConfig &base,
                                     ResolvedConfig config) {
  config.dse.spatialPnr.search.searchMode =
      base.dse.spatialPnr.search.searchMode;
  return take(projectResolvedSpatialPnrConfigView(config));
}

ResolvedCorrectionEnvironmentView
environmentView(const ResolvedConfig &config) {
  const auto spatial = take(projectResolvedSpatialPnrConfigView(config));
  return take(ResolvedCorrectionEnvironmentView::project(configBytes(spatial)));
}

correction_detail::CorrectionRational
terminalQuality(const ResolvedCorrectionEnvironmentView &view,
                const MappingObjectiveProgram &program,
                const dse::ObjectiveVector &objective,
                llvm::ArrayRef<dse::ObjectiveWideValue> anchor) {
  std::vector<dse::ObjectiveWideValue> values;
  for (auto ordinal : view.measureLevels())
    values.push_back(take(program.weightedLevelValue(objective, ordinal)));
  return take(correction_detail::nestedSaturation(values, anchor));
}

void checkExactReward() {
  using namespace correction_detail;
  using Wide = dse::ObjectiveWideValue;
  const std::array<Wide, 2> values{{{0, 1}, {0, 3}}};
  const std::array<Wide, 2> anchors{{{0, 1}, {0, 1}}};
  const auto saturation = take(nestedSaturation(values, anchors));
  require(saturation.numerator.getZExtValue() == 34 &&
              saturation.denominator.getZExtValue() == 60 &&
              saturation.binary64() == 17.0 / 30.0,
          "nested saturation differs from its exact rational");
  const auto max = std::numeric_limits<std::uint64_t>::max();
  const std::vector<Wide> extremes(64, Wide{max, max});
  const std::vector<Wide> zeros(64);
  const auto tiny = take(nestedSaturation(extremes, zeros));
  require(tiny.denominator.getActiveBits() > 8000 &&
              tiny.binary64() == 0x1p-128,
          "deep exact nesting lost the decisive high-priority level");

  using llvm::APInt;
  const CorrectionRational early{APInt(64, 199), APInt(64, 150)};
  const CorrectionRational late{APInt(64, 337), APInt(64, 255)};
  require((early.numerator * late.denominator)
                  .ugt(late.numerator * early.denominator) &&
              early.binary64() > late.binary64() &&
              endingReward(saturation, true, 0, 64, 10) == early.binary64() &&
              endingReward(saturation, true, 0, 64, 20) == late.binary64(),
          "equal quality did not reward the earlier feasible incumbent");
  require(endingReward(tiny, true, 0, 64, max) >
              endingReward(CorrectionRational{APInt(64, 1), APInt(64, 1)},
                           false, 0, 64, 0),
          "speed crossed the feasible reward boundary");
  const APInt one(1130, 1);
  require(CorrectionRational{(one << 53) + 1, one << 53}.binary64() == 1.0 &&
              CorrectionRational{(one << 53) + 3, one << 53}.binary64() ==
                  0x1.0000000000002p0 &&
              CorrectionRational{one, one << 1075}.binary64() == 0 &&
              CorrectionRational{APInt(4, 3), one << 1075}.binary64() ==
                  0x0.0000000000002p-1022,
          "binary64 ties were not rounded toward even");
  // (1/2 + 2^-22) and (1/2 + 3*2^-22) are adjacent potential ties.
  require(potential(2097151, 2097153, {}) == -1048576 &&
              potential(2097149, 2097155, {}) == -1048578,
          "dyadic shaping ties were not rounded toward even");
  CorrectionViolationCounts high;
  high.fill(max);
  require(potential(1, max, high) == -5767168,
          "potential overflowed its other-violation sum");
  llvm::outs() << "exact correction reward integer boundaries passed\n";
}

void checkView(const ResolvedConfig &base, const ResolvedConfig &learned,
               const ResolvedCorrectionEnvironmentView &view) {
  const auto wrong = [](ResolvedConfig config, Failure reason) {
    const auto spatial = take(projectResolvedSpatialPnrConfigView(config));
    require(hasFailure(ResolvedCorrectionEnvironmentView::project(
                           configBytes(spatial)),
                       reason),
            "invalid environment config passed or returned another reason");
  };
  wrong(base, Failure::SlotSearch);
  auto extended = base;
  auto &search = extended.dse.spatialPnr.search;
  search.searchMode =
      ResolvedSpatialPnrSlotSearch{ResolvedSpatialPnrAnnealingSearch{
          search.annealingSearch(),
          ResolvedSpatialAnnealingOptions{SpatialRandomPlacement{},
                                          SpatialMovementAnnealing{},
                                          SpatialPathFinderRouting{}}}};
  const auto extendedCounterpart = counterpartFor(extended, learned);
  require(
      sameSpatialPnrConfigOutsideSlotSearch(view.config(), extendedCounterpart),
      "fixture changed fields outside the counterpart slot search");
  require(hasFailure(view.adoptCounterpart(configBytes(extendedCounterpart)),
                     Failure::CounterpartConfig),
          "learned environment admitted an extended annealing counterpart");
  auto variant = learned;
  variant.dse.spatialPnr.search.completionGoal =
      ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  wrong(variant, Failure::CompletionGoal);
  require(!view.violationLevels().empty() && !view.measureLevels().empty(),
          "fixture requires both objective level kinds");
  auto ordered = learned;
  auto &catalog = ordered.dse.objectiveCatalogs;
  using Direction = ResolvedObjectiveDirection;
  const auto zero = resolvedObjectiveInteger(0);
  const auto one = resolvedObjectiveInteger(1);
  catalog.dimensions = {{ResolvedMappingViolationObjectiveSource{
                             ResolvedPnrViolationKind::UnroutedObligation},
                         Direction::Minimize, zero, one, 0, 100},
                        {ResolvedMappingViolationObjectiveSource{
                             ResolvedPnrViolationKind::CapacityOveruse},
                         Direction::Minimize, zero, one, 0, 100},
                        {ResolvedMappingMeasureObjectiveSource{0},
                         Direction::Minimize, zero, one, 0, 100}};
  catalog.weightedLevels = {{{{2, 1}}}, {{{0, 1}, {1, 1}}}};
  catalog.totalOrderings = {{{1, 0}}};
  ordered.dse.spatialPnr.objectiveSelection = {0, 1};
  variant = ordered;
  variant.dse.objectiveCatalogs.weightedLevels[1].terms.push_back({2, 1});
  wrong(variant, Failure::MixedLevel);
  variant = ordered;
  auto &levels = variant.dse.objectiveCatalogs.totalOrderings[0].weightedLevels;
  std::swap(levels.front(), levels.back());
  wrong(variant, Failure::InterleavedLevels);
  variant = ordered;
  variant.dse.objectiveCatalogs.totalOrderings[0].weightedLevels = {0};
  wrong(variant, Failure::UnweightedTemporaryViolation);

  for (unsigned mode = 0; mode != 4; ++mode) {
    variant = ordered;
    auto code = variant.dse.objectiveCatalogs.dimensions[0];
    if (mode == 0)
      code.direction = ResolvedObjectiveDirection::Maximize;
    if (mode == 1)
      code.origin = resolvedObjectiveInteger(1);
    if (mode == 2)
      code.quantum = resolvedObjectiveInteger(2);
    if (mode == 3)
      code.lowerIndex = 1;
    auto &catalogs = variant.dse.objectiveCatalogs;
    catalogs.dimensions.insert(catalogs.dimensions.begin() + 1, code);
    for (auto &level : catalogs.weightedLevels)
      for (auto &term : level.terms)
        if (term.dimension >= 1)
          ++term.dimension;
    catalogs.weightedLevels.push_back({{{1, 1}, {2, 1}}});
    catalogs.totalOrderings[0].weightedLevels = {2, 0};
    wrong(variant, Failure::ViolationCode);
  }
  auto bytes = llvm::to_vector(view.canonicalViewBytes());
  auto adopted = take(ResolvedCorrectionEnvironmentView::adopt(
      correctionEnvironmentDescriptor, bytes, configBytes(view.config())));
  require(adopted.identity() == view.identity(),
          "canonical environment re-adoption changed fingerprint");
  bytes.back() ^= 1;
  require(hasFailure(ResolvedCorrectionEnvironmentView::adopt(
                         correctionEnvironmentDescriptor, bytes,
                         configBytes(view.config())),
                     Failure::PolicyContract),
          "foreign policy contract was admitted");
  require(hasFailure(ResolvedCorrectionEnvironmentView::adopt(
                         "loom.ml.correction_environment 1.0",
                         view.canonicalViewBytes(),
                         configBytes(view.config())),
                     Failure::MalformedView),
          "foreign environment descriptor was admitted");
}

void checkReplay(const ResolvedCorrectionEnvironmentView &view,
                 const PreparedCorrectionRootHandle &root,
                 const ArtifactStore &store) {
  auto record = root->record(CorrectionFeasibilityLabel::WitnessKnown);
  require(take(CorrectionRootCache::process().validate(view, view.identity(),
                                                       record, store)) == root,
          "validation reconstructed a cached root");
  const auto rejected = [&](const CorrectionRoot &altered, Failure failure) {
    require(hasFailure(CorrectionRootCache::process().validate(
                           view, view.identity(), altered, store),
                       failure),
            "altered root did not fail with the expected typed reason");
  };
  auto altered = record;
  altered.replay.freezeDescriptor = "loom.spatial_pnr.freeze.2.27";
  rejected(altered, Failure::ReplayDescriptor);
  altered = record;
  altered.replay.correctionDescriptor = "loom.spatial_pnr.correction 2.0";
  rejected(altered, Failure::ReplayDescriptor);
  altered = record;
  ++altered.objectiveCodes.front();
  rejected(altered, Failure::Objective);
  altered = record;
  ++altered.qualityAnchor.front().low;
  rejected(altered, Failure::QualityAnchor);
  auto foreign = view.identity();
  foreign.environmentDescriptor += ".changed";
  require(hasFailure(CorrectionRootCache::process().validate(view, foreign,
                                                             record, store),
                     Failure::FingerprintMismatch),
          "foreign environment root record passed");
}

void checkReset(const ResolvedCorrectionEnvironmentView &view,
                const ResolvedPnrConfigView &counterpart,
                llvm::ArrayRef<CorrectionTestRootFile> files,
                const ArtifactStore &store) {
  const auto train = take(replayTestCorpus(
      view, counterpart, CorrectionSplit::Train, files.take_front(2), store));
  const auto test = take(replayTestCorpus(
      view, counterpart, CorrectionSplit::Test, files.drop_front(2), store));
  const auto local = files[0].input().fileSha256;
  const auto foreign = files[2].input().fileSha256;
  const auto another = files[1].input().fileSha256;
  const CorrectionEpisodeId start{71, 2, 9, 14};
  auto env = take(CorrectionEnvironment::create(
      view, train, CorrectionSplit::Train, start, view.identity()));
  auto clone = take(CorrectionEnvironment::create(
      view, train, CorrectionSplit::Train, {71, 2, 9, 15}, view.identity()));
  require(hasFailure(CorrectionEnvironment::create(view, test,
                                                   CorrectionSplit::Train,
                                                   start, view.identity()),
                     Failure::SplitMismatch),
          "foreign corpus split was admitted");

  std::vector<std::uint64_t> draws;
  CorrectionRootDistribution distribution{
      view.identity(),
      CorrectionSplit::Train,
      {local, another},
      [&](CorrectionRootRandomStream &random)
          -> llvm::Expected<CorrectionFileSha256> {
        const auto word = random.nextU64();
        draws.push_back(word);
        return word & 1 ? local : another;
      }};
  auto invalid = distribution;
  invalid.identity.environmentDescriptor += ".changed";
  bool mismatch = false;
  llvm::handleAllErrors(env->installDistribution(invalid),
                        [&](const CorrectionEnvironmentError &failure) {
                          mismatch =
                              failure.kind() == Failure::FingerprintMismatch;
                        });
  require(mismatch, "foreign distribution fingerprint was admitted");
  llvm::cantFail(env->installDistribution(distribution));
  llvm::cantFail(clone->installDistribution(distribution));
  const auto counters = CorrectionRootCache::process().statistics();
  require(hasFailure(env->reset(foreign), Failure::RootMembership) &&
              hasFailure(env->reset(CorrectionFileSha256{}),
                         Failure::RootMembership) &&
              env->nextEpisode() == start &&
              env->resetStatistics().restores == 0,
          "foreign or absent override reached restoration");
  const auto override = take(env->reset(local));
  const auto first = *override.observation;
  require(override.info.root.fileSha256 == local &&
              override.info.root.problem == files[0].record.problem &&
              override.info.root.recipe == files[0].record.recipe &&
              env->nextEpisode().localEpisodeIndex == 15 &&
              env->resetStatistics().draws == 0 && draws.empty(),
          "explicit reset consumed randomness or lost root identity");
  require(take(env->reset()).info.root == take(clone->reset()).info.root &&
              draws.size() == 2 && draws[0] == draws[1] &&
              draws[0] == UINT64_C(0xb1e059afb3516039) &&
              env->resetStatistics().randomWords == 1,
          "resumed slot did not reproduce the deterministic episode draw");
  require(sameObservation(*take(env->reset(local)).observation, first) &&
              env->resetStatistics().restores == 3 &&
              CorrectionRootCache::process().statistics().rootConstructions ==
                  counters.rootConstructions,
          "reset did not restore the original observation from its cache");
  llvm::outs() << "correction restores=" << env->resetStatistics().restores
               << " draws=" << env->resetStatistics().draws
               << " random_words=" << env->resetStatistics().randomWords
               << '\n';
}

} // namespace

void checkCorrectionEnvironmentRoots(
    const ResolvedConfig &annealingBase, const ResolvedConfig &learned,
    const FrozenSpatialPnrProblem &routed,
    const FrozenSpatialPnrProblem &refused,
    const FrozenSpatialPnrProblem &unconstrained,
    const FrozenSpatialPnrProblem &noAnchors,
    const ArtifactRootReference &timing, SpatialCorrectionAction action,
    const ArtifactStore &store) {
  checkExactReward();
  const auto view = environmentView(learned);
  const auto counterpart = counterpartFor(annealingBase, learned);
  checkView(annealingBase, learned, view);
  const auto problem = correctionProblemRef(routed, timing);
  const auto refRefused = correctionProblemRef(refused, timing);
  const auto statsBefore = CorrectionRootCache::process().statistics();
  const auto prepare = [&](const CorrectionRootRecipe &recipe) {
    return take(CorrectionRootCache::process().prepare(view, problem, recipe,
                                                       store, &counterpart));
  };
  const auto empty = prepare(CorrectionEmpty{0});
  const auto restart = prepare(CorrectionRestartStart{0});
  auto assignmentKeys = restart->facts().assignment;
  const auto assignment = prepare(CorrectionAssignment{assignmentKeys, 0});
  const auto after = CorrectionRootCache::process().statistics();
  require(
      after.problemFreezes == statsBefore.problemFreezes + 1 &&
          after.rootConstructions == statsBefore.rootConstructions + 3 &&
          after.restartStartConstructions ==
              statsBefore.restartStartConstructions + 1,
      "canonical problems, roots, or quality anchors were constructed twice");
  const auto anchor =
      restart->record(CorrectionFeasibilityLabel::Unknown).qualityAnchor;
  for (const auto &root : {empty, restart, assignment}) {
    checkReplay(view, root, store);
    const auto record = root->record(CorrectionFeasibilityLabel::Unknown);
    require(record.qualityAnchor == anchor,
            "root rebuilt a different quality anchor");
  }

  auto bad = assignmentKeys;
  bad.push_back(bad.front());
  require(hasFailure(CorrectionRootCache::process().prepare(
                         view, problem, CorrectionAssignment{bad, 0}, store),
                     Failure::DuplicateAssignmentKey),
          "assignment accepted a duplicate typed key");
  bad = assignmentKeys;
  std::get<mapping::TechComputeRealizationRef>(bad.front().realization).entity =
      std::numeric_limits<std::uint64_t>::max();
  require(hasFailure(CorrectionRootCache::process().prepare(
                         view, problem, CorrectionAssignment{bad, 0}, store),
                     Failure::AssignmentKey),
          "assignment accepted a nonexistent typed key");
  auto wrongTiming = problem;
  wrongTiming.physicalTimingDigest = view.config().digest();
  require(hasFailure(CorrectionRootCache::process().prepareProblem(
                         view, wrongTiming, store),
                     Failure::ProblemImport),
          "different exact timing digest reused a cached freeze");
  const auto concurrentBefore = CorrectionRootCache::process().statistics();
  PreparedCorrectionRootHandle left, right;
  std::thread firstWorker([&] { left = prepare(CorrectionEmpty{3}); });
  std::thread secondWorker([&] { right = prepare(CorrectionEmpty{3}); });
  firstWorker.join();
  secondWorker.join();
  const auto concurrentAfter = CorrectionRootCache::process().statistics();
  require(
      left == right &&
          concurrentAfter.rootConstructions ==
              concurrentBefore.rootConstructions + 1 &&
          concurrentAfter.restartStartConstructions ==
              concurrentBefore.restartStartConstructions + 1,
      "concurrent requests constructed the same root or quality anchor twice");
  const auto noAnchorRef = correctionProblemRef(noAnchors, timing);
  require(hasFailure(CorrectionRootCache::process().prepare(
                         view, noAnchorRef, CorrectionEmpty{0}, store),
                     Failure::RunStartEnding),
          "root ending at run start was admitted");

  const auto retainedSeed = take(CorrectionRootCache::process().prepare(
      view, refRefused, CorrectionRestartStart{0}, store));
  const auto refusalRoot = take(CorrectionRootCache::process().prepare(
      view, refRefused, CorrectionEmpty{0}, store));
  require(retainedSeed->facts().unplaced == 0 &&
              retainedSeed->facts().violations[0] > 0 &&
              refusalRoot->facts().unplaced > 0 &&
              refusalRoot->record(CorrectionFeasibilityLabel::Unknown)
                      .qualityAnchor ==
                  retainedSeed->record(CorrectionFeasibilityLabel::Unknown)
                      .qualityAnchor,
          "tag non-closure lost the verified seed and its quality anchor");
  const auto alternate = prepare(CorrectionEmpty{1});
  const std::array<CorrectionTestRootFile, 4> files{{
      {{0}, empty->record(CorrectionFeasibilityLabel::Unknown)},
      {{1}, restart->record(CorrectionFeasibilityLabel::WitnessKnown)},
      {{2}, assignment->record(CorrectionFeasibilityLabel::WitnessKnown)},
      {{3}, alternate->record(CorrectionFeasibilityLabel::Unknown)},
  }};
  checkReset(view, counterpart, files, store);
  auto corpus = take(
      replayTestCorpus(view, counterpart, CorrectionSplit::Train, files, store));
  auto env = take(CorrectionEnvironment::create(
      view, corpus, CorrectionSplit::Train, {3, 0, 0, 0}, view.identity()));
  const auto first = take(env->reset(files[0].input().fileSha256));
  const auto before = *first.observation;
  auto unsupported = env->step({getInvalidPnrIndex(), 0});
  require(!unsupported, "unsupported correction action was accepted");
  auto error = unsupported.takeError();
  require(error.isA<SpatialUnsupportedCorrectionAction>(),
          "unsupported correction action lost its native type");
  llvm::consumeError(std::move(error));
  require(sameObservation(*first.observation, before),
          "unsupported action changed observation or charged a step");

  const auto prepared =
      take(CorrectionRootCache::process().prepareProblem(view, problem, store));
  SpatialCorrectionRun provider(0);
  require(take(provider.start(std::get<FrozenSpatialPnrProblemHandle>(prepared),
                              {})) == SpatialCorrectionStartKind::Ready &&
              sameObservation(before, buildCorrectionObservation(provider)),
          "partial environment restore differs from provider construction");
  const auto native = take(provider.step(action));
  const auto envStep = take(env->step(action));
  require(envStep.info.outcome == native.outcome &&
              envStep.info.resolution == native.resolution &&
              envStep.info.energyDifferenceSign ==
                  native.energyDifference.sign &&
              envStep.terminated && !envStep.truncated,
          "environment step differs from provider transition or termination");
  auto handoff = take(provider.handoff());
  require(handoff && envStep.info.handoff == handoff->kind,
          "environment did not use provider incumbent selection");
  SpatialRestartTailScratch tail;
  SpatialPnrGenerationAccounting work;
  const auto tailResult =
      tail.run(*handoff->candidate, 0, SpatialSlotHandoff::Ordinary, work);
  require(
      tailResult.kind == SpatialRestartTailResult::Kind::Candidate &&
          sameObservation(
              *envStep.observation,
              buildCorrectionObservation(provider, *handoff->candidate)) &&
          envStep.info.terminal->objective.codes() ==
              take(handoff->candidate->problem().objectiveProgram().evaluate(
                       *handoff->candidate))
                  .codes(),
      "terminal observation or objective did not describe the post-tail "
      "candidate");

  auto repaired = learned;
  repaired.dse.spatialPnr.search.exactRepair =
      defaultResolvedConfig().dse.spatialPnr.search.exactRepair;
  const auto repairView = environmentView(repaired);
  const auto repairCounterpart = counterpartFor(annealingBase, repaired);
  const auto repairRef = correctionProblemRef(unconstrained, timing);
  const auto repairRoot = take(CorrectionRootCache::process().prepare(
      repairView, repairRef, CorrectionEmpty{0}, store));
  const CorrectionTestRootFile repairFile{
      {31}, repairRoot->record(CorrectionFeasibilityLabel::Unknown)};
  const auto repairCorpus = take(replayTestCorpus(
      repairView, repairCounterpart, CorrectionSplit::Train, repairFile, store));
  auto repairEnv = take(CorrectionEnvironment::create(
      repairView, repairCorpus, CorrectionSplit::Train, {3, 0, 0, 0},
      repairView.identity()));
  const auto repairReset = take(repairEnv->reset(repairFile.input().fileSha256));
  const auto repairPhi =
      correction_detail::potential(1, repairRoot->facts().unplaced,
                                   repairRoot->facts().violations);
  require(repairReset.observation->global.back() == 0,
          "repair fixture already retained a feasible incumbent");
  const auto repairStep = take(repairEnv->step(action));
  require(repairStep.terminated &&
              repairStep.info.handoff == SpatialCorrectionHandoffKind::Complete &&
              repairStep.info.terminal->qualityTarget &&
              repairStep.observation->global.back() == 0 &&
              repairStep.clock->back() == 0,
          "repair fixture did not first become feasible in the restart tail");
  const auto repairProgram = take(MappingObjectiveProgram::get(
      repairView.config().selectedObjectiveCatalogs(),
      repairView.config().policy().objectiveSelection));
  const auto repairedQuality =
      terminalQuality(repairView, repairProgram, repairStep.info.terminal->objective,
                      repairFile.record.qualityAnchor);
  require(repairStep.info.terminal->qualityTarget == repairedQuality.binary64() &&
              repairStep.reward == correction_detail::endingReward(
                                       repairedQuality, true, repairPhi, 1, 1),
          "tail-only feasibility did not use ending-step speed and post-tail quality");

  auto limited = learned;
  limited.dse.spatialPnr.search.routing.endpointExpansionLimit = 1;
  const auto limitedView = environmentView(limited);
  const auto limitedCounterpart = counterpartFor(annealingBase, limited);
  const auto limitedRef = correctionProblemRef(unconstrained, timing);
  require(hasFailure(CorrectionRootCache::process().prepare(
                         limitedView, limitedRef, CorrectionAnnealingFailure{2},
                         store, &counterpart),
                     Failure::CounterpartConfig),
          "AnnealingFailure accepted a counterpart with altered routing");
  require(
      hasFailure(CorrectionCorpus::adopt(
                     view, view.identity(), configBytes(limitedView.config()),
                     configBytes(counterpart), CorrectionSplit::Train,
                     CorrectionCorpusReplay::current(), {}, {}, store,
                     CorrectionRootCache::process()),
                 Failure::ConfigMismatch),
      "corpus under another exact C was admitted");
  const auto annealing = take(CorrectionRootCache::process().prepare(
      limitedView, limitedRef, CorrectionAnnealingFailure{2}, store,
      &limitedCounterpart));
  const auto record = annealing->record(CorrectionFeasibilityLabel::Unknown);
  require(
      annealing->facts().unplaced == 0 &&
          annealing->facts().violations[0] > 0 &&
          take(CorrectionRootCache::process().validate(
              limitedView, limitedView.identity(), record, store,
              &limitedCounterpart)) == annealing,
      "ordinary annealing failure did not replay to a complete invalid root");
  const std::array<std::array<std::uint64_t, 18>, 4> objectiveRecords{{
      {0, 0, 0, 0, 0, 0, 0, 0, 8589934592, 0, 2, 256, 7, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0, 55834574848, 0, 2, 512, 7, 0, 0, 0, 0, 0},
      {7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0, 55834574848, 0, 2, 512, 7, 0, 0, 0, 0, 0},
  }};
  const std::array<dse::ObjectiveWideValue, 7> routedAnchor{{
      {0, 0},
      {0, 0},
      {0, 514},
      {0, 7},
      {0, 0},
      {0, 55834574848},
      {0, 0},
  }};
  const std::array<dse::ObjectiveWideValue, 7> failedAnchor{{
      {0, 0},
      {0, 0},
      {0, 1},
      {0, 0},
      {0, 0},
      {0, 0},
      {0, 0},
  }};
  for (const auto &root : {empty, restart, assignment, annealing}) {
    const auto pinned = root->record(CorrectionFeasibilityLabel::Unknown);
    require(llvm::ArrayRef(pinned.objectiveCodes) ==
                    llvm::ArrayRef(objectiveRecords[pinned.recipe.index()]) &&
                llvm::ArrayRef(pinned.qualityAnchor) ==
                    llvm::ArrayRef(pinned.recipe.index() == 2 ? failedAnchor
                                                              : routedAnchor),
            "real correction recipe changed its recorded objective or anchor");
    llvm::outs() << "correction recipe " << pinned.recipe.index()
                 << " objective ";
    llvm::interleaveComma(pinned.objectiveCodes, llvm::outs());
    llvm::outs() << " anchor ";
    llvm::interleaveComma(pinned.qualityAnchor, llvm::outs(), [](auto value) {
      llvm::outs() << value.high << ':' << value.low;
    });
    llvm::outs() << '\n';
  }
}

void checkCorrectionEnvironmentTail(const ResolvedConfig &annealingBase,
                                    const ResolvedConfig &learned,
                                    const CorrectionProblemRef &ref,
                                    const ArtifactStore &store) {
  using namespace correction_detail;
  const auto view = environmentView(learned);
  const auto counterpart = counterpartFor(annealingBase, learned);
  const auto root = take(CorrectionRootCache::process().prepare(
      view, ref, CorrectionRestartStart{0}, store));
  const CorrectionTestRootFile file{
      {29}, root->record(CorrectionFeasibilityLabel::Unknown)};
  const auto corpus = take(
      replayTestCorpus(view, counterpart, CorrectionSplit::Train, file, store));
  auto env = take(CorrectionEnvironment::create(
      view, corpus, CorrectionSplit::Train, {23, 3, 5, 29}, view.identity()));
  const auto initial = take(env->reset(file.input().fileSha256));

  auto prepared =
      take(CorrectionRootCache::process().prepareProblem(view, ref, store));
  const auto problem = std::get<FrozenSpatialPnrProblemHandle>(prepared);
  SpatialPathFinderSeedWorkSummary seedWork;
  auto seed = take(createPathFinderSpatialSeed(problem, 0, seedWork));
  SpatialActionExecutorScratch executor;
  llvm::cantFail(executor.prepare(*seed.candidate));
  SpatialCorrectionRun provider(0);
  llvm::cantFail(provider.start(take(executor.captureCandidate())));
  require(sameObservation(*initial.observation,
                          buildCorrectionObservation(provider)),
          "RestartStart restore differs from the builtin seed");
  require(provider.anchors().size() == 1 &&
              provider.domainSize(provider.anchors().front()) == 2,
          "lengthening root lacks its two-placement anchor");
  const auto current = provider.currentValue(provider.anchors().front());
  const auto firstFeasibleStep = provider.hasFeasibleIncumbent() ? 0 : 1;
  require(current.has_value(), "lengthening root anchor is unbound");
  const SpatialCorrectionAction action{0, 1 - *current};
  take(provider.step(action));
  auto handoff = take(provider.handoff());
  require(handoff && handoff->kind == SpatialCorrectionHandoffKind::Feasible,
          "lengthening fixture did not reach feasible handoff");
  const auto preTail =
      buildCorrectionObservation(provider, *handoff->candidate);
  const auto preMismatch = take(spatialMappingMeasureValue(
      *handoff->candidate, MappingMeasureKind::OperandArrivalMismatchCycles));

  const auto step = take(env->step(action));
  SpatialPnrGenerationAccounting accounting;
  SpatialRestartTailScratch tail;
  const auto result = tail.run(*handoff->candidate, 0,
                               SpatialSlotHandoff::Ordinary, accounting);
  const auto &post = *handoff->candidate;
  const auto postMismatch = take(spatialMappingMeasureValue(
      post, MappingMeasureKind::OperandArrivalMismatchCycles));
  llvm::outs() << "correction terminal mismatch " << preMismatch << " -> "
               << postMismatch << " reward " << step.reward << " tail "
               << static_cast<unsigned>(result.kind) << '\n';
  require(result.kind == SpatialRestartTailResult::Kind::Candidate &&
              postMismatch < preMismatch && step.terminated &&
              !step.truncated && !sameObservation(*step.observation, preTail) &&
              sameObservation(*step.observation,
                              buildCorrectionObservation(provider, post)),
          "environment scored pre-tail or unchanged routes in the lengthening "
          "fixture");
  const auto objective = take(problem->objectiveProgram().evaluate(post));
  const auto quality =
      terminalQuality(view, problem->objectiveProgram(), objective,
                      file.record.qualityAnchor);
  require(step.info.terminal->objective.codes() == objective.codes() &&
              step.info.terminal->qualityTarget == quality.binary64() &&
              step.reward == endingReward(quality, true, 0,
                                          provider.anchors().size(),
                                          firstFeasibleStep),
          "terminal quality or reward did not score lengthened routes");
}

void checkCorrectionEnvironmentIncumbent(const ResolvedConfig &annealingBase,
                                         const ResolvedConfig &learned,
                                         const CorrectionProblemRef &ref,
                                         const ArtifactStore &store) {
  const auto view = environmentView(learned);
  const auto counterpart = counterpartFor(annealingBase, learned);
  const auto root = take(CorrectionRootCache::process().prepare(
      view, ref, CorrectionEmpty{0}, store));
  const CorrectionTestRootFile file{
      {37}, root->record(CorrectionFeasibilityLabel::Unknown)};
  const auto corpus = take(
      replayTestCorpus(view, counterpart, CorrectionSplit::Train, file, store));
  auto env = take(CorrectionEnvironment::create(
      view, corpus, CorrectionSplit::Train, {19, 0, 0, 0}, view.identity()));
  const auto prepared =
      take(CorrectionRootCache::process().prepareProblem(view, ref, store));
  const auto problem = std::get<FrozenSpatialPnrProblemHandle>(prepared);
  SpatialCorrectionRun provider(0);
  require(take(provider.start(problem, {})) ==
              SpatialCorrectionStartKind::Ready,
          "incumbent clock provider did not start");
  const auto &program = problem->objectiveProgram();
  const auto reset = take(env->reset(file.input().fileSha256));
  const auto initialObservation = *reset.observation;
  const auto logCount = [](std::size_t count) {
    return static_cast<float>(std::log1p(static_cast<long double>(count)));
  };
  const std::array<PnrIndex, 5> actions{2, 1, 0, 1, 0};
  const std::array<unsigned, 5> noProgressRemaining{7, 8, 8, 7, 6};
  constexpr unsigned firstFeasible = 2;
  require(*reset.clock == CorrectionEnvironmentClock{0,
                                                     logCount(actions.size()),
                                                     logCount(8), 0} &&
              sameObservation(initialObservation,
                              buildCorrectionObservation(provider)),
          "reset clock differs from the initial decision counts");

  std::optional<dse::ObjectiveVector> incumbent;
  std::optional<CorrectionObservation> improvedObservation;
  for (const auto &[i, value] : llvm::enumerate(actions)) {
    const SpatialCorrectionAction action{0, value};
    const auto direct = take(provider.step(action));
    const auto observed = take(env->step(action));
    const bool retainsFeasible = i + 1 >= firstFeasible;
    require((direct.outcome == SpatialCorrectionProbeOutcome::Committed) ==
                    (i != 0) &&
                observed.info.outcome == direct.outcome &&
                provider.hasFeasibleIncumbent() == retainsFeasible &&
                observed.observation->global.back() == retainsFeasible,
            "fixture did not refuse the first action then retain feasibility");
    require(
        *observed.clock ==
            CorrectionEnvironmentClock{
                logCount(i + 1), logCount(actions.size() - i - 1),
                logCount(noProgressRemaining[i]),
                retainsFeasible ? logCount(firstFeasible) : 0},
        "clock lost a consumed decision or changed the first feasibility time");
    if (i == 0)
      require(
          sameObservation(initialObservation, *observed.observation) &&
              observed.reward == 0,
          "consumed refusal changed the policy observation or shaping reward");
    if (i == 1)
      incumbent = provider.objective();
    if (i == 2) {
      require(direct.improving &&
                  take(program.compareSelectedRank(provider.objective(), {},
                                                   *incumbent, {})) < 0,
              "fixture did not improve on the first feasible candidate");
      incumbent = provider.objective();
      improvedObservation = buildCorrectionObservation(provider);
    }
    require(observed.terminated == (i + 1 == actions.size()) &&
                !observed.truncated,
            "incumbent fixture ended outside its configured decision cap");
    if (!observed.terminated)
      continue;
    require(!direct.improving &&
                take(program.compareSelectedRank(provider.objective(), {},
                                                 *incumbent, {})) == 0 &&
                observed.info.handoff ==
                    SpatialCorrectionHandoffKind::Feasible &&
                observed.info.terminal && observed.info.terminal->qualityTarget,
            "terminal action did not tie the retained feasible incumbent");
    auto handoff = take(provider.handoff());
    require(handoff &&
                handoff->kind == SpatialCorrectionHandoffKind::Feasible &&
                handoff->objective.codes() == incumbent->codes() &&
                sameObservation(
                    *improvedObservation,
                    buildCorrectionObservation(provider, *handoff->candidate)),
            "feasible handoff did not select the improved snapshot");
    SpatialPnrGenerationAccounting accounting;
    SpatialRestartTailScratch tail;
    auto &candidate = *handoff->candidate;
    const auto result =
        tail.run(candidate, 0, SpatialSlotHandoff::Ordinary, accounting);
    require(result.kind == SpatialRestartTailResult::Kind::Candidate,
            "improved snapshot did not pass the restart tail");
    const auto objective = take(program.evaluate(candidate));
    const auto quality =
        terminalQuality(view, program, objective, file.record.qualityAnchor);
    const auto &terminal = *observed.info.terminal;
    require(
        terminal.objective.codes() == objective.codes() &&
            terminal.qualityTarget == quality.binary64() &&
            observed.reward ==
                correction_detail::endingReward(
                    quality, true, 0, provider.anchors().size(), firstFeasible),
        "terminal outcome did not score the improved snapshot after the tail");
  }
}

namespace {

/// Executes the speculative slot first so its scoring failure is already
/// recorded when the ordinal-zero candidate closes the prefix. CPU multiply
/// overflow in the test bundle is finite under round-toward-zero.
class OrderedCorrectionWorkers final : public llvm::ThreadPoolInterface {
public:
  explicit OrderedCorrectionWorkers(
      std::optional<unsigned> failingOrdinal = std::nullopt)
      : failingOrdinal_(failingOrdinal) {}

  void wait() override {
    std::fenv_t original;
    require(std::fegetenv(&original) == 0,
            "cannot read the floating-point environment");
    while (!tasks_.empty()) {
      const unsigned ordinal = tasks_.size() - 1;
      require(std::fesetround(ordinal == failingOrdinal_ ? FE_TONEAREST
                                                         : FE_TOWARDZERO) == 0,
              "cannot select the fixture scoring rounding mode");
      auto task = std::move(tasks_.back());
      tasks_.pop_back();
      task();
    }
    require(std::fesetenv(&original) == 0,
            "cannot restore the floating-point environment");
  }
  void wait(llvm::ThreadPoolTaskGroup &) override { wait(); }
  unsigned getMaxConcurrency() const override { return 2; }

private:
  void asyncEnqueue(llvm::unique_function<void()> task,
                    llvm::ThreadPoolTaskGroup *) override {
    tasks_.push_back(std::move(task));
  }

  std::optional<unsigned> failingOrdinal_;
  std::vector<llvm::unique_function<void()>> tasks_;
};

struct PrefixTraceFixture final {
  ResolvedPnrConfigView config;
  std::array<ArtifactRootReference, 2> traces;
};

PrefixTraceFixture
checkCorrectionTracePrefix(const CorrectionProblemRef &problem,
                           ResolvedConfig config,
                           const ArtifactRootReference &badBundle,
                           const ArtifactStore &store, const BlobStore &blobs) {
  auto &search = config.dse.spatialPnr.search;
  search.completionGoal = ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  search.initializer.seedAttemptCount = 2;
  const auto view = take(projectResolvedSpatialPnrConfigView(config));
  const auto dataflow =
      take(::dataflow::importCanonicalDataflow(problem.dataflow, store));
  const auto tech =
      take(mapping::importTechMapping(problem.techMapping, store));
  const auto fabric =
      take(fabric::importEntireFabricRoot(problem.fabric, store));
  const auto constraints = take(
      mapping::importSpatialMappingConstraintSet(problem.constraints, store));
  const auto timing = take(fabric::importFabricPhysicalTimingProfile(
      problem.physicalTimingProfile, fabric.view(), store));
  const auto adopted =
      take(evaluation::importModelParameterBundle(badBundle, store, blobs));
  const SpatialPnrCorrectionInputs correction{
      SpatialCorrectionPolicyInput{badBundle, std::cref(adopted)}, {}, {}};
  SpatialPnrGenerationInputs inputs{
      dataflow.view(),    tech.view(), fabric.view(), timing, view,
      constraints.view(), store};
  inputs.correction = &correction;
  inputs.candidateWorkerCount = 2;
  inputs.maximumCandidatePublications = 1;

  OrderedCorrectionWorkers suffixError(1);
  const auto scored = generateSpatialMappings(inputs, suffixError);
  const auto *generated = std::get_if<GeneratedSpatialMappings>(&scored);
  if (const auto *failure = std::get_if<InternalSpatialPnrGeneration>(&scored))
    fixture::fail(failure->diagnostic);
  require(generated && generated->correctionTrace &&
              generated->candidates.size() == 1,
          "suffix scoring failure replaced the prefix candidate");
  const auto trace =
      take(importSpatialCorrectionTrace(*generated->correctionTrace, store));
  require(trace.invocation ==
                  describeSpatialCorrectionTraceInvocation(inputs) &&
              trace.policyBundle == badBundle &&
              trace.outcome ==
                  SpatialCorrectionTraceOutcome{
                      PnrGenerationTermination::SemanticLimitReached} &&
              trace.candidates == generated->candidates &&
              trace.slots.size() == 2 && trace.slots[0].restartOrdinal == 0 &&
              trace.slots[0].stop == SpatialCorrectionSlotStop::Completed &&
              !trace.slots[0].decisions.empty() &&
              trace.slots[1].restartOrdinal == 1 &&
              trace.slots[1].stop == SpatialCorrectionSlotStop::SuffixFailed &&
              trace.slots[1].decisions.empty() && !trace.slots[1].ending,
          "trace lost the prefix decision or misclassified the failed suffix");

  OrderedCorrectionWorkers prefixError(0);
  const auto failure = generateSpatialMappings(inputs, prefixError);
  const auto *internal = std::get_if<InternalSpatialPnrGeneration>(&failure);
  require(
      internal &&
          internal->reason == InternalSpatialPnrGenerationReason::Correction &&
          llvm::StringRef(internal->diagnostic).contains("logits violate") &&
          llvm::StringRef(internal->diagnostic)
              .contains("restart 1 correction decisions"),
      "prefix scoring failure lost its owner or recorded diagnostics");
  OrderedCorrectionWorkers pendingSuffix;
  const auto bothScored = generateSpatialMappings(inputs, pendingSuffix);
  const auto *first = std::get_if<GeneratedSpatialMappings>(&bothScored);
  require(first && first->correctionTrace,
          "prefix success did not publish a trace");
  const auto pending =
      take(importSpatialCorrectionTrace(*first->correctionTrace, store));
  require(first->accounting.finalizedRestarts == 1 &&
              pending.slots.size() == 2 &&
              pending.slots[1].stop == SpatialCorrectionSlotStop::Interrupted &&
              pending.slots[1].ending && !pending.slots[1].decisions.empty(),
          "prefix closure completed an undecided suffix candidate");

  const auto replayTrace = [&](const ArtifactRootReference &reference,
                               std::uint32_t workers = 2) {
    const SpatialPnrCorrectionInputs replay{std::nullopt, reference, {}};
    auto replayInputs = inputs;
    replayInputs.correction = &replay;
    replayInputs.candidateWorkerCount = workers;
    return generateSpatialMappings(replayInputs);
  };
  for (const auto &reference :
       {*generated->correctionTrace, *first->correctionTrace}) {
    const auto published = take(importSpatialCorrectionTrace(reference, store));
    for (const auto workers : {1U, 2U, 4U}) {
      const auto replayed = replayTrace(reference, workers);
      const auto *result = std::get_if<GeneratedSpatialMappings>(&replayed);
      require(result && result->candidates == published.candidates &&
                  describeSpatialCorrectionTraceOutcome(replayed) ==
                      std::optional{published.outcome} &&
                  result->accounting.seedAttemptSlots == 1 &&
                  result->accounting.correctionSteps ==
                      published.slots[0].decisions.size(),
              "replay executed or charged an interrupted or failed suffix");
    }
  }
  auto missingPrefix = pending;
  missingPrefix.slots[0].stop = SpatialCorrectionSlotStop::Interrupted;
  missingPrefix.slots[1].stop = SpatialCorrectionSlotStop::Completed;
  const auto expectMismatch = [&](const SpatialCorrectionTrace &changed,
                                  llvm::StringRef diagnostic) {
    const auto result = replayTrace(
        take(detail::publishSpatialCorrectionTrace(changed, store)));
    const auto *invalid = std::get_if<InvalidSpatialPnrGeneration>(&result);
    require(
        invalid &&
            invalid->reason ==
                InvalidSpatialPnrGenerationReason::CorrectionTraceMismatch &&
            llvm::StringRef(invalid->diagnostic).contains(diagnostic),
        "replay accepted an invalid result prefix");
  };
  expectMismatch(missingPrefix, "missing a Completed slot");
  missingPrefix.slots.erase(missingPrefix.slots.begin());
  expectMismatch(missingPrefix, "missing a Completed slot");
  auto extraDecision = trace;
  extraDecision.slots[0].decisions.push_back(
      extraDecision.slots[0].decisions.back());
  expectMismatch(extraDecision, "decisions or ending did not match");
  auto outsideDomain = pending;
  ++std::get<SpatialCorrectionTraceComputeValue>(
        outsideDomain.slots[1].decisions[0].value)
        .context.ordinal;
  expectMismatch(outsideDomain, "outside the frozen anchor domain");
  auto failedPrefix = pending;
  failedPrefix.outcome = SpatialCorrectionTraceInterrupted{};
  failedPrefix.slots[0].stop = SpatialCorrectionSlotStop::SuffixFailed;
  failedPrefix.slots[1].stop = SpatialCorrectionSlotStop::Completed;
  expectMismatch(failedPrefix, "suffix failure is within");
  failedPrefix.slots[1].stop = SpatialCorrectionSlotStop::Interrupted;
  expectMismatch(failedPrefix, "suffix failure is within");
  auto recordedStop = trace;
  recordedStop.outcome = SpatialCorrectionTraceInterrupted{};
  const auto stoppedReplay = replayTrace(
      take(detail::publishSpatialCorrectionTrace(recordedStop, store)));
  const auto *stoppedResult =
      std::get_if<InterruptedSpatialPnrGeneration>(&stoppedReplay);
  require(stoppedResult && stoppedResult->candidates == generated->candidates &&
              stoppedResult->accounting.seedAttemptSlots == 1 &&
              stoppedResult->accounting.correctionSteps ==
                  trace.slots[0].decisions.size(),
          "recorded interruption did not retain its replayed candidate prefix");

  struct AdmissionControl final {
    mutable unsigned polls = 0;
  } admissionControl;
  inputs.executionControl =
      ExecutionControlView(&admissionControl, [](const void *value) {
        return ++static_cast<const AdmissionControl *>(value)->polls > 1;
      });
  const auto interrupted = generateSpatialMappings(inputs);
  const auto *stopped =
      std::get_if<InterruptedSpatialPnrGeneration>(&interrupted);
  require(stopped && stopped->correctionTrace &&
              stopped->snapshot.stage ==
                  SpatialPnrInterruptionStage::FrozenModelConstruction,
          "interruption after Input Admission failed to publish a trace");
  const auto zeroSlots =
      take(importSpatialCorrectionTrace(*stopped->correctionTrace, store));
  require(zeroSlots.slots.empty() && zeroSlots.candidates.empty() &&
              std::holds_alternative<SpatialCorrectionTraceInterrupted>(
                  zeroSlots.outcome),
          "pre-restart interruption recorded spurious search work");
  llvm::outs() << "correction trace classified an identical prefix and suffix "
                  "scoring failure\n";
  return {view, {*generated->correctionTrace, *first->correctionTrace}};
}

} // namespace

void checkCorrectionPolicyInference(const CorrectionPolicyFixture &fixture,
                                    const ResolvedConfig &annealingBase,
                                    const ResolvedConfig &learnedConfig,
                                    const FrozenSpatialPnrProblemHandle &frozen,
                                    const CorrectionProblemRef &problem,
                                    const ArtifactStore &store) {
  const auto config = take(projectResolvedSpatialPnrConfigView(learnedConfig));
  const auto counterpart = counterpartFor(annealingBase, learnedConfig);
  const BlobStore blobs(fixture.blobStore);
  const auto schema = evaluation::modelParameterBundleSchema;
  const auto bundleRef = [&](llvm::StringRef identity) {
    return ArtifactRootReference{
        schema.identity.str(), schema.version,
        take(ArtifactIdentity::fromBytes(
            llvm::arrayRefFromStringRef(llvm::fromHex(identity))))};
  };
  const auto bundle = bundleRef(fixture.policyIdentity);
  const auto prefix = checkCorrectionTracePrefix(
      problem, learnedConfig, bundleRef(fixture.badScoresIdentity), store,
      blobs);

  const auto count = config.policy().search.initializer.seedAttemptCount;
  std::vector<std::vector<SpatialCorrectionAction>> actions(count);
  std::vector<std::optional<SpatialCorrectionEnding>> endings(count);
  const auto record = [&](std::uint32_t ordinal,
                          llvm::ArrayRef<SpatialCorrectionAction> taken,
                          std::optional<SpatialCorrectionEnding> ending) {
    auto &decisions = actions[ordinal];
    decisions.assign(taken.begin(), taken.end());
    endings[ordinal] = ending;
  };
  const auto invoke = [&](const SpatialPnrCorrectionInputs &correction,
                          ExecutionResourceBudget budget = {}) {
    return generateSpatialMappingsFromRefs(problem, configBytes(config), store,
                                           &correction, 2, std::nullopt, {},
                                           budget);
  };
  const SpatialPnrCorrectionInputs inference{
      SpatialCorrectionPolicyInput{bundle, std::cref(blobs)}, {}, record};
  const auto adopted =
      take(evaluation::importModelParameterBundle(bundle, store, blobs));
  const auto *parameters =
      adopted.parametersIf<learned::AdoptedCorrectionPolicy>();
  require(parameters != nullptr, "fixture bundle lost the adopted policy");
  const auto native = take(detail::boundSpatialCorrectionStorage(*frozen));
  const auto runtime = learned::boundCorrectionInference(parameters->scorer(),
                                                         native.inferenceShape);
  require(runtime && runtime->workerBytes > 0,
          "fixture requires nonempty inference scratch");
  const std::uint64_t withoutBuiltin =
      frozen->statistics().context.retainedBytes +
      native.sharedObservationBytes +
      take(detail::boundSpatialCorrectionTraceStorage(*frozen)) +
      native.workerBytes + runtime->sharedBytes + runtime->workerBytes;
  const auto builtin =
      take(detail::boundSpatialCorrectionBuiltinScratch(*frozen, native));
  const auto minimum = withoutBuiltin + builtin;
  require(builtin > 0, "fixture requires builtin worker scratch");
  for (const auto grant : {withoutBuiltin, minimum - 1}) {
    ExecutionResourceBudget insufficient;
    insufficient.memoryBytes = grant;
    const auto refused = invoke(inference, insufficient);
    const auto *abort = std::get_if<InternalSpatialPnrGeneration>(&refused);
    require(
        abort && abort->abort == SpatialPnrExecutionAbort::ResourceExhausted &&
            abort->accounting == SpatialPnrGenerationAccounting{} &&
            llvm::none_of(endings,
                          [](const auto &entry) { return entry.has_value(); }),
        "inference started without its full worker reservation");
  }

  SpatialCorrectionRun run(0);
  require(take(run.start(frozen, {})) == SpatialCorrectionStartKind::Ready,
          "cannot project the fixture's scoring input");
  const auto observation = buildCorrectionObservation(run);
  auto a = learned::createCorrectionSamplingStream(17);
  auto b = learned::createCorrectionSamplingStream(29);
  auto sameSeed = learned::createCorrectionSamplingStream(17);
  require(a && b && sameSeed, "cannot initialize fixture sampling streams");
  const auto draw = [&](learned::CorrectionSamplingStream &sampling) {
    const auto result = learned::sampleCorrectionAction(
        parameters->scorer(), sampling, observation, run.anchors().size(),
        buildCorrectionCandidateSet);
    require(result.error == learned::CorrectionScoringError::None,
            "fixture scoring failed");
    return std::pair{result.anchor, result.value};
  };
  for (int drawIndex = 0; drawIndex != 16; ++drawIndex) {
    auto expected = draw(*a);
    (void)draw(*b);
    require(expected == draw(*sameSeed),
            "interleaving changed a correction generator's draws");
  }
  ExecutionResourceBudget sufficient;
  sufficient.memoryBytes = minimum;
  const auto scored = invoke(inference, sufficient);
  if (const auto *incomplete =
          std::get_if<IncompleteSpatialPnrGeneration>(&scored))
    fixture::fail(incomplete->diagnostic);
  const auto *generated = std::get_if<GeneratedSpatialMappings>(&scored);
  require(generated && !generated->candidates.empty() &&
              generated->correctionTrace,
          "native inference did not publish a Mapping and trace");
  auto trace =
      take(importSpatialCorrectionTrace(*generated->correctionTrace, store));
  require(trace.policyBundle == bundle &&
              trace.candidates == generated->candidates &&
              trace.slots.size() == count,
          "native trace lost the bundle, candidates or slots");
  for (const auto &[ordinal, slot] : llvm::enumerate(trace.slots))
    require(slot.restartOrdinal == ordinal &&
                slot.stop == SpatialCorrectionSlotStop::Completed &&
                slot.decisions.size() == actions[ordinal].size() &&
                slot.ending == endings[ordinal],
            "native trace differs from the correction transition observer");

  std::optional<ArtifactRootReference> published;
  const auto begin = std::chrono::steady_clock::now();
  const auto observePublication = [&](const ArtifactRootReference &root,
                                      const auto &objective, auto time) {
    require(objective && time >= begin,
            "verified publication lacks objective or timing evidence");
    published = root;
  };
  const ExecutionControlView stopAfterPublication(
      &published, [](const void *value) {
        return static_cast<const std::optional<ArtifactRootReference> *>(value)
            ->has_value();
      });
  const auto retained = generateSpatialMappingsFromRefs(
      problem, configBytes(config), store, &inference, 1, std::nullopt,
      stopAfterPublication, sufficient, observePublication);
  const auto *retainedOutcome =
      std::get_if<InterruptedSpatialPnrGeneration>(&retained);
  require(published && retainedOutcome && retainedOutcome->correctionTrace &&
              retainedOutcome->candidates == std::vector{*published} &&
              take(importSpatialCorrectionTrace(
                       *retainedOutcome->correctionTrace, store))
                      .candidates == retainedOutcome->candidates,
          "an interrupted invocation lost its independently verified Mapping");

  const std::array<std::uint8_t, ArtifactIdentity::byteSize> absentBundle{};
  trace.policyBundle.artifact = take(ArtifactIdentity::fromBytes(absentBundle));
  auto opaqueBytes = take(encodeSpatialCorrectionTrace(trace));
  const ArtifactRootReference opaqueReference{
      spatialCorrectionTraceSchema.identity.str(),
      spatialCorrectionTraceSchema.version,
      take(store.put(spatialCorrectionTraceSchema, opaqueBytes))};
  require(take(importSpatialCorrectionTrace(opaqueReference, store)) == trace,
          "strict trace import resolved its absent policy bundle");
  auto bytes = opaqueBytes.bytes();
  std::vector<std::uint8_t> trailing(bytes.begin(), bytes.end());
  trailing.push_back(0);
  auto malformed =
      decodeSpatialCorrectionTrace(CanonicalSemanticBytes(std::move(trailing)));
  require(!malformed, "strict trace decoder accepted trailing bytes");
  llvm::consumeError(malformed.takeError());

  bool stopBeforeFinalization = false;
  const ExecutionControlView control(
      &stopBeforeFinalization,
      [](const void *value) { return *static_cast<const bool *>(value); });
  const auto stop = [&](std::uint32_t, llvm::ArrayRef<SpatialCorrectionAction>,
                        std::optional<SpatialCorrectionEnding>) {
    stopBeforeFinalization = true;
  };
  SpatialPnrCorrectionInputs stoppable = inference;
  stoppable.record = stop;
  const auto interrupted =
      generateSpatialMappingsFromRefs(problem, configBytes(config), store,
                                      &stoppable, 1, std::nullopt, control);
  const auto *stopped =
      std::get_if<InterruptedSpatialPnrGeneration>(&interrupted);
  require(stopped && stopped->correctionTrace && stopped->candidates.empty() &&
              stopped->snapshot.stage ==
                  SpatialPnrInterruptionStage::CandidateFinalization,
          "interrupted finalization failed to publish its trace");
  const auto interruptedTrace =
      take(importSpatialCorrectionTrace(*stopped->correctionTrace, store));
  require(
      interruptedTrace.slots.size() == 1 &&
          interruptedTrace.slots[0].stop ==
              SpatialCorrectionSlotStop::Interrupted &&
          !interruptedTrace.slots[0].decisions.empty() &&
          interruptedTrace.slots[0].ending,
      "interruption erased transitions or completed a pending finalization");
  const auto replayedStop =
      invoke({std::nullopt, stopped->correctionTrace, {}});
  const auto *recordedStop =
      std::get_if<InterruptedSpatialPnrGeneration>(&replayedStop);
  require(recordedStop && recordedStop->candidates.empty() &&
              recordedStop->accounting == SpatialPnrGenerationAccounting{},
          "replay executed an interrupted slot awaiting finalization");
  stopBeforeFinalization = false;
  const SpatialPnrCorrectionInputs stoppableReplay{std::nullopt,
                                                   opaqueReference, stop};
  const auto stoppedAgain = generateSpatialMappingsFromRefs(
      problem, configBytes(config), store, &stoppableReplay, 1, std::nullopt,
      control);
  const auto *ownStop =
      std::get_if<InterruptedSpatialPnrGeneration>(&stoppedAgain);
  require(ownStop && ownStop->candidates.empty() &&
              ownStop->snapshot.stage ==
                  SpatialPnrInterruptionStage::CandidateFinalization,
          "replay interruption was mistaken for a changed candidate set");

  const auto replayed = invoke({std::nullopt, opaqueReference, {}});
  const auto *withoutBundle = std::get_if<GeneratedSpatialMappings>(&replayed);
  require(withoutBundle && withoutBundle->candidates == generated->candidates &&
              withoutBundle->accounting == generated->accounting,
          "the same choices produced a different Mapping without the bundle");

  const auto publish = [&](const SpatialCorrectionTrace &changed) {
    return take(detail::publishSpatialCorrectionTrace(changed, store));
  };
  const auto expectInvalid = [&](const ArtifactRootReference &reference,
                                 InvalidSpatialPnrGenerationReason reason,
                                 llvm::StringRef diagnostic) {
    const auto result = invoke({std::nullopt, reference, {}});
    const auto *invalid = std::get_if<InvalidSpatialPnrGeneration>(&result);
    require(invalid && invalid->reason == reason &&
                llvm::StringRef(invalid->diagnostic).contains(diagnostic),
            "replay did not return the expected typed invalid outcome");
    if (reason == InvalidSpatialPnrGenerationReason::FrozenInput)
      require(invalid->accounting == SpatialPnrGenerationAccounting{},
              "failed admission executed replay work");
  };
  using Invalid = InvalidSpatialPnrGenerationReason;
  auto malformedBytes = std::vector<std::uint8_t>(bytes.begin(), bytes.end());
  malformedBytes.push_back(0);
  auto malformedReference = opaqueReference;
  malformedReference.artifact = take(store.put(
      spatialCorrectionTraceSchema, CanonicalSemanticBytes(malformedBytes)));
  expectInvalid(malformedReference, Invalid::FrozenInput, "trailing");
  auto unordered = trace;
  for (auto &slot : unordered.slots) {
    slot.decisions.clear();
    slot.ending.reset();
  }
  const auto framed = take(encodeSpatialCorrectionTrace(unordered));
  auto unorderedBytes =
      std::vector<std::uint8_t>(framed.bytes().begin(), framed.bytes().end());
  // A slot with no decisions or ending occupies 8 + 8 + 1 + 1 bytes.
  // Turn the last two ascending ordinals into duplicates.
  const auto lastOrdinal = unorderedBytes.end() - 18;
  std::copy_n(lastOrdinal - 18, 8, lastOrdinal);
  malformedReference.artifact = take(store.put(
      spatialCorrectionTraceSchema, CanonicalSemanticBytes(unorderedBytes)));
  expectInvalid(malformedReference, Invalid::FrozenInput, "slot order");
  auto changed = trace;
  changed.slots.back().restartOrdinal = count;
  expectInvalid(publish(changed), Invalid::FrozenInput, "exceeds configured");
  changed = trace;
  changed.slots.pop_back();
  expectInvalid(publish(changed), Invalid::FrozenInput, "every configured");
  for (const auto stop : {SpatialCorrectionSlotStop::Interrupted,
                          SpatialCorrectionSlotStop::SuffixFailed}) {
    changed = trace;
    changed.slots.back().stop = stop;
    expectInvalid(publish(changed), Invalid::FrozenInput,
                  stop == SpatialCorrectionSlotStop::Interrupted
                      ? "interrupted slot"
                      : "suffix failure");
  }
  changed = trace;
  changed.invocation.publicationCap = 1;
  expectInvalid(publish(changed), Invalid::FrozenInput, "invocation differs");
  changed = trace;
  ++changed.invocation.correction.version.minor;
  expectInvalid(publish(changed), Invalid::FrozenInput, "invocation differs");
  changed = trace;
  changed.invocation.config.digest = changed.invocation.physicalTiming.digest;
  expectInvalid(publish(changed), Invalid::FrozenInput, "invocation differs");
  changed = trace;
  changed.invocation.roots.techMapping = changed.candidates.front();
  expectInvalid(publish(changed), Invalid::FrozenInput, "invocation differs");

  changed = trace;
  changed.slots.clear();
  expectInvalid(publish(changed), Invalid::CorrectionTraceMismatch,
                "slotless trace reached restart processing");
  changed = trace;
  changed.slots[0].decisions.pop_back();
  expectInvalid(publish(changed), Invalid::CorrectionTraceMismatch,
                "recorded decisions ended");
  changed = trace;
  changed.slots[0].ending = SpatialCorrectionEnding::NoAnchors;
  expectInvalid(publish(changed), Invalid::CorrectionTraceMismatch,
                "ending did not match");
  changed.slots[0].ending.reset();
  expectInvalid(publish(changed), Invalid::CorrectionTraceMismatch,
                "ending did not match");
  changed = trace;
  // This supported domain value is the current binding after the first
  // transition, so using it as the second action is outside step support.
  changed.slots[0].decisions[1] = changed.slots[0].decisions[0];
  expectInvalid(publish(changed), Invalid::CorrectionTraceMismatch,
                "unsupported");
  changed = trace;
  changed.candidates.clear();
  const auto different = invoke({std::nullopt, publish(changed), {}});
  const auto *disagreement =
      std::get_if<InternalSpatialPnrGeneration>(&different);
  require(disagreement &&
              disagreement->reason ==
                  InternalSpatialPnrGenerationReason::Correction &&
              disagreement->accounting == generated->accounting,
          "matching actions with different candidates did not report "
          "InternalError");

  const auto configJson = [](const ResolvedPnrConfigView &view) {
    return llvm::json::Object{
        {"descriptor", llvm::toHex(view.schemaDescriptorBytes(), true)},
        {"bytes", llvm::toHex(view.canonicalViewBytes(), true)},
        {"digest", llvm::toHex(view.digest().bytes(), true)}};
  };
  const auto referenceJson = [](const ArtifactRootReference &reference) {
    return llvm::json::Object{
        {"schema_identity", reference.schemaIdentity},
        {"schema_version", llvm::json::Array{reference.schemaVersion.major,
                                             reference.schemaVersion.minor}},
        {"artifact", llvm::toHex(reference.artifact.bytes(), true)}};
  };
  llvm::json::Array candidates;
  for (const auto &candidate : generated->candidates)
    candidates.push_back(llvm::toHex(candidate.artifact.bytes(), true));
  llvm::json::Array prefixTraces;
  for (const auto &reference : prefix.traces)
    prefixTraces.push_back(llvm::toHex(reference.artifact.bytes(), true));
  llvm::json::Object report{
      {"config", configJson(config)},
      {"counterpart", configJson(counterpart)},
      {"prefix_config", configJson(prefix.config)},
      {"prefix_traces", std::move(prefixTraces)},
      {"problem",
       llvm::json::Object{
           {"dataflow", referenceJson(problem.dataflow)},
           {"tech_mapping", referenceJson(problem.techMapping)},
           {"fabric", referenceJson(problem.fabric)},
           {"constraints", referenceJson(problem.constraints)},
           {"physical_timing_profile",
            referenceJson(problem.physicalTimingProfile)},
           {"physical_timing_digest",
            llvm::toHex(problem.physicalTimingDigest.bytes(), true)}}},
      {"candidates", std::move(candidates)}};
  std::error_code error;
  llvm::raw_fd_ostream output(fixture.report, error);
  require(!error, "cannot write the correction policy fixture");
  output << llvm::json::Value(std::move(report)) << '\n';
}

} // namespace loom::pnr::test
