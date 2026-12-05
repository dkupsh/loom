#include "TechMappingCandidateTestSupport.h"

#include "Generator/SpatialPnrExecution.h"
#include "Mapping/Artifact/MappingArtifact.h"
#include "Mapping/Artifact/MappingConstraintSet.h"
#include "PnR/MappingObjective.h"
#include "PnR/SpatialAnnealingSearch.h"
#include "PnR/SpatialCandidateInitializer.h"
#include "PnR/SpatialCandidateState.h"
#include "PnR/SpatialCanonicalSeed.h"
#include "PnR/SpatialPnrGenerator.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace {

[[noreturn]] void fail(llvm::StringRef message) {
  llvm::errs() << "tech mapping candidate test: " << message << '\n';
  std::exit(1);
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    fail(llvm::toString(value.takeError()));
  return std::move(*value);
}

void requireSuccess(llvm::Error error) {
  if (error)
    fail(llvm::toString(std::move(error)));
}

} // namespace

void loom::test::exerciseSpatialAnnealingReplay(
    const pnr::FrozenSpatialPnrProblemHandle &problem, bool warmScratch) {
  const auto &realizations = problem->realizations();
  auto annealedFirst = take(pnr::createCanonicalSpatialCandidate(problem));
  auto annealedReplay = take(pnr::createCanonicalSpatialCandidate(problem));
  const auto firstEntryObjective =
      take(problem->objectiveProgram().evaluate(*annealedFirst));
  const bool firstEntryFullyRouted =
      annealedFirst->unroutedObligationCount() == 0;
  pnr::SpatialAnnealingSearchScratch firstSearch;
  const auto firstStatistics = take(firstSearch.run(annealedFirst, 0));
  const std::size_t warmStorage = firstSearch.retainedStorageBytes();
  pnr::SpatialAnnealingSearchScratch independentSearch;
  const auto replayStatistics =
      warmScratch ? take(firstSearch.run(annealedReplay, 0))
                  : take(independentSearch.run(annealedReplay, 0));
  if (!(firstStatistics == replayStatistics))
    fail("Spatial annealing replay changed its search statistics");
  if (warmScratch && firstSearch.retainedStorageBytes() != warmStorage)
    fail("warm Spatial annealing replay changed retained storage");
  const std::uint64_t configuredCalibration =
      problem->config()
          .policy()
          .search.annealingSearch()
          .annealing.calibrationProposalCount;
  if (firstStatistics.calibrationProposalSlots != 0 &&
      firstStatistics.calibrationProposalSlots != configuredCalibration)
    fail("Spatial annealing changed its fixed calibration schedule");
  if (firstStatistics.minimumTemperatureLevelCount != 1 ||
      firstStatistics.calibrationProposalSlots != configuredCalibration)
    fail("Spatial annealing did not execute its exact fixed schedule");
  if (firstStatistics.exactClosureReached &&
      !firstStatistics.bestFeasibleIncumbentRestored)
    fail("Spatial annealing did not restore its best feasible incumbent");
  if (!firstStatistics.exactClosureReached && firstEntryFullyRouted) {
    if (!firstStatistics.bestSelectedRankIncumbentRestored)
      fail("Spatial annealing did not restore its best selected-rank "
           "incumbent");
    const auto resultObjective =
        take(problem->objectiveProgram().evaluate(*annealedFirst));
    if (take(problem->objectiveProgram().compareSelectedRank(
            resultObjective, {}, firstEntryObjective, {})) > 0)
      fail("Spatial annealing returned a candidate worse than its entry "
           "incumbent");
  }
  if (firstStatistics.acceptedWorseningActionCount == 0)
    fail("Spatial annealing never traversed an accepted worsening state");

  const auto requireSameCandidate = [&](const pnr::SpatialCandidateState &lhs,
                                        const pnr::SpatialCandidateState &rhs) {
    for (pnr::PnrIndex realization = 0;
         realization < realizations.computeRealizations().size();
         ++realization) {
      const auto &left = lhs.computeBinding(realization);
      const auto &right = rhs.computeBinding(realization);
      if (left.placement != right.placement ||
          left.instructionContext != right.instructionContext)
        fail("Spatial annealing replay changed a compute binding");
    }
    for (pnr::PnrIndex realization = 0;
         realization < realizations.memoryRealizations().size(); ++realization)
      if (lhs.memoryBinding(realization).placement !=
          rhs.memoryBinding(realization).placement)
        fail("Spatial annealing replay changed a memory binding");
    for (pnr::PnrIndex demand = 0;
         demand < problem->ports().portDemands().size(); ++demand)
      if (lhs.portAttachment(demand) != rhs.portAttachment(demand))
        fail("Spatial annealing replay changed a port attachment");
    for (pnr::PnrIndex boundary = 0;
         boundary < problem->ports().graphBoundaries().size(); ++boundary)
      if (lhs.graphBoundaryAttachment(boundary) !=
          rhs.graphBoundaryAttachment(boundary))
        fail("Spatial annealing replay changed a boundary attachment");
    for (pnr::PnrIndex actor = 0; actor < realizations.memoryActors().size();
         ++actor)
      if (lhs.memoryOperationPlan(actor) != rhs.memoryOperationPlan(actor))
        fail("Spatial annealing replay changed a memory operation plan");
    for (pnr::PnrIndex binding = 0;
         binding < problem->memory().logicalBindings().size(); ++binding) {
      const auto &left = lhs.logicalMemoryBinding(binding);
      const auto &right = rhs.logicalMemoryBinding(binding);
      if (left.target != right.target ||
          left.physicalOffsetBytes != right.physicalOffsetBytes)
        fail("Spatial annealing replay changed a logical-memory binding");
    }
    for (pnr::PnrIndex use = 0; use < problem->memory().rootedUses().size();
         ++use)
      if (lhs.memoryUseDispatch(use) != rhs.memoryUseDispatch(use))
        fail("Spatial annealing replay changed a memory dispatch");
    for (pnr::PnrIndex exposure = 0;
         exposure < problem->memory().exposures().size(); ++exposure)
      if (lhs.memoryExposureSelection(exposure) !=
          rhs.memoryExposureSelection(exposure))
        fail("Spatial annealing replay changed a memory exposure");
    for (pnr::PnrIndex net = 0; net < problem->transfers().logicalNets().size();
         ++net) {
      const auto &left = lhs.routeTree(net);
      const auto &right = rhs.routeTree(net);
      if (left.sourceEndpoint() != right.sourceEndpoint() ||
          !llvm::equal(left.nodeStorage(), right.nodeStorage()))
        fail("Spatial annealing replay changed a RouteTree");
      for (pnr::PnrIndex sink = 0;
           sink < problem->transfers().logicalNets()[net].sinkCount; ++sink)
        if (left.sinkEndpoint(sink) != right.sinkEndpoint(sink))
          fail("Spatial annealing replay changed a route sink binding");
    }
    const auto leftObjective = take(problem->objectiveProgram().evaluate(lhs));
    const auto rightObjective = take(problem->objectiveProgram().evaluate(rhs));
    if (leftObjective.codes() != rightObjective.codes())
      fail("Spatial annealing replay changed its final objective");
  };
  requireSuccess(annealedFirst->verify());
  requireSuccess(annealedReplay->verify());
  requireSameCandidate(*annealedFirst, *annealedReplay);

  auto foreignSeed = firstSearch.run(
      annealedReplay,
      problem->config().policy().search.initializer.seedAttemptCount);
  if (foreignSeed)
    fail("Spatial annealing accepted an out-of-range seed ordinal");
  llvm::consumeError(foreignSeed.takeError());
}

void loom::test::exerciseSpatialDirectReplay(
    pnr::SpatialPnrGenerationInputs inputs,
    const pnr::FrozenSpatialPnrProblemHandle &problem, bool warmProblem,
    const pnr::FrozenSpatialPnrProblemHandle &foreignProblem,
    const ArtifactStore &interruptedStore) {
  using namespace pnr;
  using Publication =
      std::pair<ArtifactRootReference, std::vector<std::uint64_t>>;
  std::mutex observerMutex;
  std::vector<Publication> observed;
  const auto observe = [&](const ArtifactRootReference &ref,
                           const std::optional<dse::ObjectiveVector> &objective,
                           std::chrono::steady_clock::time_point finalizedAt) {
    if (!objective || finalizedAt > std::chrono::steady_clock::now())
      fail("Spatial replay lost publication telemetry");
    std::lock_guard<std::mutex> lock(observerMutex);
    observed.emplace_back(ref, objective->codes().vec());
  };
  inputs.observePublication = observe;
  const auto &search = inputs.config.policy().search;
  const bool extended = search.spatialAnnealingOptions() != nullptr;
  const bool firstVerified = search.completionGoal ==
                             ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  const auto recorded = generateSpatialMappings(inputs);
  const auto result = describeSpatialPnrReplayResult(recorded);
  if (!result || result->candidates.empty() || observed.empty())
    fail("direct Spatial recording did not publish a verified candidate");
  const auto expectedSeeds = result->formalAccounting.seedAttemptSlots;
  if (expectedSeeds == 0 ||
      expectedSeeds > search.initializer.seedAttemptCount ||
      (!firstVerified &&
       expectedSeeds != search.initializer.seedAttemptCount) ||
      (firstVerified && !extended && expectedSeeds != 1))
    fail("direct Spatial recording completed an unexpected seed prefix");
  if (extended) {
    const auto &work = result->formalAccounting;
    if (work.endpointExpansionSlots == 0 ||
        work.plannedNegotiationIterationSlots != 0 ||
        work.negotiationIterationSlots != 0 ||
        work.finalClosureAttempts != expectedSeeds ||
        (!firstVerified && (work.calibrationProposalSlots == 0 ||
                            work.annealingBaseProposalSlots == 0)))
      fail("composed Spatial run did not use the selected restart work");
    for (const auto &ref : result->candidates) {
      const auto mapping =
          take(loom::mapping::importSpatialMapping(ref, inputs.store));
      requireSuccess(loom::mapping::admitSpatialMappingConstraints(
          inputs.dataflow, inputs.techMapping, inputs.fabric,
          inputs.constraints, mapping.view()));
    }
  }
  const auto recordedPublications = std::exchange(observed, {});
  const SpatialPnrReplayExpectation expectation{
      describeSpatialPnrReplayInvocation(inputs), *result};
  const llvm::StringRef expectedConfig = extended
                                             ? "loom.spatial_pnr.config.17.3"
                                             : "loom.spatial_pnr.config.17.2";
  const llvm::StringRef expectedAnnealing =
      extended ? llvm::StringRef("loom.spatial_pnr.annealing 2.1")
               : llvm::StringRef(spatialAnnealingDescriptor);
  if (expectation.invocation.configDescriptor != expectedConfig ||
      expectation.invocation.annealingDescriptor != expectedAnnealing)
    fail("direct Spatial recording did not use the selected descriptor pair");

  if (warmProblem)
    inputs.preparedActiveProblem = problem;
  inputs.replayExpectation = &expectation;
  const auto requireReplay = [&] {
    const auto replayed = generateSpatialMappings(inputs);
    const auto *generated = std::get_if<GeneratedSpatialMappings>(&replayed);
    const auto replayResult = describeSpatialPnrReplayResult(replayed);
    if (!generated || !replayResult ||
        replayResult->candidates != result->candidates ||
        !(replayResult->outcome == result->outcome) ||
        !(replayResult->formalAccounting == result->formalAccounting) ||
        (!firstVerified &&
         !(generated->accounting == result->formalAccounting)) ||
        generated->accounting.seedAttemptSlots <
            result->formalAccounting.seedAttemptSlots ||
        std::exchange(observed, {}) != recordedPublications)
      fail("direct Spatial replay changed formal results or publication order");
  };
  for (std::uint32_t workers : {1U, 4U}) {
    inputs.candidateWorkerCount = workers;
    requireReplay();
  }
  if (extended && warmProblem) {
    const auto allowance =
        take(detail::boundSpatialAnnealingOptionScratch(*problem));
    if (allowance == 0)
      fail("extended Spatial invocation has no option scratch allowance");
    const auto shared = problem->statistics().context.retainedBytes;
    if (!firstVerified)
      llvm::errs() << "extended replay reduced grant\n";
    inputs.executionBudget.memoryBytes = shared + 3 * allowance;
    requireReplay();
    if (!firstVerified) {
      llvm::errs() << "extended replay undersized grant\n";
      inputs.executionBudget.memoryBytes = 1;
      requireReplay();
      inputs.executionBudget.memoryBytes.reset();

      auto handoff = std::make_shared<SpatialPathFinderSeedHandoff>();
      handoff->problemCacheKey = problem->cacheKey();
      handoff->seed =
          take(createSpatialRestartSeed(problem, 0, handoff->workSummary));
      inputs.preparedCanonicalSeed = handoff;
      requireReplay();
      if (!handoff->consumed || handoff->seed ||
          handoff->workSummary.seedAttempts != 1 ||
          handoff->workSummary.endpointExpansions == 0 ||
          handoff->workSummary.negotiationIterations != 0)
        fail("Spatial replay did not consume the exact prepared seed once");
      inputs.preparedCanonicalSeed.reset();
    }
  }
  if (!warmProblem || firstVerified)
    return;

  const auto requireMismatch = [&](auto mutate, bool ranSearch) {
    auto wrong = expectation;
    mutate(wrong);
    auto mismatchInputs = inputs;
    mismatchInputs.replayExpectation = &wrong;
    // Cache validation would reject the foreign frozen problem if reached.
    if (!ranSearch)
      mismatchInputs.preparedActiveProblem = foreignProblem;
    const auto rejected = generateSpatialMappings(mismatchInputs);
    const auto *failure = std::get_if<InternalSpatialPnrGeneration>(&rejected);
    if (!failure ||
        failure->reason != InternalSpatialPnrGenerationReason::ReplayMismatch ||
        (failure->accounting.finalizedRestarts > 0) != ranSearch ||
        !observed.empty())
      fail("Spatial replay mismatch did not fail with buffered publications");
  };
  requireMismatch(
      [](auto &wrong) {
        wrong.invocation.constraints = wrong.invocation.fabric;
      },
      false);
  requireMismatch(
      [extended](auto &wrong) {
        wrong.invocation.configDescriptor =
            extended ? "loom.spatial_pnr.config.17.2"
                     : "loom.spatial_pnr.config.17.3";
      },
      false);
  requireMismatch(
      [extended](auto &wrong) {
        wrong.invocation.annealingDescriptor =
            extended ? "loom.spatial_pnr.annealing 2.0"
                     : "loom.spatial_pnr.annealing 2.1";
      },
      false);
  requireMismatch([](auto &wrong) { wrong.invocation.configBytes.clear(); },
                  false);
  requireMismatch(
      [](auto &wrong) { wrong.invocation.maximumCandidatePublications = 1; },
      false);
  requireMismatch(
      [](auto &wrong) {
        auto bytes = wrong.invocation.timingDigest.bytes();
        bytes.front() ^= 1;
        wrong.invocation.timingDigest =
            take(ComponentViewDigest::fromBytes(bytes));
      },
      false);
  requireMismatch([](auto &wrong) { wrong.invocation.solverBuild.clear(); },
                  false);
  requireMismatch(
      [](auto &wrong) { ++wrong.invocation.workLimits.front().limit; }, false);
  requireMismatch(
      [](auto &wrong) { ++wrong.result.formalAccounting.seedAttemptSlots; },
      true);
  requireMismatch([](auto &wrong) { wrong.result.candidates.pop_back(); },
                  true);
  requireMismatch(
      [](auto &wrong) {
        wrong.result.terminationCause =
            mapping_debug::ClosureStatus::RouteExpansionBudgetExhausted;
      },
      true);
  requireMismatch(
      [](auto &wrong) {
        wrong.result.outcome =
            IncompleteSpatialPnrGenerationReason::NoPreparedSeed;
      },
      true);

  auto wrong = expectation;
  ++wrong.result.formalAccounting.seedAttemptSlots;
  SpatialPnrGenerationInputs stoppedInputs{
      inputs.dataflow,       inputs.techMapping, inputs.fabric,
      inputs.physicalTiming, inputs.config,      inputs.constraints,
      interruptedStore};
  stoppedInputs.maximumCandidatePublications =
      inputs.maximumCandidatePublications;
  const auto stopWhenPublished = [&] {
    auto stored = interruptedStore.get(recordedPublications.front().first);
    if (stored)
      return true;
    llvm::consumeError(stored.takeError());
    return false;
  };
  stoppedInputs.executionControl = {
      &stopWhenPublished, [](const void *context) {
        return (*static_cast<const decltype(stopWhenPublished) *>(context))();
      }};
  stoppedInputs.observePublication = observe;
  stoppedInputs.replayExpectation = &wrong;
  const auto stopped = generateSpatialMappings(stoppedInputs);
  const auto *interrupted =
      std::get_if<InterruptedSpatialPnrGeneration>(&stopped);
  if (!interrupted || !observed.empty() ||
      interrupted->candidates.size() != 1 ||
      interrupted->candidates.front() != recordedPublications.front().first ||
      (extended ? (interrupted->accounting.seedAttemptSlots == 0 ||
                   interrupted->accounting.seedAttemptSlots > expectedSeeds)
                : interrupted->accounting.seedAttemptSlots != 1) ||
      interrupted->snapshot.frontier.publicationSlots != 1)
    fail("interrupted Spatial replay lost its actual publication frontier");
}
