#include "../pnr/CorrectionEnvironmentTestSupport.h"
#include "TechMappingCandidateTestSupport.h"

#include "ADG/Builder.h"
#include "ADG/MemoryLibrary.h"
#include "SpatialCandidateSelectionTestSupport.h"

#include "Common/ArtifactStore.h"
#include "Config/ResolvedConfig.h"
#include "CorrectionEnvironment/CorrectionReward.h"
#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Dataflow/IR/DataflowDialect.h"
#include "Dataflow/IR/DataflowReferenceCodec.h"
#include "Fabric/Artifact/FabricArtifact.h"
#include "Fabric/IR/FabricDialect.h"
#include "Fabric/IR/FabricOps.h"
#include "Fabric/Identity/FabricRefBytes.h"
#include "Generator/SpatialPnrAccounting.h"
#include "Mapping/Artifact/MappingArtifact.h"
#include "Mapping/Artifact/MappingConstraintSet.h"
#include "Mapping/IR/MappingDialect.h"
#include "Mapping/Tech/TechMappingConfig.h"
#include "Mapping/Tech/TechMappingGenerator.h"
#include "Placement/RealizationNeighborhood.h"
#include "PnR/CorrectionObservation.h"
#include "PnR/MappingObjective.h"
#include "PnR/PnrConfig.h"
#include "PnR/SpatialCorrection.h"
#include "PnR/SpatialPnrGenerator.h"
#include "PnR/SpatialPnrProblem.h"
#include "PnR/SpatialPnrStages.h"
#include "SpatialBindingRelationModel.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace loom::test {
namespace {

[[noreturn]] void fail(llvm::StringRef message) {
  llvm::errs() << "spatial correction memory test: " << message << '\n';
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

class TemporaryDirectory final {
public:
  TemporaryDirectory() {
    llvm::SmallString<128> path;
    if (std::error_code error = llvm::sys::fs::createUniqueDirectory(
            "loom-spatial-memory-mapping-artifact", path))
      fail("cannot create ArtifactStore directory: " + error.message());
    path_ = path.str().str();
  }

  ~TemporaryDirectory() {
    if (std::error_code error = llvm::sys::fs::remove_directories(path_))
      llvm::errs() << "cannot remove test directory: " << error.message()
                   << '\n';
  }

  llvm::StringRef path() const { return path_; }

private:
  std::string path_;
};

mlir::MLIRContext makeContext() {
  mlir::DialectRegistry registry;
  registry.insert<::dataflow::DataflowDialect, ::mapping::MappingDialect,
                  ::fabric::FabricDialect, mlir::arith::ArithDialect,
                  mlir::DLTIDialect, mlir::func::FuncDialect,
                  mlir::LLVM::LLVMDialect, mlir::memref::MemRefDialect>();
  return mlir::MLIRContext(registry, mlir::MLIRContext::Threading::DISABLED);
}

dataflow::CanonicalDataflowArtifact
buildMemoryDataflow(mlir::MLIRContext &context, bool thirdOwner = false) {
  std::string program = R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @root(%start: none, %index: index, %m: memref<4xi32>, %ref: memref<4xi32>)
      -> i32 attributes {input_segments = array<i32: 1, 0, 2>,
      result_segments = array<i32: 1, 0, 0>} {
    %v, %done = dataflow.load %m[%index] %start : memref<4xi32>
    dataflow.graph.return values(%v : i32) streams() memories() complete(%done : none)
  }
  dataflow.graph private @view(%start: none, %index: index, %m: memref<4xi32>)
      -> i32 attributes {input_segments = array<i32: 1, 0, 1>,
      result_segments = array<i32: 1, 0, 0>} {
    %view = memref.cast %m : memref<4xi32> to memref<?xi32>
    %v, %done = dataflow.load %view[%index] %start : memref<?xi32>
    dataflow.graph.return values(%v : i32) streams() memories() complete(%done : none)
  }
  dataflow.thread private @worker domain(#dataflow.thread_domain<dense>)(%index: index, %m: memref<4xi32>, %ref: memref<4xi32>) ctrl (%ctrl: none) {
    %v0, %done0 = dataflow.graph.launch @root deps(%ctrl)
        values(%index) stream_inputs() memories(%m, %ref) stream_outputs()
        : (none, index, memref<4xi32>, memref<4xi32>) -> (i32, none)
    %v1, %done1 = dataflow.graph.launch @view deps(%done0)
        values(%index) stream_inputs() memories(%ref) stream_outputs()
        : (none, index, memref<4xi32>) -> (i32, none)
    dataflow.thread.yield %done1 : none
  }
  func.func private @host(%index: index, %m: memref<4xi32>, %ref: memref<4xi32>) {
    %token = dataflow.thread.launch @worker(%index, %m, %ref)
        : (index, memref<4xi32>, memref<4xi32>) -> !dataflow.thread_token
    return
  }
}
)mlir";
  if (thirdOwner) {
    const auto graphEntry = program.find("  dataflow.thread");
    program.insert(graphEntry, R"mlir(
  dataflow.graph private @third(%start: none, %index: index, %m: memref<4xi32>)
      -> (i32, i32)
      attributes {input_segments = array<i32: 1, 0, 1>, result_segments = array<i32: 2, 0, 0>} {
    %v, %done = dataflow.load %m[%index] %start : memref<4xi32>
    dataflow.graph.return values(%v, %v : i32, i32) streams()
        memories()
        complete(%done : none)
  }
)mlir");
    const std::string yield = "dataflow.thread.yield %done1 : none";
    program.replace(program.find(yield), yield.size(), R"mlir(
    %v2a, %v2b, %done2 = dataflow.graph.launch @third deps(%done1)
        values(%index) stream_inputs() memories(%m) stream_outputs()
        : (none, index, memref<4xi32>) -> (i32, i32, none)
    dataflow.thread.yield %done2 : none
)mlir");
  }
  auto module = mlir::parseSourceString<mlir::ModuleOp>(program, &context);
  if (!module)
    fail("cannot parse aggregate memory Dataflow fixture");
  return take(dataflow::finalizeCanonicalDataflow(*module));
}

::fabric::UnsignedDomain singleton(std::uint64_t value) {
  return take(::fabric::UnsignedDomain::fromCanonical({{value, value}}));
}

loom::fabric::FinalizedFabricRoot
buildMemoryFabric(ArtifactStore &store, bool temporal, unsigned engineCount,
                  unsigned capacity, bool managerOnly) {
  adg::LocalMemoryParameters parameters;
  parameters.capacityBytes = 4096;
  parameters.interface = {
      adg::MemoryAccessDomainParameters{128, 128, 16, singleton(64)}, 128, 128};
  parameters.managerEndpoint = false;
  if (temporal)
    parameters.temporal = adg::TemporalMemoryParameters{4, capacity};
  const auto memory =
      take(managerOnly ? adg::makeGeneral64ManagerMemory(
                             {parameters.interface, parameters.temporal})
                       : adg::makeGeneral64LocalMemory(parameters));
  std::vector<adg::PortType> inputs;
  std::vector<adg::PortType> outputs;
  for (unsigned i = 0; i != engineCount; ++i) {
    inputs.insert(inputs.end(), memory.inputTypes().begin(),
                  memory.inputTypes().end());
    outputs.insert(outputs.end(), memory.outputTypes().begin(),
                   memory.outputTypes().end());
  }
  adg::DesignBuilder builder(store);
  auto core =
      take(builder.createSpatialCore("correction-memory", inputs, outputs));
  std::vector<adg::SpatialValue> egress;
  for (unsigned i = 0; i != engineCount; ++i) {
    std::vector<adg::SpatialValue> ingress;
    for (unsigned j = 0; j != memory.inputTypes().size(); ++j)
      ingress.push_back(take(core.input(i * memory.inputTypes().size() + j)));
    auto result = take(core.addMemory(ingress, memory));
    egress.insert(egress.end(), result.values().begin(), result.values().end());
  }
  requireSuccess(core.close(egress));
  return take(std::move(builder).finalize()).roots().front();
}

void checkEnvironmentEpisode(const pnr::ResolvedPnrConfigView &config,
                             const pnr::ResolvedPnrConfigView &counterpart,
                             const pnr::CorrectionProblemRef &ref,
                             const ArtifactStore &store) {
  using namespace pnr;
  using namespace pnr::test;
  using namespace pnr::correction_detail;
  const auto view =
      take(ResolvedCorrectionEnvironmentView::project(configBytes(config)));
  const auto root = take(CorrectionRootCache::process().prepare(
      view, ref, CorrectionEmpty{0}, store));
  const CorrectionTestRootFile file{
      {57}, root->record(CorrectionFeasibilityLabel::Unknown)};
  const auto corpus = take(
      replayTestCorpus(view, counterpart, CorrectionSplit::Train, file, store));
  auto env = take(CorrectionEnvironment::create(
      view, corpus, CorrectionSplit::Train, {17, 0, 0, 0}, view.identity()));
  const auto initial = take(env->reset(file.input().fileSha256));

  const auto prepared =
      take(CorrectionRootCache::process().prepareProblem(view, ref, store));
  SpatialCorrectionRun provider(0);
  if (take(provider.start(std::get<FrozenSpatialPnrProblemHandle>(prepared),
                          {})) != SpatialCorrectionStartKind::Ready ||
      !sameObservation(*initial.observation,
                       buildCorrectionObservation(provider)))
    fail("memory environment start differs from provider");
  const auto logCount = [](std::uint64_t count) {
    return static_cast<float>(std::log1p(static_cast<long double>(count)));
  };
  const auto *policy = config.policy().search.correctionPolicy();
  if (*initial.clock != CorrectionEnvironmentClock{
                            0, logCount(policy->stepLimitFloor),
                            logCount(policy->noProgressStepLimit), 0})
    fail("memory environment clock differs from reset counts");
  const auto phi =
      potential(2, root->facts().unplaced, root->facts().violations);
  double shaped = 0;
  using Outcome = SpatialCorrectionProbeOutcome;
  using Resolution = SpatialCorrectionResolution;
  const std::array<SpatialCorrectionAction, 5> actions{{
      {0, 0},
      {1, 1},
      {1, 0},
      {0, 2},
      {0, 2},
  }};
  std::optional<std::size_t> firstFeasible;
  for (std::size_t i = 0; i != actions.size(); ++i) {
    const auto expected = take(provider.step(actions[i]));
    if (!firstFeasible && provider.hasFeasibleIncumbent())
      firstFeasible = i + 1;
    const auto before = *initial.observation;
    const auto *nodeStorage = initial.observation->nodes.kind.data();
    const auto step = take(env->step(actions[i]));
    if (*step.clock != CorrectionEnvironmentClock{
                           logCount(i + 1), logCount(actions.size() - i - 1),
                           logCount(policy->noProgressStepLimit -
                                    provider.nonImprovingSteps()),
                           logCount(firstFeasible.value_or(0))})
      fail("memory environment clock differs from the consumed decisions");
    if (step.info.outcome != expected.outcome ||
        step.info.resolution != expected.resolution ||
        step.info.energyDifferenceSign != expected.energyDifference.sign ||
        step.truncated)
      fail("memory environment step differs from provider");
    if (i == 2 && (expected.resolution != Resolution::Exchange ||
                   expected.outcome != Outcome::Committed))
      fail("memory trajectory did not commit an Exchange");
    if (i >= 3 && expected.outcome == Outcome::Committed)
      fail("memory trajectory did not refuse the forbidden binding");
    if (i + 1 != actions.size()) {
      if (step.terminated ||
          !sameObservation(*step.observation,
                           buildCorrectionObservation(provider)))
        fail("nonterminal memory observation differs from provider");
      if (i == 3) {
        if (step.reward != 0 ||
            nodeStorage != step.observation->nodes.kind.data() ||
            !sameObservation(before, *step.observation))
          fail("nonterminal refusal changed the contract observation");
      }
      shaped += step.reward;
      continue;
    }

    auto handoff = take(provider.handoff());
    SpatialRestartTailScratch tail;
    SpatialPnrGenerationAccounting accounting;
    if (!step.terminated || !handoff ||
        step.info.ending != SpatialCorrectionEnding::StepLimitReached ||
        step.info.handoff != handoff->kind)
      fail("memory environment did not terminate with the provider handoff");
    const auto result = tail.run(*handoff->candidate, 0,
                                 SpatialSlotHandoff::Ordinary, accounting);
    const auto &outcome = *handoff->candidate;
    const auto &program = outcome.problem().objectiveProgram();
    const auto objective = take(program.evaluate(outcome));
    CorrectionViolationCounts projected{};
    for (const auto &descriptor : mappingViolationDescriptors())
      projected[static_cast<unsigned>(descriptor.kind)] =
          take(spatialMappingViolationValue(outcome, descriptor.kind));
    const bool feasible = take(spatialMappingViolationsAreZero(outcome));
    if ((result.kind != SpatialRestartTailResult::Kind::Candidate &&
         result.kind != SpatialRestartTailResult::Kind::Incomplete) ||
        !sameObservation(*step.observation,
                         buildCorrectionObservation(provider, outcome)) ||
        step.info.terminal->objective.codes() != objective.codes() ||
        step.info.terminal->violations != projected ||
        step.info.terminal->qualityTarget.has_value() != feasible)
      fail("memory terminal result differs from provider tail");
    std::vector<dse::ObjectiveWideValue> values, anchors;
    if (!feasible) {
      values.push_back({0, outcome.unplacedCount()});
      anchors.push_back({0, root->facts().unplaced});
      auto startObjective = take(dse::ObjectiveProgram::get(
                                     view.config().selectedObjectiveCatalogs()))
                                .adoptVectorCodes(file.record.objectiveCodes);
      const auto initial = take(std::move(startObjective));
      for (auto ordinal : view.violationLevels()) {
        values.push_back(take(program.weightedLevelValue(objective, ordinal)));
        anchors.push_back(take(program.weightedLevelValue(initial, ordinal)));
      }
    }
    for (auto ordinal : view.measureLevels())
      values.push_back(take(program.weightedLevelValue(objective, ordinal)));
    llvm::append_range(anchors, file.record.qualityAnchor);
    const auto quality = take(nestedSaturation(values, anchors));
    const auto total = endingReward(quality, feasible, phi, provider.anchors().size(),
                                    firstFeasible.value_or(actions.size()));
    if ((feasible &&
         *step.info.terminal->qualityTarget != quality.binary64()) ||
        std::abs(shaped + step.reward - total) >
            std::nextafter(total, std::numeric_limits<double>::infinity()) -
                total)
      fail("commit, Exchange, and refusal episode did not telescope");
    llvm::outs() << "correction episode reward telescope "
                 << shaped + step.reward << " target " << total << '\n';
  }
}

void checkPartialEnvironmentEnding(
    const pnr::ResolvedPnrConfigView &config,
    const pnr::ResolvedPnrConfigView &counterpart,
    const pnr::CorrectionProblemRef &ref, const ArtifactStore &store,
    pnr::SpatialCorrectionEnding ending) {
  using namespace pnr;
  using namespace pnr::test;
  const auto view =
      take(ResolvedCorrectionEnvironmentView::project(configBytes(config)));
  const auto root = take(CorrectionRootCache::process().prepare(
      view, ref, CorrectionEmpty{0}, store));
  const CorrectionTestRootFile file{
      {19}, root->record(CorrectionFeasibilityLabel::Unknown)};
  const auto corpus = take(
      replayTestCorpus(view, counterpart, CorrectionSplit::Train, file, store));
  auto env = take(CorrectionEnvironment::create(
      view, corpus, CorrectionSplit::Train, {17, 0, 0, 0}, view.identity()));
  const auto reset = take(env->reset(file.input().fileSha256));
  const auto initial = *reset.observation;
  const auto initialClock = *reset.clock;
  const auto result = take(env->step({0, 0}));
  const auto *policy = config.policy().search.correctionPolicy();
  const auto remaining = policy->stepLimitFloor - 1;
  if (initialClock != CorrectionEnvironmentClock{
                          0, static_cast<float>(std::log1p(policy->stepLimitFloor)),
                          static_cast<float>(std::log(2.0)), 0} ||
      *result.clock != CorrectionEnvironmentClock{
                           static_cast<float>(std::log(2.0)),
                           static_cast<float>(std::log1p(remaining)), 0, 0})
    fail("terminal refusal clock differs from the consumed decision");
  if (root->facts().unplaced != 1 || !result.terminated || result.truncated ||
      result.info.ending != ending || result.info.handoff ||
      result.info.resolution != SpatialCorrectionResolution::Refusal ||
      !result.info.terminal || result.info.terminal->qualityTarget ||
      result.info.terminal->objective.codes() !=
          llvm::ArrayRef(file.record.objectiveCodes) ||
      result.info.terminal->violations != root->facts().violations ||
      !sameObservation(initial, *result.observation))
    fail("partial refusal did not terminate with the exact partial state");
  llvm::outs() << "correction partial ending " << static_cast<unsigned>(ending)
               << " reward " << result.reward << '\n';
}

void checkManagerDispatchRelocation(
    const pnr::FrozenSpatialPnrProblemHandle &problem) {
  using namespace pnr;
  using Outcome = SpatialCorrectionProbeOutcome;
  using Resolution = SpatialCorrectionResolution;
  SpatialCorrectionRun run(0);
  if (take(run.start(problem, {})) != SpatialCorrectionStartKind::Ready ||
      run.anchors().size() != 2 || run.domainSize(run.anchors()[0]) != 3)
    fail("manager dispatch fixture did not start with the expected anchors");

  const auto step = [&](SpatialCorrectionAction action) {
    const auto result = take(run.step(action));
    if (result.resolution != Resolution::Move ||
        result.outcome != Outcome::Committed)
      fail("manager dispatch fixture did not commit a move");
    requireSuccess(run.candidate().verify());
  };
  step({0, 0});
  step({1, 1});

  const auto &memory = problem->memory();
  const auto moving = run.anchors()[0].realization;
  const auto stationary = run.anchors()[1].realization;
  const PnrIndex actor =
      problem->realizations().memoryRealizations()[moving].actorOffset;
  const PnrIndex use = memory.actorUseOffsets()[actor];
  const PnrIndex binding = *memory.rootedUses()[use].logicalBinding;
  const auto &before = run.candidate();
  const auto oldBinding = before.logicalMemoryBinding(binding);
  const PnrIndex oldPlacement = before.memoryBinding(moving).placement;
  const PnrIndex newPlacement =
      problem->bindingRelations().memoryChoices(moving)[2].placement;
  const PnrIndex oldDispatch = before.memoryUseDispatch(use);
  const auto &newDomain =
      memory.dispatchDomains()
          [memory.memoryPlacementDomainOffsets()[newPlacement]];
  const PnrIndex newDispatch = newDomain.optionOffset;
  if (newDomain.actor != actor || newDomain.optionCount != 1 ||
      oldDispatch == newDispatch ||
      !std::holds_alternative<FrozenSpatialMemoryBoundaryProxy>(
          memory.bindingTargets()[oldBinding.target].target) ||
      !std::holds_alternative<loom::fabric::ManagerEndpointRef>(
          memory.dispatchOptions()[oldDispatch].target) ||
      !std::holds_alternative<loom::fabric::ManagerEndpointRef>(
          memory.dispatchOptions()[newDispatch].target))
    fail("manager dispatch fixture lacks distinct domains for one proxy");

  const PnrIndex stationaryActor =
      problem->realizations().memoryRealizations()[stationary].actorOffset;
  const PnrIndex stationaryUse = memory.actorUseOffsets()[stationaryActor];
  const PnrIndex stationaryDispatch = before.memoryUseDispatch(stationaryUse);
  const auto checkDispatches = [&](const SpatialCandidateState &candidate,
                                   PnrIndex placement, PnrIndex dispatch) {
    const auto currentBinding = candidate.logicalMemoryBinding(binding);
    if (candidate.memoryBinding(moving).placement != placement ||
        candidate.memoryUseDispatch(use) != dispatch ||
        candidate.memoryUseDispatch(stationaryUse) != stationaryDispatch ||
        currentBinding.target != oldBinding.target ||
        currentBinding.physicalOffsetBytes != oldBinding.physicalOffsetBytes)
      fail("manager dispatch relocation changed the wrong selection");
  };

  SpatialActionExecutorScratch executor;
  auto tentative =
      take(executor.restoreCandidate(take(run.captureCandidate())));
  const auto oldObjective = executor.currentObjective();
  step({0, 2});
  checkDispatches(run.candidate(), newPlacement, newDispatch);

  const SpatialMappingAction move = SpatialRealizationBindingAction{
      SpatialMemoryBindingAction{moving, newPlacement}};
  auto probe = take(executor.probe(*tentative, move));
  checkDispatches(*tentative, newPlacement, newDispatch);
  requireSuccess(probe.discard());
  checkDispatches(*tentative, oldPlacement, oldDispatch);
  requireSuccess(tentative->verify());
  requireSuccess(executor.verifyCandidateProjection());
  if (executor.currentObjective().codes() != oldObjective.codes())
    fail("manager dispatch rollback changed the objective");

  auto restored = take(executor.restoreCandidate(take(run.captureCandidate())));
  checkDispatches(*restored, newPlacement, newDispatch);
  requireSuccess(restored->verify());
  SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*problem));
  auto invalid = take(restored->beginMove(scratch));
  auto error = invalid.setMemoryUseDispatch(use, oldDispatch);
  if (!error)
    fail("candidate accepted an explicit foreign dispatch ordinal");
  const auto diagnostic = llvm::toString(std::move(error));
  if (!llvm::StringRef(diagnostic)
           .contains("new memory dispatch is outside its domain"))
    fail(diagnostic);
  invalid.rollback();
  checkDispatches(*restored, newPlacement, newDispatch);
  requireSuccess(restored->verify());
}

void discardAndCommitExchange(pnr::SpatialCandidateState &candidate,
                              llvm::ArrayRef<pnr::SpatialMappingAction> actions,
                              bool fullyOccupied) {
  using namespace pnr;
  const auto original = take(candidate.snapshot());
  const auto encoded = [](const SpatialCandidateSnapshot &snapshot) {
    std::vector<std::uint8_t> bytes;
    snapshot.encode(bytes);
    return bytes;
  };
  SpatialActionExecutorScratch executor;
  requireSuccess(executor.prepare(candidate));
  auto cold = take(SpatialCandidateState::materialize(original));
  const auto verifyRollback = [&] {
    if (encoded(take(candidate.snapshot())) !=
            encoded(take(cold->snapshot())) ||
        executor.currentObjective().codes() !=
            take(cold->problem().objectiveProgram().evaluate(*cold)).codes())
      fail(
          "rejected memory exchange disagreed with independent reconstruction");
    requireSuccess(candidate.verify());
    requireSuccess(executor.verifyCandidateProjection());
  };
  if (fullyOccupied) {
    auto refused =
        executor.probeAnnealingBindings(candidate, actions.take_front(1));
    if (refused)
      fail("sampled destination admitted a single move without its donor");
    requireSuccess(llvm::handleErrors(
        refused.takeError(), [](const SpatialActionTransitionFailure &failure) {
          if (failure.kind() !=
              SpatialActionTransitionFailureKind::IntrinsicInvalid)
            fail("occupied single move lost its typed rejection");
        }));
    verifyRollback();
  }
  auto discarded = take(executor.probeAnnealingBindings(candidate, actions));
  if (discarded.isSemanticNoop())
    fail("sampled memory exchange did not change the candidate");
  requireSuccess(discarded.discard());
  verifyRollback();
  auto committed = take(executor.probeAnnealingBindings(candidate, actions));
  requireSuccess(committed.commit());
  for (const auto &action : actions) {
    const auto &binding = std::get<SpatialMemoryBindingAction>(
        std::get<SpatialRealizationBindingAction>(action));
    if (candidate.memoryBinding(binding.realization).placement !=
        binding.placement)
      fail("subsequent exchange did not commit all sampled destinations");
  }
  requireSuccess(candidate.verify());
  requireSuccess(executor.verifyCandidateProjection());
}

void checkMemoryNeighborhood(const pnr::FrozenSpatialPnrProblemHandle &problem,
                             bool sharedDonor, bool ring) {
  using namespace pnr;
  auto candidate = take(createCanonicalSpatialCandidate(problem));
  SpatialActionDomainScratch domain;
  requireSuccess(domain.prepare(*problem));
  requireSuccess(domain.rebuild(*candidate));
  if ((!sharedDonor && !domain.view().realizationAnchors.empty()) ||
      detail::spatialEligibleRealizationCount(
          *problem, domain.currentRelationChoices()) != 3)
    fail("memory fixture lost its occupied realization domain");
  const auto placements = problem->realizations().memoryPlacements();
  const auto donor = [&](PnrIndex owner) {
    return placements[candidate->memoryBinding(owner).placement].memory;
  };
  constexpr std::array<PnrIndex, 3> owners{0, 1, 2};
  const auto &algorithm =
      problem->config().policy().search.spatialAnnealingOptions()->algorithm;
  const SpatialAnnealingAlgorithm pairOnly =
      SpatialSwapAnnealing{std::nullopt, false};
  if (!sharedDonor && !ring) {
    auto stream = DeterministicPnrRandomStream::create(
        1925, 0, PnrRandomStreamPurpose::ActionProposal);
    auto reference = stream;
    const auto view = domain.view();
    if (view.transportAnchors.empty())
      fail("occupied fixture has no live transport fallback");
    take(reference.nextBounded(1));
    const auto range = view.transportAnchors[take(
        reference.nextBounded(view.transportAnchors.size()))];
    const auto choice =
        range.choiceOffset + take(reference.nextBounded(range.choiceCount));
    const auto routed = take(detail::proposeSpatialNeighborhood(
        *problem, domain, {0, 1, 0}, &pairOnly, stream, {}));
    if (!routed || routed->actions.size() != 1 ||
        !(spatialActionKey(routed->actions.front()) ==
          spatialActionKey(
              SpatialMappingAction(view.transportChoices[choice]))) ||
        stream.nextU64() != reference.nextU64())
      fail("transport fallback changed its canonical anchor or choice draw");
  }
  std::optional<detail::SpatialAnnealingProposal> accepted;
  unsigned blockedPairs = 0;
  unsigned filteredDraws = 0;
  for (std::uint64_t ordinal = 0; ordinal < 64; ++ordinal) {
    auto stream = DeterministicPnrRandomStream::create(
        1925, ordinal, PnrRandomStreamPurpose::ActionProposal);
    auto reference = stream;
    take(reference.nextBounded(1));
    const auto arity = take(reference.nextBounded(ring ? 3 : 2)) + 1;
    auto proposal = take(detail::proposeSpatialNeighborhood(
        *problem, domain, {1, 0, 0}, ring ? &algorithm : &pairOnly, stream,
        {}));
    if (arity == 1) {
      if (!sharedDonor && (proposal || stream.nextU64() != reference.nextU64()))
        fail("occupied single-move draw escaped its empty choice domain");
      continue;
    }
    const auto first = owners[take(reference.nextBounded(owners.size()))];
    if (ring) {
      if (arity == 2) {
        if (proposal || stream.nextU64() != reference.nextU64())
          fail("pairwise exchange escaped the directed memory ring");
        ++blockedPairs;
      } else if (proposal) {
        if (proposal->actions.size() != owners.size())
          fail("memory ring did not propose a three-way rotation");
        accepted = std::move(proposal);
      }
      continue;
    }

    llvm::SmallVector<PnrIndex, 2> recipients;
    for (PnrIndex owner : owners)
      if (donor(first) != donor(owner))
        recipients.push_back(owner);
    if (recipients.empty())
      fail("memory fixture has no distinct donor");
    const auto second =
        recipients[take(reference.nextBounded(recipients.size()))];
    if (!proposal || proposal->actions.size() != 2 ||
        stream.nextU64() != reference.nextU64())
      fail("exchange did not consume the exact remaining donor domain");
    for (const auto &action : proposal->actions) {
      const auto &binding = std::get<SpatialMemoryBindingAction>(
          std::get<SpatialRealizationBindingAction>(action));
      const auto target = placements[binding.placement].memory;
      if ((binding.realization != first || target != donor(second)) &&
          (binding.realization != second || target != donor(first)))
        fail("exchange did not use the sampled recipient-local choice");
    }
    if (sharedDonor && recipients.size() == 1)
      ++filteredDraws;
    accepted = std::move(proposal);
  }
  if (!accepted || (ring && !blockedPairs) || (sharedDonor && !filteredDraws))
    fail("memory fixture did not exercise its intended exchange domain");
  discardAndCommitExchange(*candidate, accepted->actions, !sharedDonor);
  if (ring)
    llvm::outs() << "three-way-only occupied rotation passed\n";
  else if (sharedDonor)
    llvm::outs() << "shared-donor exchange draw domain passed\n";
  else
    llvm::outs() << "fully occupied exchange passed\n";
}

void checkMemoryNeighborhoods(bool temporal) {
  using namespace pnr;
  TemporaryDirectory directory;
  ArtifactStore store(directory.path());
  auto context = makeContext();
  const auto dataflow = buildMemoryDataflow(context, true);
  take(::dataflow::publishCanonicalDataflow(dataflow, store));
  const auto fabric = buildMemoryFabric(store, temporal, temporal ? 2 : 3,
                                        temporal ? 2 : 1, true);
  auto resolved = defaultResolvedConfig();
  resolved.dse.techMapping.candidatePublicationLimit = 1;
  auto &search = resolved.dse.spatialPnr.search;
  auto &slot = std::get<ResolvedSpatialPnrAnnealingSearch>(
      std::get<ResolvedSpatialPnrSlotSearch>(search.searchMode));
  slot.options = ResolvedSpatialAnnealingOptions{
      SpatialGreedyPlacement{}, SpatialSwapAnnealing{std::nullopt, true},
      SpatialPathFinderRouting{}};
  const auto config = take(projectResolvedSpatialPnrConfigView(resolved));
  std::vector<::dataflow::GraphRef> covers;
  for (const auto &graph : dataflow.view().graphs())
    covers.push_back(graph.ref);
  const auto generated = mapping::generateTechMappings(
      {dataflow.view(), covers, fabric.view(),
       take(mapping::projectResolvedTechMappingConfigView(resolved)), store});
  const auto *techs = std::get_if<mapping::GeneratedTechMappings>(&generated);
  if (!techs || techs->candidates.size() != 1)
    fail("memory exchange fixture did not produce one TechMapping");
  const auto tech =
      take(mapping::importTechMapping(techs->candidates.front(), store));
  const auto empty = take(mapping::finalizeEmptySpatialMappingConstraintSet(
      dataflow.view(), tech.view(), fabric.view(), store));
  const auto freeze = [&](const mapping::SpatialMappingConstraintSetView &set) {
    return take(freezeSpatialPnrProblem(dataflow.view(), tech.view(),
                                        fabric.view(), config, set));
  };
  const auto unrestricted = freeze(empty.view());
  checkMemoryNeighborhood(unrestricted, temporal, false);
  if (temporal)
    return;

  const auto bytes = [](llvm::ArrayRef<std::uint8_t> values) {
    std::string text;
    llvm::raw_string_ostream out(text);
    out << '[';
    llvm::interleaveComma(values, out, [&](std::uint8_t value) {
      out << static_cast<int>(static_cast<std::int8_t>(value));
    });
    out << ']';
    return text;
  };
  std::string text;
  llvm::raw_string_ostream out(text);
  out << "module { mapping.constraints.spatial dataflow("
      << "#mapping.artifact_identity<"
      << bytes(dataflow.view().identity().bytes())
      << ">) tech_mapping(#mapping.artifact_identity<"
      << bytes(tech.view().identity().bytes())
      << ">) fabric(#mapping.artifact_identity<"
      << bytes(fabric.view().identity().bytes()) << ">) { ";
  const auto &realizations = unrestricted->realizations();
  for (PnrIndex owner = 0; owner < 3; ++owner) {
    const auto choices = unrestricted->bindingRelations().memoryChoices(owner);
    if (choices.size() != 3)
      fail("directed memory ring needs three physical destinations");
    const auto occurrence = [&](PnrIndex value) {
      return bytes(fabric::canonicalFabricBytes(
          realizations.memoryPlacements()[choices[value].placement].memory));
    };
    out << "mapping.constraint.domain_restriction projection(memory_placement) "
           "subject(#mapping.memory_realization_ref<"
        << realizations.memoryRealizations()[owner].reference.entity
        << ">) admissible_domain([#mapping.fabric_memory_occurrence_ref<"
        << occurrence(owner) << ">, #mapping.fabric_memory_occurrence_ref<"
        << occurrence((owner + 1) % 3) << ">]) ";
  }
  out << "} }";
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module)
    fail("cannot parse directed memory ring constraints");
  const auto constraints = take(mapping::finalizeSpatialMappingConstraintSet(
      *module->getOps<::mapping::ConstraintsSpatialOp>().begin(),
      dataflow.view(), tech.view(), fabric.view(), store));
  checkMemoryNeighborhood(freeze(constraints.view()), false, true);
}

void checkResidentClaims(bool temporal, bool thirdOwner, bool episode = false,
                         bool managerOnly = false) {
  using namespace loom;
  using namespace loom::pnr;
  TemporaryDirectory directory;
  ArtifactStore store(directory.path());
  auto context = makeContext();
  const auto dataflow = buildMemoryDataflow(context, thirdOwner);
  take(::dataflow::publishCanonicalDataflow(dataflow, store));
  const auto fabric = buildMemoryFabric(
      store, temporal, thirdOwner || episode || managerOnly ? 3 : 2,
      thirdOwner ? 2 : 1, managerOnly);
  auto resolved = episode ? defaultResolvedConfig()
                          : loom::test::buildSpatialPnrTestResolvedConfig();
  resolved.dse.spatialPnr.temporaryViolations.admitted = {
      ResolvedPnrViolationKind::UnroutedObligation,
      ResolvedPnrViolationKind::CapacityOveruse};
  const auto originalSearch = resolved.dse.spatialPnr.search.searchMode;
  auto &search = resolved.dse.spatialPnr.search;
  search.searchMode =
      ResolvedSpatialPnrSlotSearch{ResolvedPnrCorrectionPolicy{16, 0, 16}};
  if (episode)
    search.searchMode =
        ResolvedSpatialPnrSlotSearch{ResolvedPnrCorrectionPolicy{5, 0, 16}};
  search.completionGoal = ResolvedPnrCompletionGoal::ExhaustConfiguredWork;
  search.exactRepair = {ResolvedPnrExactRepairKind::Disabled, 0, 0};
  resolved.dse.techMapping.candidatePublicationLimit = 1;
  const auto techConfig =
      take(loom::mapping::projectResolvedTechMappingConfigView(resolved));
  std::vector<::dataflow::GraphRef> covers;
  for (const auto &graph : dataflow.view().graphs())
    covers.push_back(graph.ref);
  const auto generated = loom::mapping::generateTechMappings(
      {dataflow.view(), covers, fabric.view(), techConfig, store});
  const auto *techs =
      std::get_if<loom::mapping::GeneratedTechMappings>(&generated);
  if (!techs || techs->candidates.empty())
    fail("resident claim fixture did not produce TechMapping");
  const auto tech =
      take(loom::mapping::importTechMapping(techs->candidates.front(), store));
  const auto bytes = [](llvm::ArrayRef<std::uint8_t> data) {
    std::string result = "[";
    for (auto [i, byte] : llvm::enumerate(data)) {
      if (i)
        result += ", ";
      result += std::to_string(static_cast<std::int8_t>(byte));
    }
    return result + "]";
  };
  const auto identity = [&](const ArtifactIdentity &id) {
    return "#mapping.artifact_identity<" + bytes(id.bytes()) + ">";
  };
  const auto freeze = [&](const std::string &clauses) {
    const std::string text =
        "module { mapping.constraints.spatial dataflow(" +
        identity(dataflow.view().identity()) + ") tech_mapping(" +
        identity(tech.view().identity()) + ") fabric(" +
        identity(fabric.view().identity()) + ") { " + clauses + " } }";
    auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
    if (!module)
      fail("cannot parse resident claim constraints");
    const auto constraints =
        take(loom::mapping::finalizeSpatialMappingConstraintSet(
            *module->getOps<::mapping::ConstraintsSpatialOp>().begin(),
            dataflow.view(), tech.view(), fabric.view(), store));
    return take(freezeSpatialPnrProblem(
        dataflow.view(), tech.view(), fabric.view(),
        take(projectResolvedSpatialPnrConfigView(resolved)),
        constraints.view()));
  };

  const auto native = freeze("");
  if (managerOnly) {
    checkManagerDispatchRelocation(native);
    return;
  }
  const auto occurrenceOf = [&](PnrIndex owner, PnrIndex value) {
    const auto choice = native->bindingRelations().memoryChoices(owner)[value];
    return native->realizations().memoryPlacements()[choice.placement].memory;
  };
  if (episode) {
    std::string clauses;
    for (const auto &use : native->memory().rootedUses()) {
      if (native->realizations().memoryActorRealizations()[use.actor] != 0)
        continue;
      const auto &binding =
          native->memory().logicalBindings()[*use.logicalBinding].logicalMemory;
      const auto *root =
          std::get_if<::dataflow::LogicalMemoryRootRef>(&binding);
      const auto reference =
          root ? *root
               : std::get<::dataflow::LogicalMemoryViewRef>(binding).root;
      const auto service = [&](PnrIndex choice) {
        return "#mapping.fabric_memory_service_ref<" +
               bytes(loom::fabric::canonicalFabricBytes(
                   loom::fabric::FabricMemoryServiceRef::local(
                       occurrenceOf(0, choice)))) +
               ">";
      };
      clauses += "mapping.constraint.domain_restriction "
                 "projection(memory_bound_services) "
                 "subject(#mapping.logical_memory_root_ref<" +
                 bytes(take(::dataflow::encodeDataflowReference(
                     dataflow.view().identity(), reference))) +
                 ">) admissible_domain([" + service(0) + ", " + service(1) +
                 "]) ";
    }
    const auto frozen = freeze(clauses);
    const auto timing =
        take(loom::fabric::projectNormalizedFabricPhysicalTimingProfile(
            fabric.view()));
    const auto timingRef =
        take(loom::fabric::publishFabricPhysicalTimingProfile(timing, store));
    search.searchMode = originalSearch;
    const auto counterpart =
        take(projectResolvedSpatialPnrConfigView(resolved));
    checkEnvironmentEpisode(frozen->config(), counterpart,
                            pnr::test::correctionProblemRef(*frozen, timingRef),
                            store);
    const std::string fixedClause =
        "mapping.constraint.domain_restriction projection(memory_placement) "
        "subject(#mapping.memory_realization_ref<" +
        std::to_string(
            native->realizations().memoryRealizations()[0].reference.entity) +
        ">) admissible_domain([#mapping.fabric_memory_occurrence_ref<" +
        bytes(loom::fabric::canonicalFabricBytes(occurrenceOf(0, 0))) + ">])";
    for (const auto floor : {1U, 4U}) {
      search.searchMode = ResolvedSpatialPnrSlotSearch{
          ResolvedPnrCorrectionPolicy{floor, 0, 1}};
      const auto fixed = freeze(fixedClause);
      checkPartialEnvironmentEnding(
          fixed->config(), counterpart,
          pnr::test::correctionProblemRef(*fixed, timingRef), store,
          floor == 1 ? SpatialCorrectionEnding::StepLimitReached
                     : SpatialCorrectionEnding::NoProgressLimitReached);
    }
    return;
  }
  SpatialCorrectionRun run(0);
  SpatialPnrGenerationAccounting work;
  if (take(run.start(native, detail::canonicalSpatialWorkLedger(work))) !=
          SpatialCorrectionStartKind::Ready ||
      run.anchors().size() != (thirdOwner ? 3U : 2U))
    fail("resident claims correction start inventory is wrong");

  const auto apply = [&](SpatialCorrectionRun &run,
                         SpatialCorrectionAction action,
                         SpatialCorrectionResolution resolution,
                         SpatialCorrectionProbeOutcome outcome) {
    const auto step = take(run.step(action));
    llvm::outs() << "anchor=" << action.anchor << " value=" << action.value
                 << " resolution=" << static_cast<int>(step.resolution)
                 << " outcome=" << static_cast<int>(step.outcome)
                 << " unplaced=" << run.candidate().unplacedCount()
                 << " unrouted=" << run.candidate().unroutedObligationCount()
                 << '\n';
    if (step.resolution != resolution || step.outcome != outcome)
      fail("unexpected correction resolution or probe outcome");
    requireSuccess(run.candidate().verify());
    SpatialActionExecutorScratch cold;
    auto restored = take(cold.restoreCandidate(take(run.captureCandidate())));
    requireSuccess(restored->verify());
    requireSuccess(cold.verifyCandidateProjection());
    if (run.objective().codes() != cold.currentObjective().codes())
      fail("resident claim mutation disagreed with cold objective");
  };
  using Resolution = SpatialCorrectionResolution;
  using Outcome = SpatialCorrectionProbeOutcome;
  apply(run, {0, 0}, Resolution::Move, Outcome::Committed);
  if (thirdOwner) {
    apply(run, {1, 0}, Resolution::Move, Outcome::Committed);
    apply(run, {2, 0}, Resolution::Displace, Outcome::Committed);
    if (run.currentValue(run.anchors()[0]) != 0 ||
        run.currentValue(run.anchors()[1]) ||
        run.currentValue(run.anchors()[2]) != 0)
      fail("Temporal Memory did not choose the highest canonical resident "
           "victim");
    llvm::outs() << "Temporal Memory retained low resident and displaced high "
                    "resident\n";
    return;
  }

  apply(run, {1, 1}, Resolution::Move, Outcome::Committed);
  const auto observation = buildCorrectionObservation(run);
  for (const auto &[a, anchor] : llvm::enumerate(run.anchors())) {
    const auto candidates = buildCorrectionCandidateSet(observation, a);
    if (candidates.context.size() != run.domainSize(anchor))
      fail("observed memory domain size differs from frozen choices");
    for (PnrIndex v = 0; v < candidates.context.size(); ++v) {
      const auto node = candidates.occurrence[v];
      if (candidates.context[v] != -1 ||
          candidates.contextState[v] !=
              static_cast<std::int8_t>(CorrectionContextState::Memory) ||
          candidates.supported[v] !=
              run.supports({static_cast<PnrIndex>(a), v}) ||
          observation.nodes.contextOccupied[node] != 1)
        fail("occupied memory value differs from the profile support");
    }
  }
  apply(run, {1, 0}, Resolution::Exchange, Outcome::Committed);
  if (run.currentValue(run.anchors()[0]) != 1 ||
      run.currentValue(run.anchors()[1]) != 0)
    fail("blocker-before-anchor Exchange did not commit both choices");
  llvm::outs() << "blocker-before-anchor Exchange committed atomically\n";

  SpatialCorrectionRun displace(0);
  if (take(displace.start(native, {})) != SpatialCorrectionStartKind::Ready)
    fail("could not restart displacement fixture");
  apply(displace, {0, 0}, Resolution::Move, Outcome::Committed);
  apply(displace, {1, 0}, Resolution::Displace, Outcome::Committed);
  if (displace.currentValue(displace.anchors()[0]) ||
      displace.currentValue(displace.anchors()[1]) != 0)
    fail("displacement did not unbind the occupied claim");

  const auto frozenFixed = freeze(
      "mapping.constraint.domain_restriction projection(memory_placement) "
      "subject(#mapping.memory_realization_ref<" +
      std::to_string(
          native->realizations().memoryRealizations()[0].reference.entity) +
      ">) admissible_domain([#mapping.fabric_memory_occurrence_ref<" +
      bytes(::loom::fabric::canonicalFabricBytes(occurrenceOf(0, 0))) + ">])");
  SpatialPnrGenerationAccounting fixedWork;
  SpatialCorrectionRun fixed(0);
  if (take(fixed.start(frozenFixed,
                       detail::canonicalSpatialWorkLedger(fixedWork))) !=
          SpatialCorrectionStartKind::Ready ||
      fixed.anchors().size() != 1)
    fail("fixed claim fixture did not bind its singleton");
  const auto before = fixedWork;
  const auto beforeObjective = fixed.objective();
  apply(fixed, {0, 0}, Resolution::Refusal, Outcome::NotProbed);
  if (fixed.currentValue({SpatialRealizationKind::Memory, 0}) != 0 ||
      fixed.candidate().unplacedCount() != 1 ||
      fixedWork.plannedCorrectionSteps != 1 || fixedWork.correctionSteps != 1 ||
      fixedWork.endpointExpansionSlots != before.endpointExpansionSlots ||
      fixedWork.negotiationIterationSlots != before.negotiationIterationSlots ||
      fixed.objective().codes() != beforeObjective.codes())
    fail("fixed refusal changed candidate or charged probe work");

  std::string clauses;
  for (const auto &use : native->memory().rootedUses()) {
    const auto owner =
        native->realizations().memoryActorRealizations()[use.actor];
    const auto &binding =
        native->memory().logicalBindings()[*use.logicalBinding].logicalMemory;
    const auto *root = std::get_if<::dataflow::LogicalMemoryRootRef>(&binding);
    const auto reference =
        root ? *root : std::get<::dataflow::LogicalMemoryViewRef>(binding).root;
    const auto subject = "#mapping.logical_memory_root_ref<" +
                         bytes(take(::dataflow::encodeDataflowReference(
                             dataflow.view().identity(), reference))) +
                         ">";
    const auto service = ::loom::fabric::FabricMemoryServiceRef::local(
        occurrenceOf(owner, owner));
    const auto value = "#mapping.fabric_memory_service_ref<" +
                       bytes(::loom::fabric::canonicalFabricBytes(service)) +
                       ">";
    clauses += "mapping.constraint.domain_restriction "
               "projection(memory_bound_services) "
               "subject(" +
               subject + ") admissible_domain([" + value + "]) ";
  }
  const auto constrained = freeze(clauses);
  SpatialCorrectionRun refused(0);
  if (take(refused.start(constrained, {})) !=
          SpatialCorrectionStartKind::Ready ||
      refused.anchors().size() != 2)
    fail("constrained problem no longer has two anchors");
  apply(refused, {0, 0}, Resolution::Move, Outcome::Committed);
  apply(refused, {1, 1}, Resolution::Move, Outcome::Committed);
  const auto restoredCapture = take(refused.captureCandidate());
  apply(refused, {1, 0}, Resolution::Exchange, Outcome::IntrinsicInvalid);
  SpatialActionExecutorScratch priorExecutor;
  const auto prior = take(priorExecutor.restoreCandidate(restoredCapture));
  if (refused.objective().codes() != priorExecutor.currentObjective().codes() ||
      refused.candidate().portAttachmentSelections() !=
          prior->portAttachmentSelections() ||
      refused.candidate().graphBoundaryAttachmentSelections() !=
          prior->graphBoundaryAttachmentSelections())
    fail("failed Exchange changed objective or attachments");
  for (PnrIndex owner = 0; owner < refused.anchors().size(); ++owner)
    if (refused.candidate().memoryBinding(owner).placement !=
        prior->memoryBinding(owner).placement)
      fail("failed Exchange changed first or second binding");
  for (PnrIndex net = 0; net < native->transfers().logicalNets().size(); ++net)
    if (refused.candidate().routeTree(net).nodeStorage() !=
            prior->routeTree(net).nodeStorage() ||
        refused.candidate().tagValues(net) != prior->tagValues(net))
      fail("failed Exchange changed routes or tag selections");
  for (PnrIndex binding = 0;
       binding < native->memory().logicalBindings().size(); ++binding) {
    const auto actual = refused.candidate().logicalMemoryBinding(binding);
    const auto expected = prior->logicalMemoryBinding(binding);
    if (actual.target != expected.target ||
        actual.physicalOffsetBytes != expected.physicalOffsetBytes)
      fail("failed Exchange changed allocations");
  }
  llvm::outs()
      << "fixed-root refusal and exact failed Exchange rollback passed\n";
}

} // namespace

void checkSpatialCorrectionMemoryClaims() {
  checkMemoryNeighborhoods(false);
  checkMemoryNeighborhoods(true);
  checkResidentClaims(false, false);
  checkResidentClaims(true, true);
  checkResidentClaims(false, false, true);
  checkResidentClaims(false, false, false, true);
}

} // namespace loom::test
