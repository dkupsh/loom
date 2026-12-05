#include "SystemCandidateFixture.h"
#include "CorrectionEnvironmentTestSupport.h"
#include "CorrectionObservationTestSupport.h"

#include "ADG/Builtin.h"
#include "ADG/FuLibrary.h"
#include "Common/BlobStore.h"
#include "Config/ResolvedConfig.h"
#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Fabric/Artifact/FabricSystemRootView.h"
#include "Fabric/IR/OperationResourceContract.h"
#include "Mapping/Artifact/MappingConstraintSet.h"
#include "Mapping/Artifact/SystemMappingConstraintSet.h"
#include "Mapping/IR/MappingDialect.h"
#include "Mapping/IR/MappingOps.h"
#include "Mapping/Tech/TechMappingConfig.h"
#include "Mapping/Tech/TechMappingGenerator.h"
#include "PnR/Generator/SpatialPnrAccounting.h"
#include "PnR/Generator/SpatialPnrRestart.h"
#include "PnR/MappingObjective.h"
#include "PnR/SpatialBindingRelationModel.h"
#include "PnR/SpatialCandidateInitializer.h"
#include "PnR/SpatialCorrection.h"
#include "PnR/SpatialCorrectionStart.h"
#include "PnR/SpatialMappingMaterializer.h"
#include "PnR/SpatialMappingWarmSeed.h"
#include "PnR/SpatialOperandArrival.h"
#include "PnR/SpatialOperandPairingPressure.h"
#include "PnR/SpatialPnrStages.h"
#include "PnR/SpatialRecurrenceTimingInternal.h"
#include "PnR/System/SystemPnrGenerator.h"

#include "mlir/IR/Builders.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"

#include <array>

namespace {

using namespace loom;
using namespace loom::pnr;
using namespace loom::pnr::detail;
using loom::pnr::test::fixture::fail;
using loom::pnr::test::fixture::require;
using loom::pnr::test::fixture::take;

void requireSuccess(llvm::Error error) {
  if (error)
    fail(llvm::toString(std::move(error)));
}

void internalSccEdgesAndGraphOutputsAreExcluded() {
  const auto identity =
      take(ArtifactIdentity::fromBytes(ArtifactIdentity::Storage{}));
  const ::dataflow::GraphRef graph{identity, ::dataflow::GraphId(0)};
  const ::dataflow::ActorRef left{identity, ::dataflow::ActorId(1)};
  const ::dataflow::ActorRef right{identity, ::dataflow::ActorId(2)};
  const std::array<FrozenRecurrenceActor, 2> actors{{
      {left, graph, FrozenRecurrenceActorOwnerKind::Compute, 0, 0},
      {right, graph, FrozenRecurrenceActorOwnerKind::Compute, 1, 1},
  }};
  const std::array<FrozenSpatialLogicalNet, 3> nets{{
      {::dataflow::ActorTokenResultRef{left, 0}, 1, 0, 2},
      {::dataflow::ActorTokenResultRef{right, 0}, 1, 2, 1},
      {::dataflow::GraphIngressTokenRef{::dataflow::GraphStartTokenRef{graph}},
       1, 3, 1},
  }};
  const std::array<::dataflow::CanonicalGraphConsumerEndpointRef, 4> sinks{
      ::dataflow::ActorTokenOperandRef{right, 0},
      ::dataflow::GraphEgressTokenRef{
          ::dataflow::GraphCompletionFrontierTokenRef{graph, 0}},
      ::dataflow::ActorTokenOperandRef{left, 0},
      ::dataflow::ActorTokenOperandRef{right, 1},
  };
  const auto cyclic = take(freezeOperandArrivalGraph(actors, {}, nets, sinks));
  require(cyclic.edges.size() == 1 && cyclic.edges.front().net == 2 &&
              cyclic.edges.front().producerActor ==
                  OperandArrivalEdge::boundaryInput,
          "SCC-internal or graph-output edge entered operand arrival");

  FrozenRecurrenceEdge initialized{
      {right, 0}, {left, 0}, graph,
      1,          0,         FrozenRecurrenceEdgeDisposition::Residual,
      1,          0,         true};
  const auto cut =
      take(freezeOperandArrivalGraph(actors, {initialized}, nets, sinks));
  require(cut.edges.size() == 2 && llvm::none_of(cut.edges,
                                                 [](const auto &edge) {
                                                   return edge.net == 1 ||
                                                          (edge.net == 0 &&
                                                           edge.sink == 1);
                                                 }),
          "initialized feedback was retained as an arrival edge");
}

::dataflow::CanonicalDataflowArtifact buildJoin(mlir::MLIRContext &context) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @join(%start: none, %value: i32) -> i32
      attributes {input_segments = array<i32: 1, 0, 0>,
                  result_segments = array<i32: 1, 0, 0>} {
    %joined:2 = dataflow.sync %start, %value : (none, i32) -> (none, i32)
    dataflow.graph.return values(%joined#1 : i32) streams() memories()
        complete(%joined#0 : none)
  }
  dataflow.thread private @worker domain(#dataflow.thread_domain<dense>)(
      %value: i32) ctrl (%ctrl: none) iv (%iv: index) {
    %result, %done = dataflow.graph.launch @join deps(%ctrl)
        values(%value) stream_inputs() memories() stream_outputs()
        : (none, i32) -> (i32, none)
    %result2, %done2 = dataflow.graph.launch @join deps(%done)
        values(%result) stream_inputs() memories() stream_outputs()
        : (none, i32) -> (i32, none)
    dataflow.thread.yield %done2 : none
  }
  llvm.func internal @host() {
    %value = arith.constant 7 : i32
    %extent = arith.constant 8 : index
    %worker = dataflow.thread.launch @worker(%value) grid(%extent)
        : (i32) -> !dataflow.thread_token
    llvm.return
  }
}
)mlir",
                                                        &context);
  require(static_cast<bool>(module), "cannot parse operand-arrival Dataflow");
  return take(::dataflow::finalizeCanonicalDataflow(*module));
}

loom::fabric::FinalizedFabricRoot buildJoinFabric(ArtifactStore &store,
                                                  std::uint32_t earlyDepth) {
  const auto bits = take(adg::PortType::bits(128));
  const auto narrow = take(adg::PortType::bits(32));
  const auto memory = take(adg::PortType::memory(
      {adg::PortType::kDynamicExtent}, take(adg::PortType::bits(8))));
  adg::DesignBuilder design(store);
  auto core = take(design.createSpatialCore("operand-arrival",
                                            {bits, bits, bits, bits, memory},
                                            {bits, bits, bits, bits}));
  auto late = take(core.input(0));
  for (unsigned stage = 0; stage != 3; ++stage)
    late = take(core.addFifo(late, {bits, 1, false, std::nullopt})).value();
  auto early = take(core.input(1));
  if (earlyDepth != 0)
    early = take(core.addFifo(early, {bits, earlyDepth, false, std::nullopt}))
                .value();
  auto pe = take(core.addPe({late, early},
                            adg::PeSpec::spatial({bits, bits}, {bits, bits})));
  auto fu = take(pe.addFu({take(pe.input(0)), take(pe.input(1))},
                          adg::FuSpec{{narrow, narrow}, {bits, bits}}));
  auto sync = take(fu.addOperation(
      {take(fu.input(0)), take(fu.input(1))},
      adg::OperationCapabilitySpec{
          ::fabric::ImplementationFamilyId::TokenSync,
          ::fabric::RoutedTokenParams{128, 2},
          {::dataflow::OperationSchemaId::DataflowSync},
          {narrow, narrow},
          ::fabric::oneCycleElasticOperationResourceContract()}));
  requireSuccess(fu.addCapabilityTemplate({{sync}, {}}));
  requireSuccess(fu.close({take(sync.output(0)), take(sync.output(1))}));
  requireSuccess(pe.close());
  const auto output =
      take(core.addFifo(take(pe.output(0)), {bits, 1, false, std::nullopt}))
          .value();
  requireSuccess(core.close(
      {output, take(pe.output(1)), take(core.input(2)), take(core.input(3))}));
  return take(std::move(design).finalize()).roots().front();
}

::dataflow::CanonicalDataflowArtifact
buildLengtheningJoin(mlir::MLIRContext &context) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @join(%start: none, %a: i32, %b: i32)
      -> (i32, i32, i32)
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 3, 0, 0>} {
    %joined:3 = dataflow.sync %start, %a, %b : (none, i32, i32) -> (none, i32, i32)
    dataflow.graph.return values(%joined#1, %joined#2, %a : i32, i32, i32)
        streams() memories() complete(%joined#0 : none)
  }
}
)mlir",
                                                        &context);
  require(static_cast<bool>(module), "cannot parse route lengthening Dataflow");
  return take(::dataflow::finalizeCanonicalDataflow(*module));
}

enum class LengtheningFabric {
  SinglePlacement,
  TaggedDetour,
  TwoPlacements,
  IncumbentSequence,
  SharedMulticastPrefix
};

loom::fabric::FinalizedFabricRoot buildLengtheningFabric(
    ArtifactStore &store,
    LengtheningFabric kind = LengtheningFabric::SinglePlacement) {
  const auto bits = take(adg::PortType::bits(128));
  const auto narrow = take(adg::PortType::bits(32));
  adg::DesignBuilder design(store);
  auto core = take(design.createSpatialCore(
      "lengthening-diamond", {bits, bits, bits}, {bits, bits, bits, bits}));
  const auto buffered = [&](adg::SpatialValue value, unsigned depth) {
    return take(core.addFifo(value, {bits, depth, false, std::nullopt}))
        .value();
  };
  const auto addSwitch = [&](std::vector<adg::SpatialValue> values,
                             unsigned outputs,
                             std::vector<std::vector<std::uint32_t>> inputs) {
    return take(core.addSwitch(
        values, adg::SwitchSpec::spatial(
                    std::vector<adg::PortType>(values.size(), bits),
                    std::vector<adg::PortType>(outputs, bits), inputs)));
  };
  auto late = take(core.input(0));
  for (unsigned stage = 0; stage != 6; ++stage)
    late = buffered(late, 1);
  auto multicast = take(core.input(1));
  if (kind == LengtheningFabric::SharedMulticastPrefix)
    multicast = addSwitch({multicast}, 1, {{0}})[0];
  const auto splitA = addSwitch({multicast}, 3, {{0}, {0}, {0}});
  const auto splitB = addSwitch({take(core.input(2))}, 2, {{0}, {0}});
  const bool incumbentSequence = kind == LengtheningFabric::IncumbentSequence;
  const unsigned placements = incumbentSequence                          ? 3
                              : kind == LengtheningFabric::TwoPlacements ? 2
                                                                         : 1;
  const std::vector<std::vector<std::uint32_t>> alternatives(placements,
                                                             {0, 1});
  const auto firstShort = buffered(splitA[0], 1);
  auto firstDetour = buffered(buffered(splitA[1], 1), 1);
  if (kind == LengtheningFabric::TaggedDetour) {
    const auto tagged = take(adg::PortType::taggedBits(128, 4));
    const auto packed = take(core.addBoundary(
        {firstDetour}, adg::BoundarySpec::s2tWithConfiguredTag(bits, tagged)));
    firstDetour = take(core.addBoundary(
        {packed[0]}, adg::BoundarySpec::t2s(tagged, {bits})))[0];
  }
  const auto first =
      addSwitch({firstShort, firstDetour}, alternatives.size(), alternatives);
  auto longDetour = splitB[1];
  for (unsigned stage = 0; stage != 12; ++stage)
    longDetour = addSwitch({longDetour}, 1, {{0}})[0];
  const auto second =
      addSwitch({buffered(splitB[0], 1), buffered(longDetour, 6)},
                alternatives.size(), alternatives);
  const auto addSync = [&](llvm::ArrayRef<adg::SpatialValue> inputs) {
    auto pe = take(
        core.addPe(inputs,
                   adg::PeSpec::spatial({bits, bits, bits}, {bits, bits, bits})));
    auto fu =
        take(pe.addFu({take(pe.input(0)), take(pe.input(1)), take(pe.input(2))},
                      adg::FuSpec{{narrow, narrow, narrow}, {bits, bits, bits}}));
    auto sync = take(fu.addOperation(
        {take(fu.input(0)), take(fu.input(1)), take(fu.input(2))},
        adg::OperationCapabilitySpec{
            ::fabric::ImplementationFamilyId::TokenSync,
            ::fabric::RoutedTokenParams{128, 3},
            {::dataflow::OperationSchemaId::DataflowSync},
            {narrow, narrow, narrow},
            ::fabric::oneCycleElasticOperationResourceContract()}));
    requireSuccess(fu.addCapabilityTemplate({{sync}, {}}));
    requireSuccess(fu.close(
        {take(sync.output(0)), take(sync.output(1)), take(sync.output(2))}));
    requireSuccess(pe.close());
    return std::array{take(pe.output(0)), take(pe.output(1)), take(pe.output(2))};
  };
  std::array<adg::SpatialValue, 3> output;
  if (incumbentSequence) {
    // The three placements allow a routed refusal, a feasible commit, and a
    // feasible commit with less operand-arrival mismatch.
    const auto branch = addSwitch({late}, 3, {{0}, {0}, {0}});
    auto delayed = first[0];
    for (unsigned i = 0; i != 4; ++i)
      delayed = buffered(delayed, 1);
    const auto a = addSync({branch[0], delayed, second[0]});
    const auto b = addSync({branch[1], first[1], second[1]});
    const auto c = addSync({branch[2], first[2], second[2]});
    for (unsigned i = 0; i != output.size(); ++i)
      output[i] = addSwitch({a[i], b[i], c[i]}, 2, {{0, 1}, {2}})[0];
  } else if (placements == 1) {
    output = addSync({late, first[0], second[0]});
  } else {
    const auto branch0 = addSwitch({late}, 2, {{0}, {0}});
    const auto a = addSync({branch0[0], first[0], second[0]});
    const auto b = addSync({branch0[1], first[1], second[1]});
    for (unsigned i = 0; i != output.size(); ++i)
      output[i] = addSwitch({a[i], b[i]}, 1, {{0, 1}})[0];
  }
  requireSuccess(core.close({buffered(output[0], 1), output[1], output[2],
                             splitA[2]}));
  return take(std::move(design).finalize()).roots().front();
}

std::vector<PnrIndex> sinkPath(const SpatialCandidateSnapshot &snapshot,
                               PnrIndex net, PnrIndex sink) {
  std::optional<std::vector<PnrIndex>> found;
  snapshot.visitSinkPaths([&](const auto &record, auto path) {
    if (record.logicalNet == net && record.sink == sink)
      found.emplace(path.begin(), path.end());
  });
  require(found.has_value(), "missing RouteTree sink");
  return std::move(*found);
}

void checkTaggedLengtheningDetour(
    mlir::MLIRContext &context, ArtifactStore &store,
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const ResolvedConfig &resolved, const ResolvedPnrConfigView &config) {
  using loom::pnr::test::fixture::bytesAttr;
  using loom::pnr::test::fixture::constraintDataflowAttr;
  const auto module =
      buildLengtheningFabric(store, LengtheningFabric::TaggedDetour);
  const auto spatial = take(loom::mapping::importSpatialMapping(
      loom::pnr::test::fixture::generateSpatialMapping(dataflow, module,
                                                       resolved, store),
      store));
  const auto tech = take(loom::mapping::importTechMapping(
      {loom::mapping::mappingArtifactSchema.identity.str(),
       loom::mapping::mappingArtifactSchema.version,
       spatial.view().techMappingIdentity()},
      store));
  const auto nets = tech.view().residualLogicalNets();
  const auto ingressNet = [&](auto matches) {
    const auto net = llvm::find_if(nets, [&](const auto &net) {
      const auto *ingress =
          std::get_if<::dataflow::GraphIngressTokenRef>(&net.producer);
      return ingress && matches(*ingress);
    });
    require(net != nets.end(), "tagged lengthening fixture lost an ingress");
    return static_cast<PnrIndex>(net - nets.begin());
  };
  const auto first = ingressNet([](const auto &ingress) {
    const auto *port =
        std::get_if<::dataflow::GraphValueInputTokenRef>(&ingress);
    return port && port->ordinal == 0;
  });
  const auto late = ingressNet([](const auto &ingress) {
    return std::holds_alternative<::dataflow::GraphStartTokenRef>(ingress);
  });
  const auto unconstrained =
      take(loom::mapping::finalizeEmptySpatialMappingConstraintSet(
          dataflow, tech.view(), module.view(), store));
  const auto unconstrainedProblem = take(freezeSpatialPnrProblem(
      dataflow, tech.view(), module.view(), config, unconstrained.view()));
  const auto lengthened = take(take(projectFinalizedSpatialMappingWarmSeed(
                                        spatial, unconstrainedProblem))
                                   .materializeCandidate());
  require(!lengthened->tagValues(first).empty(),
          "unconstrained first operand did not take the tagged detour");

  context.loadDialect<::mapping::MappingDialect>();
  mlir::OpBuilder builder(&context);
  const auto loc = builder.getUnknownLoc();
  const auto identity = [&](const ArtifactIdentity &value) {
    return ::mapping::ArtifactIdentityAttr::get(
        &context, bytesAttr(&context, value.bytes()));
  };
  mlir::OwningOpRef<mlir::ModuleOp> assembly = mlir::ModuleOp::create(loc);
  builder.setInsertionPointToStart(assembly->getBody());
  auto root = ::mapping::ConstraintsSpatialOp::create(
      builder, loc, identity(dataflow.identity()),
      identity(tech.view().identity()), identity(module.view().identity()));
  builder.setInsertionPointToStart(&root.getBody().emplaceBlock());
  const auto producer = [&](PnrIndex net) {
    return constraintDataflowAttr<::mapping::GraphProducerEndpointRefAttr>(
        &context, dataflow.identity(), nets[net].producer);
  };
  ::mapping::ConstraintEqualOp::create(
      builder, loc,
      ::mapping::SpatialConstraintProjectionKeyAttr::get(
          &context,
          static_cast<std::uint32_t>(
              ::mapping::SpatialConstraintProjection::NetAssignedTagValues)),
      builder.getArrayAttr({producer(first), producer(late)}));
  const auto constrained =
      take(loom::mapping::finalizeSpatialMappingConstraintSet(
          root, dataflow, tech.view(), module.view(), store));
  const auto problem = take(freezeSpatialPnrProblem(
      dataflow, tech.view(), module.view(), config, constrained.view()));
  SpatialPathFinderSeedWorkSummary work;
  auto seed = take(createCanonicalPathFinderSpatialSeed(problem, work));
  auto &candidate = *seed.candidate;
  const auto mismatch = [&] {
    return take(spatialMappingMeasureValue(
        candidate, MappingMeasureKind::OperandArrivalMismatchCycles));
  };
  const auto initialMismatch = mismatch();
  const auto before = take(candidate.snapshot());
  require(candidate.tagValues(first).empty(),
          "seed already selected the tagged detour");
  SpatialRestartTailScratch tail;
  SpatialPnrGenerationAccounting accounting;
  const auto result =
      tail.run(candidate, 0, SpatialSlotHandoff::Ordinary, accounting);
  require(result.kind == SpatialRestartTailResult::Kind::Candidate,
          "tag relation violation on an optional detour failed the slot: " +
              result.diagnostic);
  const auto after = take(candidate.snapshot());
  for (PnrIndex sink = 0; sink < nets[first].sinks.size(); ++sink)
    require(sinkPath(after, first, sink) == sinkPath(before, first, sink),
            "declining a tagged detour changed the original tree");
  require(candidate.tagValues(first).empty() && mismatch() < initialMismatch &&
              take(spatialMappingViolationsAreZero(candidate)),
          "lengthening did not retain the constrained route and improve the "
          "other operand");
  requireSuccess(candidate.verify());
}

void checkRouteLengthening(mlir::MLIRContext &context, ArtifactStore &store,
                           const ResolvedConfig &base) {
  const auto artifact = buildLengtheningJoin(context);
  (void)take(::dataflow::publishCanonicalDataflow(artifact, store));
  const auto &dataflow = artifact.view();
  auto resolved = base;
  resolved.dse.spatialPnr.search.completionGoal =
      ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  auto &catalogs = resolved.dse.objectiveCatalogs;
  auto &selection = resolved.dse.spatialPnr.objectiveSelection;
  const auto energy = catalogs.weightedLevels[selection.selectedSearchEnergy];
  const auto mismatchDimension =
      resolvedPnrViolationKindCount +
      static_cast<std::uint32_t>(
          MappingMeasureKind::OperandArrivalMismatchCycles);
  catalogs.weightedLevels = {{{{mismatchDimension, 1}}}, energy};
  catalogs.totalOrderings = {{{0}}};
  selection = {0, 1};
  const auto config = take(projectResolvedSpatialPnrConfigView(resolved));
  const auto module = buildLengtheningFabric(store, LengtheningFabric::SharedMulticastPrefix);
  const auto spatialReference =
      loom::pnr::test::fixture::generateSpatialMapping(dataflow, module,
                                                       resolved, store);
  const auto spatial =
      take(loom::mapping::importSpatialMapping(spatialReference, store));
  const auto tech = take(loom::mapping::importTechMapping(
      {loom::mapping::mappingArtifactSchema.identity.str(),
       loom::mapping::mappingArtifactSchema.version,
       spatial.view().techMappingIdentity()},
      store));
  const auto constraints =
      take(loom::mapping::finalizeEmptySpatialMappingConstraintSet(
          dataflow, tech.view(), module.view(), store));
  const auto problem = take(freezeSpatialPnrProblem(
      dataflow, tech.view(), module.view(), config, constraints.view()));
  SpatialPathFinderSeedWorkSummary work;
  auto seed = take(createCanonicalPathFinderSpatialSeed(problem, work));
  const auto mismatch = [](const SpatialCandidateState &state) {
    return take(spatialMappingMeasureValue(
        state, MappingMeasureKind::OperandArrivalMismatchCycles));
  };
  OperandArrivalScratch arrival;
  std::vector<std::pair<PnrIndex, PnrIndex>> positive;
  const auto initialMismatch = take(projectSpatialOperandArrivalMismatch(
      *seed.candidate, arrival,
      [&](const OperandArrivalEdge &edge, std::uint64_t) {
        positive.emplace_back(edge.net, edge.sink);
      }));
  llvm::sort(positive);
  require(
      positive.size() == 2,
      "lengthening fixture did not start with two early external operands: " +
          llvm::Twine(initialMismatch));
  const auto before = take(seed.candidate->snapshot());
  std::vector<std::uint8_t> captured;
  before.encode(captured);
  llvm::ArrayRef<std::uint8_t> captureBytes = captured;
  const auto flattened =
      take(SpatialCandidateSnapshot::decode(problem, captureBytes));
  auto replayed = take(SpatialCandidateState::materialize(flattened));
  auto compactReplayed = take(SpatialCandidateState::materialize(before));
  std::vector<std::uint8_t> replayedBytes;
  take(replayed->snapshot()).encode(replayedBytes);
  require(before.arcPaths.size() < flattened.arcPaths.size(),
          "multicast snapshot duplicated a shared prefix");
  require(captureBytes.empty() && captured == replayedBytes &&
              take(compactReplayed->snapshot()).arcPaths == before.arcPaths,
          "multicast snapshot replay changed");
  auto rankBefore = take(problem->objectiveProgram().evaluate(*seed.candidate));

  SpatialRestartTailScratch tail;
  SpatialPnrGenerationAccounting accounting;
  const auto result =
      tail.run(*seed.candidate, 0, SpatialSlotHandoff::Ordinary, accounting);
  require(result.kind == SpatialRestartTailResult::Kind::Candidate,
          "lengthening tail failed: " + result.diagnostic);
  const auto after = take(seed.candidate->snapshot());
  auto rankAfter = take(problem->objectiveProgram().evaluate(*seed.candidate));
  llvm::outs() << "route-lengthening before=" << initialMismatch
               << " after=" << mismatch(*seed.candidate)
               << " expansions=" << accounting.endpointExpansionSlots
               << " first_net=" << positive[0].first
               << " second_net=" << positive[1].first << '\n';
  require(accounting.finalClosureAttempts == 1 &&
              accounting.negotiationIterationSlots == 0 &&
              accounting.endpointExpansionSlots != 0 &&
              mismatch(*seed.candidate) < initialMismatch &&
              take(problem->objectiveProgram().compareSelectedRank(
                  rankAfter, {}, rankBefore, {})) < 0 &&
              take(spatialMappingViolationsAreZero(*seed.candidate)),
          "route lengthening did not strictly improve the closed candidate");
  const auto published =
      take(take(projectFinalizedSpatialMappingWarmSeed(spatial, problem))
               .materializeCandidate());
  require(take(published->snapshot()).arcPaths == after.arcPaths,
          "ordinary generation did not publish the lengthened routes");

  const PnrIndex sharedNet = positive[0].first;
  const PnrIndex sharedSink = positive[0].second == 0 ? 1 : 0;
  require(sinkPath(before, sharedNet, sharedSink) ==
              sinkPath(after, sharedNet, sharedSink),
          "lengthening changed the existing path of another sink");
  for (const auto &key : positive)
    require(sinkPath(before, key.first, key.second) !=
                sinkPath(after, key.first, key.second),
            "a positive operand did not take its physical alternative");

  auto boundedResolved = resolved;
  boundedResolved.dse.spatialPnr.search.routing.endpointExpansionLimit = 18;
  const auto boundedConfig =
      take(projectResolvedSpatialPnrConfigView(boundedResolved));
  const auto boundedProblem = take(freezeSpatialPnrProblem(
      dataflow, tech.view(), module.view(), boundedConfig, constraints.view()));
  auto boundedSeed =
      take(createCanonicalPathFinderSpatialSeed(boundedProblem, work));
  require(take(boundedSeed.candidate->snapshot()).arcPaths ==
              before.arcPaths,
          "endpoint-limit fixture did not start from the same routes");
  SpatialPnrGenerationAccounting boundedWork;
  const auto boundedResult = tail.run(
      *boundedSeed.candidate, 0, SpatialSlotHandoff::Ordinary, boundedWork);
  require(boundedResult.kind == SpatialRestartTailResult::Kind::Candidate,
          "endpoint work limit failed the slot: " + boundedResult.diagnostic);
  const auto bounded = take(boundedSeed.candidate->snapshot());
  require(sinkPath(bounded, positive[0].first, positive[0].second) ==
                  sinkPath(after, positive[0].first, positive[0].second) &&
              sinkPath(bounded, positive[1].first, positive[1].second) ==
                  sinkPath(before, positive[1].first, positive[1].second) &&
              sinkPath(bounded, sharedNet, sharedSink) ==
                  sinkPath(before, sharedNet, sharedSink) &&
              boundedWork.endpointExpansionSlots == 27 &&
              take(spatialMappingViolationsAreZero(*boundedSeed.candidate)),
          "endpoint limit did not retain the prior commit and roll back its "
          "own branch");
  llvm::outs() << "route-lengthening endpoint_limit_retained_first "
               << boundedWork.endpointExpansionSlots << " expansions\n";

  const auto oldPath = sinkPath(before, sharedNet, positive[0].second);
  const auto longerPath = sinkPath(after, sharedNet, positive[0].second);
  const auto replacementArc = llvm::find_if(longerPath, [&](PnrIndex arc) {
    return !llvm::is_contained(oldPath, arc);
  });
  require(replacementArc != longerPath.end(),
          "new route has no distinct traversal to forbid");
  const auto &routing = problem->routing();
  const auto &traversal =
      routing.traversals()[routing.routingArcs()[*replacementArc].traversal];
  const auto &net = problem->transfers().logicalNets()[sharedNet];
  const auto consumer =
      tech.view().residualLogicalNets()[sharedNet].sinks[positive[0].second];
  const loom::mapping::SpatialNoGoodLiteral literal =
      loom::mapping::SpatialNetUsesTraversalLiteral{net.producer, consumer,
                                                    traversal.reference};
  const auto constrained =
      take(loom::mapping::finalizeSpatialRuntimeCounterexampleConstraintSet(
          constraints.reference(), {literal}, store));
  auto coldRefusal = loom::mapping::admitSpatialMappingConstraints(
      dataflow, tech.view(), module.view(), constrained.view(), spatial.view());
  require(static_cast<bool>(coldRefusal),
          "independent K admission accepted the forbidden alternative");
  llvm::consumeError(std::move(coldRefusal));

  const auto constrainedProblem = take(freezeSpatialPnrProblem(
      dataflow, tech.view(), module.view(), config, constrained.view()));
  auto constrainedSeed =
      take(createCanonicalPathFinderSpatialSeed(constrainedProblem, work));
  require(take(constrainedSeed.candidate->snapshot()).arcPaths ==
              before.arcPaths,
          "the no-good changed the feasible start");
  SpatialPnrGenerationAccounting constrainedWork;
  const auto constrainedResult =
      tail.run(*constrainedSeed.candidate, 0, SpatialSlotHandoff::Ordinary,
               constrainedWork);
  require(constrainedResult.kind == SpatialRestartTailResult::Kind::Candidate,
          "a declined K alternative failed its slot");
  const auto kept = take(constrainedSeed.candidate->snapshot());
  require(sinkPath(kept, sharedNet, positive[0].second) == oldPath &&
              sinkPath(kept, sharedNet, sharedSink) ==
                  sinkPath(before, sharedNet, sharedSink) &&
              sinkPath(kept, positive[1].first, positive[1].second) ==
                  sinkPath(after, positive[1].first, positive[1].second) &&
              constrainedWork.endpointExpansionSlots == 40 &&
              take(spatialMappingViolationsAreZero(*constrainedSeed.candidate)),
          "the mismatch-only ordering admitted a violated no-good or failed "
          "to preserve the remaining lengthening work");
  llvm::outs()
      << "route-lengthening retained exact K under mismatch-only rank\n";
  checkTaggedLengtheningDetour(context, store, dataflow, resolved, config);
}

void checkRepeatedSystemSelection(
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const loom::fabric::FinalizedFabricRoot &module,
    const ArtifactRootReference &spatialReference,
    const ResolvedConfig &resolved, ArtifactStore &store,
    std::uint64_t expected) {
  adg::DesignBuilder design(store);
  auto builder = take(adg::expandBuiltinSystem(
      design, adg::BuiltinTargetPreset::Small, module));
  requireSuccess(builder.close());
  const auto systemDesign = take(std::move(design).finalize());
  auto system = take(
      loom::fabric::requireSystemRoot(systemDesign.roots().front().view()));
  std::vector<::dataflow::RootThreadLaunchRef> roots;
  for (const auto &root : dataflow.rootThreadLaunches())
    roots.push_back(root.ref);
  const auto constraints =
      take(loom::mapping::finalizeEmptySystemMappingConstraintSet(
          dataflow, system, roots, store));
  const auto partition = take(projectWholeDomainPresburgerPartitionPlan(
      dataflow, constraints.view().rootThreadLaunches()));
  const auto config = take(projectResolvedSystemPnrConfigView(resolved));
  const auto domain = take(projectSystemPnrSearchDomain(
      dataflow, system, config, constraints, partition,
      SystemHierarchicalGraphSearchInput{{spatialReference}}, store));
  const auto profiles =
      take(loom::fabric::projectNormalizedSystemPhysicalTimingProfiles(system));
  const auto problem = take(freezeSystemPnrProblem(
      dataflow, system, profiles, domain, config, constraints, store));
  auto candidate = take(
      initializeSystemCandidateAttemptWithImportedCapacityClosure(problem, 0));
  require(problem->spatialMappings().size() == 1 &&
              problem->graphDecisions().size() > 1 &&
              take(systemMappingMeasureValue(
                  *candidate.state,
                  MappingMeasureKind::OperandArrivalMismatchCycles)) ==
                  expected,
          "System repeated a SpatialMapping's operand arrival mismatch");
}

} // namespace

void operandArrivalWorkflow() {
  internalSccEdgesAndGraphOutputsAreExcluded();
  using namespace loom::pnr::test::fixture;
  TemporaryDirectory directory;
  ArtifactStore store(directory.path());
  auto context = makeContext();
  const auto artifact = buildJoin(context);
  (void)take(::dataflow::publishCanonicalDataflow(artifact, store));
  const auto &dataflow = artifact.view();
  const auto resolved = loom::pnr::test::buildSystemCandidateResolvedConfig();
  const auto config = take(projectResolvedSpatialPnrConfigView(resolved));
  for (const auto &[depth, expected] :
       {std::pair{0U, UINT64_C(3)}, std::pair{1U, UINT64_C(1)},
        std::pair{2U, UINT64_C(0)}}) {
    const auto module = buildJoinFabric(store, depth);
    const auto spatialReference =
        generateSpatialMapping(dataflow, module, resolved, store);
    const auto spatial =
        take(loom::mapping::importSpatialMapping(spatialReference, store));
    const auto tech = take(loom::mapping::importTechMapping(
        {loom::mapping::mappingArtifactSchema.identity.str(),
         loom::mapping::mappingArtifactSchema.version,
         spatial.view().techMappingIdentity()},
        store));
    const auto constraints =
        take(loom::mapping::finalizeEmptySpatialMappingConstraintSet(
            dataflow, tech.view(), module.view(), store));
    const auto problem = take(freezeSpatialPnrProblem(
        dataflow, tech.view(), module.view(), config, constraints.view()));
    const auto seed =
        take(projectFinalizedSpatialMappingWarmSeed(spatial, problem));
    const auto state = take(seed.materializeCandidate());
    const auto mismatch = take(spatialMappingMeasureValue(
        *state, MappingMeasureKind::OperandArrivalMismatchCycles));
    require(
        mismatch == expected,
        "graph-input readiness or FIFO buffering produced wrong mismatch: " +
            llvm::Twine(mismatch));
    require(problem->recurrenceTiming().operandArrivalGraph().edges.size() == 2,
            "graph-boundary output entered the arrival graph");
    if (depth == 0)
      checkRepeatedSystemSelection(dataflow, module, spatialReference, resolved,
                                   store, expected);
  }
  checkRouteLengthening(context, store, resolved);
}

namespace {

loom::fabric::FinalizedFabricRoot buildPartialJoinFabric(ArtifactStore &store) {
  const auto bits = take(adg::PortType::bits(128));
  const auto narrow = take(adg::PortType::bits(32));
  const auto tag = take(adg::PortType::bits(4));
  const auto tagged = take(adg::PortType::taggedBits(128, 4));
  adg::DesignBuilder design(store);
  auto core = take(design.createSpatialCore("tagged-partial-join",
                                            {bits, bits, bits, tag},
                                            {bits, bits, bits, bits, tag}));
  const auto fanout = [&](adg::SpatialValue input, unsigned count) {
    return take(core.addSwitch(
        {input}, adg::SwitchSpec::spatial(
                     {bits}, std::vector(count, bits),
                     std::vector(count, std::vector<std::uint32_t>{0}))));
  };

  const auto start = fanout(take(core.input(0)), 2);
  const auto a = fanout(take(core.input(1)), 3);
  const auto b = fanout(take(core.input(2)), 2);
  std::array<std::vector<adg::SpatialValue>, 3> outputs;
  for (unsigned copy = 0; copy < 2; ++copy) {
    auto pe = take(core.addPe(
        {start[copy], a[copy], b[copy]},
        adg::PeSpec::spatial({bits, bits, bits}, {bits, bits, bits})));
    auto fu = take(
        pe.addFu({take(pe.input(0)), take(pe.input(1)), take(pe.input(2))},
                 adg::FuSpec{{narrow, narrow, narrow}, {bits, bits, bits}}));
    auto sync = take(fu.addOperation(
        {take(fu.input(0)), take(fu.input(1)), take(fu.input(2))},
        adg::OperationCapabilitySpec{
            ::fabric::ImplementationFamilyId::TokenSync,
            ::fabric::RoutedTokenParams{128, 3},
            {::dataflow::OperationSchemaId::DataflowSync},
            {narrow, narrow, narrow},
            ::fabric::oneCycleElasticOperationResourceContract()}));
    requireSuccess(fu.addCapabilityTemplate({{sync}, {}}));
    requireSuccess(fu.close(
        {take(sync.output(0)), take(sync.output(1)), take(sync.output(2))}));
    requireSuccess(pe.close());
    for (unsigned port = 0; port < outputs.size(); ++port)
      outputs[port].push_back(take(pe.output(port)));
  }
  std::vector<adg::SpatialValue> egress;
  for (const auto &sources : outputs)
    egress.push_back(take(core.addSwitch(
        sources, adg::SwitchSpec::spatial({bits, bits}, {bits}, {{0, 1}})))[0]);
  auto withTag = take(core.addBoundary(
      {a[2], take(core.input(3))}, adg::BoundarySpec::s2t(bits, tag, tagged)));
  auto registered =
      take(core.addFifo(withTag.front(), {tagged, 1, false, std::nullopt}))
          .value();
  auto withoutTag = take(core.addBoundary(
      {registered}, adg::BoundarySpec::t2s(tagged, {bits, tag})));
  egress.insert(egress.end(), withoutTag.values().begin(),
                withoutTag.values().end());
  requireSuccess(core.close(egress));
  return take(std::move(design).finalize()).roots().front();
}

::dataflow::CanonicalDataflowArtifact
buildChainedSyncs(mlir::MLIRContext &context) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @chain(%start: none, %value: i32) -> i32
      attributes {input_segments = array<i32: 1, 0, 0>,
                  result_segments = array<i32: 1, 0, 0>} {
    %first:2 = dataflow.sync %start, %value : (none, i32) -> (none, i32)
    %second:2 = dataflow.sync %first#0, %first#1 : (none, i32) -> (none, i32)
    dataflow.graph.return values(%second#1 : i32) streams() memories()
        complete(%second#0 : none)
  }
}
)mlir",
                                                        &context);
  require(static_cast<bool>(module), "cannot parse chained sync Dataflow");
  return take(::dataflow::finalizeCanonicalDataflow(*module));
}

/// A producer temporal PE fed by the module inputs drives, through a temporal
/// switch, a consumer temporal PE whose operands share tagged ingresses.
loom::fabric::FinalizedFabricRoot
buildTemporalChainFabric(ArtifactStore &store) {
  const auto bits = take(adg::PortType::bits(128));
  const auto tagged = take(adg::PortType::taggedBits(128, 4));
  constexpr unsigned peInputs = 5;
  constexpr unsigned peOutputs = 4;
  adg::DesignBuilder design(store);
  auto core = take(design.createSpatialCore("temporal-chain",
                                            std::vector(peInputs, tagged),
                                            std::vector(peOutputs, tagged)));
  const auto temporalPe = [&](const std::vector<adg::SpatialValue> &inputs) {
    auto pe = take(core.addPe(
        inputs, adg::PeSpec::temporal(
                    std::vector(peInputs, bits), std::vector(peOutputs, tagged),
                    adg::TemporalPeParameters{
                        2, adg::FuConfigurationMode::PerInstruction,
                        ::fabric::OperandBufferMode::PerInstruction, 2,
                        std::nullopt})));
    std::vector<adg::PeValue> fuInputs;
    for (unsigned input = 0; input < peInputs; ++input)
      fuInputs.push_back(take(pe.input(input)));
    requireSuccess(adg::addTokenControlFu(
        pe, fuInputs, adg::TokenControlFuParameters{128, 64}));
    requireSuccess(pe.close());
    std::vector<adg::SpatialValue> outputs;
    for (unsigned output = 0; output < peOutputs; ++output)
      outputs.push_back(take(pe.output(output)));
    return outputs;
  };
  std::vector<adg::SpatialValue> inputs;
  for (unsigned input = 0; input < peInputs; ++input)
    inputs.push_back(take(core.input(input)));
  const auto produced = temporalPe(inputs);
  const std::vector<std::uint32_t> priorities{0, 1, 2, 3};
  auto switched = take(core.addSwitch(
      produced,
      adg::SwitchSpec::temporal(
          std::vector(peOutputs, tagged), std::vector(peInputs, tagged),
          std::vector(peInputs, priorities), 8,
          ::fabric::TemporalSwitchFixedPriority{priorities})));
  requireSuccess(core.close(temporalPe(std::vector<adg::SpatialValue>(
      switched.values().begin(), switched.values().end()))));
  return take(std::move(design).finalize()).roots().front();
}

/// A placed consumer whose two operands share one tagged ingress while their
/// producer is unplaced. A partial candidate counts operand ingress pressure
/// only where the source is ready, so materializing its snapshot must not
/// count the shared ingress.
void partialOperandIngressRoundTrip(mlir::MLIRContext &context,
                                    ArtifactStore &store) {
  const auto artifact = buildChainedSyncs(context);
  (void)take(::dataflow::publishCanonicalDataflow(artifact, store));
  const auto &dataflow = artifact.view();
  const auto fabric = buildTemporalChainFabric(store);
  ResolvedConfig techResolved = defaultResolvedConfig();
  techResolved.dse.techMapping.candidatePublicationLimit = 1;
  const std::array<::dataflow::GraphRef, 1> covers = {
      dataflow.graphs().front().ref};
  auto generated = loom::mapping::generateTechMappings(
      {dataflow, covers, fabric.view(),
       take(loom::mapping::projectResolvedTechMappingConfigView(techResolved)),
       store});
  const auto *techCandidates =
      std::get_if<loom::mapping::GeneratedTechMappings>(&generated);
  require(techCandidates && techCandidates->candidates.size() == 1,
          "chained temporal syncs did not produce one TechMapping");
  const auto tech = take(loom::mapping::importTechMapping(
      techCandidates->candidates.front(), store));
  const auto empty =
      take(loom::mapping::finalizeEmptySpatialMappingConstraintSet(
          dataflow, tech.view(), fabric.view(), store));
  const auto problem = take(freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric.view(),
      take(projectResolvedSpatialPnrConfigView(
          loom::pnr::test::buildSystemCandidateResolvedConfig())),
      empty.view()));
  auto candidate = take(createCanonicalSpatialCandidate(problem));
  requireSuccess(candidate->enableUnbinding());

  // The consumer's operand demands are sourced by the producer's results.
  const auto demands = problem->ports().portDemands();
  const auto sources = problem->transfers().logicalNetSourceBindings();
  std::optional<PnrIndex> producer;
  std::vector<PnrIndex> operands;
  for (auto [ordinal, demand] : llvm::enumerate(demands)) {
    const auto source = sources[demand.logicalNet];
    if (source.kind == FrozenSpatialTerminalBindingKind::GraphBoundary ||
        demands[source.index].realization == demand.realization)
      continue;
    producer = demands[source.index].realization;
    operands.push_back(static_cast<PnrIndex>(ordinal));
  }
  require(producer && operands.size() == 2,
          "chained syncs lost the consumer's two produced operands");
  const auto options = problem->ports().attachmentOptions();
  const auto domainOptions = [&](PnrIndex demand) {
    const auto &record = demands[demand];
    const auto placement =
        candidate->computeBinding(record.realization).placement;
    for (const auto &domain : problem->ports().placementDomains().slice(
             record.placementDomainOffset, record.placementDomainCount))
      if (domain.placement == placement)
        return llvm::seq<PnrIndex>(domain.attachmentOptionOffset,
                                   domain.attachmentOptionOffset +
                                       domain.attachmentOptionCount);
    fail("placed consumer demand has no placement domain");
  };
  std::optional<std::pair<PnrIndex, PnrIndex>> shared;
  for (PnrIndex lhs : domainOptions(operands[0]))
    for (PnrIndex rhs : domainOptions(operands[1]))
      if (!shared && options[lhs].endpoint == options[rhs].endpoint &&
          options[lhs].progressBoundary ==
              loom::mapping::SpatialDurableProgressBoundaryKind::
                  TemporalPeOperandQueue &&
          options[rhs].progressBoundary == options[lhs].progressBoundary)
        shared.emplace(lhs, rhs);
  require(shared.has_value(),
          "consumer operands have no shared tagged ingress");

  SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*problem));
  auto move = take(candidate->beginMove(scratch));
  requireSuccess(move.setPortAttachment(operands[0], shared->first));
  requireSuccess(move.setPortAttachment(operands[1], shared->second));
  requireSuccess(move.setComputeBinding(*producer, getInvalidPnrIndex(),
                                        getInvalidPnrIndex()));
  for (auto [ordinal, demand] : llvm::enumerate(demands))
    if (demand.realization == *producer)
      requireSuccess(move.setPortAttachment(static_cast<PnrIndex>(ordinal),
                                            getInvalidPnrIndex()));
  require(take(move.close()),
          "unplacing the producer closed a handshake cycle");
  requireSuccess(move.commit());

  std::vector<PnrIndex> registerFifoTransfers(
      problem->transfers().logicalNets().size());
  for (PnrIndex net = 0; net < registerFifoTransfers.size(); ++net)
    registerFifoTransfers[net] = candidate->registerFifoTransfer(net);
  const auto everyAttachment = take(measureSpatialOperandIngressPressure(
      *problem, candidate->portAttachmentSelections(), registerFifoTransfers));
  llvm::outs() << "partial shared ingress ready="
               << candidate->sharedOperandIngressPressure()
               << " every=" << everyAttachment << '\n';
  require(candidate->unplacedCount() == 1 &&
              everyAttachment > candidate->sharedOperandIngressPressure(),
          "the shared ingress of an unplaced producer was counted");

  const auto partial = take(candidate->snapshot());
  auto restored = take(SpatialCandidateState::materialize(partial));
  std::vector<std::uint8_t> partialBytes;
  std::vector<std::uint8_t> restoredBytes;
  partial.encode(partialBytes);
  take(restored->snapshot()).encode(restoredBytes);
  require(
      partialBytes == restoredBytes &&
          restored->sharedOperandIngressPressure() ==
              candidate->sharedOperandIngressPressure() &&
          take(problem->objectiveProgram().evaluate(*restored)).codes() ==
              take(problem->objectiveProgram().evaluate(*candidate)).codes(),
      "materialization counted the shared ingress of an unplaced "
      "producer");
}

void comparePartialState(const SpatialCandidateState &lhs,
                         const SpatialCandidateState &rhs) {
  require(lhs.unplacedCount() == rhs.unplacedCount() &&
              lhs.unroutedObligationCount() == rhs.unroutedObligationCount() &&
              lhs.portAttachmentSelections() ==
                  rhs.portAttachmentSelections() &&
              lhs.graphBoundaryAttachmentSelections() ==
                  rhs.graphBoundaryAttachmentSelections() &&
              lhs.registerFifoTransferSelections() ==
                  rhs.registerFifoTransferSelections(),
          "capture changed placement completeness or attachments");
  for (PnrIndex root = 0; root < lhs.computeBindingSelections().size(); ++root)
    require(lhs.computeBinding(root).placement ==
                    rhs.computeBinding(root).placement &&
                lhs.computeBinding(root).instructionContext ==
                    rhs.computeBinding(root).instructionContext,
            "capture changed compute binding");
  for (PnrIndex net = 0; net < lhs.problem().transfers().logicalNets().size();
       ++net) {
    const auto &left = lhs.routeTree(net);
    const auto &right = rhs.routeTree(net);
    require(left.sourceEndpoint() == right.sourceEndpoint() &&
                left.nodeStorage() == right.nodeStorage() &&
                lhs.tagValues(net) == rhs.tagValues(net) &&
                lhs.tagNodeSegments(net) == rhs.tagNodeSegments(net) &&
                lhs.logicalNetRouteClaimBits(net) ==
                    rhs.logicalNetRouteClaimBits(net),
            "capture changed route storage, tags, or route claims");
    for (PnrIndex sink = 0; sink < left.sinkObligationCount(); ++sink)
      require(lhs.sinkReady(net, sink) == rhs.sinkReady(net, sink) &&
                  left.sinkEndpoint(sink) == right.sinkEndpoint(sink),
              "capture changed sink readiness or route");
  }
  require(lhs.handshake().topologicalOrder() ==
                  rhs.handshake().topologicalOrder() &&
              lhs.handshake().cycleWitness() == rhs.handshake().cycleWitness(),
          "capture changed handshake state");
}

void requireColdObjective(SpatialCandidateState &candidate,
                          SpatialActionExecutorScratch &executor) {
  requireSuccess(candidate.verify());
  requireSuccess(executor.verifyCandidateProjection());
  SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(candidate.problem()));
  auto move = take(candidate.beginMove(scratch));
  const auto projected = take(move.projectCurrentRoutes());
  const auto cold =
      take(candidate.problem().objectiveProgram().evaluateSpatialProjection(
          candidate, projected));
  require(cold.codes() == executor.currentObjective().codes(),
          "partial incremental objective differs from the cold projection");
  move.rollback();
}

/// The dependent sync consumes `a` beside the first sync's output, so its `a`
/// sink has the first sync's `a` sink as an external progress prerequisite
/// and needs a FIFO on its `a` path in every complete state. With the
/// dependent sync pinned and the first sync unbound, the start state routes
/// that sink while the prerequisite is pending, which the progress verifier
/// does not check yet. The Fabric has no FIFO on any `a` path, so the start
/// must end as a work limit rather than an intrinsic rejection.
void partialPrerequisiteAheadOfVerifier(mlir::MLIRContext &context,
                                        ArtifactStore &store,
                                        ResolvedConfig resolved) {
  using namespace loom::pnr::test::fixture;
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @chain(%start: none, %a: i32, %b: i32)
      -> (i32, i32, i32)
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 3, 0, 0>} {
    %first:3 = dataflow.sync %start, %a, %b : (none, i32, i32) -> (none, i32, i32)
    %second:3 = dataflow.sync %first#0, %a, %first#2 : (none, i32, i32) -> (none, i32, i32)
    dataflow.graph.return values(%first#1, %second#1, %second#2 : i32, i32, i32)
        streams() memories() complete(%second#0 : none)
  }
}
)mlir",
                                                        &context);
  require(static_cast<bool>(module), "cannot parse the chained sync Dataflow");
  const auto artifact = take(::dataflow::finalizeCanonicalDataflow(*module));
  (void)take(::dataflow::publishCanonicalDataflow(artifact, store));
  const auto &dataflow = artifact.view();
  const auto fabric = buildPartialJoinFabric(store);
  const std::array<::dataflow::GraphRef, 1> covers = {
      dataflow.graphs().front().ref};
  auto techOutcome = loom::mapping::generateTechMappings(
      {dataflow, covers, fabric.view(),
       take(loom::mapping::projectResolvedTechMappingConfigView(resolved)),
       store});
  const auto *techCandidates =
      std::get_if<loom::mapping::GeneratedTechMappings>(&techOutcome);
  require(techCandidates && techCandidates->candidates.size() == 1,
          "chained sync Fabric did not produce one TechMapping");
  const auto tech = take(loom::mapping::importTechMapping(
      techCandidates->candidates.front(), store));
  auto &admitted = resolved.dse.spatialPnr.temporaryViolations.admitted;
  admitted.erase(std::remove(admitted.begin(), admitted.end(),
                             ResolvedPnrViolationKind::UnroutedObligation),
                 admitted.end());
  const auto config = take(projectResolvedSpatialPnrConfigView(resolved));
  const auto empty =
      take(loom::mapping::finalizeEmptySpatialMappingConstraintSet(
          dataflow, tech.view(), fabric.view(), store));
  const auto unpinned = take(freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric.view(), config, empty.view()));
  constexpr PnrIndex dependent = 1;
  const auto choices = unpinned->bindingRelations().computeChoices(dependent);
  require(choices.size() == 2, "chained sync must have two placements");
  const auto identity = [](const ArtifactIdentity &value) {
    return "#mapping.artifact_identity<" + byteList(value.bytes()) + ">";
  };
  const std::string text =
      "module { mapping.constraints.spatial dataflow(" +
      identity(dataflow.identity()) + ") tech_mapping(" +
      identity(tech.view().identity()) + ") fabric(" +
      identity(fabric.view().identity()) +
      ") {\nmapping.constraint.domain_restriction "
      "projection(compute_placement) "
      "subject(#mapping.compute_realization_ref<" +
      std::to_string(tech.view().computeRealizations()[dependent].entityId) +
      ">) admissible_domain([#mapping.fabric_fu_occurrence_ref<" +
      byteList(loom::fabric::canonicalFabricBytes(
          unpinned->realizations()
              .computePlacements()[choices.back().placement]
              .fu)) +
      ">])\n} }";
  auto constraintModule =
      mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  require(static_cast<bool>(constraintModule),
          "cannot parse the pinned sync constraints");
  const auto pinned = take(loom::mapping::finalizeSpatialMappingConstraintSet(
      *constraintModule->getOps<::mapping::ConstraintsSpatialOp>().begin(),
      dataflow, tech.view(), fabric.view(), store));
  const auto problem = take(freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric.view(), config, pinned.view()));
  SpatialActionExecutorScratch executor;
  auto start = take(createSpatialCorrectionStart(problem, executor));
  require(start.kind == SpatialCorrectionStartKind::UnplacedRealizations &&
              start.semanticLimitReached,
          "a buffered requirement for a pending progress prerequisite ended "
          "the start as an intrinsic rejection");
}

} // namespace

void partialCandidateWorkflow(
    const loom::pnr::test::CorrectionPolicyFixture *fixture) {
  using namespace loom::pnr::test::fixture;
  std::optional<TemporaryDirectory> directory;
  if (!fixture)
    directory.emplace();
  ArtifactStore store(fixture ? fixture->artifactStore : directory->path());
  auto context = makeContext();
  const auto artifact = buildLengtheningJoin(context);
  (void)take(::dataflow::publishCanonicalDataflow(artifact, store));
  const auto &dataflow = artifact.view();
  const auto fabric = buildPartialJoinFabric(store);
  auto resolved = loom::pnr::test::buildSystemCandidateResolvedConfig();
  partialPrerequisiteAheadOfVerifier(context, store, resolved);
  const auto spatialReference =
      generateSpatialMapping(dataflow, fabric, resolved, store);
  const auto spatial =
      take(loom::mapping::importSpatialMapping(spatialReference, store));
  const auto tech = take(loom::mapping::importTechMapping(
      {loom::mapping::mappingArtifactSchema.identity.str(),
       loom::mapping::mappingArtifactSchema.version,
       spatial.view().techMappingIdentity()},
      store));
  const auto empty =
      take(loom::mapping::finalizeEmptySpatialMappingConstraintSet(
          dataflow, tech.view(), fabric.view(), store));
  const auto base = take(freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric.view(),
      take(projectResolvedSpatialPnrConfigView(resolved)), empty.view()));
  const auto seed = take(projectFinalizedSpatialMappingWarmSeed(spatial, base));
  const auto published = take(seed.materializeCandidate());
  const auto producer = [&](PnrIndex net) {
    return "#mapping.graph_producer_endpoint_ref<" +
           byteList(take(::dataflow::encodeDataflowReference(
               dataflow.identity(),
               base->transfers().logicalNets()[net].producer))) +
           ">";
  };
  std::string boundaryClauses;
  for (auto [ordinal, boundary] :
       llvm::enumerate(base->ports().graphBoundaries())) {
    std::string subject = "#mapping.spatial_transfer_terminal<producer = " +
                          producer(boundary.logicalNet);
    if (const auto *egress =
            std::get_if<::dataflow::GraphEgressTokenRef>(&boundary.terminal))
      subject += ", consumer = #mapping.graph_consumer_endpoint_ref<" +
                 byteList(take(::dataflow::encodeDataflowReference(
                     dataflow.identity(),
                     ::dataflow::CanonicalGraphConsumerEndpointRef(*egress)))) +
                 ">";
    subject += ">";
    const auto option = published->graphBoundaryAttachment(ordinal);
    const auto endpoint = base->ports().attachmentOptions()[option].endpoint;
    boundaryClauses +=
        "mapping.constraint.domain_restriction "
        "projection(spatial_transfer_attachment) subject(" +
        subject +
        ") admissible_domain([#mapping.fabric_transport_endpoint_ref<" +
        byteList(loom::fabric::canonicalFabricBytes(
            base->routing().routingEndpoints()[endpoint].reference)) +
        ">])\n";
  }
  const auto freeze = [&](const ResolvedConfig &config,
                          llvm::StringRef extra = "") {
    const auto identity = [](const ArtifactIdentity &value) {
      return "#mapping.artifact_identity<" + byteList(value.bytes()) + ">";
    };
    std::string text = "module { mapping.constraints.spatial dataflow(" +
                       identity(dataflow.identity()) + ") tech_mapping(" +
                       identity(tech.view().identity()) + ") fabric(" +
                       identity(fabric.view().identity()) + ") {\n" +
                       boundaryClauses + extra.str() + "} }";
    auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
    require(static_cast<bool>(module),
            "cannot parse partial candidate constraints");
    const auto constraints =
        take(loom::mapping::finalizeSpatialMappingConstraintSet(
            *module->getOps<::mapping::ConstraintsSpatialOp>().begin(),
            dataflow, tech.view(), fabric.view(), store));
    return take(freezeSpatialPnrProblem(
        dataflow, tech.view(), fabric.view(),
        take(projectResolvedSpatialPnrConfigView(config)), constraints.view()));
  };
  const auto problem = freeze(resolved);
  SpatialActionExecutorScratch originalExecutor;
  SpatialPnrGenerationAccounting startWork;
  auto start = take(createSpatialCorrectionStart(
      problem, originalExecutor, canonicalSpatialWorkLedger(startWork)));
  require(start.kind == SpatialCorrectionStartKind::Ready &&
              start.candidate->unplacedCount() == 1,
          "canonical start did not leave the two-valued realization unbound");
  auto &original = *start.candidate;

  PnrIndex mixedNet = getInvalidPnrIndex();
  PnrIndex boundarySink = getInvalidPnrIndex();
  unsigned pending = 0;
  for (PnrIndex net = 0; net < problem->transfers().logicalNets().size();
       ++net) {
    auto &tree = original.routeTree(net);
    for (PnrIndex sink = 0; sink < tree.sinkObligationCount(); ++sink) {
      if (!original.sinkReady(net, sink)) {
        ++pending;
        require(!tree.sinkEndpoint(sink), "pending sink was routed");
      } else if (!original.netFullyReady(net)) {
        mixedNet = net;
        boundarySink = sink;
      }
    }
  }
  llvm::outs() << "partial root pending=" << pending
               << " mixed_net=" << mixedNet << " boundary_sink=" << boundarySink
               << " ready_unrouted=" << original.unroutedObligationCount()
               << " expansions=" << originalExecutor.endpointExpansionCount();
  if (mixedNet != getInvalidPnrIndex())
    llvm::outs()
        << " source=" << original.logicalNetSourceEndpoint(mixedNet)
        << " sink=" << original.logicalNetSinkEndpoint(mixedNet, boundarySink)
        << " selected="
        << original.routeTree(mixedNet).sinkEndpoint(boundarySink).has_value();
  llvm::outs() << '\n';
  require(pending > 0 && mixedNet != getInvalidPnrIndex() &&
              original.routeTree(mixedNet).sinkEndpoint(boundarySink) &&
              original.unroutedObligationCount() == 0 &&
              originalExecutor.endpointExpansionCount() > 0,
          "boundary sink was not routed beside pending sinks");
  require(startWork.endpointExpansionSlots ==
                  originalExecutor.endpointExpansionCount() &&
              startWork.plannedEndpointExpansionSlots ==
                  startWork.endpointExpansionSlots &&
              startWork.initializerAssignmentAttempts == 0 &&
              startWork.plannedInitializerAssignmentAttempts == 0 &&
              startWork.correctionSteps == 0 &&
              startWork.plannedCorrectionSteps == 0,
          "start routing did not use the ordinary endpoint ledger");
  requireColdObjective(original, originalExecutor);
  require(take(spatialMappingViolationsAreZero(original)),
          "unplaced realizations entered the objective's violation vector");
  // The partial start survives its snapshot: materialization reproduces its
  // unbound decisions, bound sinks, objective, and canonical bytes.
  const auto partial = take(original.snapshot());
  auto restored = take(SpatialCandidateState::materialize(partial));
  std::vector<std::uint8_t> partialBytes;
  std::vector<std::uint8_t> restoredBytes;
  partial.encode(partialBytes);
  take(restored->snapshot()).encode(restoredBytes);
  llvm::ArrayRef<std::uint8_t> encoded = partialBytes;
  auto decoded = take(SpatialCandidateSnapshot::decode(problem, encoded));
  auto decodedCandidate = take(SpatialCandidateState::materialize(decoded));
  require(
      encoded.empty() && partialBytes == restoredBytes &&
          restored->unplacedCount() == 1 && restored->supportsUnbinding() &&
          take(problem->objectiveProgram().evaluate(*restored)).codes() ==
              take(problem->objectiveProgram().evaluate(original)).codes() &&
          take(decodedCandidate->snapshot()).arcPaths == partial.arcPaths,
      "partial candidate snapshot replay changed");
  partialOperandIngressRoundTrip(context, store);
  requireFailureContains(
      finalizeSpatialMappingCandidate(original, dataflow, tech.view(),
                                      fabric.view(), empty.view(), store),
      "unbound realizations");
  SpatialExactRepairScratch repair;
  auto repairStream = DeterministicPnrRandomStream::create(
      resolved.dse.spatialPnr.determinism.masterSeed, 0,
      PnrRandomStreamPurpose::ExactRepair);
  requireFailureContains(repair.repair(original, 0, 1, 1, repairStream),
                         "requires a complete placement");
  SpatialRestartTailScratch tail;
  SpatialPnrGenerationAccounting tailWork;
  require(tail.run(original, 0, SpatialSlotHandoff::Ordinary, tailWork).kind ==
              SpatialRestartTailResult::Kind::Internal,
          "partial candidate entered the restart tail");

  require(!original.tagValues(mixedNet).empty() &&
              llvm::any_of(original.tagValues(mixedNet),
                           [](const auto &value) { return value.has_value(); }),
          "pending net's boundary branch did not allocate a real Physical Tag");
  llvm::outs() << "partial tagged boundary selected "
               << original.tagValues(mixedNet).size() << " tag segments\n";
  const llvm::APInt selectedTag(4, 3);
  auto retag = take(originalExecutor.probe(
      original, SpatialTransportRoutingAction(
                    SpatialPhysicalTagAction{mixedNet, 0, selectedTag})));
  requireSuccess(retag.commit());
  require(original.tagValues(mixedNet).front() &&
              ::fabric::comparePhysicalTagValues(
                  *original.tagValues(mixedNet).front(), selectedTag) == 0,
          "fixture did not commit the selected route-local Physical Tag");
  requireColdObjective(original, originalExecutor);
  auto capture = take(originalExecutor.captureCandidate());
  SpatialActionExecutorScratch replayExecutor;
  auto replay = take(replayExecutor.restoreCandidate(capture));
  comparePartialState(original, *replay);
  const auto domain = problem->bindingRelations().computeChoices(0);
  require(domain.size() == 2, "partial fixture must expose two compute values");
  const SpatialMappingAction first =
      SpatialRealizationBindingAction(SpatialComputeBindingAction{
          0, domain[0].placement, domain[0].instructionContext});
  const SpatialMappingAction release = SpatialRealizationBindingAction(
      SpatialUnbindRealizationAction{SpatialRealizationKind::Compute, 0});
  const SpatialMappingAction second =
      SpatialRealizationBindingAction(SpatialComputeBindingAction{
          0, domain[1].placement, domain[1].instructionContext});
  for (const auto &action : {first, release, second, release, first}) {
    auto liveProbe = take(originalExecutor.probe(original, action));
    auto replayProbe = take(replayExecutor.probe(*replay, action));
    require(liveProbe.objective().codes() == replayProbe.objective().codes(),
            "capture replay selected a different objective");
    requireSuccess(liveProbe.commit());
    requireSuccess(replayProbe.commit());
    comparePartialState(original, *replay);
    requireColdObjective(original, originalExecutor);
    llvm::outs() << "partial replay unplaced=" << original.unplacedCount()
                 << " ready_unrouted=" << original.unroutedObligationCount()
                 << " expansions=" << originalExecutor.endpointExpansionCount()
                 << '\n';
    require(originalExecutor.endpointExpansionCount() ==
                replayExecutor.endpointExpansionCount(),
            "capture replay charged different endpoint work");
  }
  require(original.isComplete(),
          "binding the last anchor did not complete placement");
  const auto completeCapture = take(originalExecutor.captureCandidate());
  auto completeReplay = take(replayExecutor.restoreCandidate(completeCapture));
  comparePartialState(original, *completeReplay);
  requireColdObjective(*completeReplay, replayExecutor);
  requireSuccess(published->enableUnbinding());
  SpatialActionExecutorScratch publishedExecutor;
  requireSuccess(publishedExecutor.prepare(*published));
  const auto routedCapture = take(publishedExecutor.captureCandidate());
  auto routedReplay = take(replayExecutor.restoreCandidate(routedCapture));
  comparePartialState(*published, *routedReplay);
  require(routedReplay->isComplete() &&
              routedReplay->unroutedObligationCount() == 0,
          "capture did not restore a fully routed complete candidate");

  auto rootAgain = take(replayExecutor.restoreCandidate(capture));
  require(!rootAgain->isComplete() &&
              rootAgain->routeTree(mixedNet).sinkEndpoint(boundarySink),
          "replaying actions mutated the retained root capture");

  struct StopAfterRoute final {
    const SpatialActionExecutorScratch *executor;
    std::uint64_t initialExpansions;
  };
  SpatialActionExecutorScratch interruptedExecutor;
  StopAfterRoute stop{&interruptedExecutor,
                      originalExecutor.endpointExpansionCount()};
  ExecutionControlView control(&stop, [](const void *context) {
    const auto &stop = *static_cast<const StopAfterRoute *>(context);
    return stop.executor->endpointExpansionCount() > stop.initialExpansions;
  });
  auto interrupted =
      take(interruptedExecutor.restoreCandidate(capture, {}, control));
  stop.initialExpansions = interruptedExecutor.endpointExpansionCount();
  auto interruptedProbe = interruptedExecutor.probe(*interrupted, first);
  require(!interruptedProbe, "binding continued routing after a stop request");
  bool interruptedKind = false;
  requireSuccess(llvm::handleErrors(
      interruptedProbe.takeError(),
      [&](const SpatialActionTransitionFailure &failure) {
        interruptedKind =
            failure.kind() == SpatialActionTransitionFailureKind::Interrupted;
      }));
  require(interruptedKind && interruptedExecutor.endpointExpansionCount() >
                                 stop.initialExpansions,
          "interruption lost typed outcome or completed endpoint work");
  comparePartialState(*rootAgain, *interrupted);
  requireColdObjective(*interrupted, interruptedExecutor);

  auto limited = resolved;
  limited.dse.spatialPnr.search.routing.endpointExpansionLimit = 1;
  auto &admitted = limited.dse.spatialPnr.temporaryViolations.admitted;
  if (!llvm::is_contained(admitted,
                          ResolvedPnrViolationKind::UnroutedObligation))
    admitted.insert(admitted.begin(),
                    ResolvedPnrViolationKind::UnroutedObligation);
  SpatialActionExecutorScratch permissiveExecutor;
  auto permissive =
      take(createSpatialCorrectionStart(freeze(limited), permissiveExecutor));
  require(permissive.kind == SpatialCorrectionStartKind::Ready &&
              permissive.candidate->unroutedObligationCount() == 1,
          "admitted route failure was not retained as exactly one ready "
          "obligation");
  requireColdObjective(*permissive.candidate, permissiveExecutor);
  admitted.erase(
      llvm::find(admitted, ResolvedPnrViolationKind::UnroutedObligation));
  SpatialActionExecutorScratch strictExecutor;
  auto strict =
      take(createSpatialCorrectionStart(freeze(limited), strictExecutor));
  require(strict.kind == SpatialCorrectionStartKind::UnplacedRealizations &&
              strict.semanticLimitReached,
          "non-admitted ready route work limit did not end start construction");
  PnrIndex peer = 0;
  while (peer == mixedNet || rootAgain->netFullyReady(peer))
    ++peer;
  const std::string equality =
      "mapping.constraint.equal projection(net_selected_physical_traversals) "
      "subjects([" +
      producer(mixedNet) + ", " + producer(peer) + "])\n";
  SpatialActionExecutorScratch equalExecutor;
  auto equal = take(
      createSpatialCorrectionStart(freeze(resolved, equality), equalExecutor));
  require(equal.kind == SpatialCorrectionStartKind::Ready &&
              equal.candidate->routeTree(mixedNet).sinkEndpoint(boundarySink) &&
              !equal.candidate->netFullyReady(mixedNet) &&
              !equal.candidate->netFullyReady(peer),
          "whole-net Equal inspected an incomplete member projection");
  const auto equalRoot = take(equalExecutor.captureCandidate());
  auto equalResult = equalExecutor.probe(*equal.candidate, first);
  require(!equalResult, "completed unequal route sets passed Equal");
  // The router chose both routes, and other routes may satisfy Equal, so the
  // violation leaves the binding unknown rather than intrinsically invalid.
  bool checked = false;
  auto remaining = llvm::handleErrors(
      equalResult.takeError(),
      [&](const SpatialActionTransitionFailure &failure) {
        checked =
            failure.kind() == SpatialActionTransitionFailureKind::WorkLimit &&
            llvm::StringRef(failure.message()).contains("Equal");
      });
  requireSuccess(std::move(remaining));
  require(checked, "last ready member did not trigger the whole-net Equal "
                   "verifier as an incomplete route outcome");
  auto equalBaseline = take(replayExecutor.restoreCandidate(equalRoot));
  comparePartialState(*equal.candidate, *equalBaseline);
  requireColdObjective(*equal.candidate, equalExecutor);
  const std::string tagEquality =
      "mapping.constraint.equal projection(net_assigned_tag_values) "
      "subjects([" +
      producer(mixedNet) + ", " + producer(peer) + "])\n";
  SpatialActionExecutorScratch tagEqualExecutor;
  auto tagEqual = take(createSpatialCorrectionStart(
      freeze(resolved, tagEquality), tagEqualExecutor));
  require(tagEqual.kind == SpatialCorrectionStartKind::Ready &&
              !tagEqual.candidate->tagValues(mixedNet).empty(),
          "Physical Tag Equal inspected a pending member");
  auto tagRefusal = tagEqualExecutor.probe(*tagEqual.candidate, first);
  require(!tagRefusal,
          "complete unequal Physical Tag projections passed Equal");
  // Completing the binding lets the router and tag assigner pick a tentative
  // projection. The relation can still hold for another route selection.
  bool tagChecked = false;
  requireSuccess(llvm::handleErrors(
      tagRefusal.takeError(),
      [&](const SpatialActionTransitionFailure &failure) {
        tagChecked =
            failure.kind() == SpatialActionTransitionFailureKind::WorkLimit &&
            llvm::StringRef(failure.message()).contains("equality");
      }));
  require(tagChecked && !tagEqual.candidate->isComplete(),
          "Physical Tag Equal did not roll back the incomplete routing move");
  requireColdObjective(*tagEqual.candidate, tagEqualExecutor);
  auto learned = resolved;
  auto &search = learned.dse.spatialPnr.search;
  search.searchMode =
      ResolvedSpatialPnrSlotSearch{ResolvedPnrCorrectionPolicy{1, 0, 1}};
  search.initializer.seedAttemptCount = 4;
  search.exactRepair = {ResolvedPnrExactRepairKind::Disabled, 0, 0};
  search.completionGoal = ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  // Preserve each logical terminal's published PE-local port on both
  // interchangeable placements. The partial-state fixture above also
  // exercises alternate, temporarily unrouted attachments.
  std::string portClauses;
  for (const auto [ordinal, demand] :
       llvm::enumerate(base->ports().portDemands())) {
    const auto publishedOption = published->portAttachment(ordinal);
    const auto publishedEndpoint =
        base->ports().attachmentOptions()[publishedOption].endpoint;
    const auto endpoints = base->routing().routingEndpoints();
    std::string values;
    for (PnrIndex option :
         base->bindingRelations().portAttachmentChoices(ordinal)) {
      const auto endpoint = base->ports().attachmentOptions()[option].endpoint;
      const auto &reference = endpoints[endpoint].reference;
      if (reference.ordinal != endpoints[publishedEndpoint].reference.ordinal)
        continue;
      if (!values.empty())
        values += ", ";
      values += "#mapping.fabric_transport_endpoint_ref<" +
                byteList(loom::fabric::canonicalFabricBytes(reference)) + ">";
    }
    std::string subject = "#mapping.spatial_transfer_terminal<producer = " +
                          producer(demand.logicalNet);
    if (const auto *sink =
            std::get_if<::dataflow::ActorTokenOperandRef>(&demand.terminal))
      subject += ", consumer = #mapping.graph_consumer_endpoint_ref<" +
                 byteList(take(::dataflow::encodeDataflowReference(
                     dataflow.identity(),
                     ::dataflow::CanonicalGraphConsumerEndpointRef(*sink)))) +
                 ">";
    portClauses += "mapping.constraint.domain_restriction "
                   "projection(spatial_transfer_attachment) subject(" +
                   subject + ">) admissible_domain([" + values + "])\n";
  }
  if (fixture) {
    search.completionGoal = ResolvedPnrCompletionGoal::ExhaustConfiguredWork;
    auto &correction = std::get<ResolvedPnrCorrectionPolicy>(
        std::get<ResolvedSpatialPnrSlotSearch>(search.searchMode));
    correction.stepLimitFloor = 32;
    correction.noProgressStepLimit = 32;
    const auto frozen = freeze(learned, portClauses);
    const auto timing =
        take(loom::fabric::projectNormalizedFabricPhysicalTimingProfile(
            fabric.view()));
    const auto timingRef =
        take(loom::fabric::publishFabricPhysicalTimingProfile(timing, store));
    loom::pnr::test::checkCorrectionPolicyInference(
        *fixture, resolved, learned, frozen,
        loom::pnr::test::correctionProblemRef(*frozen, timingRef), store);
    return;
  }
  const auto learnedProblem = freeze(learned, portClauses);
  const auto selected = published->computeBinding(0);
  const auto value = learnedProblem->bindingRelations().computeChoiceOrdinal(
      0, selected.placement, selected.instructionContext);
  require(value.has_value(),
          "published realization missing from correction domain");
  const SpatialCorrectionAction action{0, *value};

  SpatialPnrGenerationAccounting correctionWork;
  SpatialCorrectionRun run(0);
  require(take(run.start(learnedProblem,
                         canonicalSpatialWorkLedger(correctionWork))) ==
                  SpatialCorrectionStartKind::Ready &&
              run.anchors().size() == 1 && run.supports(action),
          "native correction did not enter the expected step support");
  loom::pnr::test::checkCorrectionObservation(run);
  const auto observedStart = buildCorrectionObservation(run);
  const auto candidates = buildCorrectionCandidateSet(observedStart, 0);
  require(llvm::all_of(candidates.features, [](const auto &features) {
            return llvm::all_of(llvm::ArrayRef(features).take_front(8),
                                [](float feature) { return feature == 0; });
          }), "graph boundaries entered producer or consumer features");
  const auto learnedRoot = take(run.captureCandidate());
  SpatialPnrGenerationAccounting externalWork;
  SpatialCorrectionRun external(0);
  requireSuccess(
      external.start(learnedRoot, canonicalSpatialWorkLedger(externalWork)));
  auto unsupported = external.step({1, 0});
  require(!unsupported, "unsupported anchor advanced correction");
  bool typedUnsupported = false;
  requireSuccess(llvm::handleErrors(
      unsupported.takeError(), [&](const SpatialUnsupportedCorrectionAction &) {
        typedUnsupported = true;
      }));
  require(typedUnsupported && externalWork.plannedCorrectionSteps == 0 &&
              !external.candidate().isComplete(),
          "unsupported anchor failure charged or changed correction");
  const auto committed = take(external.step(action));
  require(committed.outcome == SpatialCorrectionProbeOutcome::Committed &&
              committed.resolution == SpatialCorrectionResolution::Move &&
              committed.improving &&
              external.statistics().ending ==
                  SpatialCorrectionEnding::FirstFeasible,
          "placing the final anchor did not take FirstFeasible over StepLimit");
  requireSuccess(run.run([&](const SpatialCorrectionRun &) { return action; }));
  loom::pnr::test::checkCorrectionObservation(run);
  comparePartialState(run.candidate(), external.candidate());
  SpatialActionExecutorScratch coldExecutor;
  auto coldCandidate =
      take(coldExecutor.restoreCandidate(take(run.captureCandidate())));
  requireColdObjective(*coldCandidate, coldExecutor);
  require(
      run.objective().codes() == coldExecutor.currentObjective().codes() &&
          run.decisions() == llvm::ArrayRef(action) &&
          correctionWork.correctionSteps == 1 &&
          correctionWork.plannedCorrectionSteps == 1,
      "native external and decoded transitions disagree on objective or work");
  auto nativeHandoff = take(run.handoff());
  require(nativeHandoff &&
              nativeHandoff->kind == SpatialCorrectionHandoffKind::Feasible &&
              nativeHandoff->candidate->isComplete(),
          "FirstFeasible failed to select a complete, feasible incumbent");

  auto &limits = std::get<ResolvedPnrCorrectionPolicy>(
      std::get<ResolvedSpatialPnrSlotSearch>(search.searchMode));
  search.completionGoal = ResolvedPnrCompletionGoal::ExhaustConfiguredWork;
  limits.stepsPerAnchor = 4;
  const auto refusedProblem = freeze(learned, portClauses + tagEquality);
  SpatialPnrGenerationAccounting refusedWork;
  SpatialCorrectionRun refused(0);
  require(take(refused.start(refusedProblem,
                             canonicalSpatialWorkLedger(refusedWork))) ==
                  SpatialCorrectionStartKind::Ready &&
              refused.stepLimit() == 4,
          "step limit did not use anchor count");
  const auto beforeRefusal = take(refused.captureCandidate());
  require(take(refused.step(action)).outcome ==
                  SpatialCorrectionProbeOutcome::WorkLimit &&
              refused.statistics().ending ==
                  SpatialCorrectionEnding::NoProgressLimitReached &&
              refusedWork.correctionSteps == 1 &&
              refusedWork.plannedCorrectionSteps == 1 &&
              refused.decisions().size() == 1 && !take(refused.handoff()),
          "a probed refusal did not consume work or end without a handoff");
  auto refusedBaseline = take(coldExecutor.restoreCandidate(beforeRefusal));
  comparePartialState(refused.candidate(), *refusedBaseline);
  requireColdObjective(*refusedBaseline, coldExecutor);

  limits.stepsPerAnchor = 0;
  SpatialCorrectionRun stepLimited(0);
  require(take(stepLimited.start(freeze(learned, portClauses + tagEquality),
                                 {})) == SpatialCorrectionStartKind::Ready &&
              take(stepLimited.step(action)).outcome ==
                  SpatialCorrectionProbeOutcome::WorkLimit &&
              stepLimited.statistics().ending ==
                  SpatialCorrectionEnding::StepLimitReached,
          "NoProgress overlapped and displaced the StepLimit ending");

  SpatialPnrGenerationAccounting stoppedWork;
  bool stopBeforeScoring = false;
  ExecutionControlView stopControl(&stopBeforeScoring, [](const void *p) {
    return *static_cast<const bool *>(p);
  });
  SpatialCorrectionRun stopped(0);
  requireSuccess(stopped.start(
      learnedRoot, canonicalSpatialWorkLedger(stoppedWork), stopControl));
  stopBeforeScoring = true;
  requireSuccess(stopped.run([&](const SpatialCorrectionRun &) {
    fail("decoder called after the correction boundary requested stop");
    return action;
  }));
  require(stopped.interrupted() && stoppedWork.plannedCorrectionSteps == 0,
          "pre-scoring interruption planned a correction step");

  SpatialPnrGenerationAccounting inFlightWork;
  struct StopOnExpansion final {
    const SpatialPnrGenerationAccounting *work;
    bool scoringFinished = false;
  } stopOnExpansion{&inFlightWork};
  ExecutionControlView probeControl(&stopOnExpansion, [](const void *context) {
    const auto &stop = *static_cast<const StopOnExpansion *>(context);
    return stop.scoringFinished && stop.work->endpointExpansionSlots > 0;
  });
  SpatialCorrectionRun inFlight(0);
  requireSuccess(inFlight.start(
      learnedRoot, canonicalSpatialWorkLedger(inFlightWork), probeControl));
  requireSuccess(inFlight.run([&](const SpatialCorrectionRun &) {
    stopOnExpansion.scoringFinished = true;
    return action;
  }));
  auto originalRoot = take(coldExecutor.restoreCandidate(learnedRoot));
  comparePartialState(inFlight.candidate(), *originalRoot);
  require(inFlight.interrupted() && inFlight.decisions().empty() &&
              inFlightWork.plannedCorrectionSteps == 1 &&
              inFlightWork.correctionSteps == 0 &&
              inFlightWork.endpointExpansionSlots > 0,
          "interrupted binding probe retained a decision or lost live work");

  const std::string fixedPlacement =
      "mapping.constraint.domain_restriction projection(compute_placement) "
      "subject(#mapping.compute_realization_ref<" +
      std::to_string(tech.view().computeRealizations().front().entityId) +
      ">) admissible_domain([#mapping.fabric_fu_occurrence_ref<" +
      byteList(loom::fabric::canonicalFabricBytes(
          learnedProblem->realizations()
              .computePlacements()[selected.placement]
              .fu)) +
      ">])";
  SpatialCorrectionRun fixed(0);
  require(take(fixed.start(freeze(learned, portClauses + fixedPlacement),
                           {})) == SpatialCorrectionStartKind::Ready &&
              fixed.anchors().empty() &&
              fixed.statistics().ending == SpatialCorrectionEnding::NoAnchors &&
              take(fixed.handoff())->candidate->isComplete(),
          "NoAnchors did not hand off the complete canonical start");
  requireSuccess(fixed.run([&](const SpatialCorrectionRun &) {
    fail("NoAnchors invoked the decoder");
    return action;
  }));

  SpatialCorrectionRun unrouted(0);
  require(
      take(unrouted.start(freeze(learned), {})) ==
              SpatialCorrectionStartKind::Ready &&
          take(unrouted.step(action)).outcome ==
              SpatialCorrectionProbeOutcome::Committed &&
          unrouted.candidate().unroutedObligationCount() > 0,
      "retained incomplete routing did not reach a placement-complete state");
  loom::pnr::test::checkCorrectionObservation(fixed);
  const auto fixedObservation = buildCorrectionObservation(fixed);
  for (const auto &descriptor : mappingViolationDescriptors()) {
    const auto ordinal = static_cast<unsigned>(descriptor.kind);
    const auto value = take(
        spatialMappingViolationValue(fixed.candidate(), descriptor.kind));
    require(fixedObservation.global[2 * ordinal + 1] ==
                (value ? 1.0f : 0.0f),
            "NoAnchors violation fraction differs from its count");
  }
  require(fixedObservation.global[39] == 0.0f,
          "NoAnchors zero unplaced count must have zero fraction");
  loom::pnr::test::checkCorrectionObservation(unrouted);
  auto completeHandoff = take(unrouted.handoff());
  require(
      completeHandoff &&
          completeHandoff->kind == SpatialCorrectionHandoffKind::Complete &&
          completeHandoff->candidate->isComplete() &&
          completeHandoff->objective.codes() == unrouted.objective().codes(),
      "unrouted complete incumbent was lost or changed at ordinary handoff");
  comparePartialState(unrouted.candidate(), *completeHandoff->candidate);
  requireSuccess(completeHandoff->candidate->verify());

  const auto withInputs = [&](const FrozenSpatialPnrProblemHandle &frozen,
                              const auto &useInputs) {
    const auto timing =
        take(loom::fabric::projectNormalizedFabricPhysicalTimingProfile(
            fabric.view()));
    const auto schema = loom::mapping::mappingConstraintSetSchema;
    auto constraints = take(loom::mapping::importSpatialMappingConstraintSet(
        {schema.identity.str(), schema.version,
         frozen->constraintSetIdentity()},
        store));
    SpatialPnrGenerationInputs inputs{
        dataflow,         tech.view(),        fabric.view(), timing,
        frozen->config(), constraints.view(), store};
    inputs.candidateWorkerCount = 4;
    inputs.preparedActiveProblem = frozen;
    return useInputs(inputs);
  };
  const auto invoke = [&](const FrozenSpatialPnrProblemHandle &frozen,
                          const SpatialPnrCorrectionInputs &decisions,
                          std::optional<std::uint64_t> memory,
                          SpatialPathFinderSeedHandoffHandle seed =
                              nullptr) -> SpatialPnrGenerationOutcome {
    return withInputs(frozen, [&](SpatialPnrGenerationInputs &inputs) {
      inputs.executionBudget.memoryBytes = memory;
      inputs.correction = &decisions;
      inputs.preparedCanonicalSeed = std::move(seed);
      return generateSpatialMappings(inputs);
    });
  };

  auto tailConfig = learned;
  {
    auto &catalogs = tailConfig.dse.objectiveCatalogs;
    auto &selection = tailConfig.dse.spatialPnr.objectiveSelection;
    const auto mismatch = resolvedPnrViolationKindCount +
        static_cast<std::uint32_t>(MappingMeasureKind::OperandArrivalMismatchCycles);
    catalogs.weightedLevels = {{{{mismatch, 1}}}, {{{0, 1}, {1, 1}}}};
    catalogs.totalOrderings = {{{1, 0}}};
    selection = {0, 1};
  }
  const auto checkLengthening = [&](LengtheningFabric kind) {
    auto fixtureConfig = tailConfig;
    const auto tailFabric = buildLengtheningFabric(store, kind);
    const auto tailMapping = take(loom::mapping::importSpatialMapping(
        generateSpatialMapping(dataflow, tailFabric, resolved, store), store));
    const auto tailTech = take(loom::mapping::importTechMapping(
        {loom::mapping::mappingArtifactSchema.identity.str(),
         loom::mapping::mappingArtifactSchema.version,
         tailMapping.view().techMappingIdentity()},
        store));
    auto constraints =
        take(loom::mapping::finalizeEmptySpatialMappingConstraintSet(
            dataflow, tailTech.view(), tailFabric.view(), store));
    const auto timing =
        take(loom::fabric::projectNormalizedFabricPhysicalTimingProfile(
            tailFabric.view()));
    const auto timingRef =
        take(loom::fabric::publishFabricPhysicalTimingProfile(timing, store));
    if (kind == LengtheningFabric::IncumbentSequence) {
      llvm::erase(fixtureConfig.dse.spatialPnr.temporaryViolations.admitted,
                  ResolvedPnrViolationKind::UnroutedObligation);
      fixtureConfig.dse.spatialPnr.search.searchMode =
          ResolvedSpatialPnrSlotSearch{ResolvedPnrCorrectionPolicy{5, 0, 8}};
      const auto routed = take(freezeSpatialPnrProblem(
          dataflow, tailTech.view(), tailFabric.view(), timing,
          take(projectResolvedSpatialPnrConfigView(resolved)),
          constraints.view()));
      const auto seed =
          take(projectFinalizedSpatialMappingWarmSeed(tailMapping, routed));
      const auto published = take(seed.materializeCandidate());
      const auto endpoint = [&](PnrIndex option) -> const auto & {
        return routed->routing()
            .routingEndpoints()
                [routed->ports().attachmentOptions()[option].endpoint]
            .reference;
      };
      // Pin external attachments while keeping the corresponding inputs on each
      // PE.
      std::string clauses;
      const auto constrain = [&](const auto &transfer,
                                 llvm::ArrayRef<PnrIndex> options) {
        const auto &net =
            routed->transfers().logicalNets()[transfer.logicalNet];
        clauses += "mapping.constraint.domain_restriction "
                   "projection(spatial_transfer_attachment) "
                   "subject(#mapping.spatial_transfer_terminal<producer = "
                   "#mapping.graph_producer_endpoint_ref<" +
                   byteList(take(::dataflow::encodeDataflowReference(
                       dataflow.identity(), net.producer))) +
                   ">";
        std::visit(
            [&](const auto &terminal) {
              using Terminal = std::decay_t<decltype(terminal)>;
              if constexpr (std::is_same_v<Terminal,
                                           ::dataflow::GraphEgressTokenRef> ||
                            std::is_same_v<Terminal,
                                           ::dataflow::ActorTokenOperandRef>)
                clauses +=
                    ", consumer = #mapping.graph_consumer_endpoint_ref<" +
                    byteList(take(::dataflow::encodeDataflowReference(
                        dataflow.identity(),
                        ::dataflow::CanonicalGraphConsumerEndpointRef(
                            terminal)))) +
                    ">";
            },
            transfer.terminal);
        clauses += ">) admissible_domain([";
        llvm::raw_string_ostream output(clauses);
        llvm::interleaveComma(options, output, [&](PnrIndex option) {
          output << "#mapping.fabric_transport_endpoint_ref<"
                 << byteList(
                        loom::fabric::canonicalFabricBytes(endpoint(option)))
                 << ">";
        });
        output << "])\n";
      };
      for (const auto &[i, boundary] :
           llvm::enumerate(routed->ports().graphBoundaries()))
        constrain(boundary, std::array{published->graphBoundaryAttachment(i)});
      for (const auto &[i, port] :
           llvm::enumerate(routed->ports().portDemands())) {
        const auto ordinal = endpoint(published->portAttachment(i)).ordinal;
        llvm::SmallVector<PnrIndex> matching;
        for (PnrIndex option :
             routed->bindingRelations().portAttachmentChoices(i))
          if (endpoint(option).ordinal == ordinal)
            matching.push_back(option);
        constrain(port, matching);
      }
      const auto identity = [](const ArtifactIdentity &value) {
        return "#mapping.artifact_identity<" + byteList(value.bytes()) + ">";
      };
      auto module = mlir::parseSourceString<mlir::ModuleOp>(
          "module { mapping.constraints.spatial dataflow(" +
              identity(dataflow.identity()) + ") tech_mapping(" +
              identity(tailTech.view().identity()) + ") fabric(" +
              identity(tailFabric.view().identity()) + ") {\n" + clauses +
              "} }",
          &context);
      require(static_cast<bool>(module),
              "cannot parse incumbent fixture constraints");
      constraints = take(loom::mapping::finalizeSpatialMappingConstraintSet(
          *module->getOps<::mapping::ConstraintsSpatialOp>().begin(), dataflow,
          tailTech.view(), tailFabric.view(), store));
    }
    const auto tailProblem = take(freezeSpatialPnrProblem(
        dataflow, tailTech.view(), tailFabric.view(), timing,
        take(projectResolvedSpatialPnrConfigView(fixtureConfig)),
        constraints.view()));
    const auto ref =
        loom::pnr::test::correctionProblemRef(*tailProblem, timingRef);
    if (kind == LengtheningFabric::IncumbentSequence)
      loom::pnr::test::checkCorrectionEnvironmentIncumbent(
          resolved, fixtureConfig, ref, store);
    else
      loom::pnr::test::checkCorrectionEnvironmentTail(resolved, fixtureConfig,
                                                      ref, store);
    return constraints.reference();
  };
  const auto tailConstraints =
      checkLengthening(LengtheningFabric::TwoPlacements);
  checkLengthening(LengtheningFabric::IncumbentSequence);

  const auto exhaustive = freeze(learned, portClauses);
  const auto environmentTiming = take(
      loom::fabric::projectNormalizedFabricPhysicalTimingProfile(fabric.view()));
  const auto environmentTimingRef = take(
      loom::fabric::publishFabricPhysicalTimingProfile(environmentTiming, store));
  const auto environmentRefusal = freeze(learned, portClauses + tagEquality);
  const auto environmentFixed = freeze(learned, portClauses + fixedPlacement);
  const auto environmentUnconstrained = freeze(learned);
  loom::pnr::test::checkCorrectionEnvironmentRoots(
      resolved, learned, *exhaustive, *environmentRefusal,
      *environmentUnconstrained, *environmentFixed, environmentTimingRef,
      action, store);
  const auto &index = exhaustive->realizations();
  const auto choice = exhaustive->bindingRelations().computeChoices(0)[*value];
  const SpatialCorrectionTraceDecision decision{
      index.computeRealizations()[0].reference,
      SpatialCorrectionTraceComputeValue{
          index.computePlacements()[choice.placement].fu,
          index.computeInstructionContexts()[choice.instructionContext]}};
  SpatialPnrGenerationAccounting tailAccounting;
  require(tail.run(*nativeHandoff->candidate, 0, SpatialSlotHandoff::Ordinary,
                   tailAccounting)
                  .kind == SpatialRestartTailResult::Kind::Candidate,
          "fixture handoff did not independently pass the restart tail");
  const auto expected = withInputs(exhaustive, [&](const auto &inputs) {
    return take(finalizeSpatialMappingCandidate(
                    *nativeHandoff->candidate, inputs.dataflow,
                    inputs.techMapping, inputs.fabric, inputs.constraints,
                    store))
        .reference();
  });
  const auto traceFor = [&](const FrozenSpatialPnrProblemHandle &frozen,
                            SpatialCorrectionTraceOutcome outcome,
                            std::vector<ArtifactRootReference> candidates,
                            SpatialCorrectionEnding ending) {
    auto invocation =
        withInputs(frozen, describeSpatialCorrectionTraceInvocation);
    std::vector<SpatialCorrectionTraceSlot> slots;
    for (std::uint32_t ordinal = 0; ordinal < 4; ++ordinal)
      slots.push_back(
          {ordinal, {decision}, ending, SpatialCorrectionSlotStop::Completed});
    return SpatialCorrectionTrace{
        std::move(invocation),
        {"loom.model_parameter_bundle", {1, 0}, expected.artifact},
        outcome,
        std::move(candidates),
        std::move(slots)};
  };
  const auto recorded = [&](const SpatialCorrectionTrace &trace) {
    return SpatialPnrCorrectionInputs{
        std::nullopt,
        take(detail::publishSpatialCorrectionTrace(trace, store)),
        {}};
  };
  auto trace =
      traceFor(exhaustive, PnrGenerationTermination::FixedAttemptsCompleted,
               {expected}, SpatialCorrectionEnding::StepLimitReached);
  const auto recordedInputs = recorded(trace);
  auto bothInputs = recordedInputs;
  const loom::BlobStore unusedBlobs("unused");
  bothInputs.policyBundle.emplace(
      SpatialCorrectionPolicyInput{tailConstraints, std::cref(unusedBlobs)});
  const auto both = invoke(exhaustive, bothInputs, std::nullopt);
  const auto *badCardinality = std::get_if<InvalidSpatialPnrGeneration>(&both);
  require(badCardinality &&
              badCardinality->accounting == SpatialPnrGenerationAccounting{} &&
              llvm::StringRef(badCardinality->diagnostic)
                  .contains("requires one policy bundle or correction trace"),
          "learned correction admitted both inputs");
  const auto replayed = invoke(exhaustive, recordedInputs, std::nullopt);
  const auto *generated = std::get_if<GeneratedSpatialMappings>(&replayed);
  if (!generated) {
    std::visit(
        [](const auto &outcome) {
          using T = std::decay_t<decltype(outcome)>;
          if constexpr (std::is_same_v<T, InvalidSpatialPnrGeneration> ||
                        std::is_same_v<T, InternalSpatialPnrGeneration> ||
                        std::is_same_v<T, IncompleteSpatialPnrGeneration> ||
                        std::is_same_v<T, UnsupportedSpatialPnrGeneration>)
            llvm::errs() << outcome.diagnostic << '\n';
        },
        replayed);
    fail("correction handoff did not publish through builtin closure");
  }
  require(generated->candidates.size() == 1 &&
              generated->accounting.preparedSeeds == 4 &&
              generated->accounting.plannedSeedAttemptSlots == 4 &&
              generated->accounting.seedAttemptSlots == 4 &&
              generated->accounting.correctionSteps == 4 &&
              generated->accounting.plannedCorrectionSteps == 4 &&
              generated->accounting.initializerAssignmentAttempts == 0,
          "native correction restart used noncanonical seed or step work");
  const auto finalized = take(loom::mapping::importSpatialMapping(
      generated->candidates.front(), store));
  require(finalized.view().computeBindings().size() == 1,
          "correction did not publish an independently imported Mapping");

  const auto transferredSeed =
      invoke(exhaustive, recordedInputs, std::nullopt,
             std::make_shared<SpatialPathFinderSeedHandoff>());
  const auto *rejectedSeed =
      std::get_if<InvalidSpatialPnrGeneration>(&transferredSeed);
  require(rejectedSeed &&
              rejectedSeed->reason ==
                  InvalidSpatialPnrGenerationReason::FrozenInput &&
              rejectedSeed->accounting == SpatialPnrGenerationAccounting{} &&
              llvm::StringRef(rejectedSeed->diagnostic)
                  .contains("does not accept a transferred seed"),
          "learned correction admitted a transferred seed");
  const auto reserved = invoke(exhaustive, recordedInputs, 1);
  const auto *restoredMappings =
      std::get_if<GeneratedSpatialMappings>(&reserved);
  require(restoredMappings &&
              restoredMappings->candidates == generated->candidates &&
              restoredMappings->accounting == generated->accounting &&
              restoredMappings->termination == generated->termination,
          "worker reservation changed recorded-decision execution");
  auto sparse = trace;
  sparse.outcome = SpatialCorrectionTraceInterrupted{};
  sparse.slots.erase(sparse.slots.begin());
  const auto omitted = invoke(exhaustive, recorded(sparse), 1);
  const auto *remainingMappings =
      std::get_if<InterruptedSpatialPnrGeneration>(&omitted);
  require(remainingMappings &&
              remainingMappings->candidates == generated->candidates &&
              remainingMappings->accounting.seedAttemptSlots == 3 &&
              remainingMappings->accounting.correctionSteps == 3,
          "replay executed an omitted restart while resolving memory");

  auto outsideDomain = trace;
  ++std::get<loom::mapping::TechComputeRealizationRef>(
        outsideDomain.slots[0].decisions[0].anchor)
        .entity;
  const auto mismatched =
      invoke(exhaustive, recorded(outsideDomain), std::nullopt);
  const auto *invalid = std::get_if<InvalidSpatialPnrGeneration>(&mismatched);
  require(invalid &&
              invalid->reason ==
                  InvalidSpatialPnrGenerationReason::CorrectionTraceMismatch &&
              invalid->accounting.correctionSteps == 0,
          "replay executed work before validating the frozen anchors");

  const auto refusedTrace =
      traceFor(refusedProblem,
               IncompleteSpatialPnrGenerationReason::SemanticLimitReached, {},
               SpatialCorrectionEnding::NoProgressLimitReached);
  const auto noCompletion =
      invoke(refusedProblem, recorded(refusedTrace), std::nullopt);
  const auto *incomplete =
      std::get_if<IncompleteSpatialPnrGeneration>(&noCompletion);
  require(incomplete && incomplete->accounting.preparedSeeds == 0 &&
              incomplete->accounting.publicationSlots == 0 &&
              incomplete->accounting.correctionSteps == 4 &&
              incomplete->reason ==
                  IncompleteSpatialPnrGenerationReason::SemanticLimitReached,
          "no-completion correction improperly entered the restart tail");
  llvm::outs() << "native correction Mapping "
               << byteList(generated->candidates.front().artifact.bytes())
               << " with " << generated->accounting.correctionSteps
               << " steps\n";

  llvm::outs() << "partial Physical Tag Equal deferred then rejected\n";
  llvm::outs() << "partial candidate replay preserved routed boundary sink, "
               << pending << " pending sinks, and endpoint work\n";
}
