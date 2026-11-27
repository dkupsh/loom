#include "SystemCandidateFixture.h"

#include "ADG/Builtin.h"
#include "Config/ResolvedConfig.h"
#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Fabric/Artifact/FabricSystemRootView.h"
#include "Fabric/IR/OperationResourceContract.h"
#include "Mapping/Artifact/MappingConstraintSet.h"
#include "Mapping/Artifact/SystemMappingConstraintSet.h"
#include "PnR/MappingObjective.h"
#include "PnR/SpatialMappingWarmSeed.h"
#include "PnR/SpatialOperandArrival.h"
#include "PnR/SpatialRecurrenceTimingInternal.h"
#include "PnR/System/SystemPnrGenerator.h"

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
}
