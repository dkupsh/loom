#include "SpatialPathFinderClosureTestSupport.h"

#include "ADG/Builder.h"
#include "Common/ArtifactStore.h"
#include "Common/ExecutionControl.h"
#include "Config/ResolvedConfig.h"
#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Dataflow/IR/DataflowReferenceCodec.h"
#include "Fabric/IR/OperationResourceContract.h"
#include "Mapping/Artifact/MappingArtifact.h"
#include "Mapping/IR/MappingOps.h"
#include "Mapping/Tech/TechMappingConfig.h"
#include "Mapping/Tech/TechMappingGenerator.h"
#include "PnR/MappingObjective.h"
#include "PnR/SpatialCandidateInitializer.h"
#include "PnR/SpatialPathFinderRouter.h"
#include "PnR/SpatialPnrProblem.h"
#include "PnR/SpatialRouteCostState.h"
#include "PnR/SpatialTagAssignment.h"
#include "SpatialCandidateSelectionTestSupport.h"
#include "TechMappingCandidateTestSupport.h"
#include "TemporalMappingFabricTestSupport.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace loom::test {
namespace {

[[noreturn]] void fail(const llvm::Twine &message) {
  llvm::errs() << "spatial PathFinder closure test: " << message << '\n';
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

void exerciseSpatialPathFinderRouteAlternatives(ArtifactStore &store,
                                                mlir::MLIRContext &context) {
  constexpr llvm::StringLiteral source = R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @sync(%start: none, %a: i32, %b: i32) -> (i32, i32)
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 2, 0, 0>} {
    %result:3 = dataflow.sync %start, %a, %b
        : (none, i32, i32) -> (none, i32, i32)
    dataflow.graph.return values(%result#1, %result#2 : i32, i32)
        streams() memories() complete(%result#0 : none)
  }
}
)mlir";
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  if (!module)
    fail("cannot parse the negotiated-route Dataflow");
  auto dataflowArtifact = take(dataflow::finalizeCanonicalDataflow(*module));
  take(dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  const auto &dataflow = dataflowArtifact.view();

  using namespace adg;
  const auto plain = take(PortType::bits(128));
  const auto tagged = take(PortType::taggedBits(128, 4));
  const std::vector<PortType> types(4, tagged);
  DesignBuilder builder(store);
  auto spatial =
      take(builder.createSpatialCore("route-alternatives", types, types));
  const auto oneToTwo = take(
      spatial.addSwitch({take(spatial.input(0))},
                        SwitchSpec::temporal({tagged}, {tagged, tagged},
                                             {{0}, {0}}, 2, std::nullopt)));
  const auto shortPath = take(spatial.addSwitch(
      {oneToTwo[0], take(spatial.input(1))},
      SwitchSpec::temporal({tagged, tagged}, {tagged}, {{0, 1}}, 1,
                           ::fabric::TemporalSwitchFixedPriority{{0, 1}})));
  const auto shortSplit = take(spatial.addSwitch(
      {shortPath[0]}, SwitchSpec::temporal({tagged}, {tagged, tagged},
                                           {{0}, {0}}, 2, std::nullopt)));
  auto delayed = oneToTwo[1];
  for (unsigned hop = 0; hop != 4; ++hop)
    delayed =
        take(spatial.addFifo(delayed, FifoSpec{tagged, 2, false, std::nullopt}))
            .value();
  for (unsigned hop = 0; hop != 2; ++hop)
    delayed = take(spatial.addSwitch(
        {delayed},
        SwitchSpec::temporal({tagged}, {tagged}, {{0}}, 1, std::nullopt)))[0];
  const auto longPath = take(spatial.addSwitch(
      {delayed, take(spatial.input(2))},
      SwitchSpec::temporal({tagged, tagged}, {tagged}, {{0, 1}}, 1,
                           ::fabric::TemporalSwitchFixedPriority{{0, 1}})));
  const auto longSplit = take(spatial.addSwitch(
      {longPath[0]}, SwitchSpec::temporal({tagged}, {tagged, tagged},
                                          {{0}, {0}}, 2, std::nullopt)));
  const auto joined = take(spatial.addSwitch(
      {shortSplit[0], longSplit[0]},
      SwitchSpec::temporal({tagged, tagged}, {tagged}, {{0, 1}}, 2,
                           ::fabric::TemporalSwitchFixedPriority{{0, 1}})));
  auto pe = take(spatial.addPe(
      {joined[0], shortSplit[1], longSplit[1], take(spatial.input(3))},
      PeSpec::temporal(
          std::vector<PortType>(4, plain), types,
          TemporalPeParameters{2, FuConfigurationMode::PerInstruction,
                               ::fabric::OperandBufferMode::PerInstruction, 2,
                               std::nullopt})));
  std::vector<PeValue> inputs;
  for (unsigned index = 0; index != 4; ++index)
    inputs.push_back(take(pe.input(index)));
  addTokenSyncFu(pe, inputs, plain,
                 ::fabric::oneCycleElasticOperationResourceContract());
  requireSuccess(pe.close());
  std::vector<SpatialValue> outputs;
  for (unsigned index = 0; index != 4; ++index)
    outputs.push_back(take(pe.output(index)));
  requireSuccess(spatial.close(outputs));
  const auto design = take(std::move(builder).finalize());
  const auto &fabric = design.roots().front().view();

  ResolvedConfig resolved = buildSpatialPnrTestResolvedConfig();
  resolved.dse.techMapping.candidatePublicationLimit = 1;
  resolved.dse.objectiveCatalogs.dimensions[2].source =
      ResolvedMappingMeasureObjectiveSource{static_cast<std::uint32_t>(
          pnr::MappingMeasureKind::OperandArrivalMismatchCycles)};
  auto &search = resolved.dse.spatialPnr.search;
  std::get<ResolvedPathFinderPolicy>(search.routing.negotiation) = {
      ResolvedPathFinderPriceKernel::Multiplicative, 1, {1, 1}, 1};
  const auto techConfig =
      take(mapping::projectResolvedTechMappingConfigView(resolved));
  const std::array covers = {dataflow.graphs().front().ref};
  const auto generated = mapping::generateTechMappings(
      {dataflow, covers, fabric, techConfig, store});
  const auto *techCandidates =
      std::get_if<mapping::GeneratedTechMappings>(&generated);
  if (!techCandidates || techCandidates->candidates.size() != 1)
    fail("negotiated-route fixture did not generate one TechMapping");
  const auto tech = take(
      mapping::importTechMapping(techCandidates->candidates.front(), store));
  const auto constraints = buildSpatialMappingConstraints(
      context, dataflow, tech.view(), fabric, store);
  const auto config = take(pnr::projectResolvedSpatialPnrConfigView(resolved));
  const auto problem = take(pnr::freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric, config, constraints.view()));
  auto candidate = take(pnr::createCanonicalSpatialCandidate(problem));
  pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*problem));
  auto move = take(candidate->beginMove(scratch));
  const auto endpoints = problem->routing().routingEndpoints();
  const auto options = problem->ports().attachmentOptions();
  const auto choose = [&](pnr::PnrIndex start, pnr::PnrIndex count,
                          std::uint64_t ordinal) {
    for (pnr::PnrIndex option = start; option != start + count; ++option)
      if (endpoints[options[option].endpoint].reference.ordinal == ordinal)
        return option;
    fail("negotiated-route fixture has no exact attachment " +
         llvm::Twine(ordinal));
  };
  for (auto [ordinal, demand] :
       llvm::enumerate(problem->ports().portDemands())) {
    const auto port = std::visit(
        [](const auto &terminal) { return terminal.ordinal; }, demand.terminal);
    const auto desired =
        port + (std::holds_alternative<::dataflow::ActorTokenResultRef>(
                    demand.terminal)
                    ? 4
                    : 0);
    const auto &domain =
        problem->ports().placementDomains()[demand.placementDomainOffset];
    requireSuccess(move.setPortAttachment(
        ordinal, choose(domain.attachmentOptionOffset,
                        domain.attachmentOptionCount, desired)));
  }
  std::array<pnr::PnrIndex, 3> ingressNets{};
  pnr::PnrIndex directOutputNet = pnr::getInvalidPnrIndex();
  for (auto [ordinal, boundary] :
       llvm::enumerate(problem->ports().graphBoundaries())) {
    std::uint64_t desired = 0;
    auto direction = fabric::FabricPortDirection::Input;
    if (const auto *ingress =
            std::get_if<::dataflow::GraphIngressTokenRef>(&boundary.terminal)) {
      if (const auto *value =
              std::get_if<::dataflow::GraphValueInputTokenRef>(ingress))
        desired = value->ordinal + 1;
      ingressNets[desired] = boundary.logicalNet;
    } else {
      direction = fabric::FabricPortDirection::Output;
      if (const auto *value = std::get_if<::dataflow::GraphValueOutputTokenRef>(
              &std::get<::dataflow::GraphEgressTokenRef>(boundary.terminal)))
        desired = value->ordinal + 1;
      if (desired == 1)
        directOutputNet = boundary.logicalNet;
    }
    requireSuccess(move.setGraphBoundaryAttachment(
        ordinal, take(moduleBoundaryAttachmentOption(fabric, *problem, boundary,
                                                     direction, desired))));
  }
  if (!take(move.close()))
    fail("negotiated-route fixture selected cyclic bindings");
  requireSuccess(move.commit());
  using Requirement = pnr::SpatialRoutingClosureRequirement;
  using Failure = pnr::SpatialPathFinderClosureFailure;
  constexpr std::uint64_t endpointLimit = 10000;
  const auto requireFailure =
      [](llvm::Expected<pnr::SpatialPathFinderClosureResult> result,
         Failure::Kind expected) {
        if (result)
          fail("negotiated routing unexpectedly closed");
        llvm::handleAllErrors(result.takeError(), [&](const Failure &failure) {
          if (failure.kind() != expected)
            fail("negotiated routing returned the wrong typed outcome");
        });
      };
  const pnr::SpatialCandidateInitialization unrouted{
      candidate->computeBindingSelections(),
      {},
      candidate->portAttachmentSelections(),
      candidate->graphBoundaryAttachmentSelections(),
      {},
      {},
      {},
      {},
      {}};
  // The ingress uses switch resource states, while the graph result reaches
  // its boundary by a direct connection with no route resource states. Both
  // searches can succeed under Equal's subset filter. The whole routing move
  // must still report the unequal selections as a non-closure and roll back.
  {
    const auto &canonical = constraints.canonicalBytes().bytes();
    std::string text = "module {\n";
    text.append(reinterpret_cast<const char *>(canonical.data()),
                canonical.size());
    text += "}\n";
    auto assembly = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
    if (!assembly || directOutputNet == pnr::getInvalidPnrIndex())
      fail("route-relation fixture lost its constraints or direct output");
    auto root = *assembly->getOps<::mapping::ConstraintsSpatialOp>().begin();
    mlir::OpBuilder builder(&context);
    builder.setInsertionPointToEnd(&root.getBody().front());
    const auto producer = [&](pnr::PnrIndex net) {
      const auto bytes = take(dataflow::encodeDataflowReference(
          dataflow.identity(),
          tech.view().residualLogicalNets()[net].producer));
      return ::mapping::GraphProducerEndpointRefAttr::get(
          &context, builder.getDenseI8ArrayAttr(
                        std::vector<std::int8_t>(bytes.begin(), bytes.end())));
    };
    ::mapping::ConstraintEqualOp::create(
        builder, root.getLoc(),
        ::mapping::SpatialConstraintProjectionKeyAttr::get(
            &context,
            static_cast<std::uint32_t>(::mapping::SpatialConstraintProjection::
                                           NetTraversalResourceStates)),
        builder.getArrayAttr(
            {producer(ingressNets[0]), producer(directOutputNet)}));
    const auto equalConstraints =
        take(mapping::finalizeSpatialMappingConstraintSet(
            root, dataflow, tech.view(), fabric, store));
    auto equalProblem = take(pnr::freezeSpatialPnrProblem(
        dataflow, tech.view(), fabric, config, equalConstraints.view()));
    auto start =
        take(pnr::SpatialCandidateState::create(equalProblem, unrouted));
    pnr::SpatialCandidateScratch equalScratch;
    requireSuccess(equalScratch.prepare(*equalProblem));
    auto costs = take(pnr::SpatialRouteCostState::create(*start));
    pnr::SpatialPathFinderRouterScratch router;
    requireSuccess(router.prepare(*equalProblem));
    std::vector<pnr::RouteCost> priorities(
        equalProblem->transfers().logicalNets().size(), 0);
    priorities[ingressNets[0]] = 1;
    auto result = router.routeToClosure(*start, equalScratch, costs,
                                        {endpointLimit, 1, 1, 1}, priorities,
                                        Requirement::PolicyAdmittedTemporary);
    if (result)
      fail("route close admitted unequal selected resource states");
    requireSuccess(llvm::handleErrors(result.takeError(), [](const Failure
                                                                 &failure) {
      if (failure.kind() != Failure::Kind::NonClosure ||
          !llvm::StringRef(failure.message()).contains("Equal"))
        fail("route relation mismatch did not produce a typed non-closure: " +
             failure.message());
    }));
    if (!start->routeTree(ingressNets[0]).isUnrouted() ||
        !start->routeTree(directOutputNet).isUnrouted())
      fail("route relation mismatch retained provisional routes");
    requireSuccess(start->verify());
  }
  const auto makeStart = [&] {
    auto start = take(pnr::SpatialCandidateState::create(problem, unrouted));
    auto costs = take(pnr::SpatialRouteCostState::create(*start));
    pnr::SpatialPathFinderRouterScratch router;
    requireSuccess(router.prepare(*problem));
    const auto routed = take(
        router.routeToClosure(*start, scratch, costs, {endpointLimit, 1, 1, 1},
                              {}, Requirement::PolicyAdmittedTemporary));
    if (routed.capacityClosed || start->tagResidentCapacityOveruse() != 1)
      fail("negotiated-route start lost its shared short-path row");
    return start;
  };
  struct Projection final {
    dse::ObjectiveVector objective;
    std::vector<std::vector<std::pair<pnr::PnrIndex, pnr::PnrIndex>>> routes;
  };
  const auto snapshot = [&](const pnr::SpatialCandidateState &state,
                            dse::ObjectiveVector objective) {
    Projection projection{std::move(objective), {}};
    for (pnr::PnrIndex net = 0;
         net != problem->transfers().logicalNets().size(); ++net) {
      auto &nodes = projection.routes.emplace_back();
      for (const auto &node : state.routeTree(net).nodeStorage())
        if (node.isActive())
          nodes.emplace_back(node.endpoint, node.parentArc);
      llvm::sort(nodes);
    }
    return projection;
  };
  const auto runSearch = [&](pnr::SpatialPathFinderRoutingLimits limits,
                             std::optional<std::uint64_t> stopAfter) {
    auto start = makeStart();
    auto costs = take(pnr::SpatialRouteCostState::create(*start));
    // Price the shared short path enough for the first negotiated sweep to
    // choose the long path. Later sweeps negotiate both pressures normally.
    for (unsigned advance = 0; advance != 3; ++advance)
      requireSuccess(costs.advancePathFinderIteration());
    struct IterationWork final {
      std::uint64_t stopAfter;
      std::uint64_t planned = 0;
      std::uint64_t consumed = 0;
    } work{stopAfter.value_or(std::numeric_limits<std::uint64_t>::max())};
    std::array<pnr::SpatialPnrWorkCounterRef, pnr::spatialPnrWorkKindCount>
        counters{};
    counters[static_cast<std::size_t>(
        pnr::SpatialPnrWorkKind::NegotiationIteration)] = {&work.planned,
                                                           &work.consumed};
    pnr::SpatialPathFinderRouterScratch router;
    requireSuccess(router.prepare(
        *problem, pnr::SpatialPnrWorkLedgerView(counters),
        ExecutionControlView{&work, [](const void *context) {
                               const auto &work =
                                   *static_cast<const IterationWork *>(context);
                               return work.consumed == work.stopAfter;
                             }}));
    auto move = take(start->beginMove(scratch));
    auto result =
        router.routeToClosureInMove(move, *start, costs, limits, {}, {},
                                    Requirement::PolicyAdmittedTemporary);
    if (stopAfter) {
      requireFailure(std::move(result), Failure::Kind::Interrupted);
      pnr::SpatialTagAssignmentSummary tags;
      const auto routed = take(move.projectCurrentRoutes(tags));
      auto projection = snapshot(
          *start, take(problem->objectiveProgram().evaluateSpatialProjection(
                      *start, routed)));
      if (work.planned != *stopAfter || work.consumed != *stopAfter)
        fail("interrupting a Search prefix changed its completed work");
      move.rollback();
      return projection;
    }
    const auto restored = take(std::move(result));
    if (restored.capacityClosed || restored.completedIterations != 3 ||
        work.planned != 3 || work.consumed != 3)
      fail("Search restoration changed its negotiated work");
    if (!take(move.close()))
      fail("Search restored a cyclic projection");
    requireSuccess(move.commit());
    requireSuccess(start->verify());
    return snapshot(*start, take(problem->objectiveProgram().evaluate(*start)));
  };
  const pnr::SpatialPathFinderRoutingLimits prefix{endpointLimit, 4, 4, 1};
  const auto first = runSearch(prefix, 1);
  const auto best = runSearch(prefix, 2);
  const auto terminal = runSearch(prefix, 3);
  const auto &objective = problem->objectiveProgram();
  if (best.routes == first.routes || best.routes == terminal.routes ||
      take(objective.compareSelectedRank(best.objective, {}, first.objective,
                                         {})) >= 0 ||
      take(objective.compareSelectedRank(best.objective, {}, terminal.objective,
                                         {})) >= 0)
    fail("negotiated Search fixture lost its later, strictly better route");
  for (const auto limits :
       {pnr::SpatialPathFinderRoutingLimits{endpointLimit, 4, 1, 1},
        pnr::SpatialPathFinderRoutingLimits{endpointLimit, 3, 3, 1}}) {
    const auto restored = runSearch(limits, std::nullopt);
    if (restored.routes != best.routes ||
        restored.objective.codes() != best.objective.codes())
      fail("Search did not restore the exact best routes and objective");
  }

  auto regional = makeStart();
  auto regionalCosts = take(pnr::SpatialRouteCostState::create(*regional));
  std::uint64_t planned = 0;
  std::uint64_t consumed = 0;
  std::array<pnr::SpatialPnrWorkCounterRef, pnr::spatialPnrWorkKindCount>
      counters{};
  counters[static_cast<std::size_t>(
      pnr::SpatialPnrWorkKind::NegotiationIteration)] = {&planned, &consumed};
  pnr::SpatialPathFinderRouterScratch router;
  requireSuccess(
      router.prepare(*problem, pnr::SpatialPnrWorkLedgerView(counters)));
  auto regionalMove = take(regional->beginMove(scratch));
  std::array region{ingressNets[0], ingressNets[1]};
  llvm::sort(region);
  requireFailure(router.routeToClosureInMove(regionalMove, *regional,
                                             regionalCosts,
                                             {endpointLimit, 6, 4, 2}, region,
                                             {}, Requirement::ExactRegional, 3),
                 Failure::Kind::NonClosure);
  if (router.regionalLogicalNetCount() != 3 || planned != 6 || consumed != 6 ||
      router.negotiationIterationCount() != 6)
    fail("regional expansion retained the previous trend or reset the budget");
  regionalMove.rollback();
  requireSuccess(regional->verify());
}

} // namespace loom::test
