#include "SpatialRouteVerificationTestSupport.h"

#include "ADG/Builder.h"
#include "Fabric/IR/OperationResourceContract.h"
#include "Fabric/Identity/FabricPhysicalTiming.h"
#include "Fabric/Identity/FabricRefBytes.h"
#include "Mapping/Artifact/RouteTreeVerification.h"
#include "Mapping/Artifact/SpatialRouteStreamVerification.h"
#include "Mapping/Tech/TechMappingGenerator.h"
#include "PnR/SpatialActionExecutor.h"
#include "PnR/SpatialCandidateInitializer.h"
#include "PnR/SpatialCorrectionStart.h"
#include "PnR/SpatialExactRepair.h"
#include "PnR/SpatialGlobalRoutingClosure.h"
#include "PnR/SpatialMappingMaterializer.h"
#include "PnR/SpatialPnrGenerator.h"
#include "SpatialCandidateSelectionTestSupport.h"
#include "SpatialRuntimeCounterexampleExactRepairTestSupport.h"
#include "TechMappingCandidateTestSupport.h"
#include "TemporalMappingFabricTestSupport.h"

#include "mlir/IR/Builders.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#include <optional>
#include <utility>

namespace {

[[noreturn]] void fail(llvm::StringRef message) {
  llvm::errs() << "spatial route verification test: " << message << '\n';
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

enum class SharedStreamFixture { SplitBoundary, SpatialPeIngress };

void requireStreamRejection(llvm::Error error, SharedStreamFixture fixture) {
  if (!error)
    fail("accepted distinct logical nets on a shared physical stream");
  if (fixture == SharedStreamFixture::SplitBoundary) {
    requireSuccess(llvm::handleErrors(
        std::move(error),
        [](const loom::mapping::SplitBoundaryStreamConflict &) {}));
  } else {
    requireSuccess(llvm::handleErrors(
        std::move(error),
        [](const loom::mapping::SpatialPeIngressStreamConflict &) {}));
  }
}

void requireTransitionFailure(
    llvm::Error error, loom::pnr::SpatialActionTransitionFailureKind kind,
    llvm::StringRef context) {
  if (!error)
    fail(context);
  requireSuccess(llvm::handleErrors(
      std::move(error),
      [&](const loom::pnr::SpatialActionTransitionFailure &failure) {
        if (failure.kind() != kind)
          fail(context);
      }));
}

/// Two tagged graph inputs merge in one Temporal switch output, so the two
/// nets always carry distinct Physical Tags, ahead of a t2s.
///
/// With a split t2s, each output feeds a FIFO and then a Spatial switch that
/// reaches PE inputs `j` and `j + 2`. A strict FIFO cannot carry two nets, so
/// without a bypass every mapping either shares a FIFO or delivers distinct
/// nets on opposite split outputs. Each entry of `bypassedInputs` forks the
/// merged stream into its own longer drop-tag path to the Spatial switch that
/// reaches that PE input, and to that PE input only, so whichever net attaches
/// there can leave the split to another net. With `directUpperInputs`, each
/// split FIFO instead feeds PE input `j` alone, and PE inputs 2 and 3 take
/// untagged graph inputs that no tagged net reaches.
///
/// The drop-tag form instead forks the merged stream into two drop-tag t2s,
/// one each for PE inputs 0 and 1; the other PE inputs take untagged graph
/// inputs.
loom::fabric::FinalizedFabricRoot
buildSharedStreamFabric(const loom::ArtifactStore &store,
                        SharedStreamFixture fixture,
                        llvm::ArrayRef<unsigned> bypassedInputs = {},
                        bool directUpperInputs = false) {
  using namespace loom::adg;
  const auto bits = take(PortType::bits(128));
  const auto tagged = take(PortType::taggedBits(128, 128));
  const std::vector<PortType> peTypes(4, bits);
  const bool split = fixture == SharedStreamFixture::SplitBoundary;
  if (directUpperInputs && (!split || !bypassedInputs.empty()))
    fail("direct upper PE inputs need a split t2s without a bypass");
  std::vector<PortType> moduleInputs(2, tagged);
  if (!split || directUpperInputs)
    moduleInputs.insert(moduleInputs.end(), peTypes.size() - 2, bits);
  DesignBuilder design(store);
  auto core =
      take(design.createSpatialCore("shared-stream", moduleInputs, peTypes));
  auto merged = take(core.addSwitch(
      {take(core.input(0)), take(core.input(1))},
      SwitchSpec::temporal({tagged, tagged}, {tagged}, {{0, 1}}, 2,
                           ::fabric::TemporalSwitchFixedPriority{{0, 1}})));
  const std::size_t forkWidth = split ? 1 + bypassedInputs.size() : 2;
  if (forkWidth != 1)
    merged = take(core.addSwitch(
        {merged[0]},
        SwitchSpec::temporal({tagged}, std::vector<PortType>(forkWidth, tagged),
                             std::vector<std::vector<std::uint32_t>>(
                                 forkWidth, std::vector<std::uint32_t>{0}),
                             2, std::nullopt)));
  std::vector<SpatialValue> bypasses;
  for (std::size_t path = 0; path != bypassedInputs.size(); ++path) {
    auto bypassed = take(core.addBoundary({merged[1 + path]},
                                          BoundarySpec::t2s(tagged, {bits})))
                        .front();
    // Long enough that a net prefers a shared split FIFO in its first sweep.
    for (unsigned stage = 0; stage != 8; ++stage)
      bypassed =
          take(core.addFifo(bypassed, FifoSpec{bits, 2, false, std::nullopt}))
              .value();
    bypasses.push_back(bypassed);
  }
  std::vector<SpatialValue> peInputs(peTypes.size());
  if (split) {
    auto untagged = take(
        core.addBoundary({merged[0]}, BoundarySpec::t2s(tagged, {bits, bits})));
    for (unsigned leg = 0; leg != 2; ++leg) {
      std::vector<SpatialValue> switchInputs{
          take(core.addFifo(untagged[leg],
                            FifoSpec{bits, 2, false, std::nullopt}))
              .value()};
      if (directUpperInputs) {
        peInputs[leg] = switchInputs.front();
        peInputs[leg + 2] = take(core.input(leg + 2));
        continue;
      }
      std::vector<std::vector<std::uint32_t>> switchSources(2, {0});
      for (auto [path, input] : llvm::enumerate(bypassedInputs)) {
        if (input % 2 != leg)
          continue;
        switchSources[input / 2].push_back(switchInputs.size());
        switchInputs.push_back(bypasses[path]);
      }
      auto fanout = take(core.addSwitch(
          switchInputs,
          SwitchSpec::spatial(std::vector<PortType>(switchInputs.size(), bits),
                              {bits, bits}, switchSources)));
      peInputs[leg] = fanout[0];
      peInputs[leg + 2] = fanout[1];
    }
  } else {
    for (unsigned output = 0; output != 2; ++output) {
      peInputs[output] =
          take(core.addBoundary({merged[output]},
                                BoundarySpec::t2s(tagged, {bits})))
              .front();
      peInputs[output + 2] = take(core.input(output + 2));
    }
  }
  auto pe = take(core.addPe(peInputs, PeSpec::spatial(peTypes, peTypes)));
  std::vector<PeValue> fuInputs;
  for (std::size_t input = 0; input < peTypes.size(); ++input)
    fuInputs.push_back(take(pe.input(input)));
  loom::test::addTokenSyncFu(
      pe, fuInputs, bits, ::fabric::oneCycleElasticOperationResourceContract());
  requireSuccess(pe.close());
  std::vector<SpatialValue> outputs;
  for (std::size_t output = 0; output < peTypes.size(); ++output)
    outputs.push_back(take(pe.output(output)));
  requireSuccess(core.close(outputs));
  return take(std::move(design).finalize()).roots().front();
}

struct SharedStreamProblem {
  explicit SharedStreamProblem(loom::fabric::FinalizedFabricRoot fabric)
      : fabric(std::move(fabric)) {}

  loom::fabric::FinalizedFabricRoot fabric;
  std::optional<loom::mapping::FinalizedTechMapping> tech;
  std::optional<loom::mapping::FinalizedSpatialMappingConstraintSet>
      constraints;
  loom::pnr::FrozenSpatialPnrProblemHandle problem;
};

std::unique_ptr<SharedStreamProblem>
freezeSharedStream(mlir::MLIRContext &context,
                   const ::dataflow::CanonicalDataflowProgramView &dataflow,
                   const loom::ArtifactStore &store,
                   loom::fabric::FinalizedFabricRoot fabricRoot) {
  auto fixture = std::make_unique<SharedStreamProblem>(std::move(fabricRoot));
  const auto &fabric = fixture->fabric.view();
  auto config = loom::test::buildSpatialPnrTestResolvedConfig();
  config.dse.techMapping.candidatePublicationLimit = 1;
  const auto techConfig =
      take(loom::mapping::projectResolvedTechMappingConfigView(config));
  const std::array graphs{dataflow.graphs().front().ref};
  const auto generated = loom::mapping::generateTechMappings(
      {dataflow, graphs, fabric, techConfig, store});
  const auto *techCandidates =
      std::get_if<loom::mapping::GeneratedTechMappings>(&generated);
  if (!techCandidates || techCandidates->candidates.size() != 1)
    fail("stream fixture did not produce one TechMapping");
  fixture->tech.emplace(take(loom::mapping::importTechMapping(
      techCandidates->candidates.front(), store)));
  fixture->constraints.emplace(loom::test::buildSpatialMappingConstraints(
      context, dataflow, fixture->tech->view(), fabric, store));
  const auto pnrConfig =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(config));
  fixture->problem = take(loom::pnr::freezeSpatialPnrProblem(
      dataflow, fixture->tech->view(), fabric, pnrConfig,
      fixture->constraints->view()));
  return fixture;
}

/// The attachment option of `demand` that enters its PE through `port`.
loom::pnr::PnrIndex
peIngressOption(const loom::pnr::FrozenSpatialPnrProblem &problem,
                loom::pnr::PnrIndex demand, loom::fabric::FabricOrdinal port) {
  const auto &record = problem.ports().portDemands()[demand];
  const auto &domain =
      problem.ports().placementDomains()[record.placementDomainOffset];
  const auto options = problem.ports().attachmentOptions().slice(
      domain.attachmentOptionOffset, domain.attachmentOptionCount);
  const auto choice = llvm::find_if(options, [&](const auto &option) {
    return problem.routing()
               .routingEndpoints()[option.endpoint]
               .reference.ordinal == port;
  });
  if (choice == options.end())
    fail("stream fixture lost its exact PE ingress");
  return domain.attachmentOptionOffset + (choice - options.begin());
}

/// Operand demands of the token-sync actor in operand order.
std::vector<loom::pnr::PnrIndex>
operandDemands(const loom::pnr::FrozenSpatialPnrProblem &problem) {
  std::vector<std::pair<std::uint64_t, loom::pnr::PnrIndex>> operands;
  for (auto [ordinal, demand] : llvm::enumerate(problem.ports().portDemands()))
    if (const auto *operand =
            std::get_if<::dataflow::ActorTokenOperandRef>(&demand.terminal))
      operands.emplace_back(operand->ordinal,
                            static_cast<loom::pnr::PnrIndex>(ordinal));
  llvm::sort(operands);
  std::vector<loom::pnr::PnrIndex> demands;
  for (const auto &operand : operands)
    demands.push_back(operand.second);
  return demands;
}

/// Attaches operand `i` to PE input `ports[i]` with distinct graph inputs
/// that reach PE inputs `reachablePorts`, then closes and commits the move.
void attachOperands(
    loom::pnr::SpatialCandidateState &candidate,
    loom::pnr::SpatialCandidateScratch &scratch,
    llvm::ArrayRef<loom::fabric::FabricOrdinal> ports,
    llvm::ArrayRef<loom::fabric::FabricOrdinal> reachablePorts) {
  const auto &problem = candidate.problem();
  const auto demands = operandDemands(problem);
  if (demands.size() != ports.size() || demands.size() != reachablePorts.size())
    fail("stream fixture lost one of its operand demands");
  auto reachable = llvm::to_vector(candidate.portAttachmentSelections());
  auto move = take(candidate.beginMove(scratch));
  for (unsigned operand = 0; operand != demands.size(); ++operand) {
    reachable[demands[operand]] =
        peIngressOption(problem, demands[operand], reachablePorts[operand]);
    requireSuccess(move.setPortAttachment(
        demands[operand],
        peIngressOption(problem, demands[operand], ports[operand])));
  }
  requireSuccess(loom::test::selectReachableGraphBoundaries(candidate, move,
                                                            reachable, true));
  if (!take(move.close()))
    fail("stream fixture attachment closes a handshake cycle");
  requireSuccess(move.commit());
}

/// Shortest frozen traversal path from endpoint `from` to endpoint `to`.
std::vector<loom::pnr::PnrIndex>
traversalPath(const loom::pnr::FrozenSpatialRoutingGraph &routing,
              loom::pnr::PnrIndex from, loom::pnr::PnrIndex to) {
  const auto invalid = loom::pnr::getInvalidPnrIndex();
  std::vector<loom::pnr::PnrIndex> reachedBy(routing.routingEndpoints().size(),
                                             invalid);
  std::vector<std::uint8_t> visited(reachedBy.size(), 0);
  std::vector<loom::pnr::PnrIndex> worklist{from};
  visited[from] = 1;
  for (std::size_t cursor = 0; cursor < worklist.size() && !visited[to];
       ++cursor) {
    const auto offsets = routing.adjacencyOffsets();
    for (auto arc = offsets[worklist[cursor]];
         arc != offsets[worklist[cursor] + 1]; ++arc) {
      const auto next = routing.routingArcs()[arc].target;
      if (visited[next])
        continue;
      visited[next] = 1;
      reachedBy[next] = arc;
      worklist.push_back(next);
    }
  }
  if (!visited[to])
    fail("stream fixture has no Fabric path for a rerouted net");
  std::vector<loom::pnr::PnrIndex> path;
  for (auto endpoint = to; endpoint != from;
       endpoint = routing.arcSources()[reachedBy[endpoint]])
    path.push_back(routing.routingArcs()[reachedBy[endpoint]].traversal);
  std::reverse(path.begin(), path.end());
  return path;
}

/// The traversal of the split t2s that publishes `output`.
loom::pnr::PnrIndex
splitOutputTraversal(const loom::pnr::FrozenSpatialRoutingGraph &routing,
                     loom::fabric::FabricOrdinal output) {
  const auto boundary = [&](loom::pnr::PnrIndex traversal) {
    return std::get_if<loom::fabric::FabricBoundaryTraversalPayload>(
        &routing.traversals()[traversal].reference.payload);
  };
  const auto traversals = llvm::seq<loom::pnr::PnrIndex>(
      0, static_cast<loom::pnr::PnrIndex>(routing.traversals().size()));
  // Only the split form publishes a second output.
  const auto peer = llvm::find_if(traversals, [&](auto traversal) {
    return boundary(traversal) && boundary(traversal)->output == 1;
  });
  const auto found = llvm::find_if(traversals, [&](auto traversal) {
    return peer != traversals.end() && boundary(traversal) &&
           boundary(traversal)->owner == boundary(*peer)->owner &&
           boundary(traversal)->output == output;
  });
  if (found == traversals.end())
    fail("stream fixture lost its split t2s output");
  return *found;
}

/// Rewrites the RouteTree of `logicalNet` in a finalized SpatialMapping to
/// follow `path` from its root to its only sink, and imports it strictly.
/// Everything else, including every ResourceUse, is the finalized content.
llvm::Expected<loom::mapping::FinalizedSpatialMapping>
importRerouted(mlir::MLIRContext &context, const loom::ArtifactStore &store,
               const loom::mapping::FinalizedSpatialMapping &mapping,
               const loom::pnr::FrozenSpatialRoutingGraph &routing,
               loom::pnr::PnrIndex logicalNet,
               llvm::ArrayRef<loom::pnr::PnrIndex> path) {
  const auto &bytes = mapping.canonicalBytes().bytes();
  std::string text = "module {\n";
  text.append(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  text += "}\n";
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module)
    fail("cannot parse the finalized stream fixture");
  auto root = *module->getOps<::mapping::SpatialOp>().begin();
  auto route = *std::next(
      root.getBody().front().getOps<::mapping::RouteTreeOp>().begin(),
      logicalNet);
  auto &body = route.getBody().front();
  auto sinks = llvm::to_vector(body.getOps<::mapping::RouteSinkOp>());
  if (sinks.size() != 1)
    fail("rerouted stream fixture net does not have one sink");
  for (auto node :
       llvm::make_early_inc_range(body.getOps<::mapping::RouteNodeOp>()))
    if (node.getNodeOrdinal() != 0)
      node.erase();
  mlir::OpBuilder builder(sinks.front());
  for (auto [ordinal, traversal] : llvm::enumerate(path)) {
    const auto reference = loom::fabric::canonicalFabricBytes(
        routing.traversals()[traversal].reference);
    ::mapping::RouteNodeOp::create(
        builder, route.getLoc(), ordinal + 1,
        builder.getI64IntegerAttr(ordinal),
        ::mapping::FabricPhysicalTraversalRefAttr::get(
            &context, mlir::DenseI8ArrayAttr::get(
                          &context, std::vector<std::int8_t>(reference.begin(),
                                                             reference.end()))),
        builder.getArrayAttr({}));
  }
  sinks.front().setNodeOrdinal(path.size());
  const auto &schema = loom::mapping::mappingArtifactSchema;
  const auto identity = take(store.put(
      schema, take(loom::mapping::writeCanonicalSpatialMappingAssembly(root))));
  return loom::mapping::importSpatialMapping(
      {schema.identity.str(), schema.version, identity}, store);
}

loom::pnr::SpatialPnrGenerationOutcome generateSharedStreamMappings(
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const SharedStreamProblem &fixture, const loom::ArtifactStore &store) {
  auto resolved = loom::test::buildSpatialPnrTestResolvedConfig();
  auto &search = resolved.dse.spatialPnr.search;
  search.annealingSearch().actionProposal = {0, 1, 0};
  search.annealingSearch().annealing.calibrationProposalCount = 1;
  search.annealingSearch().annealing.fallbackTemperature = 1;
  search.annealingSearch().annealing.minimumTemperature = 1;
  search.annealingSearch().annealing.coolingRatio = {1, 2};
  search.annealingSearch().annealing.proposalsPerLevelBase = 1;
  search.annealingSearch().annealing.proposalsPerMovableDecision = 0;
  search.exactRepair = {loom::ResolvedPnrExactRepairKind::Disabled, 0, 0};
  const auto config =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(resolved));
  const auto timing =
      take(loom::fabric::projectNormalizedFabricPhysicalTimingProfile(
          fixture.fabric.view()));
  return loom::pnr::generateSpatialMappings(
      {dataflow, fixture.tech->view(), fixture.fabric.view(), timing, config,
       fixture.constraints->view(), store});
}

void exerciseSequentialOrderDependence(
    loom::pnr::SpatialCandidateState &candidate,
    loom::pnr::SpatialCandidateScratch &scratch, unsigned flexibleOperand) {
  using namespace loom::pnr;
  const auto &problem = candidate.problem();
  const auto demands = operandDemands(problem);
  const auto request = [&](unsigned operand) {
    return SpatialSequentialRouteRequest{
        problem.ports().portDemands()[demands[operand]].logicalNet,
        SpatialSequentialWholeNet{},
        {},
        {}};
  };
  const auto flexible = request(flexibleOperand);
  const auto forced = request(1 - flexibleOperand);
  if (flexible.logicalNet >= forced.logicalNet)
    fail("order fixture must give the flexible net the first canonical key");
  const std::array requests{forced, flexible};
  const auto snapshot = [&] {
    std::vector<std::uint8_t> bytes;
    take(candidate.snapshot()).encode(bytes);
    return bytes;
  };

  SpatialPathFinderRouterScratch router;
  requireSuccess(router.prepare(problem));
  auto costs = take(SpatialRouteCostState::create(candidate));
  const auto before = snapshot();
  const auto limit =
      problem.config().policy().search.routing.endpointExpansionLimit;
  auto move = take(candidate.beginMove(scratch));
  auto result =
      router.routeSequentialInMove(move, candidate, costs, requests, limit);
  if (result)
    fail("canonical sweep left the forced split leg available");
  requireSuccess(llvm::handleErrors(
      result.takeError(), [](const SpatialPathFinderClosureFailure &failure) {
        if (failure.kind() != SpatialPathFinderClosureFailure::Kind::NonClosure)
          fail("canonical sweep lost its typed non-closure");
      }));
  if (snapshot() != before)
    fail("failed canonical sweep changed the initial candidate");
  requireSuccess(candidate.verify());

  // Singleton sweeps keep the first selection while routing the second net.
  auto reversedCosts = take(SpatialRouteCostState::create(candidate));
  for (const auto &selected : requests) {
    auto reversed = take(candidate.beginMove(scratch));
    take(router.routeSequentialInMove(reversed, candidate, reversedCosts,
                                      selected, limit));
    if (!take(reversed.close()))
      fail("reversed sweep introduced a handshake cycle");
    requireSuccess(reversed.commit());
  }
  for (const auto &selected : requests)
    if (!candidate.routeTree(selected.logicalNet).sinkEndpoint(0))
      fail("reversed sweep did not route both original obligations");
  if (router.negotiationIterationCount() != 0)
    fail("sequential routing charged negotiation work");
  requireSuccess(candidate.verify());
  llvm::outs()
      << "sequential canonical non-closure and reversed closure passed\n";
}

/// Search on a split t2s must treat opposite outputs for distinct nets like
/// any other routing conflict: take a legal bypass when one exists, and end
/// with a typed non-closure and an incomplete outcome when none does.
void exerciseSplitBoundarySearch(
    mlir::MLIRContext &context,
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const loom::ArtifactStore &store, std::optional<unsigned> bypass) {
  const auto fixture = freezeSharedStream(
      context, dataflow, store,
      buildSharedStreamFabric(store, SharedStreamFixture::SplitBoundary,
                              bypass ? std::vector<unsigned>{*bypass}
                                     : std::vector<unsigned>{}));
  auto candidate =
      take(loom::pnr::createCanonicalSpatialCandidate(fixture->problem));
  loom::pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*fixture->problem));
  attachOperands(*candidate, scratch, {0, 1}, {0, 1});
  if (bypass) {
    const auto demands = operandDemands(*fixture->problem);
    const auto ports = fixture->problem->ports().portDemands();
    if (ports[demands[*bypass]].logicalNet <
        ports[demands[1 - *bypass]].logicalNet) {
      auto copy = take(loom::pnr::SpatialCandidateState::materialize(
          take(candidate->snapshot())));
      exerciseSequentialOrderDependence(*copy, scratch, *bypass);
    }
  }
  loom::pnr::SpatialGlobalRoutingClosureScratch routing;
  auto closure = routing.run(*candidate);
  const auto outcome = generateSharedStreamMappings(dataflow, *fixture, store);
  if (!bypass) {
    // Bounded negotiation cannot prove a stream conflict intrinsic.
    requireTransitionFailure(
        std::move(closure),
        loom::pnr::SpatialActionTransitionFailureKind::WorkLimit,
        "global closure did not stop at the only split stream selection");
    if (candidate->unroutedObligationCount() == 0)
      fail("stopped global closure retained its routes");
    requireSuccess(candidate->verify());
    if (!std::holds_alternative<loom::pnr::IncompleteSpatialPnrGeneration>(
            outcome))
      fail("Spatial PnR did not end incomplete without a legal split stream");
    // Exact repair probes the same selection as one assignment. It must see
    // a typed non-closure and record the assignment as unknown rather than
    // exclude it as intrinsically invalid.
    std::vector<loom::pnr::SpatialMappingAction> routes;
    for (loom::pnr::PnrIndex net = 0;
         net != fixture->problem->transfers().logicalNets().size(); ++net)
      routes.push_back(loom::pnr::SpatialTransportRoutingAction{
          loom::pnr::SpatialWholeNetRoutingAction{
              net, loom::pnr::SpatialWholeNetDispositionKind::External}});
    loom::pnr::SpatialActionExecutorScratch executor;
    requireSuccess(executor.prepare(*candidate));
    auto probe = executor.probeBatch(
        *candidate, routes,
        loom::pnr::SpatialActionExecutionContext::ExactRepair, routes.size());
    if (probe)
      fail("exact repair routed the only split stream selection");
    requireSuccess(llvm::handleErrors(
        probe.takeError(),
        [](const loom::pnr::SpatialPathFinderClosureFailure &failure) {
          if (failure.kind() !=
              loom::pnr::SpatialPathFinderClosureFailure::Kind::NonClosure)
            fail("exact repair did not keep the split stream non-closure");
        }));
    // Transport exact repair over the same selection, with every binding
    // pinned, has one route assignment. Its probe is split-blocked, so the
    // enumeration exhausts with an unknown assignment rather than a
    // fixed-boundary infeasibility proof.
    const auto pinned = loom::test::pinRepairBindings(
        store, context, dataflow, fixture->tech->view(),
        fixture->fabric.view(), *candidate);
    const auto pinnedProblem = take(loom::pnr::freezeSpatialPnrProblem(
        dataflow, fixture->tech->view(), fixture->fabric.view(),
        fixture->problem->config(), pinned.view()));
    auto repairCandidate =
        take(loom::pnr::createCanonicalSpatialCandidate(pinnedProblem));
    const auto &policy = pinnedProblem->config().policy();
    auto stream = loom::pnr::DeterministicPnrRandomStream::create(
        policy.determinism.masterSeed, 0,
        loom::pnr::PnrRandomStreamPurpose::ExactRepair);
    loom::pnr::SpatialExactRepairScratch exactRepair;
    const auto repaired = take(exactRepair.repair(
        *repairCandidate, 0, policy.search.exactRepair.maxSolverCalls,
        policy.search.exactRepair.maxRouteExpansions, stream));
    if (repaired.kind !=
            loom::pnr::SpatialExactRepairResultKind::UnknownBudgetExhausted ||
        repaired.logicalSolverCalls == policy.search.exactRepair.maxSolverCalls)
      fail("transport exact repair did not keep a split stream conflict "
           "unknown: " +
           repaired.detail);
    // Learned correction routes each ready sink at its start. A profile that
    // admits no unrouted obligation ends the start there, and the split
    // stream conflict reaches it as a semantic limit, not a rejection.
    auto strict = loom::test::buildSpatialPnrTestResolvedConfig();
    llvm::erase(strict.dse.spatialPnr.temporaryViolations.admitted,
                loom::ResolvedPnrViolationKind::UnroutedObligation);
    const auto strictProblem = take(loom::pnr::freezeSpatialPnrProblem(
        dataflow, fixture->tech->view(), fixture->fabric.view(),
        take(loom::pnr::projectResolvedSpatialPnrConfigView(strict)),
        pinned.view()));
    loom::pnr::SpatialActionExecutorScratch startExecutor;
    const auto start = take(
        loom::pnr::createSpatialCorrectionStart(strictProblem, startExecutor));
    if (start.kind !=
            loom::pnr::SpatialCorrectionStartKind::UnplacedRealizations ||
        !start.semanticLimitReached)
      fail("correction start rejected a split stream conflict as invalid");
    return;
  }
  requireSuccess(std::move(closure));
  if (candidate->unroutedObligationCount() != 0)
    fail("stream fixture did not route both operand nets");
  requireSuccess(candidate->verify());
  const auto *generated =
      std::get_if<loom::pnr::GeneratedSpatialMappings>(&outcome);
  if (!generated || generated->candidates.empty())
    fail("Spatial PnR did not find the legal split stream bypass");
  for (const auto &reference : generated->candidates)
    take(loom::mapping::importSpatialMapping(reference, store));

  // Strict import alone must reject the selection search avoided: send the
  // bypassed net back through the split output that it left to the other net.
  const auto &problem = *fixture->problem;
  const auto finalized = take(loom::pnr::finalizeSpatialMappingCandidate(
      *candidate, dataflow, fixture->tech->view(), fixture->fabric.view(),
      fixture->constraints->view(), store));
  const auto bypassed = problem.ports()
                            .portDemands()[operandDemands(problem)[*bypass]]
                            .logicalNet;
  const auto &graph = problem.routing();
  const auto leg = splitOutputTraversal(graph, *bypass);
  const auto legArc = graph.traversalArcs()[graph.traversalArcOffsets()[leg]];
  auto path =
      traversalPath(graph, candidate->logicalNetSourceEndpoint(bypassed),
                    graph.arcSources()[legArc]);
  path.push_back(leg);
  llvm::append_range(
      path, traversalPath(graph, graph.routingArcs()[legArc].target,
                          candidate->logicalNetSinkEndpoint(bypassed, 0)));
  auto imported = importRerouted(context, store, finalized, problem.routing(),
                                 bypassed, path);
  if (imported)
    fail("strict import admitted distinct nets on opposite split outputs");
  requireStreamRejection(imported.takeError(),
                         SharedStreamFixture::SplitBoundary);
}

/// A route that no path reaches from its empty tree under fixed constraints
/// stays an intrinsic rejection on a split Fabric.
///
/// The second operand net takes a tagged graph input but attaches to PE input
/// 2, which only an untagged graph input reaches, so it has no route. The
/// first operand net stays unrouted, so no other route excludes a split
/// output for it and the failure holds on the Fabric alone.
void exerciseSplitBoundaryIntrinsicProbe(
    mlir::MLIRContext &context,
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const loom::ArtifactStore &store) {
  const auto fixture = freezeSharedStream(
      context, dataflow, store,
      buildSharedStreamFabric(store, SharedStreamFixture::SplitBoundary, {},
                              true));
  const auto &problem = *fixture->problem;
  auto candidate =
      take(loom::pnr::createCanonicalSpatialCandidate(fixture->problem));
  loom::pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(problem));
  attachOperands(*candidate, scratch, {0, 2}, {0, 1});
  const auto stranded =
      problem.ports().portDemands()[operandDemands(problem)[1]].logicalNet;
  const loom::pnr::SpatialMappingAction route =
      loom::pnr::SpatialTransportRoutingAction{
          loom::pnr::SpatialWholeNetRoutingAction{
              stranded, loom::pnr::SpatialWholeNetDispositionKind::External}};
  loom::pnr::SpatialActionExecutorScratch executor;
  requireSuccess(executor.prepare(*candidate));
  auto probe = executor.probeBatch(
      *candidate, route, loom::pnr::SpatialActionExecutionContext::ExactRepair,
      1);
  requireTransitionFailure(
      probe ? llvm::Error::success() : probe.takeError(),
      loom::pnr::SpatialActionTransitionFailureKind::IntrinsicInvalid,
      "a route without a path on the Fabric was not intrinsically invalid");
}

/// A single-sink `start` net and a two-sink `value` net, which take operands
/// 0 and 1, 2 of one token sync.
::dataflow::CanonicalDataflowArtifact
publishMulticastSync(mlir::MLIRContext &context,
                     const loom::ArtifactStore &store) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @sync(%start: none, %value: i32) -> (i32, i32)
      attributes {input_segments = array<i32: 1, 0, 0>,
                  result_segments = array<i32: 2, 0, 0>} {
    %result:3 = dataflow.sync %start, %value, %value
        : (none, i32, i32) -> (none, i32, i32)
    dataflow.graph.return values(%result#1, %result#2 : i32, i32)
        streams() memories() complete(%result#0 : none)
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the multicast stream Dataflow");
  auto artifact = take(::dataflow::finalizeCanonicalDataflow(*module));
  take(::dataflow::publishCanonicalDataflow(artifact, store));
  return artifact;
}

/// The multicast `value` net of a multicast sync fixture whose operands
/// attach to PE inputs `ports`.
loom::pnr::PnrIndex
attachMulticastSync(loom::pnr::SpatialCandidateState &candidate,
                    loom::pnr::SpatialCandidateScratch &scratch,
                    llvm::ArrayRef<loom::fabric::FabricOrdinal> ports) {
  const auto &problem = candidate.problem();
  attachOperands(candidate, scratch, ports, ports);
  const auto demands = operandDemands(problem);
  const auto value = problem.ports().portDemands()[demands[1]].logicalNet;
  if (problem.ports().portDemands()[demands[2]].logicalNet != value ||
      problem.transfers().logicalNets()[value].sinkCount != 2)
    fail("multicast stream fixture lost its two-sink net");
  return value;
}

/// A multicast net whose second sink sits behind the peer output of a split
/// held by another net must still close under capacity pressure.
///
/// The single-sink `start` net enters PE input 0 and routes first through
/// split output 0. The multicast `value` net enters PE inputs 2 and 1. It
/// attaches PE input 2 over the FIFO that `start` holds and finds no route to
/// PE input 1 behind split output 1, so it defers `start` and reroutes while
/// that FIFO is overused. A RouteTree cannot branch at a split, so a legal
/// route reaches PE input 1 through the split and PE input 2 and, for
/// `start`, PE input 0 through their own bypasses.
void exerciseMulticastSplitDeferral(mlir::MLIRContext &context,
                                    const loom::ArtifactStore &store) {
  const auto artifact = publishMulticastSync(context, store);
  const auto fixture = freezeSharedStream(
      context, artifact.view(), store,
      buildSharedStreamFabric(store, SharedStreamFixture::SplitBoundary,
                              {0, 2}));
  auto candidate =
      take(loom::pnr::createCanonicalSpatialCandidate(fixture->problem));
  loom::pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*fixture->problem));
  attachMulticastSync(*candidate, scratch, {0, 2, 1});
  loom::pnr::SpatialGlobalRoutingClosureScratch routing;
  requireSuccess(routing.run(*candidate));
  if (candidate->unroutedObligationCount() != 0)
    fail("multicast stream fixture did not route every net");
  requireSuccess(candidate->verify());
}

/// A route that strands a later sink behind its own first branch proves
/// nothing, even when no other net takes part.
///
/// The multicast `value` net enters PE inputs 0 and 1; `start` stays unrouted.
/// A legal RouteTree forks the merged stream in the Temporal switch ahead of
/// the split: PE input 1 through split output 1, and PE input 0 through the
/// bypass. The greedy search instead reaches PE input 0 first through split
/// output 0, and a RouteTree cannot branch at the split, so PE input 1 has no
/// path from that partial tree. An exact-repair probe of the net must either
/// find a legal forked tree or report a non-closure, never exclude the
/// assignment as intrinsically invalid.
void exerciseMulticastPartialTreeProbe(mlir::MLIRContext &context,
                                       const loom::ArtifactStore &store) {
  const auto artifact = publishMulticastSync(context, store);
  const auto fixture = freezeSharedStream(
      context, artifact.view(), store,
      buildSharedStreamFabric(store, SharedStreamFixture::SplitBoundary, {0}));
  auto candidate =
      take(loom::pnr::createCanonicalSpatialCandidate(fixture->problem));
  loom::pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*fixture->problem));
  const auto value = attachMulticastSync(*candidate, scratch, {3, 0, 1});
  loom::pnr::SpatialActionExecutorScratch executor;
  requireSuccess(executor.prepare(*candidate));
  const loom::pnr::SpatialMappingAction route =
      loom::pnr::SpatialTransportRoutingAction{
          loom::pnr::SpatialWholeNetRoutingAction{
              value, loom::pnr::SpatialWholeNetDispositionKind::External}};
  auto probe = executor.probeBatch(
      *candidate, route, loom::pnr::SpatialActionExecutionContext::ExactRepair,
      1);
  if (probe) {
    requireSuccess(probe->commit());
    const auto &tree = candidate->routeTree(value);
    if (!tree.sinkEndpoint(0) || !tree.sinkEndpoint(1))
      fail("multicast probe succeeded without reaching both sinks");
    requireSuccess(candidate->verify());
    return;
  }
  requireSuccess(llvm::handleErrors(
      probe.takeError(),
      [](const loom::pnr::SpatialPathFinderClosureFailure &failure) {
        if (failure.kind() !=
            loom::pnr::SpatialPathFinderClosureFailure::Kind::NonClosure)
          fail("a stranded multicast sink did not stay a non-closure");
      }));
}

} // namespace

void loom::test::exerciseSpatialRouteStreamVerification(
    mlir::MLIRContext &context,
    const ::dataflow::CanonicalDataflowArtifact &dataflowArtifact,
    const ArtifactStore &store) {
  take(::dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  const auto &dataflow = dataflowArtifact.view();
  exerciseSplitBoundarySearch(context, dataflow, store, std::nullopt);
  exerciseSplitBoundarySearch(context, dataflow, store, 0);
  exerciseSplitBoundarySearch(context, dataflow, store, 1);
  exerciseSplitBoundaryIntrinsicProbe(context, dataflow, store);
  exerciseMulticastSplitDeferral(context, store);
  exerciseMulticastPartialTreeProbe(context, store);

  const auto fixture = freezeSharedStream(
      context, dataflow, store,
      buildSharedStreamFabric(store, SharedStreamFixture::SpatialPeIngress));
  const auto &problem = *fixture->problem;
  auto candidate = take(pnr::createCanonicalSpatialCandidate(fixture->problem));
  pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(problem));
  // Both graph inputs reach PE input 0, and the second operand starts on PE
  // input 1, so the explicit Action below leaves both nets routable.
  attachOperands(*candidate, scratch, {0, 1}, {0, 0});
  const auto demands = operandDemands(problem);
  const pnr::PnrIndex sharedIngress = peIngressOption(problem, demands[1], 0);
  pnr::SpatialActionExecutorScratch executor;
  requireSuccess(executor.prepare(*candidate));
  const pnr::SpatialMappingAction attach = pnr::SpatialResourceAllocationAction{
      pnr::SpatialPortAttachmentAction{demands[1], sharedIngress}};
  auto probe = executor.probe(*candidate, attach);
  requireTransitionFailure(
      probe ? llvm::Error::success() : probe.takeError(),
      pnr::SpatialActionTransitionFailureKind::IntrinsicInvalid,
      "explicit attachment probe admitted a shared Spatial PE input");
  if (candidate->portAttachment(demands[1]) == sharedIngress)
    fail("rejected attachment probe changed the candidate");

  // Strict import alone must reject a second net entering PE input 0.
  pnr::SpatialGlobalRoutingClosureScratch routing;
  requireSuccess(routing.run(*candidate));
  const auto finalized = take(pnr::finalizeSpatialMappingCandidate(
      *candidate, dataflow, fixture->tech->view(), fixture->fabric.view(),
      fixture->constraints->view(), store));
  const auto net = problem.ports().portDemands()[demands[1]].logicalNet;
  auto imported = importRerouted(
      context, store, finalized, problem.routing(), net,
      traversalPath(
          problem.routing(), candidate->logicalNetSourceEndpoint(net),
          problem.ports().attachmentOptions()[sharedIngress].endpoint));
  if (imported)
    fail("strict import admitted distinct nets at one Spatial PE input");
  requireStreamRejection(imported.takeError(),
                         SharedStreamFixture::SpatialPeIngress);

  auto move = take(candidate->beginMove(scratch));
  requireSuccess(move.setPortAttachment(demands[1], sharedIngress));
  auto closed = move.close();
  if (closed)
    fail("native attachment admitted distinct nets at one Spatial PE input");
  requireStreamRejection(closed.takeError(),
                         SharedStreamFixture::SpatialPeIngress);
}

void loom::test::rejectUnattachedSwitchBranch(
    ::mapping::SpatialOp root, const ArtifactStore &store,
    const mapping::FinalizedSpatialMapping &mapping,
    const fabric::FabricArtifactView &fabric) {
  auto *context = root.getContext();
  const auto routes = mapping.view().routeTrees();
  const auto occupied = [&](const auto &endpoint) {
    return llvm::any_of(routes, [&](const auto &route) {
      return llvm::any_of(route.nodes, [&](const auto &node) {
        return node.endpoint == endpoint;
      });
    });
  };
  for (auto [ordinal, route] : llvm::enumerate(
           root.getBody().front().getOps<::mapping::RouteTreeOp>())) {
    for (const auto &node : routes[ordinal].nodes) {
      const auto branch = llvm::find_if(
          fabric.physicalTraversals(), [&](const auto &traversal) {
            return traversal.reference.kind() ==
                       loom::fabric::FabricPhysicalTraversalKind::
                           SwitchTraversal &&
                   llvm::is_contained(traversal.sources, node.endpoint) &&
                   traversal.destinations.size() == 1 &&
                   !occupied(traversal.destinations.front());
          });
      if (branch == fabric.physicalTraversals().end())
        continue;
      const auto bytes = loom::fabric::canonicalFabricBytes(branch->reference);
      const std::vector<std::int8_t> signedBytes(bytes.begin(), bytes.end());
      auto traversal = ::mapping::FabricPhysicalTraversalRefAttr::get(
          context, mlir::DenseI8ArrayAttr::get(context, signedBytes));
      mlir::OpBuilder builder(context);
      builder.setInsertionPointToEnd(&route.getBody().front());
      ::mapping::RouteNodeOp::create(builder, route.getLoc(),
                                     routes[ordinal].nodes.size(),
                                     builder.getI64IntegerAttr(node.ordinal),
                                     traversal, builder.getArrayAttr({}));
      const auto &schema = loom::mapping::mappingArtifactSchema;
      const auto identity = take(store.put(
          schema,
          take(loom::mapping::writeCanonicalSpatialMappingAssembly(root))));
      auto imported = loom::mapping::importSpatialMapping(
          {schema.identity.str(), schema.version, identity}, store);
      if (imported)
        fail("strict SpatialMapping import accepted a sink-free switch branch");
      requireSuccess(
          llvm::handleErrors(imported.takeError(),
                             [](const loom::mapping::SinkFreeRouteLeaf &) {}));
      return;
    }
  }
  fail("switch route fixture has no unused outgoing crosspoint");
}
