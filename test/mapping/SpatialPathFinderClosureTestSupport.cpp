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
#include "PnR/SpatialActionExecutor.h"
#include "PnR/SpatialCandidateInitializer.h"
#include "PnR/SpatialCanonicalSeed.h"
#include "PnR/SpatialExactRepair.h"
#include "PnR/SpatialMappingMaterializer.h"
#include "PnR/SpatialNetRouter.h"
#include "PnR/SpatialPathFinderRouter.h"
#include "PnR/SpatialPnrGenerator.h"
#include "PnR/SpatialPnrProblem.h"
#include "PnR/SpatialPnrStages.h"
#include "PnR/SpatialRouteCostState.h"
#include "PnR/SpatialTagAssignment.h"
#include "SpatialCandidateSelectionTestSupport.h"
#include "SpatialRuntimeCounterexampleExactRepairTestSupport.h"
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
#include <numeric>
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

template <typename RelationOp>
mapping::FinalizedSpatialMappingConstraintSet
netRelationConstraints(mlir::MLIRContext &context,
                       const dataflow::CanonicalDataflowProgramView &dataflow,
                       const mapping::TechMappingView &tech,
                       const fabric::FabricArtifactView &fabric,
                       ArtifactStore &store,
                       ::mapping::SpatialConstraintProjection projection,
                       std::array<pnr::PnrIndex, 2> nets,
                       llvm::ArrayRef<mlir::Attribute> firstNetDomain = {}) {
  const auto empty =
      buildSpatialMappingConstraints(context, dataflow, tech, fabric, store);
  const auto &canonical = empty.canonicalBytes().bytes();
  std::string text = "module {\n";
  text.append(reinterpret_cast<const char *>(canonical.data()),
              canonical.size());
  text += "}\n";
  auto assembly = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!assembly)
    fail("cannot parse the routing fixture's constraints");
  auto root = *assembly->getOps<::mapping::ConstraintsSpatialOp>().begin();
  mlir::OpBuilder builder(&context);
  builder.setInsertionPointToEnd(&root.getBody().front());
  const auto producer = [&](pnr::PnrIndex net) {
    const auto bytes = take(dataflow::encodeDataflowReference(
        dataflow.identity(), tech.residualLogicalNets()[net].producer));
    return ::mapping::GraphProducerEndpointRefAttr::get(
        &context, builder.getDenseI8ArrayAttr(
                      std::vector<std::int8_t>(bytes.begin(), bytes.end())));
  };
  const auto projectionKey = ::mapping::SpatialConstraintProjectionKeyAttr::get(
      &context, static_cast<std::uint32_t>(projection));
  RelationOp::create(
      builder, root.getLoc(), projectionKey,
      builder.getArrayAttr({producer(nets[0]), producer(nets[1])}));
  if (!firstNetDomain.empty())
    ::mapping::ConstraintDomainRestrictionOp::create(
        builder, root.getLoc(), projectionKey, producer(nets[0]),
        builder.getArrayAttr(firstNetDomain));
  return take(mapping::finalizeSpatialMappingConstraintSet(root, dataflow, tech,
                                                           fabric, store));
}

constexpr llvm::StringLiteral syncGraph = R"mlir(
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

struct SyncAttachmentNets final {
  std::array<pnr::PnrIndex, 4> ingress;
  pnr::PnrIndex valueOutput;
};

SyncAttachmentNets
selectSyncAttachments(const fabric::FabricArtifactView &fabric,
                      const pnr::FrozenSpatialPnrProblem &problem,
                      pnr::SpatialMoveTransaction &move,
                      std::optional<pnr::PnrIndex> unboundRealization = {}) {
  const auto endpoints = problem.routing().routingEndpoints();
  const auto options = problem.ports().attachmentOptions();
  const auto choose = [&](pnr::PnrIndex start, pnr::PnrIndex count,
                          std::uint64_t ordinal) {
    for (pnr::PnrIndex option = start; option != start + count; ++option)
      if (endpoints[options[option].endpoint].reference.ordinal == ordinal)
        return option;
    fail("negotiated-route fixture has no exact attachment " +
         llvm::Twine(ordinal));
  };
  for (auto [ordinal, demand] :
       llvm::enumerate(problem.ports().portDemands())) {
    if (unboundRealization == demand.realization) {
      requireSuccess(
          move.setPortAttachment(ordinal, pnr::getInvalidPnrIndex()));
      continue;
    }
    const auto port = std::visit(
        [](const auto &terminal) { return terminal.ordinal; }, demand.terminal);
    const auto desired =
        port + (std::holds_alternative<::dataflow::ActorTokenResultRef>(
                    demand.terminal)
                    ? (unboundRealization ? 5 : 4)
                    : 0);
    const auto &domain =
        problem.ports().placementDomains()[demand.placementDomainOffset];
    requireSuccess(move.setPortAttachment(
        ordinal, choose(domain.attachmentOptionOffset,
                        domain.attachmentOptionCount, desired)));
  }
  std::array<pnr::PnrIndex, 4> ingressNets{};
  pnr::PnrIndex directOutputNet = pnr::getInvalidPnrIndex();
  for (auto [ordinal, boundary] :
       llvm::enumerate(problem.ports().graphBoundaries())) {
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
        ordinal, take(moduleBoundaryAttachmentOption(fabric, problem, boundary,
                                                     direction, desired))));
  }
  return {ingressNets, directOutputNet};
}

fabric::FinalizedFabricRoot buildFeedbackRing(ArtifactStore &store,
                                              bool withLateAdd = false) {
  using namespace adg;
  const auto plain = take(PortType::bits(128));
  const auto tagged = take(PortType::taggedBits(128, 4));
  const std::vector<PortType> types(4, tagged);
  DesignBuilder design(store);
  auto core = take(design.createSpatialCore(
      "feedback-ring", types,
      std::vector<PortType>(withLateAdd ? 5 : 4, tagged)));
  const auto merge = [&](llvm::ArrayRef<SpatialValue> inputs,
                         std::uint32_t capacity = 4) {
    std::vector<std::uint32_t> priority(inputs.size());
    std::iota(priority.begin(), priority.end(), 0);
    return take(core.addSwitch(
        inputs,
        SwitchSpec::temporal(
            std::vector<PortType>(inputs.size(), tagged), {tagged}, {priority},
            capacity, ::fabric::TemporalSwitchFixedPriority{priority})))[0];
  };
  const auto split = [&](SpatialValue input, unsigned outputCount) {
    return take(core.addSwitch(
        {input}, SwitchSpec::temporal(
                     {tagged}, std::vector<PortType>(outputCount, tagged),
                     std::vector<std::vector<std::uint32_t>>(outputCount, {0}),
                     4, std::nullopt)));
  };
  auto feedback = take(core.createBackedge(tagged));
  std::vector<SpatialValue> leftInputs{take(core.input(withLateAdd ? 2 : 0)),
                                       feedback.value()};
  std::optional<SpatialValue> lateAddBranch;
  if (withLateAdd) {
    const auto branches = split(take(core.input(1)), 2);
    leftInputs.push_back(branches[0]);
    lateAddBranch = branches[1];
  }
  const auto left = merge(leftInputs, withLateAdd ? 2 : 4);
  const auto branches = split(left, withLateAdd ? 4 : 3);
  // A buffered substitute for the direct ring leg keeps the same terminals.
  auto buffered =
      take(core.addFifo(branches[1], FifoSpec{tagged, 2, false, std::nullopt}))
          .value();
  for (unsigned hop = 0; hop < 2; ++hop)
    buffered = take(core.addSwitch(
        {buffered},
        SwitchSpec::temporal({tagged}, {tagged}, {{0}}, 4, std::nullopt)))[0];
  const auto right =
      merge({take(core.input(withLateAdd ? 3 : 1)), branches[0], buffered});
  const auto exits = split(right, 2);
  requireSuccess(core.resolveBackedge(std::move(feedback), exits[0]));
  std::vector<SpatialValue> ringPeInputs =
      withLateAdd
          ? std::vector<SpatialValue>{take(core.input(0)), branches[3],
                                      exits[1], branches[2]}
          : std::vector<SpatialValue>{exits[1], branches[2],
                                      take(core.input(2)), take(core.input(3))};
  const TemporalPeParameters temporal{
      2, FuConfigurationMode::PerInstruction,
      ::fabric::OperandBufferMode::PerInstruction, 2, std::nullopt};
  if (lateAddBranch) {
    const auto delayed = split(*lateAddBranch, 1);
    const auto addInputs = split(delayed[0], 2);
    auto addPe =
        take(core.addPe(addInputs.values(),
                        PeSpec::temporal({plain, plain}, {tagged}, temporal)));
    auto fu = take(addPe.addFu({take(addPe.input(0)), take(addPe.input(1))},
                               FuSpec{{plain, plain}, {plain}}));
    auto add = take(fu.addOperation(
        {take(fu.input(0)), take(fu.input(1))},
        OperationCapabilitySpec{
            ::fabric::ImplementationFamilyId::ScalarIntegerAddSub,
            ::fabric::ScalarIntegerParams{
                ::fabric::IntegerWidthSet::get({::fabric::IntegerWidth::I32})},
            {::dataflow::OperationSchemaId::ArithAddI},
            {plain},
            ::fabric::oneCycleElasticOperationResourceContract()}));
    requireSuccess(fu.addCapabilityTemplate({{add}, {}}));
    requireSuccess(fu.close({take(add.output(0))}));
    requireSuccess(addPe.close());
    ringPeInputs.push_back(split(take(addPe.output(0)), 1)[0]);
  }
  const auto portCount = ringPeInputs.size();
  auto pe = take(core.addPe(
      ringPeInputs,
      PeSpec::temporal(std::vector<PortType>(portCount, plain),
                       std::vector<PortType>(portCount, tagged), temporal)));
  std::vector<PeValue> inputs;
  for (unsigned port = 0; port < portCount; ++port)
    inputs.push_back(take(pe.input(port)));
  addTokenSyncFu(pe, inputs, plain,
                 ::fabric::oneCycleElasticOperationResourceContract());
  requireSuccess(pe.close());
  std::vector<SpatialValue> outputs;
  for (unsigned port = 0; port < portCount; ++port)
    outputs.push_back(take(pe.output(port)));
  requireSuccess(core.close(outputs));
  const auto fabricDesign = take(std::move(design).finalize());
  return fabricDesign.roots().front();
}

void exerciseReroutedHandshakeCycle(
    ArtifactStore &store, mlir::MLIRContext &context,
    const dataflow::CanonicalDataflowProgramView &dataflow) {
  const auto fabricRoot = buildFeedbackRing(store);
  const auto &fabric = fabricRoot.view();

  auto resolved = buildSpatialPnrTestResolvedConfig();
  resolved.dse.techMapping.candidatePublicationLimit = 1;
  resolved.dse.spatialPnr.search.initializer.seedAttemptCount = 1;
  const auto techConfig =
      take(mapping::projectResolvedTechMappingConfigView(resolved));
  const std::array covers{dataflow.graphs().front().ref};
  const auto generated = mapping::generateTechMappings(
      {dataflow, covers, fabric, techConfig, store});
  const auto *candidates =
      std::get_if<mapping::GeneratedTechMappings>(&generated);
  if (!candidates || candidates->candidates.size() != 1)
    fail("feedback ring did not generate one TechMapping");
  const auto tech =
      take(mapping::importTechMapping(candidates->candidates.front(), store));
  const auto constraints = buildSpatialMappingConstraints(
      context, dataflow, tech.view(), fabric, store);
  const auto config = take(pnr::projectResolvedSpatialPnrConfigView(resolved));
  const auto problem = take(pnr::freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric, config, constraints.view()));
  auto candidate = take(pnr::createCanonicalSpatialCandidate(problem));
  pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*problem));
  auto bindings = take(candidate->beginMove(scratch));
  const auto ingressNets = selectSyncAttachments(fabric, *problem, bindings);
  if (!take(bindings.close()))
    fail("feedback ring bindings already selected a handshake cycle");
  requireSuccess(bindings.commit());

  const auto unrouted = candidate->unroutedObligationCount();

  const auto pinned = pinRepairBindings(store, context, dataflow, tech.view(),
                                        fabric, *candidate);
  resolved.dse.spatialPnr.temporaryViolations.admitted.clear();
  const auto strict = take(pnr::projectResolvedSpatialPnrConfigView(resolved));
  const auto strictProblem = take(pnr::freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric, strict, pinned.view()));
  pnr::SpatialPathFinderSeedWorkSummary seedWork;
  auto strictSeed =
      pnr::createCanonicalPathFinderSpatialSeed(strictProblem, seedWork);
  if (strictSeed)
    fail("standalone routing unexpectedly closed the pinned feedback ring");
  requireSuccess(llvm::handleErrors(
      strictSeed.takeError(),
      [](std::unique_ptr<pnr::SpatialPathFinderClosureFailure> failure) {
        const auto kind = failure->kind();
        const auto diagnostic = llvm::toString(llvm::Error(std::move(failure)));
        if (kind != pnr::SpatialPathFinderClosureFailure::Kind::NonClosure ||
            !llvm::StringRef(diagnostic).contains("handshake cycle"))
          fail("standalone handshake cycle did not report non-closure: " +
               diagnostic);
      }));
  const auto timing =
      take(fabric::projectNormalizedFabricPhysicalTimingProfile(fabric));
  const auto generatedSpatial = pnr::generateSpatialMappings(
      {dataflow, tech.view(), fabric, timing, strict, pinned.view(), store});
  const auto *incomplete =
      std::get_if<pnr::IncompleteSpatialPnrGeneration>(&generatedSpatial);
  if (!incomplete ||
      incomplete->reason !=
          pnr::IncompleteSpatialPnrGenerationReason::SemanticLimitReached ||
      incomplete->accounting.seedAttemptSlots != 1 ||
      incomplete->accounting.preparedSeeds != 0)
    fail("standalone handshake cycle did not reach a restart semantic limit");

  auto sequentialResolved = resolved;
  auto &slot = std::get<ResolvedSpatialPnrAnnealingSearch>(
      std::get<ResolvedSpatialPnrSlotSearch>(
          sequentialResolved.dse.spatialPnr.search.searchMode));
  slot.options = ResolvedSpatialAnnealingOptions{
      SpatialGreedyPlacement{}, SpatialMovementAnnealing{std::nullopt},
      SpatialSequentialRouting{}};
  const auto sequentialConfig =
      take(pnr::projectResolvedSpatialPnrConfigView(sequentialResolved));
  const auto sequentialProblem = take(pnr::freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric, sequentialConfig, pinned.view()));
  pnr::SpatialPathFinderSeedWorkSummary sequentialWork;
  auto sequentialSeed =
      pnr::createSpatialRestartSeed(sequentialProblem, 0, sequentialWork);
  if (sequentialSeed)
    fail("sequential routing accepted the feedback ring's handshake cycle");
  requireSuccess(llvm::handleErrors(
      sequentialSeed.takeError(),
      [](const pnr::SpatialPathFinderClosureFailure &failure) {
        if (failure.kind() !=
                pnr::SpatialPathFinderClosureFailure::Kind::NonClosure ||
            !llvm::StringRef(failure.message())
                 .contains("sequential routing introduced a selected handshake "
                           "cycle"))
          fail("sequential routing missed the staged handshake cycle: " +
               failure.message());
      }));
  if (sequentialWork.endpointExpansions == 0 ||
      sequentialWork.negotiationIterations != 0)
    fail("sequential handshake rejection lost the endpoint work");

  const auto permissiveProblem = take(pnr::freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric, config, pinned.view()));
  auto retained = take(
      pnr::createCanonicalPathFinderSpatialSeed(permissiveProblem, seedWork));
  if (retained.candidate->unroutedObligationCount() != unrouted ||
      retained.candidate->selectedHandshakeViolation() != 0 ||
      seedWork.seedAttempts != 1 || seedWork.negotiationIterations != 1)
    fail("standalone non-closure did not retain the unrouted initializer");
  requireSuccess(retained.candidate->verify());

  pnr::SpatialActionExecutorScratch executor;
  requireSuccess(executor.prepare(*candidate));
  const pnr::SpatialMappingAction global =
      pnr::SpatialTransportRoutingAction{pnr::SpatialGlobalRoutingAction{}};
  using ExecutionContext = pnr::SpatialActionExecutionContext;
  for (const auto executionContext :
       {ExecutionContext::Search, ExecutionContext::FinalClosure}) {
    auto probe = executor.probe(*candidate, global, executionContext);
    if (probe)
      fail("Global routing unexpectedly closed the unrouted feedback ring");
    requireSuccess(llvm::handleErrors(
        probe.takeError(),
        [](const pnr::SpatialActionTransitionFailure &failure) {
          if (failure.kind() !=
                  pnr::SpatialActionTransitionFailureKind::WorkLimit ||
              !llvm::StringRef(failure.message()).contains("handshake cycle"))
            fail("negotiated handshake cycle did not report a work limit: " +
                 failure.message());
        }));
    if (candidate->unroutedObligationCount() != unrouted ||
        candidate->selectedHandshakeViolation() != 0)
      fail("rejected Global routing did not restore the unrouted candidate");
    requireSuccess(candidate->verify());
  }

  const auto unroutedSnapshot = take(candidate->snapshot());
  // The ordinary sweep reaches the projected cycle before this limit.
  // The next reverse search belongs to an attempted traversal omission.
  std::uint64_t remaining = 58;
  pnr::SpatialActionExecutorScratch metered;
  requireSuccess(metered.prepare(
      *candidate,
      pnr::SpatialPnrWorkLedgerView{}.withEndpointExpansionBudget(remaining)));
  auto interrupted =
      metered.probeBatch(*candidate, global, ExecutionContext::ExactRepair, 0);
  if (interrupted)
    fail("metered feedback ring unexpectedly completed");
  requireSuccess(llvm::handleErrors(
      interrupted.takeError(),
      [&](const pnr::EndpointExpansionBudgetExceeded &failure) {
        if (!failure.duringHandshakeTrial() || remaining != 0)
          fail("feedback ring did not exhaust its budget in a handshake trial");
      }));
  if (take(candidate->snapshot()).arcPaths != unroutedSnapshot.arcPaths ||
      candidate->selectedHandshakeViolation() != 0)
    fail("interrupted handshake trial retained a provisional route");
  requireSuccess(candidate->verify());

  const auto traversals = problem->routing().traversals();
  const auto leg = [](const auto &traversal) {
    return std::get_if<fabric::FabricSwitchTraversalPayload>(
        &traversal.reference.payload);
  };
  const auto third = llvm::find_if(traversals, [&](const auto &traversal) {
    return leg(traversal) && leg(traversal)->output == 2;
  });
  if (third == traversals.end())
    fail("feedback ring lost its detour split");
  const auto direct = llvm::find_if(traversals, [&](const auto &traversal) {
    const auto *crosspoint = leg(traversal);
    return crosspoint && crosspoint->owner == leg(*third)->owner &&
           crosspoint->output == 0;
  });
  if (direct == traversals.end())
    fail("feedback ring lost its direct leg");
  const auto net = ingressNets.ingress[0];
  auto costs = take(pnr::SpatialRouteCostState::create(*candidate));
  pnr::SpatialPathFinderRouterScratch router;
  requireSuccess(router.prepare(*problem));
  auto bufferedMove = take(candidate->beginMove(scratch));
  take(router.routeToClosureInMove(
      bufferedMove, *candidate, costs, {10000, 1, 1, 1}, {}, {},
      pnr::SpatialRoutingClosureRequirement::Final, 0,
      pnr::SpatialTraversalRouteCut{
          net, std::nullopt,
          static_cast<pnr::PnrIndex>(direct - traversals.begin())}));
  requireSuccess(bufferedMove.commit());
  const auto before = take(candidate->snapshot());

  requireSuccess(executor.prepare(*candidate));
  auto probe =
      executor.probe(*candidate, pnr::SpatialTransportRoutingAction{
                                     pnr::SpatialWholeNetRoutingAction{net}});
  if (probe)
    fail("whole-net Search did not select the direct leg of the feedback ring");
  requireSuccess(llvm::handleErrors(
      probe.takeError(),
      [](const pnr::SpatialActionTransitionFailure &failure) {
        if (failure.kind() !=
                pnr::SpatialActionTransitionFailureKind::WorkLimit ||
            !llvm::StringRef(failure.message()).contains("handshake cycle"))
          fail("heuristic handshake cycle did not report a work limit: " +
               failure.message());
      }));
  if (candidate->selectedHandshakeViolation() != 0 ||
      take(candidate->snapshot()).arcPaths != before.arcPaths)
    fail("rejected Search did not restore the buffered route");
  requireSuccess(candidate->verify());
}

void exerciseRecoloredHandshakeCycle(ArtifactStore &store,
                                     mlir::MLIRContext &context) {
  constexpr llvm::StringLiteral source = R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @sync(%start: none, %a: i32, %b: i32, %c: i32)
      -> (i32, i32, i32, i32)
      attributes {input_segments = array<i32: 3, 0, 0>,
                  result_segments = array<i32: 4, 0, 0>} {
    %add = arith.addi %a, %a : i32
    %sync:5 = dataflow.sync %start, %a, %b, %c, %add
        : (none, i32, i32, i32, i32) -> (none, i32, i32, i32, i32)
    dataflow.graph.return values(%sync#1, %sync#2, %sync#3, %sync#4 :
                                 i32, i32, i32, i32)
        streams() memories() complete(%sync#0 : none)
  }
}
)mlir";
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  if (!module)
    fail("cannot parse feedback ring with a late binding");
  auto artifact = take(dataflow::finalizeCanonicalDataflow(*module));
  take(dataflow::publishCanonicalDataflow(artifact, store));
  const auto &dataflow = artifact.view();
  const auto fabricRoot = buildFeedbackRing(store, /*withLateAdd=*/true);
  const auto &fabric = fabricRoot.view();
  auto resolved = buildSpatialPnrTestResolvedConfig();
  resolved.dse.techMapping.candidatePublicationLimit = 1;
  resolved.dse.spatialPnr.search.routing.endpointExpansionLimit = 1;
  const auto techConfig =
      take(mapping::projectResolvedTechMappingConfigView(resolved));
  const std::array covers{dataflow.graphs().front().ref};
  const auto generated = mapping::generateTechMappings(
      {dataflow, covers, fabric, techConfig, store});
  const auto *candidates =
      std::get_if<mapping::GeneratedTechMappings>(&generated);
  if (!candidates || candidates->candidates.size() != 1)
    fail("feedback ring with a late binding did not generate one TechMapping");
  const auto tech =
      take(mapping::importTechMapping(candidates->candidates.front(), store));
  const auto nets = tech.view().residualLogicalNets();
  const auto ingressNet = [&](const auto &terminal) {
    const auto found = llvm::find_if(nets, [&](const auto &net) {
      const auto *ingress =
          std::get_if<::dataflow::GraphIngressTokenRef>(&net.producer);
      return ingress && *ingress == ::dataflow::GraphIngressTokenRef{terminal};
    });
    if (found == nets.end())
      fail("feedback ring lost an ingress net");
    return static_cast<pnr::PnrIndex>(found - nets.begin());
  };
  const auto graph = dataflow.graphs().front().ref;
  const auto peer = ingressNet(::dataflow::GraphStartTokenRef{graph});
  const auto blocker =
      ingressNet(::dataflow::GraphValueInputTokenRef{graph, 0});
  const auto uint4 =
      mlir::IntegerType::get(&context, 4, mlir::IntegerType::Unsigned);
  const auto exactTag = [&](unsigned tag) {
    return ::mapping::ConstraintUnsignedIntervalAttr::get(
        &context, mlir::IntegerAttr::get(uint4, tag),
        mlir::IntegerAttr::get(uint4, tag + 1));
  };
  // At tag zero, the blocker occupies one of two rows at the left merge.
  // Once disjoint from the start net, it takes tag three and the two ring
  // legs become resident together.
  const auto constraints =
      netRelationConstraints<::mapping::ConstraintDisjointOp>(
          context, dataflow, tech.view(), fabric, store,
          ::mapping::SpatialConstraintProjection::NetAssignedTagValues,
          {blocker, peer}, {exactTag(0), exactTag(3)});
  const auto config = take(pnr::projectResolvedSpatialPnrConfigView(resolved));
  const auto problem = take(pnr::freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric, config, constraints.view()));
  auto candidate = take(pnr::createCanonicalSpatialCandidate(problem));
  requireSuccess(candidate->enableUnbinding());
  const auto demands = problem->ports().portDemands();
  const auto addInput = llvm::find_if(demands, [&](const auto &demand) {
    const auto *operand =
        std::get_if<::dataflow::ActorTokenOperandRef>(&demand.terminal);
    return demand.logicalNet == blocker && operand && operand->ordinal == 0;
  });
  if (addInput == demands.end())
    fail("feedback ring lost the late add realization");
  const auto late = addInput->realization;
  const auto placement = candidate->computeBinding(late);
  pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*problem));
  auto bindings = take(candidate->beginMove(scratch));
  requireSuccess(bindings.setComputeBinding(late, pnr::getInvalidPnrIndex(),
                                            pnr::getInvalidPnrIndex()));
  selectSyncAttachments(fabric, *problem, bindings, late);
  requireSuccess(bindings.commit());

  auto costs = take(pnr::SpatialRouteCostState::create(*candidate));
  pnr::SpatialPathFinderRouterScratch router;
  requireSuccess(router.prepare(*problem));
  auto routes = take(candidate->beginMove(scratch));
  const auto logicalNets = problem->transfers().logicalNets();
  std::vector<pnr::PnrIndex> routingNets(logicalNets.size());
  std::iota(routingNets.begin(), routingNets.end(), 0);
  requireSuccess(router.beginConstraintSweep(routingNets));
  for (const auto net : routingNets) {
    requireSuccess(costs.selectLogicalNet(net));
    for (pnr::PnrIndex sink = 0; sink < logicalNets[net].sinkCount; ++sink)
      if (candidate->sinkReady(net, sink))
        take(router.routeSingleSinkInMove(routes, *candidate, costs, net, sink,
                                          10000));
    requireSuccess(costs.acceptSelectedLogicalNet());
    requireSuccess(router.finishConstraintNet(net));
  }
  requireSuccess(routes.commit());
  const auto blockerRetained = [&] {
    const auto tags = candidate->tagValues(blocker);
    return !candidate->netFullyReady(blocker) && tags.size() == 1 &&
           tags.front() && tags.front()->isZero();
  };
  if (!blockerRetained())
    fail("feedback ring did not retain the blocker at tag zero");
  requireSuccess(candidate->verify());

  pnr::SpatialActionExecutorScratch executor;
  requireSuccess(executor.prepare(*candidate));
  const pnr::SpatialMappingAction fixedTag = pnr::SpatialTransportRoutingAction{
      pnr::SpatialPhysicalTagAction{blocker, 0, llvm::APInt(4, 3)}};
  auto fixed = executor.probe(*candidate, fixedTag);
  if (fixed)
    fail("explicit blocker tag did not select the handshake cycle");
  requireSuccess(llvm::handleErrors(
      fixed.takeError(),
      [](const pnr::SpatialActionTransitionFailure &failure) {
        if (failure.kind() !=
                pnr::SpatialActionTransitionFailureKind::IntrinsicInvalid ||
            !llvm::StringRef(failure.message()).contains("handshake cycle"))
          fail("fixed handshake cycle did not report intrinsic invalidity");
      }));

  const pnr::SpatialMappingAction bind =
      pnr::SpatialRealizationBindingAction{pnr::SpatialComputeBindingAction{
          late, placement.placement, placement.instructionContext}};
  // The newly ready sinks exceed the endpoint budget. Their searches roll
  // back, while the now-active tag relation recolors the retained blocker.
  auto probe = executor.probe(*candidate, bind);
  if (probe)
    fail("binding did not select the recolored handshake cycle");
  requireSuccess(llvm::handleErrors(
      probe.takeError(),
      [](const pnr::SpatialActionTransitionFailure &failure) {
        if (failure.kind() !=
                pnr::SpatialActionTransitionFailureKind::WorkLimit ||
            !llvm::StringRef(failure.message()).contains("handshake cycle"))
          fail("recolored handshake cycle did not report a work limit: " +
               failure.message());
      }));
  if (!blockerRetained() || candidate->selectedHandshakeViolation() != 0)
    fail("rejected binding did not restore the retained blocker");
  requireSuccess(candidate->verify());
}

void exerciseSpatialSeedTagEquality(
    ArtifactStore &store, mlir::MLIRContext &context,
    const dataflow::CanonicalDataflowProgramView &dataflow) {
  using namespace adg;
  const auto plain = take(PortType::bits(128));
  const auto tagged = take(PortType::taggedBits(128, 4));
  const std::vector<PortType> types(4, plain);
  DesignBuilder design(store);
  auto core = take(design.createSpatialCore(
      "seed-tag-equality", std::vector<PortType>(5, plain), types));
  const auto throughTag = [&](SpatialValue input) {
    const auto packed = take(core.addBoundary(
        {input}, BoundarySpec::s2tWithConfiguredTag(plain, tagged)));
    return take(
        core.addBoundary({packed[0]}, BoundarySpec::t2s(tagged, {plain})))[0];
  };
  const auto startInput = throughTag(take(core.input(0)));
  const auto split = take(
      core.addSwitch({take(core.input(1))},
                     SwitchSpec::spatial({plain}, {plain, plain}, {{0}, {0}})));
  const auto value = take(core.addSwitch(
      {split[0], throughTag(split[1]), take(core.input(4))},
      SwitchSpec::spatial({plain, plain, plain}, {plain}, {{0, 1, 2}})));
  auto pe = take(core.addPe(
      {startInput, value[0], take(core.input(2)), take(core.input(3))},
      PeSpec::spatial(types, types)));
  std::vector<PeValue> inputs;
  for (unsigned index = 0; index < types.size(); ++index)
    inputs.push_back(take(pe.input(index)));
  addTokenSyncFu(pe, inputs, plain,
                 ::fabric::oneCycleElasticOperationResourceContract());
  requireSuccess(pe.close());
  std::vector<SpatialValue> outputs;
  for (unsigned index = 0; index < types.size(); ++index)
    outputs.push_back(take(pe.output(index)));
  requireSuccess(core.close(outputs));
  const auto fabricDesign = take(std::move(design).finalize());
  const auto &fabric = fabricDesign.roots().front().view();

  auto resolved = buildSpatialPnrTestResolvedConfig();
  resolved.dse.techMapping.candidatePublicationLimit = 1;
  const auto techConfig =
      take(mapping::projectResolvedTechMappingConfigView(resolved));
  const std::array covers = {dataflow.graphs().front().ref};
  const auto generated = mapping::generateTechMappings(
      {dataflow, covers, fabric, techConfig, store});
  const auto *candidates =
      std::get_if<mapping::GeneratedTechMappings>(&generated);
  if (!candidates || candidates->candidates.size() != 1)
    fail("seed tag equality fixture did not generate one TechMapping");
  const auto tech =
      take(mapping::importTechMapping(candidates->candidates.front(), store));
  const auto nets = tech.view().residualLogicalNets();
  const auto ingressNet = [&](auto matches) {
    const auto net = llvm::find_if(nets, [&](const auto &net) {
      const auto *ingress =
          std::get_if<::dataflow::GraphIngressTokenRef>(&net.producer);
      return ingress && matches(*ingress);
    });
    if (net == nets.end())
      fail("seed tag equality fixture lost an ingress net");
    return static_cast<pnr::PnrIndex>(net - nets.begin());
  };
  const auto startNet = ingressNet([](const auto &ingress) {
    return std::holds_alternative<::dataflow::GraphStartTokenRef>(ingress);
  });
  const auto valueNet = ingressNet([](const auto &ingress) {
    const auto *value =
        std::get_if<::dataflow::GraphValueInputTokenRef>(&ingress);
    return value && value->ordinal == 0;
  });
  const auto equality = netRelationConstraints<::mapping::ConstraintEqualOp>(
      context, dataflow, tech.view(), fabric, store,
      ::mapping::SpatialConstraintProjection::NetAssignedTagValues,
      {startNet, valueNet});
  const auto config = take(pnr::projectResolvedSpatialPnrConfigView(resolved));
  const auto problem = take(pnr::freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric, config, equality.view()));
  auto start = take(pnr::createCanonicalSpatialCandidate(problem));
  pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*problem));
  auto bindings = take(start->beginMove(scratch));
  requireSuccess(selectReachableGraphBoundaries(*start, bindings, {}, true));
  if (!take(bindings.close()))
    fail("seed tag equality fixture selected cyclic bindings");
  requireSuccess(bindings.commit());
  auto costs = take(pnr::SpatialRouteCostState::create(*start));
  pnr::SpatialPathFinderRouterScratch router;
  requireSuccess(router.prepare(*problem));
  const pnr::SpatialPathFinderRoutingLimits limits{10000, 1, 1, 1};
  auto result = router.routeToClosure(*start, scratch, costs, limits, {});
  if (result)
    fail("seed routing admitted unequal tag sets");
  requireSuccess(llvm::handleErrors(
      result.takeError(),
      [](const pnr::SpatialPathFinderClosureFailure &failure) {
        if (failure.kind() !=
            pnr::SpatialPathFinderClosureFailure::Kind::NonClosure)
          fail("seed tag relation returned the wrong typed outcome");
      }));
  if (!start->routeTree(startNet).isUnrouted() ||
      !start->routeTree(valueNet).isUnrouted())
    fail("seed tag non-closure retained provisional routes");
  requireSuccess(start->verify());

  // The same attachments and equality are feasible through the tagged detour.
  const auto traversals = problem->routing().traversals();
  const auto switchLeg = [](const auto &traversal) {
    return std::get_if<fabric::FabricSwitchTraversalPayload>(
        &traversal.reference.payload);
  };
  const auto taggedBranch =
      llvm::find_if(traversals, [&](const auto &traversal) {
        const auto *leg = switchLeg(traversal);
        return leg && leg->output == 1;
      });
  if (taggedBranch == traversals.end())
    fail("seed tag equality fixture lost its tagged branch");
  const auto bypass = llvm::find_if(traversals, [&](const auto &traversal) {
    const auto *leg = switchLeg(traversal);
    return leg && leg->owner == switchLeg(*taggedBranch)->owner &&
           leg->output == 0;
  });
  if (bypass == traversals.end())
    fail("seed tag equality fixture lost its untagged bypass");
  auto detour = take(start->beginMove(scratch));
  using Requirement = pnr::SpatialRoutingClosureRequirement;
  take(router.routeToClosureInMove(
      detour, *start, costs, limits, {}, {}, Requirement::Final, 0,
      pnr::SpatialTraversalRouteCut{
          valueNet, std::nullopt,
          static_cast<pnr::PnrIndex>(bypass - traversals.begin())}));
  if (!take(detour.close()))
    fail("tagged detour selected a handshake cycle");
  requireSuccess(detour.commit());
  requireSuccess(start->verify());
  const auto tags = start->tagValues(valueNet);
  if (tags.size() != 1 || !tags.front() || start->tagValues(startNet) != tags)
    fail("tagged detour did not realize equal nonempty tag sets");

  // Explicitly changing just one value contradicts the matched tag sets.
  pnr::SpatialActionExecutorScratch executor;
  requireSuccess(executor.prepare(*start));
  const llvm::APInt differentTag(4, tags.front()->isZero() ? 1 : 0);
  const pnr::SpatialMappingAction explicitTag =
      pnr::SpatialTransportRoutingAction{
          pnr::SpatialPhysicalTagAction{valueNet, 0, differentTag}};
  auto rejected = executor.probe(*start, explicitTag);
  if (rejected)
    fail("explicit tag Action admitted unequal tag sets");
  requireSuccess(llvm::handleErrors(
      rejected.takeError(),
      [](const pnr::SpatialActionTransitionFailure &failure) {
        if (failure.kind() !=
            pnr::SpatialActionTransitionFailureKind::IntrinsicInvalid)
          fail("explicit tag relation returned the wrong typed outcome");
      }));
  requireSuccess(start->verify());

  const pnr::SpatialMappingAction rerouteStart =
      pnr::SpatialTransportRoutingAction{
          pnr::SpatialWholeNetRoutingAction{startNet}};
  // Rerouting the peer leaves its tag to the automatic assignment. It can
  // match the explicit value, so the observed mismatch is incomplete.
  const std::array mixedActions{rerouteStart, explicitTag};
  auto mixed = executor.probeBatch(*start, mixedActions);
  if (mixed)
    fail("mixed tag and reroute batch admitted unequal tag sets");
  requireSuccess(llvm::handleErrors(
      mixed.takeError(),
      [](const pnr::SpatialActionTransitionFailure &failure) {
        if (failure.kind() ==
            pnr::SpatialActionTransitionFailureKind::IntrinsicInvalid)
          fail("mixed tag relation was classified as intrinsically invalid");
        if (failure.kind() !=
            pnr::SpatialActionTransitionFailureKind::WorkLimit)
          fail("mixed tag relation returned the wrong typed outcome");
      }));
  requireSuccess(start->verify());

  // The whole-net reroute rebuilds the route. Its tag-set violation remains
  // incomplete even though the batch pins its only segment.
  const std::array pinnedRerouteActions{
      rerouteStart,
      pnr::SpatialMappingAction{pnr::SpatialTransportRoutingAction{
          pnr::SpatialPhysicalTagAction{startNet, 0, differentTag}}}};
  auto pinnedReroute = executor.probeBatch(*start, pinnedRerouteActions);
  if (pinnedReroute)
    fail("pinned reroute admitted unequal tag sets");
  requireSuccess(llvm::handleErrors(
      pinnedReroute.takeError(),
      [](const pnr::SpatialActionTransitionFailure &failure) {
        if (failure.kind() ==
            pnr::SpatialActionTransitionFailureKind::IntrinsicInvalid)
          fail("pinned reroute tag relation was classified as intrinsically "
               "invalid");
        if (failure.kind() !=
            pnr::SpatialActionTransitionFailureKind::WorkLimit)
          fail("pinned reroute tag relation did not report a work limit");
      }));
  requireSuccess(start->verify());

  // The first repair restores an independent start route without adding
  // traversal claims. Final routing cannot close the value route from input
  // 3. Exact repair can move its source to either input 1 or input 4, but both
  // legal assignments add claims and enter the fallback selection.
  const auto boundaries = problem->ports().graphBoundaries();
  const auto valueBoundary =
      llvm::find_if(boundaries, [&](const auto &boundary) {
        return boundary.logicalNet == valueNet;
      });
  if (valueBoundary == boundaries.end())
    fail("value net has no boundary to reassign");
  const auto valueSource =
      static_cast<pnr::PnrIndex>(valueBoundary - boundaries.begin());
  const auto inputOption = [&](unsigned port) {
    return take(moduleBoundaryAttachmentOption(
        fabric, *problem, *valueBoundary, fabric::FabricPortDirection::Input,
        port));
  };
  const auto unattached = inputOption(3);
  const auto options = problem->ports().attachmentOptions();
  const std::array alternates{
      std::pair{valueNet, options[unattached].endpoint},
      std::pair{valueNet, options[inputOption(4)].endpoint}};
  const auto constraints = pinRepairBindings(
      store, context, dataflow, tech.view(), fabric, *start, alternates);
  auto fallbackConfig = resolved;
  auto &catalogs = fallbackConfig.dse.objectiveCatalogs;
  catalogs.weightedLevels.insert(catalogs.weightedLevels.begin(), {{{2, 1}}});
  catalogs.totalOrderings[0].weightedLevels = {0, 1};
  fallbackConfig.dse.spatialPnr.objectiveSelection.selectedSearchEnergy = 1;
  auto routed = take(start->snapshot());
  const auto makeCandidate = [&](std::uint64_t ceiling) {
    fallbackConfig.dse.spatialPnr.search.exactRepair.maxRouteExpansions =
        ceiling;
    routed.problem = take(pnr::freezeSpatialPnrProblem(
        dataflow, tech.view(), fabric,
        take(pnr::projectResolvedSpatialPnrConfigView(fallbackConfig)),
        constraints.view()));
    auto candidate = take(pnr::SpatialCandidateState::materialize(routed));
    pnr::SpatialCandidateScratch candidateScratch;
    requireSuccess(candidateScratch.prepare(*routed.problem));
    auto release = take(candidate->beginMove(candidateScratch));
    requireSuccess(release.ripUpWholeRoute(startNet));
    requireSuccess(release.ripUpWholeRoute(valueNet));
    requireSuccess(release.setGraphBoundaryAttachment(valueSource, unattached));
    requireSuccess(release.commit());
    return candidate;
  };
  const auto runTail = [](pnr::SpatialCandidateState &candidate,
                          pnr::SpatialPnrGenerationAccounting &work,
                          pnr::SpatialRestartTailTiming &timing) {
    pnr::SpatialRestartTailScratch tail;
    return tail.run(candidate, 0, pnr::SpatialSlotHandoff::RepairReady, work,
                    {}, &timing);
  };
  using TailKind = pnr::SpatialRestartTailResult::Kind;
  auto full =
      makeCandidate(config.policy().search.exactRepair.maxRouteExpansions);
  pnr::SpatialPnrGenerationAccounting fullWork;
  pnr::SpatialRestartTailTiming fullTiming;
  const auto uncapped = runTail(*full, fullWork, fullTiming);
  if (uncapped.kind != TailKind::Candidate || uncapped.terminationCause ||
      fullWork.exactRepairInvocations != 2 ||
      fullTiming.exactRepairRouteExpansions != 54 ||
      fullTiming.exactRepairReplayExpansions != 15)
    fail("tagged routes did not establish a restart fallback: " +
         uncapped.diagnostic + " (" +
         llvm::Twine(fullWork.exactRepairInvocations) + " repairs, " +
         llvm::Twine(fullTiming.exactRepairRouteExpansions) + " search, " +
         llvm::Twine(fullTiming.exactRepairReplayExpansions) + " replay)");
  auto critical = makeCandidate(fullTiming.exactRepairRouteExpansions);
  pnr::SpatialPnrGenerationAccounting criticalWork;
  pnr::SpatialRestartTailTiming criticalTiming;
  const auto justEnough = runTail(*critical, criticalWork, criticalTiming);
  std::vector<std::uint8_t> fullBytes, criticalBytes;
  take(full->snapshot()).encode(fullBytes);
  take(critical->snapshot()).encode(criticalBytes);
  if (justEnough.kind != TailKind::Candidate || justEnough.terminationCause ||
      criticalWork.exactRepairInvocations != fullWork.exactRepairInvocations ||
      criticalTiming.exactRepairRouteExpansions !=
          fullTiming.exactRepairRouteExpansions ||
      criticalTiming.exactRepairReplayExpansions !=
          fullTiming.exactRepairReplayExpansions ||
      criticalBytes != fullBytes)
    fail("a complete search at the ceiling changed the legal fallback");

  // A smaller budget stops in the second repair's last probe. It retains
  // the earlier legal fallback, which has a different replay cost.
  const auto ceiling = fullTiming.exactRepairRouteExpansions - 1;
  auto bounded = makeCandidate(ceiling);
  pnr::SpatialPnrGenerationAccounting boundedWork;
  pnr::SpatialRestartTailTiming boundedTiming;
  const auto retained = runTail(*bounded, boundedWork, boundedTiming);
  if (retained.kind != TailKind::Candidate ||
      retained.terminationCause !=
          mapping_debug::ClosureStatus::RouteExpansionBudgetExhausted ||
      boundedWork.exactRepairInvocations != 2 ||
      boundedTiming.exactRepairRouteExpansions != ceiling ||
      boundedTiming.exactRepairReplayExpansions != 17)
    fail("the restart did not publish its retained fallback at the ceiling: " +
         retained.diagnostic + " (" +
         llvm::Twine(boundedWork.exactRepairInvocations) + " repairs, " +
         llvm::Twine(boundedTiming.exactRepairRouteExpansions) + " search, " +
         llvm::Twine(boundedTiming.exactRepairReplayExpansions) + " replay)");
  const auto published = take(pnr::finalizeSpatialMappingCandidate(
      *bounded, dataflow, tech.view(), fabric, constraints.view(), store));
  const auto &valueProducer =
      problem->transfers().logicalNets()[valueNet].producer;
  const auto publishedRoutes = published.view().routeTrees();
  const auto valueRoute =
      llvm::find_if(publishedRoutes, [&](const auto &route) {
        return route.logicalNet == valueProducer;
      });
  const auto retainedEndpoint = options[inputOption(1)].endpoint;
  const auto &retainedSource =
      problem->routing().routingEndpoints()[retainedEndpoint].reference;
  if (valueRoute == publishedRoutes.end() ||
      valueRoute->rootEndpoint != retainedSource)
    fail("the published fallback did not bind the value source to input 1");
  requireSuccess(mapping::admitSpatialMappingConstraints(
      dataflow, tech.view(), fabric, constraints.view(), published.view()));
}

} // namespace

void exerciseSpatialPathFinderRouteAlternatives(ArtifactStore &store,
                                                mlir::MLIRContext &context) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(syncGraph, &context);
  if (!module)
    fail("cannot parse the negotiated-route Dataflow");
  auto dataflowArtifact = take(dataflow::finalizeCanonicalDataflow(*module));
  take(dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  const auto &dataflow = dataflowArtifact.view();
  exerciseSpatialSeedTagEquality(store, context, dataflow);
  exerciseReroutedHandshakeCycle(store, context, dataflow);
  exerciseRecoloredHandshakeCycle(store, context);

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
  const auto [ingressNets, directOutputNet] =
      selectSyncAttachments(fabric, *problem, move);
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
    if (directOutputNet == pnr::getInvalidPnrIndex())
      fail("route-relation fixture lost its direct output");
    const auto equalConstraints =
        netRelationConstraints<::mapping::ConstraintEqualOp>(
            context, dataflow, tech.view(), fabric, store,
            ::mapping::SpatialConstraintProjection::NetTraversalResourceStates,
            {ingressNets[0], directOutputNet});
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
  {
    auto start = makeStart();
    const auto reroutedNet = ingressNets[0];
    const auto pinnedNet = ingressNets[1];
    const llvm::APInt pin(4, 15);
    auto select = take(start->beginMove(scratch));
    requireSuccess(select.setPhysicalTagValue(pinnedNet, 0, pin));
    requireSuccess(select.commit());

    pnr::SpatialActionExecutorScratch executor;
    requireSuccess(executor.prepare(*start));
    auto explicitOnly = take(executor.probe(
        *start, pnr::SpatialTransportRoutingAction{
                    pnr::SpatialPhysicalTagAction{pinnedNet, 0, pin}}));
    if (!explicitOnly.isSemanticNoop())
      fail("selecting the current tag alone changed the candidate");
    requireSuccess(explicitOnly.discard());

    std::vector<pnr::PnrIndex> omitted;
    start->routeTree(reroutedNet)
        .visitPrivateSinkTraversals(0, [&](pnr::PnrIndex traversal) {
          if (problem->routing().traversals()[traversal].reference.kind() !=
              fabric::FabricPhysicalTraversalKind::PointConnection)
            omitted.push_back(traversal);
        });
    auto costs = take(pnr::SpatialRouteCostState::create(*start));
    pnr::SpatialNetRouterScratch router;
    requireSuccess(router.prepare(*problem));
    requireSuccess(router.beginConstraintSweep(reroutedNet));
    auto move = take(start->beginMove(scratch));
    requireSuccess(move.setPhysicalTagValue(pinnedNet, 0, pin));
    requireSuccess(costs.selectLogicalNet(reroutedNet));
    take(router.routeWholeNet(move, *start, costs, reroutedNet, endpointLimit,
                              std::nullopt, omitted));
    requireSuccess(costs.acceptSelectedLogicalNet());
    requireSuccess(router.finishConstraintNet(reroutedNet));
    requireSuccess(move.commit());
    const auto tags = start->tagValues(pinnedNet);
    if (tags.size() != 1 || !tags.front() ||
        ::fabric::comparePhysicalTagValues(*tags.front(), pin) != 0)
      fail("rerouting a peer overwrote an explicit tag pin");
    requireSuccess(start->verify());
  }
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
