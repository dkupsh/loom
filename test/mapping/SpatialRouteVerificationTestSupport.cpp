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
#include "PnR/SpatialGlobalRoutingClosure.h"
#include "PnR/SpatialPnrGenerator.h"
#include "SpatialCandidateSelectionTestSupport.h"
#include "TechMappingCandidateTestSupport.h"
#include "TemporalMappingFabricTestSupport.h"

#include "mlir/IR/Builders.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstdlib>
#include <memory>
#include <numeric>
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

void requireRejectedTransition(llvm::Error error, llvm::StringRef context) {
  if (!error)
    fail(context);
  requireSuccess(llvm::handleErrors(
      std::move(error),
      [&](const loom::pnr::SpatialActionTransitionFailure &failure) {
        if (failure.kind() !=
            loom::pnr::SpatialActionTransitionFailureKind::IntrinsicInvalid)
          fail(context);
      }));
}

/// Two tagged graph inputs merge in one Temporal switch ahead of a t2s.
///
/// With a split t2s, each output feeds a FIFO and then a Spatial switch that
/// reaches PE inputs `j` and `j + 2`. A strict FIFO cannot carry two nets, so
/// without `bypass` every mapping either shares a FIFO or delivers distinct
/// nets on opposite split outputs. `bypass` adds a second switch output with
/// a longer drop-tag path into the Spatial switch of that split output, so
/// whichever net attaches there can leave the split to the other net.
///
/// The drop-tag form instead feeds PE input 0 only; the other PE inputs take
/// untagged graph inputs.
loom::fabric::FinalizedFabricRoot
buildSharedStreamFabric(const loom::ArtifactStore &store,
                        SharedStreamFixture fixture,
                        std::optional<unsigned> bypass = std::nullopt) {
  using namespace loom::adg;
  const auto bits = take(PortType::bits(128));
  const auto tagged = take(PortType::taggedBits(128, 128));
  const std::vector<PortType> peTypes(4, bits);
  const bool split = fixture == SharedStreamFixture::SplitBoundary;
  std::vector<PortType> moduleInputs(2, tagged);
  if (!split)
    moduleInputs.insert(moduleInputs.end(), peTypes.size() - 1, bits);
  DesignBuilder design(store);
  auto core =
      take(design.createSpatialCore("shared-stream", moduleInputs, peTypes));
  const std::vector<PortType> mergedOutputs(bypass ? 2 : 1, tagged);
  auto merged = take(core.addSwitch(
      {take(core.input(0)), take(core.input(1))},
      SwitchSpec::temporal(
          {tagged, tagged}, mergedOutputs,
          std::vector<std::vector<std::uint32_t>>(mergedOutputs.size(), {0, 1}),
          2, ::fabric::TemporalSwitchFixedPriority{{0, 1}})));
  std::optional<SpatialValue> bypassed;
  if (bypass) {
    bypassed =
        take(core.addBoundary({merged[1]}, BoundarySpec::t2s(tagged, {bits})))
            .front();
    for (unsigned stage = 0; stage != 3; ++stage)
      bypassed =
          take(core.addFifo(*bypassed, FifoSpec{bits, 2, false, std::nullopt}))
              .value();
  }
  const std::vector<PortType> boundaryOutputs(split ? 2 : 1, bits);
  auto untagged = take(core.addBoundary(
      {merged[0]}, BoundarySpec::t2s(tagged, boundaryOutputs)));
  std::vector<SpatialValue> peInputs(peTypes.size());
  if (split) {
    for (unsigned leg = 0; leg != 2; ++leg) {
      std::vector<SpatialValue> switchInputs{
          take(core.addFifo(untagged[leg],
                            FifoSpec{bits, 2, false, std::nullopt}))
              .value()};
      if (bypass == leg)
        switchInputs.push_back(*bypassed);
      std::vector<std::uint32_t> switchSources(switchInputs.size());
      std::iota(switchSources.begin(), switchSources.end(), 0);
      auto fanout = take(core.addSwitch(
          switchInputs,
          SwitchSpec::spatial(std::vector<PortType>(switchInputs.size(), bits),
                              {bits, bits}, {switchSources, switchSources})));
      peInputs[leg] = fanout[0];
      peInputs[leg + 2] = fanout[1];
    }
  } else {
    peInputs.front() = untagged[0];
    for (std::size_t input = 1; input < peTypes.size(); ++input)
      peInputs[input] = take(core.input(input + 1));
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
  if (operands.size() != 2)
    fail("stream fixture lost one of its two operand demands");
  return {operands[0].second, operands[1].second};
}

/// Attaches operand `i` to PE input `ports[i]` with distinct graph inputs
/// that reach PE inputs `reachablePorts`, then closes and commits the move.
void attachOperands(loom::pnr::SpatialCandidateState &candidate,
                    loom::pnr::SpatialCandidateScratch &scratch,
                    std::array<loom::fabric::FabricOrdinal, 2> ports,
                    std::array<loom::fabric::FabricOrdinal, 2> reachablePorts) {
  const auto &problem = candidate.problem();
  const auto demands = operandDemands(problem);
  auto reachable = llvm::to_vector(candidate.portAttachmentSelections());
  auto move = take(candidate.beginMove(scratch));
  for (unsigned operand = 0; operand != 2; ++operand) {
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

/// Search on a split t2s must treat opposite outputs for distinct nets like
/// any other routing conflict: take a legal bypass when one exists, and end
/// with a typed rejection or incomplete outcome when none does.
void exerciseSplitBoundarySearch(
    mlir::MLIRContext &context,
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const loom::ArtifactStore &store, std::optional<unsigned> bypass) {
  const auto fixture = freezeSharedStream(
      context, dataflow, store,
      buildSharedStreamFabric(store, SharedStreamFixture::SplitBoundary,
                              bypass));
  auto candidate =
      take(loom::pnr::createCanonicalSpatialCandidate(fixture->problem));
  loom::pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*fixture->problem));
  attachOperands(*candidate, scratch, {0, 1}, {0, 1});
  loom::pnr::SpatialGlobalRoutingClosureScratch routing;
  auto closure = routing.run(*candidate);
  const auto outcome = generateSharedStreamMappings(dataflow, *fixture, store);
  if (!bypass) {
    requireRejectedTransition(
        std::move(closure),
        "global closure did not reject the only split stream selection");
    if (candidate->unroutedObligationCount() == 0)
      fail("rejected global closure retained its routes");
    requireSuccess(candidate->verify());
    if (!std::holds_alternative<loom::pnr::IncompleteSpatialPnrGeneration>(
            outcome))
      fail("Spatial PnR did not end incomplete without a legal split stream");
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
  requireRejectedTransition(
      probe ? llvm::Error::success() : probe.takeError(),
      "explicit attachment probe admitted a shared Spatial PE input");
  if (candidate->portAttachment(demands[1]) == sharedIngress)
    fail("rejected attachment probe changed the candidate");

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
