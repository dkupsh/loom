#include "SpatialRouteVerificationTestSupport.h"

#include "ADG/Builder.h"
#include "Fabric/IR/OperationResourceContract.h"
#include "Fabric/Identity/FabricRefBytes.h"
#include "Mapping/Artifact/RouteTreeVerification.h"
#include "Mapping/Artifact/SpatialRouteStreamVerification.h"
#include "Mapping/Tech/TechMappingGenerator.h"
#include "PnR/SpatialCandidateInitializer.h"
#include "PnR/SpatialGlobalRoutingClosure.h"
#include "SpatialCandidateSelectionTestSupport.h"
#include "TechMappingCandidateTestSupport.h"
#include "TemporalMappingFabricTestSupport.h"

#include "mlir/IR/Builders.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstdlib>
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

loom::fabric::FinalizedFabricRoot
buildSharedStreamFabric(const loom::ArtifactStore &store,
                        SharedStreamFixture fixture) {
  using namespace loom::adg;
  const auto bits = take(PortType::bits(128));
  const auto tagged = take(PortType::taggedBits(128, 128));
  const std::vector<PortType> peTypes(4, bits);
  const bool split = fixture == SharedStreamFixture::SplitBoundary;
  const std::vector<PortType> boundaryOutputs(split ? 2 : 1, bits);
  std::vector<PortType> moduleInputs(2, tagged);
  moduleInputs.insert(moduleInputs.end(),
                      peTypes.size() - boundaryOutputs.size(), bits);
  DesignBuilder design(store);
  auto core =
      take(design.createSpatialCore("shared-stream", moduleInputs, peTypes));
  auto merged = take(core.addSwitch(
      {take(core.input(0)), take(core.input(1))},
      SwitchSpec::temporal({tagged, tagged}, {tagged}, {{0, 1}}, 2,
                           ::fabric::TemporalSwitchFixedPriority{{0, 1}})));
  auto untagged = take(core.addBoundary(
      {merged[0]}, BoundarySpec::t2s(tagged, boundaryOutputs)));
  std::vector<SpatialValue> peInputs(untagged.values().begin(),
                                     untagged.values().end());
  if (split)
    for (SpatialValue &input : peInputs)
      input = take(core.addFifo(input, FifoSpec{bits, 2, false, std::nullopt}))
                  .value();
  for (std::size_t input = 2; input < moduleInputs.size(); ++input)
    peInputs.push_back(take(core.input(input)));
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

} // namespace

void loom::test::exerciseSpatialRouteStreamVerification(
    mlir::MLIRContext &context,
    const ::dataflow::CanonicalDataflowArtifact &dataflowArtifact,
    const ArtifactStore &store) {
  take(::dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  const auto &dataflow = dataflowArtifact.view();
  for (const auto fixture : {SharedStreamFixture::SplitBoundary,
                             SharedStreamFixture::SpatialPeIngress}) {
    const auto fabric = buildSharedStreamFabric(store, fixture);
    auto config = buildSpatialPnrTestResolvedConfig();
    config.dse.techMapping.candidatePublicationLimit = 1;
    const auto techConfig =
        take(mapping::projectResolvedTechMappingConfigView(config));
    const std::array graphs{dataflow.graphs().front().ref};
    const auto generated = mapping::generateTechMappings(
        {dataflow, graphs, fabric.view(), techConfig, store});
    const auto *techCandidates =
        std::get_if<mapping::GeneratedTechMappings>(&generated);
    if (!techCandidates || techCandidates->candidates.size() != 1)
      fail("stream fixture did not produce one TechMapping");
    const auto tech = take(
        mapping::importTechMapping(techCandidates->candidates.front(), store));
    const auto constraints = buildSpatialMappingConstraints(
        context, dataflow, tech.view(), fabric.view(), store);
    const auto pnrConfig =
        take(pnr::projectResolvedSpatialPnrConfigView(config));
    const auto problem = take(pnr::freezeSpatialPnrProblem(
        dataflow, tech.view(), fabric.view(), pnrConfig, constraints.view()));
    auto candidate = take(pnr::createCanonicalSpatialCandidate(problem));
    pnr::SpatialCandidateScratch scratch;
    requireSuccess(scratch.prepare(*problem));
    auto move = take(candidate->beginMove(scratch));
    auto selections = llvm::to_vector(candidate->portAttachmentSelections());
    for (auto [ordinal, demand] :
         llvm::enumerate(problem->ports().portDemands())) {
      const auto *operand =
          std::get_if<::dataflow::ActorTokenOperandRef>(&demand.terminal);
      if (!operand)
        continue;
      const auto &domain =
          problem->ports().placementDomains()[demand.placementDomainOffset];
      auto options = problem->ports().attachmentOptions().slice(
          domain.attachmentOptionOffset, domain.attachmentOptionCount);
      const auto port =
          fixture == SharedStreamFixture::SplitBoundary ? operand->ordinal : 0;
      const auto choice = llvm::find_if(options, [&](const auto &option) {
        return problem->routing()
                   .routingEndpoints()[option.endpoint]
                   .reference.ordinal == port;
      });
      if (choice == options.end())
        fail("stream fixture lost its exact PE ingress");
      selections[ordinal] =
          domain.attachmentOptionOffset + (choice - options.begin());
      requireSuccess(move.setPortAttachment(ordinal, selections[ordinal]));
    }
    requireSuccess(
        selectReachableGraphBoundaries(*candidate, move, selections, true));
    auto closed = move.close();
    if (fixture == SharedStreamFixture::SpatialPeIngress) {
      if (closed)
        fail(
            "native attachment admitted distinct nets at one Spatial PE input");
      requireStreamRejection(closed.takeError(), fixture);
      continue;
    }
    if (!take(std::move(closed)))
      fail("stream fixture attachment closes a handshake cycle");
    requireSuccess(move.commit());
    pnr::SpatialGlobalRoutingClosureScratch routing;
    requireSuccess(routing.run(*candidate));
    if (candidate->unroutedObligationCount() != 0)
      fail("stream fixture did not route both operand nets");
    requireStreamRejection(candidate->verify(), fixture);
  }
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
