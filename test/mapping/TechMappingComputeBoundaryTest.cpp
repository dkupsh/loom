#include "TechMappingArtifactTestSupport.h"

#include "ADG/Builtin.h"
#include "Common/ArtifactStore.h"
#include "Config/ResolvedConfig.h"
#include "Mapping/Artifact/MappingConstraintSet.h"
#include "Mapping/Artifact/SpatialPhysicalDemandProjection.h"
#include "PnR/PnrConfig.h"
#include "PnR/SpatialActionExecutor.h"
#include "PnR/SpatialAnnealingSearch.h"
#include "PnR/SpatialCandidateInitializer.h"
#include "PnR/SpatialCandidateState.h"
#include "PnR/SpatialExactRepair.h"
#include "PnR/SpatialPathFinderRouter.h"
#include "PnR/SpatialPnrGenerator.h"
#include "PnR/SpatialPnrProblem.h"

#include "HandshakeProjectionTestSupport.h"
#include "TechMappingCandidateTestSupport.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>

namespace loom::test::tech_mapping_artifact {
namespace {

[[noreturn]] void fail(llvm::StringRef message) {
  llvm::errs() << "tech mapping compute boundary test: " << message << '\n';
  std::exit(1);
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    fail(llvm::toString(value.takeError()));
  return std::move(*value);
}

template <typename T> bool rejected(llvm::Expected<T> value) {
  if (value)
    return false;
  llvm::consumeError(value.takeError());
  return true;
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
            "loom-tech-mapping-compute-boundary", path))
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

} // namespace

void temporalDispatchProjectionFollowsFabricPolicy() {
  TemporaryDirectory directory;
  loom::ArtifactStore store(directory.path());
  auto design = loom::test::buildTemporalCapacityFabric(store);
  const auto &fabric = design.roots().front().view();
  if (fabric.peOccurrences().empty() || fabric.fuOccurrences().empty())
    fail("temporal dispatch fixture has no PE or FU occurrence");
  const auto pe = fabric.peOccurrences().front();
  const auto fu = llvm::find_if(fabric.fuOccurrences(), [&](const auto &item) {
    return fabric.parentPeOf(item) == pe;
  });
  if (fu == fabric.fuOccurrences().end() ||
      fabric.peResidentContextCount(pe) != 2)
    fail("temporal dispatch fixture changed its resident domain");

  const std::vector<loom::mapping::SpatialComputeBindingView> bindings = {
      {1, *fu, {pe, 1}, {}},
      {0, *fu, {pe, 0}, {}},
  };
  const auto domains = take(
      loom::mapping::deriveSpatialTemporalPeDispatchDomains(fabric, bindings));
  if (domains.size() != 1 || domains.front().pe != pe ||
      domains.front().allocationUnit != 0 ||
      domains.front().resetPosition != 0 ||
      domains.front().candidates.size() != 2)
    fail("temporal dispatch projection changed its shared service domain");
  for (std::uint32_t position = 0; position != 2; ++position) {
    const auto &candidate = domains.front().candidates[position];
    if (candidate.context != loom::fabric::InstructionContextRef{pe, position} ||
        candidate.fu != *fu || candidate.realization != position)
      fail("temporal dispatch projection followed Mapping insertion order");
  }
}

void temporalIngressServiceAdmission() {
  TemporaryDirectory directory;
  loom::ArtifactStore store(directory.path());
  mlir::MLIRContext context = makeComputeBoundaryContext();
  auto dataflowArtifact = buildComputeFanoutDataflow(context);
  take(dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  const auto &dataflow = dataflowArtifact.view();
  auto design = loom::test::buildTemporalCapacityFabric(store);
  const auto &fabric = design.roots().front();
  auto mapping = parseTechMapping(
      context, computeFanoutMappingText(dataflow, fabric.view()));
  if (!mapping)
    fail("fanout TechMapping fixture did not parse");
  auto techRoots = mapping->getOps<::mapping::TechOp>();
  auto tech = take(loom::mapping::finalizeTechMapping(
      *techRoots.begin(), dataflow, fabric.view(), store));
  auto constraintModule = parseTechMapping(
      context, spatialConstraintMappingText(dataflow, tech.view(),
                                            fabric.view(), /*clauses=*/""));
  if (!constraintModule)
    fail("fanout Spatial constraint fixture did not parse");
  auto constraintRoots =
      constraintModule->getOps<::mapping::ConstraintsSpatialOp>();
  auto constraints = take(loom::mapping::finalizeSpatialMappingConstraintSet(
      *constraintRoots.begin(), dataflow, tech.view(), fabric.view(), store));
  const auto config = take(loom::pnr::projectResolvedSpatialPnrConfigView(
      loom::test::buildSpatialPnrTestResolvedConfig()));
  auto problem = take(loom::pnr::freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric.view(), config, constraints.view()));
  auto candidate = take(loom::pnr::createCanonicalSpatialCandidate(problem));
  loom::pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*problem));

  std::optional<loom::pnr::PnrIndex> fanoutNet;
  for (auto [ordinal, net] :
       llvm::enumerate(problem->transfers().logicalNets()))
    if (net.sinkCount == 2) {
      if (fanoutNet)
        fail("fanout fixture has more than one multicast logical net");
      fanoutNet = static_cast<loom::pnr::PnrIndex>(ordinal);
    }
  if (!fanoutNet)
    fail("fanout fixture has no two-sink logical net");
  const auto &net = problem->transfers().logicalNets()[*fanoutNet];
  const auto sinkBindings = problem->transfers().logicalNetSinkBindings();
  const auto lhsBinding = sinkBindings[net.sinkOffset];
  const auto rhsBinding = sinkBindings[net.sinkOffset + 1];
  if (lhsBinding.kind !=
          loom::pnr::FrozenSpatialTerminalBindingKind::PortDemand ||
      rhsBinding.kind !=
          loom::pnr::FrozenSpatialTerminalBindingKind::PortDemand)
    fail("fanout sinks are not compute PortDemands");

  const auto &realization =
      problem->realizations().computeRealizations().front();
  std::optional<loom::pnr::SpatialComputeBindingSelection> selectedBinding;
  std::vector<loom::pnr::PnrIndex> conflicting;
  std::vector<loom::pnr::PnrIndex> legal;
  for (loom::pnr::PnrIndex placement = realization.placementOffset;
       placement != realization.placementOffset + realization.placementCount &&
       !selectedBinding;
       ++placement) {
    const auto &placementRecord =
        problem->realizations().computePlacements()[placement];
    const auto domainFor = [&](loom::pnr::PnrIndex demand) -> const auto & {
      const auto &record = problem->ports().portDemands()[demand];
      return problem->ports()
          .placementDomains()[record.placementDomainOffset + placement -
                              realization.placementOffset];
    };
    const auto &lhsDomain = domainFor(lhsBinding.index);
    const auto &rhsDomain = domainFor(rhsBinding.index);
    const auto options = problem->ports().attachmentOptions();
    std::optional<std::pair<loom::pnr::PnrIndex, loom::pnr::PnrIndex>> conflict;
    for (loom::pnr::PnrIndex lhs = lhsDomain.attachmentOptionOffset;
         lhs != lhsDomain.attachmentOptionOffset +
                    lhsDomain.attachmentOptionCount &&
         !conflict;
         ++lhs)
      for (loom::pnr::PnrIndex rhs = rhsDomain.attachmentOptionOffset;
           rhs !=
           rhsDomain.attachmentOptionOffset + rhsDomain.attachmentOptionCount;
           ++rhs)
        if (options[lhs].sharedOperandEnqueueUnit &&
            options[lhs].sharedOperandEnqueueUnit ==
                options[rhs].sharedOperandEnqueueUnit &&
            options[lhs].endpoint == options[rhs].endpoint) {
          conflict = {lhs, rhs};
          break;
        }
    if (!conflict)
      continue;

    std::vector<loom::pnr::PnrIndex> candidateLegal(
        problem->ports().portDemands().size());
    std::vector<loom::pnr::PnrIndex> usedInputEndpoints;
    std::vector<loom::pnr::PnrIndex> usedOutputEndpoints;
    bool complete = true;
    for (auto [demandOrdinal, demand] :
         llvm::enumerate(problem->ports().portDemands())) {
      const auto &domain =
          domainFor(static_cast<loom::pnr::PnrIndex>(demandOrdinal));
      auto &used = std::holds_alternative<dataflow::ActorTokenOperandRef>(
                       demand.terminal)
                       ? usedInputEndpoints
                       : usedOutputEndpoints;
      const auto available = options.slice(domain.attachmentOptionOffset,
                                           domain.attachmentOptionCount);
      const auto found = llvm::find_if(available, [&](const auto &option) {
        return !llvm::is_contained(used, option.endpoint);
      });
      if (found == available.end()) {
        complete = false;
        break;
      }
      candidateLegal[demandOrdinal] =
          domain.attachmentOptionOffset +
          static_cast<loom::pnr::PnrIndex>(found - available.begin());
      used.push_back(found->endpoint);
    }
    if (!complete)
      continue;
    selectedBinding = loom::pnr::SpatialComputeBindingSelection{
        placement, placementRecord.contextOffset};
    legal = std::move(candidateLegal);
    conflicting = legal;
    conflicting[lhsBinding.index] = conflict->first;
    conflicting[rhsBinding.index] = conflict->second;
  }
  if (!selectedBinding)
    fail("fanout fixture has no shared-service placement with legal fallback");

  {
    auto move = take(candidate->beginMove(scratch));
    requireSuccess(move.setComputeBinding(0, selectedBinding->placement,
                                          selectedBinding->instructionContext));
    for (auto [demand, option] : llvm::enumerate(conflicting))
      requireSuccess(move.setPortAttachment(
          static_cast<loom::pnr::PnrIndex>(demand), option));
    auto closed = move.close();
    if (closed)
      fail("same ingress and enqueue unit escaped PnR admission");
    const std::string message = llvm::toString(closed.takeError());
    if (message.find("hard equality or disjoint relation") == std::string::npos)
      fail("same-service rejection lost its typed binding relation");
    move.rollback();
  }
  {
    auto move = take(candidate->beginMove(scratch));
    requireSuccess(move.setComputeBinding(0, selectedBinding->placement,
                                          selectedBinding->instructionContext));
    for (auto [demand, option] : llvm::enumerate(legal))
      requireSuccess(move.setPortAttachment(
          static_cast<loom::pnr::PnrIndex>(demand), option));
    auto closed = take(move.close());
    if (!closed)
      fail("distinct Temporal ingresses formed a handshake cycle");
    requireSuccess(move.commit());
  }
  requireSuccess(candidate->verify());
}

pnr::SpatialCandidateStateHandle
makeAtomicRepairParent(const pnr::FrozenSpatialPnrProblemHandle &problem) {
  auto candidate = take(pnr::createCanonicalSpatialCandidate(problem));
  const auto &realizations = problem->realizations();
  const auto overuse = problem->capacity().computeInstructionContextOveruse();
  const auto occupied = llvm::find(overuse, 1);
  if (occupied == overuse.end())
    fail("repair handoff fixture has no overused compute context");
  const auto context = static_cast<pnr::PnrIndex>(occupied - overuse.begin());
  const auto placements = realizations.computePlacements();
  const auto placement = llvm::find_if(placements, [&](const auto &choice) {
    return context >= choice.contextOffset &&
           context - choice.contextOffset < choice.contextCount;
  });
  if (placement == placements.end())
    fail("overused context has no owner placement");
  const auto placementOrdinal =
      static_cast<pnr::PnrIndex>(placement - placements.begin());
  const auto ports = problem->ports().portDemands();
  std::vector<pnr::PnrIndex> attachments;
  for (const auto &port : ports)
    attachments.push_back(
        problem->ports()
            .placementDomains()[port.placementDomainOffset + placementOrdinal]
            .attachmentOptionOffset);
  const std::array bindings = {
      pnr::SpatialComputeBindingSelection{placementOrdinal, context}};
  const auto boundaries = candidate->graphBoundaryAttachmentSelections();
  auto parent = take(pnr::SpatialCandidateState::create(
      problem, {bindings, {}, attachments, boundaries, {}, {}, {}, {}, {}}));
  const pnr::SpatialMappingAction route =
      pnr::SpatialTransportRoutingAction{pnr::SpatialGlobalRoutingAction{}};
  pnr::SpatialActionExecutorScratch executor;
  requireSuccess(executor.prepare(*parent));
  auto probe = take(executor.probe(*parent, route));
  requireSuccess(probe.commit());
  return parent;
}

void exerciseScopedSinkSweeps(pnr::SpatialCandidateState &pathFinder,
                              pnr::SpatialCandidateState &sequential) {
  const auto &problem = sequential.problem();
  const auto &routing = problem.routing();
  const auto arcs = routing.routingArcs();
  std::vector<std::pair<pnr::PnrIndex, pnr::PnrIndex>> directSinks;
  for (auto [net, record] :
       llvm::enumerate(problem.transfers().logicalNets())) {
    if (!std::holds_alternative<dataflow::ActorTokenResultRef>(record.producer))
      continue;
    if (record.sinkCount != 1)
      fail("scoped sweep fixture needs single-sink egress nets");
    const auto &tree = sequential.routeTree(net);
    for (auto node = tree.sinkNode(0); node && tree.parentNodeSlot(*node);
         node = tree.parentNodeSlot(*node)) {
      const auto traversal = arcs[tree.node(*node).parentArc].traversal;
      const auto *join =
          std::get_if<loom::fabric::FabricSwitchTraversalPayload>(
              &routing.traversals()[traversal].reference.payload);
      if (!join)
        continue;
      if (join->input != 0)
        fail("repair did not use the direct egress path");
      directSinks.emplace_back(net, traversal);
      break;
    }
  }
  if (directSinks.size() != 2 || sequential.routeCapacityOveruse() != 1 ||
      sequential.tagResidentCapacityOveruse() != 0)
    fail("scoped sweep fixture needs two direct routes and one excess claim");

  const auto [firstNet, firstDirect] = directSinks[0];
  const auto [secondNet, secondDirect] = directSinks[1];
  const auto overuse = [&](const pnr::SpatialCandidateState &candidate) {
    std::vector<std::uint64_t> result;
    for (auto [dimension, _] :
         llvm::enumerate(problem.resources().capacityDimensions()))
      result.push_back(candidate.routeCapacityOveruseRaw(dimension));
    return result;
  };
  const auto originalOveruse = overuse(sequential);
  for (auto [claim, demand] : llvm::enumerate(routing.routeClaims()))
    if (originalOveruse[demand.capacityDimension] != 0 &&
        (sequential.logicalNetRouteClaimRefcount(firstNet, claim) ||
         sequential.logicalNetRouteClaimRefcount(secondNet, claim)))
      fail("scoped egress sweep shares the overused ingress resource");

  const auto encoded = [](const pnr::SpatialCandidateState &candidate) {
    std::vector<std::uint8_t> bytes;
    take(candidate.snapshot()).encode(bytes);
    return bytes;
  };
  const auto sweep = [&](pnr::SpatialCandidateState &candidate,
                         pnr::SpatialCandidateScratch &scratch,
                         pnr::PnrIndex net, pnr::PnrIndex omitted) {
    auto costs = take(pnr::SpatialRouteCostState::create(candidate));
    pnr::SpatialPathFinderRouterScratch router;
    requireSuccess(router.prepare(candidate.problem()));
    auto move = take(candidate.beginMove(scratch));
    const auto &search = candidate.problem().config().policy().search;
    const auto limit = search.routing.endpointExpansionLimit;
    if (pnr::usesSequentialSpatialRouting(search)) {
      const pnr::SpatialSequentialRouteRequest request{
          net, pnr::SpatialSequentialSingleSink{0}, std::nullopt, omitted};
      take(
          router.routeSequentialInMove(move, candidate, costs, request, limit));
    } else {
      requireSuccess(router.beginConstraintSweep(net));
      requireSuccess(costs.selectLogicalNet(net));
      take(router.routeSingleSinkInMove(move, candidate, costs, net, 0, limit,
                                        std::nullopt, omitted));
      requireSuccess(router.finishConstraintNet(net));
    }
    return move;
  };

  pnr::SpatialCandidateScratch sequentialScratch;
  pnr::SpatialCandidateScratch pathFinderScratch;
  requireSuccess(sequentialScratch.prepare(problem));
  requireSuccess(pathFinderScratch.prepare(pathFinder.problem()));
  const auto original = encoded(sequential);
  const auto originalPaths = take(sequential.snapshot()).arcPaths;
  auto probe = sweep(sequential, sequentialScratch, firstNet, firstDirect);
  if (!take(probe.close()) || overuse(sequential) != originalOveruse ||
      sequential.tagResidentCapacityOveruse() != 0 ||
      sequential.tagValues(firstNet).empty() ||
      sequential.tagUnassignedCount() != 0 ||
      sequential.tagConflictCount() != 0)
    fail("scoped sweep did not stage a valid detour with unchanged overuse");
  probe.rollback();
  requireSuccess(sequential.verify());
  if (encoded(sequential) != original || overuse(sequential) != originalOveruse)
    fail("discarded scoped sweep changed routes, tags, or overuse");

  requireSuccess(
      sweep(sequential, sequentialScratch, firstNet, firstDirect).commit());
  requireSuccess(
      sweep(pathFinder, pathFinderScratch, firstNet, firstDirect).commit());
  requireSuccess(sequential.verify());
  requireSuccess(pathFinder.verify());
  if (take(sequential.snapshot()).arcPaths == originalPaths ||
      encoded(sequential) != encoded(pathFinder) ||
      overuse(sequential) != originalOveruse ||
      overuse(pathFinder) != originalOveruse)
    fail("committed scoped sweep did not match the PathFinder detour");
  llvm::outs() << "scoped Sequential detour matched PathFinder with "
               << sequential.routeCapacityOveruse()
               << " unchanged excess transport claim\n";

  const auto committed = encoded(sequential);
  auto rejected = sweep(sequential, sequentialScratch, secondNet, secondDirect);
  auto closed = rejected.close();
  if (closed)
    fail("Sequential admitted an increase in a swept tag owner's overuse");
  using ClosureFailure = pnr::SpatialPathFinderClosureFailure;
  llvm::handleAllErrors(
      closed.takeError(),
      [](const ClosureFailure &error) {
        if (error.kind() != ClosureFailure::Kind::NonClosure ||
            !llvm::StringRef(error.message())
                 .contains("increased tag-resident"))
          fail(error.message());
      },
      [](const llvm::ErrorInfoBase &error) { fail(error.message()); });
  requireSuccess(sequential.verify());
  if (encoded(sequential) != committed ||
      overuse(sequential) != originalOveruse)
    fail("rejected scoped sweep changed routes, tags, or overuse");

  requireSuccess(
      sweep(pathFinder, pathFinderScratch, secondNet, secondDirect).commit());
  requireSuccess(pathFinder.verify());
  if (pathFinder.tagResidentCapacityOveruse() != 1 ||
      overuse(pathFinder) != originalOveruse)
    fail("PathFinder did not demonstrate the scoped tag-resident increase");
  llvm::outs() << "scoped Sequential detour rejected "
               << pathFinder.tagResidentCapacityOveruse()
               << " excess tag resident entry and restored the candidate\n";
}

void repairPlacementRouting(
    const pnr::FrozenSpatialPnrProblemHandle &pathFinder,
    const pnr::FrozenSpatialPnrProblemHandle &sequential,
    bool expectTransportOveruse = false) {
  const auto repair = [&](const pnr::FrozenSpatialPnrProblemHandle &problem) {
    auto candidate = makeAtomicRepairParent(problem);
    if (candidate->routeCapacityOveruse() != 0)
      fail("atomic repair parent already overuses transport capacity");
    const auto oldPlacement = candidate->computeBinding(0).placement;
    auto stream = pnr::DeterministicPnrRandomStream::create(
        problem->config().policy().determinism.masterSeed, 0,
        pnr::PnrRandomStreamPurpose::ExactRepair);
    pnr::SpatialExactRepairScratch scratch;
    const auto callLimit =
        problem->config().policy().search.exactRepair.maxSolverCalls;
    auto result = take(scratch.repair(*candidate, 0, callLimit, stream));
    if (result.kind != pnr::SpatialExactRepairResultKind::Repaired)
      fail("atomic repair rejected its placement move: " + result.detail);
    if ((candidate->routeCapacityOveruse() != 0) != expectTransportOveruse)
      fail("atomic repair retained unexpected transport capacity usage");
    if (candidate->atomicCapacityOveruse() != 0 ||
        candidate->computeBinding(0).placement == oldPlacement ||
        result.endpointExpansions == 0 || result.negotiationIterations != 0)
      fail("atomic repair did not move and reroute the realization");
    requireSuccess(candidate->verify());
    return std::pair{std::move(candidate), std::move(result)};
  };
  const auto [expected, expectedWork] = repair(pathFinder);
  const auto [actual, actualWork] = repair(sequential);
  const auto work = [](const pnr::SpatialExactRepairResult &result) {
    return std::tie(result.regionDecisions, result.logicalSolverCalls,
                    result.actionCount, result.endpointExpansions);
  };
  const auto &expectedBinding = expected->computeBinding(0);
  const auto &actualBinding = actual->computeBinding(0);
  const auto actualSnapshot = take(actual->snapshot());
  auto replayed = take(pnr::SpatialCandidateState::materialize(actualSnapshot));
  if (actualBinding.placement != expectedBinding.placement ||
      actualBinding.instructionContext != expectedBinding.instructionContext ||
      actual->routeCapacityOveruse() != expected->routeCapacityOveruse() ||
      replayed->routeCapacityOveruse() != actual->routeCapacityOveruse() ||
      work(actualWork) != work(expectedWork))
    fail("atomic repair routing selection changed the placement or work");
  if (expectTransportOveruse) {
    pnr::SpatialCandidateScratch scratch;
    requireSuccess(scratch.prepare(*sequential));
    auto move = take(replayed->beginMove(scratch));
    for (pnr::PnrIndex net = 0;
         net < sequential->transfers().logicalNets().size(); ++net)
      requireSuccess(move.ripUpWholeRoute(net));
    if (!take(move.close()) || replayed->routeCapacityOveruse() != 0)
      fail("removing the overused routes did not clear transport capacity");
    move.rollback();
    requireSuccess(replayed->verify());
    if (replayed->routeCapacityOveruse() != actual->routeCapacityOveruse())
      fail("route rollback did not restore the overused candidate");
  }
  for (auto [net, record] :
       llvm::enumerate(pathFinder->transfers().logicalNets())) {
    if (!llvm::equal(actual->tagValues(net), expected->tagValues(net)) ||
        !llvm::equal(actual->tagValues(net), replayed->tagValues(net)))
      fail("atomic repair routing selection changed the Physical Tags");
    const auto &expectedTree = expected->routeTree(net);
    const auto &actualTree = actual->routeTree(net);
    for (pnr::PnrIndex sink = 0; sink < record.sinkCount; ++sink) {
      auto expectedNode = expectedTree.sinkNode(sink);
      auto actualNode = actualTree.sinkNode(sink);
      while (expectedNode && actualNode) {
        if (expectedTree.node(*expectedNode).parentArc !=
            actualTree.node(*actualNode).parentArc)
          fail("atomic repair routing selection changed a route path");
        expectedNode = expectedTree.parentNodeSlot(*expectedNode);
        actualNode = actualTree.parentNodeSlot(*actualNode);
      }
      if (expectedNode || actualNode ||
          expectedTree.sinkEndpoint(sink) != actualTree.sinkEndpoint(sink))
        fail("atomic repair routing selection changed a route terminal");
    }
  }
  if (expectTransportOveruse)
    exerciseScopedSinkSweeps(*expected, *actual);
}

void repairAtFirstCompletedLevel(
    const pnr::FrozenSpatialPnrProblemHandle &problem) {
  for (bool expectMemo : {false, true}) {
    auto parent = makeAtomicRepairParent(problem);
    pnr::SpatialAnnealingSearchScratch annealing;
    const auto searched = take(annealing.run(parent, 0));
    if (!searched.repairReadyHandoff || searched.temperatureLevelCount != 1 ||
        searched.annealingBaseProposalSlots != 1 ||
        parent->atomicCapacityOveruse() == 0)
      fail("annealing missed the first completed capacity-only level");
    for (std::uint32_t ordinal = 0; ordinal < resolvedPnrViolationKindCount;
         ++ordinal) {
      const auto kind = static_cast<ResolvedPnrViolationKind>(ordinal);
      if (kind != ResolvedPnrViolationKind::CapacityOveruse &&
          take(pnr::spatialMappingViolationValue(*parent, kind)) != 0)
        fail("repair-ready handoff retained a non-capacity violation");
    }
    std::uint64_t planned = 0;
    std::uint64_t consumed = 0;
    std::array<pnr::SpatialPnrWorkCounterRef, pnr::spatialPnrWorkKindCount>
        counters{};
    counters[static_cast<std::size_t>(
        pnr::SpatialPnrWorkKind::ExactRepairSolverCall)] = {&planned,
                                                            &consumed};
    auto stream = pnr::DeterministicPnrRandomStream::create(
        problem->config().policy().determinism.masterSeed, 0,
        pnr::PnrRandomStreamPurpose::ExactRepair);
    pnr::SpatialExactRepairScratch repair;
    const auto ledger = pnr::SpatialPnrWorkLedgerView(counters);
    const auto solverLimit =
        problem->config().policy().search.exactRepair.maxSolverCalls;
    if (!expectMemo) {
      auto interruptedStream = stream;
      const ExecutionControlView stopAfterOneCall(
          &consumed, [](const void *count) {
            return *static_cast<const std::uint64_t *>(count) == 1;
          });
      const auto stopped =
          take(repair.repair(*parent, 0, solverLimit, interruptedStream, ledger,
                             std::nullopt, stopAfterOneCall));
      if (stopped.kind != pnr::SpatialExactRepairResultKind::TimedOut ||
          stopped.solverCalls != 1 || stopped.logicalSolverCalls != 1 ||
          planned != 1 || consumed != 1 || parent->atomicCapacityOveruse() != 1)
        fail("interrupted atomic repair lost its completed solve or mutated "
             "the parent");
      requireSuccess(parent->verify());
      planned = consumed = 0;
    }
    const auto result =
        take(repair.repair(*parent, 0, solverLimit, stream, ledger));
    if (result.kind != pnr::SpatialExactRepairResultKind::Repaired ||
        parent->atomicCapacityOveruse() != 0 || planned == 0 ||
        planned != consumed || consumed != result.logicalSolverCalls ||
        result.solverCalls != (expectMemo ? 0 : consumed))
      fail("atomic repair lost the assignment or its logical solver debit");
    requireSuccess(parent->verify());
    llvm::outs() << "atomic repair consumed " << consumed << " logical and "
                 << result.solverCalls << " physical solver calls\n";
  }
}

void repairMemoInRestart(
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const mapping::TechMappingView &tech,
    const fabric::FabricArtifactView &fabric,
    const mapping::SpatialMappingConstraintSetView &constraints,
    ResolvedConfig resolved, const ArtifactStore &store) {
  auto &search = resolved.dse.spatialPnr.search;
  search.completionGoal = ResolvedPnrCompletionGoal::ExhaustConfiguredWork;
  search.initializer.seedAttemptCount = 1;
  const auto timing =
      take(fabric::projectNormalizedFabricPhysicalTimingProfile(fabric));
  for (const std::uint64_t limit : {2, 1}) {
    search.exactRepair.maxSolverCalls = limit;
    const auto config =
        take(pnr::projectResolvedSpatialPnrConfigView(resolved));
    const auto problem = take(pnr::freezeSpatialPnrProblem(
        dataflow, tech, fabric, timing, config, constraints));
    auto handoff = std::make_shared<pnr::SpatialPathFinderSeedHandoff>();
    handoff->problemCacheKey = problem->cacheKey();
    handoff->workSummary.plannedSeedAttempts = 1;
    handoff->workSummary.seedAttempts = 1;
    handoff->seed =
        pnr::SpatialPathFinderSeed{makeAtomicRepairParent(problem), 0, {}};
    pnr::SpatialPnrGenerationInputs inputs{
        dataflow, tech, fabric, timing, config, constraints, store};
    inputs.preparedCanonicalSeed = handoff;
    const auto outcome = pnr::generateSpatialMappings(inputs);
    if (limit == 2) {
      const auto *generated =
          std::get_if<pnr::GeneratedSpatialMappings>(&outcome);
      if (!generated || generated->candidates.size() != 1 ||
          generated->accounting.exactRepairInvocations != 1 ||
          generated->accounting.plannedExactRepairSolverCalls != limit ||
          generated->accounting.exactRepairSolverCalls != limit ||
          generated->accounting.plannedFinalClosureAttempts != 1 ||
          generated->accounting.finalClosureAttempts != 1 ||
          generated->accounting.finalizedRestarts != 1 ||
          generated->accounting.publicationSlots != 1)
        fail("restart did not close and publish after its final logical call");
      take(mapping::importSpatialMapping(generated->candidates.front(), store));
    } else {
      const auto *incomplete =
          std::get_if<pnr::IncompleteSpatialPnrGeneration>(&outcome);
      if (!incomplete ||
          incomplete->reason !=
              pnr::IncompleteSpatialPnrGenerationReason::SemanticLimitReached ||
          incomplete->accounting.exactRepairInvocations != 1 ||
          incomplete->accounting.plannedExactRepairSolverCalls != limit ||
          incomplete->accounting.exactRepairSolverCalls != limit ||
          incomplete->accounting.finalClosureAttempts != 0 ||
          incomplete->accounting.publicationSlots != 0)
        fail("restart used a memo whose debit exceeded its remaining budget");
    }
  }
}

void computeBoundaryClosure() {
  TemporaryDirectory directory;
  loom::ArtifactStore store(directory.path());
  mlir::MLIRContext context = makeComputeBoundaryContext();

  auto dataflowArtifact = buildComputeBoundaryDataflow(context);
  take(dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  const auto &dataflowView = dataflowArtifact.view();

  auto design = loom::test::buildTemporalCapacityFabric(store);
  const auto &fabricRoot = design.roots().front();

  auto complete = parseTechMapping(
      context,
      computeBoundaryMappingText(dataflowView, fabricRoot.view(), true));
  if (!complete)
    fail("complete compute TechMapping fixture did not parse");
  auto completeRoots = complete->getOps<::mapping::TechOp>();
  auto finalized = take(loom::mapping::finalizeTechMapping(
      *completeRoots.begin(), dataflowView, fabricRoot.view(), store));

  auto emptyConstraints = parseTechMapping(
      context, spatialConstraintMappingText(dataflowView, finalized.view(),
                                            fabricRoot.view(), /*clauses=*/""));
  if (!emptyConstraints)
    fail("compute Spatial MappingConstraintSet fixture did not parse");
  auto constraintRoots =
      emptyConstraints->getOps<::mapping::ConstraintsSpatialOp>();
  auto constraints = take(loom::mapping::finalizeSpatialMappingConstraintSet(
      *constraintRoots.begin(), dataflowView, finalized.view(),
      fabricRoot.view(), store));
  const loom::pnr::ResolvedPnrConfigView spatialConfig =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(
          loom::test::buildSpatialPnrTestResolvedConfig()));
  auto frozen = take(loom::pnr::freezeSpatialPnrProblem(
      dataflowView, finalized.view(), fabricRoot.view(), spatialConfig,
      constraints.view()));
  const auto &handshake = frozen->handshake();
  if (handshake.computePlacementFragmentOffsets().size() !=
          frozen->realizations().computePlacements().size() + 1 ||
      handshake.computePlacementFragments().empty())
    fail("compute freeze omitted exact placement handshake fragments");
  loom::test::exerciseHandshakeCandidateRefcounts(frozen);

  auto firstVerified = buildSpatialPnrTestResolvedConfig();
  auto &search = firstVerified.dse.spatialPnr.search;
  search.completionGoal = ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  search.annealingSearch().actionProposal = {0, 1, 0};
  auto &schedule = search.annealingSearch().annealing;
  schedule.calibrationProposalCount = 1;
  schedule.fallbackTemperature = 8;
  schedule.minimumTemperature = 1;
  schedule.coolingRatio = {1, 2};
  schedule.proposalsPerLevelBase = 1;
  schedule.proposalsPerMovableDecision = 0;

  const auto freezeAlternative =
      [&](const loom::fabric::FinalizedFabricRoot &root,
          llvm::StringRef fixture, const pnr::ResolvedPnrConfigView &config,
          bool exerciseRepair =
              false) -> loom::pnr::FrozenSpatialPnrProblemHandle {
    auto mappingModule = parseTechMapping(
        context, computeBoundaryMappingText(dataflowView, root.view(), true));
    if (!mappingModule)
      fail((fixture + " TechMapping fixture did not parse").str());
    auto techRoots = mappingModule->getOps<::mapping::TechOp>();
    auto tech = take(loom::mapping::finalizeTechMapping(
        *techRoots.begin(), dataflowView, root.view(), store));
    auto constraintModule = parseTechMapping(
        context, spatialConstraintMappingText(dataflowView, tech.view(),
                                              root.view(), ""));
    if (!constraintModule)
      fail((fixture + " Spatial constraints did not parse").str());
    auto constraintRoots =
        constraintModule->getOps<::mapping::ConstraintsSpatialOp>();
    auto alternativeConstraints =
        take(loom::mapping::finalizeSpatialMappingConstraintSet(
            *constraintRoots.begin(), dataflowView, tech.view(), root.view(),
            store));
    auto problem = take(loom::pnr::freezeSpatialPnrProblem(
        dataflowView, tech.view(), root.view(), config,
        alternativeConstraints.view()));
    if (exerciseRepair) {
      repairAtFirstCompletedLevel(problem);
      repairMemoInRestart(dataflowView, tech.view(), root.view(),
                          alternativeConstraints.view(), firstVerified, store);
    }
    return problem;
  };

  auto sharedBoundaryDesign = buildSharedBoundaryTemporalCapacityFabric(store);
  const auto repairProblem = freezeAlternative(
      sharedBoundaryDesign.roots().front(), "capacity-repair-handoff",
      take(pnr::projectResolvedSpatialPnrConfigView(firstVerified)),
      /*exerciseRepair=*/true);
  auto &slot = std::get<ResolvedSpatialPnrAnnealingSearch>(
      std::get<ResolvedSpatialPnrSlotSearch>(search.searchMode));
  slot.options = ResolvedSpatialAnnealingOptions{
      SpatialGreedyPlacement{}, SpatialMovementAnnealing{std::nullopt},
      SpatialSequentialRouting{}};
  repairPlacementRouting(
      repairProblem,
      freezeAlternative(
          sharedBoundaryDesign.roots().front(), "sequential-capacity-repair",
          take(pnr::projectResolvedSpatialPnrConfigView(firstVerified))));
  auto sharedInputDesign = buildScopedSweepTemporalCapacityFabric(store);
  const auto sequentialConfig =
      take(pnr::projectResolvedSpatialPnrConfigView(firstVerified));
  slot.options->initialPlacement = SpatialForceDirectedPlacement{2};
  slot.options->routing = SpatialPathFinderRouting{};
  repairPlacementRouting(
      freezeAlternative(
          sharedInputDesign.roots().front(), "transport-overuse-repair",
          take(pnr::projectResolvedSpatialPnrConfigView(firstVerified))),
      freezeAlternative(sharedInputDesign.roots().front(),
                        "sequential-transport-overuse-repair",
                        sequentialConfig),
      /*expectTransportOveruse=*/true);

  auto switchDesign = loom::test::buildTemporalSwitchPackingFabric(store);
  auto switchProblem = freezeAlternative(switchDesign.roots().front(),
                                         "switch-packing", spatialConfig);
  loom::test::exerciseDenseHandshakeFixedArcProjection(switchProblem);

  auto cycleDesign = loom::test::buildTemporalHandshakeCycleFabric(store);
  auto cycleProblem = freezeAlternative(cycleDesign.roots().front(),
                                        "handshake-cycle", spatialConfig);
  loom::test::exerciseDenseHandshakeCycleProjection(cycleProblem);

  loom::test::exerciseCapacityOveruseCandidate(dataflowView, finalized.view(),
                                               fabricRoot.view(), frozen);
  loom::test::exerciseTemporalComputeUseProjection(
      dataflowView, finalized.view(), fabricRoot.view(), frozen);
  loom::test::exerciseCanonicalCandidateInitialization(frozen);

  const auto freezeWithRepairLimits = [&](std::uint64_t regionDecisions,
                                          std::uint64_t solverCalls)
      -> loom::pnr::FrozenSpatialPnrProblemHandle {
    loom::ResolvedConfig config =
        loom::test::buildSpatialPnrTestResolvedConfig();
    config.dse.spatialPnr.search.exactRepair.maxRegionDecisions =
        regionDecisions;
    config.dse.spatialPnr.search.exactRepair.maxSolverCalls = solverCalls;
    const loom::pnr::ResolvedPnrConfigView view =
        take(loom::pnr::projectResolvedSpatialPnrConfigView(config));
    return take(loom::pnr::freezeSpatialPnrProblem(
        dataflowView, finalized.view(), fabricRoot.view(), view,
        constraints.view()));
  };
  loom::test::exerciseCapacityExactRepairNoMutation(
      freezeWithRepairLimits(1, 128),
      loom::pnr::SpatialExactRepairResultKind::RegionTooLarge);
  loom::test::exerciseCapacityExactRepairNoMutation(
      freezeWithRepairLimits(256, 1),
      loom::pnr::SpatialExactRepairResultKind::UnknownBudgetExhausted);
  if (frozen->ports().portDemands().size() != 4 ||
      frozen->ports().graphBoundaries().size() != 4)
    fail("compute freeze omitted actor or graph-boundary demands");
  for (const auto &demand : frozen->ports().portDemands()) {
    if (demand.kind != loom::pnr::FrozenSpatialPortDemandKind::Compute ||
        demand.placementDomainCount == 0)
      fail("compute PortDemand lost its factorized placement domain");
    for (const auto &domain : frozen->ports().placementDomains().slice(
             demand.placementDomainOffset, demand.placementDomainCount)) {
      const auto &placement =
          frozen->realizations().computePlacements()[domain.placement];
      for (const auto &option : frozen->ports().attachmentOptions().slice(
               domain.attachmentOptionOffset, domain.attachmentOptionCount)) {
        if (!option.localTraversal)
          fail("compute PortDemand omitted its exact PE selector traversal");
        const auto &traversal =
            frozen->routing().traversals()[*option.localTraversal].reference;
        const auto *selector =
            std::get_if<loom::fabric::FabricPeSelectorPayload>(
                &traversal.payload);
        if (!selector || selector->owner != placement.parentPe)
          fail("compute PortDemand selected a foreign local traversal");
      }
    }
  }

  auto missing = parseTechMapping(
      context,
      computeBoundaryMappingText(dataflowView, fabricRoot.view(), false));
  if (!missing)
    fail("missing-boundary TechMapping fixture did not parse");
  auto missingRoots = missing->getOps<::mapping::TechOp>();
  if (!rejected(
          loom::mapping::finalizeTechMapping(*missingRoots.begin(), store)))
    fail("compute realization without its FU boundaries was published");
}

} // namespace loom::test::tech_mapping_artifact

int main() {
  loom::test::tech_mapping_artifact::
      temporalDispatchProjectionFollowsFabricPolicy();
  loom::test::tech_mapping_artifact::temporalIngressServiceAdmission();
  loom::test::tech_mapping_artifact::computeBoundaryClosure();
  llvm::outs() << "tech mapping compute boundary tests passed\n";
  return 0;
}
