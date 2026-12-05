#include "TechMappingCandidateTestSupport.h"

#include "ADG/FuLibrary.h"
#include "PnR/EndpointRouter.h"
#include "PnR/RouteTreeState.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <utility>
#include <vector>

namespace {

[[noreturn]] void fail(llvm::StringRef message) {
  llvm::errs() << "temporal compute Fabric test: " << message << '\n';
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

enum class TemporalComputeRoutingKind : std::uint8_t {
  Direct,
  SharedBoundary,
  ScopedSinkDetours,
  PackedSwitch,
  FeedbackCycle,
};

loom::adg::FinalizedFabricDesign buildTemporalComputeFabric(
    const loom::ArtifactStore &store, TemporalComputeRoutingKind routingKind,
    std::uint64_t residentRows = 2, bool sharedInputSelector = false) {
  using namespace loom::adg;

  DesignBuilder design(store);
  const PortType bits128 = take(PortType::bits(128));
  const PortType tagged128 = take(PortType::taggedBits(128, 4));
  const bool sharedBoundary =
      routingKind == TemporalComputeRoutingKind::SharedBoundary ||
      routingKind == TemporalComputeRoutingKind::ScopedSinkDetours;
  const std::vector<PortType> moduleInputs(sharedBoundary ? 5 : 10, tagged128);
  const std::vector<PortType> moduleOutputs(sharedBoundary ? 4 : 8, tagged128);
  llvm::StringRef name;
  switch (routingKind) {
  case TemporalComputeRoutingKind::Direct:
    name = "capacity-envelope";
    break;
  case TemporalComputeRoutingKind::SharedBoundary:
    name = "shared-boundary-capacity-envelope";
    break;
  case TemporalComputeRoutingKind::ScopedSinkDetours:
    name = "scoped-sink-detours";
    break;
  case TemporalComputeRoutingKind::PackedSwitch:
    name = "switch-row-packing";
    break;
  case TemporalComputeRoutingKind::FeedbackCycle:
    name = "handshake-feedback-cycle";
    break;
  }
  auto spatial =
      take(design.createSpatialCore(name, moduleInputs, moduleOutputs));

  std::vector<SpatialValue> outputs;
  outputs.reserve(8);
  std::vector<SpatialValue> sharedInputs;
  if (sharedBoundary) {
    std::vector<SpatialValue> inputs;
    for (unsigned input = 0; input != 5; ++input)
      inputs.push_back(take(spatial.input(input)));
    const std::vector<std::uint32_t> priorities{0, 1, 2, 3, 4};
    auto fanout = take(spatial.addSwitch(
        inputs, SwitchSpec::temporal(
                    moduleInputs, std::vector<PortType>(10, tagged128),
                    std::vector<std::vector<std::uint32_t>>(10, priorities), 8,
                    ::fabric::TemporalSwitchFixedPriority{priorities})));
    sharedInputs.assign(fanout.values().begin(), fanout.values().end());
  }
  for (unsigned peOrdinal = 0; peOrdinal != 2; ++peOrdinal) {
    std::vector<SpatialValue> peInputs;
    peInputs.reserve(5);
    for (unsigned input = 0; input != 5; ++input)
      peInputs.push_back(sharedBoundary
                             ? sharedInputs[peOrdinal * 5 + input]
                             : take(spatial.input(peOrdinal * 5 + input)));
    if (sharedBoundary && peOrdinal == 1) {
      if (sharedInputSelector) {
        // Two unrelated inputs claim the same Spatial selector output
        // after repair moves compute onto this PE.
        const std::vector<PortType> plainOutput{bits128};
        auto left = take(spatial.addBoundary(
            {peInputs[0]}, BoundarySpec::t2s(tagged128, plainOutput)));
        auto right = take(spatial.addBoundary(
            {peInputs[1]}, BoundarySpec::t2s(tagged128, plainOutput)));
        auto merged = take(spatial.addSwitch(
            {left[0], right[0]},
            SwitchSpec::spatial({bits128, bits128}, {bits128}, {{0, 1}})));
        auto tagged = take(spatial.addBoundary(
            {merged[0]},
            BoundarySpec::s2tWithConfiguredTag(bits128, tagged128)));
        auto demux = take(spatial.addSwitch(
            {tagged[0]},
            SwitchSpec::temporal({tagged128}, {tagged128, tagged128},
                                 {{0}, {0}}, 2, std::nullopt)));
        peInputs[0] = demux[0];
        peInputs[1] = demux[1];
      }
      // Reconverging paths distinguish the atomic repair's PathFinder work
      // from a capacity-constrained sweep after the move to this PE.
      auto split = take(spatial.addSwitch(
          {peInputs.front()},
          SwitchSpec::temporal({tagged128}, {tagged128, tagged128},
                               {{0}, {0}}, 2, std::nullopt)));
      auto join = take(spatial.addSwitch(
          {split[0], split[1]},
          SwitchSpec::temporal({tagged128, tagged128}, {tagged128},
                               {{0, 1}}, 2,
                               ::fabric::TemporalSwitchFixedPriority{{0, 1}})));
      peInputs.front() = join[0];
    } else if (routingKind == TemporalComputeRoutingKind::PackedSwitch) {
      const std::vector<PortType> switchTypes(5, tagged128);
      const std::vector<std::uint32_t> switchInputsByPriority{0, 1, 2, 3, 4};
      const std::vector<std::vector<std::uint32_t>> sourcesByOutput(
          5, switchInputsByPriority);
      auto switched = take(spatial.addSwitch(
          peInputs,
          SwitchSpec::temporal(
              switchTypes, switchTypes, sourcesByOutput, residentRows,
              ::fabric::TemporalSwitchFixedPriority{switchInputsByPriority})));
      peInputs.assign(switched.values().begin(), switched.values().end());
    } else if (routingKind == TemporalComputeRoutingKind::FeedbackCycle &&
               peOrdinal == 0) {
      auto backedge = take(spatial.createBackedge(tagged128));
      auto switched = take(spatial.addSwitch(
          {peInputs.front(), backedge.value()},
          SwitchSpec::temporal({tagged128, tagged128}, {tagged128, tagged128},
                               {{0, 1}, {0, 1}}, 2,
                               ::fabric::TemporalSwitchFixedPriority{{0, 1}})));
      auto feedback =
          take(spatial.addFifo(
              switched[0], FifoSpec{tagged128, 2, true, std::nullopt}));
      requireSuccess(
          spatial.resolveBackedge(std::move(backedge), feedback.value()));
      peInputs.front() = switched[1];
    }
    const ::fabric::OperandBufferMode mode =
        peOrdinal == 0 ? ::fabric::OperandBufferMode::AllFuShare
                       : ::fabric::OperandBufferMode::PerInstruction;
    auto pe = take(spatial.addPe(
        peInputs, PeSpec::temporal(std::vector<PortType>(5, bits128),
                                   std::vector<PortType>(4, tagged128),
                                   TemporalPeParameters{
                                       2, FuConfigurationMode::PerInstruction,
                                       mode, 2, std::nullopt})));
    std::vector<PeValue> fuInputs;
    fuInputs.reserve(5);
    for (unsigned input = 0; input != 5; ++input)
      fuInputs.push_back(take(pe.input(input)));
    requireSuccess(
        addTokenControlFu(pe, fuInputs, TokenControlFuParameters{128, 64}));
    requireSuccess(pe.close());
    for (unsigned output = 0; output != 4; ++output)
      outputs.push_back(take(pe.output(output)));
  }
  if (sharedBoundary) {
    const std::vector<std::uint32_t> priorities{0, 1, 2, 3, 4, 5, 6, 7};
    auto fanin = take(spatial.addSwitch(
        outputs, SwitchSpec::temporal(
                     std::vector<PortType>(8, tagged128), moduleOutputs,
                     std::vector<std::vector<std::uint32_t>>(4, priorities), 8,
                     ::fabric::TemporalSwitchFixedPriority{priorities})));
    outputs.assign(fanin.values().begin(), fanin.values().end());
  }
  if (routingKind == TemporalComputeRoutingKind::ScopedSinkDetours) {
    // Each egress has a direct path and a detour. The detours use distinct
    // transport resources but share one resident switch row.
    auto split = take(spatial.addSwitch(
        outputs,
        SwitchSpec::temporal(moduleOutputs, std::vector<PortType>(8, tagged128),
                             {{0}, {1}, {2}, {3}, {0}, {1}, {2}, {3}}, 4,
                             std::nullopt)));
    auto detours = take(spatial.addSwitch(
        split.values().drop_front(4),
        SwitchSpec::temporal(moduleOutputs, moduleOutputs, {{0}, {1}, {2}, {3}},
                             1, std::nullopt)));
    for (unsigned output = 0; output != outputs.size(); ++output) {
      auto join = take(spatial.addSwitch(
          {split[output], detours[output]},
          SwitchSpec::temporal({tagged128, tagged128}, {tagged128}, {{0, 1}}, 2,
                               ::fabric::TemporalSwitchFixedPriority{{0, 1}})));
      outputs[output] = join[0];
    }
  }
  requireSuccess(spatial.close(outputs));
  return take(std::move(design).finalize());
}

} // namespace

loom::adg::FinalizedFabricDesign
loom::test::buildTemporalCapacityFabric(const ArtifactStore &store) {
  return buildTemporalComputeFabric(store, TemporalComputeRoutingKind::Direct);
}

loom::adg::FinalizedFabricDesign
loom::test::buildSharedBoundaryTemporalCapacityFabric(
    const ArtifactStore &store, bool sharedInputSelector) {
  return buildTemporalComputeFabric(store,
                                    TemporalComputeRoutingKind::SharedBoundary,
                                    2, sharedInputSelector);
}

loom::adg::FinalizedFabricDesign
loom::test::buildScopedSweepTemporalCapacityFabric(const ArtifactStore &store) {
  return buildTemporalComputeFabric(
      store, TemporalComputeRoutingKind::ScopedSinkDetours, 2,
      /*sharedInputSelector=*/true);
}

loom::adg::FinalizedFabricDesign
loom::test::buildTemporalSwitchPackingFabric(const ArtifactStore &store,
                                             std::uint64_t residentRows) {
  return buildTemporalComputeFabric(
      store, TemporalComputeRoutingKind::PackedSwitch, residentRows);
}

loom::adg::FinalizedFabricDesign
loom::test::buildTemporalHandshakeCycleFabric(const ArtifactStore &store) {
  return buildTemporalComputeFabric(store,
                                    TemporalComputeRoutingKind::FeedbackCycle);
}

static void
exerciseFrozenEndpointReplication(const loom::pnr::RouteTreeState &tree,
                                  loom::pnr::PnrIndex alternativeArc,
                                  bool shouldReplicate) {
  using namespace loom;
  const auto &routing = tree.routingGraph();
  const auto topology = pnr::endpointRoutingGraphView(routing.topology());
  const auto attachment = topology.arcSources[alternativeArc];
  const auto slot = tree.findNode(attachment);
  if (!slot || tree.node(*slot).firstChild == pnr::getInvalidPnrIndex())
    fail("endpoint search fixture lost its retained child");
  const auto selected = tree.node(tree.node(*slot).firstChild).parentArc;
  const auto firstGroup =
      routing.traversalReplicationGroups()[topology.arcs[selected].traversal];
  const auto &alternative = topology.arcs[alternativeArc];
  const pnr::PnrIndex targetPreference = 0;
  const auto unrestricted = pnr::getInvalidPnrIndex();
  std::vector<pnr::RouteCost> arcCosts(topology.arcs.size(), 1);
  std::vector<std::uint64_t> allowed(
      (routing.traversalReplicationGroups().size() + 63) / 64, 0);
  const auto allow = [&](pnr::PnrIndex traversal) {
    allowed[traversal / 64] |= std::uint64_t{1} << (traversal % 64);
  };
  allow(alternative.traversal);
  auto source = attachment;
  if (firstGroup == unrestricted) {
    for (auto ordinal = topology.reverseAdjacencyOffsets[attachment];
         ordinal < topology.reverseAdjacencyOffsets[attachment + 1];
         ++ordinal) {
      const auto incoming = topology.reverseArcOrdinals[ordinal];
      const auto predecessor = topology.arcSources[incoming];
      if (predecessor == attachment || predecessor == alternative.target)
        continue;
      source = predecessor;
      allow(topology.arcs[incoming].traversal);
      break;
    }
    if (source == attachment)
      fail("ungrouped attachment fixture has no incoming physical traversal");
  }
  pnr::EndpointRouteSearchRequest request;
  request.sourceEndpoints = {&source, 1};
  request.sourceReplicationGroups = {&unrestricted, 1};
  request.targetEndpoints = {&alternative.target, 1};
  request.targetPreferenceRanks = {&targetPreference, 1};
  request.lowerBoundArcCosts = arcCosts;
  request.currentArcCosts = arcCosts;
  request.eligibleTraversalBits = allowed;
  request.endpointExpansionLimit = topology.endpointCount;
  pnr::EndpointRouteSearchScratch scratch;
  requireSuccess(scratch.prepare(topology));
  if (take(scratch.search(request)).target != alternative.target)
    fail("physical out-arc was unreachable even without replication checks");
  if (firstGroup == unrestricted)
    request.excludedAttachmentEndpoints = {&attachment, 1};
  else
    request.sourceReplicationGroups = {&firstGroup, 1};
  auto restricted = scratch.search(request);
  if (shouldReplicate) {
    if (take(std::move(restricted)).target != alternative.target)
      fail("replicated physical traversal missed its sink");
  } else if (restricted) {
    fail("endpoint A* used a traversal outside its retained replication group");
  } else {
    llvm::handleAllErrors(
        restricted.takeError(),
        [&](const pnr::EndpointRouteSearchFailure &error) {
          if (error.kind() != pnr::EndpointRouteSearchFailureKind::Unreachable)
            fail("non-group physical traversal returned the wrong failure");
        });
  }
}

void loom::test::exerciseFrozenRouteReplication(
    const pnr::FrozenSpatialPnrProblemHandle &frozen) {
  const auto offsets = frozen->routing().adjacencyOffsets();
  const auto replicationGroups = frozen->routing().traversalReplicationGroups();
  if (replicationGroups.size() != frozen->routing().traversals().size())
    fail("aggregate Spatial routing graph omitted replication groups");
  struct BranchPair final {
    loom::pnr::PnrIndex source;
    loom::pnr::PnrIndex firstArc;
    loom::pnr::PnrIndex secondArc;
  };
  const auto findBranchPair =
      [&](bool explicitReplication) -> std::optional<BranchPair> {
    for (loom::pnr::PnrIndex branchSource = 0;
         branchSource + 1 < offsets.size(); ++branchSource) {
      for (loom::pnr::PnrIndex firstArc = offsets[branchSource];
           firstArc < offsets[branchSource + 1]; ++firstArc) {
        const auto &first = frozen->routing().routingArcs()[firstArc];
        const loom::pnr::PnrIndex firstGroup =
            replicationGroups[first.traversal];
        for (loom::pnr::PnrIndex secondArc = firstArc + 1;
             secondArc < offsets[branchSource + 1]; ++secondArc) {
          const auto &second = frozen->routing().routingArcs()[secondArc];
          if (first.target == second.target)
            continue;
          const loom::pnr::PnrIndex secondGroup =
              replicationGroups[second.traversal];
          const bool sameExplicitGroup =
              firstGroup != loom::pnr::getInvalidPnrIndex() &&
              firstGroup == secondGroup;
          if (sameExplicitGroup == explicitReplication)
            return BranchPair{branchSource, firstArc, secondArc};
        }
      }
    }
    return std::nullopt;
  };
  const auto exerciseBranch = [&](const BranchPair &branch,
                                  bool shouldSucceed) {
    auto branchOwner =
        std::shared_ptr<const loom::pnr::FrozenSpatialRoutingGraph>(
            frozen, &frozen->routing());
    auto tree =
        take(loom::pnr::RouteTreeState::create(std::move(branchOwner), 2));
    loom::pnr::RouteTreeTransactionScratch branchScratch;
    auto branchTransaction = take(tree->beginTransaction(branchScratch));
    const loom::pnr::PnrIndex firstTarget =
        frozen->routing().routingArcs()[branch.firstArc].target;
    const loom::pnr::PnrIndex secondTarget =
        frozen->routing().routingArcs()[branch.secondArc].target;
    requireSuccess(branchTransaction.bindSource(branch.source));
    requireSuccess(branchTransaction.bindSink(0, firstTarget));
    requireSuccess(branchTransaction.bindSink(1, secondTarget));
    requireSuccess(
        branchTransaction.attachPath(branch.source, {branch.firstArc}, 0));
    exerciseFrozenEndpointReplication(*tree, branch.secondArc, shouldSucceed);
    requireSuccess(
        branchTransaction.attachPath(branch.source, {branch.secondArc}, 1));
    auto prepared = branchTransaction.prepare();
    if (shouldSucceed) {
      if (!prepared)
        fail("explicit switch replication was rejected: " +
             llvm::toString(prepared.takeError()));
      requireSuccess(branchTransaction.commit());
      requireSuccess(tree->verify());
    } else if (prepared) {
      fail("selector alternatives were accepted as a broadcast branch");
    } else {
      llvm::consumeError(prepared.takeError());
    }
  };

  const std::optional<BranchPair> broadcastBranch = findBranchPair(true);
  const std::optional<BranchPair> selectorBranch = findBranchPair(false);
  if (!broadcastBranch || !selectorBranch)
    fail("builtin SpatialCore lacks replication and selector branch anchors");
  exerciseBranch(*broadcastBranch, true);
  exerciseBranch(*selectorBranch, false);
}
