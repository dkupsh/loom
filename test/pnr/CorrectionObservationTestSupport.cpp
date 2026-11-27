#include "CorrectionObservationTestSupport.h"
#include "SystemCandidateFixture.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <type_traits>

namespace loom::pnr::test {
namespace {

using fixture::require;
using Arc = CorrectionArcKind;
using Kind = CorrectionNodeKind;
using Index = CorrectionNodeIndex;

#define ASSERT_COLUMN(Type, Owner, Member)                                     \
  static_assert(std::is_same_v<decltype(Owner::Member)::value_type, Type>)
ASSERT_COLUMN(std::int8_t, CorrectionNodeColumns, kind);
ASSERT_COLUMN(std::int16_t, CorrectionNodeColumns, operation);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, coveredOperations);
ASSERT_COLUMN(std::int16_t, CorrectionNodeColumns, bitWidth);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, contextCapacity);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, contextOccupied);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, overuse);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, routePressure);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, routeHeadroom);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, domainSize);
ASSERT_COLUMN(std::int8_t, CorrectionNodeColumns, movable);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, hardwareClass);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, residentDemand);
ASSERT_COLUMN(std::int8_t, CorrectionNodeColumns, bound);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, fanIn);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, fanOut);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, sinks);
ASSERT_COLUMN(std::int32_t, CorrectionNodeColumns, unroutedSinks);
ASSERT_COLUMN(std::int8_t, CorrectionNodeColumns, tagState);
ASSERT_COLUMN(std::int32_t, CorrectionArcColumns, source);
ASSERT_COLUMN(std::int32_t, CorrectionArcColumns, target);
ASSERT_COLUMN(std::int8_t, CorrectionArcColumns, kind);
ASSERT_COLUMN(std::int16_t, CorrectionArcColumns, attribute);
ASSERT_COLUMN(std::uint8_t, CorrectionObservation, classSupport);
ASSERT_COLUMN(std::int32_t, CorrectionDomainExclusions, anchor);
ASSERT_COLUMN(std::int32_t, CorrectionDomainExclusions, occurrence);
ASSERT_COLUMN(std::int16_t, CorrectionDomainExclusions, context);
ASSERT_COLUMN(std::int32_t, CorrectionCandidateSet, occurrence);
ASSERT_COLUMN(std::int16_t, CorrectionCandidateSet, context);
ASSERT_COLUMN(std::int8_t, CorrectionCandidateSet, contextState);
ASSERT_COLUMN(float, CorrectionObservation, global);
#undef ASSERT_COLUMN
static_assert(std::is_same_v<decltype(CorrectionCandidateSet::supported),
                             std::unique_ptr<bool[]>>);
static_assert(
    std::is_same_v<decltype(CorrectionCandidateSet::features)::value_type,
                   std::array<float, 11>>);

CorrectionObservation reverseNodeLabels(CorrectionObservation result,
                                        std::size_t anchors) {
  const auto n = result.nodes.kind.size();
  const auto reverseNode = [&](Index node) {
    return static_cast<Index>(n - node - 1);
  };
  const auto maxClass = *llvm::max_element(result.nodes.hardwareClass);
  const std::size_t stride = (maxClass + 8) / 8;
  if (stride != 0)
    for (std::size_t row = 0; row < result.classSupport.size() / stride / 2;
         ++row) {
      const auto alternate = result.classSupport.size() / stride - row - 1;
      for (std::size_t i = 0; i < stride; ++i)
        std::swap(result.classSupport[row * stride + i],
                  result.classSupport[alternate * stride + i]);
    }
  std::apply(
      [](auto &...columns) {
        (std::reverse(columns.begin(), columns.end()), ...);
      },
      result.nodes.columns());
  for (auto &source : result.arcs.source)
    source = reverseNode(source);
  for (auto &target : result.arcs.target)
    target = reverseNode(target);

  auto &exclusions = result.domainExclusions;
  using Exclusion = std::tuple<Index, Index, CorrectionContextOrdinal>;
  std::vector<Exclusion> rows;
  for (std::size_t i = 0; i < exclusions.anchor.size(); ++i)
    rows.emplace_back(anchors - exclusions.anchor[i] - 1,
                      reverseNode(exclusions.occurrence[i]),
                      exclusions.context[i]);
  llvm::sort(rows);
  for (std::size_t i = 0; i < rows.size(); ++i)
    std::tie(exclusions.anchor[i], exclusions.occurrence[i],
             exclusions.context[i]) = rows[i];
  return result;
}

void checkRouteProjection(const SpatialCandidateState &candidate,
                          const CorrectionObservation &observation) {
  const auto &p = candidate.problem();
  const auto nets = p.transfers().logicalNets();
  const auto links = p.routing().traversals();
  const auto netBegin = observation.nodes.kind.size() - nets.size();
  const auto linkBegin =
      netBegin - p.realizations().computeRealizations().size() -
      p.realizations().memoryRealizations().size() - links.size();
  const auto &nodes = observation.nodes;
  std::vector<std::vector<PnrIndex>> selected(nets.size());
  for (const auto &[ordinal, kind] : llvm::enumerate(observation.arcs.kind))
    if (kind == static_cast<std::int8_t>(Arc::RoutedOver)) {
      require(observation.arcs.attribute[ordinal] == -1,
              "route arc carried an attribute");
      selected[observation.arcs.source[ordinal] - netBegin].push_back(
          observation.arcs.target[ordinal] - linkBegin);
    }
  std::vector<std::int32_t> pressure(links.size());
  for (const auto &[ordinal, net] : llvm::enumerate(nets)) {
    std::vector<PnrIndex> expected;
    int unrouted = 0;
    if (candidate.usesRegisterFifo(ordinal)) {
      const auto &option =
          p.localTransfers().options()[candidate.registerFifoTransfer(ordinal)];
      expected = {option.writeTraversal, option.readTraversal};
    } else {
      const auto &tree = candidate.routeTree(ordinal);
      for (PnrIndex sink = 0; sink < net.sinkCount; ++sink) {
        if (auto node = tree.sinkNode(sink)) {
          do {
            const auto arc = tree.node(*node).parentArc;
            if (arc != getInvalidPnrIndex())
              expected.push_back(p.routing().routingArcs()[arc].traversal);
            node = tree.parentNodeSlot(*node);
          } while (node);
        } else if (candidate.sinkReady(ordinal, sink)) {
          ++unrouted;
        }
      }
    }
    llvm::sort(expected);
    expected.erase(std::unique(expected.begin(), expected.end()),
                   expected.end());
    require(selected[ordinal] == expected,
            "RoutedOver differs from the selected sink paths");
    require(nodes.sinks[netBegin + ordinal] ==
                    static_cast<std::int32_t>(net.sinkCount) &&
                nodes.unroutedSinks[netBegin + ordinal] == unrouted,
            "pending sink entered the observation as unrouted");
    for (const auto traversal : expected)
      ++pressure[traversal];

    using Tag = CorrectionTagState;
    const auto tags = candidate.tagValues(ordinal);
    auto expectedTag = tags.empty() ? Tag::Untagged : Tag::Assigned;
    for (const auto &[segment, tag] : llvm::enumerate(tags)) {
      if (candidate.tagSegmentConflicts(ordinal, segment)) {
        expectedTag = Tag::Conflicting;
        break;
      }
      if (!tag)
        expectedTag = Tag::Unassigned;
    }
    require(nodes.tagState[netBegin + ordinal] ==
                static_cast<std::int8_t>(expectedTag),
            "net tag state disagrees with segment precedence");
  }
  require(llvm::ArrayRef(nodes.routePressure).slice(linkBegin, links.size()) ==
              llvm::ArrayRef(pressure),
          "route pressure does not count nets once");
  for (const auto &[ordinal, traversal] : llvm::enumerate(links)) {
    const auto claims = p.routing().traversalClaimKeys().slice(
        traversal.routeClaimOffset, traversal.routeClaimCount);
    std::optional<std::uint64_t> headroom;
    std::uint64_t overuse = 0;
    for (auto key : claims) {
      const auto &claim = p.routing().routeClaims()[key];
      if (claim.amount == 0)
        continue;
      const auto use = candidate.routeCapacityUsageRaw(claim.capacityDimension);
      const std::uint64_t cap =
          p.resources().capacityDimensions()[claim.capacityDimension].capacity;
      const auto free = (std::max(cap, use) - use) / claim.amount;
      headroom = headroom ? std::min(*headroom, free) : free;
      overuse = std::max(overuse, std::max(cap, use) - cap);
    }
    const auto expectedHeadroom =
        headroom ? static_cast<std::int32_t>(*headroom) : -1;
    require(nodes.routeHeadroom[linkBegin + ordinal] == expectedHeadroom &&
                nodes.overuse[linkBegin + ordinal] ==
                    static_cast<std::int32_t>(overuse),
            "route link headroom or overuse differs from its positive claims");
  }
}

} // namespace

void checkCorrectionObservation(const SpatialCorrectionRun &run) {
  const auto observation = buildCorrectionObservation(run);
  const auto &nodes = observation.nodes;
  require(llvm::all_of(observation.global,
                       [](float value) { return std::isfinite(value); }),
          "observation has a nonfinite global feature");
  require(llvm::count(nodes.movable, 1) ==
              static_cast<std::ptrdiff_t>(run.anchors().size()),
          "observation has the wrong anchor inventory");
  checkRouteProjection(run.candidate(), observation);

  const auto reversed = reverseNodeLabels(observation, run.anchors().size());
  for (const auto &[ordinal, anchor] : llvm::enumerate(run.anchors())) {
    const auto values = buildCorrectionCandidateSet(observation, ordinal);
    const auto relabeled = buildCorrectionCandidateSet(
        reversed, run.anchors().size() - ordinal - 1);
    require(values.context.size() == run.domainSize(anchor),
            "observation did not reconstruct the frozen domain size");
    using Value = std::pair<Index, CorrectionContextOrdinal>;
    std::map<Value, std::size_t> rows;
    for (std::size_t i = 0; i < relabeled.context.size(); ++i)
      rows.emplace(Value(relabeled.occurrence[i], relabeled.context[i]), i);
    for (std::size_t value = 0; value < values.context.size(); ++value) {
      require(values.supported[value] ==
                  run.supports({static_cast<PnrIndex>(ordinal),
                                static_cast<PnrIndex>(value)}),
              "observation support disagrees with the profile");
      const auto inverse =
          static_cast<Index>(nodes.kind.size() - values.occurrence[value] - 1);
      const auto found = rows.find(Value(inverse, values.context[value]));
      require(
          found != rows.end() &&
              values.features[value] == relabeled.features[found->second] &&
              values.supported[value] == relabeled.supported[found->second] &&
              values.contextState[value] ==
                  relabeled.contextState[found->second],
          "consistent node relabeling changed candidate features or support");
    }
  }
}

} // namespace loom::pnr::test
