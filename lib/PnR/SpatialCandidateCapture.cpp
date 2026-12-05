#include "PnR/SpatialActionExecutor.h"
#include "PnR/SpatialCandidateState.h"

#include "SpatialActionExecutorInternal.h"
#include "SpatialCandidateStateInternal.h"
#include "SpatialPathFinderRouterInternal.h"

#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/Endian.h"

#include <utility>

using namespace loom::pnr;
using detail::candidateError;

namespace {

/// Little-endian fixed-width writer of the candidate capture codec.
class CaptureWriter final {
public:
  explicit CaptureWriter(std::vector<std::uint8_t> &bytes) : bytes_(bytes) {}

  template <typename Integer> void integer(Integer value) {
    std::uint8_t data[sizeof(Integer)];
    llvm::support::endian::write<Integer, llvm::endianness::little>(data,
                                                                     value);
    bytes_.insert(bytes_.end(), std::begin(data), std::end(data));
  }
  void pressure(PathFinderPressure value) {
    integer<std::uint64_t>(static_cast<std::uint64_t>(value));
    integer<std::uint64_t>(static_cast<std::uint64_t>(value >> 64));
  }
  template <typename Value, typename Write>
  void list(llvm::ArrayRef<Value> values, Write write) {
    integer<std::uint64_t>(values.size());
    for (const Value &value : values)
      write(value);
  }
  void indices(llvm::ArrayRef<PnrIndex> values) {
    list(values, [&](PnrIndex value) { integer(value); });
  }
  /// Histories are mostly zero, so only nonzero entries are written.
  void sparsePressures(llvm::ArrayRef<PathFinderPressure> values) {
    integer<std::uint64_t>(values.size());
    integer<std::uint64_t>(llvm::count_if(
        values, [](PathFinderPressure value) { return value != 0; }));
    for (auto [index, value] : llvm::enumerate(values))
      if (value != 0) {
        integer<std::uint64_t>(index);
        pressure(value);
      }
  }

private:
  std::vector<std::uint8_t> &bytes_;
};

class CaptureReader final {
public:
  explicit CaptureReader(llvm::ArrayRef<std::uint8_t> &bytes)
      : bytes_(bytes) {}

  template <typename Integer> llvm::Expected<Integer> integer() {
    if (bytes_.size() < sizeof(Integer))
      return candidateError("candidate capture bytes are truncated");
    const auto value =
        llvm::support::endian::read<Integer, llvm::endianness::little>(
            bytes_.data());
    bytes_ = bytes_.drop_front(sizeof(Integer));
    return value;
  }
  llvm::Expected<PathFinderPressure> pressure() {
    auto low = integer<std::uint64_t>();
    if (!low)
      return low.takeError();
    auto high = integer<std::uint64_t>();
    if (!high)
      return high.takeError();
    return (static_cast<PathFinderPressure>(*high) << 64) | *low;
  }
  /// Refuses `items` that each occupy `itemBytes` beyond the remaining bytes.
  llvm::Error requireItems(std::uint64_t items, std::size_t itemBytes) const {
    if (items > bytes_.size() / itemBytes)
      return candidateError("candidate capture list is truncated");
    return llvm::Error::success();
  }
  /// A count whose items each occupy at least `itemBytes` remaining bytes.
  llvm::Expected<std::size_t> count(std::size_t itemBytes) {
    auto value = integer<std::uint64_t>();
    if (!value)
      return value.takeError();
    if (llvm::Error error = requireItems(*value, itemBytes))
      return std::move(error);
    return static_cast<std::size_t>(*value);
  }
  template <typename Value, typename Read>
  llvm::Error list(std::vector<Value> &values, std::size_t itemBytes,
                   Read read) {
    auto size = count(itemBytes);
    if (!size)
      return size.takeError();
    values.clear();
    values.reserve(*size);
    for (std::size_t index = 0; index != *size; ++index) {
      auto value = read();
      if (!value)
        return value.takeError();
      values.push_back(std::move(*value));
    }
    return llvm::Error::success();
  }
  llvm::Error indices(std::vector<PnrIndex> &values) {
    return list(values, sizeof(PnrIndex), [&] { return integer<PnrIndex>(); });
  }
  /// A sparse history whose dense length must be the problem's `size`.
  llvm::Error sparsePressures(std::vector<PathFinderPressure> &values,
                              std::size_t size) {
    auto encodedSize = integer<std::uint64_t>();
    if (!encodedSize)
      return encodedSize.takeError();
    if (*encodedSize != size)
      return candidateError("candidate capture history has the wrong width");
    auto nonzero = count(sizeof(std::uint64_t) + 2 * sizeof(std::uint64_t));
    if (!nonzero)
      return nonzero.takeError();
    if (*nonzero > size)
      return candidateError("candidate capture history is malformed");
    values.assign(size, 0);
    std::optional<std::uint64_t> previous;
    for (std::size_t entry = 0; entry != *nonzero; ++entry) {
      auto index = integer<std::uint64_t>();
      if (!index)
        return index.takeError();
      auto value = pressure();
      if (!value)
        return value.takeError();
      if (*index >= size || (previous && *index <= *previous) || *value == 0)
        return candidateError("candidate capture history is malformed");
      values[*index] = *value;
      previous = *index;
    }
    return llvm::Error::success();
  }

private:
  llvm::ArrayRef<std::uint8_t> &bytes_;
};

} // namespace

void SpatialCandidateSnapshot::visitSinkPaths(
    llvm::function_ref<void(const SinkPath &, llvm::ArrayRef<PnrIndex>)> visit)
    const {
  std::vector<PnrIndex> parentArcs;
  std::vector<PnrIndex> path;
  for (const auto &sink : sinkPaths) {
    const auto branch =
        llvm::ArrayRef(arcPaths).slice(sink.pathOffset, sink.pathLength);
    if (sink.attachment == getInvalidPnrIndex()) {
      visit(sink, branch);
      continue;
    }
    const auto &routing = problem->routing();
    if (parentArcs.empty())
      parentArcs.resize(routing.routingEndpoints().size(),
                        getInvalidPnrIndex());
    path.clear();
    const auto root = routeSources[sink.logicalNet];
    for (auto endpoint = sink.attachment; endpoint != root;) {
      const auto arc = parentArcs[endpoint];
      path.push_back(arc);
      endpoint = routing.arcSources()[arc];
    }
    std::reverse(path.begin(), path.end());
    path.insert(path.end(), branch.begin(), branch.end());
    for (const auto arc : branch)
      parentArcs[routing.routingArcs()[arc].target] = arc;
    visit(sink, path);
  }
}

void SpatialCandidateSnapshot::encode(std::vector<std::uint8_t> &bytes) const {
  CaptureWriter writer(bytes);
  writer.integer<std::uint8_t>(supportsUnbinding);
  writer.list(llvm::ArrayRef(computeBindings),
              [&](const SpatialComputeBindingSelection &binding) {
                writer.integer(binding.placement);
                writer.integer(binding.instructionContext);
              });
  writer.list(llvm::ArrayRef(memoryBindings),
              [&](const SpatialMemoryBindingSelection &binding) {
                writer.integer(binding.placement);
              });
  writer.indices(portAttachments);
  writer.indices(graphBoundaryAttachments);
  writer.indices(memoryOperationPlans);
  writer.list(llvm::ArrayRef(logicalMemoryBindings),
              [&](const SpatialLogicalMemoryBindingSelection &binding) {
                writer.integer(binding.target);
                writer.integer<std::uint64_t>(binding.physicalOffsetBytes);
              });
  writer.indices(memoryUseDispatches);
  writer.indices(memoryExposureSelections);
  writer.indices(registerFifoTransfers);
  writer.indices(routeSources);
  if (sinkPaths.empty() ||
      sinkPaths.front().attachment == getInvalidPnrIndex()) {
    writer.list(llvm::ArrayRef(sinkPaths), [&](const SinkPath &path) {
      writer.integer(path.logicalNet);
      writer.integer(path.sink);
      writer.integer(path.endpoint);
      writer.integer<std::uint64_t>(path.pathOffset);
      writer.integer<std::uint64_t>(path.pathLength);
    });
    writer.indices(arcPaths);
  } else {
    // Keep the full paths in the capture wire format for existing readers.
    writer.integer<std::uint64_t>(sinkPaths.size());
    std::uint64_t offset = 0;
    visitSinkPaths([&](const SinkPath &sink, llvm::ArrayRef<PnrIndex> path) {
      writer.integer(sink.logicalNet);
      writer.integer(sink.sink);
      writer.integer(sink.endpoint);
      writer.integer(offset);
      writer.integer<std::uint64_t>(path.size());
      offset += path.size();
    });
    writer.integer(offset);
    visitSinkPaths([&](const SinkPath &, llvm::ArrayRef<PnrIndex> path) {
      for (const auto arc : path)
        writer.integer(arc);
    });
  }
  writer.list(llvm::ArrayRef(routeTagValueOffsets), [&](std::size_t offset) {
    writer.integer<std::uint64_t>(offset);
  });
  writer.list(llvm::ArrayRef(routeTagValues),
              [&](const std::optional<llvm::APInt> &value) {
                writer.integer<std::uint8_t>(value.has_value());
                if (!value)
                  return;
                writer.integer<std::uint32_t>(value->getBitWidth());
                for (unsigned word = 0; word != value->getNumWords(); ++word)
                  writer.integer<std::uint64_t>(value->getRawData()[word]);
              });
}

llvm::Expected<SpatialCandidateSnapshot>
SpatialCandidateSnapshot::decode(FrozenSpatialPnrProblemHandle problem,
                                 llvm::ArrayRef<std::uint8_t> &bytes) {
  CaptureReader reader(bytes);
  SpatialCandidateSnapshot snapshot;
  snapshot.problem = std::move(problem);
  auto unbinding = reader.integer<std::uint8_t>();
  if (!unbinding)
    return unbinding.takeError();
  if (*unbinding > 1)
    return candidateError("candidate capture unbinding flag is malformed");
  snapshot.supportsUnbinding = *unbinding;
  const auto index = [&] { return reader.integer<PnrIndex>(); };
  if (llvm::Error error = reader.list(
          snapshot.computeBindings, 2 * sizeof(PnrIndex),
          [&]() -> llvm::Expected<SpatialComputeBindingSelection> {
            auto placement = index();
            if (!placement)
              return placement.takeError();
            auto context = index();
            if (!context)
              return context.takeError();
            return SpatialComputeBindingSelection{*placement, *context};
          }))
    return std::move(error);
  if (llvm::Error error = reader.list(
          snapshot.memoryBindings, sizeof(PnrIndex),
          [&]() -> llvm::Expected<SpatialMemoryBindingSelection> {
            auto placement = index();
            if (!placement)
              return placement.takeError();
            return SpatialMemoryBindingSelection{*placement};
          }))
    return std::move(error);
  for (auto *values :
       {&snapshot.portAttachments, &snapshot.graphBoundaryAttachments,
        &snapshot.memoryOperationPlans})
    if (llvm::Error error = reader.indices(*values))
      return std::move(error);
  if (llvm::Error error = reader.list(
          snapshot.logicalMemoryBindings,
          sizeof(PnrIndex) + sizeof(std::uint64_t),
          [&]() -> llvm::Expected<SpatialLogicalMemoryBindingSelection> {
            auto target = index();
            if (!target)
              return target.takeError();
            auto offset = reader.integer<std::uint64_t>();
            if (!offset)
              return offset.takeError();
            return SpatialLogicalMemoryBindingSelection{*target, *offset};
          }))
    return std::move(error);
  for (auto *values :
       {&snapshot.memoryUseDispatches, &snapshot.memoryExposureSelections,
        &snapshot.registerFifoTransfers, &snapshot.routeSources})
    if (llvm::Error error = reader.indices(*values))
      return std::move(error);
  if (llvm::Error error = reader.list(
          snapshot.sinkPaths, 3 * sizeof(PnrIndex) + 2 * sizeof(std::uint64_t),
          [&]() -> llvm::Expected<SinkPath> {
            SinkPath path;
            for (PnrIndex *field : {&path.logicalNet, &path.sink,
                                    &path.endpoint}) {
              auto value = index();
              if (!value)
                return value.takeError();
              *field = *value;
            }
            for (std::size_t *field : {&path.pathOffset, &path.pathLength}) {
              auto value = reader.integer<std::uint64_t>();
              if (!value)
                return value.takeError();
              *field = static_cast<std::size_t>(*value);
            }
            return path;
          }))
    return std::move(error);
  if (llvm::Error error = reader.indices(snapshot.arcPaths))
    return std::move(error);
  if (llvm::Error error = reader.list(
          snapshot.routeTagValueOffsets, sizeof(std::uint64_t),
          [&]() -> llvm::Expected<std::size_t> {
            auto offset = reader.integer<std::uint64_t>();
            if (!offset)
              return offset.takeError();
            return static_cast<std::size_t>(*offset);
          }))
    return std::move(error);
  if (llvm::Error error = reader.list(
          snapshot.routeTagValues, sizeof(std::uint8_t),
          [&]() -> llvm::Expected<std::optional<llvm::APInt>> {
            auto present = reader.integer<std::uint8_t>();
            if (!present)
              return present.takeError();
            if (*present > 1)
              return candidateError("candidate capture tag is malformed");
            if (!*present)
              return std::nullopt;
            auto width = reader.integer<std::uint32_t>();
            if (!width)
              return width.takeError();
            if (*width == 0)
              return candidateError("candidate capture tag has no width");
            const auto wordCount = llvm::APInt::getNumWords(*width);
            if (llvm::Error error =
                    reader.requireItems(wordCount, sizeof(std::uint64_t)))
              return std::move(error);
            std::vector<std::uint64_t> words(wordCount);
            for (std::uint64_t &word : words) {
              auto value = reader.integer<std::uint64_t>();
              if (!value)
                return value.takeError();
              word = *value;
            }
            llvm::APInt value(*width, words);
            // Bits above the width are not part of the canonical encoding.
            if (llvm::ArrayRef(value.getRawData(), value.getNumWords()) !=
                llvm::ArrayRef(words))
              return candidateError("candidate capture tag is not canonical");
            return std::optional(std::move(value));
          }))
    return std::move(error);
  return snapshot;
}

llvm::Expected<SpatialCandidateSnapshot::SinkPath>
detail::captureRoutedSinkBranch(const RouteTreeState &tree, PnrIndex logicalNet,
                                PnrIndex sink,
                                llvm::MutableArrayRef<PnrIndex> capturedForNet,
                                std::vector<PnrIndex> &arcPaths) {
  const auto endpoint = tree.sinkEndpoint(sink);
  if (!endpoint)
    return candidateError("cannot capture an unbound sink");
  const auto arcs = tree.routingGraph().routingArcs();
  auto slot = tree.sinkNode(sink);
  if (!slot)
    return candidateError("snapshot sink is absent from its RouteTree");
  const auto offset = arcPaths.size();
  PnrIndex attachment = getInvalidPnrIndex();
  for (std::size_t depth = 0;; ++depth) {
    if (depth > tree.nodeStorage().size())
      return candidateError("snapshot RouteTree contains a cycle");
    const RouteTreeNode &node = tree.node(*slot);
    if (capturedForNet[node.endpoint] == logicalNet) {
      attachment = node.endpoint;
      break;
    }
    if (node.parentArc >= arcs.size())
      return candidateError("snapshot RouteTree arc is out of range");
    arcPaths.push_back(node.parentArc);
    slot = tree.parentNodeSlot(*slot);
    if (!slot)
      return candidateError("snapshot RouteTree parent is absent");
  }
  const auto branch = llvm::MutableArrayRef(arcPaths).drop_front(offset);
  std::reverse(branch.begin(), branch.end());
  for (const auto arc : branch)
    capturedForNet[arcs[arc].target] = logicalNet;
  return SpatialCandidateSnapshot::SinkPath{logicalNet, sink,   *endpoint,
                                            attachment, offset, branch.size()};
}

llvm::Expected<detail::SpatialRoutedBranchCapture>
detail::captureRoutedBranches(const SpatialCandidateState &candidate,
                              llvm::ArrayRef<PnrIndex> logicalNets) {
  const auto nets = candidate.problem().transfers().logicalNets();
  SpatialRoutedBranchCapture capture;
  std::size_t sinkCount = 0;
  std::size_t arcCount = 0;
  for (PnrIndex net : logicalNets) {
    if (candidate.usesRegisterFifo(net))
      continue;
    const auto nodes = candidate.routeTree(net).activeNodeCount();
    if (nodes == 0)
      return candidateError("branch capture requires routed nets");
    if (nets[net].sinkCount > capture.sinks.max_size() - sinkCount ||
        nodes - 1 > capture.arcs.max_size() - arcCount)
      return candidateError("branch capture exceeds host vector size");
    sinkCount += nets[net].sinkCount;
    arcCount += nodes - 1;
  }
  capture.sinks.reserve(sinkCount);
  capture.arcs.reserve(arcCount);
  std::vector<PnrIndex> capturedForNet(
      candidate.problem().routing().routingEndpoints().size(),
      getInvalidPnrIndex());
  for (PnrIndex net : logicalNets) {
    if (candidate.usesRegisterFifo(net))
      continue;
    const auto &tree = candidate.routeTree(net);
    capturedForNet[*tree.sourceEndpoint()] = net;
    for (PnrIndex sink = 0; sink != nets[net].sinkCount; ++sink) {
      auto branch = captureRoutedSinkBranch(tree, net, sink, capturedForNet,
                                            capture.arcs);
      if (!branch)
        return branch.takeError();
      capture.sinks.push_back(*branch);
    }
  }
  return capture;
}

std::optional<std::uint64_t>
detail::routedBranchCaptureBound(const FrozenSpatialPnrProblem &problem,
                                 std::uint64_t regionalDecisionLimit) {
  const std::uint64_t sinks = problem.transfers().logicalNetSinks().size();
  const std::uint64_t endpoints = problem.routing().routingEndpoints().size();
  const auto trees =
      std::min({std::uint64_t(problem.transfers().logicalNets().size()), sinks,
                regionalDecisionLimit});
  const auto arcs =
      llvm::checkedMulUnsigned(trees, endpoints == 0 ? 0 : endpoints - 1);
  const auto arcBytes =
      arcs ? llvm::checkedMulUnsigned(*arcs, std::uint64_t(sizeof(PnrIndex)))
           : std::nullopt;
  const auto sinkBytes = llvm::checkedMulUnsigned(
      sinks, std::uint64_t(sizeof(SpatialCandidateSnapshot::SinkPath)));
  if (!arcBytes || !sinkBytes)
    return std::nullopt;
  return llvm::checkedAddUnsigned(*arcBytes, *sinkBytes);
}

llvm::Expected<SpatialCandidateSnapshot>
SpatialCandidateState::snapshot() const {
  if (activeTransaction_)
    return candidateError("cannot snapshot an active candidate transaction");

  SpatialCandidateSnapshot snapshot;
  snapshot.problem = problem_;
  snapshot.supportsUnbinding = supportsUnbinding_;
  snapshot.computeBindings = computeBindings_;
  snapshot.memoryBindings = memoryBindings_;
  snapshot.portAttachments = portAttachments_;
  snapshot.graphBoundaryAttachments = graphBoundaryAttachments_;
  snapshot.memoryOperationPlans = memoryOperationPlans_;
  snapshot.logicalMemoryBindings = logicalMemoryBindings_;
  snapshot.memoryUseDispatches = memoryUseDispatches_;
  snapshot.memoryExposureSelections = memoryExposureSelections_;
  snapshot.registerFifoTransfers = registerFifoTransfers_;

  const FrozenSpatialRoutingGraph &routing = problem_->routing();
  snapshot.routeSources.assign(routeTrees_.size(), getInvalidPnrIndex());
  snapshot.sinkPaths.reserve(problem_->transfers().logicalNetSinks().size());
  snapshot.routeTagValueOffsets.reserve(routeTrees_.size() + 1);
  snapshot.routeTagValueOffsets.push_back(0);
  std::size_t arcCount = 0;
  std::size_t tagCount = 0;
  for (PnrIndex net = 0; net != routeTrees_.size(); ++net) {
    if (usesRegisterFifo(net))
      continue;
    const auto nodes = routeTree(net).activeNodeCount();
    const auto branches = nodes ? nodes - 1 : 0;
    const auto tags = tagValues(net).size();
    if (branches > snapshot.arcPaths.max_size() - arcCount ||
        tags > snapshot.routeTagValues.max_size() - tagCount)
      return candidateError("candidate snapshot exceeds host vector size");
    arcCount += branches;
    tagCount += tags;
  }
  snapshot.arcPaths.reserve(arcCount);
  snapshot.routeTagValues.reserve(tagCount);
  std::vector<PnrIndex> capturedForNet(routing.routingEndpoints().size(),
                                       getInvalidPnrIndex());
  for (PnrIndex logicalNet = 0; logicalNet != routeTrees_.size();
       ++logicalNet) {
    if (usesRegisterFifo(logicalNet)) {
      snapshot.routeTagValueOffsets.push_back(snapshot.routeTagValues.size());
      continue;
    }
    const RouteTreeState &sourceTree = routeTree(logicalNet);
    const auto source = sourceTree.sourceEndpoint();
    if (source) {
      snapshot.routeSources[logicalNet] = *source;
      capturedForNet[*source] = logicalNet;
    }

    const PnrIndex sinkCount =
        problem_->transfers().logicalNets()[logicalNet].sinkCount;
    for (PnrIndex sink = 0; sink != sinkCount; ++sink) {
      const auto endpoint = sourceTree.sinkEndpoint(sink);
      if (!endpoint)
        continue;
      if (!source)
        return candidateError("snapshot RouteTree binds a sink without source");

      auto branch = detail::captureRoutedSinkBranch(
          sourceTree, logicalNet, sink, capturedForNet, snapshot.arcPaths);
      if (!branch)
        return branch.takeError();
      snapshot.sinkPaths.push_back(*branch);
    }
    const auto values = tagValues(logicalNet);
    snapshot.routeTagValues.insert(snapshot.routeTagValues.end(),
                                   values.begin(), values.end());
    snapshot.routeTagValueOffsets.push_back(snapshot.routeTagValues.size());
  }
  return snapshot;
}

llvm::Expected<SpatialCandidateStateHandle>
SpatialCandidateState::materialize(const SpatialCandidateSnapshot &snapshot) {
  if (!snapshot.problem)
    return candidateError("candidate snapshot has no problem owner");
  if (snapshot.routeTagValueOffsets.size() !=
          snapshot.problem->transfers().logicalNets().size() + 1 ||
      snapshot.routeTagValueOffsets.empty() ||
      snapshot.routeTagValueOffsets.front() != 0 ||
      snapshot.routeTagValueOffsets.back() != snapshot.routeTagValues.size())
    return candidateError("candidate snapshot tag CSR is malformed");
  const SpatialCandidateInitialization initialization{
      snapshot.computeBindings,       snapshot.memoryBindings,
      snapshot.portAttachments,       snapshot.graphBoundaryAttachments,
      snapshot.memoryOperationPlans,  snapshot.logicalMemoryBindings,
      snapshot.memoryUseDispatches,   snapshot.memoryExposureSelections,
      snapshot.registerFifoTransfers,
  };
  auto cloned = createImpl(snapshot.problem, initialization,
                          snapshot.supportsUnbinding);
  if (!cloned)
    return cloned.takeError();

  SpatialCandidateScratch scratch;
  if (llvm::Error error = scratch.prepare(*snapshot.problem))
    return std::move(error);
  auto move = (*cloned)->beginMove(scratch);
  if (!move)
    return move.takeError();

  const auto arcs = snapshot.problem->routing().routingArcs();
  if (snapshot.routeSources.size() !=
      snapshot.problem->transfers().logicalNets().size())
    return candidateError("candidate snapshot route sources are malformed");
  std::size_t nextSinkPath = 0;
  for (PnrIndex logicalNet = 0; logicalNet != snapshot.routeSources.size();
       ++logicalNet) {
    const PnrIndex source = snapshot.routeSources[logicalNet];
    if (source == getInvalidPnrIndex())
      continue;
    if (llvm::Error error = move->bindRouteSource(logicalNet, source))
      return std::move(error);

    for (; nextSinkPath != snapshot.sinkPaths.size() &&
           snapshot.sinkPaths[nextSinkPath].logicalNet == logicalNet;
         ++nextSinkPath) {
      const SpatialCandidateSnapshot::SinkPath &record =
          snapshot.sinkPaths[nextSinkPath];
      if (llvm::Error error =
              move->bindRouteSink(logicalNet, record.sink, record.endpoint))
        return std::move(error);
      if (record.pathOffset > snapshot.arcPaths.size() ||
          record.pathLength > snapshot.arcPaths.size() - record.pathOffset)
        return candidateError("candidate snapshot arc path is truncated");
      const llvm::ArrayRef<PnrIndex> forwardPath =
          llvm::ArrayRef<PnrIndex>(snapshot.arcPaths)
              .slice(record.pathOffset, record.pathLength);
      if (record.attachment != getInvalidPnrIndex()) {
        if (llvm::Error error = move->attachRoutePath(
                logicalNet, record.attachment, forwardPath, record.sink))
          return std::move(error);
        continue;
      }
      PnrIndex attachment = source;
      std::size_t pathBegin = 0;
      const RouteTreeState &targetTree = (*cloned)->routeTree(logicalNet);
      for (auto [index, arc] : llvm::enumerate(forwardPath)) {
        if (arc >= arcs.size())
          return candidateError("snapshot RouteTree arc is out of range");
        if (targetTree.findNode(arcs[arc].target)) {
          attachment = arcs[arc].target;
          pathBegin = index + 1;
        }
      }
      if (llvm::Error error = move->attachRoutePath(
              logicalNet, attachment, forwardPath.drop_front(pathBegin),
              record.sink))
        return std::move(error);
    }
  }
  if (nextSinkPath != snapshot.sinkPaths.size())
    return candidateError("candidate snapshot sink is out of net order");

  if (llvm::Error error = move->commit())
    return std::move(error);

  auto tagMove = (*cloned)->beginMove(scratch);
  if (!tagMove)
    return tagMove.takeError();
  for (PnrIndex logicalNet = 0;
       logicalNet != snapshot.problem->transfers().logicalNets().size();
       ++logicalNet) {
    const std::size_t begin = snapshot.routeTagValueOffsets[logicalNet];
    const std::size_t end = snapshot.routeTagValueOffsets[logicalNet + 1];
    if (begin > end || end > snapshot.routeTagValues.size())
      return candidateError("candidate snapshot tag slice is malformed");
    if (end - begin != (*cloned)->tagValues(logicalNet).size())
      return candidateError(
          "candidate snapshot tag slice disagrees with its RouteTree");
    for (std::size_t local = 0; local != end - begin; ++local) {
      const auto &value = snapshot.routeTagValues[begin + local];
      if (!value)
        continue;
      if (llvm::Error error = tagMove->setPhysicalTagValue(
              logicalNet, static_cast<PnrIndex>(local), *value))
        return std::move(error);
    }
  }
  if (llvm::Error error = tagMove->commit())
    return std::move(error);
  if (llvm::Error error = (*cloned)->verify())
    return std::move(error);
  return std::move(*cloned);
}

llvm::Expected<SpatialCandidateStateHandle>
SpatialCandidateState::cloneCommitted() const {
  if (activeTransaction_)
    return candidateError("cannot capture an active candidate move");
  auto clone = SpatialCandidateStateHandle(new SpatialCandidateState(*this));
  for (auto &route : clone->routeTrees_) {
    auto copied = route->cloneCommitted();
    if (!copied)
      return copied.takeError();
    route = std::move(*copied);
  }
  auto handshake = handshake_->cloneCommitted();
  if (!handshake)
    return handshake.takeError();
  clone->handshake_ = std::move(*handshake);
  return clone;
}

struct SpatialCandidateCapture::Storage final {
  SpatialCandidateStateHandle candidate;
  PathFinderPressure presentPressure = 0;
  std::vector<PathFinderPressure> routeHistory;
  std::vector<PathFinderPressure> residentTagHistory;
  std::vector<PathFinderPressure> encodingTagHistory;
  std::uint64_t pressureSaturations = 0;
  std::uint64_t endpointExpansions = 0;
  std::uint64_t endpointQueries = 0;
  std::uint64_t negotiationIterations = 0;
};

const FrozenSpatialPnrProblem *SpatialCandidateCapture::problem() const {
  return storage_ ? &storage_->candidate->problem() : nullptr;
}

llvm::Expected<SpatialCandidateCapture>
SpatialActionExecutorScratch::captureCandidate() const {
  if (!candidate_ || !routeCosts_ || activeProbe_ ||
      routeCosts_->selectedLogicalNet() ||
      routeCosts_->hasActiveTagProjectionDelta())
    return detail::executorError("capture requires an idle prepared executor");
  auto snapshot = candidate_->cloneCommitted();
  if (!snapshot)
    return snapshot.takeError();
  auto storage = std::make_shared<SpatialCandidateCapture::Storage>();
  storage->candidate = std::move(*snapshot);
  storage->presentPressure = routeCosts_->presentPressure_;
  storage->routeHistory = routeCosts_->historyPressure_;
  storage->residentTagHistory = routeCosts_->tagResidentHistoryPressure_;
  storage->encodingTagHistory = routeCosts_->tagEncodingHistoryPressure_;
  storage->pressureSaturations = routeCosts_->pressureSaturations_;
  storage->endpointExpansions = router_.endpointExpansionCount();
  storage->endpointQueries = router_.endpointQueryCount();
  storage->negotiationIterations = router_.negotiationIterationCount();
  return SpatialCandidateCapture(std::move(storage));
}

llvm::Expected<SpatialCandidateStateHandle>
SpatialActionExecutorScratch::restoreCandidate(
    const SpatialCandidateCapture &capture, SpatialPnrWorkLedgerView workLedger,
    ExecutionControlView executionControl) {
  if (!capture.storage_)
    return detail::executorError("candidate capture has no owner");
  const auto &saved = *capture.storage_;
  auto candidate = saved.candidate->cloneCommitted();
  if (!candidate)
    return candidate.takeError();
  if (llvm::Error error = prepare(**candidate, workLedger, executionControl))
    return std::move(error);

  routeCosts_->presentPressure_ = saved.presentPressure;
  routeCosts_->historyPressure_ = saved.routeHistory;
  routeCosts_->tagResidentHistoryPressure_ = saved.residentTagHistory;
  routeCosts_->tagEncodingHistoryPressure_ = saved.encodingTagHistory;
  routeCosts_->pressureSaturations_ = saved.pressureSaturations;
  if (llvm::Error error = routeCosts_->recomputeCommittedCosts()) {
    candidate_ = nullptr;
    routeCosts_.reset();
    return std::move(error);
  }
  router_.netRouter_.restoreRouteWork(saved.endpointExpansions,
                                      saved.endpointQueries);
  router_.negotiationIterationCount_ = saved.negotiationIterations;
  return candidate;
}

llvm::Error
SpatialCandidateCapture::encode(std::vector<std::uint8_t> &bytes) const {
  if (!storage_)
    return candidateError("candidate capture has no owner");
  auto snapshot = storage_->candidate->snapshot();
  if (!snapshot)
    return snapshot.takeError();
  snapshot->encode(bytes);
  CaptureWriter writer(bytes);
  writer.pressure(storage_->presentPressure);
  writer.sparsePressures(storage_->routeHistory);
  writer.sparsePressures(storage_->residentTagHistory);
  writer.sparsePressures(storage_->encodingTagHistory);
  for (std::uint64_t counter :
       {storage_->pressureSaturations, storage_->endpointExpansions,
        storage_->endpointQueries, storage_->negotiationIterations})
    writer.integer(counter);
  return llvm::Error::success();
}

llvm::Expected<SpatialCandidateCapture>
SpatialCandidateCapture::decode(FrozenSpatialPnrProblemHandle problem,
                                llvm::ArrayRef<std::uint8_t> &bytes) {
  auto snapshot = SpatialCandidateSnapshot::decode(std::move(problem), bytes);
  if (!snapshot)
    return snapshot.takeError();
  auto candidate = SpatialCandidateState::materialize(*snapshot);
  if (!candidate)
    return candidate.takeError();
  auto storage = std::make_shared<Storage>();
  storage->candidate = std::move(*candidate);
  CaptureReader reader(bytes);
  auto present = reader.pressure();
  if (!present)
    return present.takeError();
  storage->presentPressure = *present;
  // Each history is as wide as the route cost state sizes it from the problem.
  const auto &frozen = storage->candidate->problem();
  const std::size_t tagDomainCount =
      frozen.routing().tagContinuity().matchDomains().size();
  for (auto [history, size] :
       {std::pair{&storage->routeHistory,
                  frozen.resources().capacityDimensions().size()},
        std::pair{&storage->residentTagHistory, tagDomainCount},
        std::pair{&storage->encodingTagHistory, tagDomainCount}})
    if (llvm::Error error = reader.sparsePressures(*history, size))
      return std::move(error);
  for (std::uint64_t *counter :
       {&storage->pressureSaturations, &storage->endpointExpansions,
        &storage->endpointQueries, &storage->negotiationIterations}) {
    auto value = reader.integer<std::uint64_t>();
    if (!value)
      return value.takeError();
    *counter = *value;
  }
  return SpatialCandidateCapture(std::move(storage));
}
