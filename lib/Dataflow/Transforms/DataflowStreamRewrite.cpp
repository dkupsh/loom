#include "DataflowRewriteInternal.h"

#include "Dataflow/IR/DataflowGraphValidation.h"
#include "Dataflow/IR/DataflowOps.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace dataflow::detail {
namespace {

struct CompletionCollectors {
  llvm::SmallVector<CarryOp> carries;
  llvm::SmallVector<DemuxOp> exits;
};

CompletionCollectors collectCompletions(StreamOp stream) {
  CompletionCollectors result;
  for (mlir::Operation *user : stream.getPhase().getUsers()) {
    auto carry = llvm::dyn_cast<CarryOp>(user);
    if (!carry || carry.getCond() != stream.getPhase() ||
        !llvm::isa<mlir::NoneType>(carry.getOutput().getType()) ||
        carry.getOutput().use_empty())
      continue;
    llvm::SmallVector<DemuxOp> exits;
    bool completionOnly = llvm::all_of(
        carry.getOutput().getUsers(), [&](mlir::Operation *consumer) {
          auto demux = llvm::dyn_cast<DemuxOp>(consumer);
          if (!demux || demux.getInput() != carry.getOutput() ||
              demux.getSel() != stream.getPhase() ||
              demux.getOutputs().size() != 2 ||
              !demux.getOutputs()[1].use_empty())
            return false;
          exits.push_back(demux);
          return true;
        });
    if (completionOnly) {
      result.carries.push_back(carry);
      result.exits.append(exits);
    }
  }
  return result;
}

StreamOp splitCompletionPhase(StreamOp stream,
                              const CompletionCollectors &collectors) {
  mlir::OpBuilder builder(stream);
  auto completion = StreamOp::create(
      builder, stream.getLoc(), stream.getIv().getType(),
      stream.getPhase().getType(), stream.getInit(), stream.getLimit(),
      stream.getStep(), stream.getStepKind(), stream.getPredicate());
  for (CarryOp carry : collectors.carries)
    carry.getCondMutable().assign(completion.getPhase());
  for (DemuxOp exit : collectors.exits)
    exit.getSelMutable().assign(completion.getPhase());
  return completion;
}

llvm::Expected<bool>
applyValidCompletionSplit(StreamOp source,
                          const CompletionCollectors &collectors,
                          RetirementCloseBudget &budget) {
  auto completion = splitCompletionPhase(source, collectors);
  auto graph = source->getParentOfType<GraphOp>();
  auto ret = llvm::cast<GraphReturnOp>(graph.getBody().front().getTerminator());
  for (mlir::Value phase : {source.getPhase(), completion.getPhase()}) {
    auto covered = retirementCoversClose(phase, ret.getComplete(), budget);
    if (!covered)
      return covered.takeError();
    if (!*covered)
      return false;
  }

  // The split changes the alignment of the collectors and can invalidate
  // cardinality even when both streams have causal close witnesses.
  if (llvm::Error error = validateFinalizedGraph(graph, budget)) {
    if (error.isA<GraphValidationBudgetExceeded>())
      return std::move(error);
    llvm::consumeError(std::move(error));
    return false;
  }
  return true;
}

llvm::Expected<bool> hasValidCompletionSplit(StreamOp stream,
                                             RetirementCloseBudget &budget) {
  auto graph = stream->getParentOfType<GraphOp>();
  mlir::IRMapping mapping;
  mlir::OwningOpRef<GraphOp> candidate(
      llvm::cast<GraphOp>(graph->clone(mapping)));
  auto source = llvm::cast<StreamOp>(mapping.lookup(stream.getOperation()));
  return applyValidCompletionSplit(source, collectCompletions(source), budget);
}

} // namespace

llvm::Expected<DataflowRewriteEnumeration>
enumerateStreamCompletionPhaseSplitDecisions(
    const CanonicalDataflowArtifact &parent) {
  DataflowRewriteEnumeration result;
  // Every split proof charges one budget in canonical actor order. A split
  // still unproven when it runs out yields no decision.
  RetirementCloseBudget budget;
  for (const CanonicalActorView &actor : parent.view().actors()) {
    auto stream = llvm::dyn_cast<StreamOp>(actor.op);
    if (!stream || collectCompletions(stream).carries.empty())
      continue;
    if (budget.exhausted()) {
      ++result.unprovenSplits;
      continue;
    }
    auto valid = hasValidCompletionSplit(stream, budget);
    if (!valid) {
      if (llvm::Error error = llvm::handleErrors(
              valid.takeError(), [](const GraphValidationBudgetExceeded &) {}))
        return std::move(error);
      ++result.unprovenSplits;
      continue;
    }
    if (*valid)
      result.decisions.emplace_back(
          StreamCompletionPhaseSplitRewrite{actor.ref.entity});
  }
  llvm::sort(result.decisions, dataflowRewriteDecisionLess);
  return result;
}

llvm::Expected<std::optional<MaterializedDataflowRewriteProjection>>
materializeStreamCompletionPhaseSplitProjection(
    const CanonicalDataflowArtifact &parent,
    const StreamCompletionPhaseSplitRewrite &decision,
    llvm::ArrayRef<StaticGraphLaunchRef> trackedStaticGraphLaunches) {
  auto actor =
      parent.view().resolve(ActorRef{parent.identity(), decision.stream});
  if (!actor)
    return actor.takeError();
  auto stream = llvm::dyn_cast<StreamOp>(actor->op);
  if (!stream || collectCompletions(stream).carries.empty())
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "dataflow_stream_rewrite_invalid: source lacks separable completion "
        "collectors");
  mlir::IRMapping mapping;
  mlir::OwningOpRef<mlir::ModuleOp> candidate(
      llvm::cast<mlir::ModuleOp>(parent.module()->clone(mapping)));
  auto source = llvm::cast<StreamOp>(mapping.lookup(stream.getOperation()));
  // A requested split is proved on its candidate graph with a full budget.
  RetirementCloseBudget budget;
  auto valid =
      applyValidCompletionSplit(source, collectCompletions(source), budget);
  if (!valid)
    return valid.takeError();
  if (!*valid)
    return std::optional<MaterializedDataflowRewriteProjection>{};
  return finalizeDataflowRewriteCandidate(parent, *candidate, mapping,
                                          trackedStaticGraphLaunches);
}

} // namespace dataflow::detail
