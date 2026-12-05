#include "PnR/SpatialCorrectionStart.h"
#include "PnR/CorrectionObservation.h"

#include "SpatialBindingRelationModel.h"
#include "SpatialMemoryConstraintModel.h"

using namespace loom::pnr;

llvm::Expected<SpatialCorrectionStartResult>
loom::pnr::createSpatialCorrectionStart(FrozenSpatialPnrProblemHandle problem,
                                        SpatialActionExecutorScratch &executor,
                                        SpatialPnrWorkLedgerView workLedger,
                                        ExecutionControlView executionControl) {
  using Kind = SpatialCorrectionStartKind;
  if (executionControl.stopRequested())
    return SpatialCorrectionStartResult{Kind::Interrupted, nullptr};
  if (problem && problem->config().policy().search.correctionPolicy())
    if (const auto &failure = correctionObservationAdmission(*problem))
      return llvm::createStringError(
          std::make_error_code(std::errc::operation_not_supported),
          describeCorrectionObservationFailure(*failure));
  auto candidate = SpatialCandidateState::createUnbound(problem);
  if (!candidate) {
    std::optional<SpatialCorrectionStartResult> failure;
    auto unhandled = llvm::handleErrors(
        candidate.takeError(),
        [&](const detail::InitializerRelationSolveFailure &error) {
          failure = SpatialCorrectionStartResult{
              Kind::UnplacedRealizations, nullptr,
              error.kind() ==
                  detail::InitializerRelationSolveFailureKind::WorkLimit};
        },
        [&](const detail::SpatialMemoryConstraintSolveFailure &) {
          failure = SpatialCorrectionStartResult{Kind::UnplacedRealizations,
                                                 nullptr, true};
        });
    if (unhandled)
      return std::move(unhandled);
    return std::move(*failure);
  }
  SpatialCorrectionStartResult result{Kind::Ready, std::move(*candidate)};
  if (llvm::Error error =
          executor.prepare(*result.candidate, workLedger, executionControl))
    return std::move(error);

  const auto apply = [&](const SpatialMappingAction &action) -> llvm::Error {
    auto probe = executor.probe(
        *result.candidate, action,
        SpatialActionExecutionContext::LearnedCorrection);
    if (probe)
      return probe->commit();
    return llvm::handleErrors(
        probe.takeError(), [&](const SpatialActionTransitionFailure &failure) {
          if (failure.kind() == SpatialActionTransitionFailureKind::Interrupted)
            result.kind = Kind::Interrupted;
          else {
            result.kind = Kind::UnplacedRealizations;
            result.semanticLimitReached =
                failure.kind() == SpatialActionTransitionFailureKind::WorkLimit;
          }
        });
  };

  const auto &model = problem->bindingRelations();
  for (PnrIndex realization = 0; realization < model.computeDecisionCount();
       ++realization) {
    const auto choices = model.computeChoices(realization);
    if (choices.size() != 1)
      continue;
    if (llvm::Error error = apply(SpatialRealizationBindingAction(
            SpatialComputeBindingAction{realization, choices[0].placement,
                                        choices[0].instructionContext})))
      return std::move(error);
    if (result.kind != Kind::Ready)
      return result;
  }
  for (PnrIndex realization = 0; realization < model.memoryDecisionCount();
       ++realization) {
    const auto choices = model.memoryChoices(realization);
    if (choices.size() != 1)
      continue;
    if (llvm::Error error = apply(SpatialRealizationBindingAction(
            SpatialMemoryBindingAction{realization, choices[0].placement})))
      return std::move(error);
    if (result.kind != Kind::Ready)
      return result;
  }
  for (PnrIndex net = 0; net < problem->transfers().logicalNets().size();
       ++net) {
    if (result.candidate->usesRegisterFifo(net))
      continue;
    const RouteTreeState &tree = result.candidate->routeTree(net);
    bool missing = false;
    for (PnrIndex sink = 0; sink < tree.sinkObligationCount(); ++sink)
      missing |=
          result.candidate->sinkReady(net, sink) && !tree.sinkEndpoint(sink);
    if (!missing)
      continue;
    if (llvm::Error error =
            apply(SpatialTransportRoutingAction(SpatialWholeNetRoutingAction{
                net, SpatialWholeNetDispositionKind::Preferred,
                getInvalidPnrIndex(),
                SpatialWholeNetRoutingScope::MissingOnly})))
      return std::move(error);
    if (result.kind != Kind::Ready)
      return result;
  }
  if (executionControl.stopRequested())
    result.kind = Kind::Interrupted;
  return result;
}
