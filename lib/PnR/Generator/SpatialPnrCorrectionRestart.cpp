#include "SpatialPnrRestart.h"

#include "LearnedPolicy/ScriptedPolicy.h"
#include "PnR/CorrectionObservation.h"
#include "PnR/DeterministicSearchProtocol.h"
#include "PnR/SpatialPnrStages.h"
#include "SpatialPnrAccounting.h"

#include "Common/MappingDebugLog.h"

namespace loom::pnr::detail {
namespace {

llvm::StringRef spelling(SpatialCorrectionEnding ending) {
  switch (ending) {
  case SpatialCorrectionEnding::NoAnchors:
    return "no_anchors";
  case SpatialCorrectionEnding::StepLimitReached:
    return "step_limit_reached";
  case SpatialCorrectionEnding::NoProgressLimitReached:
    return "no_progress_limit_reached";
  case SpatialCorrectionEnding::FirstFeasible:
    return "first_feasible";
  }
  llvm_unreachable("unknown correction ending");
}

llvm::StringRef spelling(SpatialCorrectionHandoffKind handoff) {
  switch (handoff) {
  case SpatialCorrectionHandoffKind::Feasible:
    return "feasible";
  case SpatialCorrectionHandoffKind::Routed:
    return "routed";
  case SpatialCorrectionHandoffKind::Complete:
    return "complete";
  }
  llvm_unreachable("unknown correction handoff");
}

llvm::Expected<SpatialCorrectionAction>
decodeCorrectionAction(const learned::ScriptedPolicy &scorer,
                       learned::CorrectionSamplingStream &sampling,
                       const SpatialCorrectionRun &run) {
  using Error = learned::CorrectionScoringError;
  const auto result = learned::sampleCorrectionAction(
      scorer, sampling, buildCorrectionObservation(run), run.anchors().size(),
      buildCorrectionCandidateSet);
  const auto failure = [](llvm::StringRef diagnostic) {
    return llvm::createStringError(std::make_error_code(std::errc::io_error),
                                   diagnostic);
  };
  switch (result.error) {
  case Error::None:
    return SpatialCorrectionAction{static_cast<PnrIndex>(result.anchor),
                                   static_cast<PnrIndex>(result.value)};
  case Error::InvalidScoreTensor:
    return failure("correction policy returned an invalid score tensor");
  case Error::InvalidLogit:
    return failure("correction policy logits violate support or finiteness");
  case Error::TorchFailure:
    return failure("libtorch failed while scoring a correction action");
  case Error::InternalError:
    return failure("correction policy scoring failed internally");
  case Error::Unsupported:
    return failure("correction policy scoring runtime is unavailable");
  }
  llvm_unreachable("unknown correction scoring error");
}

SpatialCorrectionTraceDecision traceDecision(const SpatialCorrectionRun &run,
                                             SpatialCorrectionAction action) {
  const auto &index = run.candidate().problem().realizations();
  auto binding = run.binding(action);
  if (const auto *compute = std::get_if<SpatialComputeBindingAction>(&binding))
    return {
        index.computeRealizations()[compute->realization].reference,
        SpatialCorrectionTraceComputeValue{
            index.computePlacements()[compute->placement].fu,
            index.computeInstructionContexts()[compute->instructionContext]}};
  const auto &memory = std::get<SpatialMemoryBindingAction>(binding);
  return {index.memoryRealizations()[memory.realization].reference,
          index.memoryPlacements()[memory.placement].memory};
}

llvm::json::Value objectiveCodes(const dse::ObjectiveVector &objective) {
  llvm::json::Array codes;
  for (auto code : objective.codes())
    codes.push_back(code);
  return codes;
}

} // namespace

SpatialRestartResult runSpatialCorrectionRestart(
    const FrozenSpatialPnrProblemHandle &problem, std::uint32_t attempt,
    const SpatialPnrCorrectionInputs &inputs,
    const SpatialRecordedCorrectionSlot *recorded,
    const learned::ScriptedPolicy *scorer, std::uint64_t samplingSeed,
    ExecutionControlView control) {
  using Disposition = SpatialRestartDisposition;
  using Owner = InternalSpatialPnrGenerationReason;
  using Stage = SpatialPnrInterruptionStage;
  using Start = SpatialCorrectionStartKind;
  SpatialRestartResult result;
  result.internalReason = Owner::Correction;
  result.interruptionStage = Stage::SeedConstruction;

  SpatialCorrectionRun correction(attempt);
  const auto finish = [&]() -> SpatialRestartResult {
    if (result.workerScratchRetainedBytes == 0)
      result.workerScratchRetainedBytes = correction.retainedExecutorBytes();
    if (correction.statistics().startObjective) {
      if (!result.correction)
        result.correction.emplace();
      result.correction->run = correction.statistics();
    }
    if (scorer) {
      auto &transitions = result.correctionTransitions.emplace();
      transitions.ending = correction.statistics().ending;
      transitions.decisions.reserve(correction.decisions().size());
      for (auto action : correction.decisions())
        transitions.decisions.push_back(traceDecision(correction, action));
    }
    if (inputs.record)
      inputs.record(attempt, correction.decisions(),
                    correction.statistics().ending);
    return std::move(result);
  };
  const auto fail = [&](llvm::Error error, Owner owner = Owner::Correction) {
    result.internalReason = owner;
    if (recorded && error.isA<SpatialUnsupportedCorrectionAction>())
      result.disposition = Disposition::CorrectionTraceMismatch;
    result.diagnostic = llvm::toString(std::move(error));
    return finish();
  };
  const auto mismatch = [&](llvm::StringRef diagnostic) {
    result.disposition = Disposition::CorrectionTraceMismatch;
    result.diagnostic = diagnostic.str();
    return finish();
  };
  const auto unplaced = [&](bool limit) {
    result.disposition = Disposition::UnplacedRealizations;
    result.semanticLimitReached = limit;
    result.unplacedRealizations = correction.statistics().unplaced;
    result.diagnostic = "unplaced realizations: " +
                        std::to_string(*result.unplacedRealizations);
    return finish();
  };
  if (control.stopRequested()) {
    result.disposition = Disposition::Interrupted;
    return finish();
  }
  const auto work = canonicalSpatialWorkLedger(result.accounting);
  if (llvm::Error error = work.plan(SpatialPnrWorkKind::SeedAttempt))
    return fail(std::move(error), Owner::AccountingOverflow);
  if (llvm::Error error = work.consume(SpatialPnrWorkKind::SeedAttempt))
    return fail(std::move(error), Owner::AccountingOverflow);
  auto start = correction.start(problem, work, control);
  if (!start)
    return fail(start.takeError());
  switch (*start) {
  case Start::Interrupted:
    result.disposition = Disposition::Interrupted;
    return finish();
  case Start::UnplacedRealizations:
    if (recorded && (!recorded->decisions.empty() || recorded->ending))
      return mismatch("recorded slot entered correction after failed start");
    return unplaced(correction.startSemanticLimitReached());
  case Start::Ready:
    break;
  }

  result.interruptionStage = Stage::Correction;
  bool exhaustedRecording = false;
  std::shared_ptr<learned::CorrectionSamplingStream> sampling;
  if (llvm::Error error =
          correction.run([&](const SpatialCorrectionRun &run)
                             -> llvm::Expected<SpatialCorrectionAction> {
            if (!recorded) {
              if (!sampling) {
                auto stream = DeterministicPnrRandomStream::create(
                    samplingSeed, attempt,
                    PnrRandomStreamPurpose::CorrectionSampling);
                sampling =
                    learned::createCorrectionSamplingStream(stream.nextU64());
                if (!sampling)
                  return llvm::createStringError(
                      std::errc::io_error,
                      "cannot create correction sampling generator");
              }
              return decodeCorrectionAction(*scorer, *sampling, run);
            }
            const auto ordinal = run.decisions().size();
            if (ordinal < recorded->decisions.size())
              return recorded->decisions[ordinal];
            exhaustedRecording = true;
            return llvm::createStringError(
                std::errc::invalid_argument,
                "recorded decisions ended before correction did");
          })) {
    if (exhaustedRecording)
      result.disposition = Disposition::CorrectionTraceMismatch;
    return fail(std::move(error));
  }
  if (correction.interrupted()) {
    result.disposition = Disposition::Interrupted;
    return finish();
  }
  if (recorded &&
      (recorded->decisions.size() != correction.decisions().size() ||
       recorded->ending != correction.statistics().ending))
    return mismatch("recorded correction decisions or ending did not match");
  if (recorded &&
      (result.accounting.correctionSteps != recorded->decisions.size() ||
       result.accounting.plannedCorrectionSteps != recorded->decisions.size()))
    return fail(
        llvm::createStringError(
            std::errc::io_error,
            "replayed correction work differs from completed decisions"),
        Owner::AccountingOverflow);
  if (correction.hasCompleteIncumbent() && control.stopRequested()) {
    result.disposition = Disposition::Interrupted;
    return finish();
  }
  auto handoff = correction.handoff();
  if (!handoff)
    return fail(handoff.takeError());
  if (!*handoff)
    return unplaced(true);

  result.accounting.preparedSeeds = 1;
  result.correction.emplace();
  result.correction->handoff = (**handoff).kind;
  result.correction->handoffObjective = std::move((**handoff).objective);
  result.candidate = std::move((**handoff).candidate);
  SpatialRestartTailScratch tail;
  const auto completed =
      tail.run(*result.candidate, attempt, SpatialSlotHandoff::Ordinary,
               result.accounting, control);

  result.workerScratchRetainedBytes = correction.retainedExecutorBytes();
  const auto tailBytes = tail.retainedStorageBytes();
  result.workerScratchRetainedBytes += std::min<std::uint64_t>(
      tailBytes, std::numeric_limits<std::uint64_t>::max() -
                     result.workerScratchRetainedBytes);
  result.semanticLimitReached = completed.semanticLimitReached;
  result.terminationCause = completed.terminationCause;
  result.internalReason = completed.owner;
  result.interruptionStage = completed.interruptionStage;
  result.diagnostic = completed.diagnostic;
  switch (completed.kind) {
  case SpatialRestartTailResult::Kind::Candidate:
    result.disposition = Disposition::Candidate;
    break;
  case SpatialRestartTailResult::Kind::Incomplete:
    result.disposition = Disposition::Incomplete;
    break;
  case SpatialRestartTailResult::Kind::Interrupted:
    result.disposition = Disposition::Interrupted;
    break;
  case SpatialRestartTailResult::Kind::Internal:
    result.disposition = Disposition::Internal;
    result.candidate.reset();
    break;
  }
  return finish();
}

void emitSpatialCorrectionRestart(std::uint32_t attempt,
                                  const SpatialRestartResult &result,
                                  llvm::StringRef slotResult,
                                  llvm::StringRef slotOwner) {
  if (!result.correction)
    return;
  const auto &summary = *result.correction;
  mapping_debug::emit(
      mapping_debug::Level::Summary, mapping_debug::Stage::SpatialPnr,
      mapping_debug::Event::Statistics, [&](llvm::json::Object &fields) {
        const auto &run = summary.run;
        fields["statistics_kind"] = "spatial_correction";
        fields["restart_ordinal"] = attempt;
        fields["correction_result"] =
            run.ending ? spelling(*run.ending) : slotResult;
        fields["slot_result"] = slotResult;
        fields["slot_owner"] = slotOwner;
        fields["committed_steps"] = run.committed;
        fields["refused_steps"] = run.refused;
        fields["moves"] = run.moves;
        fields["exchanges"] = run.exchanges;
        fields["displacements"] = run.displacements;
        fields["unplaced_realizations"] = run.unplaced;
        fields["start_objective"] = objectiveCodes(*run.startObjective);
        fields["handoff"] = summary.handoff
                                ? llvm::json::Value(spelling(*summary.handoff))
                                : llvm::json::Value(nullptr);
        fields["handoff_objective"] =
            summary.handoffObjective ? objectiveCodes(*summary.handoffObjective)
                                     : llvm::json::Value(nullptr);
        fields["semantic_limit_reached"] = result.semanticLimitReached;
        fields["planned_correction_steps"] =
            result.accounting.plannedCorrectionSteps;
        fields["correction_steps"] = result.accounting.correctionSteps;
      });
}

} // namespace loom::pnr::detail
