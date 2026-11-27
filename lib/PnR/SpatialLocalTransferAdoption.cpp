#include "PnR/SpatialLocalTransferAdoption.h"

#include "Common/MappingDebugLog.h"
#include "PnR/MappingObjective.h"
#include "SpatialLocalTransferIndex.h"

#include "llvm/ADT/SmallVector.h"

#include <limits>
#include <system_error>

using namespace loom;
using namespace loom::pnr;

namespace {

enum class SweepStatus : std::uint8_t {
  SkippedViolation,
  NoAdmittedOption,
  Interrupted,
  Completed,
};

llvm::StringRef spelling(SweepStatus status) {
  switch (status) {
  case SweepStatus::SkippedViolation:
    return "skipped_violation";
  case SweepStatus::NoAdmittedOption:
    return "no_admitted_option";
  case SweepStatus::Interrupted:
    return "interrupted";
  case SweepStatus::Completed:
    return "completed";
  }
  llvm_unreachable("unknown local-transfer adoption sweep status");
}

llvm::Error addCount(std::uint64_t &target, std::uint64_t amount,
                     llvm::StringRef subject) {
  if (amount > std::numeric_limits<std::uint64_t>::max() - target)
    return llvm::createStringError(
        std::make_error_code(std::errc::value_too_large),
        "Spatial local-transfer adoption accounting overflow: " + subject);
  target += amount;
  return llvm::Error::success();
}

enum class SpatialActionOutcome : std::uint8_t {
  TransitionFailure,
  Accepted,
  Rejected,
  SemanticNoop,
};

llvm::StringRef spelling(SpatialActionOutcome outcome) {
  switch (outcome) {
  case SpatialActionOutcome::TransitionFailure:
    return "transition_failure";
  case SpatialActionOutcome::Accepted:
    return "accepted";
  case SpatialActionOutcome::Rejected:
    return "rejected";
  case SpatialActionOutcome::SemanticNoop:
    return "semantic_noop";
  }
  llvm_unreachable("unknown Spatial Action outcome");
}

llvm::StringRef differenceSign(dse::ObjectiveDifferenceSign sign) {
  switch (sign) {
  case dse::ObjectiveDifferenceSign::Negative:
    return "negative";
  case dse::ObjectiveDifferenceSign::Zero:
    return "zero";
  case dse::ObjectiveDifferenceSign::Positive:
    return "positive";
  }
  llvm_unreachable("unknown objective difference sign");
}

/// One local-transfer adoption probe: the register-FIFO whole-net Action and,
/// when the option needs it, the single endpoint relocation it is coupled to.
void emitLocalTransferAdoptionEvent(
    loom::mapping_debug::Event event, std::uint64_t seedAttemptOrdinal,
    std::uint64_t probeOrdinal, PnrIndex logicalNet,
    const SpatialLocalTransferAdoption &adoption,
    std::optional<SpatialActionOutcome> outcome = std::nullopt,
    std::optional<dse::ObjectiveSignedDifference> difference = std::nullopt) {
  loom::mapping_debug::emit(
      loom::mapping_debug::Level::Decision,
      loom::mapping_debug::Stage::SpatialPnr, event,
      [&](llvm::json::Object &fields) {
        fields["search_scope"] = "local_transfer_adoption";
        fields["seed_attempt"] = seedAttemptOrdinal;
        fields["proposal_slot"] = probeOrdinal;
        if (outcome)
          fields["outcome"] = spelling(*outcome);
        fields["action_domain"] = "routing";
        fields["action_kind"] = "whole_net";
        fields["logical_net"] = logicalNet;
        fields["disposition"] = static_cast<std::uint8_t>(
            SpatialWholeNetDispositionKind::RegisterFifo);
        fields["register_fifo_transfer"] = adoption.option;
        if (adoption.relocation) {
          fields["relocation_realization"] = adoption.relocation->realization;
          fields["relocation_placement"] = adoption.relocation->placement;
          fields["relocation_instruction_context"] =
              adoption.relocation->instructionContext;
        }
        if (difference &&
            loom::mapping_debug::enabled(loom::mapping_debug::Level::Detail)) {
          fields["energy_difference_sign"] = differenceSign(difference->sign);
          fields["energy_difference_high"] = difference->magnitude.high;
          fields["energy_difference_low"] = difference->magnitude.low;
        }
      });
}

} // namespace

llvm::Error SpatialLocalTransferAdoptionScratch::run(
    SpatialCandidateState &candidate, std::uint64_t seedAttemptOrdinal,
    SpatialLocalTransferAdoptionStatistics &statistics,
    SpatialActionExecutorScratch &actionExecutor,
    ExecutionControlView executionControl,
    SpatialPnrWorkLedgerView workLedger) {
  const FrozenSpatialPnrProblem &problem = candidate.problem();
  const auto &localTransfers = problem.localTransfers();
  const std::size_t logicalNetCount = problem.transfers().logicalNets().size();
  std::uint64_t consideredNets = 0;
  std::uint64_t probes = 0;
  std::uint64_t adopted = 0;
  std::uint64_t relocated = 0;
  const auto emitSweep = [&](SweepStatus status) {
    loom::mapping_debug::emit(
        loom::mapping_debug::Level::Summary,
        loom::mapping_debug::Stage::SpatialPnr,
        loom::mapping_debug::Event::Statistics,
        [&](llvm::json::Object &fields) {
          fields["operation"] = "local_transfer_adoption_sweep";
          fields["seed_attempt"] = seedAttemptOrdinal;
          fields["status"] = spelling(status);
          fields["admitted_option_count"] = localTransfers.options().size();
          fields["candidate_nets"] = consideredNets;
          fields["probes"] = probes;
          fields["adopted"] = adopted;
          fields["relocated"] = relocated;
          std::uint64_t selected = 0;
          for (PnrIndex logicalNet = 0; logicalNet < logicalNetCount;
               ++logicalNet)
            selected += candidate.usesRegisterFifo(logicalNet);
          fields["register_fifo_transfers"] = selected;
        });
  };
  auto feasible = spatialMappingViolationsAreZero(candidate);
  if (!feasible)
    return feasible.takeError();
  if (!*feasible) {
    emitSweep(SweepStatus::SkippedViolation);
    return llvm::Error::success();
  }
  if (localTransfers.options().empty()) {
    emitSweep(SweepStatus::NoAdmittedOption);
    return llvm::Error::success();
  }
  if (llvm::Error error = actionDomain_.prepare(problem))
    return error;
  if (llvm::Error error =
          actionExecutor.prepare(candidate, workLedger, executionControl))
    return error;
  if (llvm::Error error = actionDomain_.rebuild(candidate))
    return error;

  // A relocation may drop the pairing of another net incident to the moved
  // realization, so after a pass that relocated an endpoint a second,
  // relocation-free pass adopts every pairing that became resident; it only
  // adds pairings and therefore terminates.
  bool interrupted = false;
  for (const bool relocationsAdmitted : {true, false}) {
    if (interrupted || (!relocationsAdmitted && relocated == 0))
      break;
    for (PnrIndex logicalNet = 0; logicalNet < logicalNetCount && !interrupted;
         ++logicalNet) {
      if (candidate.usesRegisterFifo(logicalNet) ||
          localTransfers.domains()[logicalNet].optionCount == 0)
        continue;
      if (llvm::Error error = detail::enumerateSpatialLocalTransferAdoptions(
              problem, candidate.computeBindingSelections(),
              candidate.registerFifoTransferSelections(), logicalNet,
              relocationsAdmitted
                  ? actionDomain_.view().realizationChoices
                  : llvm::ArrayRef<SpatialRealizationBindingAction>(),
              adoptionAlternatives_))
        return error;
      if (adoptionAlternatives_.empty())
        continue;
      consideredNets += relocationsAdmitted;
      for (const SpatialLocalTransferAdoption &adoption :
           adoptionAlternatives_) {
        if (executionControl.stopRequested()) {
          interrupted = true;
          break;
        }
        llvm::SmallVector<SpatialMappingAction, 2> actions;
        if (adoption.relocation)
          actions.push_back(
              SpatialRealizationBindingAction{*adoption.relocation});
        actions.push_back(
            SpatialTransportRoutingAction{SpatialWholeNetRoutingAction{
                logicalNet, SpatialWholeNetDispositionKind::RegisterFifo,
                adoption.option}});
        if (llvm::Error error =
                addCount(statistics.plannedProbes, 1,
                         "planned local-transfer adoption probe"))
          return error;
        if (llvm::Error error =
                workLedger.plan(SpatialPnrWorkKind::LocalTransferAdoptionProbe))
          return error;
        emitLocalTransferAdoptionEvent(
            loom::mapping_debug::Event::ActionProposal, seedAttemptOrdinal,
            probes, logicalNet, adoption);
        auto probe = actionExecutor.probeBatch(
            candidate, actions,
            SpatialActionExecutionContext::LocalTransferAdoption);
        if (llvm::Error error =
                addCount(statistics.probes, 1, "local-transfer adoption probe"))
          return error;
        if (llvm::Error error = workLedger.consume(
                SpatialPnrWorkKind::LocalTransferAdoptionProbe))
          return error;
        const std::uint64_t probeOrdinal = probes++;
        if (!probe) {
          bool stopped = false;
          if (auto error = llvm::handleErrors(
                  probe.takeError(),
                  [&](const SpatialActionTransitionFailure &failure) {
                    stopped = failure.kind() ==
                              SpatialActionTransitionFailureKind::Interrupted;
                  }))
            return error;
          if (stopped) {
            interrupted = true;
            break;
          }
          emitLocalTransferAdoptionEvent(
              loom::mapping_debug::Event::ActionOutcome, seedAttemptOrdinal,
              probeOrdinal, logicalNet, adoption,
              SpatialActionOutcome::TransitionFailure);
          continue;
        }
        const dse::ObjectiveSignedDifference difference =
            probe->energyDifference();
        if (probe->isSemanticNoop()) {
          if (llvm::Error error = probe->discard())
            return error;
          emitLocalTransferAdoptionEvent(
              loom::mapping_debug::Event::ActionOutcome, seedAttemptOrdinal,
              probeOrdinal, logicalNet, adoption,
              SpatialActionOutcome::SemanticNoop, difference);
          continue;
        }
        auto valid = spatialMappingViolationsAreZero(candidate);
        if (!valid)
          return valid.takeError();
        auto comparison = problem.objectiveProgram().compareSelectedRank(
            probe->objective(), {}, actionExecutor.currentObjective(), {});
        if (!comparison)
          return comparison.takeError();
        if (!*valid || candidate.selectedHandshakeViolation() != 0 ||
            *comparison > 0) {
          if (llvm::Error error = probe->discard())
            return error;
          emitLocalTransferAdoptionEvent(
              loom::mapping_debug::Event::ActionOutcome, seedAttemptOrdinal,
              probeOrdinal, logicalNet, adoption,
              SpatialActionOutcome::Rejected, difference);
          continue;
        }
        if (llvm::Error error = probe->commit())
          return error;
        ++adopted;
        relocated += adoption.relocation.has_value();
        emitLocalTransferAdoptionEvent(
            loom::mapping_debug::Event::ActionOutcome, seedAttemptOrdinal,
            probeOrdinal, logicalNet, adoption, SpatialActionOutcome::Accepted,
            difference);
        if (llvm::Error error = actionDomain_.rebuild(candidate))
          return error;
        break;
      }
    }
  }
  auto closed = spatialMappingViolationsAreZero(candidate);
  if (!closed)
    return closed.takeError();
  if (!*closed)
    return llvm::createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "local-transfer adoption left a Mapping violation");
  if (llvm::Error error =
          addCount(statistics.adopted, adopted, "adopted local transfer"))
    return error;
  if (llvm::Error error =
          addCount(statistics.relocated, relocated, "relocated local transfer"))
    return error;
  statistics.interrupted |= interrupted;
  emitSweep(interrupted ? SweepStatus::Interrupted : SweepStatus::Completed);
  return llvm::Error::success();
}

std::size_t SpatialLocalTransferAdoptionScratch::retainedStorageBytes() const {
  return actionDomain_.retainedStorageBytes() +
         adoptionAlternatives_.capacity() *
             sizeof(SpatialLocalTransferAdoption);
}
