#include "PnR/SpatialCorrection.h"

#include "SpatialBindingRelationModel.h"
#include "SpatialCorrectionInternal.h"

#include "llvm/ADT/STLExtras.h"

namespace loom::pnr {

std::vector<SpatialCorrectionAnchor>
detail::spatialCorrectionAnchors(const FrozenSpatialPnrProblem &problem) {
  const auto &model = problem.bindingRelations();
  std::vector<SpatialCorrectionAnchor> anchors;
  for (PnrIndex realization = 0; realization < model.computeDecisionCount();
       ++realization)
    if (model.computeChoices(realization).size() > 1)
      anchors.push_back({SpatialRealizationKind::Compute, realization});
  for (PnrIndex realization = 0; realization < model.memoryDecisionCount();
       ++realization)
    if (model.memoryChoices(realization).size() > 1)
      anchors.push_back({SpatialRealizationKind::Memory, realization});
  return anchors;
}

PnrIndex
SpatialCorrectionRun::domainSize(SpatialCorrectionAnchor anchor) const {
  const auto &model = candidate().problem().bindingRelations();
  if (anchor.kind == SpatialRealizationKind::Compute)
    return model.computeChoices(anchor.realization).size();
  return model.memoryChoices(anchor.realization).size();
}

std::optional<PnrIndex>
SpatialCorrectionRun::currentValue(SpatialCorrectionAnchor anchor) const {
  const auto &model = candidate().problem().bindingRelations();
  if (anchor.kind == SpatialRealizationKind::Compute) {
    const auto selected = candidate().computeBinding(anchor.realization);
    if (selected.placement == getInvalidPnrIndex())
      return std::nullopt;
    return model.computeChoiceOrdinal(anchor.realization, selected.placement,
                                      selected.instructionContext);
  }
  const auto selected = candidate().memoryBinding(anchor.realization);
  if (selected.placement == getInvalidPnrIndex())
    return std::nullopt;
  return model.memoryChoiceOrdinal(anchor.realization, selected.placement);
}

bool SpatialCorrectionRun::supports(SpatialCorrectionAction action) const {
  if (action.anchor >= anchors_.size())
    return false;
  const auto anchor = anchors_[action.anchor];
  return action.value < domainSize(anchor) &&
         currentValue(anchor) != action.value;
}

SpatialRealizationBindingAction
SpatialCorrectionRun::binding(SpatialCorrectionAction action) const {
  const auto anchor = anchors_[action.anchor];
  const auto &model = candidate().problem().bindingRelations();
  if (anchor.kind == SpatialRealizationKind::Compute) {
    const auto choice = model.computeChoices(anchor.realization)[action.value];
    return SpatialComputeBindingAction{anchor.realization, choice.placement,
                                       choice.instructionContext};
  }
  return SpatialMemoryBindingAction{
      anchor.realization,
      model.memoryChoices(anchor.realization)[action.value].placement};
}

namespace {

enum class ResidentKind : std::uint8_t {
  Compute,
  SpatialMemory,
  TemporalMemory,
};

using ResidentResource = std::variant<loom::fabric::InstructionContextRef,
                                      loom::fabric::FabricMemoryOccurrenceRef>;

struct ResidentClaim final {
  ResidentKind kind;
  ResidentResource resource;
  std::uint64_t capacity = 0;
  std::uint64_t rows = 0;
  llvm::ArrayRef<FrozenSpatialMemoryActorBinding> ports;
};

ResidentClaim claim(const FrozenSpatialPnrProblem &problem,
                    SpatialCorrectionAnchor owner, PnrIndex value) {
  const auto &index = problem.realizations();
  const auto &model = problem.bindingRelations();
  if (owner.kind == SpatialRealizationKind::Compute) {
    const auto choice = model.computeChoices(owner.realization)[value];
    return {ResidentKind::Compute,
            index.computeInstructionContexts()[choice.instructionContext],
            0,
            0,
            {}};
  }
  const auto choice = model.memoryChoices(owner.realization)[value];
  const auto &placement = index.memoryPlacements()[choice.placement];
  const auto &realization = index.memoryRealizations()[owner.realization];
  if (placement.schedule == ::fabric::Schedule::Temporal)
    return {ResidentKind::TemporalMemory,
            placement.memory,
            *placement.residentContextCount,
            realization.actorCount,
            {}};
  return {ResidentKind::SpatialMemory, placement.memory, 0, 0,
          index.memoryActors().slice(realization.actorOffset,
                                     realization.actorCount)};
}

bool conflicts(const ResidentClaim &wanted, const ResidentClaim &resident) {
  if (wanted.kind == ResidentKind::Compute)
    return true;
  if (wanted.kind == ResidentKind::TemporalMemory)
    return false;
  return llvm::any_of(wanted.ports, [&](const auto &wantedPort) {
    return llvm::any_of(resident.ports, [&](const auto &selectedPort) {
      return wantedPort.operationPort == selectedPort.operationPort;
    });
  });
}

struct Occupant final {
  SpatialCorrectionAnchor owner;
  std::uint64_t rows;
};

struct Room final {
  std::vector<Occupant> occupants;
  std::uint64_t neededRows;

  bool available() const { return occupants.empty() && neededRows == 0; }
};

/// For exclusive claims retain only conflicting occupants. For row claims
/// retain every other owner on the occurrence and compute the shortage.
Room roomFor(const SpatialCorrectionRun &run, const ResidentClaim &wanted,
             SpatialCorrectionAnchor owner,
             std::optional<SpatialCorrectionAnchor> leaving = std::nullopt) {
  const auto &problem = run.candidate().problem();
  const auto &model = problem.bindingRelations();
  const PnrIndex count = owner.kind == SpatialRealizationKind::Compute
                             ? model.computeDecisionCount()
                             : model.memoryDecisionCount();
  Room room{{}, 0};
  std::uint64_t freeRows = wanted.capacity;
  for (PnrIndex ordinal = 0; ordinal < count; ++ordinal) {
    const SpatialCorrectionAnchor other{owner.kind, ordinal};
    if (other == owner || other == leaving)
      continue;
    const auto current = run.currentValue(other);
    if (!current)
      continue;
    const auto selected = claim(problem, other, *current);
    if (wanted.resource != selected.resource)
      continue;
    if (wanted.kind == ResidentKind::TemporalMemory) {
      assert(selected.rows <= freeRows && "resident rows exceed hard capacity");
      freeRows -= selected.rows;
      room.occupants.push_back({other, selected.rows});
    } else if (conflicts(wanted, selected)) {
      room.occupants.push_back({other, 0});
    }
  }
  if (wanted.kind == ResidentKind::TemporalMemory) {
    if (wanted.rows <= freeRows)
      room.occupants.clear();
    else
      room.neededRows = wanted.rows - freeRows;
  }
  return room;
}

std::optional<Occupant> soleBlocker(const Room &room, ResidentKind kind) {
  if (kind != ResidentKind::TemporalMemory)
    return room.occupants.size() == 1 ? std::optional(room.occupants.front())
                                      : std::nullopt;
  std::optional<Occupant> blocker;
  for (const auto &occupant : room.occupants) {
    if (occupant.rows < room.neededRows)
      continue;
    if (blocker)
      return std::nullopt;
    blocker = occupant;
  }
  return blocker;
}

std::optional<PnrIndex> exchangeValue(const SpatialCorrectionRun &run,
                                      SpatialCorrectionAnchor anchor,
                                      SpatialCorrectionAnchor blocker) {
  const auto current = run.currentValue(anchor);
  if (!current)
    return std::nullopt;
  const auto &problem = run.candidate().problem();
  const auto origin = claim(problem, anchor, *current);
  std::optional<PnrIndex> value;
  for (PnrIndex ordinal = 0; ordinal < run.domainSize(blocker); ++ordinal) {
    if (claim(problem, blocker, ordinal).resource != origin.resource)
      continue;
    if (value)
      return std::nullopt;
    value = ordinal;
  }
  if (value && roomFor(run, claim(problem, blocker, *value), blocker, anchor)
                   .available())
    return value;
  return std::nullopt;
}

} // namespace

detail::SpatialCorrectionMutation
detail::resolveSpatialCorrectionMutation(const SpatialCorrectionRun &run,
                                         SpatialCorrectionAction action) {
  using Resolution = SpatialCorrectionResolution;
  const auto anchor = run.anchors()[action.anchor];
  const auto wanted = claim(run.candidate().problem(), anchor, action.value);
  const auto room = roomFor(run, wanted, anchor);
  SpatialCorrectionMutation mutation{Resolution::Move, {run.binding(action)}};
  if (room.available())
    return mutation;

  const auto blocker = soleBlocker(room, wanted.kind);
  const auto reciprocal =
      blocker ? exchangeValue(run, anchor, blocker->owner) : std::nullopt;
  if (reciprocal) {
    const auto slot = llvm::find(run.anchors(), blocker->owner);
    assert(slot != run.anchors().end() && "an exchange blocker is an anchor");
    mutation.resolution = Resolution::Exchange;
    mutation.actions.emplace_back(run.binding(
        {static_cast<PnrIndex>(slot - run.anchors().begin()), *reciprocal}));
  } else {
    mutation.resolution = Resolution::Displace;
    auto neededRows = room.neededRows;
    for (const auto &occupant : llvm::reverse(room.occupants)) {
      if (run.domainSize(occupant.owner) <= 1) {
        if (wanted.kind != ResidentKind::TemporalMemory)
          return {Resolution::Refusal, {}};
        continue;
      }
      mutation.actions.emplace_back(
          SpatialRealizationBindingAction(SpatialUnbindRealizationAction{
              occupant.owner.kind, occupant.owner.realization}));
      if (wanted.kind == ResidentKind::TemporalMemory) {
        neededRows -= std::min(neededRows, occupant.rows);
        if (neededRows == 0)
          break;
      }
    }
    if (neededRows != 0)
      return {Resolution::Refusal, {}};
  }
  llvm::sort(mutation.actions, [](const auto &left, const auto &right) {
    return spatialActionKey(left) < spatialActionKey(right);
  });
  return mutation;
}

} // namespace loom::pnr
