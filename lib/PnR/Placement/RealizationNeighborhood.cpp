#include "RealizationNeighborhood.h"

#include "../SpatialActionProposalInternal.h"
#include "../SpatialBindingRelationModel.h"
#include "../SpatialProgressIndex.h"
#include "PlacementDistance.h"

#include "PnR/SpatialActionExecutor.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <numeric>
#include <tuple>

using namespace loom;
using namespace loom::pnr;
using namespace loom::pnr::detail;

llvm::Expected<std::optional<SpatialActionProposalClass>>
loom::pnr::detail::selectSpatialActionClass(
    const ResolvedPnrActionProposalPolicy &policy,
    SpatialActionProposalDomain domain, bool hasRealizations,
    DeterministicPnrRandomStream &stream) {
  std::array<std::uint64_t, 3> weights{
      hasRealizations ? policy.realizationBindingWeight : 0,
      domain.transportAnchors.empty() ? 0 : policy.transportRoutingWeight,
      domain.resourceAnchors.empty() ? 0 : policy.resourceAllocationWeight};
  const std::uint64_t divisor =
      std::gcd(std::gcd(weights[0], weights[1]), weights[2]);
  if (divisor == 0)
    return std::nullopt;
  for (auto &weight : weights)
    weight /= divisor;
  auto selected = stream.nextBounded(weights[0] + weights[1] + weights[2]);
  if (!selected)
    return selected.takeError();
  for (auto [index, weight] : llvm::enumerate(weights)) {
    if (*selected < weight)
      return static_cast<SpatialActionProposalClass>(index);
    *selected -= weight;
  }
  llvm_unreachable("weighted Action class escaped the live domain");
}

llvm::Expected<std::optional<std::size_t>>
loom::pnr::detail::selectSpatialActionChoice(
    llvm::ArrayRef<SpatialActionChoiceRange> anchors,
    DeterministicPnrRandomStream &stream) {
  if (anchors.empty())
    return std::nullopt;
  auto anchor = stream.nextBounded(anchors.size());
  if (!anchor)
    return anchor.takeError();
  const auto &range = anchors[*anchor];
  auto choice = stream.nextBounded(range.choiceCount);
  if (!choice)
    return choice.takeError();
  return static_cast<std::size_t>(range.choiceOffset + *choice);
}

namespace {

template <typename Action>
llvm::Expected<std::optional<SpatialAnnealingProposal>>
selectSingle(llvm::ArrayRef<SpatialActionChoiceRange> anchors,
             llvm::ArrayRef<Action> choices,
             DeterministicPnrRandomStream &stream) {
  auto index = selectSpatialActionChoice(anchors, stream);
  if (!index)
    return index.takeError();
  if (!*index)
    return std::nullopt;
  return SpatialAnnealingProposal{{SpatialMappingAction(choices[**index])}};
}

bool isEligible(PnrIndex decision, llvm::ArrayRef<PnrIndex> offsets,
                llvm::ArrayRef<PnrIndex> currentChoices) {
  return currentChoices[decision] != getInvalidPnrIndex() &&
         offsets[decision + 1] - offsets[decision] > 1;
}

struct ComputeDonor final {
  loom::fabric::FabricFuOccurrenceRef fu;
  loom::fabric::FabricOrdinal context;

  friend bool operator==(const ComputeDonor &left, const ComputeDonor &right) {
    return left.fu == right.fu && left.context == right.context;
  }
};

using Donor =
    std::variant<ComputeDonor, loom::fabric::FabricMemoryOccurrenceRef>;

struct ExchangeParticipant final {
  PnrIndex decision;
  PnrIndex previousChoice;
  std::optional<PnrIndex> closingChoice;
};

Donor donorOf(const FrozenSpatialPnrProblem &problem, PnrIndex decision,
              PnrIndex localChoice) {
  const auto &bindings = problem.bindingRelations();
  const auto &realizations = problem.realizations();
  if (decision < bindings.computeDecisionCount()) {
    const auto choice = bindings.computeChoices(decision)[localChoice];
    return ComputeDonor{
        realizations.computePlacements()[choice.placement].fu,
        realizations.computeInstructionContexts()[choice.instructionContext]
            .ordinal};
  }
  const auto choice = bindings.memoryChoices(
      decision - bindings.computeDecisionCount())[localChoice];
  return realizations.memoryPlacements()[choice.placement].memory;
}

PnrIndex placementVertex(const SpatialBindingRelationModel &bindings,
                         SpatialPlacementDistance &distance, PnrIndex decision,
                         PnrIndex localChoice) {
  if (decision < bindings.computeDecisionCount())
    return distance.computeVertex(
        bindings.computeChoices(decision)[localChoice].placement);
  return distance.memoryVertex(
      bindings
          .memoryChoices(decision -
                         bindings.computeDecisionCount())[localChoice]
          .placement);
}

SpatialMappingAction
realizationAction(const SpatialBindingRelationModel &bindings,
                  PnrIndex decision, PnrIndex localChoice) {
  const PnrIndex computeCount = bindings.computeDecisionCount();
  if (decision < computeCount) {
    const auto choice = bindings.computeChoices(decision)[localChoice];
    return SpatialRealizationBindingAction(SpatialComputeBindingAction{
        decision, choice.placement, choice.instructionContext});
  }
  const PnrIndex memory = decision - computeCount;
  return SpatialRealizationBindingAction(SpatialMemoryBindingAction{
      memory, bindings.memoryChoices(memory)[localChoice].placement});
}

llvm::Expected<std::optional<SpatialAnnealingProposal>>
sampleExchange(const FrozenSpatialPnrProblem &problem,
               llvm::ArrayRef<PnrIndex> current,
               llvm::ArrayRef<PnrIndex> eligible, unsigned arity,
               SpatialPlacementDistance *distance,
               std::optional<std::uint32_t> maximumDistance,
               DeterministicPnrRandomStream &stream) {
  const auto &bindings = problem.bindingRelations();
  const auto offsets = bindings.relations().decisionChoiceOffsets();
  const auto translate = [&](PnrIndex recipient,
                             const Donor &donor) -> std::optional<PnrIndex> {
    if ((recipient < bindings.computeDecisionCount()) !=
        std::holds_alternative<ComputeDonor>(donor))
      return std::nullopt;
    const PnrIndex count = offsets[recipient + 1] - offsets[recipient];
    for (PnrIndex local = 0; local < count; ++local) {
      if (!(donorOf(problem, recipient, local) == donor))
        continue;
      if (maximumDistance &&
          !distance->within(
              placementVertex(bindings, *distance, recipient,
                              current[recipient]),
              placementVertex(bindings, *distance, recipient, local),
              *maximumDistance))
        return std::nullopt;
      return local;
    }
    return std::nullopt;
  };

  auto rank = stream.nextBounded(eligible.size());
  if (!rank)
    return rank.takeError();
  const PnrIndex first = eligible[*rank];
  const Donor firstDonor = donorOf(problem, first, current[first]);
  llvm::SmallVector<Donor, 3> donors{firstDonor};
  PnrIndex previous = first;
  llvm::SmallVector<std::pair<PnrIndex, PnrIndex>, 3> replacements;
  std::vector<ExchangeParticipant> next;
  next.reserve(eligible.size());
  for (unsigned position = 1; position < arity; ++position) {
    next.clear();
    const bool closing = position + 1 == arity;
    for (PnrIndex decision : eligible) {
      const Donor donor = donorOf(problem, decision, current[decision]);
      if (llvm::is_contained(donors, donor))
        continue;
      const auto previousChoice = translate(previous, donor);
      if (!previousChoice)
        continue;
      const auto closingChoice =
          closing ? translate(decision, firstDonor) : std::nullopt;
      if (closing && !closingChoice)
        continue;
      next.push_back({decision, *previousChoice, closingChoice});
    }
    if (next.empty())
      return std::nullopt;
    rank = stream.nextBounded(next.size());
    if (!rank)
      return rank.takeError();
    const auto &selected = next[*rank];
    replacements.emplace_back(previous, selected.previousChoice);
    previous = selected.decision;
    donors.push_back(donorOf(problem, previous, current[previous]));
    if (selected.closingChoice)
      replacements.emplace_back(previous, *selected.closingChoice);
  }

  llvm::sort(replacements);
  SpatialAnnealingProposal proposal;
  for (auto [decision, choice] : replacements)
    proposal.actions.push_back(realizationAction(bindings, decision, choice));
  return proposal;
}

llvm::Expected<std::optional<SpatialAnnealingProposal>>
sampleUnbinding(const FrozenSpatialPnrProblem &problem,
                llvm::ArrayRef<PnrIndex> current,
                std::vector<PnrIndex> eligible, std::uint32_t cap,
                DeterministicPnrRandomStream &stream,
                ExecutionControlView executionControl) {
  auto count = stream.nextBounded(std::min<std::size_t>(cap, eligible.size()));
  if (!count)
    return count.takeError();
  std::vector<PnrIndex> released;
  released.reserve(*count + 1);
  for (std::uint64_t index = 0; index <= *count; ++index) {
    auto rank = stream.nextBounded(eligible.size());
    if (!rank)
      return rank.takeError();
    const auto selected = eligible.begin() + *rank;
    released.push_back(*selected);
    eligible.erase(selected);
  }
  llvm::sort(released);

  const auto &bindings = problem.bindingRelations();
  const auto &policy = problem.config().policy().search.initializer;
  auto solved = InitializerRelationSolver::solveReleasedWithCurrentLast(
      bindings.relations(), policy.assignmentAttemptLimitPerSeed, current,
      released,
      [&](PnrIndex relation) {
        return bindings.relationAppliesToRealization(relation);
      },
      executionControl);
  if (!solved) {
    auto error = llvm::handleErrors(
        solved.takeError(), [](const InitializerRelationSolveFailure &) {},
        [](const InitializerRelationInterrupted &) -> llvm::Error {
          return llvm::make_error<SpatialActionTransitionFailure>(
              SpatialActionTransitionFailureKind::Interrupted,
              "Spatial unbinding assignment interrupted");
        });
    if (error)
      return error;
    return std::nullopt;
  }

  if (llvm::all_of(released, [&](PnrIndex decision) {
        return solved->choices[decision] == current[decision];
      }))
    return std::nullopt;
  SpatialAnnealingProposal proposal;
  proposal.releasedBindings = true;
  for (PnrIndex decision : released)
    proposal.actions.push_back(
        realizationAction(bindings, decision, solved->choices[decision]));
  return proposal;
}

} // namespace

SpatialBindingBatchKey loom::pnr::detail::spatialBindingBatchKey(
    llvm::ArrayRef<SpatialMappingAction> actions) {
  SpatialBindingBatchKey key;
  assert(actions.size() <= key.actions.size());
  key.size = actions.size();
  for (auto [index, action] : llvm::enumerate(actions))
    key.actions[index] = spatialActionKey(action).fields;
  return key;
}

bool loom::pnr::detail::selectsCompositeRealizationNeighborhood(
    const SpatialAnnealingAlgorithm *algorithm) {
  return algorithm &&
         !std::holds_alternative<SpatialMovementAnnealing>(*algorithm);
}

std::uint64_t loom::pnr::detail::spatialEligibleRealizationCount(
    const FrozenSpatialPnrProblem &problem,
    llvm::ArrayRef<PnrIndex> currentChoices) {
  const auto &bindings = problem.bindingRelations();
  const auto offsets = bindings.relations().decisionChoiceOffsets();
  std::uint64_t count = 0;
  for (PnrIndex decision = 0; decision < bindings.realizationDecisionCount();
       ++decision)
    count += isEligible(decision, offsets, currentChoices);
  return count;
}

std::uint32_t loom::pnr::detail::spatialUnbindingCap(
    std::uint32_t maximum, std::optional<std::uint64_t> currentTemperature,
    std::uint64_t initialTemperature, std::uint64_t minimumTemperature) {
  if (!currentTemperature)
    return maximum;
  if (initialTemperature == minimumTemperature)
    return 1;
  assert(minimumTemperature <= *currentTemperature &&
         *currentTemperature <= initialTemperature);
  // A u32 by u64 product fits in the 128-bit intermediate.
  const auto scaled = static_cast<unsigned __int128>(maximum - 1) *
                      (*currentTemperature - minimumTemperature);
  return 1 + static_cast<std::uint32_t>(
                 scaled / (initialTemperature - minimumTemperature));
}

llvm::Expected<std::optional<SpatialAnnealingProposal>>
loom::pnr::detail::proposeSpatialNeighborhood(
    const FrozenSpatialPnrProblem &problem,
    const SpatialActionDomainScratch &domain,
    const ResolvedPnrActionProposalPolicy &policy,
    const SpatialAnnealingAlgorithm *algorithm,
    DeterministicPnrRandomStream &stream, ExecutionControlView executionControl,
    SpatialPlacementDistance *distance,
    std::optional<std::uint64_t> currentTemperature,
    std::uint64_t initialTemperature, std::uint64_t minimumTemperature) {
  if (!selectsCompositeRealizationNeighborhood(algorithm)) {
    auto action = domain.propose(policy, stream);
    if (!action)
      return action.takeError();
    if (!*action)
      return std::nullopt;
    return SpatialAnnealingProposal{{std::move(**action)}};
  }

  const auto current = domain.currentRelationChoices();
  const auto &bindings = problem.bindingRelations();
  const auto offsets = bindings.relations().decisionChoiceOffsets();
  std::vector<PnrIndex> eligible;
  if (policy.realizationBindingWeight) {
    eligible.reserve(bindings.realizationDecisionCount());
    for (PnrIndex decision = 0; decision < bindings.realizationDecisionCount();
         ++decision)
      if (isEligible(decision, offsets, current))
        eligible.push_back(decision);
  }
  const auto view = domain.view();
  auto selected =
      selectSpatialActionClass(policy, view, !eligible.empty(), stream);
  if (!selected)
    return selected.takeError();
  if (!*selected)
    return std::nullopt;
  switch (**selected) {
  case SpatialActionProposalClass::Transport:
    return selectSingle(view.transportAnchors, view.transportChoices, stream);
  case SpatialActionProposalClass::Resource:
    return selectSingle(view.resourceAnchors, view.resourceChoices, stream);
  case SpatialActionProposalClass::Realization:
    break;
  }
  if (const auto *swap = std::get_if<SpatialSwapAnnealing>(algorithm)) {
    auto arity = stream.nextBounded(swap->allowThreeSwap ? 3 : 2);
    if (!arity)
      return arity.takeError();
    if (*arity == 0)
      return selectSingle(view.realizationAnchors, view.realizationChoices,
                          stream);
    if (swap->maximumDistance && !distance)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "Spatial finite exchange has no distance projection");
    return sampleExchange(problem, current, eligible, *arity + 1, distance,
                          swap->maximumDistance, stream);
  }

  const auto &unbinding = std::get<SpatialUnbindingAnnealing>(*algorithm);
  const auto cap =
      spatialUnbindingCap(unbinding.maxUnbindings, currentTemperature,
                          initialTemperature, minimumTemperature);
  return sampleUnbinding(problem, current, std::move(eligible), cap, stream,
                         executionControl);
}

llvm::Expected<std::size_t> loom::pnr::detail::spatialBindingBatchScratchBytes(
    const FrozenSpatialPnrProblem &problem) {
  const auto &search = problem.config().policy().search;
  const auto *options = search.spatialAnnealingOptions();
  if (!selectsCompositeRealizationNeighborhood(options ? &options->algorithm
                                                       : nullptr))
    return 0;
  const auto &annealing = search.annealingSearch();
  if (!annealing.actionProposal.realizationBindingWeight)
    return 0;
  const auto &bindings = problem.bindingRelations();
  const auto &model = bindings.relations();
  const auto offsets = model.decisionChoiceOffsets();
  std::uint64_t participants = 0;
  std::uint64_t longestIncidence = 0;
  for (PnrIndex decision = 0; decision < bindings.realizationDecisionCount();
       ++decision) {
    if (offsets[decision + 1] - offsets[decision] <= 1)
      continue;
    ++participants;
    longestIncidence = std::max<std::uint64_t>(
        longestIncidence, bindings.decisionRelations(decision).size());
  }
  const auto overflow = [] {
    return llvm::createStringError(
        std::errc::value_too_large,
        "Spatial binding batch scratch overflows size_t");
  };
  const auto *unbinding =
      std::get_if<SpatialUnbindingAnnealing>(&options->algorithm);
  const std::uint64_t batchArity =
      unbinding
          ? unbinding->maxUnbindings
          : (std::get<SpatialSwapAnnealing>(options->algorithm).allowThreeSwap
                 ? 3
                 : 2);
  const std::uint64_t limit = std::min(participants, batchArity);
  const auto eligibleBytes = llvm::checkedMulUnsigned<std::uint64_t>(
      bindings.realizationDecisionCount(), sizeof(PnrIndex));
  if (!eligibleBytes ||
      *eligibleBytes > std::numeric_limits<std::size_t>::max())
    return overflow();
  if (limit == 0)
    return static_cast<std::size_t>(*eligibleBytes);

  std::uint64_t relationCheck = 0;
  for (const auto &relation : model.relations()) {
    const auto capacities = llvm::checkedMulUnsigned<std::uint64_t>(
        relation.valueCapacityCount, sizeof(std::uint64_t));
    const auto members = llvm::checkedMulUnsigned<std::uint64_t>(
        relation.memberCount, sizeof(PnrIndex));
    if (!capacities || !members)
      return overflow();
    relationCheck = std::max({relationCheck, *capacities, *members});
  }
  const auto incidence = llvm::checkedMulUnsigned(limit, longestIncidence);
  const auto affectedRelations =
      incidence ? llvm::checkedMulUnsigned(
                      std::min<std::uint64_t>(*incidence,
                                              model.decisionRelations().size()),
                      3 * std::uint64_t(sizeof(PnrIndex)))
                : std::nullopt;
  const auto choices = llvm::checkedMulUnsigned<std::uint64_t>(
      model.decisionCount(), sizeof(PnrIndex));
  // Composite Actions check their frozen binding overlay before probing.
  // The overlay and incidence list remain live until the probe returns.
  auto overlay = choices && affectedRelations
                     ? llvm::checkedAddUnsigned(*choices, *affectedRelations)
                     : std::nullopt;
  if (overlay)
    overlay = llvm::checkedAddUnsigned(*overlay, relationCheck);
  if (!overlay)
    return overflow();
  if (!unbinding && limit < 2)
    overlay = 0;

  if (unbinding) {
    auto solve = InitializerRelationSolver::releasedChoiceScratchBound(
        model, 0, bindings.realizationDecisionCount(), limit,
        search.initializer.assignmentAttemptLimitPerSeed,
        [&](PnrIndex relation) {
          return bindings.relationAppliesToRealization(relation);
        });
    // The eligible list, release list and outgoing actions can overlap
    // with the reduced solve or its projected result.
    const auto actions = llvm::checkedMulUnsigned<std::uint64_t>(
        limit, sizeof(PnrIndex) + 3 * sizeof(SpatialMappingAction));
    auto total = actions ? llvm::checkedAddUnsigned(*eligibleBytes, *actions)
                         : std::nullopt;
    if (total && solve)
      total = llvm::checkedAddUnsigned(*total, std::max(*solve, *overlay));
    if (!total || !solve || *total > std::numeric_limits<std::size_t>::max())
      return overflow();
    return static_cast<std::size_t>(*total);
  }

  // One exchange proposal holds the eligible list and one list of donors.
  const auto donorBytes = llvm::checkedMulUnsigned<std::uint64_t>(
      participants, sizeof(ExchangeParticipant));
  const auto sampling =
      donorBytes ? llvm::checkedAddUnsigned(*eligibleBytes, *donorBytes)
                 : std::nullopt;
  if (!sampling || *sampling > std::numeric_limits<std::size_t>::max())
    return overflow();
  if (participants < 2)
    return static_cast<std::size_t>(*sampling);

  // A batch key can be retained for each admitted proposal. Bound the
  // movable counts using the frozen net, witness, and allocation inventories.
  const auto &ports = problem.ports();
  const auto &memory = problem.memory();
  std::uint64_t movable = participants;
  const auto addCount = [&](std::size_t count) {
    const auto sum =
        llvm::checkedAddUnsigned(movable, static_cast<std::uint64_t>(count));
    if (sum)
      movable = *sum;
    return sum.has_value();
  };
  if (annealing.actionProposal.transportRoutingWeight) {
    const auto owners = problem.progressIndex().finiteBufferOwners().size();
    // Each finite buffer can contribute a shortfall and a proof-debt witness.
    // A violated no-good contributes one witness, and the elected handshake
    // cut contributes at most one.
    if (!addCount(problem.transfers().logicalNets().size()) ||
        !addCount(owners) || !addCount(owners) ||
        !addCount(problem.constraints().resolvedNoGoods().size()) ||
        !addCount(1))
      return overflow();
  }
  if (annealing.actionProposal.resourceAllocationWeight &&
      (!addCount(ports.portDemands().size()) ||
       !addCount(ports.graphBoundaries().size()) ||
       !addCount(problem.realizations().memoryActors().size()) ||
       !addCount(memory.logicalBindings().size()) ||
       !addCount(memory.rootedUses().size()) ||
       !addCount(memory.exposures().size())))
    return overflow();
  auto perLevel = annealingProposalsPerLevel(annealing.annealing, movable);
  if (!perLevel)
    return perLevel.takeError();
  const auto scheduled = llvm::checkedMulUnsigned(
      *perLevel, annealing.annealing.temperatureLevelLimit);
  if (!scheduled)
    return overflow();
  const auto slots = llvm::checkedAddUnsigned(
      *scheduled, annealing.annealing.calibrationProposalCount);
  if (!slots)
    return overflow();
  constexpr std::uint64_t nodeBytes =
      sizeof(SpatialBindingBatchKey) + 4 * sizeof(void *);
  const auto keys = llvm::checkedMulUnsigned(*slots, nodeBytes);
  const auto bytes =
      keys ? llvm::checkedAddUnsigned(*keys, std::max(*sampling, *overlay))
           : std::nullopt;
  if (!bytes || *bytes > std::numeric_limits<std::size_t>::max())
    return overflow();
  return static_cast<std::size_t>(*bytes);
}
