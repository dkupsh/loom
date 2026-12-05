#include "ResolvedConfigSyntax.h"

#include <tuple>
#include <utility>

using llvm::StringRef;

namespace loom::config_detail {
namespace {

llvm::Expected<loom::ResolvedExactRatio>
parseExactRatio(const ConfigSyntax *node, const llvm::Twine &key) {
  auto fieldsOrErr =
      ClosedMapping::parse(node, key, {"numerator", "denominator"});
  if (!fieldsOrErr)
    return fieldsOrErr.takeError();
  auto numeratorOrErr =
      requireU64(fieldsOrErr->at("numerator"), key + ".numerator");
  if (!numeratorOrErr)
    return numeratorOrErr.takeError();
  auto denominatorOrErr =
      requireU64(fieldsOrErr->at("denominator"), key + ".denominator");
  if (!denominatorOrErr)
    return denominatorOrErr.takeError();
  return loom::ResolvedExactRatio{*numeratorOrErr, *denominatorOrErr};
}

llvm::Expected<loom::ResolvedPathFinderPriceKernel>
parsePathFinderKernel(const ConfigSyntax *node, const llvm::Twine &key) {
  auto valueOrErr = requireScalarString(node, key);
  if (!valueOrErr)
    return valueOrErr.takeError();
  if (*valueOrErr == "multiplicative")
    return loom::ResolvedPathFinderPriceKernel::Multiplicative;
  if (*valueOrErr == "additive")
    return loom::ResolvedPathFinderPriceKernel::Additive;
  return diagnostic("config_unknown_enum", key, *valueOrErr);
}

llvm::Expected<loom::ResolvedRoutingNegotiationPolicy>
parseRoutingNegotiationPolicy(const ConfigSyntax *node,
                              const llvm::Twine &key) {
  auto kindProbeOrErr = ClosedMapping::parse(
      node, key, {"kind"},
      {"price_kernel", "present_pressure_initial", "present_pressure_growth",
       "history_pressure_increment", "direction_kernel", "step_schedule"});
  if (!kindProbeOrErr)
    return kindProbeOrErr.takeError();
  auto kindOrErr =
      requireScalarString(kindProbeOrErr->at("kind"), key + ".kind");
  if (!kindOrErr)
    return kindOrErr.takeError();

  if (*kindOrErr == "pathfinder") {
    auto fieldsOrErr = ClosedMapping::parse(
        node, key,
        {"kind", "price_kernel", "present_pressure_initial",
         "present_pressure_growth", "history_pressure_increment"});
    if (!fieldsOrErr)
      return fieldsOrErr.takeError();
    auto kernel = parsePathFinderKernel(fieldsOrErr->at("price_kernel"),
                                        key + ".price_kernel");
    auto initial = requireU64(fieldsOrErr->at("present_pressure_initial"),
                              key + ".present_pressure_initial");
    auto growth = parseExactRatio(fieldsOrErr->at("present_pressure_growth"),
                                  key + ".present_pressure_growth");
    auto history = requireU64(fieldsOrErr->at("history_pressure_increment"),
                              key + ".history_pressure_increment");
    if (!kernel)
      return kernel.takeError();
    if (!initial)
      return initial.takeError();
    if (!growth)
      return growth.takeError();
    if (!history)
      return history.takeError();
    return loom::ResolvedRoutingNegotiationPolicy{
        loom::ResolvedPathFinderPolicy{*kernel, *initial, *growth, *history}};
  }
  if (*kindOrErr != "dual_subgradient")
    return diagnostic("config_unknown_union", key + ".kind", *kindOrErr);

  auto fieldsOrErr = ClosedMapping::parse(
      node, key, {"kind", "direction_kernel", "step_schedule"});
  if (!fieldsOrErr)
    return fieldsOrErr.takeError();
  auto directionProbeOrErr =
      ClosedMapping::parse(fieldsOrErr->at("direction_kernel"),
                           key + ".direction_kernel", {"kind"}, {"beta"});
  if (!directionProbeOrErr)
    return directionProbeOrErr.takeError();
  auto directionName = requireScalarString(directionProbeOrErr->at("kind"),
                                           key + ".direction_kernel.kind");
  if (!directionName)
    return directionName.takeError();

  loom::ResolvedDualDirectionKernel direction;
  std::optional<loom::ResolvedExactRatio> momentum;
  if (*directionName == "projected_signed") {
    direction = loom::ResolvedDualDirectionKernel::ProjectedSigned;
  } else if (*directionName == "positive_violation_only") {
    direction = loom::ResolvedDualDirectionKernel::PositiveViolationOnly;
  } else if (*directionName == "momentum_deflected") {
    direction = loom::ResolvedDualDirectionKernel::MomentumDeflected;
    if (!directionProbeOrErr->at("beta"))
      return diagnostic("config_missing_required_profile",
                        key + ".direction_kernel", "beta");
    auto momentumOrErr = parseExactRatio(directionProbeOrErr->at("beta"),
                                         key + ".direction_kernel.beta");
    if (!momentumOrErr)
      return momentumOrErr.takeError();
    momentum = *momentumOrErr;
  } else {
    return diagnostic("config_unknown_enum", key + ".direction_kernel.kind",
                      *directionName);
  }
  if (direction != loom::ResolvedDualDirectionKernel::MomentumDeflected &&
      directionProbeOrErr->at("beta"))
    return diagnostic("config_inactive_union_field",
                      key + ".direction_kernel.beta");

  auto scheduleProbeOrErr = ClosedMapping::parse(
      fieldsOrErr->at("step_schedule"), key + ".step_schedule", {"kind"},
      {"step", "initial_step", "minimum_step", "decay", "numerator", "offset"});
  if (!scheduleProbeOrErr)
    return scheduleProbeOrErr.takeError();
  auto scheduleName = requireScalarString(scheduleProbeOrErr->at("kind"),
                                          key + ".step_schedule.kind");
  if (!scheduleName)
    return scheduleName.takeError();
  loom::ResolvedDualStepSchedule schedule{};
  if (*scheduleName == "constant") {
    auto exactFields =
        ClosedMapping::parse(fieldsOrErr->at("step_schedule"),
                             key + ".step_schedule", {"kind", "step"});
    if (!exactFields)
      return exactFields.takeError();
    auto step =
        requireU64(exactFields->at("step"), key + ".step_schedule.step");
    if (!step)
      return step.takeError();
    schedule = {loom::ResolvedDualStepScheduleKind::Constant, *step, 0, 0, 0};
  } else if (*scheduleName == "geometric_decay") {
    auto exactFields = ClosedMapping::parse(
        fieldsOrErr->at("step_schedule"), key + ".step_schedule",
        {"kind", "initial_step", "minimum_step", "decay"});
    if (!exactFields)
      return exactFields.takeError();
    auto initial = requireU64(exactFields->at("initial_step"),
                              key + ".step_schedule.initial_step");
    auto minimum = requireU64(exactFields->at("minimum_step"),
                              key + ".step_schedule.minimum_step");
    auto decay =
        parseExactRatio(exactFields->at("decay"), key + ".step_schedule.decay");
    if (!initial)
      return initial.takeError();
    if (!minimum)
      return minimum.takeError();
    if (!decay)
      return decay.takeError();
    schedule = {loom::ResolvedDualStepScheduleKind::GeometricDecay, *initial,
                *minimum, decay->numerator, decay->denominator};
  } else if (*scheduleName == "harmonic_decay") {
    auto exactFields = ClosedMapping::parse(
        fieldsOrErr->at("step_schedule"), key + ".step_schedule",
        {"kind", "numerator", "offset", "minimum_step"});
    if (!exactFields)
      return exactFields.takeError();
    auto numerator = requireU64(exactFields->at("numerator"),
                                key + ".step_schedule.numerator");
    auto offset =
        requireU64(exactFields->at("offset"), key + ".step_schedule.offset");
    auto minimum = requireU64(exactFields->at("minimum_step"),
                              key + ".step_schedule.minimum_step");
    if (!numerator)
      return numerator.takeError();
    if (!offset)
      return offset.takeError();
    if (!minimum)
      return minimum.takeError();
    schedule = {loom::ResolvedDualStepScheduleKind::HarmonicDecay, *numerator,
                *offset, *minimum, 0};
  } else {
    return diagnostic("config_unknown_union", key + ".step_schedule.kind",
                      *scheduleName);
  }

  return loom::ResolvedRoutingNegotiationPolicy{
      loom::ResolvedDualSubgradientPolicy{direction, momentum, schedule}};
}

llvm::Expected<loom::ResolvedPnrViolationKind>
parseViolationKind(const ConfigSyntax *node, const llvm::Twine &key) {
  auto valueOrErr = requireScalarString(node, key);
  if (!valueOrErr)
    return valueOrErr.takeError();
  using Kind = loom::ResolvedPnrViolationKind;
#define LOOM_MAPPING_VIOLATION(Name, Ordinal, DisplayName, ConfigSpelling)     \
  if (*valueOrErr == ConfigSpelling)                                           \
    return Kind::Name;
#include "Common/MappingObjectiveKinds.def"
  return diagnostic("config_unknown_enum", key, *valueOrErr);
}

llvm::Expected<ResolvedPnrActionProposalPolicy>
parseActionProposal(const ConfigSyntax *actionNode, const llvm::Twine &key) {
  auto actionOrErr = ClosedMapping::parse(actionNode, key,
                                          {"realization_binding_weight",
                                           "transport_routing_weight",
                                           "resource_allocation_weight"});
  if (!actionOrErr)
    return actionOrErr.takeError();
  auto realization = requireU64(actionOrErr->at("realization_binding_weight"),
                                key + ".realization_binding_weight");
  auto transport = requireU64(actionOrErr->at("transport_routing_weight"),
                              key + ".transport_routing_weight");
  auto resource = requireU64(actionOrErr->at("resource_allocation_weight"),
                             key + ".resource_allocation_weight");
  if (!realization)
    return realization.takeError();
  if (!transport)
    return transport.takeError();
  if (!resource)
    return resource.takeError();

  return ResolvedPnrActionProposalPolicy{*realization, *transport, *resource};
}

llvm::Expected<ResolvedPnrAnnealingPolicy>
parseAnnealing(const ConfigSyntax *annealingNode, const llvm::Twine &key) {
  auto annealingOrErr = ClosedMapping::parse(
      annealingNode, key,
      {"calibration_proposal_count", "positive_delta_quantile",
       "target_initial_acceptance", "fallback_temperature",
       "minimum_temperature", "cooling_ratio", "temperature_level_limit",
       "proposals_per_level_base", "proposals_per_movable_decision"});
  if (!annealingOrErr)
    return annealingOrErr.takeError();
  auto calibration =
      requireU64(annealingOrErr->at("calibration_proposal_count"),
                 key + ".calibration_proposal_count");
  auto quantile = parseExactRatio(annealingOrErr->at("positive_delta_quantile"),
                                  key + ".positive_delta_quantile");
  auto acceptance =
      parseExactRatio(annealingOrErr->at("target_initial_acceptance"),
                      key + ".target_initial_acceptance");
  auto fallback = requireU64(annealingOrErr->at("fallback_temperature"),
                             key + ".fallback_temperature");
  auto minimum = requireU64(annealingOrErr->at("minimum_temperature"),
                            key + ".minimum_temperature");
  auto cooling = parseExactRatio(annealingOrErr->at("cooling_ratio"),
                                 key + ".cooling_ratio");
  auto temperatureLevelLimit =
      requireU64(annealingOrErr->at("temperature_level_limit"),
                 key + ".temperature_level_limit");
  auto levelBase = requireU64(annealingOrErr->at("proposals_per_level_base"),
                              key + ".proposals_per_level_base");
  auto perMovable =
      requireU64(annealingOrErr->at("proposals_per_movable_decision"),
                 key + ".proposals_per_movable_decision");
  if (!calibration)
    return calibration.takeError();
  if (!quantile)
    return quantile.takeError();
  if (!acceptance)
    return acceptance.takeError();
  if (!fallback)
    return fallback.takeError();
  if (!minimum)
    return minimum.takeError();
  if (!cooling)
    return cooling.takeError();
  if (!temperatureLevelLimit)
    return temperatureLevelLimit.takeError();
  if (!levelBase)
    return levelBase.takeError();
  if (!perMovable)
    return perMovable.takeError();

  return ResolvedPnrAnnealingPolicy{*calibration,
                                    *quantile,
                                    *acceptance,
                                    *fallback,
                                    *minimum,
                                    *cooling,
                                    *temperatureLevelLimit,
                                    *levelBase,
                                    *perMovable};
}

llvm::Expected<ResolvedPnrAnnealingSearch>
parseAnnealingSearch(const ClosedMapping &mapping, const llvm::Twine &key) {
  auto action = parseActionProposal(mapping.at("action_proposal"),
                                    key + ".action_proposal");
  if (!action)
    return action.takeError();
  auto annealing = parseAnnealing(mapping.at("annealing"), key + ".annealing");
  if (!annealing)
    return annealing.takeError();
  return ResolvedPnrAnnealingSearch{*action, *annealing};
}

llvm::Expected<std::uint32_t> positiveOption(const ConfigSyntax *node,
                                             const llvm::Twine &key) {
  auto value = requireU32(node, key);
  if (!value)
    return value.takeError();
  if (*value == 0)
    return diagnostic("config_range_violation", key, "must be positive");
  return *value;
}

llvm::Expected<SpatialInitialPlacement>
parseInitialPlacement(const ConfigSyntax *node, const llvm::Twine &key) {
  auto record = ClosedMapping::parse(node, key, {"kind"}, {"force_iterations"});
  if (!record)
    return record.takeError();
  auto kind = requireScalarString(record->at("kind"), key + ".kind");
  if (!kind)
    return kind.takeError();
  const auto *iterations = record->at("force_iterations");
  if (*kind == "force_directed") {
    auto count = positiveOption(iterations, key + ".force_iterations");
    if (!count)
      return count.takeError();
    return SpatialForceDirectedPlacement{*count};
  }
  if (iterations)
    return diagnostic("config_inactive_union_field", key + ".force_iterations");
  if (*kind == "greedy")
    return SpatialGreedyPlacement{};
  if (*kind == "random")
    return SpatialRandomPlacement{};
  return diagnostic("config_unknown_union", key + ".kind", *kind);
}

llvm::Expected<SpatialAnnealingAlgorithm>
parseAnnealingAlgorithm(const ConfigSyntax *node, const llvm::Twine &key,
                        bool authoring) {
  auto record = ClosedMapping::parse(
      node, key, {"kind"},
      {"maximum_distance", "allow_3_swap", "max_unbindings"});
  if (!record)
    return record.takeError();
  auto kind = requireScalarString(record->at("kind"), key + ".kind");
  if (!kind)
    return kind.takeError();

  const auto *distance = record->at("maximum_distance");
  const auto *allowThree = record->at("allow_3_swap");
  const auto *unbindings = record->at("max_unbindings");
  if (*kind == "unbinding_based") {
    if (distance || allowThree)
      return diagnostic("config_inactive_union_field", key,
                        distance ? "maximum_distance" : "allow_3_swap");
    auto count = positiveOption(unbindings, key + ".max_unbindings");
    if (!count)
      return count.takeError();
    return SpatialUnbindingAnnealing{*count};
  }
  const bool swap = *kind == "swap_based";
  if (!swap && *kind != "movement_based")
    return diagnostic("config_unknown_union", key + ".kind", *kind);
  if (unbindings || (!swap && allowThree))
    return diagnostic("config_inactive_union_field", key,
                      unbindings ? "max_unbindings" : "allow_3_swap");
  if (!authoring && (!distance || (swap && !allowThree)))
    return diagnostic("config_missing_required_profile", key,
                      !distance ? "maximum_distance" : "allow_3_swap");

  std::optional<std::uint32_t> maximumDistance;
  if (distance && distance->kind != ConfigSyntax::Kind::Null) {
    auto parsed = requireU32(distance, key + ".maximum_distance");
    if (!parsed)
      return parsed.takeError();
    maximumDistance = *parsed;
  }
  if (!swap)
    return SpatialMovementAnnealing{maximumDistance};
  if (allowThree &&
      (allowThree->kind != ConfigSyntax::Kind::Scalar || allowThree->quoted ||
       (allowThree->scalar != "true" && allowThree->scalar != "false")))
    return diagnostic("config_type_mismatch", key + ".allow_3_swap",
                      "expected Boolean");
  return SpatialSwapAnnealing{maximumDistance,
                              allowThree && allowThree->scalar == "true"};
}

llvm::Expected<SpatialAnnealingRouting>
parseAnnealingRouting(const ConfigSyntax *node, const llvm::Twine &key) {
  auto record = ClosedMapping::parse(node, key, {"kind"});
  if (!record)
    return record.takeError();
  auto kind = requireScalarString(record->at("kind"), key + ".kind");
  if (!kind)
    return kind.takeError();
  if (*kind == "pathfinder")
    return SpatialPathFinderRouting{};
  if (*kind == "sequential_capacity_constrained")
    return SpatialSequentialRouting{};
  return diagnostic("config_unknown_union", key + ".kind", *kind);
}

llvm::Expected<std::optional<ResolvedSpatialAnnealingOptions>>
parseAnnealingOptions(const ConfigSyntax *node, const llvm::Twine &key,
                      ConfigInputKind inputKind) {
  const bool authoring = inputKind == ConfigInputKind::Authoring;
  const std::initializer_list<llvm::StringRef> selectors{
      "initial_placement", "algorithm", "routing"};
  auto record = authoring ? ClosedMapping::parse(node, key, {}, selectors)
                          : ClosedMapping::parse(node, key, selectors);
  if (!record)
    return record.takeError();

  ResolvedSpatialAnnealingOptions options;
  if (const auto *placement = record->at("initial_placement")) {
    auto value = parseInitialPlacement(placement, key + ".initial_placement");
    if (!value)
      return value.takeError();
    options.initialPlacement = *value;
  }
  if (const auto *algorithm = record->at("algorithm")) {
    auto value =
        parseAnnealingAlgorithm(algorithm, key + ".algorithm", authoring);
    if (!value)
      return value.takeError();
    options.algorithm = *value;
  }
  if (const auto *routing = record->at("routing")) {
    auto value = parseAnnealingRouting(routing, key + ".routing");
    if (!value)
      return value.takeError();
    options.routing = *value;
  }
  if (options.isBaseline()) {
    if (authoring)
      return std::optional<ResolvedSpatialAnnealingOptions>{};
    return diagnostic("config_noncanonical_profile", key,
                      "baseline Spatial annealing options must be omitted");
  }
  return std::optional{options};
}

llvm::Expected<ResolvedSpatialPnrSlotSearch>
parseSpatialSlotSearch(const ConfigSyntax *node, const llvm::Twine &key,
                       ConfigInputKind inputKind) {
  auto probe = ClosedMapping::parse(
      node, key, {"kind"},
      {"action_proposal", "annealing", "correction", "annealing_options"});
  if (!probe)
    return probe.takeError();
  auto kind = requireScalarString(probe->at("kind"), key + ".kind");
  if (!kind)
    return kind.takeError();
  if (*kind == "annealing") {
    auto fields = ClosedMapping::parse(node, key,
                                       {"kind", "action_proposal", "annealing"},
                                       {"annealing_options"});
    if (!fields)
      return fields.takeError();
    auto annealing = parseAnnealingSearch(*fields, key);
    if (!annealing)
      return annealing.takeError();
    std::optional<ResolvedSpatialAnnealingOptions> options;
    if (const auto *record = fields->at("annealing_options")) {
      auto parsed =
          parseAnnealingOptions(record, key + ".annealing_options", inputKind);
      if (!parsed)
        return parsed.takeError();
      options = *parsed;
    }
    return ResolvedSpatialPnrSlotSearch{
        ResolvedSpatialPnrAnnealingSearch{*annealing, options}};
  }
  if (*kind != "learned_correction")
    return diagnostic("config_unknown_union", key + ".kind", *kind);
  const bool authoring = inputKind == ConfigInputKind::Authoring;
  auto fields = authoring
                    ? ClosedMapping::parse(node, key, {"kind"}, {"correction"})
                    : ClosedMapping::parse(node, key, {"kind", "correction"});
  if (!fields)
    return fields.takeError();
  ResolvedPnrCorrectionPolicy policy{64, 2, 128};
  const auto *correctionNode = fields->at("correction");
  if (!correctionNode)
    return ResolvedSpatialPnrSlotSearch{policy};
  const auto keyPath = (key + ".correction").str();
  const std::initializer_list<llvm::StringRef> members = {
      "step_limit_floor", "steps_per_anchor", "no_progress_step_limit"};
  auto correction =
      authoring ? ClosedMapping::parse(correctionNode, keyPath, {}, members)
                : ClosedMapping::parse(correctionNode, keyPath, members);
  if (!correction)
    return correction.takeError();

  for (const auto &[field, destination, positive] :
       {std::tuple<llvm::StringRef, std::uint64_t *, bool>{
            "step_limit_floor", &policy.stepLimitFloor, true},
        {"steps_per_anchor", &policy.stepsPerAnchor, false},
        {"no_progress_step_limit", &policy.noProgressStepLimit, true}}) {
    const auto *value = correction->at(field);
    if (!value)
      continue;
    const std::string fieldKey = (llvm::Twine(keyPath) + "." + field).str();
    auto parsed = positive ? requirePositiveU64(value, fieldKey)
                           : requireU64(value, fieldKey);
    if (!parsed)
      return parsed.takeError();
    *destination = *parsed;
  }
  return ResolvedSpatialPnrSlotSearch{policy};
}

} // namespace

llvm::Expected<loom::ResolvedPnrPolicyConfig>
parsePnrPolicy(const ConfigSyntax *node, const llvm::Twine &key,
               PnrPolicyDomain domain, ConfigInputKind inputKind) {
  auto fieldsOrErr = ClosedMapping::parse(
      node, key,
      {"search_policy", "determinism_policy", "temporary_violation_policy",
       "selected_total_ordering", "selected_search_energy"});
  if (!fieldsOrErr)
    return fieldsOrErr.takeError();
  const auto *searchNode = fieldsOrErr->at("search_policy");
  auto searchOrErr =
      domain == PnrPolicyDomain::Spatial
          ? ClosedMapping::parse(searchNode, key + ".search_policy",
                                 {"completion_goal", "initializer", "routing",
                                  "slot_search", "exact_repair"})
          : ClosedMapping::parse(searchNode, key + ".search_policy",
                                 {"completion_goal", "initializer", "routing",
                                  "action_proposal", "annealing",
                                  "exact_repair"});
  if (!searchOrErr)
    return searchOrErr.takeError();

  auto completionName =
      requireScalarString(searchOrErr->at("completion_goal"),
                          key + ".search_policy.completion_goal");
  if (!completionName)
    return completionName.takeError();
  const auto completionGoal =
      loom::parseResolvedPnrCompletionGoal(*completionName);
  if (!completionGoal)
    return diagnostic("config_unknown_enum",
                      key + ".search_policy.completion_goal", *completionName);

  auto initializerOrErr = ClosedMapping::parse(
      searchOrErr->at("initializer"), key + ".search_policy.initializer",
      {"seed_attempt_count", "assignment_attempt_limit_per_seed"});
  if (!initializerOrErr)
    return initializerOrErr.takeError();
  auto seeds =
      requireU32(initializerOrErr->at("seed_attempt_count"),
                 key + ".search_policy.initializer.seed_attempt_count");
  auto assignments = requireU64(
      initializerOrErr->at("assignment_attempt_limit_per_seed"),
      key + ".search_policy.initializer.assignment_attempt_limit_per_seed");
  if (!seeds)
    return seeds.takeError();
  if (!assignments)
    return assignments.takeError();

  auto routingOrErr = ClosedMapping::parse(
      searchOrErr->at("routing"), key + ".search_policy.routing",
      {"endpoint_expansion_limit", "negotiation_iteration_limit",
       "no_progress_iteration_limit", "no_progress_trend_window",
       "negotiation_policy"});
  if (!routingOrErr)
    return routingOrErr.takeError();
  auto endpointLimit =
      requireU64(routingOrErr->at("endpoint_expansion_limit"),
                 key + ".search_policy.routing.endpoint_expansion_limit");
  auto negotiationLimit =
      requireU64(routingOrErr->at("negotiation_iteration_limit"),
                 key + ".search_policy.routing.negotiation_iteration_limit");
  auto noProgressLimit =
      requireU64(routingOrErr->at("no_progress_iteration_limit"),
                 key + ".search_policy.routing.no_progress_iteration_limit");
  auto noProgressTrendWindow =
      requireU64(routingOrErr->at("no_progress_trend_window"),
                 key + ".search_policy.routing.no_progress_trend_window");
  auto negotiation = parseRoutingNegotiationPolicy(
      routingOrErr->at("negotiation_policy"),
      key + ".search_policy.routing.negotiation_policy");
  if (!endpointLimit)
    return endpointLimit.takeError();
  if (!negotiationLimit)
    return negotiationLimit.takeError();
  if (!noProgressLimit)
    return noProgressLimit.takeError();
  if (!noProgressTrendWindow)
    return noProgressTrendWindow.takeError();
  if (!negotiation)
    return negotiation.takeError();
  decltype(ResolvedPnrSearchPolicy::searchMode) searchMode;
  if (domain == PnrPolicyDomain::Spatial) {
    auto slot =
        parseSpatialSlotSearch(searchOrErr->at("slot_search"),
                               key + ".search_policy.slot_search", inputKind);
    if (!slot)
      return slot.takeError();
    searchMode = *slot;
  } else {
    auto annealing = parseAnnealingSearch(*searchOrErr, key + ".search_policy");
    if (!annealing)
      return annealing.takeError();
    searchMode = *annealing;
  }

  auto repairProbeOrErr = ClosedMapping::parse(
      searchOrErr->at("exact_repair"), key + ".search_policy.exact_repair",
      {"kind"},
      {"max_region_decisions", "max_solver_calls", "max_route_expansions"});
  if (!repairProbeOrErr)
    return repairProbeOrErr.takeError();
  auto repairName = requireScalarString(
      repairProbeOrErr->at("kind"), key + ".search_policy.exact_repair.kind");
  if (!repairName)
    return repairName.takeError();
  loom::ResolvedPnrExactRepairPolicy repair{};
  if (*repairName == "disabled") {
    auto exactFields =
        ClosedMapping::parse(searchOrErr->at("exact_repair"),
                             key + ".search_policy.exact_repair", {"kind"});
    if (!exactFields)
      return exactFields.takeError();
    repair = {loom::ResolvedPnrExactRepairKind::Disabled, 0, 0, 0};
  } else if (*repairName == "cp_sat") {
    auto exactFields = ClosedMapping::parse(
        searchOrErr->at("exact_repair"), key + ".search_policy.exact_repair",
        {"kind", "max_region_decisions", "max_solver_calls",
         "max_route_expansions"});
    if (!exactFields)
      return exactFields.takeError();
    auto decisions =
        requireU64(exactFields->at("max_region_decisions"),
                   key + ".search_policy.exact_repair.max_region_decisions");
    auto calls =
        requireU64(exactFields->at("max_solver_calls"),
                   key + ".search_policy.exact_repair.max_solver_calls");
    auto expansions =
        requireU64(exactFields->at("max_route_expansions"),
                   key + ".search_policy.exact_repair.max_route_expansions");
    if (!decisions)
      return decisions.takeError();
    if (!calls)
      return calls.takeError();
    if (!expansions)
      return expansions.takeError();
    repair = {loom::ResolvedPnrExactRepairKind::CpSat, *decisions, *calls,
              *expansions};
  } else {
    return diagnostic("config_unknown_union",
                      key + ".search_policy.exact_repair.kind", *repairName);
  }

  auto determinismOrErr = ClosedMapping::parse(
      fieldsOrErr->at("determinism_policy"), key + ".determinism_policy",
      {"master_seed", "prng_protocol", "acceptance_protocol"});
  if (!determinismOrErr)
    return determinismOrErr.takeError();
  auto masterSeed = requireU64(determinismOrErr->at("master_seed"),
                               key + ".determinism_policy.master_seed");
  auto prng = requireScalarString(determinismOrErr->at("prng_protocol"),
                                  key + ".determinism_policy.prng_protocol");
  auto acceptanceProtocol =
      requireScalarString(determinismOrErr->at("acceptance_protocol"),
                          key + ".determinism_policy.acceptance_protocol");
  if (!masterSeed)
    return masterSeed.takeError();
  if (!prng)
    return prng.takeError();
  if (!acceptanceProtocol)
    return acceptanceProtocol.takeError();
  if (*prng != "sha256_seeded_xoshiro256starstar_1_0")
    return diagnostic("config_unknown_protocol",
                      key + ".determinism_policy.prng_protocol", *prng);
  if (*acceptanceProtocol != "exp_negative_q64_table_1_0")
    return diagnostic("config_unknown_protocol",
                      key + ".determinism_policy.acceptance_protocol",
                      *acceptanceProtocol);

  auto violationsOrErr =
      requireSequence(fieldsOrErr->at("temporary_violation_policy"),
                      key + ".temporary_violation_policy");
  if (!violationsOrErr)
    return violationsOrErr.takeError();
  loom::ResolvedPnrTemporaryViolationPolicy violations;
  for (const ConfigSyntax &violationNode : **violationsOrErr) {
    auto violation =
        parseViolationKind(&violationNode, key + ".temporary_violation_policy");
    if (!violation)
      return violation.takeError();
    violations.admitted.push_back(*violation);
  }

  auto selectedOrdering = requireU32(fieldsOrErr->at("selected_total_ordering"),
                                     key + ".selected_total_ordering");
  auto selectedEnergy = requireU32(fieldsOrErr->at("selected_search_energy"),
                                   key + ".selected_search_energy");
  if (!selectedOrdering)
    return selectedOrdering.takeError();
  if (!selectedEnergy)
    return selectedEnergy.takeError();
  return loom::ResolvedPnrPolicyConfig{
      {loom::ResolvedPnrInitializerPolicy{*seeds, *assignments},
       loom::ResolvedPnrRoutingPolicy{*endpointLimit, *negotiationLimit,
                                      *noProgressLimit, *noProgressTrendWindow,
                                      std::move(*negotiation)},
       std::move(searchMode), repair, *completionGoal},
      loom::ResolvedPnrDeterminismPolicy{
          *masterSeed,
          loom::ResolvedPnrPrngProtocol::Sha256SeededXoshiro256StarStar_1_0,
          loom::ResolvedPnrAcceptanceProtocol::ExpNegativeQ64Table_1_0},
      std::move(violations),
      loom::ResolvedPnrObjectiveSelection{*selectedOrdering, *selectedEnergy}};
}

} // namespace loom::config_detail
