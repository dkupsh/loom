#include "PnR/PnrConfig.h"
#include "PnR/MappingObjective.h"
#include "PnR/RoutingNegotiation.h"

#include "Common/ComponentViewDigest.h"
#include "Config/ResolvedConfig.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace {

[[noreturn]] void fail(llvm::StringRef message) {
  llvm::errs() << "PnR config test: " << message << '\n';
  std::exit(1);
}

void require(bool condition, llvm::StringRef message) {
  if (!condition)
    fail(message);
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    fail(llvm::toString(value.takeError()));
  return std::move(*value);
}

template <typename T>
void requireRejected(llvm::Expected<T> value, llvm::StringRef fragment) {
  if (value)
    fail("expected rejection");
  const std::string message = llvm::toString(value.takeError());
  require(llvm::StringRef(message).contains(fragment), message);
}

void projectionAndAdoptionAreDomainTyped() {
  const loom::ResolvedConfig config = loom::defaultResolvedConfig();
  const loom::pnr::ResolvedPnrConfigView spatial =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(config));
  const loom::pnr::ResolvedPnrConfigView system =
      take(loom::pnr::projectResolvedSystemPnrConfigView(config));

  require(spatial.domain() == loom::pnr::PnrConfigDomain::Spatial,
          "Spatial projector returned the wrong domain");
  require(system.domain() == loom::pnr::PnrConfigDomain::System,
          "System projector returned the wrong domain");
  require(spatial.schemaDescriptorBytes() != system.schemaDescriptorBytes(),
          "Spatial and System descriptors are not distinct");
  require(llvm::StringRef(reinterpret_cast<const char *>(
                              spatial.schemaDescriptorBytes().data()),
                          spatial.schemaDescriptorBytes().size()) ==
              "loom.spatial_pnr.config.17.2",
          "Spatial PnR view has the wrong schema descriptor");
  require(llvm::StringRef(reinterpret_cast<const char *>(
                              system.schemaDescriptorBytes().data()),
                          system.schemaDescriptorBytes().size()) ==
              "loom.system_pnr.config.8.7",
          "System PnR view has the wrong schema descriptor");
  require(system.systemBindingPartitions().empty(),
          "base System PnR view invented a partition intent");
  require(spatial.digest() != system.digest(),
          "domain-distinct views have the same digest");

  const auto selectsRecurrence =
      [](const loom::pnr::ResolvedPnrConfigView &view) {
        return llvm::any_of(
            view.selectedObjectiveCatalogs().dimensions,
            [](const loom::ResolvedObjectiveDimension &dimension) {
              const auto *measure =
                  std::get_if<loom::ResolvedMappingMeasureObjectiveSource>(
                      &dimension.source);
              return measure &&
                     measure->ordinal ==
                         static_cast<std::uint32_t>(
                             loom::pnr::MappingMeasureKind::
                                 RecurrenceMinimumInitiationIntervalCycles);
            });
      };
  require(!selectsRecurrence(spatial),
          "Spatial objective selected System-owned recurrence timing");
  require(selectsRecurrence(system),
          "System objective omitted recurrence timing");

  const loom::pnr::ResolvedPnrConfigView adopted =
      take(loom::pnr::adoptResolvedSpatialPnrConfigView(
          spatial.schemaDescriptorBytes(), spatial.canonicalViewBytes(),
          spatial.digest()));
  require(adopted.canonicalViewBytes() == spatial.canonicalViewBytes(),
          "adoption changed canonical bytes");
  require(adopted.digest() == spatial.digest(),
          "adoption changed the component digest");

  loom::ResolvedConfig changed = config;
  ++changed.dse.spatialPnr.search.exactRepair.maxRouteExpansions;
  const auto changedSpatial =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(changed));
  require(changedSpatial.digest() != spatial.digest(),
          "exact-repair route budget did not affect Spatial config identity");
  require(
      take(loom::pnr::projectResolvedSystemPnrConfigView(changed)).digest() ==
          system.digest(),
      "Spatial exact-repair route budget affected System config identity");
  changed.dse.spatialPnr.search.exactRepair.maxRouteExpansions = 0;
  requireRejected(loom::pnr::projectResolvedSpatialPnrConfigView(changed),
                  "CP-SAT exact repair limits must be positive");

  requireRejected(loom::pnr::adoptResolvedSystemPnrConfigView(
                      spatial.schemaDescriptorBytes(),
                      spatial.canonicalViewBytes(), spatial.digest()),
                  "pnr_config_descriptor_mismatch");

  std::array<std::uint8_t, loom::ArtifactIdentity::byteSize> identityBytes{};
  identityBytes.fill(9);
  const auto dataflowIdentity =
      take(loom::ArtifactIdentity::fromBytes(identityBytes));
  const loom::pnr::SystemBindingPartitionIntent intent{
      {dataflowIdentity, dataflow::RootThreadLaunchId(7)}, 4};
  const auto specialized =
      take(loom::pnr::specializeResolvedSystemPnrConfigView(system, {intent}));
  require(specialized.digest() != system.digest() &&
              specialized.systemBindingPartitions().size() == 1 &&
              specialized.systemBindingPartitions().front() == intent,
          "System partition intent did not enter the exact config view");
  const auto adoptedSpecialized =
      take(loom::pnr::adoptResolvedSystemPnrConfigView(
          specialized.schemaDescriptorBytes(), specialized.canonicalViewBytes(),
          specialized.digest()));
  require(adoptedSpecialized.systemBindingPartitions() ==
              specialized.systemBindingPartitions(),
          "System partition intent did not survive canonical adoption");
  requireRejected(
      loom::pnr::specializeResolvedSystemPnrConfigView(spatial, {intent}),
      "requires a System PnR view");
}

std::vector<std::uint8_t>
spatialWirePrefix(const loom::ResolvedPnrSearchPolicy &search) {
  std::vector<std::uint8_t> bytes;
  const auto append = [&](std::uint64_t value, unsigned width) {
    for (unsigned byte = width; byte != 0; --byte)
      bytes.push_back(static_cast<std::uint8_t>(value >> ((byte - 1) * 8)));
  };
  append(search.initializer.seedAttemptCount, 4);
  append(search.initializer.assignmentAttemptLimitPerSeed, 8);
  const auto &routing = search.routing;
  const auto &pathFinder =
      std::get<loom::ResolvedPathFinderPolicy>(routing.negotiation);
  for (const std::uint64_t value :
       {routing.endpointExpansionLimit, routing.negotiationIterationLimit,
        routing.noProgressIterationLimit, routing.noProgressTrendWindow})
    append(value, 8);
  append(0, 4); // PathFinder
  append(static_cast<std::uint32_t>(pathFinder.priceKernel), 4);
  for (const auto value : {pathFinder.presentPressureInitial,
                           pathFinder.presentPressureGrowth.numerator,
                           pathFinder.presentPressureGrowth.denominator,
                           pathFinder.historyPressureIncrement})
    append(value, 8);

  if (const auto *correction = search.correctionPolicy()) {
    append(1, 4);
    append(correction->stepLimitFloor, 8);
    append(correction->stepsPerAnchor, 8);
    append(correction->noProgressStepLimit, 8);
  } else {
    append(0, 4);
    const auto &mode = search.annealingSearch();
    const auto &action = mode.actionProposal;
    const auto &annealing = mode.annealing;
    for (const auto value :
         {action.realizationBindingWeight, action.transportRoutingWeight,
          action.resourceAllocationWeight, annealing.calibrationProposalCount,
          annealing.positiveDeltaQuantile.numerator,
          annealing.positiveDeltaQuantile.denominator,
          annealing.targetInitialAcceptance.numerator,
          annealing.targetInitialAcceptance.denominator,
          annealing.fallbackTemperature, annealing.minimumTemperature,
          annealing.coolingRatio.numerator, annealing.coolingRatio.denominator,
          annealing.temperatureLevelLimit, annealing.proposalsPerLevelBase,
          annealing.proposalsPerMovableDecision})
      append(value, 8);
  }
  append(static_cast<std::uint32_t>(search.exactRepair.kind), 4);
  if (search.exactRepair.kind == loom::ResolvedPnrExactRepairKind::CpSat) {
    append(search.exactRepair.maxRegionDecisions, 8);
    append(search.exactRepair.maxSolverCalls, 8);
  }
  append(static_cast<std::uint32_t>(search.completionGoal), 4);
  return bytes;
}

void spatialSlotSearchIsClosedAndCanonical() {
  using namespace loom;
  using namespace loom::pnr;
  for (llvm::StringRef preset :
       {"report_only", "quick_explore", "balanced_explore",
        "performance_explore", "implementation", "strict_implementation"}) {
    const auto config = take(resolveConfigProfile(preset));
    const auto &search = config.dse.spatialPnr.search;
    const auto &slot =
        std::get<ResolvedSpatialPnrSlotSearch>(search.searchMode);
    require(std::holds_alternative<ResolvedSpatialPnrAnnealingSearch>(slot),
            "builtin profile did not select Spatial annealing");
    const auto view = take(projectResolvedSpatialPnrConfigView(config));
    const auto expected = spatialWirePrefix(search);
    require(view.canonicalViewBytes().take_front(expected.size()) ==
                llvm::ArrayRef(expected),
            "Spatial annealing policy is out of wire order");
  }

  auto config = defaultResolvedConfig();
  const ResolvedPnrCorrectionPolicy correction{
      UINT64_C(0x0102030405060708), UINT64_C(0xf1e2d3c4b5a69788), UINT64_MAX};
  config.dse.spatialPnr.search.searchMode =
      ResolvedSpatialPnrSlotSearch{correction};
  const auto encoded = take(projectResolvedSpatialPnrConfigView(config));
  const auto expected = spatialWirePrefix(config.dse.spatialPnr.search);
  require(encoded.canonicalViewBytes().take_front(expected.size()) ==
              llvm::ArrayRef(expected),
          "Spatial correction policy is out of wire order");
  const auto adopted = take(adoptResolvedSpatialPnrConfigView(
      encoded.schemaDescriptorBytes(), encoded.canonicalViewBytes(),
      encoded.digest()));
  std::vector<std::uint8_t> invalidTag(encoded.canonicalViewBytes().begin(),
                                       encoded.canonicalViewBytes().end());
  constexpr unsigned tagStart = 4 + 8 + 4 * 8 + 2 * 4 + 4 * 8;
  invalidTag[tagStart + 3] = 2;
  const auto invalidDigest = take(
      computeComponentViewDigest(encoded.schemaDescriptorBytes(), invalidTag));
  requireRejected(
      adoptResolvedSpatialPnrConfigView(encoded.schemaDescriptorBytes(),
                                        invalidTag, invalidDigest),
      "unknown Spatial slot-search union tag");
  const auto *read = adopted.policy().search.correctionPolicy();
  require(read && read->stepLimitFloor == correction.stepLimitFloor &&
              read->stepsPerAnchor == correction.stepsPerAnchor &&
              read->noProgressStepLimit == correction.noProgressStepLimit,
          "Spatial correction fields did not survive canonical adoption");

  requireRejected(
      parseResolvedConfig("inherits: quick_explore", "unresolved authoring"),
      "config_unknown_key");

  const auto json = canonicalResolvedConfigJson(config);
  const auto reparsed = take(parseResolvedConfig(json, "learned correction"));
  require(take(projectResolvedSpatialPnrConfigView(reparsed)).digest() ==
                  encoded.digest() &&
              resolvedConfigIdentity(reparsed) ==
                  resolvedConfigIdentity(config),
          "flattened learned correction changed a selected dependency");
  auto changed = config;
  ++std::get<ResolvedPnrCorrectionPolicy>(
        std::get<ResolvedSpatialPnrSlotSearch>(
            changed.dse.spatialPnr.search.searchMode))
        .stepsPerAnchor;
  require(take(projectResolvedSpatialPnrConfigView(changed)).digest() !=
                  encoded.digest() &&
              take(projectResolvedSystemPnrConfigView(changed)).digest() ==
                  take(projectResolvedSystemPnrConfigView(config)).digest(),
          "correction field changed the wrong component closure");

  auto object = take(llvm::json::parse(json));
  auto &dse = *object.getAsObject()->getObject("dse");
  auto &spatialSearch =
      *dse.getObject("spatial_pnr")->getObject("search_policy");
  auto &systemSearch = *dse.getObject("system_pnr")->getObject("search_policy");
  auto &slot = *spatialSearch.getObject("slot_search");
  systemSearch["slot_search"] = llvm::json::Object{{"kind", "annealing"}};
  requireRejected(parseResolvedConfig(llvm::formatv("{0}", object).str(),
                                      "System with a slot search"),
                  "dse.system_pnr.search_policy.slot_search");
  systemSearch.erase("slot_search");
  slot["kind"] = "unregistered";
  requireRejected(parseResolvedConfig(llvm::formatv("{0}", object).str(),
                                      "unknown slot search"),
                  "config_unknown_union");
  slot["kind"] = "learned_correction";
  slot["annealing"] = llvm::json::Object{};
  requireRejected(parseResolvedConfig(llvm::formatv("{0}", object).str(),
                                      "inactive annealing record"),
                  "dse.spatial_pnr.search_policy.slot_search.annealing");
  slot.erase("annealing");
  slot.erase("correction");
  requireRejected(parseResolvedConfig(llvm::formatv("{0}", object).str(),
                                      "missing resolved correction record"),
                  "config_missing_required_profile");
}

void selectedAndUnselectedRecordsHaveExactDependencies() {
  const loom::ResolvedConfig base = loom::defaultResolvedConfig();
  const loom::pnr::ResolvedPnrConfigView baseView =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(base));

  loom::ResolvedConfig selectedChange = base;
  ++selectedChange.dse.spatialPnr.search.routing.endpointExpansionLimit;
  const loom::pnr::ResolvedPnrConfigView selectedView =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(selectedChange));
  require(selectedView.digest() != baseView.digest(),
          "selected policy change did not affect the view digest");

  loom::ResolvedConfig completionChange = base;
  completionChange.dse.spatialPnr.search.completionGoal =
      loom::ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  const loom::pnr::ResolvedPnrConfigView completionView =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(completionChange));
  require(completionView.digest() != baseView.digest() &&
              completionView.policy().search.completionGoal ==
                  loom::ResolvedPnrCompletionGoal::FirstVerifiedCandidate,
          "search completion goal did not enter the projected policy");

  loom::ResolvedConfig unselectedChange = base;
  auto &catalogs = unselectedChange.dse.objectiveCatalogs;
  catalogs.dimensions.push_back(
      {loom::ResolvedEvaluationMetricObjectiveSource{0, 0},
       loom::ResolvedObjectiveDirection::Maximize,
       loom::resolvedObjectiveDecimal(0, 0),
       loom::resolvedObjectiveDecimal(1, 0), 0, UINT64_MAX});
  const std::uint32_t unselectedDimension =
      static_cast<std::uint32_t>(catalogs.dimensions.size() - 1);
  catalogs.weightedLevels.insert(catalogs.weightedLevels.begin() + 7,
                                 {{{unselectedDimension, 1}}});
  for (auto &ordering : catalogs.totalOrderings)
    for (auto &index : ordering.weightedLevels)
      if (index >= 7)
        ++index;
  ++unselectedChange.dse.spatialPnr.objectiveSelection.selectedSearchEnergy;
  ++unselectedChange.dse.systemPnr.objectiveSelection.selectedSearchEnergy;

  const loom::pnr::ResolvedPnrConfigView unselectedView =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(unselectedChange));
  require(unselectedView.digest() == baseView.digest(),
          "unselected catalog record changed the view digest");

  loom::ResolvedConfig stale = base;
  stale.dse.spatialPnr.objectiveSelection.selectedSearchEnergy = 99;
  requireRejected(loom::pnr::projectResolvedSpatialPnrConfigView(stale),
                  "resolved_pnr_policy_invalid");
}

void workBudgetIsDerivedFromTheSelectedPolicy() {
  loom::ResolvedConfig config = loom::defaultResolvedConfig();
  config.dse.spatialPnr.search.initializer.seedAttemptCount = 7;
  config.dse.spatialPnr.search.routing.endpointExpansionLimit = 123;
  config.dse.spatialPnr.search.routing.noProgressIterationLimit = 17;
  config.dse.spatialPnr.search.routing.noProgressTrendWindow = 5;
  config.dse.spatialPnr.search.annealingSearch()
      .annealing.temperatureLevelLimit = 19;
  config.dse.spatialPnr.search.exactRepair.maxSolverCalls = 456;
  const loom::pnr::ResolvedPnrConfigView view =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(config));
  const std::vector<loom::pnr::DeterministicWorkBudgetEntry> budgets =
      loom::pnr::deriveDeterministicWorkBudgetView(view);

  const auto find = [&](loom::pnr::PnrWorkUnit unit) {
    for (const auto &entry : budgets)
      if (entry.unit == unit)
        return entry.limit;
    fail("derived work budget omitted a policy owner");
  };
  require(find(loom::pnr::PnrWorkUnit::CorrectionStep) == 0,
          "annealing acquired a correction step budget");
  require(find(loom::pnr::PnrWorkUnit::SeedAttempt) == 7,
          "seed-attempt budget was not derived");
  require(find(loom::pnr::PnrWorkUnit::EndpointExpansion) == 123,
          "endpoint-expansion budget was not derived");
  require(find(loom::pnr::PnrWorkUnit::ConsecutiveNoProgressIteration) == 17,
          "no-progress budget was not derived");
  require(find(loom::pnr::PnrWorkUnit::NoProgressTrendTransition) == 5,
          "no-progress trend window was not derived");
  require(find(loom::pnr::PnrWorkUnit::TemperatureLevel) == 19,
          "temperature-level budget was not derived");
  require(find(loom::pnr::PnrWorkUnit::ExactRepairSolverCall) == 456,
          "exact-repair budget was not derived");
}

void routingKernelsConsumeTheProjectedOwnerRecord() {
  const loom::pnr::ResolvedPnrConfigView view =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(
          loom::defaultResolvedConfig()));
  const auto *pathFinder = std::get_if<loom::ResolvedPathFinderPolicy>(
      &view.policy().search.routing.negotiation);
  require(pathFinder != nullptr, "default view did not select PathFinder");
  require(take(loom::pnr::pathFinderResourceCost(
              pathFinder->priceKernel, loom::pnr::routeCostScale,
              loom::pnr::routeCostScale, 1, 0)) ==
              2 * loom::pnr::routeCostScale,
          "routing kernel did not consume the projected price kernel");
  require(take(loom::pnr::ceilMulDiv(
              pathFinder->presentPressureInitial,
              pathFinder->presentPressureGrowth.numerator,
              pathFinder->presentPressureGrowth.denominator)) == 2,
          "routing kernel did not consume the projected growth ratio");
}

void mappingObjectiveRegistryIsClosedAndTyped() {
  const auto &registry = loom::pnr::mappingObjectiveRegistryDescriptor();
  require(registry.identity == "loom.mapping.pnr.objective" &&
              registry.schemaMajor == 3 && registry.schemaMinor == 5,
          "Mapping objective registry has the wrong identity");

  const auto violations = loom::pnr::mappingViolationDescriptors();
  require(
      violations.size() == 8 &&
          violations.front().kind ==
              loom::ResolvedPnrViolationKind::UnroutedObligation &&
          violations.back().kind ==
              loom::ResolvedPnrViolationKind::SelectedHandshakeViolation,
      "Mapping violation registry does not own the closed catalog");
  require(
      violations[1].kind == loom::ResolvedPnrViolationKind::CapacityOveruse &&
          violations[2].kind == loom::ResolvedPnrViolationKind::TagUnassigned &&
          violations[3].kind == loom::ResolvedPnrViolationKind::TagConflict,
      "Mapping violation registry changed the canonical catalog order");
  const auto builtin = loom::resolvedBuiltinSpatialPnrPolicy(
      loom::ResolvedProfilePreset::BalancedExplore);
  require(!llvm::is_contained(
              builtin.temporaryViolations.admitted,
              loom::ResolvedPnrViolationKind::RuntimeCounterexampleViolation),
          "runtime counterexamples became temporary search violations");
  require(!llvm::is_contained(
              builtin.temporaryViolations.admitted,
              loom::ResolvedPnrViolationKind::SelectedHandshakeViolation),
          "selected handshake cycles became temporary search violations");

  for (loom::ResolvedPnrViolationKind hardKind :
       {loom::ResolvedPnrViolationKind::RuntimeCounterexampleViolation,
        loom::ResolvedPnrViolationKind::SelectedHandshakeViolation}) {
    loom::ResolvedPnrPolicyConfig policy = builtin;
    policy.temporaryViolations.admitted.push_back(hardKind);
    llvm::Error error = loom::validateResolvedPnrPolicyConfig(
        policy, loom::defaultResolvedConfig().dse.objectiveCatalogs);
    if (!error)
      fail("hard semantic violation was accepted as temporary");
    const std::string message = llvm::toString(std::move(error));
    require(llvm::StringRef(message).contains(
                "hard semantic violations cannot be temporarily admitted"),
            message);
  }

  const auto measures = loom::pnr::mappingMeasureDescriptors();
  require(measures.size() == 11 &&
              measures.front().kind ==
                  loom::pnr::MappingMeasureKind::TotalSelectedTraversalClaim &&
              measures.back().kind ==
                  loom::pnr::MappingMeasureKind::OperandArrivalMismatchCycles,
          "Mapping measure registry does not own the closed catalog");

  const loom::ResolvedConfig config = loom::defaultResolvedConfig();
  const auto &catalogs = config.dse.objectiveCatalogs;
  const std::uint32_t pressureDimension =
      loom::resolvedPnrViolationKindCount +
      static_cast<std::uint32_t>(
          loom::pnr::MappingMeasureKind::SharedOperandIngressPressure);
  const std::uint32_t debtDimension = static_cast<std::uint32_t>(
      loom::ResolvedPnrViolationKind::ProgressProofDebt);
  const std::uint32_t handshakeDimension = static_cast<std::uint32_t>(
      loom::ResolvedPnrViolationKind::SelectedHandshakeViolation);
  const std::uint32_t shortfallDimension =
      loom::resolvedPnrViolationKindCount +
      static_cast<std::uint32_t>(
          loom::pnr::MappingMeasureKind::ProgressCapacityShortfall);
  const std::uint32_t anchorDimension =
      loom::resolvedPnrViolationKindCount +
      static_cast<std::uint32_t>(
          loom::pnr::MappingMeasureKind::ProgressRouteAnchorCount);
  const auto &selectedOrdering =
      catalogs.totalOrderings
          [config.dse.spatialPnr.objectiveSelection.selectedTotalOrdering]
              .weightedLevels;
  const auto &handshakeLevel =
      catalogs.weightedLevels[selectedOrdering.front()];
  const auto &ordinaryClosureLevel =
      catalogs.weightedLevels[selectedOrdering[1]];
  require(
      catalogs.weightedLevels.size() == 13 &&
          catalogs.weightedLevels[4].terms.size() == 1 &&
          catalogs.weightedLevels[4].terms.front().dimension ==
              pressureDimension &&
          catalogs.weightedLevels[4].terms.front().weight == 1 &&
          catalogs.weightedLevels[0].terms.front().dimension == debtDimension &&
          catalogs.weightedLevels[1].terms.front().dimension ==
              handshakeDimension &&
          catalogs.weightedLevels[5].terms.front().dimension ==
              shortfallDimension &&
          catalogs.weightedLevels[6].terms.front().dimension ==
              anchorDimension &&
          catalogs.totalOrderings.size() == 2 &&
          llvm::equal(llvm::ArrayRef<std::uint32_t>(
                          catalogs.totalOrderings[0].weightedLevels)
                          .take_front(4),
                      std::array<std::uint32_t, 4>{1, 10, 0, 5}) &&
          catalogs.totalOrderings[0].weightedLevels.back() == 4 &&
          catalogs.totalOrderings[1].weightedLevels.back() == 4 &&
          handshakeLevel.terms.size() == 1 &&
          handshakeLevel.terms.front().dimension == handshakeDimension &&
          llvm::none_of(ordinaryClosureLevel.terms,
                        [&](const loom::ResolvedWeightedObjectiveTerm &term) {
                          return term.dimension == handshakeDimension;
                        }),
      "selected-handshake priority and Mapping objective levels are not "
      "explicit");

  using loom::pnr::MappingMeasureKind;
  for (std::uint32_t ordering = 0; ordering != 2; ++ordering) {
    auto program = take(loom::dse::ObjectiveProgram::get(catalogs));
    auto early = program.makeVector();
    auto late = program.makeVector();
    std::array<std::uint64_t, loom::resolvedPnrViolationKindCount> violations{};
    std::array<std::uint64_t, loom::pnr::mappingMeasureKindCount> values{};
    values[static_cast<unsigned>(
        MappingMeasureKind::WorstRouteArrivalDelayQuanta)] = 50;
    if (auto error = program.evaluate({violations, values, {}}, early))
      fail(llvm::toString(std::move(error)));
    values.fill(0);
    values[static_cast<unsigned>(
        MappingMeasureKind::OperandArrivalMismatchCycles)] = 1;
    if (auto error = program.evaluate({violations, values, {}}, late))
      fail(llvm::toString(std::move(error)));
    require(take(program.compareTotalOrdering(early, {}, late, {}, ordering)) <
                0,
            "latency outranked operand throughput");
  }
}

void resolvedConfigUsesTheIndependentViolationCatalog() {
  const auto schema = loom::defaultResolvedConfig().artifactSchema();
  require(schema.version == loom::SchemaVersion{12, 3},
          "ResolvedConfig has the wrong schema version");
  const std::string canonical =
      loom::canonicalResolvedConfigJson(loom::defaultResolvedConfig());
  require(!llvm::StringRef(canonical).contains("resource_time_overbooking") &&
              !llvm::StringRef(canonical).contains("buffer_overuse") &&
              !llvm::StringRef(canonical).contains(
                  "hard_service_contract_shortfall"),
          "ResolvedConfig retained a retired Mapping violation spelling");
}

void spatialAnnealingOptionsUseExactSchemas() {
  using namespace loom;
  using namespace loom::pnr;

  auto base = defaultResolvedConfig();
  base.dse.spatialPnr.search.annealingSearch()
      .actionProposal.realizationBindingWeight = 0;
  const auto baseText = canonicalResolvedConfigJson(base);
  const auto baseView = take(projectResolvedSpatialPnrConfigView(base));
  const auto systemView = take(projectResolvedSystemPnrConfigView(base));
  const auto baseBytes = canonicalResolvedConfigBytes(base);
  require(base.artifactSchema().version == SchemaVersion{12, 3} &&
              baseView.spatialAnnealingReplayDescriptor() ==
                  "loom.spatial_pnr.annealing 2.0" &&
              resolvedConfigIdentity(take(adoptResolvedConfig(
                  base.artifactSchema(), baseBytes.bytes()))) ==
                  resolvedConfigIdentity(base),
          "baseline schema or identity changed on adoption");

  auto textWithOptions = [&](llvm::StringRef options) {
    auto root = take(llvm::json::parse(baseText));
    auto &dse = *root.getAsObject()->getObject("dse");
    auto &slot = *dse.getObject("spatial_pnr")
                      ->getObject("search_policy")
                      ->getObject("slot_search");
    slot["annealing_options"] = take(llvm::json::parse(options));
    return llvm::formatv("{0}", root).str();
  };
  auto author = [&](llvm::StringRef body) {
    int fd;
    llvm::SmallString<128> path;
    if (auto error =
            llvm::sys::fs::createTemporaryFile("loom-pnr", "cfg", fd, path))
      fail(error.message());
    llvm::FileRemover remove(path);
    {
      llvm::raw_fd_ostream file(fd, true);
      file << body;
    }
    return take(resolveConfigProfile(path));
  };
  const auto checkBaseline = [&](llvm::StringRef options) {
    auto config = author(textWithOptions(options));
    auto projected = take(projectResolvedSpatialPnrConfigView(config));
    require(
        config.artifactSchema() == base.artifactSchema() &&
            canonicalResolvedConfigJson(config) == baseText &&
            resolvedConfigIdentity(config) == resolvedConfigIdentity(base) &&
            projected.canonicalViewBytes() == baseView.canonicalViewBytes() &&
            projected.digest() == baseView.digest(),
        "authored baseline options changed the exact profile");
  };
  checkBaseline("{}");
  checkBaseline(R"({"initial_placement":{"kind":"greedy"},
                    "algorithm":{"kind":"movement_based","maximum_distance":null},
                    "routing":{"kind":"pathfinder"}})");

  const auto config = author(textWithOptions(
      R"({"initial_placement":{"kind":"force_directed","force_iterations":16909060},
          "algorithm":{"kind":"swap_based","maximum_distance":0,"allow_3_swap":true},
          "routing":{"kind":"sequential_capacity_constrained"}})"));
  std::string yaml = baseText;
  const std::string slotKey = "\"slot_search\": {";
  const auto slot = yaml.find(slotKey);
  require(slot != std::string::npos, "baseline has no Spatial slot record");
  yaml.insert(slot + slotKey.size(), R"(
      annealing_options: {initial_placement: {kind: force_directed, force_iterations: 16909060},
                          algorithm: {kind: swap_based, maximum_distance: 0, allow_3_swap: true},
                          routing: {kind: sequential_capacity_constrained}},)");
  // Flow-style YAML allows unquoted keys and values in the same mapping.
  const auto yamlConfig = author(yaml);
  require(resolvedConfigIdentity(yamlConfig) == resolvedConfigIdentity(config),
          "equivalent JSON and YAML produced different extended identities");

  const auto bytes = canonicalResolvedConfigBytes(config);
  const auto view = take(projectResolvedSpatialPnrConfigView(config));
  const auto exact =
      take(adoptResolvedConfig(config.artifactSchema(), bytes.bytes()));
  const auto text = take(parseResolvedConfig(
      canonicalResolvedConfigJson(config), "extended resolved text"));
  const auto adopted = take(adoptResolvedSpatialPnrConfigView(
      view.schemaDescriptorBytes(), view.canonicalViewBytes(), view.digest()));
  const auto descriptorBytes = view.schemaDescriptorBytes();
  const llvm::StringRef descriptorText(
      reinterpret_cast<const char *>(descriptorBytes.data()),
      descriptorBytes.size());
  require(config.artifactSchema().version == SchemaVersion{12, 4} &&
              exact.artifactSchema() == config.artifactSchema() &&
              text.artifactSchema() == config.artifactSchema() &&
              resolvedConfigIdentity(exact) == resolvedConfigIdentity(config) &&
              resolvedConfigIdentity(text) == resolvedConfigIdentity(config) &&
              descriptorText == "loom.spatial_pnr.config.17.3" &&
              view.spatialAnnealingReplayDescriptor() ==
                  "loom.spatial_pnr.annealing 2.1" &&
              adopted.canonicalViewBytes() == view.canonicalViewBytes() &&
              adopted.digest() == view.digest() &&
              take(projectResolvedSystemPnrConfigView(config)).digest() ==
                  systemView.digest(),
          "extended adoption changed the schema, canonical closure, or System "
          "view");

  // The negotiation record is PathFinder in this fixture. The option records
  // sit between the 96-byte annealing record and the exact repair tag.
  constexpr unsigned slotOffset = 4 + 8 + 4 * 8 + 2 * 4 + 4 * 8;
  constexpr unsigned optionsOffset = slotOffset + 4 + 3 * 8 + 12 * 8;
  const std::array<std::uint8_t, 22> expectedOptions{
      0, 0, 0, 1, 1, 2, 3, 4,       // Force-directed and its iteration count.
      0, 0, 0, 1, 1, 0, 0, 0, 0, 1, // Swap, present zero distance, rotations.
      0, 0, 0, 1};                  // Sequential routing.
  const auto wire = view.canonicalViewBytes();
  require(wire.take_front(optionsOffset) ==
                  baseView.canonicalViewBytes().take_front(optionsOffset) &&
              wire.slice(optionsOffset, expectedOptions.size()) ==
                  llvm::ArrayRef(expectedOptions) &&
              wire.drop_front(optionsOffset + expectedOptions.size()) ==
                  baseView.canonicalViewBytes().drop_front(optionsOffset),
          "extended Spatial selectors are out of wire order or width");

  const auto random =
      author(textWithOptions(R"({"initial_placement":{"kind":"random"}})"));
  require(llvm::StringRef(canonicalResolvedConfigJson(random))
              .contains("\"maximum_distance\": null"),
          "extended policy did not materialize an unrestricted distance");
  const auto unbinding = author(textWithOptions(
      R"({"algorithm":{"kind":"unbinding_based","max_unbindings":4294967295}})"));
  const auto unbindingView =
      take(projectResolvedSpatialPnrConfigView(unbinding));
  require(llvm::ArrayRef<std::uint8_t>(
              {0, 0, 0, 0, 0, 0, 0, 2, 255, 255, 255, 255, 0, 0, 0, 0}) ==
              unbindingView.canonicalViewBytes().slice(optionsOffset, 16),
          "unbinding did not encode its independent tag and uint32 count");
  const auto swapDefault =
      author(textWithOptions(R"({"algorithm":{"kind":"swap_based"}})"));
  const auto swapAdopted = take(
      adoptResolvedConfig(swapDefault.artifactSchema(),
                          canonicalResolvedConfigBytes(swapDefault).bytes()));
  const auto *swapOptions =
      swapAdopted.dse.spatialPnr.search.spatialAnnealingOptions();
  const auto &swap = std::get<SpatialSwapAnnealing>(swapOptions->algorithm);
  require(!swap.allowThreeSwap && !swap.maximumDistance,
          "omitted swap fields did not resolve to false and null");

  requireRejected(adoptResolvedConfig(base.artifactSchema(), bytes.bytes()),
                  "config_descriptor_mismatch");
  requireRejected(
      adoptResolvedConfig(config.artifactSchema(), baseBytes.bytes()),
      "config_descriptor_mismatch");
  std::vector<std::uint8_t> trailingText = bytes.bytes().vec();
  trailingText.push_back('\n');
  requireRejected(adoptResolvedConfig(config.artifactSchema(), trailingText),
                  "config_noncanonical_profile");

  const auto rejectWire = [&](llvm::ArrayRef<std::uint8_t> descriptor,
                              llvm::ArrayRef<std::uint8_t> malformed,
                              llvm::StringRef message) {
    auto digest = take(computeComponentViewDigest(descriptor, malformed));
    requireRejected(
        adoptResolvedSpatialPnrConfigView(descriptor, malformed, digest),
        message);
  };
  const auto schema = view.schemaDescriptorBytes();
  for (const auto &[offset, value, diagnostic] :
       {std::tuple<unsigned, unsigned, llvm::StringRef>{
            3, 3, "initial-placement tag"},
        {11, 3, "annealing-algorithm tag"},
        {12, 2, "Boolean flag"},
        {17, 2, "Boolean flag"},
        {21, 2, "annealing-routing tag"}}) {
    auto malformed = wire.vec();
    malformed[optionsOffset + offset] = value;
    rejectWire(schema, malformed, diagnostic);
  }
  auto noIterations = wire.vec();
  std::fill_n(noIterations.begin() + optionsOffset + 4, 4, 0);
  rejectWire(schema, noIterations, "force_iterations must be positive");
  auto noUnbindings = unbindingView.canonicalViewBytes().vec();
  std::fill_n(noUnbindings.begin() + optionsOffset + 8, 4, 0);
  rejectWire(schema, noUnbindings, "max_unbindings must be positive");
  auto learnedTag = wire.vec();
  learnedTag[slotOffset + 3] = 1;
  rejectWire(schema, learnedTag, "requires an annealing slot");
  auto baselineRecord = baseView.canonicalViewBytes().vec();
  baselineRecord.insert(baselineRecord.begin() + optionsOffset, 13, 0);
  rejectWire(schema, baselineRecord, "baseline Spatial annealing options");
  auto trailingWire = wire.vec();
  trailingWire.push_back(0);
  rejectWire(schema, trailingWire, "trailing bytes");
  rejectWire(baseView.schemaDescriptorBytes(), wire,
             "pnr_config_bytes_invalid");
  requireRejected(
      adoptResolvedSpatialPnrConfigView(schema, wire, baseView.digest()),
      "component_view_digest_mismatch");

  const auto rejectText = [&](llvm::StringRef placement,
                              llvm::StringRef algorithm,
                              llvm::StringRef routing,
                              llvm::StringRef diagnostic) {
    llvm::json::Value options(llvm::json::Object{
        {"initial_placement", take(llvm::json::parse(placement))},
        {"algorithm", take(llvm::json::parse(algorithm))},
        {"routing", take(llvm::json::parse(routing))}});
    requireRejected(parseResolvedConfig(
                        textWithOptions(llvm::formatv("{0}", options).str()),
                        "invalid selectors"),
                    diagnostic);
  };
  constexpr llvm::StringLiteral force(
      R"({"kind":"force_directed","force_iterations":1})");
  constexpr llvm::StringLiteral greedy(R"({"kind":"greedy"})");
  constexpr llvm::StringLiteral movement(
      R"({"kind":"movement_based","maximum_distance":null})");
  constexpr llvm::StringLiteral pathfinder(R"({"kind":"pathfinder"})");
  rejectText(greedy, movement, pathfinder,
             "baseline Spatial annealing options");
  rejectText(R"({"kind":"future"})", movement, pathfinder,
             "config_unknown_union");
  rejectText(R"({"kind":"greedy","force_iterations":1})", movement, pathfinder,
             "config_inactive_union_field");
  rejectText(R"({"kind":"force_directed"})", movement, pathfinder,
             "force_iterations");
  rejectText(R"({"kind":"force_directed","force_iterations":0})", movement,
             pathfinder, "config_range_violation");
  rejectText(force, R"({"kind":"movement_based"})", pathfinder,
             "maximum_distance");
  rejectText(force,
             R"({"kind":"movement_based","maximum_distance":4294967296})",
             pathfinder, "config_range_violation");
  rejectText(force, R"({"kind":"movement_based","maximum_distance":-1})",
             pathfinder, "config_type_mismatch");
  rejectText(force, R"({"kind":"swap_based","maximum_distance":null})",
             pathfinder, "allow_3_swap");
  rejectText(
      force,
      R"({"kind":"swap_based","maximum_distance":null,"allow_3_swap":1})",
      pathfinder, "expected Boolean");
  rejectText(force, R"({"kind":"unbinding_based","max_unbindings":0})",
             pathfinder, "config_range_violation");
  rejectText(force, movement, R"({"kind":"pathfinder","extra":true})",
             "config_unknown_key");
  requireRejected(
      parseResolvedConfig(textWithOptions("{}"), "missing selectors"),
      "config_missing_required_profile");

  auto root = take(llvm::json::parse(canonicalResolvedConfigJson(config)));
  auto &dse = *root.getAsObject()->getObject("dse");
  auto &spatial = *dse.getObject("spatial_pnr")->getObject("search_policy");
  auto &system = *dse.getObject("system_pnr")->getObject("search_policy");
  auto &slotRecord = *spatial.getObject("slot_search");
  system["annealing_options"] = slotRecord["annealing_options"];
  requireRejected(
      parseResolvedConfig(llvm::formatv("{0}", root).str(), "System options"),
      "system_pnr.search_policy.annealing_options");
  system.erase("annealing_options");
  auto savedRouting = *spatial.getObject("routing");
  spatial.erase("routing");
  requireRejected(
      parseResolvedConfig(llvm::formatv("{0}", root).str(), "missing routing"),
      "routing");
  savedRouting["negotiation_iteration_limit"] = 0;
  spatial["routing"] = std::move(savedRouting);
  requireRejected(
      parseResolvedConfig(llvm::formatv("{0}", root).str(), "invalid routing"),
      "routing work limits must be positive");
  slotRecord["kind"] = "learned_correction";
  slotRecord.erase("action_proposal");
  slotRecord.erase("annealing");
  requireRejected(
      parseResolvedConfig(llvm::formatv("{0}", root).str(), "learned options"),
      "slot_search.annealing_options");
}

void objectiveArithmeticIsPreflightedByThePnrView() {
  loom::ResolvedConfig config = loom::defaultResolvedConfig();
  auto &energy = config.dse.objectiveCatalogs.weightedLevels[8];
  energy.terms[0].weight = UINT64_MAX;
  energy.terms[1].weight = UINT64_MAX - 1;
  requireRejected(loom::pnr::projectResolvedSpatialPnrConfigView(config),
                  "weighted level domain overflows uint128");
}

void domainCapabilitiesFailClosed() {
  loom::ResolvedConfig config = loom::defaultResolvedConfig();
  config.dse.spatialPnr.search.routing.negotiation =
      loom::ResolvedDualSubgradientPolicy{
          loom::ResolvedDualDirectionKernel::PositiveViolationOnly,
          std::nullopt,
          {loom::ResolvedDualStepScheduleKind::Constant, 1, 0, 0, 0}};
  requireRejected(loom::pnr::projectResolvedSpatialPnrConfigView(config),
                  "Spatial PnR supports only PathFinder");

  config = loom::defaultResolvedConfig();
  config.dse.systemPnr.search.routing.negotiation =
      loom::ResolvedDualSubgradientPolicy{
          loom::ResolvedDualDirectionKernel::PositiveViolationOnly,
          std::nullopt,
          {loom::ResolvedDualStepScheduleKind::Constant, 1, 0, 0, 0}};
  (void)take(loom::pnr::projectResolvedSystemPnrConfigView(config));

  config = loom::defaultResolvedConfig();
  config.dse.systemPnr.search.exactRepair = {
      loom::ResolvedPnrExactRepairKind::CpSat, 8, 8, UINT64_MAX};
  requireRejected(loom::pnr::projectResolvedSystemPnrConfigView(config),
                  "System PnR has no exact-repair provider");

  config = loom::defaultResolvedConfig();
  config.dse.objectiveCatalogs.dimensions.back().source =
      loom::ResolvedEvaluationMetricObjectiveSource{0, 0};
  config.dse.objectiveCatalogs.dimensions.back().origin =
      loom::resolvedObjectiveDecimal(0, 0);
  config.dse.objectiveCatalogs.dimensions.back().quantum =
      loom::resolvedObjectiveDecimal(1, 0);
  requireRejected(loom::pnr::projectResolvedSpatialPnrConfigView(config),
                  "unavailable Evaluation owner");
}

void malformedWireFailsClosed() {
  const loom::pnr::ResolvedPnrConfigView view =
      take(loom::pnr::projectResolvedSpatialPnrConfigView(
          loom::defaultResolvedConfig()));
  std::vector<std::uint8_t> trailing(view.canonicalViewBytes().begin(),
                                     view.canonicalViewBytes().end());
  trailing.push_back(0);
  const loom::ComponentViewDigest trailingDigest = take(
      loom::computeComponentViewDigest(view.schemaDescriptorBytes(), trailing));
  requireRejected(loom::pnr::adoptResolvedSpatialPnrConfigView(
                      view.schemaDescriptorBytes(), trailing, trailingDigest),
                  "pnr_config_bytes_invalid");

  std::vector<std::uint8_t> staleDigestBytes(view.digest().bytes().begin(),
                                             view.digest().bytes().end());
  staleDigestBytes.back() ^= 1;
  const loom::ComponentViewDigest staleDigest =
      take(loom::ComponentViewDigest::fromBytes(staleDigestBytes));
  requireRejected(
      loom::pnr::adoptResolvedSpatialPnrConfigView(
          view.schemaDescriptorBytes(), view.canonicalViewBytes(), staleDigest),
      "component_view_digest_mismatch");
}

} // namespace

int main() {
  projectionAndAdoptionAreDomainTyped();
  spatialSlotSearchIsClosedAndCanonical();
  selectedAndUnselectedRecordsHaveExactDependencies();
  workBudgetIsDerivedFromTheSelectedPolicy();
  routingKernelsConsumeTheProjectedOwnerRecord();
  mappingObjectiveRegistryIsClosedAndTyped();
  resolvedConfigUsesTheIndependentViolationCatalog();
  spatialAnnealingOptionsUseExactSchemas();
  objectiveArithmeticIsPreflightedByThePnrView();
  domainCapabilitiesFailClosed();
  malformedWireFailsClosed();
  static_assert(
      !std::is_default_constructible_v<loom::pnr::ResolvedPnrConfigView>);
  llvm::outs() << "PnR config tests passed\n";
  return 0;
}
