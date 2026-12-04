#include "PnR/RoutingNegotiation.h"

#include "../../lib/PnR/Generator/SpatialPnrExecution.h"
#include "../../lib/PnR/SequentialRouting/SequentialRoutingFacts.h"
#include "../../lib/PnR/SpatialProgressAnalysis.h"
#include "Common/ArtifactText.h"
#include "Common/ResolvedPnrPolicy.h"
#include "Config/ResolvedConfig.h"
#include "Fabric/Identity/FabricPhysicalTiming.h"
#include "Mapping/Artifact/MappingArtifact.h"
#include "Mapping/Artifact/MappingConstraintSet.h"
#include "PnR/PnrConfig.h"
#include "PnR/SpatialActionExecutor.h"
#include "PnR/SpatialCandidateInitializer.h"
#include "PnR/SpatialCanonicalSeed.h"
#include "PnR/SpatialPathFinderRouter.h"
#include "PnR/SpatialPnrGenerator.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <system_error>
#include <type_traits>
#include <variant>

using namespace loom::pnr;
using namespace loom;

namespace {

static_assert(std::is_same_v<RouteCost, std::uint64_t>);
static_assert(std::is_same_v<DualPrice, std::uint64_t>);
static_assert(std::is_same_v<DualDirection, std::int64_t>);
static_assert(std::is_same_v<DualStep, std::uint64_t>);
static_assert(maxFiniteRouteCost + 1 == routeCostInfinity);

using Kind = RoutingNegotiationError::Kind;

constexpr std::uint64_t u64Max = std::numeric_limits<std::uint64_t>::max();
constexpr std::int64_t i64Max = std::numeric_limits<std::int64_t>::max();
constexpr std::int64_t i64Min = std::numeric_limits<std::int64_t>::min();
constexpr std::uint64_t two63 = std::uint64_t{1} << 63;

ResolvedPathFinderPolicy pathFinderPolicy(ResolvedPathFinderPriceKernel kernel,
                                          std::uint64_t initial,
                                          std::uint64_t growthNumerator,
                                          std::uint64_t growthDenominator,
                                          std::uint64_t historyIncrement) {
  return {
      kernel, initial, {growthNumerator, growthDenominator}, historyIncrement};
}

ResolvedDualStepSchedule constantStep(std::uint64_t step) {
  return {ResolvedDualStepScheduleKind::Constant, step, 0, 0, 0};
}

ResolvedDualStepSchedule geometricStep(std::uint64_t initial,
                                       std::uint64_t minimum,
                                       std::uint64_t numerator,
                                       std::uint64_t denominator) {
  return {ResolvedDualStepScheduleKind::GeometricDecay, initial, minimum,
          numerator, denominator};
}

ResolvedDualStepSchedule harmonicStep(std::uint64_t numerator,
                                      std::uint64_t offset,
                                      std::uint64_t minimum) {
  return {ResolvedDualStepScheduleKind::HarmonicDecay, numerator, offset,
          minimum, 0};
}

ResolvedDualSubgradientPolicy
directionPolicy(ResolvedDualDirectionKernel kind,
                std::optional<ResolvedExactRatio> momentum = std::nullopt) {
  return {kind, momentum, constantStep(1)};
}

void fail(const char *test, const std::string &message) {
  llvm::errs() << test << ": " << message << '\n';
  std::exit(1);
}

void requireEqual(const char *test, const char *what, std::uint64_t actual,
                  std::uint64_t expected) {
  if (actual != expected)
    fail(test, std::string(what) + ": got " + std::to_string(actual) +
                   ", expected " + std::to_string(expected));
}

void requireEqualSigned(const char *test, const char *what, std::int64_t actual,
                        std::int64_t expected) {
  if (actual != expected)
    fail(test, std::string(what) + ": got " + std::to_string(actual) +
                   ", expected " + std::to_string(expected));
}

template <typename T> T takeValue(const char *test, llvm::Expected<T> result) {
  if (!result)
    fail(test, llvm::toString(result.takeError()));
  return std::move(*result);
}

void expectValid(const char *test, llvm::Error error) {
  if (error)
    fail(test, llvm::toString(std::move(error)));
}

void expectFailure(const char *test, const char *what, llvm::Error error,
                   Kind expected) {
  if (!error)
    fail(test, std::string(what) + ": expected a failure");
  bool matched = false;
  llvm::handleAllErrors(
      std::move(error),
      [&](const RoutingNegotiationError &negotiationError) {
        matched = negotiationError.kind() == expected;
      },
      [&](const llvm::StringError &configError) {
        matched = expected == Kind::InvalidPolicy &&
                  configError.convertToErrorCode() ==
                      std::make_error_code(std::errc::invalid_argument);
      });
  if (!matched)
    fail(test, std::string(what) + ": unexpected error kind");
}

template <typename T>
void expectFailure(const char *test, const char *what, llvm::Expected<T> result,
                   Kind expected) {
  if (result)
    fail(test, std::string(what) + ": expected a failure");
  expectFailure(test, what, result.takeError(), expected);
}

// The maximum RouteCost is the A* infinity sentinel: every cost kernel accepts
// the largest finite cost and rejects a mathematical result that reaches it.
void routeCostInfinityBoundary() {
  requireEqual(__func__, "accumulated largest finite",
               takeValue(__func__, accumulateRouteCost(maxFiniteRouteCost, 0)),
               maxFiniteRouteCost);
  expectFailure(__func__, "accumulation reaches infinity",
                accumulateRouteCost(maxFiniteRouteCost, 1),
                Kind::ArithmeticOverflow);

  requireEqual(__func__, "dual arc largest finite",
               takeValue(__func__, dualArcResourceCost(routeCostScale,
                                                       maxFiniteRouteCost -
                                                           routeCostScale)),
               maxFiniteRouteCost);
  expectFailure(__func__, "dual arc reaches infinity",
                dualArcResourceCost(routeCostScale,
                                    maxFiniteRouteCost - routeCostScale + 1),
                Kind::ArithmeticOverflow);

  const ResolvedPathFinderPriceKernel multiplicative =
      ResolvedPathFinderPriceKernel::Multiplicative;
  const ResolvedPathFinderPriceKernel additive =
      ResolvedPathFinderPriceKernel::Additive;
  requireEqual(__func__, "multiplicative largest finite",
               takeValue(__func__, pathFinderResourceCost(
                                       multiplicative, routeCostScale, 0, 1,
                                       maxFiniteRouteCost - routeCostScale)),
               maxFiniteRouteCost);
  expectFailure(__func__, "multiplicative reaches infinity",
                pathFinderResourceCost(multiplicative, routeCostScale, 0, 1,
                                       maxFiniteRouteCost - routeCostScale + 1),
                Kind::ArithmeticOverflow);
  requireEqual(__func__, "additive largest finite",
               takeValue(__func__, pathFinderResourceCost(
                                       additive, routeCostScale, 0, 1,
                                       maxFiniteRouteCost - routeCostScale)),
               maxFiniteRouteCost);
  expectFailure(__func__, "additive reaches infinity",
                pathFinderResourceCost(additive, routeCostScale, 0, 1,
                                       maxFiniteRouteCost - routeCostScale + 1),
                Kind::ArithmeticOverflow);
}

// The shared rounding authorities: truncation toward zero and the ceiling
// present-pressure update.
void deterministicRounding() {
  requireEqualSigned(__func__, "positive truncates down",
                     takeValue(__func__, scaleTowardZero(7, 2, 3)), 4);
  requireEqualSigned(__func__, "negative truncates toward zero",
                     takeValue(__func__, scaleTowardZero(-7, 2, 3)), -4);
  requireEqualSigned(__func__, "minimum value halved",
                     takeValue(__func__, scaleTowardZero(i64Min, 1, 2)),
                     i64Min / 2);
  requireEqualSigned(__func__, "minimum value identity",
                     takeValue(__func__, scaleTowardZero(i64Min, 1, 1)),
                     i64Min);
  expectFailure(__func__, "scale denominator zero", scaleTowardZero(5, 3, 0),
                Kind::InvalidPolicy);

  requireEqual(__func__, "ceiling rounds up",
               takeValue(__func__, ceilMulDiv(5, 3, 2)), 8);
  requireEqual(__func__, "ceiling of an exact quotient",
               takeValue(__func__, ceilMulDiv(4, 2, 2)), 4);
  requireEqual(__func__, "ceiling of the maximum halved",
               takeValue(__func__, ceilMulDiv(u64Max, 1, 2)), two63);
  expectFailure(__func__, "ceiling denominator zero", ceilMulDiv(5, 1, 0),
                Kind::InvalidPolicy);
}

// Dual residuals normalize unlike raw capacities to one sign-preserving scale;
// signed intermediates still fail rather than wrapping.
void signedOverflowBoundaries() {
  requireEqualSigned(__func__, "half-capacity violation",
                     takeValue(__func__, dualResidual(6, 4)),
                     routeCostScale / 2);
  requireEqualSigned(__func__, "half-capacity slack",
                     takeValue(__func__, dualResidual(2, 4)),
                     -static_cast<std::int64_t>(routeCostScale / 2));
  requireEqualSigned(__func__, "balanced zero capacity",
                     takeValue(__func__, dualResidual(0, 0)), 0);
  expectFailure(__func__, "positive use with zero capacity", dualResidual(1, 0),
                Kind::InvalidPolicy);
  expectFailure(__func__, "normalized violation above the maximum",
                dualResidual(u64Max, 1), Kind::ArithmeticOverflow);

  const ResolvedDualSubgradientPolicy momentum = directionPolicy(
      ResolvedDualDirectionKernel::MomentumDeflected, ResolvedExactRatio{1, 2});
  expectFailure(__func__, "deflection above the maximum",
                dualDirectionFromResidual(momentum, i64Max, i64Max),
                Kind::ArithmeticOverflow);
  expectFailure(__func__, "deflection below the minimum",
                dualDirectionFromResidual(momentum, i64Min, i64Min),
                Kind::ArithmeticOverflow);
}

void pathFinderCostVectors() {
  const ResolvedPathFinderPriceKernel multiplicative =
      ResolvedPathFinderPriceKernel::Multiplicative;
  const ResolvedPathFinderPriceKernel additive =
      ResolvedPathFinderPriceKernel::Additive;

  requireEqual(__func__, "half-capacity claim",
               takeValue(__func__, normalizedRouteClaimCost(3, 6)),
               std::uint64_t{1} << 31);
  requireEqual(__func__, "heterogeneous half-capacity claim",
               takeValue(__func__, normalizedRouteClaimCost(4, 8)),
               takeValue(__func__, normalizedRouteClaimCost(32, 64)));
  requireEqual(__func__, "rounded normalized overuse",
               takeValue(__func__, normalizedRouteOveruseCost(4, 3, 6)),
               715827883);

  requireEqual(
      __func__, "full-capacity multiplicative congestion",
      takeValue(__func__, pathFinderResourceCost(multiplicative, routeCostScale,
                                                 routeCostScale, 1, 0)),
      2 * routeCostScale);
  requireEqual(__func__, "full-capacity additive congestion and history",
               takeValue(__func__, pathFinderResourceCost(
                                       additive, routeCostScale, routeCostScale,
                                       1, routeCostScale)),
               3 * routeCostScale);

  const RouteCost oneThird =
      takeValue(__func__, normalizedRouteClaimCost(1, 3));
  requireEqual(__func__, "single-ceiling non-divisible product",
               takeValue(__func__, pathFinderResourceCost(multiplicative,
                                                          oneThird, oneThird, 3,
                                                          3 * routeCostScale)),
               11453246131ULL);
  requireEqual(
      __func__, "widened present-pressure factor",
      takeValue(__func__, pathFinderResourceCost(multiplicative, 1,
                                                 maxFiniteRouteCost, 1, 0)),
      routeCostScale + 1);
  requireEqual(
      __func__, "widened history factor",
      takeValue(__func__, pathFinderResourceCost(multiplicative, 1, 0, 1,
                                                 maxFiniteRouteCost)),
      routeCostScale + 1);

  requireEqual(__func__, "scaled conflict contribution",
               takeValue(__func__, scaledRouteProduct(routeCostScale / 2,
                                                      routeCostScale / 4)),
               routeCostScale / 8);
  requireEqual(
      __func__, "dual one-unit price",
      takeValue(__func__, dualArcResourceCost(routeCostScale, routeCostScale)),
      2 * routeCostScale);

  // Without congestion both kernels charge the generic lower bound.
  requireEqual(
      __func__, "multiplicative uncongested claim",
      takeValue(__func__, pathFinderResourceCost(multiplicative,
                                                 routeCostScale / 2, 0, 3, 0)),
      routeCostScale / 2);
  requireEqual(__func__, "additive uncongested claim",
               takeValue(__func__, pathFinderResourceCost(
                                       additive, routeCostScale / 2, 0, 3, 0)),
               routeCostScale / 2);

  RouteCost arc = 0;
  for (RouteCost term :
       {2 * routeCostScale, 3 * routeCostScale, routeCostScale / 2})
    arc = takeValue(__func__, accumulateRouteCost(arc, term));
  requireEqual(__func__, "accumulated arc", arc,
               5 * routeCostScale + routeCostScale / 2);
}

void pathFinderPressureUpdates() {
  requireEqual(__func__, "proportional history",
               takeValue(__func__, pathFinderHistoryUpdate(routeCostScale, 3,
                                                           routeCostScale / 4)),
               routeCostScale + 3 * (routeCostScale / 4));
  requireEqual(__func__, "no overuse keeps history",
               takeValue(__func__, pathFinderHistoryUpdate(5, 1, 0)), 5);
  expectFailure(__func__, "history above the representable range",
                pathFinderHistoryUpdate(u64Max, 1, 1),
                Kind::ArithmeticOverflow);

  for (const auto kernel : {ResolvedPathFinderPriceKernel::Multiplicative,
                            ResolvedPathFinderPriceKernel::Additive}) {
    const PathFinderPressure wideHistory = PathFinderPressure{1} << 64;
    requireEqual(
        __func__, "wide history can price a small claim below cap",
        takeValue(__func__, pathFinderResourceCost(kernel, 1, 0, 1, wideHistory,
                                                   maxNegotiatedRouteCost)),
        routeCostScale + 1);
    requireEqual(__func__, "wide history above the price cap",
                 takeValue(__func__, pathFinderResourceCost(
                                         kernel, 1, 0, 1, wideHistory << 31,
                                         maxNegotiatedRouteCost)),
                 maxNegotiatedRouteCost + 1);
  }

  expectValid(__func__,
              validateResolvedPathFinderPolicy(pathFinderPolicy(
                  ResolvedPathFinderPriceKernel::Multiplicative, 1, 3, 2, 1)));
  expectFailure(__func__, "zero initial pressure",
                validateResolvedPathFinderPolicy(pathFinderPolicy(
                    ResolvedPathFinderPriceKernel::Multiplicative, 0, 3, 2, 1)),
                Kind::InvalidPolicy);
  expectFailure(__func__, "zero history increment",
                validateResolvedPathFinderPolicy(pathFinderPolicy(
                    ResolvedPathFinderPriceKernel::Multiplicative, 1, 3, 2, 0)),
                Kind::InvalidPolicy);
  expectFailure(__func__, "decaying growth ratio",
                validateResolvedPathFinderPolicy(pathFinderPolicy(
                    ResolvedPathFinderPriceKernel::Multiplicative, 1, 2, 3, 1)),
                Kind::InvalidPolicy);
  expectFailure(__func__, "unreduced growth ratio",
                validateResolvedPathFinderPolicy(pathFinderPolicy(
                    ResolvedPathFinderPriceKernel::Multiplicative, 1, 4, 2, 1)),
                Kind::InvalidPolicy);
}

void dualDirectionVectors() {
  const ResolvedDualSubgradientPolicy projected =
      directionPolicy(ResolvedDualDirectionKernel::ProjectedSigned);
  requireEqualSigned(
      __func__, "projected keeps slack",
      takeValue(__func__, dualDirectionFromResidual(projected, -4, 0)), -4);

  const ResolvedDualSubgradientPolicy positiveOnly =
      directionPolicy(ResolvedDualDirectionKernel::PositiveViolationOnly);
  requireEqualSigned(
      __func__, "positive-only clamps slack",
      takeValue(__func__, dualDirectionFromResidual(positiveOnly, -4, 0)), 0);
  requireEqualSigned(
      __func__, "positive-only keeps violation",
      takeValue(__func__, dualDirectionFromResidual(positiveOnly, 4, 0)), 4);

  const ResolvedDualSubgradientPolicy momentum = directionPolicy(
      ResolvedDualDirectionKernel::MomentumDeflected, ResolvedExactRatio{1, 2});
  requireEqualSigned(
      __func__, "momentum adds the deflected previous direction",
      takeValue(__func__, dualDirectionFromResidual(momentum, 3, 6)), 6);
  requireEqualSigned(
      __func__, "momentum truncates toward zero",
      takeValue(__func__, dualDirectionFromResidual(momentum, 0, 7)), 3);
  requireEqualSigned(
      __func__, "momentum truncates negatives toward zero",
      takeValue(__func__, dualDirectionFromResidual(momentum, 0, -7)), -3);

  const ResolvedDualSubgradientPolicy zeroMomentum = directionPolicy(
      ResolvedDualDirectionKernel::MomentumDeflected, ResolvedExactRatio{0, 1});
  requireEqualSigned(
      __func__, "zero momentum keeps the current residual",
      takeValue(__func__, dualDirectionFromResidual(zeroMomentum, 5, 99)), 5);
}

// Canonical schedules resolve to their defined steps; degenerate forms that
// reduce to Constant belong to the resolver and are rejected here.
void dualStepScheduleContract() {
  requireEqual(__func__, "constant step",
               takeValue(__func__, dualStepAt(constantStep(7), 5)), 7);

  const ResolvedDualStepSchedule geometric = geometricStep(100, 3, 1, 2);
  requireEqual(__func__, "geometric initial step",
               takeValue(__func__, dualStepAt(geometric, 0)), 100);
  requireEqual(__func__, "geometric truncated step",
               takeValue(__func__, dualStepAt(geometric, 3)), 12);
  requireEqual(__func__, "geometric holds at its floor",
               takeValue(__func__, dualStepAt(geometric, 64)), 3);

  const ResolvedDualStepSchedule harmonic = harmonicStep(100, 10, 2);
  requireEqual(__func__, "harmonic initial step",
               takeValue(__func__, dualStepAt(harmonic, 0)), 10);
  requireEqual(__func__, "harmonic truncated step",
               takeValue(__func__, dualStepAt(harmonic, 1)), 9);
  requireEqual(__func__, "harmonic holds at its floor",
               takeValue(__func__, dualStepAt(harmonic, 1000)), 2);

  expectFailure(__func__, "geometric initial step at the floor",
                validateResolvedDualStepSchedule(geometricStep(3, 3, 1, 2)),
                Kind::InvalidPolicy);
  expectFailure(__func__, "harmonic pinned to its floor",
                validateResolvedDualStepSchedule(harmonicStep(10, 10, 1)),
                Kind::InvalidPolicy);
  expectFailure(__func__, "geometric zero minimum step",
                validateResolvedDualStepSchedule(geometricStep(10, 0, 1, 2)),
                Kind::InvalidPolicy);
  expectFailure(__func__, "geometric growing decay ratio",
                validateResolvedDualStepSchedule(geometricStep(10, 3, 2, 2)),
                Kind::InvalidPolicy);
  expectFailure(__func__, "geometric unreduced decay ratio",
                validateResolvedDualStepSchedule(geometricStep(10, 3, 2, 4)),
                Kind::InvalidPolicy);
  expectFailure(__func__, "harmonic zero offset",
                validateResolvedDualStepSchedule(harmonicStep(1, 0, 1)),
                Kind::InvalidPolicy);
}

// Public kernels reject inputs outside their contract domain, so an invalid
// policy, inactive session state, or absent claim cannot execute.
void publicValidationBoundary() {
  expectFailure(__func__, "constant step zero", dualStepAt(constantStep(0), 0),
                Kind::InvalidPolicy);
  expectFailure(__func__, "noncanonical geometric schedule",
                dualStepAt(geometricStep(3, 3, 1, 2), 1), Kind::InvalidPolicy);
  expectFailure(
      __func__, "momentum beta at one",
      dualDirectionFromResidual(
          directionPolicy(ResolvedDualDirectionKernel::MomentumDeflected,
                          ResolvedExactRatio{1, 1}),
          1, 1),
      Kind::InvalidPolicy);
  expectFailure(
      __func__, "momentum beta denominator zero",
      dualDirectionFromResidual(
          directionPolicy(ResolvedDualDirectionKernel::MomentumDeflected,
                          ResolvedExactRatio{1, 0}),
          1, 1),
      Kind::InvalidPolicy);
  expectFailure(
      __func__, "prior direction outside momentum",
      dualDirectionFromResidual(
          directionPolicy(ResolvedDualDirectionKernel::ProjectedSigned), -4,
          99),
      Kind::InvalidPolicy);
  expectFailure(__func__, "pathfinder absent claim",
                pathFinderResourceCost(
                    ResolvedPathFinderPriceKernel::Multiplicative, 0, 1, 2, 5),
                Kind::InvalidPolicy);
  expectFailure(__func__, "dual arc absent claim", dualArcResourceCost(0, 3),
                Kind::InvalidPolicy);

  // Active policy values reaching a raw kernel are rejected rather than
  // silently degenerating into an identity update.
  expectFailure(__func__, "zero present pressure",
                pathFinderResourceCost(
                    ResolvedPathFinderPriceKernel::Multiplicative, 3, 1, 0, 1),
                Kind::InvalidPolicy);
  expectFailure(__func__, "zero history increment",
                pathFinderHistoryUpdate(2, 0, 4), Kind::InvalidPolicy);
  expectFailure(__func__, "zero dual step", dualPriceUpdate(10, 0, 4),
                Kind::InvalidPolicy);
}

void dualPriceUpdateVectors() {
  requireEqual(__func__, "price rises",
               takeValue(__func__, dualPriceUpdate(10, 3, 4)), 22);
  requireEqual(__func__, "price falls",
               takeValue(__func__, dualPriceUpdate(10, 3, -3)), 1);
  requireEqual(__func__, "projection clamps at zero",
               takeValue(__func__, dualPriceUpdate(10, 3, -4)), 0);
  requireEqual(__func__, "extreme negative product clamps",
               takeValue(__func__, dualPriceUpdate(0, u64Max, i64Min)), 0);
  expectFailure(__func__, "price above the representable range",
                dualPriceUpdate(u64Max, 2, 1), Kind::ArithmeticOverflow);
}

void sequentialRestartCompletion(
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const ::loom::mapping::TechMappingView &tech,
    const ::loom::fabric::FabricArtifactView &fabric,
    const ::loom::fabric::FabricPhysicalTimingProfileView &timing,
    const ::loom::mapping::SpatialMappingConstraintSetView &constraints,
    const ArtifactStore &store) {
  auto resolved = defaultResolvedConfig();
  auto &policy = resolved.dse.spatialPnr;
  auto &search = policy.search;
  auto &slot = std::get<ResolvedSpatialPnrAnnealingSearch>(
      std::get<ResolvedSpatialPnrSlotSearch>(search.searchMode));
  slot.options = ResolvedSpatialAnnealingOptions{
      SpatialGreedyPlacement{}, SpatialMovementAnnealing{std::nullopt},
      SpatialSequentialRouting{}};
  search.initializer.seedAttemptCount = 1;
  search.exactRepair = {ResolvedPnrExactRepairKind::Disabled, 0, 0};
  search.routing.endpointExpansionLimit = 1;
  slot.search.annealing.calibrationProposalCount = 1;
  slot.search.annealing.minimumTemperature = 1;
  slot.search.annealing.fallbackTemperature = 1;
  slot.search.annealing.proposalsPerLevelBase = 1;
  slot.search.annealing.proposalsPerMovableDecision = 0;

  unsigned published = 0;
  const auto observe = [&](const auto &, const auto &, auto) { ++published; };
  const auto generate =
      [&](const auto &config, const auto &problem,
          SpatialPathFinderSeedHandoffHandle handoff = {},
          const ::loom::fabric::FabricPhysicalTimingProfileView *boundTiming =
              nullptr) {
        SpatialPnrGenerationInputs inputs{
            dataflow, tech,        fabric, boundTiming ? *boundTiming : timing,
            config,   constraints, store};
        inputs.preparedActiveProblem = problem;
        inputs.preparedCanonicalSeed = std::move(handoff);
        inputs.observePublication = observe;
        return generateSpatialMappings(inputs);
      };
  for (const bool admitsUnrouted : {true, false}) {
    policy.temporaryViolations.admitted.clear();
    if (admitsUnrouted)
      policy.temporaryViolations.admitted.push_back(
          ResolvedPnrViolationKind::UnroutedObligation);
    const auto config =
        takeValue(__func__, projectResolvedSpatialPnrConfigView(resolved));
    const auto problem = takeValue(
        __func__, freezeSpatialPnrProblem(dataflow, tech, fabric, timing,
                                          config, constraints));
    SpatialPathFinderSeedWorkSummary work;
    auto seed = createSpatialRestartSeed(problem, 0, work);
    if (admitsUnrouted) {
      const auto retained = takeValue(__func__, std::move(seed));
      auto initializer =
          takeValue(__func__, createCanonicalSpatialCandidate(problem));
      const auto before = takeValue(__func__, initializer->snapshot());
      const auto after = takeValue(__func__, retained.candidate->snapshot());
      std::vector<std::uint8_t> beforeBytes, afterBytes;
      before.encode(beforeBytes);
      after.encode(afterBytes);
      if (beforeBytes != afterBytes)
        fail(__func__, "limited seed committed a partial route sweep");
      if (initializer->unroutedObligationCount() == 0)
        fail(__func__, "fixture lacks unrouted seed obligations");
      expectValid(__func__, retained.candidate->verify());
    } else {
      if (seed)
        fail(__func__, "limited sweep retained an unadmitted initializer");
      llvm::handleAllErrors(
          seed.takeError(), [&](const EndpointRouteSearchFailure &failure) {
            if (failure.kind() != EndpointRouteSearchFailureKind::WorkLimit)
              fail(__func__, "limited seed lost the endpoint limit type");
          });
    }
    if (work.seedAttempts != 1 || work.endpointExpansions == 0 ||
        work.negotiationIterations != 0)
      fail(__func__, "limited sweep lost seed ownership or endpoint work");
    if (work.sequentialCandidateScratchBytes == 0)
      fail(__func__, "limited sweep lost its seed scratch measurement");
    const auto outcome = generate(config, problem);
    const auto *failure = std::get_if<IncompleteSpatialPnrGeneration>(&outcome);
    if (!failure ||
        failure->reason !=
            IncompleteSpatialPnrGenerationReason::SemanticLimitReached ||
        failure->accounting.seedAttemptSlots != 1 ||
        failure->accounting.preparedSeeds !=
            static_cast<unsigned>(admitsUnrouted) ||
        failure->accounting.publicationSlots != 0 || published != 0)
      fail(__func__,
           "limited restart reached invalid publication or lost its outcome");
  }

  search.routing.endpointExpansionLimit = 10000;
  const auto config =
      takeValue(__func__, projectResolvedSpatialPnrConfigView(resolved));
  const auto problem =
      takeValue(__func__, freezeSpatialPnrProblem(dataflow, tech, fabric,
                                                  timing, config, constraints));
  auto handoff = std::make_shared<SpatialPathFinderSeedHandoff>();
  handoff->problemCacheKey = problem->cacheKey();
  auto stopped = createSpatialRestartSeed(
      problem, 0, handoff->workSummary,
      {&handoff->workSummary, [](const void *context) {
         return static_cast<const SpatialPathFinderSeedWorkSummary *>(context)
                    ->endpointExpansions != 0;
       }});
  if (stopped)
    fail(__func__, "fixture did not interrupt between seeded routes");
  handoff->failure = stopped.takeError();
  const auto stoppedOutcome = generate(config, problem, handoff);
  const auto *interrupted =
      std::get_if<InterruptedSpatialPnrGeneration>(&stoppedOutcome);
  if (!handoff->consumed || !interrupted ||
      interrupted->accounting.plannedSeedAttemptSlots != 1 ||
      interrupted->accounting.seedAttemptSlots != 0 ||
      interrupted->accounting.endpointExpansionSlots == 0 ||
      interrupted->accounting.negotiationIterationSlots != 0 ||
      interrupted->snapshot.stage !=
          SpatialPnrInterruptionStage::SeedConstruction ||
      !interrupted->candidates.empty() || published != 0)
    fail(__func__, "interrupted seed lost the unconsumed seed frontier");

  // A coupled adoption probe must route its requested scope and leave the
  // other external trees in place.
  SpatialPathFinderSeedWorkSummary successfulWork;
  auto seed =
      takeValue(__func__, createSpatialRestartSeed(problem, 0, successfulWork));
  auto &candidate = *seed.candidate;
  std::vector<PnrIndex> external;
  for (PnrIndex net = 0; net < problem->transfers().logicalNets().size(); ++net)
    if (candidate.routeTree(net).isRouted())
      external.push_back(net);
  if (external.size() < 2)
    fail(__func__, "adoption fixture requires two routed external nets");
  const auto &retained = candidate.routeTree(external.back());
  const std::vector<RouteTreeNode> untouched(retained.nodeStorage().begin(),
                                             retained.nodeStorage().end());
  SpatialActionExecutorScratch executor;
  expectValid(__func__, executor.prepare(candidate));
  auto probe = takeValue(
      __func__,
      executor.probe(
          candidate,
          SpatialTransportRoutingAction{SpatialWholeNetRoutingAction{
              external.front(), SpatialWholeNetDispositionKind::External}},
          SpatialActionExecutionContext::LocalTransferAdoption));
  expectValid(__func__, probe.commit());
  if (executor.endpointExpansionCount() == 0 ||
      executor.negotiationIterationCount() != 0 ||
      !llvm::equal(untouched, retained.nodeStorage()) ||
      llvm::is_contained(executor.committedLogicalNetChanges(),
                         external.back()))
    fail(__func__, "adoption probe routed outside its incident scope");
  expectValid(__func__, candidate.verify());
  expectValid(__func__, executor.verifyCandidateProjection());

  std::vector<::loom::fabric::FabricTraversalPhysicalTiming> slowTraversals(
      timing.traversals().begin(), timing.traversals().end());
  // One traversal fits the timing budget, but a combinational pair overflows
  // the accumulated arrival while its normalized route cost stays finite.
  for (auto &traversal : slowTraversals)
    traversal.delayQuanta = u64Max / 2 + 1;
  const auto slowTiming =
      takeValue(__func__, ::loom::fabric::createFabricPhysicalTimingProfile(
                              fabric,
                              ::loom::fabric::FabricPhysicalTimingProfileKind::
                                  TargetCharacterization,
                              "routing fixture", "routing fixture",
                              "slow traversals", u64Max, slowTraversals));
  const auto slowProblem = takeValue(
      __func__, freezeSpatialPnrProblem(dataflow, tech, fabric, slowTiming,
                                        config, constraints));
  const auto failedSeed = generate(config, slowProblem, {}, &slowTiming);
  const auto *arithmetic =
      std::get_if<InternalSpatialPnrGeneration>(&failedSeed);
  if (!arithmetic ||
      arithmetic->reason !=
          InternalSpatialPnrGenerationReason::SeedConstruction ||
      !llvm::StringRef(arithmetic->diagnostic)
           .contains("timing arrival exceeds u64") ||
      arithmetic->accounting.plannedSeedAttemptSlots != 1 ||
      arithmetic->accounting.seedAttemptSlots != 0 || published != 0)
    fail(__func__, "seed arithmetic overflow changed the internal outcome or "
                   "work frontier");

  const auto sequentialOptions = std::exchange(slot.options, std::nullopt);
  const auto baselineConfig =
      takeValue(__func__, projectResolvedSpatialPnrConfigView(resolved));
  const auto slowBaselineProblem = takeValue(
      __func__, freezeSpatialPnrProblem(dataflow, tech, fabric, slowTiming,
                                        baselineConfig, constraints));
  const auto failedBaselineSeed =
      generate(baselineConfig, slowBaselineProblem, {}, &slowTiming);
  const auto *baselineArithmetic =
      std::get_if<InternalSpatialPnrGeneration>(&failedBaselineSeed);
  if (!baselineArithmetic ||
      baselineArithmetic->reason !=
          InternalSpatialPnrGenerationReason::SeedConstruction ||
      baselineArithmetic->diagnostic !=
          "canonical seed owner completion disagrees with its typed outcome" ||
      baselineArithmetic->accounting.plannedSeedAttemptSlots != 1 ||
      baselineArithmetic->accounting.seedAttemptSlots != 1 || published != 0)
    fail(__func__, "PathFinder seed overflow changed the owner completion "
                   "outcome or work frontier");
  slot.options = sequentialOptions;

  search.routing.endpointExpansionLimit = u64Max;
  const auto overflowingConfig =
      takeValue(__func__, projectResolvedSpatialPnrConfigView(resolved));
  const auto overflowing =
      generate(overflowingConfig, FrozenSpatialPnrProblemHandle{});
  const auto *internal =
      std::get_if<InternalSpatialPnrGeneration>(&overflowing);
  if (!internal ||
      internal->reason !=
          InternalSpatialPnrGenerationReason::AccountingOverflow ||
      internal->accounting.plannedSeedAttemptSlots != 0 || published != 0)
    fail(__func__, "scratch overflow passed restart admission");

  search.routing.endpointExpansionLimit = 10000;
  search.initializer.seedAttemptCount = 4;
  search.completionGoal = ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  const auto earlyConfig =
      takeValue(__func__, projectResolvedSpatialPnrConfigView(resolved));
  const auto earlyProblem = takeValue(
      __func__, freezeSpatialPnrProblem(dataflow, tech, fabric, timing,
                                        earlyConfig, constraints));
  const auto allowance = spatialSequentialRoutingScratchBound(
      *earlyProblem, slot.options->routing,
      search.routing.endpointExpansionLimit);
  if (!allowance || *allowance == 0)
    fail(__func__, "early seed fixture needs a positive routing allowance");
  SpatialPnrGenerationInputs earlyInputs{
      dataflow, tech, fabric, timing, earlyConfig, constraints, store};
  earlyInputs.preparedActiveProblem = earlyProblem;
  earlyInputs.candidateWorkerCount = 4;
  earlyInputs.observePublication = observe;
  earlyInputs.executionBudget.memoryBytes =
      earlyProblem->statistics().context.retainedBytes + *allowance;
  llvm::errs() << "sequential early seed grant allowance=" << *allowance
               << '\n';
  const auto earlyOutcome = generateSpatialMappings(earlyInputs);
  const auto *early = std::get_if<GeneratedSpatialMappings>(&earlyOutcome);
  if (!early || early->candidates.size() != 1 || published != 1 ||
      early->accounting.seedAttemptSlots != 1 ||
      early->accounting.calibrationProposalSlots != 0 ||
      early->accounting.finalClosureAttempts != 1 ||
      early->accounting.endpointExpansionSlots !=
          successfulWork.endpointExpansions)
    fail(
        __func__,
        "closed restart zero entered calibration or rerouted at final closure");
  const auto verified = takeValue(
      __func__,
      ::loom::mapping::importSpatialMapping(early->candidates.front(), store));
  expectValid(__func__,
              ::loom::mapping::admitSpatialMappingConstraints(
                  dataflow, tech, fabric, constraints, verified.view()));
}

void transactionalSequentialSweep(llvm::StringRef storePath,
                                  llvm::StringRef reportPath) {
  auto buffer = llvm::MemoryBuffer::getFile(reportPath);
  if (!buffer)
    fail(__func__, buffer.getError().message());
  const auto json =
      takeValue(__func__, llvm::json::parse((*buffer)->getBuffer()));
  const auto &report = *json.getAsObject();
  const auto &fabricReport = *report.getArray("fabrics")->front().getAsObject();
  const auto artifactRef = [&](llvm::StringRef hash,
                               ArtifactSchemaDescriptor schema) {
    return ArtifactRootReference{
        schema.identity.str(), schema.version,
        takeValue(__func__, parseArtifactIdentityHex(hash))};
  };
  const ArtifactStore store(storePath);
  const auto dataflow = takeValue(
      __func__, ::dataflow::importCanonicalDataflow(
                    artifactRef(*report.getString("canonical_dataflow"),
                                ::dataflow::canonicalDataflowSchema),
                    store));
  const auto fabric =
      takeValue(__func__, ::loom::fabric::importEntireFabricRoot(
                              artifactRef(*fabricReport.getString("fabric"),
                                          ::loom::fabric::fabricArtifactSchema),
                              store));
  const auto tech = takeValue(
      __func__,
      ::loom::mapping::importTechMapping(
          artifactRef(
              *fabricReport.getArray("candidates")->front().getAsString(),
              ::loom::mapping::mappingArtifactSchema),
          dataflow.view(), fabric.view(), store));
  const auto constraints = takeValue(
      __func__, ::loom::mapping::finalizeEmptySpatialMappingConstraintSet(
                    dataflow.view(), tech.view(), fabric.view(), store));
  const auto config = takeValue(
      __func__, projectResolvedSpatialPnrConfigView(defaultResolvedConfig()));
  const auto problem =
      takeValue(__func__, freezeSpatialPnrProblem(dataflow.view(), tech.view(),
                                                  fabric.view(), config,
                                                  constraints.view()));
  const auto baselineBound = spatialSequentialRoutingScratchBound(
      *problem, SpatialPathFinderRouting{}, u64Max);
  const auto sequentialBound = spatialSequentialRoutingScratchBound(
      *problem, SpatialSequentialRouting{}, 100);
  const auto optionBound =
      takeValue(__func__, detail::boundSpatialAnnealingOptionScratch(*problem));
  if (!baselineBound || *baselineBound != 0 || optionBound != 0 ||
      !sequentialBound || *sequentialBound == 0 ||
      spatialSequentialRoutingScratchBound(*problem, SpatialSequentialRouting{},
                                           u64Max))
    fail(__func__, "sequential scratch bound lost mode or overflow handling");
  auto candidate =
      takeValue(__func__, createCanonicalSpatialCandidate(problem));
  SpatialCandidateScratch candidateScratch;
  expectValid(__func__, candidateScratch.prepare(*problem));

  std::vector<SpatialSequentialRouteRequest> requests;
  for (PnrIndex net = 0; net < problem->transfers().logicalNets().size(); ++net)
    if (!candidate->usesRegisterFifo(net) && candidate->netFullyReady(net))
      requests.push_back(
          {static_cast<PnrIndex>(net), SpatialSequentialWholeNet{}, {}, {}});
  if (requests.size() < 2)
    fail(__func__, "fixture must supply multiple ready external routes");
  std::reverse(requests.begin(), requests.end());
  auto costs = takeValue(__func__, SpatialRouteCostState::create(*candidate));

  std::array<std::uint64_t, pnrWorkKindCount> planned{}, consumed{};
  std::array<PnrWorkCounterRef, pnrWorkKindCount> counters{};
  for (std::size_t kind = 0; kind < counters.size(); ++kind)
    counters[kind] = {&planned[kind], &consumed[kind]};
  const PnrWorkLedgerView ledger(counters);
  constexpr auto endpoint =
      static_cast<unsigned>(PnrWorkKind::EndpointExpansion);
  const auto requireNoNegotiation = [&] {
    for (auto kind : {PnrWorkKind::NegotiationIteration,
                      PnrWorkKind::ConsecutiveNoProgressIteration,
                      PnrWorkKind::NoProgressTrendTransition}) {
      requireEqual(__func__, "planned negotiation work",
                   planned[static_cast<unsigned>(kind)], 0);
      requireEqual(__func__, "consumed negotiation work",
                   consumed[static_cast<unsigned>(kind)], 0);
    }
  };
  constexpr std::uint64_t limit = 10000;
  struct StopState {
    const SpatialCandidateState &candidate;
    PnrIndex firstNet;
    mutable bool sawCanonicalFirstNet = false;
    mutable unsigned queries = 0;
  } stop{*candidate, requests.back().logicalNet};
  SpatialPathFinderRouterScratch interrupted;
  expectValid(__func__,
              interrupted.prepare(
                  *problem, ledger,
                  ExecutionControlView(&stop, [](const void *context) {
                    const auto &state =
                        *static_cast<const StopState *>(context);
                    if (++state.queries != 2)
                      return false;
                    state.sawCanonicalFirstNet =
                        state.candidate.routeTree(state.firstNet).isRouted();
                    return true;
                  })));
  const auto before = candidate->unroutedObligationCount();
  auto interruptedMove =
      takeValue(__func__, candidate->beginMove(candidateScratch));
  auto outcome = interrupted.routeSequentialInMove(interruptedMove, *candidate,
                                                   costs, requests, limit);
  if (outcome)
    fail(__func__, "stop between nets allowed the sweep to finish");
  llvm::handleAllErrors(
      outcome.takeError(), [&](const SpatialPathFinderClosureFailure &failure) {
        if (failure.kind() !=
            SpatialPathFinderClosureFailure::Kind::Interrupted)
          fail(__func__, "stop returned another closure outcome");
      });
  requireEqual(__func__, "boundary stop queries", stop.queries, 2);
  if (!stop.sawCanonicalFirstNet)
    fail(__func__,
         "sweep followed request order instead of canonical net order");
  requireEqual(__func__, "preserved endpoint work", consumed[endpoint],
               interrupted.endpointExpansionCount());
  if (!consumed[endpoint])
    fail(__func__, "interruption did not preserve a completed endpoint search");
  requireEqual(__func__, "rolled-back unrouted obligations",
               candidate->unroutedObligationCount(), before);
  expectValid(__func__, candidate->verify());
  requireNoNegotiation();

  SpatialPathFinderRouterScratch router;
  expectValid(__func__, router.prepare(*problem, ledger));
  const auto route =
      [&](llvm::ArrayRef<SpatialSequentialRouteRequest> requests) {
        auto move = takeValue(__func__, candidate->beginMove(candidateScratch));
        const auto cost =
            takeValue(__func__, router.routeSequentialInMove(
                                    move, *candidate, costs, requests, limit));
        if (!takeValue(__func__, move.close()))
          fail(__func__,
               "sequential sweep did not close the handshake selection");
        expectValid(__func__, move.commit());
        expectValid(__func__, candidate->verify());
        return cost;
      };
  (void)route(requests);
  requireEqual(__func__, "routed obligations",
               candidate->unroutedObligationCount(), 0);
  requireEqual(__func__, "raw route capacity overflow",
               candidate->routeCapacityOveruse(), 0);

  // Rebuild an already routed candidate. The stop between nets observes old
  // trees released together and the first replacement installed. Rollback
  // must restore the previously completed candidate, including its resources.
  struct ReleaseState {
    const SpatialCandidateState &candidate;
    llvm::ArrayRef<SpatialSequentialRouteRequest> requests;
    mutable unsigned queries = 0;
    mutable bool allReleased = false;
    mutable bool firstInstalled = false;
  } release{*candidate, requests};
  expectValid(
      __func__,
      interrupted.prepare(
          *problem, ledger,
          ExecutionControlView(&release, [](const void *context) {
            const auto &state = *static_cast<const ReleaseState *>(context);
            if (++state.queries == 1) {
              state.allReleased =
                  llvm::all_of(state.requests, [&](const auto &request) {
                    return state.candidate.routeTree(request.logicalNet)
                        .isUnrouted();
                  });
              return false;
            }
            state.firstInstalled =
                state.candidate.routeTree(state.requests.back().logicalNet)
                    .isRouted();
            return true;
          })));
  const auto committedUsage = candidate->totalSelectedTraversalClaim();
  auto releaseMove =
      takeValue(__func__, candidate->beginMove(candidateScratch));
  auto stopped = interrupted.routeSequentialInMove(releaseMove, *candidate,
                                                   costs, requests, limit);
  if (stopped || !release.allReleased || !release.firstInstalled)
    fail(__func__,
         "sweep did not release all old routes before installing replacements");
  llvm::handleAllErrors(
      stopped.takeError(), [&](const SpatialPathFinderClosureFailure &failure) {
        if (failure.kind() !=
            SpatialPathFinderClosureFailure::Kind::Interrupted)
          fail(__func__, "rebuild stop returned another outcome");
      });
  requireEqual(__func__, "restored committed traversal claim",
               candidate->totalSelectedTraversalClaim(), committedUsage);
  expectValid(__func__, candidate->verify());

  const auto single = SpatialSequentialRouteRequest{
      requests.back().logicalNet, SpatialSequentialSingleSink{0}, {}, {}};
  const auto selectedArcs = [&] {
    std::vector<PnrIndex> arcs;
    for (const auto &node :
         candidate->routeTree(single.logicalNet).nodeStorage())
      if (node.isActive() && node.parentArc != getInvalidPnrIndex())
        arcs.push_back(node.parentArc);
    llvm::sort(arcs);
    return arcs;
  };
  const auto firstCost = route(single);
  const auto firstArcs = selectedArcs();
  // Advance negotiated prices from the exact committed occupancy before
  // repeating the probe. Sequential costs use the same unpriced branch cost.
  auto priced = takeValue(__func__, SpatialRouteCostState::create(*candidate));
  expectValid(__func__, priced.advancePathFinderIteration());
  auto pricedMove = takeValue(__func__, candidate->beginMove(candidateScratch));
  const auto secondCost =
      takeValue(__func__, router.routeSequentialInMove(pricedMove, *candidate,
                                                       priced, single, limit));
  requireEqual(__func__, "unpriced reroute cost", firstCost, secondCost);
  if (selectedArcs() != firstArcs)
    fail(__func__, "negotiated prices changed the sequential branch ranking");
  pricedMove.rollback();
  expectValid(__func__, candidate->verify());

  const RouteTreeState &tree = candidate->routeTree(single.logicalNet);
  const auto leaf = tree.sinkEndpoint(0);
  if (!leaf || leaf == tree.sourceEndpoint())
    fail(__func__, "fixture must supply a routed subtree");
  (void)route(SpatialSequentialRouteRequest{
      single.logicalNet, SpatialSequentialRootedSubtree{*leaf}, {}, {}});

  auto limitedMove =
      takeValue(__func__, candidate->beginMove(candidateScratch));
  auto limited =
      router.routeSequentialInMove(limitedMove, *candidate, priced, single, 1);
  if (limited)
    fail(__func__, "endpoint work limit allowed a complete branch");
  llvm::handleAllErrors(
      limited.takeError(), [&](const EndpointRouteSearchFailure &failure) {
        if (failure.kind() != EndpointRouteSearchFailureKind::WorkLimit)
          fail(__func__, "sequential sweep lost the endpoint work-limit type");
      });
  expectValid(__func__, candidate->verify());

  auto invalidMove =
      takeValue(__func__, candidate->beginMove(candidateScratch));
  const SpatialSequentialRouteRequest invalidRequest{
      getInvalidPnrIndex(), SpatialSequentialWholeNet{}, {}, {}};
  auto invalidSweep = router.routeSequentialInMove(
      invalidMove, *candidate, priced, invalidRequest, limit);
  if (invalidSweep)
    fail(__func__, "foreign logical net escaped validation");
  llvm::handleAllErrors(
      invalidSweep.takeError(), [&](const EndpointRouteSearchFailure &failure) {
        if (failure.kind() != EndpointRouteSearchFailureKind::Invalid)
          fail(__func__, "foreign logical net lost the internal error type");
      });
  expectValid(__func__, candidate->verify());

  const auto &routing = problem->routing();
  const auto graph = endpointRoutingGraphView(routing.topology());
  const auto singleWithMandatoryTraversal =
      llvm::find_if(requests, [&](const auto &request) {
        const auto &tree = candidate->routeTree(request.logicalNet);
        const auto sink = tree.sinkEndpoint(0);
        return tree.sinkObligationCount() == 1 && sink &&
               graph.reverseAdjacencyOffsets[*sink + 1] -
                       graph.reverseAdjacencyOffsets[*sink] ==
                   1;
      });
  if (singleWithMandatoryTraversal == requests.end())
    fail(__func__, "fixture must supply a sink with a mandatory traversal");
  auto mandatory = *singleWithMandatoryTraversal;
  const auto sink = *candidate->routeTree(mandatory.logicalNet).sinkEndpoint(0);
  const auto finalArc =
      graph.reverseArcOrdinals[graph.reverseAdjacencyOffsets[sink]];
  const auto mandatoryTraversal = graph.arcs[finalArc].traversal;
  mandatory.cut =
      SpatialTraversalRouteCut{mandatory.logicalNet, {}, mandatoryTraversal};
  auto exactCutMove =
      takeValue(__func__, candidate->beginMove(candidateScratch));
  auto exactCut = router.routeSequentialInMove(exactCutMove, *candidate, priced,
                                               mandatory, limit);
  if (exactCut)
    fail(__func__, "exact caller cut still routed the mandatory traversal");
  llvm::handleAllErrors(
      exactCut.takeError(), [&](const EndpointRouteSearchFailure &failure) {
        if (failure.kind() != EndpointRouteSearchFailureKind::Unreachable ||
            failure.rejectedCapacityExtension())
          fail(__func__,
               "the exact caller cut lost its fixed-constraint proof");
      });
  expectValid(__func__, candidate->verify());

  const auto normalized = takeValue(
      __func__, ::loom::fabric::projectNormalizedFabricPhysicalTimingProfile(
                    fabric.view()));
  sequentialRestartCompletion(dataflow.view(), tech.view(), fabric.view(),
                              normalized, constraints.view(), store);
  std::vector<::loom::fabric::FabricTraversalPhysicalTiming> expensive(
      normalized.traversals().begin(), normalized.traversals().end());
  for (auto &traversal : expensive)
    traversal.delayQuanta = maxFiniteRouteCost / routeCostScale + 1;
  const auto timing =
      takeValue(__func__, ::loom::fabric::createFabricPhysicalTimingProfile(
                              fabric.view(),
                              ::loom::fabric::FabricPhysicalTimingProfileKind::
                                  TargetCharacterization,
                              "routing fixture", "routing fixture",
                              "routing fixture", 1, expensive));
  const auto costlyProblem =
      takeValue(__func__, freezeSpatialPnrProblem(dataflow.view(), tech.view(),
                                                  fabric.view(), timing, config,
                                                  constraints.view()));
  auto costly =
      takeValue(__func__, createCanonicalSpatialCandidate(costlyProblem));
  auto costlyPrices =
      takeValue(__func__, SpatialRouteCostState::create(*costly));
  SpatialCandidateScratch costlyScratch;
  expectValid(__func__, costlyScratch.prepare(*costlyProblem));
  SpatialPathFinderRouterScratch costlyRouter;
  expectValid(__func__, costlyRouter.prepare(*costlyProblem));
  auto costlyMove = takeValue(__func__, costly->beginMove(costlyScratch));
  auto finiteRange = costlyRouter.routeSequentialInMove(
      costlyMove, *costly, costlyPrices, *singleWithMandatoryTraversal, limit);
  if (finiteRange)
    fail(__func__, "nonrepresentable physical timing still routed");
  llvm::handleAllErrors(
      finiteRange.takeError(),
      [&](const SpatialPathFinderClosureFailure &failure) {
        if (failure.kind() !=
                SpatialPathFinderClosureFailure::Kind::NonClosure ||
            !llvm::StringRef(failure.message())
                 .contains("finite route-cost range"))
          fail(__func__,
               "finite cost range was treated as fixed unreachability");
      });
  expectValid(__func__, costly->verify());

  SpatialNetRouterScratch netRouter;
  expectValid(__func__, netRouter.prepare(*problem));
  bool observedCapacityRejection = false;
  for (const auto &request : requests) {
    if (llvm::all_of(candidate->logicalNetRouteClaimBits(request.logicalNet),
                     [](std::uint64_t word) { return word == 0; }))
      continue;
    std::vector<std::uint64_t> occupied;
    for (const auto &dimension : problem->resources().capacityDimensions())
      occupied.push_back(dimension.capacity);
    expectValid(__func__, netRouter.beginConstraintSweep(request.logicalNet));
    auto occupiedMove =
        takeValue(__func__, candidate->beginMove(candidateScratch));
    std::vector<PnrIndex> released;
    expectValid(__func__, netRouter.releaseSequentialRoute(
                              occupiedMove, *candidate, request.logicalNet,
                              SpatialSequentialWholeNet{}, released));
    auto capacityBlocked = netRouter.routeSequentialReleased(
        occupiedMove, *candidate, priced, request.logicalNet, released,
        occupied, limit);
    occupiedMove.rollback();
    expectValid(__func__, candidate->verify());
    if (capacityBlocked)
      continue;
    llvm::handleAllErrors(
        capacityBlocked.takeError(),
        [&](const SpatialPathFinderClosureFailure &failure) {
          if (failure.kind() !=
                  SpatialPathFinderClosureFailure::Kind::NonClosure ||
              !llvm::StringRef(failure.message()).contains("residual capacity"))
            fail(__func__, "net router claimed fixed infeasibility after a "
                           "capacity rejection");
        });
    observedCapacityRejection = true;
    break;
  }
  if (!observedCapacityRejection)
    fail(__func__, "fixture must supply a route that consumes frozen capacity");

  const auto multicast = llvm::find_if(requests, [&](const auto &request) {
    return candidate->routeTree(request.logicalNet).sinkObligationCount() > 1;
  });
  if (multicast == requests.end())
    fail(__func__, "fixture must supply a multicast logical net");
  {
    const auto &tree = candidate->routeTree(multicast->logicalNet);
    std::vector<PnrIndex> privateTraversal;
    tree.visitPrivateSinkTraversals(
        1, [&](PnrIndex traversal) { privateTraversal.push_back(traversal); });
    if (privateTraversal.empty())
      fail(__func__, "multicast fixture must supply a private sibling");
    const SpatialSequentialRouteRequest retainedCut{
        multicast->logicalNet,
        SpatialSequentialSingleSink{0},
        SpatialTraversalRouteCut{
            multicast->logicalNet, {}, privateTraversal.front()},
        {}};
    auto retainedMove =
        takeValue(__func__, candidate->beginMove(candidateScratch));
    auto retained = router.routeSequentialInMove(retainedMove, *candidate,
                                                 priced, retainedCut, limit);
    if (retained)
      fail(__func__,
           "partial sweep left the net-wide cut in a retained branch");
    llvm::handleAllErrors(
        retained.takeError(),
        [&](const SpatialPathFinderClosureFailure &failure) {
          if (failure.kind() !=
                  SpatialPathFinderClosureFailure::Kind::NonClosure ||
              !llvm::StringRef(failure.message())
                   .contains("retained route branch"))
            fail(__func__, "partial sweep lost the retained cut non-closure");
        });
    expectValid(__func__, candidate->verify());
    (void)route(SpatialSequentialRouteRequest{
        multicast->logicalNet, SpatialSequentialSingleSink{0}, {}, {}});

    const auto pathToSibling = [&] {
      std::vector<PnrIndex> arcs;
      for (auto node = tree.sinkNode(1); node;
           node = tree.parentNodeSlot(*node)) {
        const PnrIndex arc = tree.node(*node).parentArc;
        if (arc != getInvalidPnrIndex())
          arcs.push_back(arc);
      }
      return arcs;
    };
    const auto siblingArcs = pathToSibling();
    const auto root = tree.sinkEndpoint(0);
    if (!root || siblingArcs.empty())
      fail(__func__, "multicast fixture must supply two selected branches");
    struct SubtreeRelease {
      const RouteTreeState &tree;
      mutable bool retainedSibling = false;
    } release{tree};
    SpatialPathFinderRouterScratch subtreeRouter;
    expectValid(__func__,
                subtreeRouter.prepare(
                    *problem, ledger,
                    ExecutionControlView(&release, [](const void *context) {
                      const auto &state =
                          *static_cast<const SubtreeRelease *>(context);
                      state.retainedSibling =
                          !state.tree.sinkEndpoint(0) &&
                          state.tree.sinkEndpoint(1).has_value();
                      return false;
                    })));
    const SpatialSequentialRouteRequest subtree{
        multicast->logicalNet, SpatialSequentialRootedSubtree{*root}, {}, {}};
    auto subtreeMove =
        takeValue(__func__, candidate->beginMove(candidateScratch));
    (void)takeValue(__func__,
                    subtreeRouter.routeSequentialInMove(subtreeMove, *candidate,
                                                        costs, subtree, limit));
    if (!release.retainedSibling || pathToSibling() != siblingArcs)
      fail(__func__, "rooted rebuild did not preserve its multicast sibling");
    expectValid(__func__, subtreeMove.commit());
    expectValid(__func__, candidate->verify());
  }

  {
    const auto net = multicast->logicalNet;
    const auto &tree = candidate->routeTree(net);
    std::optional<PnrIndex> dependent;
    const auto &spec = problem->transfers().logicalNets()[net];
    for (PnrIndex sink = 0; sink < tree.sinkObligationCount(); ++sink) {
      const auto dependencies = takeValue(
          __func__, spatialSinkProgressDependencies(*problem, net, sink));
      for (const auto &requirement : dependencies)
        if (std::holds_alternative<FrozenSpatialExternalSinkPrerequisite>(
                requirement)) {
          dependent = sink;
        }
    }
    if (!dependent)
      fail(__func__, "multicast fixture lost its external progress dependency");
    const auto local = takeValue(
        __func__,
        spatialTerminalProvidesLocalProgressBoundary(
            *candidate,
            problem->transfers()
                .logicalNetSinkBindings()[spec.sinkOffset + *dependent]));
    const auto endpoint = *tree.sinkEndpoint(*dependent);
    const auto incoming = graph.reverseAdjacencyOffsets[endpoint];
    if (graph.reverseAdjacencyOffsets[endpoint + 1] != incoming + 1)
      fail(__func__, "dependent multicast sink has no mandatory traversal");
    const auto arc = graph.reverseArcOrdinals[incoming];
    auto request = *multicast;
    request.cut =
        SpatialTraversalRouteCut{net, dependent, graph.arcs[arc].traversal};
    auto progressMove =
        takeValue(__func__, candidate->beginMove(candidateScratch));
    auto result = router.routeSequentialInMove(progressMove, *candidate, priced,
                                               request, limit);
    if (result)
      fail(__func__,
           "net router routed the dependent sink past a mandatory cut");
    if (local)
      fail(__func__,
           "fixture requires a dependency with no local progress boundary");
    llvm::handleAllErrors(
        result.takeError(),
        [&](const SpatialPathFinderClosureFailure &failure) {
          if (failure.kind() !=
                  SpatialPathFinderClosureFailure::Kind::NonClosure ||
              !llvm::StringRef(failure.message()).contains("partial RouteTree"))
            fail(__func__, "stranding a progress-dependent sibling lost "
                           "partial-tree evidence");
        });
    expectValid(__func__, candidate->verify());
  }

  std::vector<PnrIndex> omitted(problem->routing().traversals().size());
  std::iota(omitted.begin(), omitted.end(), PnrIndex{0});
  auto blocked = requests.back();
  blocked.omittedTraversals = omitted;
  auto rejectedMove =
      takeValue(__func__, candidate->beginMove(candidateScratch));
  auto rejected = router.routeSequentialInMove(rejectedMove, *candidate, priced,
                                               blocked, limit);
  if (rejected)
    fail(__func__, "temporary omissions did not exhaust the route");
  llvm::handleAllErrors(
      rejected.takeError(),
      [&](const SpatialPathFinderClosureFailure &failure) {
        if (failure.kind() != SpatialPathFinderClosureFailure::Kind::NonClosure)
          fail(__func__,
               "temporary omissions supplied fixed-constraint evidence");
      });
  expectValid(__func__, candidate->verify());
  (void)route(single);
  requireNoNegotiation();
  requireEqual(__func__, "completed endpoint work", planned[endpoint],
               consumed[endpoint]);
}

void sequentialCloseComparesOwnerFacts() {
  using namespace loom::pnr::detail;
  using Origin = SpatialTagContinuityOriginKind;
  const SpatialTagVertexRef swept{0, Origin::RouteSource, 2};
  const SpatialTagVertexRef peer{1, Origin::BoundaryPoint, 3};
  const SpatialTagVertexRef replacement{1, Origin::BoundaryPoint, 4};
  SequentialRoutingFacts baseline;
  baseline.tags.domains = {{2, 0, {0, 1}, {{swept, 0, {}}, {peer, 0, {}}}},
                           {0, 2, {0}, {}},
                           {0, 0, {2}, {}}};
  baseline.tags.unassigned.insert(swept);
  const PnrIndex relationMembers[] = {0, 1};
  baseline.routeConstraints.relations = {{relationMembers, false, false}};
  baseline.routeConstraints.traversals.operands = {{0, {4}}, {1, {4}}};
  baseline.cyclicComponents = {{{0, 1}, true}};
  baseline.cyclicRouteTraversals = {{0, {2}}, {1, {4}}};

  auto unrelated = baseline;
  // Tag recoloring does not change an existing conflict's identity.
  unrelated.tags.domains[0].taggedVertices[0].tagGroup = 2;
  unrelated.tags.domains[0].taggedVertices[1].tagGroup = 2;
  unrelated.tags.domains[2].residentOveruse = 1;
  unrelated.tags.unassigned.insert({2, Origin::BoundaryPoint, 4});
  unrelated.cyclicComponents.push_back({{2, 3}, false});
  expectValid(__func__, baseline.rejectNewViolations(unrelated, {0}));

  const auto rejects = [&](const SequentialRoutingFacts &staged) {
    auto error = baseline.rejectNewViolations(staged, {0});
    if (!error)
      fail(__func__, "close omitted a new swept owner fact");
    llvm::handleAllErrors(
        std::move(error), [&](const SpatialPathFinderClosureFailure &failure) {
          if (failure.kind() !=
              SpatialPathFinderClosureFailure::Kind::NonClosure)
            fail(__func__,
                 "new swept owner fact returned another close outcome");
        });
  };
  auto shifted = baseline;
  --shifted.tags.domains[0].residentOveruse;
  ++shifted.tags.domains[1].residentOveruse;
  rejects(shifted);
  shifted = baseline;
  --shifted.tags.domains[1].packedRowOveruse;
  ++shifted.tags.domains[0].packedRowOveruse;
  rejects(shifted);
  shifted = baseline;
  shifted.tags.domains[0].taggedVertices[1].vertex = replacement;
  rejects(shifted);
  shifted = baseline;
  shifted.tags.unassigned.clear();
  shifted.tags.unassigned.insert({0, Origin::BoundaryPoint, 4});
  rejects(shifted);
  shifted = baseline;
  shifted.routeConstraints.traversals.operands = {{0, {8}}, {1, {8}}};
  rejects(shifted);
  shifted = baseline;
  shifted.cyclicComponents[0].arcs = {0, 2};
  rejects(shifted);
  shifted = baseline;
  shifted.cyclicComponents[0].introducesSelectedRoute = true;
  rejects(shifted);

  auto equal = baseline.routeConstraints;
  equal.relations[0].equal = true;
  equal.traversals.operands = {{0, {4}}, {1, {0}}};
  auto reversed = equal;
  reversed.traversals.operands = {{0, {0}}, {1, {4}}};
  if (!equal.introducesViolation(reversed, {0}))
    fail(__func__, "an Equal violation lost the side selecting its operand");
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 3) {
    transactionalSequentialSweep(argv[1], argv[2]);
    return 0;
  }
  routeCostInfinityBoundary();
  deterministicRounding();
  signedOverflowBoundaries();
  pathFinderCostVectors();
  pathFinderPressureUpdates();
  dualDirectionVectors();
  dualStepScheduleContract();
  publicValidationBoundary();
  dualPriceUpdateVectors();
  sequentialCloseComparesOwnerFacts();
  return 0;
}
