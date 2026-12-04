#include "PnR/SpatialExactRepair.h"

#include "Common/MappingDebugLog.h"
#include "SpatialExactRepairInternal.h"
#include "SpatialRuntimeCounterexampleRepairModel.h"
#include "SpatialTransportWitness.h"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

using namespace loom;
using namespace loom::pnr;

using loom::pnr::detail::firstSpatialTransportWitness;
using loom::pnr::detail::repairResult;
using loom::pnr::detail::SpatialTransportWitness;

llvm::Expected<SpatialExactRepairResult>
SpatialExactRepairScratch::repairTransportClosure(
    SpatialCandidateState &candidate, std::uint64_t restartOrdinal,
    std::uint64_t solverCallLimit, std::uint64_t routeExpansionLimit,
    std::int32_t solverSeed,
    std::optional<PnrIndex> runtimeCounterexampleClause,
    llvm::ArrayRef<PnrIndex> preferredBindingDecisions) {
  std::uint64_t maximumRegionDecisionCount = 0;
  std::uint64_t totalSolverCalls = 0;
  std::uint64_t totalLogicalSolverCalls = 0;
  std::uint64_t totalEndpointExpansions = 0;
  std::uint64_t totalNegotiationIterations = 0;

  const auto accumulate = [](std::uint64_t value, std::uint64_t &total) {
    if (value > std::numeric_limits<std::uint64_t>::max() - total)
      return false;
    total += value;
    return true;
  };

  llvm::Expected<std::optional<SpatialTransportWitness>> primaryWitness =
      runtimeCounterexampleClause
          ? llvm::Expected<std::optional<SpatialTransportWitness>>(
                SpatialTransportWitness{
                    ResolvedPnrViolationKind::RuntimeCounterexampleViolation,
                    *runtimeCounterexampleClause})
          : firstSpatialTransportWitness(candidate);
  if (!primaryWitness)
    return primaryWitness.takeError();
  if (!*primaryWitness)
    return repairResult(
        SpatialExactRepairResultKind::InternalError, 0, 0, 0,
        "transport repair could not locate its primary witness");

  std::vector<detail::SpatialRuntimeCounterexampleBreaker> runtimeBreakers;
  if ((*primaryWitness)->kind ==
      ResolvedPnrViolationKind::RuntimeCounterexampleViolation) {
    auto derived = detail::enumerateSpatialRuntimeCounterexampleBreakers(
        candidate, (*primaryWitness)->ordinal, preferredBindingDecisions);
    if (!derived)
      return derived.takeError();
    runtimeBreakers = std::move(*derived);
    if (runtimeBreakers.empty())
      return repairResult(
          SpatialExactRepairResultKind::ProofNotEstablished, 0, 0, 0,
          "runtime-counterexample clause has no finite breaker");
  }

  const std::size_t branchCount =
      runtimeBreakers.empty() ? 1 : runtimeBreakers.size();
  std::uint64_t lastActionCount = 0;
  bool sawIncompleteBreakerRouting = false;
  bool sawIncompleteExactProof = false;
  bool sawOversizedRegion = false;
  for (std::size_t branch = 0; branch < branchCount; ++branch) {
    if (executionControl_.stopRequested())
      return repairResult(SpatialExactRepairResultKind::TimedOut,
                          maximumRegionDecisionCount, totalSolverCalls,
                          lastActionCount,
                          "runtime-counterexample repair reached its deadline "
                          "between finite breaker branches",
                          totalEndpointExpansions, totalNegotiationIterations,
                          totalLogicalSolverCalls);
    const detail::SpatialRuntimeCounterexampleBreaker *runtimeBreaker =
        runtimeBreakers.empty() ? nullptr : &runtimeBreakers[branch];
    if (runtimeBreaker &&
        runtimeBreaker->kind ==
            detail::SpatialRuntimeCounterexampleBreakerKind::MappingIdentity) {
      // Monotone expansion accounting is local to one owner region. The
      // invocation ledger still accounts for every branch's actual work.
      accountedRegionDecisionCount_ = 0;
      pendingRegionDecisionCount_ = 0;
      std::fill(accountedRegionDecisions_.begin(),
                accountedRegionDecisions_.end(), 0);
      std::fill(accountedRegionNets_.begin(), accountedRegionNets_.end(), 0);
    }
    std::vector<SpatialFixedTerminalCutCertificate> certificates;
    std::vector<PnrIndex> handshakeCycleNets;
    const std::uint64_t branchStartLogicalSolverCalls = totalLogicalSolverCalls;
    const std::uint64_t remainingBranches = branchCount - branch;
    const std::uint64_t remainingGlobalCalls =
        solverCallLimit - totalLogicalSolverCalls;
    const std::uint64_t branchSolverCallLimit =
        runtimeBreaker ? std::max<std::uint64_t>(1, remainingGlobalCalls /
                                                        remainingBranches)
                       : remainingGlobalCalls;
    bool requiresRegionExpansion = false;
    while (totalLogicalSolverCalls - branchStartLogicalSolverCalls <
           branchSolverCallLimit) {
      if (executionControl_.stopRequested())
        return repairResult(
            SpatialExactRepairResultKind::TimedOut, maximumRegionDecisionCount,
            totalSolverCalls, lastActionCount,
            "runtime-counterexample repair reached its deadline "
            "between exact assignments",
            totalEndpointExpansions, totalNegotiationIterations,
            totalLogicalSolverCalls);
      // Each region attempt and finite breaker branch draws on the same
      // invocation-wide remaining route-expansion budget.
      if (totalEndpointExpansions >= routeExpansionLimit)
        return repairResult(
            SpatialExactRepairResultKind::RouteExpansionBudgetExhausted,
            maximumRegionDecisionCount, totalSolverCalls, lastActionCount,
            "route exact repair reached its restart route-expansion budget "
            "before another repair region",
            totalEndpointExpansions, totalNegotiationIterations,
            totalLogicalSolverCalls);
      const std::size_t certificateCountBefore = certificates.size();
      const std::size_t handshakeCycleNetCountBefore =
          handshakeCycleNets.size();
      auto attempt = repairTransportClosureRegion(
          candidate, restartOrdinal,
          branchSolverCallLimit -
              (totalLogicalSolverCalls - branchStartLogicalSolverCalls),
          routeExpansionLimit - totalEndpointExpansions, solverSeed,
          certificates, handshakeCycleNets, requiresRegionExpansion,
          runtimeBreaker);
      if (!attempt)
        return attempt.takeError();
      lastActionCount = attempt->actionCount;
      maximumRegionDecisionCount =
          std::max(maximumRegionDecisionCount, attempt->regionDecisions);
      if (!accumulate(attempt->solverCalls, totalSolverCalls) ||
          !accumulate(attempt->logicalSolverCalls, totalLogicalSolverCalls) ||
          !accumulate(attempt->endpointExpansions, totalEndpointExpansions) ||
          !accumulate(attempt->negotiationIterations,
                      totalNegotiationIterations))
        return repairResult(SpatialExactRepairResultKind::InternalError,
                            maximumRegionDecisionCount, totalSolverCalls,
                            attempt->actionCount,
                            "expanded route repair work accounting overflows",
                            totalEndpointExpansions, totalNegotiationIterations,
                            totalLogicalSolverCalls);

      if (attempt->kind == SpatialExactRepairResultKind::UnknownBudgetExhausted)
        loom::mapping_debug::emit(
            loom::mapping_debug::Level::Summary,
            loom::mapping_debug::Stage::SpatialPnr,
            loom::mapping_debug::Event::MappingFailure,
            [&](llvm::json::Object &fields) {
              fields["failure_scope"] = "route_exact_repair";
              fields["restart"] = restartOrdinal;
              fields["solver_seed"] = solverSeed;
              fields["branch"] = branch;
              fields["branch_max_solver_calls"] = branchSolverCallLimit;
              fields["solver_calls"] = totalSolverCalls;
              fields["logical_solver_calls"] = totalLogicalSolverCalls;
              fields["max_solver_calls"] = solverCallLimit;
              fields["diagnostic"] = attempt->detail;
            });

      if (requiresRegionExpansion) {
        const bool certificatesExpanded =
            learnedCutCertificates_.size() > certificateCountBefore;
        const bool handshakeCycleExpanded =
            handshakeCycleNets.size() > handshakeCycleNetCountBefore;
        if (!certificatesExpanded && !handshakeCycleExpanded)
          return repairResult(
              SpatialExactRepairResultKind::InternalError,
              maximumRegionDecisionCount, totalSolverCalls,
              attempt->actionCount,
              "route witness cannot expand its bounded repair region",
              totalEndpointExpansions, totalNegotiationIterations,
              totalLogicalSolverCalls);
        certificates = learnedCutCertificates_;
        continue;
      }

      if (runtimeBreaker &&
          runtimeBreaker->kind ==
              detail::SpatialRuntimeCounterexampleBreakerKind::
                  MappingIdentity &&
          attempt->kind == SpatialExactRepairResultKind::RegionTooLarge) {
        sawOversizedRegion = true;
        break;
      }
      if (runtimeBreaker &&
          attempt->kind ==
              SpatialExactRepairResultKind::RegionInfeasibleUnderFixedBoundary)
        break;
      if (runtimeBreaker &&
          attempt->kind == SpatialExactRepairResultKind::RoutingIncomplete) {
        sawIncompleteBreakerRouting = true;
        break;
      }
      if (runtimeBreaker &&
          attempt->kind ==
              SpatialExactRepairResultKind::UnknownBudgetExhausted) {
        sawIncompleteExactProof = true;
        break;
      }
      attempt->regionDecisions = maximumRegionDecisionCount;
      attempt->solverCalls = totalSolverCalls;
      attempt->logicalSolverCalls = totalLogicalSolverCalls;
      attempt->endpointExpansions = totalEndpointExpansions;
      attempt->negotiationIterations = totalNegotiationIterations;
      return std::move(*attempt);
    }

    sawIncompleteExactProof |= requiresRegionExpansion;
    if (totalLogicalSolverCalls >= solverCallLimit && branch + 1 < branchCount)
      return repairResult(
          SpatialExactRepairResultKind::UnknownBudgetExhausted,
          maximumRegionDecisionCount, totalSolverCalls, lastActionCount,
          "runtime-counterexample repair exhausted its shared solver-call "
          "budget before every finite breaker branch was decided",
          totalEndpointExpansions, totalNegotiationIterations,
          totalLogicalSolverCalls);
  }

  if (!runtimeBreakers.empty())
    if (sawIncompleteExactProof)
      return repairResult(
          SpatialExactRepairResultKind::UnknownBudgetExhausted,
          maximumRegionDecisionCount, totalSolverCalls, lastActionCount,
          "no finite runtime-counterexample breaker repaired the candidate, "
          "and at least one branch did not complete its bounded exact proof",
          totalEndpointExpansions, totalNegotiationIterations,
          totalLogicalSolverCalls);
  if (!runtimeBreakers.empty())
    if (sawIncompleteBreakerRouting)
      return repairResult(
          SpatialExactRepairResultKind::RoutingIncomplete,
          maximumRegionDecisionCount, totalSolverCalls, lastActionCount,
          "no finite runtime-counterexample breaker repaired the candidate, "
          "and at least one branch had incomplete negotiated routing",
          totalEndpointExpansions, totalNegotiationIterations,
          totalLogicalSolverCalls);
  if (sawOversizedRegion)
    return repairResult(
        SpatialExactRepairResultKind::RegionTooLarge,
        maximumRegionDecisionCount, totalSolverCalls, lastActionCount,
        "no owner region repaired the candidate and at least one dependency "
        "closure exceeded the unchanged region limit",
        totalEndpointExpansions, totalNegotiationIterations,
        totalLogicalSolverCalls);
  if (!runtimeBreakers.empty())
    return repairResult(
        SpatialExactRepairResultKind::RegionInfeasibleUnderFixedBoundary,
        maximumRegionDecisionCount, totalSolverCalls, lastActionCount,
        "every finite runtime-counterexample breaker is infeasible under the "
        "fixed region boundary",
        totalEndpointExpansions, totalNegotiationIterations,
        totalLogicalSolverCalls);

  return repairResult(
      SpatialExactRepairResultKind::UnknownBudgetExhausted,
      maximumRegionDecisionCount, totalSolverCalls, 0,
      "route exact repair exhausted its solver-call budget before "
      "closing a certificate-expanded region",
      totalEndpointExpansions, totalNegotiationIterations,
      totalLogicalSolverCalls);
}
