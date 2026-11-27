#ifndef LOOM_PNR_CORRECTIONENVIRONMENTINTERNAL_H
#define LOOM_PNR_CORRECTIONENVIRONMENTINTERNAL_H

#include "PnR/CorrectionEnvironment.h"

namespace loom::pnr::correction_detail {

inline llvm::Error fail(CorrectionEnvironmentFailure kind,
                        const llvm::Twine &diagnostic) {
  return llvm::make_error<CorrectionEnvironmentError>(kind, diagnostic.str());
}

inline llvm::Error ownerError(InternalSpatialPnrGenerationReason owner,
                              llvm::Error error) {
  return llvm::make_error<CorrectionEnvironmentError>(
      CorrectionEnvironmentFailure::OwnerInternal,
      llvm::toString(std::move(error)), owner);
}

llvm::Expected<ResolvedPnrConfigView>
adoptCounterpart(const ResolvedCorrectionEnvironmentView &view,
                 CorrectionConfigBytes counterpart);
bool validCounterpart(const ResolvedCorrectionEnvironmentView &view,
                      const ResolvedPnrConfigView &counterpart);

inline std::uint32_t restartOrdinal(const CorrectionRootRecipe &recipe) {
  return std::visit([](const auto &value) { return value.restartOrdinal; },
                    recipe);
}

struct RootWork final {
  std::array<std::uint64_t, spatialPnrWorkKindCount> planned{};
  std::array<std::uint64_t, spatialPnrWorkKindCount> consumed{};

  SpatialPnrWorkLedgerView ledger() {
    std::array<SpatialPnrWorkCounterRef, spatialPnrWorkKindCount> counters{};
    for (std::size_t i = 0; i != counters.size(); ++i)
      counters[i] = {&planned[i], &consumed[i]};
    return SpatialPnrWorkLedgerView(counters);
  }
};

struct ResolvedAssignmentBinding final {
  PnrIndex realization;
  PnrIndex value;
  PnrIndex domainSize;
  SpatialRealizationBindingAction action;
  CorrectionAssignmentBinding key;
};

llvm::Expected<std::vector<ResolvedAssignmentBinding>>
resolveAssignment(const FrozenSpatialPnrProblem &problem,
                  const CorrectionAssignment &assignment);
llvm::Error applyAssignment(SpatialCandidateState &candidate,
                            SpatialActionExecutorScratch &executor,
                            llvm::ArrayRef<ResolvedAssignmentBinding> bindings);
llvm::Expected<CorrectionRootFacts>
rootFacts(const SpatialCandidateState &candidate, std::size_t anchors,
          const RootWork &work);
llvm::Expected<CorrectionViolationCounts>
projectViolations(const SpatialCandidateState &candidate);
llvm::Expected<std::vector<dse::ObjectiveWideValue>>
weightedLevels(const MappingObjectiveProgram &program,
               const dse::ObjectiveVector &objective,
               llvm::ArrayRef<std::uint32_t> ordinals);

} // namespace loom::pnr::correction_detail

#endif
