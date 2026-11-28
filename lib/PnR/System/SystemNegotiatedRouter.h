#ifndef LOOM_LIB_PNR_SYSTEM_SYSTEMNEGOTIATEDROUTER_H
#define LOOM_LIB_PNR_SYSTEM_SYSTEMNEGOTIATEDROUTER_H

#include "SystemServiceRouter.h"

#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>

namespace loom::pnr::detail {

enum class SystemRoutingClosureRequirement : std::uint8_t {
  PolicyAdmittedTemporary,
  Strict,
};

llvm::Expected<CanonicalSystemServiceRoutes> negotiateSystemServiceRoutes(
    const FrozenSystemPnrProblem &problem,
    llvm::ArrayRef<PnrIndex> threadChoices,
    llvm::ArrayRef<PnrIndex> graphChoices,
    llvm::ArrayRef<SystemInstructionResourceUseSelection>
        instructionResourceUses,
    llvm::ArrayRef<SystemServiceResourceUseSelection> serviceResourceUses,
    std::uint64_t &endpointExpansions, std::uint64_t &negotiationIterations,
    llvm::ArrayRef<PnrIndex> reroutedLegs = {},
    std::optional<SystemServiceRoutesView> priorRoutes = std::nullopt,
    std::optional<SystemServiceRouteTraversalExclusion> exclusion =
        std::nullopt,
    std::optional<SystemServiceRouteRepairRegion> repairRegion = std::nullopt,
    SystemRoutingClosureRequirement closureRequirement =
        SystemRoutingClosureRequirement::PolicyAdmittedTemporary,
    std::optional<SystemRoutingReopenWitness> *reopenWitness = nullptr,
    PnrWorkLedgerView workLedger = {});

} // namespace loom::pnr::detail

#endif // LOOM_LIB_PNR_SYSTEM_SYSTEMNEGOTIATEDROUTER_H
