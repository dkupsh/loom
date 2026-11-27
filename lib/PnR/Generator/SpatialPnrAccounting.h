#ifndef LOOM_PNR_GENERATOR_SPATIALPNRACCOUNTING_H
#define LOOM_PNR_GENERATOR_SPATIALPNRACCOUNTING_H

#include "PnR/SpatialPnrWorkLedger.h"

namespace loom::pnr {

struct SpatialPnrGenerationAccounting;

namespace detail {

llvm::Error checkedSpatialPnrAdd(std::uint64_t amount, std::uint64_t &target,
                                 llvm::StringRef subject);

SpatialPnrWorkLedgerView
canonicalSpatialWorkLedger(SpatialPnrGenerationAccounting &accounting);

} // namespace detail
} // namespace loom::pnr

#endif // LOOM_PNR_GENERATOR_SPATIALPNRACCOUNTING_H
