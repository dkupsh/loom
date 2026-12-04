#ifndef LOOM_DSE_SPATIALPNRCONFIG_H
#define LOOM_DSE_SPATIALPNRCONFIG_H

#include "DSE/CandidateGenerator.h"
#include "PnR/PnrConfig.h"

namespace loom::dse {

/// Validates a profile at the point its Spatial view is selected for DSE.
llvm::Error validateDseSpatialPnrProjection(const ResolvedConfig &config);

llvm::Expected<pnr::ResolvedPnrConfigView>
projectDseSpatialPnrConfigView(const ResolvedConfig &config);
llvm::Expected<pnr::ResolvedPnrConfigView>
adoptDseSpatialPnrConfigView(llvm::ArrayRef<std::uint8_t> bytes,
                             const ComponentViewDigest &digest);

ResolvedDseConfigViewContract dseSpatialPnrConfigViewContract();

} // namespace loom::dse

#endif // LOOM_DSE_SPATIALPNRCONFIG_H
