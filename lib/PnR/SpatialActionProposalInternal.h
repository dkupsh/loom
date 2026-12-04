#ifndef LOOM_LIB_PNR_SPATIALACTIONPROPOSALINTERNAL_H
#define LOOM_LIB_PNR_SPATIALACTIONPROPOSALINTERNAL_H

#include "PnR/SpatialAction.h"

namespace loom::pnr::detail {

enum class SpatialActionProposalClass : std::uint8_t {
  Realization,
  Transport,
  Resource,
};

/// Selects among live, positive-weight classes in their canonical order.
llvm::Expected<std::optional<SpatialActionProposalClass>>
selectSpatialActionClass(const ResolvedPnrActionProposalPolicy &policy,
                         SpatialActionProposalDomain domain,
                         bool hasRealizations,
                         DeterministicPnrRandomStream &stream);

/// Draws an anchor and one of its choices. An empty class draws nothing.
llvm::Expected<std::optional<std::size_t>>
selectSpatialActionChoice(llvm::ArrayRef<SpatialActionChoiceRange> anchors,
                          DeterministicPnrRandomStream &stream);

llvm::Expected<std::optional<SpatialMappingAction>>
proposeCanonicalSpatialAction(const ResolvedPnrActionProposalPolicy &policy,
                              SpatialActionProposalDomain domain,
                              DeterministicPnrRandomStream &proposalStream);

} // namespace loom::pnr::detail

#endif // LOOM_LIB_PNR_SPATIALACTIONPROPOSALINTERNAL_H
