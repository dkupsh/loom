#ifndef LOOM_PNR_SPATIALLOCALTRANSFERADOPTION_H
#define LOOM_PNR_SPATIALLOCALTRANSFERADOPTION_H

#include "PnR/SpatialActionDomain.h"
#include "PnR/SpatialActionExecutor.h"

namespace loom::pnr {

struct SpatialLocalTransferAdoptionStatistics final {
  std::uint64_t plannedProbes = 0;
  std::uint64_t probes = 0;
  std::uint64_t adopted = 0;
  std::uint64_t relocated = 0;
  bool interrupted = false;
};

/// Adopts admitted RegFIFO pairings at handoff. The first pass can relocate
/// one endpoint. If it does, a second pass considers only resident pairings.
class SpatialLocalTransferAdoptionScratch final {
public:
  llvm::Error run(SpatialCandidateState &candidate,
                  std::uint64_t restartOrdinal,
                  SpatialLocalTransferAdoptionStatistics &statistics,
                  SpatialActionExecutorScratch &actionExecutor,
                  ExecutionControlView executionControl = {},
                  SpatialPnrWorkLedgerView workLedger = {});

  std::size_t retainedStorageBytes() const;

private:
  SpatialActionDomainScratch actionDomain_;
  std::vector<SpatialLocalTransferAdoption> adoptionAlternatives_;
};

} // namespace loom::pnr

#endif // LOOM_PNR_SPATIALLOCALTRANSFERADOPTION_H
