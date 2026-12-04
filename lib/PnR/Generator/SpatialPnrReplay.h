#ifndef LOOM_PNR_GENERATOR_SPATIALPNRREPLAY_H
#define LOOM_PNR_GENERATOR_SPATIALPNRREPLAY_H

#include "PnR/SpatialPnrGenerator.h"

namespace loom::pnr::detail {

std::optional<InternalSpatialPnrGeneration>
checkSpatialPnrReplayInvocation(const SpatialPnrGenerationInputs &inputs);

class SpatialPnrReplayPublications final {
public:
  explicit SpatialPnrReplayPublications(
      const SpatialPnrGenerationInputs &inputs)
      : observer_(inputs.observePublication),
        buffer_(inputs.replayExpectation != nullptr) {}

  void prepare(std::uint32_t restartCount);
  void notify(std::uint32_t ordinal, const ArtifactRootReference &reference,
              const std::optional<dse::ObjectiveVector> &objective);
  void deliver() const;

private:
  struct Publication final {
    ArtifactRootReference reference;
    std::optional<dse::ObjectiveVector> objective;
    std::chrono::steady_clock::time_point finalizedAt;
  };

  SpatialPnrPublicationObserver observer_;
  bool buffer_;
  // Each restart writes only to its own element. Delivery follows worker join.
  std::vector<std::optional<Publication>> publications_;
};

SpatialPnrGenerationOutcome
finishSpatialPnrReplay(const SpatialPnrReplayResult &expected,
                       SpatialPnrGenerationOutcome outcome,
                       const SpatialPnrReplayPublications &publications);

} // namespace loom::pnr::detail

#endif // LOOM_PNR_GENERATOR_SPATIALPNRREPLAY_H
