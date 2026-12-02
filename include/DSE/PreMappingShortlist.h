#ifndef LOOM_DSE_PREMAPPINGSHORTLIST_H
#define LOOM_DSE_PREMAPPINGSHORTLIST_H

// The bounded survivor choices of Pre-Mapping exploration: one semantic beam
// depth, and the final Structured shortlist handed to Dataflow promotion.
// Both name their survivors by index into the alternatives they were given,
// so a caller always continues the exact derivation that was chosen, even when
// several derivations converge on one Structured Artifact and projection.

#include "DSE/PreMappingExploration.h"
#include "DSE/PreMappingFrontier.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace loom::dse {

struct PreMappingBeamSelection final {
  /// Indices into the depth's states, in preference order.
  std::vector<std::size_t> retained;
  /// Whether the beam bound dropped a distinct Structured Artifact.
  bool pruned = false;
};

/// Keeps one state per Structured Artifact, the one first in content order,
/// then the central frontier's preference order bounded by `beamWidth`.
llvm::Expected<PreMappingBeamSelection>
selectPreMappingBeam(llvm::ArrayRef<PreMappingFrontierCandidate> states,
                     std::uint64_t beamWidth,
                     std::uint64_t diversityCandidateCount);

/// The planning outcome of one shortlist alternative.
struct PreMappingShortlistOutcome final {
  PreMappingCandidatePlanningDisposition disposition =
      PreMappingCandidatePlanningDisposition::HeuristicPruned;
  std::optional<std::uint64_t> preferenceRank;
  std::optional<CandidateGeneratorIncompleteReason> incompleteReason;
};

struct PreMappingShortlist final {
  /// Indices into the alternatives, in preference order.
  std::vector<std::size_t> retained;
  /// One outcome per alternative, in input order.
  std::vector<PreMappingShortlistOutcome> outcomes;
};

/// Selects at most `maximumRetained` alternatives through the central
/// frontier. A retained alternative carries its preference rank. Another
/// derivation of a retained Artifact is heuristically pruned. The first
/// alternative of an Artifact the shortlist excluded records the Dataflow
/// promotion budget that excluded it; the rest are heuristically pruned.
llvm::Expected<PreMappingShortlist> selectPreMappingShortlist(
    llvm::ArrayRef<PreMappingFrontierCandidate> alternatives,
    std::uint64_t maximumRetained, std::uint64_t diversityCandidateCount,
    PreMappingSpectrumEndpoint endpoint);

} // namespace loom::dse

#endif // LOOM_DSE_PREMAPPINGSHORTLIST_H
