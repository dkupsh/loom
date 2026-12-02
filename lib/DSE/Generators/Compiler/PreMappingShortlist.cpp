#include "DSE/PreMappingShortlist.h"

#include "Common/ArtifactLocalReference.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <numeric>
#include <set>

namespace loom::dse {

llvm::Expected<PreMappingBeamSelection>
selectPreMappingBeam(llvm::ArrayRef<PreMappingFrontierCandidate> states,
                     std::uint64_t beamWidth,
                     std::uint64_t diversityCandidateCount) {
  std::vector<std::size_t> order(states.size());
  std::iota(order.begin(), order.end(), 0);
  llvm::sort(order, [&](std::size_t lhs, std::size_t rhs) {
    if (states[lhs].candidate != states[rhs].candidate)
      return artifactRootReferenceLess(states[lhs].candidate,
                                       states[rhs].candidate);
    return states[lhs].contentKey < states[rhs].contentKey;
  });
  order.erase(std::unique(order.begin(), order.end(),
                          [&](std::size_t lhs, std::size_t rhs) {
                            return states[lhs].candidate ==
                                   states[rhs].candidate;
                          }),
              order.end());
  std::vector<PreMappingFrontierCandidate> distinct;
  distinct.reserve(order.size());
  for (std::size_t index : order)
    distinct.push_back(states[index]);
  auto ranked =
      selectPreMappingFrontier(distinct, beamWidth, diversityCandidateCount);
  if (!ranked)
    return ranked.takeError();
  PreMappingBeamSelection selection;
  selection.pruned = ranked->preferenceInputs.size() < distinct.size();
  selection.retained.reserve(ranked->preferenceInputs.size());
  for (std::size_t index : ranked->preferenceInputs)
    selection.retained.push_back(order[index]);
  return selection;
}

llvm::Expected<PreMappingShortlist> selectPreMappingShortlist(
    llvm::ArrayRef<PreMappingFrontierCandidate> alternatives,
    std::uint64_t maximumRetained, std::uint64_t diversityCandidateCount,
    PreMappingSpectrumEndpoint endpoint) {
  auto ranked = selectPreMappingFrontier(alternatives, maximumRetained,
                                         diversityCandidateCount, endpoint);
  if (!ranked)
    return ranked.takeError();
  PreMappingShortlist shortlist;
  shortlist.retained = std::move(ranked->preferenceInputs);
  shortlist.outcomes.resize(alternatives.size());
  std::set<ArtifactRootReference, decltype(&artifactRootReferenceLess)>
      retainedRoots(&artifactRootReferenceLess);
  for (auto [rank, index] : llvm::enumerate(shortlist.retained)) {
    shortlist.outcomes[index] = {
        PreMappingCandidatePlanningDisposition::Retained,
        static_cast<std::uint64_t>(rank), std::nullopt};
    retainedRoots.insert(alternatives[index].candidate);
  }
  std::set<ArtifactRootReference, decltype(&artifactRootReferenceLess)>
      excludedRoots(&artifactRootReferenceLess);
  for (auto [index, alternative] : llvm::enumerate(alternatives)) {
    PreMappingShortlistOutcome &outcome = shortlist.outcomes[index];
    if (outcome.preferenceRank || retainedRoots.count(alternative.candidate) ||
        !excludedRoots.insert(alternative.candidate).second)
      continue;
    outcome.disposition =
        PreMappingCandidatePlanningDisposition::DataflowPromotionBudget;
    outcome.incompleteReason =
        CandidateGeneratorIncompleteReason::SemanticLimitReached;
  }
  return shortlist;
}

} // namespace loom::dse
