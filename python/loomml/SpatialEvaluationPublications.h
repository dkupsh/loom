#ifndef LOOMML_SPATIALEVALUATIONPUBLICATIONS_H
#define LOOMML_SPATIALEVALUATIONPUBLICATIONS_H

#include "Common/ArtifactLocalReference.h"
#include "PnR/MappingObjective.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <chrono>

namespace loomml {

using EvaluationClock = std::chrono::steady_clock;

struct SpatialEvaluationPublication final {
  loom::ArtifactRootReference root;
  std::optional<loom::dse::ObjectiveVector> objective;
  EvaluationClock::time_point time;
};

struct SpatialEvaluationSelection final {
  const SpatialEvaluationPublication *best = nullptr;
  EvaluationClock::time_point first = EvaluationClock::time_point::max();
};

inline llvm::Expected<SpatialEvaluationSelection>
selectSpatialEvaluationPublications(
    llvm::ArrayRef<SpatialEvaluationPublication> publications,
    llvm::ArrayRef<loom::ArtifactRootReference> retained,
    const loom::pnr::MappingObjectiveProgram &program,
    EvaluationClock::time_point deadline) {
  SpatialEvaluationSelection selection;
  bool sawRetained = false;
  for (const auto &publication : publications) {
    if (!llvm::is_contained(retained, publication.root))
      continue;
    sawRetained = true;
    // Native execution considers the deadline reached at this same boundary.
    if (publication.time >= deadline)
      continue;
    if (!publication.objective)
      return llvm::createStringError(
          "published Spatial Mapping has no objective");
    selection.first = std::min(selection.first, publication.time);
    if (!selection.best) {
      selection.best = &publication;
      continue;
    }
    auto comparison = program.compareSelectedRank(
        *publication.objective, {}, *selection.best->objective, {});
    if (!comparison)
      return comparison.takeError();
    if (*comparison < 0 ||
        (*comparison == 0 && loom::artifactRootReferenceLess(
                                 publication.root, selection.best->root)))
      selection.best = &publication;
  }
  if (!sawRetained && !retained.empty())
    return llvm::createStringError(
        "missing Spatial Mapping publication evidence");
  return selection;
}

} // namespace loomml

#endif // LOOMML_SPATIALEVALUATIONPUBLICATIONS_H
