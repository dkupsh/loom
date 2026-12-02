#include "DSE/Plan.h"

#include "Common/ArtifactText.h"
#include "Common/MappingDebugLog.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"

#include <functional>
#include <map>
#include <utility>
#include <vector>

// Candidate content order: the lineage each plan node records for the
// candidates it publishes, the lineage a consumer reads through each of its
// input bindings, and the order that lineage induces on a candidate set.

namespace loom::dse {
namespace {

/// Accumulates the least lineage of each candidate over several sources. A
/// candidate any source delivers with the empty lineage keeps the empty one.
class LeastLineages final {
public:
  void add(const ArtifactRootReference &artifact,
           const CandidateLineages &source) {
    const auto found = source.find(artifact);
    if (found == source.end()) {
      unranked_.push_back(artifact);
      return;
    }
    auto [entry, inserted] = lineages_.emplace(artifact, found->second);
    if (!inserted && found->second < entry->second)
      entry->second = found->second;
  }
  void addUnranked(llvm::ArrayRef<ArtifactRootReference> artifacts) {
    unranked_.insert(unranked_.end(), artifacts.begin(), artifacts.end());
  }
  CandidateLineages take() {
    for (const ArtifactRootReference &artifact : unranked_)
      lineages_.erase(artifact);
    return std::move(lineages_);
  }

private:
  CandidateLineages lineages_{&artifactRootReferenceLess};
  std::vector<ArtifactRootReference> unranked_;
};

} // namespace

std::vector<ArtifactRootReference> CompletedDsePlanExecution::orderByLineage(
    const CandidateLineages &lineages,
    llvm::ArrayRef<ArtifactRootReference> candidates) {
  static const CandidateLineage exactInput;
  std::vector<std::pair<const CandidateLineage *, ArtifactRootReference>> keyed;
  keyed.reserve(candidates.size());
  for (const ArtifactRootReference &candidate : candidates) {
    const auto found = lineages.find(candidate);
    keyed.emplace_back(found == lineages.end() ? &exactInput : &found->second,
                       candidate);
  }
  llvm::sort(keyed, [](const auto &lhs, const auto &rhs) {
    if (*lhs.first != *rhs.first)
      return *lhs.first < *rhs.first;
    return artifactRootReferenceLess(lhs.second, rhs.second);
  });
  std::vector<ArtifactRootReference> ordered;
  ordered.reserve(keyed.size());
  for (auto &entry : keyed)
    ordered.push_back(std::move(entry.second));
  return ordered;
}

CandidateLineages CompletedDsePlanExecution::inputLineages(
    llvm::ArrayRef<PlanInputBinding> bindings,
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs) const {
  LeastLineages least;
  for (const auto &[input, binding] : llvm::zip_equal(inputs, bindings)) {
    const CandidateLineages carried = inputLineages(binding);
    for (const ArtifactRootReference &artifact : input.artifacts)
      least.add(artifact, carried);
  }
  return least.take();
}

const CandidateLineages &
CompletedDsePlanExecution::nodeLineages(std::uint64_t nodeOrdinal) const {
  static const CandidateLineages none{&artifactRootReferenceLess};
  if (nodeOrdinal >= nodeOutputs_.size())
    return none;
  return std::visit(
      [](const auto &node) -> const CandidateLineages & {
        return node.lineages;
      },
      nodeOutputs_[nodeOrdinal]);
}

CandidateLineages
CompletedDsePlanExecution::inputLineages(const PlanInputBinding &input) const {
  LeastLineages least;
  const auto carry = [&](PlanOutputRef output) {
    const CandidateLineages &produced =
        nodeLineages(output.producerNodeOrdinal);
    for (const ArtifactRootReference &artifact : resolve(output))
      least.add(artifact, produced);
  };
  if (const auto *output = std::get_if<PlanOutputRef>(&input)) {
    carry(*output);
  } else if (const auto *join = std::get_if<BoundedPlanOutputJoin>(&input)) {
    for (PlanOutputRef output : join->outputs)
      carry(output);
    least.addUnranked(join->exactArtifacts);
  }
  return least.take();
}

CandidateLineages CompletedDsePlanExecution::deriveLineages(
    const GenerateInvocationRecord &invocation,
    const CandidateLineages &inputLineages) {
  // Every node forwards the lineage of an input it republishes unchanged.
  // Only a generator whose lineage declares a content order adds steps for
  // the candidates it derives; derived outputs of every other generator keep
  // the empty lineage and their cuts stay in artifact identity order.
  CandidateLineages lineages(&artifactRootReferenceLess);
  const CandidateGeneratorDescriptor *descriptor =
      invocation.generatorBinding.descriptorRef().descriptor();
  const bool ranked = descriptor && descriptor->ownerLineagePayload &&
                      descriptor->ownerLineagePayload->contentOrder ==
                          CandidateLineageContentOrder::GeneratorRanked;
  const auto carried =
      [&](const ArtifactRootReference &artifact) -> CandidateLineage {
    const auto found = inputLineages.find(artifact);
    return found == inputLineages.end() ? CandidateLineage{} : found->second;
  };
  std::vector<ArtifactRootReference> inputs;
  for (const CandidateGeneratorInputBinding &binding : invocation.inputBindings)
    inputs.insert(inputs.end(), binding.artifacts.begin(),
                  binding.artifacts.end());
  llvm::sort(inputs, artifactRootReferenceLess);
  std::multimap<ArtifactRootReference, const CandidateGeneratorLineageEdge *,
                decltype(&artifactRootReferenceLess)>
      producers(&artifactRootReferenceLess);
  for (const CandidateGeneratorLineageEdge &edge : invocation.lineageEdges)
    producers.emplace(edge.output, &edge);
  std::map<ArtifactRootReference, CandidateLineage,
           decltype(&artifactRootReferenceLess)>
      derived(&artifactRootReferenceLess);
  // Lineage edges are validated acyclic and rooted in the invocation inputs.
  // An invocation input the node republishes keeps the lineage its binding
  // carried; among several derivations of one output the least one wins.
  std::function<CandidateLineage(const ArtifactRootReference &)> resolve =
      [&](const ArtifactRootReference &artifact) -> CandidateLineage {
    if (std::binary_search(inputs.begin(), inputs.end(), artifact,
                           artifactRootReferenceLess))
      return carried(artifact);
    if (!ranked)
      return {};
    if (auto found = derived.find(artifact); found != derived.end())
      return found->second;
    std::optional<CandidateLineage> least;
    const auto [begin, end] = producers.equal_range(artifact);
    for (auto entry = begin; entry != end; ++entry) {
      const CandidateGeneratorLineageEdge &edge = *entry->second;
      // A mechanical derivation that names no parent descends from every
      // invocation input.
      const llvm::ArrayRef<ArtifactRootReference> edgeParents =
          edge.parents.empty()
              ? llvm::ArrayRef<ArtifactRootReference>(inputs)
              : llvm::ArrayRef<ArtifactRootReference>(edge.parents);
      std::vector<CandidateLineage> parents;
      parents.reserve(edgeParents.size());
      for (const ArtifactRootReference &parent : edgeParents)
        parents.push_back(resolve(parent));
      llvm::sort(parents);
      CandidateLineage candidate;
      for (CandidateLineage &parent : parents)
        candidate.insert(candidate.end(),
                         std::make_move_iterator(parent.begin()),
                         std::make_move_iterator(parent.end()));
      candidate.push_back(
          {invocation.planNodeOrdinal, edge.rank, edge.ownerPayload});
      if (!least || candidate < *least)
        least = std::move(candidate);
    }
    CandidateLineage resolved = least ? std::move(*least) : CandidateLineage{};
    derived.emplace(artifact, resolved);
    return resolved;
  };
  for (const CandidateGeneratorOutputBinding &binding :
       invocation.outputBindings)
    for (const ArtifactRootReference &output : binding.artifacts) {
      if (lineages.count(output))
        continue;
      CandidateLineage resolved = resolve(output);
      if (!resolved.empty())
        lineages.emplace(output, std::move(resolved));
    }
  if (!ranked)
    return lineages;

  // Each content-ordered cut is traceable: the node's inputs and outputs in
  // content order with the lineage that orders them.
  mapping_debug::emit(
      mapping_debug::Level::Detail, mapping_debug::Stage::DataflowLowering,
      mapping_debug::Event::DerivedContext, [&](llvm::json::Object &fields) {
        const auto describe =
            [&](llvm::ArrayRef<ArtifactRootReference> artifacts,
                const CandidateLineages &known) {
              llvm::json::Array described;
              for (const ArtifactRootReference &artifact :
                   orderByLineage(known, artifacts)) {
                const auto found = known.find(artifact);
                if (found == known.end()) {
                  described.push_back(llvm::json::Object{
                      {"artifact",
                       formatArtifactIdentityHex(artifact.artifact)},
                      {"lineage", llvm::json::Array{}}});
                  continue;
                }
                llvm::json::Array steps;
                for (const CandidateLineageStep &step : found->second)
                  steps.push_back(
                      llvm::json::Array{step.planNodeOrdinal, step.rank,
                                        llvm::toHex(step.decision, true)});
                described.push_back(llvm::json::Object{
                    {"artifact", formatArtifactIdentityHex(artifact.artifact)},
                    {"lineage", std::move(steps)}});
              }
              return described;
            };
        std::vector<ArtifactRootReference> outputs;
        for (const CandidateGeneratorOutputBinding &binding :
             invocation.outputBindings)
          outputs.insert(outputs.end(), binding.artifacts.begin(),
                         binding.artifacts.end());
        fields["context_kind"] = "dse_content_ordered_generate";
        fields["plan_node"] = invocation.planNodeOrdinal;
        fields["generator"] = descriptor->spelling.str();
        fields["inputs"] = describe(inputs, inputLineages);
        fields["outputs"] = describe(outputs, lineages);
      });
  return lineages;
}

std::vector<ArtifactRootReference> CompletedDsePlanExecution::contentOrder(
    const PlanInputBinding &input,
    llvm::ArrayRef<ArtifactRootReference> candidates) const {
  return orderByLineage(inputLineages(input), candidates);
}

} // namespace loom::dse
