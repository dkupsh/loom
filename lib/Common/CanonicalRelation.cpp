#include "Common/CanonicalRelation.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace loom {
namespace {

void appendU64(std::string &bytes, std::uint64_t value) {
  for (int shift = 56; shift >= 0; shift -= 8)
    bytes.push_back(static_cast<char>(value >> shift));
}

void appendBytes(std::string &bytes, llvm::StringRef value) {
  appendU64(bytes, value.size());
  bytes.append(value.data(), value.size());
}

llvm::Error invalid(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                 "canonical_relation_invalid: " + message);
}

class Canonicalizer {
public:
  static llvm::Expected<Canonicalizer>
  build(llvm::ArrayRef<std::string> vertexIntrinsics,
        llvm::ArrayRef<CanonicalRelationEdge> edges) {
    if (vertexIntrinsics.size() > std::numeric_limits<std::uint32_t>::max())
      return invalid("vertex count exceeds the persistent ordinal range");
    if (edges.size() > std::numeric_limits<std::uint32_t>::max())
      return invalid("edge count exceeds the internal ordinal range");

    Canonicalizer result(vertexIntrinsics, edges);
    for (const CanonicalRelationEdge &edge : edges) {
      if (edge.source >= vertexIntrinsics.size() ||
          edge.target >= vertexIntrinsics.size())
        return invalid("edge endpoint is outside the vertex inventory");
    }
    result.buildAdjacency();
    result.buildEdgeLabelRanks();
    return result;
  }

  CanonicalRelationResult canonicalize() const {
    std::map<std::string, std::uint64_t> ranks;
    for (const std::string &intrinsic : intrinsics_)
      ranks.emplace(intrinsic, 0);
    std::uint64_t next = 0;
    for (auto &entry : ranks)
      entry.second = next++;

    std::vector<std::uint64_t> initial(intrinsics_.size());
    for (std::uint32_t vertex = 0; vertex < intrinsics_.size(); ++vertex)
      initial[vertex] = ranks[intrinsics_[vertex]];

    std::vector<std::uint32_t> path;
    Leaf leaf = search(std::move(initial), path);
    return {CanonicalSemanticBytes(std::move(leaf.bytes)),
            std::move(leaf.order)};
  }

private:
  struct Leaf {
    std::vector<std::uint8_t> bytes;
    std::vector<std::uint32_t> order;
  };

  Canonicalizer(llvm::ArrayRef<std::string> vertexIntrinsics,
                llvm::ArrayRef<CanonicalRelationEdge> edges)
      : intrinsics_(vertexIntrinsics.begin(), vertexIntrinsics.end()),
        edges_(edges.begin(), edges.end()) {}

  void buildAdjacency() {
    outgoing_.assign(intrinsics_.size(), {});
    incoming_.assign(intrinsics_.size(), {});
    for (std::uint32_t ordinal = 0; ordinal < edges_.size(); ++ordinal) {
      outgoing_[edges_[ordinal].source].push_back(ordinal);
      incoming_[edges_[ordinal].target].push_back(ordinal);
    }
  }

  void buildEdgeLabelRanks() {
    std::vector<std::uint32_t> order(edges_.size());
    std::iota(order.begin(), order.end(), 0);
    llvm::sort(order, [&](std::uint32_t lhs, std::uint32_t rhs) {
      return compareEncodedLabel(edges_[lhs].label, edges_[rhs].label) < 0;
    });

    edgeLabelRanks_.resize(edges_.size());
    std::uint32_t rank = 0;
    if (!order.empty())
      edgeLabelRanks_[order.front()] = rank;
    for (std::size_t index = 1; index < order.size(); ++index) {
      if (compareEncodedLabel(edges_[order[index - 1]].label,
                              edges_[order[index]].label) != 0)
        ++rank;
      edgeLabelRanks_[order[index]] = rank;
    }
  }

  // The high word of the label distinguishes incoming from outgoing edges.
  // The low word ranks labels in their length-prefixed byte order.
  using RefinementNeighbor = std::pair<std::uint64_t, std::uint64_t>;
  static constexpr std::uint64_t kIncoming = std::uint64_t{1} << 32;

  static int compareEncodedLabel(llvm::StringRef lhs, llvm::StringRef rhs) {
    if (lhs.size() != rhs.size())
      return lhs.size() < rhs.size() ? -1 : 1;
    return lhs.compare(rhs);
  }

  std::size_t degree(std::uint32_t vertex) const {
    return outgoing_[vertex].size() + incoming_[vertex].size();
  }

  std::vector<std::uint64_t> refine(std::vector<std::uint64_t> colors) const {
    if (colors.empty())
      return colors;

    // Keep cells in color order and contiguous. A signature always starts
    // with the old color, so only vertices within a cell need to be compared.
    std::vector<std::size_t> offsets(*llvm::max_element(colors) + 1);
    // Individualization can leave gaps. The canonical stopping rule compares
    // against the full old color range, including unoccupied colors.
    std::size_t previousClassCount = offsets.size();
    for (std::uint64_t color : colors)
      ++offsets[color];
    std::vector<std::size_t> cellEnds;
    std::size_t end = 0;
    for (std::size_t &offset : offsets) {
      const std::size_t size = offset;
      offset = end;
      end += size;
      if (size != 0)
        cellEnds.push_back(end);
    }
    std::vector<std::uint32_t> order(colors.size());
    for (std::uint32_t vertex = 0; vertex < colors.size(); ++vertex)
      order[offsets[colors[vertex]]++] = vertex;

    offsets.resize(colors.size());
    std::vector<RefinementNeighbor> neighbors;
    std::vector<std::size_t> refinedEnds;
    std::vector<std::uint64_t> refined(colors.size());
    while (true) {
      refinedEnds.clear();
      std::size_t begin = 0;
      for (std::size_t end : cellEnds) {
        // A singleton cannot split. Only materialize keys for cells that
        // still have a choice of order, reusing the same scratch buffer.
        if (end - begin > 1) {
          neighbors.clear();
          std::size_t neighborCount = 0;
          for (std::size_t index = begin; index < end; ++index)
            neighborCount += degree(order[index]);
          neighbors.reserve(neighborCount);
          for (std::size_t index = begin; index < end; ++index) {
            const std::uint32_t vertex = order[index];
            offsets[vertex] = neighbors.size();
            for (std::uint32_t ordinal : outgoing_[vertex])
              neighbors.push_back(
                  {edgeLabelRanks_[ordinal], colors[edges_[ordinal].target]});
            for (std::uint32_t ordinal : incoming_[vertex])
              neighbors.push_back({kIncoming | edgeLabelRanks_[ordinal],
                                   colors[edges_[ordinal].source]});
            std::sort(neighbors.begin() + offsets[vertex], neighbors.end());
          }
          auto key = [&](std::uint32_t vertex) {
            return llvm::ArrayRef(neighbors).slice(offsets[vertex],
                                                   degree(vertex));
          };
          std::sort(order.begin() + begin, order.begin() + end,
                    [&](std::uint32_t lhs, std::uint32_t rhs) {
                      const auto left = key(lhs);
                      const auto right = key(rhs);
                      if (left.size() != right.size())
                        return left.size() < right.size();
                      return std::lexicographical_compare(
                          left.begin(), left.end(), right.begin(), right.end());
                    });
          for (std::size_t index = begin + 1; index < end; ++index) {
            refined[order[index - 1]] = refinedEnds.size();
            if (key(order[index - 1]) != key(order[index]))
              refinedEnds.push_back(index);
          }
        }
        refined[order[end - 1]] = refinedEnds.size();
        refinedEnds.push_back(end);
        begin = end;
      }
      if (refinedEnds.size() == previousClassCount)
        return refined;
      previousClassCount = refinedEnds.size();
      colors.swap(refined);
      cellEnds.swap(refinedEnds);
    }
  }

  std::vector<std::uint8_t>
  serialize(llvm::ArrayRef<std::uint32_t> order) const {
    std::vector<std::uint64_t> rank(intrinsics_.size());
    for (std::uint64_t position = 0; position < order.size(); ++position)
      rank[order[position]] = position;

    std::string bytes;
    appendU64(bytes, order.size());
    for (std::uint32_t vertex : order) {
      appendBytes(bytes, intrinsics_[vertex]);
      std::vector<std::pair<std::string, std::uint64_t>> outgoing;
      outgoing.reserve(outgoing_[vertex].size());
      for (std::uint32_t ordinal : outgoing_[vertex]) {
        const CanonicalRelationEdge &edge = edges_[ordinal];
        outgoing.emplace_back(edge.label, rank[edge.target]);
      }
      llvm::sort(outgoing);
      appendU64(bytes, outgoing.size());
      for (const auto &relation : outgoing) {
        appendBytes(bytes, relation.first);
        appendU64(bytes, relation.second);
      }
    }
    return {bytes.begin(), bytes.end()};
  }

  bool isTranspositionAutomorphism(std::uint32_t lhs, std::uint32_t rhs) const {
    if (intrinsics_[lhs] != intrinsics_[rhs])
      return false;

    llvm::SmallVector<std::uint32_t, 16> incident;
    incident.append(outgoing_[lhs].begin(), outgoing_[lhs].end());
    incident.append(incoming_[lhs].begin(), incoming_[lhs].end());
    incident.append(outgoing_[rhs].begin(), outgoing_[rhs].end());
    incident.append(incoming_[rhs].begin(), incoming_[rhs].end());
    llvm::sort(incident);
    incident.erase(std::unique(incident.begin(), incident.end()),
                   incident.end());

    struct Relation {
      std::uint32_t source;
      std::uint32_t target;
      llvm::StringRef label;
    };
    auto less = [](const Relation &a, const Relation &b) {
      if (a.source != b.source)
        return a.source < b.source;
      if (a.target != b.target)
        return a.target < b.target;
      return a.label.compare(b.label) < 0;
    };
    auto equal = [](const Relation &a, const Relation &b) {
      return a.source == b.source && a.target == b.target && a.label == b.label;
    };
    auto transpose = [&](std::uint32_t vertex) {
      if (vertex == lhs)
        return rhs;
      if (vertex == rhs)
        return lhs;
      return vertex;
    };

    llvm::SmallVector<Relation, 16> original;
    llvm::SmallVector<Relation, 16> transposed;
    original.reserve(incident.size());
    transposed.reserve(incident.size());
    for (std::uint32_t ordinal : incident) {
      const CanonicalRelationEdge &edge = edges_[ordinal];
      original.push_back({edge.source, edge.target, edge.label});
      transposed.push_back(
          {transpose(edge.source), transpose(edge.target), edge.label});
    }
    llvm::sort(original, less);
    llvm::sort(transposed, less);
    return std::equal(original.begin(), original.end(), transposed.begin(),
                      equal);
  }

  Leaf search(std::vector<std::uint64_t> colors,
              std::vector<std::uint32_t> &path) const {
    colors = refine(std::move(colors));

    const std::size_t cellCount =
        colors.empty()
            ? 0
            : static_cast<std::size_t>(*llvm::max_element(colors) + 1);
    if (cellCount == colors.size()) {
      Leaf leaf;
      leaf.order.resize(intrinsics_.size());
      for (std::uint32_t vertex = 0; vertex < intrinsics_.size(); ++vertex)
        leaf.order[colors[vertex]] = vertex;
      leaf.bytes = serialize(leaf.order);
      return leaf;
    }

    std::vector<std::uint32_t> target;
    {
      std::vector<std::uint32_t> sizes(cellCount);
      for (std::uint64_t color : colors)
        ++sizes[color];
      std::size_t targetColor = 0;
      std::size_t targetSize = colors.size() + 1;
      for (std::size_t color = 0; color < sizes.size(); ++color)
        if (sizes[color] > 1 && sizes[color] < targetSize) {
          targetColor = color;
          targetSize = sizes[color];
        }
      target.reserve(targetSize);
      for (std::uint32_t vertex = 0; vertex < colors.size(); ++vertex)
        if (colors[vertex] == targetColor)
          target.push_back(vertex);
    }

    std::vector<std::uint32_t> parent(intrinsics_.size());
    for (std::uint32_t vertex = 0; vertex < intrinsics_.size(); ++vertex)
      parent[vertex] = vertex;
    auto find = [&](std::uint32_t value) {
      while (parent[value] != value) {
        parent[value] = parent[parent[value]];
        value = parent[value];
      }
      return value;
    };
    auto unite = [&](std::uint32_t lhs, std::uint32_t rhs) {
      parent[find(lhs)] = find(rhs);
    };
    auto applyAutomorphism =
        [&](const std::vector<std::uint32_t> &permutation) {
          for (std::uint32_t ancestor : path)
            if (permutation[ancestor] != ancestor)
              return;
          for (std::uint32_t vertex = 0; vertex < intrinsics_.size(); ++vertex)
            unite(vertex, permutation[vertex]);
        };
    for (std::size_t lhs = 0; lhs < target.size(); ++lhs) {
      const std::uint32_t representative = target[lhs];
      if (find(representative) != representative)
        continue;
      for (std::size_t rhs = lhs + 1; rhs < target.size(); ++rhs) {
        const std::uint32_t candidate = target[rhs];
        if (find(candidate) == find(representative))
          continue;
        if (isTranspositionAutomorphism(representative, candidate))
          unite(candidate, representative);
      }
    }
    for (const std::vector<std::uint32_t> &permutation : automorphisms_)
      applyAutomorphism(permutation);

    Leaf best;
    bool hasBest = false;
    std::vector<bool> exploredOrbits(intrinsics_.size(), false);
    for (std::uint32_t candidate : target) {
      const std::uint32_t orbit = find(candidate);
      if (exploredOrbits[orbit])
        continue;
      exploredOrbits[orbit] = true;
      std::vector<std::uint64_t> individualized = colors;
      const std::uint64_t targetColor = individualized[candidate];
      for (std::uint64_t &color : individualized)
        color = color * 2 + 1;
      individualized[candidate] = targetColor * 2;
      path.push_back(candidate);
      Leaf leaf = search(std::move(individualized), path);
      path.pop_back();
      if (!hasBest || leaf.bytes < best.bytes) {
        best = std::move(leaf);
        hasBest = true;
      } else if (leaf.bytes == best.bytes) {
        std::vector<std::uint32_t> permutation(intrinsics_.size());
        for (std::uint32_t position = 0; position < intrinsics_.size();
             ++position)
          permutation[leaf.order[position]] = best.order[position];
        applyAutomorphism(permutation);
        automorphisms_.push_back(std::move(permutation));
      }
    }
    return best;
  }

  std::vector<std::string> intrinsics_;
  std::vector<CanonicalRelationEdge> edges_;
  std::vector<std::uint32_t> edgeLabelRanks_;
  std::vector<llvm::SmallVector<std::uint32_t>> outgoing_;
  std::vector<llvm::SmallVector<std::uint32_t>> incoming_;
  mutable std::vector<std::vector<std::uint32_t>> automorphisms_;
};

} // namespace

llvm::Expected<CanonicalRelationResult>
canonicalizeRelationGraph(llvm::ArrayRef<std::string> vertexIntrinsics,
                          llvm::ArrayRef<CanonicalRelationEdge> edges) {
  llvm::Expected<Canonicalizer> canonicalizer =
      Canonicalizer::build(vertexIntrinsics, edges);
  if (!canonicalizer)
    return canonicalizer.takeError();
  return canonicalizer->canonicalize();
}

} // namespace loom
