#ifndef LOOM_SYNTHETIC_SIGNATURES_H
#define LOOM_SYNTHETIC_SIGNATURES_H

#include "Common/Artifact.h"
#include "Dataflow/IR/DataflowCanonicalEntity.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace dataflow {
class CanonicalDataflowProgramView;
}

namespace loom::synthetic {

using Digest = std::array<std::uint8_t, 32>;

std::string hexDigest(const Digest &digest);

struct GraphTopologySignature {
  dataflow::GraphId graph;
  Digest topology;
};

struct WorkloadSignatures {
  ArtifactIdentity semantic;
  Digest topology;
  std::vector<GraphTopologySignature> graphs;
  std::uint64_t size;
};

WorkloadSignatures
computeSignatures(const dataflow::CanonicalDataflowProgramView &program);

} // namespace loom::synthetic

#endif // LOOM_SYNTHETIC_SIGNATURES_H
