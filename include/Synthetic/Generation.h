#ifndef LOOM_SYNTHETIC_GENERATION_H
#define LOOM_SYNTHETIC_GENERATION_H

#include "Synthetic/Catalog.h"

#include "Dataflow/IR/DataflowCanonicalArtifact.h"

#include "llvm/ADT/StringRef.h"

#include <map>
#include <optional>
#include <string>

namespace loom::synthetic {

enum class SyntheticRejection : std::uint8_t {
#define LOOM_SYNTHETIC_REJECTION(Name, Ordinal, Spelling) Name = Ordinal,
#include "Synthetic/SyntheticRejections.def"
};

struct SyntheticRejectionSpelling {
  SyntheticRejection rejection;
  llvm::StringLiteral spelling;
};

/// The closed `SyntheticRejection` domain. Record validation, manifest
/// decoding and the Python binding derive the member set from this table.
inline constexpr SyntheticRejectionSpelling syntheticRejectionSpellings[] = {
#define LOOM_SYNTHETIC_REJECTION(Name, Ordinal, Spelling)                      \
  {SyntheticRejection::Name, Spelling},
#include "Synthetic/SyntheticRejections.def"
};

llvm::StringRef toString(SyntheticRejection rejection);

struct WorkloadAttempt {
  WorkloadTree realized;
  std::map<std::string, Digest> files;
  llvm::json::Array emission;
  std::optional<SyntheticRejection> rejection;
  std::string diagnostic;
  std::optional<std::uint64_t> observedSize;
};

struct AdmittedWorkload {
  WorkloadSignatures signatures;
  std::vector<ShapeWitness> witnesses;
};

struct WorkloadRecord {
  std::string name;
  WorkloadRequest request;
  std::vector<WorkloadAttempt> attempts;
  std::optional<AdmittedWorkload> admitted;
  std::optional<SyntheticRejection> rejection;
  std::optional<Digest> duplicateTopology;
};

struct SyntheticWorkloadManifest {
  std::vector<WorkloadRecord> workloads;

  std::string canonicalBytes() const;
  Digest digest() const;
};

struct GenerationOptions {
  std::string clang;
  std::string loomCc;
  std::string outputDirectory;
  unsigned workers = 1;
};

/// Validates the whole input and installed profile before creating output.
/// Each independent frontend invocation has private state. Uniqueness is
/// resolved in canonical identity order over the completed run.
/// With a store, also publish the finalized Dataflow of successful attempts.
/// Consumers select roots through the manifest, never through store contents.
llvm::Expected<SyntheticWorkloadManifest>
generateWorkloads(llvm::ArrayRef<WorkloadRequest> requests,
                  const GenerationOptions &options,
                  const ArtifactStore *store = nullptr);

/// Decode exact canonical manifest bytes for this generator and profile.
llvm::Expected<SyntheticWorkloadManifest>
parseSyntheticWorkloadManifest(llvm::StringRef bytes);

/// Recompile a selected manifest record through the same pinned frontend.
/// Verify its C and oracle digests, signatures, size and finalized witnesses.
llvm::Expected<dataflow::CanonicalDataflowArtifact>
compileAdmittedDataflow(const WorkloadRecord &record,
                        const GenerationOptions &options);

llvm::json::Object serializeSignatures(const WorkloadSignatures &signatures);

} // namespace loom::synthetic

#endif // LOOM_SYNTHETIC_GENERATION_H
