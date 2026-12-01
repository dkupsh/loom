#ifndef LOOM_COMMON_ARTIFACTSTORE_H
#define LOOM_COMMON_ARTIFACTSTORE_H

#include "Common/Artifact.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>

namespace loom {

enum class ArtifactErrorKind { Content, StoreIO };

class ArtifactError : public llvm::ErrorInfo<ArtifactError, llvm::StringError> {
public:
  static char ID;

  ArtifactError(ArtifactErrorKind kind, const llvm::Twine &message,
                std::error_code code = llvm::inconvertibleErrorCode())
      : ErrorInfo(message, code), kind_(kind) {}

  ArtifactErrorKind kind() const { return kind_; }
  void prependContext(const llvm::Twine &context);
  void log(llvm::raw_ostream &stream) const override;

private:
  ArtifactErrorKind kind_;
  std::string context_;
};

llvm::Error artifactContentError(const llvm::Twine &message);

/// Mark the result of an already isolated content validation.
llvm::Error artifactContentError(llvm::Error error);

/// Attach a diagnostic without replacing the underlying typed failure.
llvm::Error addArtifactErrorContext(llvm::Error error,
                                    const llvm::Twine &context);

/// Content requires positive classification of every failure. Storage I/O
/// takes precedence in a combined error.
std::optional<ArtifactErrorKind>
classifyArtifactError(const llvm::Error &error);

class ArtifactStore {
public:
  enum class Durability { Durable, Transient };

  /// Root must name an existing non-symlink directory. Durable publication
  /// requires a durably provisioned root. Transient publication is restricted
  /// to invocation-owned workspaces with no crash-recovery contract.
  explicit ArtifactStore(llvm::StringRef root,
                         Durability durability = Durability::Durable)
      : root_(root.str()), durability_(durability),
        verifiedReads_(std::make_shared<VerifiedReadCache>()) {}

  /// Publishes an already finalized Artifact. Its identity is a proof over
  /// its bytes, so publication derives the object name without rehashing.
  llvm::Expected<ArtifactIdentity> put(const FinalizedArtifact &artifact) const;

  llvm::Expected<ArtifactIdentity>
  put(const ArtifactSchemaDescriptor &schema,
      const CanonicalSemanticBytes &canonicalBytes) const;

  llvm::Expected<CanonicalSemanticBytes>
  get(const ArtifactSchemaDescriptor &expectedSchema,
      const ArtifactIdentity &identity) const;

  /// Resolves the schema framing carried by one exact root reference.
  llvm::Expected<CanonicalSemanticBytes>
  get(const ArtifactRootReference &reference) const;

  /// Returns the exact validated identity preimage stored under reference.
  /// This is the transport form used by content-addressed package projections;
  /// callers do not reconstruct schema framing around canonical semantic bytes.
  llvm::Expected<std::unique_ptr<const llvm::MemoryBuffer>>
  getStoredObject(const ArtifactRootReference &reference) const;

private:
  llvm::Expected<CanonicalSemanticBytes>
  getExact(llvm::StringRef schemaIdentity, SchemaVersion schemaVersion,
           const ArtifactIdentity &identity) const;

  /// Bounded cache of reads whose stored identity preimage has already been
  /// validated. Stored objects are content addressed and immutable, so a
  /// validated read is a verified handle: a hit shares the immutable bytes
  /// without rereading or rehashing, and never trusts caller-supplied bytes.
  struct VerifiedRead final {
    std::string schemaIdentity;
    SchemaVersion schemaVersion;
    CanonicalSemanticBytes bytes;
    std::size_t preimageSize;
  };
  struct IdentityLess final {
    bool operator()(const ArtifactIdentity &lhs,
                    const ArtifactIdentity &rhs) const {
      return lhs.bytes() < rhs.bytes();
    }
  };
  static constexpr std::size_t verifiedReadByteBudget = 256u << 20;
  struct VerifiedReadCache final {
    std::mutex mutex;
    std::map<ArtifactIdentity, VerifiedRead, IdentityLess> entries;
    std::list<ArtifactIdentity> order;
    std::size_t retainedBytes = 0;
  };

  std::string root_;
  Durability durability_;
  /// Copies of a store share one cache: the root names one content-addressed
  /// domain, so a validated read is valid for every copy.
  std::shared_ptr<VerifiedReadCache> verifiedReads_;
};

} // namespace loom

#endif // LOOM_COMMON_ARTIFACTSTORE_H
