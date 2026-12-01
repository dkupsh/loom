#ifndef LOOM_COMMON_ARTIFACT_H
#define LOOM_COMMON_ARTIFACT_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace loom {

struct SchemaVersion {
  std::uint32_t major = 0;
  std::uint32_t minor = 0;

  friend bool operator==(SchemaVersion lhs, SchemaVersion rhs) {
    return lhs.major == rhs.major && lhs.minor == rhs.minor;
  }
  friend bool operator!=(SchemaVersion lhs, SchemaVersion rhs) {
    return !(lhs == rhs);
  }
};

struct ArtifactSchemaDescriptor {
  llvm::StringLiteral identity;
  SchemaVersion version;

  friend bool operator==(const ArtifactSchemaDescriptor &lhs,
                         const ArtifactSchemaDescriptor &rhs) {
    return lhs.identity == rhs.identity && lhs.version == rhs.version;
  }
  friend bool operator!=(const ArtifactSchemaDescriptor &lhs,
                         const ArtifactSchemaDescriptor &rhs) {
    return !(lhs == rhs);
  }
};

class CanonicalSemanticBytes {
public:
  explicit CanonicalSemanticBytes(std::vector<std::uint8_t> bytes) {
    auto storage =
        std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
    size_ = storage->size();
    const auto *data = storage->data();
    bytes_ = std::shared_ptr<const std::uint8_t>(std::move(storage), data);
  }

  llvm::ArrayRef<std::uint8_t> bytes() const { return {bytes_.get(), size_}; }

private:
  friend class ArtifactStore;

  CanonicalSemanticBytes(std::shared_ptr<const std::uint8_t> bytes,
                         std::size_t size)
      : bytes_(std::move(bytes)), size_(size) {}

  std::shared_ptr<const std::uint8_t> bytes_;
  std::size_t size_;
};

class ArtifactIdentity {
public:
  using Storage = std::array<std::uint8_t, 32>;
  static constexpr std::size_t byteSize = 32;

  ArtifactIdentity(const ArtifactIdentity &) = default;
  ArtifactIdentity(ArtifactIdentity &&) = default;
  ArtifactIdentity &operator=(const ArtifactIdentity &) = default;
  ArtifactIdentity &operator=(ArtifactIdentity &&) = default;

  static llvm::Expected<ArtifactIdentity>
  fromBytes(llvm::ArrayRef<std::uint8_t> bytes);

  const Storage &bytes() const { return bytes_; }

  friend bool operator==(const ArtifactIdentity &lhs,
                         const ArtifactIdentity &rhs) {
    return lhs.bytes_ == rhs.bytes_;
  }
  friend bool operator!=(const ArtifactIdentity &lhs,
                         const ArtifactIdentity &rhs) {
    return !(lhs == rhs);
  }

private:
  explicit ArtifactIdentity(Storage bytes) : bytes_(bytes) {}

  friend ArtifactIdentity
  finalizeArtifactIdentity(const ArtifactSchemaDescriptor &schema,
                           const CanonicalSemanticBytes &canonicalBytes);

  Storage bytes_;
};

/// Canonical semantic bytes sealed with the identity derived from them under
/// one schema. finalizeArtifact is the only constructor, so the identity is a
/// proof over exactly these bytes rather than a caller's claim, and
/// ArtifactStore publishes it without hashing the bytes again. Copies share
/// the same const bytes, and assignment replaces bytes and identity together,
/// so bytes and identity are never separable.
class FinalizedArtifact {
public:
  FinalizedArtifact(const FinalizedArtifact &) = default;
  FinalizedArtifact &operator=(const FinalizedArtifact &) = default;

  const ArtifactSchemaDescriptor &schema() const { return schema_; }
  const ArtifactIdentity &identity() const { return identity_; }
  const CanonicalSemanticBytes &canonicalBytes() const { return bytes_; }

private:
  FinalizedArtifact(const ArtifactSchemaDescriptor &schema,
                    const ArtifactIdentity &identity,
                    CanonicalSemanticBytes bytes)
      : schema_(schema), identity_(identity), bytes_(std::move(bytes)) {}

  friend FinalizedArtifact
  finalizeArtifact(const ArtifactSchemaDescriptor &schema,
                   CanonicalSemanticBytes canonicalBytes);

  ArtifactSchemaDescriptor schema_;
  ArtifactIdentity identity_;
  CanonicalSemanticBytes bytes_;
};

struct ArtifactRootReference {
  std::string schemaIdentity;
  SchemaVersion schemaVersion;
  ArtifactIdentity artifact;

  friend bool operator==(const ArtifactRootReference &lhs,
                         const ArtifactRootReference &rhs) {
    return lhs.schemaIdentity == rhs.schemaIdentity &&
           lhs.schemaVersion == rhs.schemaVersion &&
           lhs.artifact == rhs.artifact;
  }
  friend bool operator!=(const ArtifactRootReference &lhs,
                         const ArtifactRootReference &rhs) {
    return !(lhs == rhs);
  }
};

template <typename EntityId> struct ArtifactReference {
  ArtifactIdentity artifact;
  EntityId entity;

  friend bool operator==(const ArtifactReference &lhs,
                         const ArtifactReference &rhs) {
    return lhs.artifact == rhs.artifact && lhs.entity == rhs.entity;
  }
  friend bool operator!=(const ArtifactReference &lhs,
                         const ArtifactReference &rhs) {
    return !(lhs == rhs);
  }
};

} // namespace loom

#endif // LOOM_COMMON_ARTIFACT_H
