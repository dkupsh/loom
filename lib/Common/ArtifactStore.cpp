#include "Common/ArtifactStore.h"

#include "ArtifactFinalizerInternal.h"
#include "Common/ArtifactFinalizer.h"
#include "Common/ArtifactText.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#if !defined(__linux__)
#error "ArtifactStore durable publication currently requires Linux"
#endif

#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <type_traits>
#include <unistd.h>

namespace loom {
namespace {

struct OpenedArtifactObject {
  llvm::sys::fs::file_status status;
  std::unique_ptr<const llvm::MemoryBuffer> preimage;

  llvm::ArrayRef<std::uint8_t> bytes() const {
    return llvm::arrayRefFromStringRef(preimage->getBuffer());
  }
};

enum class ObjectKind { Stored, Temporary };
enum class ObjectOpen { Lookup, Publication };

llvm::Error storeError(llvm::StringRef code, const llvm::Twine &detail) {
  return artifactContentError(code + ": " + detail);
}

llvm::Error storeIOError(std::error_code error, const llvm::Twine &detail) {
  return llvm::make_error<ArtifactError>(
      ArtifactErrorKind::StoreIO,
      "artifact_store_io: " + detail + ": " + error.message(), error);
}

llvm::Error invalidObject(ObjectKind kind, const llvm::Twine &detail) {
  if (kind == ObjectKind::Temporary)
    return storeIOError(std::make_error_code(std::errc::io_error), detail);
  return storeError("artifact_store_corruption", detail);
}

llvm::Error storeErrno(const llvm::Twine &detail) {
  return storeIOError(llvm::errnoAsErrorCode(), detail);
}

llvm::Expected<llvm::sys::fs::file_status>
regularFileStatus(int file, ObjectKind kind, llvm::StringRef description) {
  llvm::sys::fs::file_status status;
  if (std::error_code error = llvm::sys::fs::status(file, status))
    return storeIOError(error, "unable to inspect " + description);
  if (!llvm::sys::fs::is_regular_file(status))
    return invalidObject(kind, description + " is not a regular file");
  return status;
}

llvm::Expected<OpenedArtifactObject>
readOpenedObject(int file, llvm::StringRef description, ObjectKind kind) {
  auto status = regularFileStatus(file, kind, description);
  if (!status)
    return status.takeError();

  if (status->getSize() > std::numeric_limits<std::size_t>::max())
    return storeIOError(std::make_error_code(std::errc::file_too_large),
                        "unable to read " + description);
  auto buffer = llvm::WritableMemoryBuffer::getNewUninitMemBuffer(
      static_cast<std::size_t>(status->getSize()), description);
  if (!buffer)
    return storeIOError(std::make_error_code(std::errc::not_enough_memory),
                        "unable to allocate read buffer for " + description);
  auto remaining = buffer->getBuffer();
  std::uint64_t offset = 0;
  while (!remaining.empty()) {
    auto count = llvm::sys::fs::readNativeFileSlice(file, remaining, offset);
    if (!count)
      return storeIOError(llvm::errorToErrorCode(count.takeError()),
                          "unable to read " + description);
    if (*count == 0)
      return storeIOError(std::make_error_code(std::errc::io_error),
                          "premature end of " + description);
    remaining = remaining.drop_front(*count);
    offset += *count;
  }
  return OpenedArtifactObject{*status, std::move(buffer)};
}

llvm::Expected<detail::ParsedArtifactIdentityPreimage> validateStoredObject(
    const OpenedArtifactObject &object, llvm::StringRef description,
    const ArtifactIdentity &expectedIdentity, ObjectKind kind) {
  auto parsed = detail::parseArtifactIdentityPreimage(object.bytes());
  if (!parsed)
    return invalidObject(kind, description +
                                   " has an invalid identity preimage: " +
                                   llvm::toString(parsed.takeError()));

  const ArtifactIdentity actualIdentity =
      detail::finalizeArtifactIdentityPreimage(object.bytes());
  if (actualIdentity != expectedIdentity)
    return invalidObject(kind, description + " does not match its derived key");
  return *parsed;
}

llvm::Expected<llvm::sys::fs::UniqueID> validateStoredObjectAgainstPreimage(
    int file, llvm::StringRef description, const ArtifactIdentity &identity,
    const detail::ArtifactIdentityPreimage &preimage, ObjectKind kind) {
  auto object = readOpenedObject(file, description, kind);
  if (!object)
    return object.takeError();
  const auto bytes = object->bytes();
  // put holds the finalized identity of this complete preimage. Full byte
  // equality proves both its framing and key without hashing the same bytes
  // again; a different object retains the independent error distinction.
  if (bytes.size() >= preimage.header.size() &&
      bytes.take_front(preimage.header.size()).equals(preimage.header) &&
      bytes.drop_front(preimage.header.size())
          .equals(preimage.canonicalSemanticBytes))
    return object->status.getUniqueID();
  auto parsed = validateStoredObject(*object, description, identity, kind);
  if (!parsed)
    return parsed.takeError();
  return storeError("artifact_identity_collision",
                    "different identity preimages share one digest");
}

llvm::Error closeFile(int &file, llvm::StringRef description) {
  if (std::error_code error = llvm::sys::fs::closeFile(file))
    return storeIOError(error, "unable to close " + description);
  return llvm::Error::success();
}

template <typename Read>
auto withDescriptor(int file, llvm::StringRef description, Read read)
    -> decltype(read(file)) {
  auto result = read(file);
  auto closed = closeFile(file, description);
  if constexpr (std::is_same_v<decltype(result), llvm::Error>) {
    return llvm::joinErrors(std::move(result), std::move(closed));
  } else {
    if (!result)
      return llvm::joinErrors(result.takeError(), std::move(closed));
    if (closed)
      return std::move(closed);
    return result;
  }
}

llvm::Expected<int> openStoredObject(int directory, llvm::StringRef objectName,
                                     ObjectOpen use) {
  const std::string name = objectName.str();
  int handle;
  do {
    handle = ::openat(directory, name.c_str(), O_PATH | O_CLOEXEC | O_NOFOLLOW);
  } while (handle == -1 && errno == EINTR);
  if (handle == -1) {
    if (errno == ENOENT && use == ObjectOpen::Lookup)
      return storeError("artifact_store_missing",
                        "stored object is missing: '" + objectName + "'");
    return storeErrno("unable to open stored object handle");
  }
  auto status = regularFileStatus(handle, ObjectKind::Stored, "stored object");
  if (!status)
    return llvm::joinErrors(status.takeError(),
                            closeFile(handle, "stored object handle"));

  const std::string handlePath = "/proc/self/fd/" + std::to_string(handle);
  int file;
  do {
    file = ::open(handlePath.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  } while (file == -1 && errno == EINTR);
  if (file == -1) {
    auto error = storeErrno("unable to open stored object for reading");
    return llvm::joinErrors(std::move(error),
                            closeFile(handle, "stored object handle"));
  }

  if (llvm::Error error = closeFile(handle, "stored object handle"))
    return llvm::joinErrors(std::move(error), closeFile(file, "stored object"));
  return file;
}

llvm::Expected<int> openStoreDirectory(llvm::StringRef root) {
  const std::string path = root.str();
  int directory;
  do {
    directory =
        ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW);
  } while (directory == -1 && errno == EINTR);
  if (directory == -1)
    return storeErrno("unable to open required store root directory");
  return directory;
}

llvm::Expected<OpenedArtifactObject>
loadStoredObject(llvm::StringRef root, llvm::StringRef objectName) {
  auto directory = openStoreDirectory(root);
  if (!directory)
    return directory.takeError();
  return withDescriptor(
      *directory, "store directory",
      [&](int directory) -> llvm::Expected<OpenedArtifactObject> {
        auto file = openStoredObject(directory, objectName, ObjectOpen::Lookup);
        if (!file)
          return file.takeError();
        return withDescriptor(*file, "stored object", [](int file) {
          return readOpenedObject(file, "stored object", ObjectKind::Stored);
        });
      });
}

llvm::Error syncFile(int file, llvm::StringRef description,
                     ArtifactStore::Durability durability) {
  if (durability == ArtifactStore::Durability::Transient)
    return llvm::Error::success();
  int result;
  do {
    result = ::fsync(file);
  } while (result == -1 && errno == EINTR);
  if (result == -1)
    return storeErrno("unable to sync " + description);
  return llvm::Error::success();
}

std::error_code publishNoReplace(int source, int directory,
                                 llvm::StringRef objectName) {
  // Publish the validated inode rather than resolving its temporary path.
  const std::string sourcePath = "/proc/self/fd/" + std::to_string(source);
  const std::string name = objectName.str();
  int result;
  do {
    result = ::linkat(AT_FDCWD, sourcePath.c_str(), directory, name.c_str(),
                      AT_SYMLINK_FOLLOW);
  } while (result == -1 && errno == EINTR);
  if (result == -1)
    return llvm::errnoAsErrorCode();
  return std::error_code();
}

llvm::Error discardTemporary(llvm::sys::fs::TempFile &temporary) {
  if (llvm::Error error = temporary.discard())
    return storeIOError(llvm::errorToErrorCode(std::move(error)),
                        "unable to close and remove temporary object");
  return llvm::Error::success();
}

llvm::Expected<bool>
validateExistingObject(int directory, llvm::StringRef objectName,
                       const ArtifactIdentity &identity,
                       const detail::ArtifactIdentityPreimage &preimage,
                       ArtifactStore::Durability durability) {
  const std::string name = objectName.str();
  struct stat status;
  int inspected;
  do {
    inspected =
        ::fstatat(directory, name.c_str(), &status, AT_SYMLINK_NOFOLLOW);
  } while (inspected == -1 && errno == EINTR);
  if (inspected == -1) {
    if (errno == ENOENT)
      return false;
    return storeErrno("unable to inspect stored object");
  }
  auto existing =
      openStoredObject(directory, objectName, ObjectOpen::Publication);
  if (!existing)
    return existing.takeError();
  return withDescriptor(
      *existing, "existing object", [&](int file) -> llvm::Expected<bool> {
        auto object = validateStoredObjectAgainstPreimage(
            file, "existing object", identity, preimage, ObjectKind::Stored);
        if (!object)
          return object.takeError();
        if (llvm::Error error = syncFile(file, "existing object", durability))
          return std::move(error);
        return true;
      });
}

llvm::Error writeStoredObject(int file, int directory,
                              llvm::StringRef objectName,
                              const ArtifactIdentity &identity,
                              const detail::ArtifactIdentityPreimage &preimage,
                              ArtifactStore::Durability durability) {
  {
    llvm::raw_fd_ostream output(file, false);
    output.write(reinterpret_cast<const char *>(preimage.header.data()),
                 preimage.header.size());
    output.write(
        reinterpret_cast<const char *>(preimage.canonicalSemanticBytes.data()),
        preimage.canonicalSemanticBytes.size());
    output.flush();
    if (std::error_code error = output.error()) {
      output.clear_error();
      return storeIOError(error, "unable to write temporary object");
    }
  }

  if (llvm::Error error = syncFile(file, "temporary object", durability))
    return error;
  auto temporary = validateStoredObjectAgainstPreimage(
      file, "temporary object", identity, preimage, ObjectKind::Temporary);
  if (!temporary)
    return temporary.takeError();

  const std::error_code publishError =
      publishNoReplace(file, directory, objectName);
  if (!publishError) {
    auto published =
        openStoredObject(directory, objectName, ObjectOpen::Publication);
    if (!published)
      return published.takeError();
    return withDescriptor(
        *published, "published object", [&](int published) -> llvm::Error {
          auto status = regularFileStatus(published, ObjectKind::Stored,
                                          "published object");
          if (!status)
            return status.takeError();
          if (status->getUniqueID() != *temporary)
            return storeError("artifact_store_corruption",
                              "published object is not the validated inode");
          return llvm::Error::success();
        });
  }
  if (publishError != std::errc::file_exists)
    return storeIOError(publishError, "unable to publish object");

  auto existing = validateExistingObject(directory, objectName, identity,
                                         preimage, durability);
  if (!existing)
    return existing.takeError();
  if (!*existing)
    return storeIOError(
        std::make_error_code(std::errc::no_such_file_or_directory),
        "publication target disappeared: '" + objectName + "'");
  return llvm::Error::success();
}

} // namespace

char ArtifactError::ID;

void ArtifactError::prependContext(const llvm::Twine &context) {
  context_ = (context + ": " + context_).str();
}

void ArtifactError::log(llvm::raw_ostream &stream) const {
  stream << context_;
  llvm::StringError::log(stream);
}

llvm::Error artifactContentError(const llvm::Twine &message) {
  return llvm::make_error<ArtifactError>(ArtifactErrorKind::Content, message);
}

llvm::Error artifactContentError(llvm::Error error) {
  return llvm::handleErrors(
      std::move(error),
      [](std::unique_ptr<ArtifactError> failure) -> llvm::Error {
        return llvm::Error(std::move(failure));
      },
      [](const llvm::ErrorInfoBase &failure) -> llvm::Error {
        return llvm::make_error<ArtifactError>(ArtifactErrorKind::Content,
                                               failure.message(),
                                               failure.convertToErrorCode());
      });
}

llvm::Error addArtifactErrorContext(llvm::Error error,
                                    const llvm::Twine &context) {
  return llvm::handleErrors(
      std::move(error),
      [&](std::unique_ptr<ArtifactError> failure) -> llvm::Error {
        failure->prependContext(context);
        return llvm::Error(std::move(failure));
      },
      [&](std::unique_ptr<llvm::ErrorInfoBase> failure) -> llvm::Error {
        return llvm::joinErrors(llvm::createStringError(context),
                                llvm::Error(std::move(failure)));
      });
}

std::optional<ArtifactErrorKind>
classifyArtifactError(const llvm::Error &error) {
  std::optional<ArtifactErrorKind> kind;
  bool unclassified = false;
  llvm::visitErrors(error, [&](const llvm::ErrorInfoBase &failure) {
    if (!failure.isA<ArtifactError>())
      unclassified = true;
    else if (kind != ArtifactErrorKind::StoreIO)
      kind = static_cast<const ArtifactError &>(failure).kind();
  });
  if (unclassified && kind != ArtifactErrorKind::StoreIO)
    return std::nullopt;
  return kind;
}

llvm::Expected<ArtifactIdentity>
ArtifactStore::put(const ArtifactSchemaDescriptor &schema,
                   const CanonicalSemanticBytes &canonicalBytes) const {
  return put(finalizeArtifact(schema, canonicalBytes));
}

llvm::Expected<ArtifactIdentity>
ArtifactStore::put(const FinalizedArtifact &artifact) const {
  const auto preimage = detail::buildArtifactIdentityPreimage(
      artifact.schema(), artifact.canonicalBytes());
  const ArtifactIdentity &identity = artifact.identity();
  const std::string objectName = formatArtifactIdentityHex(identity);

  auto directoryOrError = openStoreDirectory(root_);
  if (!directoryOrError)
    return directoryOrError.takeError();
  return withDescriptor(
      *directoryOrError, "store directory",
      [&](int directory) -> llvm::Expected<ArtifactIdentity> {
        auto existing = validateExistingObject(directory, objectName, identity,
                                               preimage, durability_);
        if (!existing)
          return existing.takeError();
        if (!*existing) {
          llvm::SmallString<256> temporaryModel(root_);
          llvm::sys::path::append(temporaryModel, ".artifact-%%%%%%");
          auto temporaryOrError = llvm::sys::fs::TempFile::create(
              temporaryModel,
              llvm::sys::fs::owner_read | llvm::sys::fs::owner_write);
          if (!temporaryOrError)
            return storeIOError(
                llvm::errorToErrorCode(temporaryOrError.takeError()),
                "unable to create temporary object");
          llvm::sys::fs::TempFile &temporary = *temporaryOrError;
          auto publication =
              writeStoredObject(temporary.FD, directory, objectName, identity,
                                preimage, durability_);
          if (auto error = llvm::joinErrors(std::move(publication),
                                            discardTemporary(temporary)))
            return error;
        }

        if (llvm::Error error =
                syncFile(directory, "store directory", durability_))
          return error;
        return identity;
      });
}

llvm::Expected<CanonicalSemanticBytes>
ArtifactStore::get(const ArtifactSchemaDescriptor &expectedSchema,
                   const ArtifactIdentity &identity) const {
  return getExact(expectedSchema.identity, expectedSchema.version, identity);
}

llvm::Expected<CanonicalSemanticBytes>
ArtifactStore::get(const ArtifactRootReference &reference) const {
  return getExact(reference.schemaIdentity, reference.schemaVersion,
                  reference.artifact);
}

llvm::Expected<std::unique_ptr<const llvm::MemoryBuffer>>
ArtifactStore::getStoredObject(const ArtifactRootReference &reference) const {
  const std::string objectName = formatArtifactIdentityHex(reference.artifact);
  auto object = loadStoredObject(root_, objectName);
  if (!object)
    return object.takeError();
  auto parsed = validateStoredObject(*object, "stored object",
                                     reference.artifact, ObjectKind::Stored);
  if (!parsed)
    return parsed.takeError();
  if (parsed->schemaIdentity != reference.schemaIdentity ||
      parsed->schemaVersion != reference.schemaVersion)
    return storeError("artifact_schema_mismatch",
                      "stored object schema does not match exact reference");

  return std::move(object->preimage);
}

llvm::Expected<CanonicalSemanticBytes>
ArtifactStore::getExact(llvm::StringRef schemaIdentity,
                        SchemaVersion schemaVersion,
                        const ArtifactIdentity &identity) const {
  {
    std::lock_guard<std::mutex> lock(verifiedReads_->mutex);
    const auto found = verifiedReads_->entries.find(identity);
    if (found != verifiedReads_->entries.end()) {
      if (found->second.schemaIdentity != schemaIdentity)
        return storeError("artifact_schema_mismatch",
                          "stored object schema identity does not match "
                          "expected schema identity");
      if (found->second.schemaVersion != schemaVersion)
        return storeError("artifact_schema_mismatch",
                          "stored object schema version does not match "
                          "expected schema version");
      return found->second.bytes;
    }
  }
  const std::string objectName = formatArtifactIdentityHex(identity);
  auto object = loadStoredObject(root_, objectName);
  if (!object)
    return addArtifactErrorContext(
        object.takeError(),
        "artifact_store_lookup: "
        "schema='" +
            schemaIdentity + "' version=" + llvm::Twine(schemaVersion.major) +
            "." + llvm::Twine(schemaVersion.minor) + " identity='" +
            objectName + "'");
  auto parsed = validateStoredObject(*object, "stored object", identity,
                                     ObjectKind::Stored);
  if (!parsed)
    return parsed.takeError();

  if (parsed->schemaIdentity != schemaIdentity)
    return storeError("artifact_schema_mismatch",
                      "stored object schema identity does not match expected "
                      "schema identity");
  if (parsed->schemaVersion != schemaVersion)
    return storeError("artifact_schema_mismatch",
                      "stored object schema version does not match expected "
                      "schema version");

  // Aliasing the validated storage keeps the semantic slice and its framing
  // alive together without allocating another payload-sized buffer.
  const std::size_t size = object->preimage->getBufferSize();
  std::shared_ptr<const llvm::MemoryBuffer> preimage(
      std::move(object->preimage));
  CanonicalSemanticBytes verified(
      std::shared_ptr<const std::uint8_t>(
          std::move(preimage), parsed->canonicalSemanticBytes.data()),
      parsed->canonicalSemanticBytes.size());
  {
    VerifiedReadCache &cache = *verifiedReads_;
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (!cache.entries.count(identity)) {
      if (size <= verifiedReadByteBudget) {
        while (cache.retainedBytes + size > verifiedReadByteBudget &&
               !cache.order.empty()) {
          const auto evicted = cache.entries.find(cache.order.front());
          cache.retainedBytes -= evicted->second.preimageSize;
          cache.entries.erase(evicted);
          cache.order.pop_front();
        }
        cache.entries.emplace(
            identity,
            VerifiedRead{schemaIdentity.str(), schemaVersion, verified, size});
        cache.order.push_back(identity);
        cache.retainedBytes += size;
      }
    }
  }
  return verified;
}

} // namespace loom
