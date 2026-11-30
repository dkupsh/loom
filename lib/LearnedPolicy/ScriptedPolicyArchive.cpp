#include "ScriptedPolicyArchive.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Endian.h"

#include <algorithm>

namespace loom::learned {
namespace {

using llvm::support::endian::read16le;
using llvm::support::endian::read32le;
using llvm::support::endian::read64le;

enum class ZipSignature : std::uint32_t {
  LocalFile = 0x04034b50,
  DirectoryFile = 0x02014b50,
  DirectoryEnd = 0x06054b50,
  DirectoryEnd64 = 0x06064b50,
  EndLocator64 = 0x07064b50,
};

bool hasSignature(std::string_view bytes, ZipSignature signature) {
  return bytes.size() >= sizeof(std::uint32_t) &&
         read32le(bytes.data()) == static_cast<std::uint32_t>(signature);
}

constexpr std::size_t zipEndBytes = 22;
constexpr std::size_t zipEnd64Bytes = 56;
constexpr std::size_t zipEndLocator64Bytes = 20;
constexpr std::size_t zipDirectoryFileBytes = 46;
constexpr std::size_t zipLocalFileBytes = 30;

bool matchesEnd64(std::string_view trailer, std::size_t offset,
                  std::size_t size, std::size_t count) {
  if (trailer.size() != zipEnd64Bytes + zipEndLocator64Bytes ||
      !hasSignature(trailer, ZipSignature::DirectoryEnd64) ||
      !hasSignature(trailer.substr(zipEnd64Bytes), ZipSignature::EndLocator64))
    return false;
  const auto *end = trailer.data();
  const auto *locator = end + zipEnd64Bytes;
  return read64le(end + 4) == zipEnd64Bytes - 12 && read32le(end + 16) == 0 &&
         read32le(end + 20) == 0 && read64le(end + 24) == count &&
         read64le(end + 32) == count && read64le(end + 40) == size &&
         read64le(end + 48) == offset && read32le(locator + 4) == 0 &&
         read64le(locator + 8) == offset + size && read32le(locator + 16) == 1;
}

bool matchesLocalFile(std::string_view files, const char *entry,
                      std::string_view name) {
  const auto offset = read32le(entry + 42);
  if (offset > files.size())
    return false;
  const auto local = files.substr(offset);
  if (local.size() < zipLocalFileBytes ||
      !hasSignature(local, ZipSignature::LocalFile) ||
      read16le(local.data() + 6) != read16le(entry + 8) ||
      read16le(local.data() + 8) != read16le(entry + 10) ||
      read16le(local.data() + 26) != name.size())
    return false;
  const std::size_t headerBytes =
      zipLocalFileBytes + name.size() + read16le(local.data() + 28);
  return headerBytes <= local.size() &&
         read32le(entry + 20) <= local.size() - headerBytes &&
         local.substr(zipLocalFileBytes, name.size()) == name;
}

bool isDebugRecord(llvm::StringRef path) {
  return path.starts_with("code/") && path.ends_with(".debug_pkl");
}

bool isCodeRecord(llvm::StringRef path) {
  return path.starts_with("code/") && !isDebugRecord(path);
}

bool isTensorStorage(llvm::StringRef path) {
  return path.starts_with("data/") || path.starts_with("constants/");
}

void hashRecord(llvm::SHA256 &hash,
                caffe2::serialize::PyTorchStreamReader &reader,
                const std::string &path) {
  const auto [data, size] = reader.getRecord(path);
  hashPolicyLength(hash, size);
  hash.update(
      llvm::ArrayRef(static_cast<const std::uint8_t *>(data.get()), size));
}

} // namespace

void hashPolicyLength(llvm::SHA256 &hash, std::uint64_t length) {
  std::array<std::uint8_t, sizeof(length)> bytes;
  llvm::support::endian::write64be(bytes.data(), length);
  hash.update(bytes);
}

ScriptedPolicyError checkPolicyZip(std::string_view archive) {
  if (archive.size() > maximumCorrectionPolicyPayloadBytes)
    return ScriptedPolicyError::PayloadTooLarge;
  if (archive.size() < zipEndBytes ||
      !hasSignature(archive, ZipSignature::LocalFile))
    return ScriptedPolicyError::TorchFailure;

  const auto end = archive.substr(archive.size() - zipEndBytes);
  const auto *footer = end.data();
  const std::size_t count = read16le(footer + 10);
  const std::size_t size = read32le(footer + 12);
  const std::size_t offset = read32le(footer + 16);
  const auto beforeEnd = archive.substr(0, archive.size() - zipEndBytes);
  if (!hasSignature(end, ZipSignature::DirectoryEnd) ||
      read16le(footer + 4) != 0 || read16le(footer + 6) != 0 ||
      read16le(footer + 8) != count || read16le(footer + 20) != 0 ||
      offset > beforeEnd.size() || size > beforeEnd.size() - offset ||
      count == 0 || count > size / zipDirectoryFileBytes)
    return ScriptedPolicyError::TorchFailure;
  // The reader takes the directory from a zip64 trailer whenever the bytes
  // before the end record start with a locator signature. Accept such a
  // signature only as the trailer that names the directory validated here.
  const auto trailer = beforeEnd.substr(offset + size);
  const bool locator =
      beforeEnd.size() >= zipEndLocator64Bytes &&
      hasSignature(beforeEnd.substr(beforeEnd.size() - zipEndLocator64Bytes),
                   ZipSignature::EndLocator64);
  if (trailer.empty() ? locator : !matchesEnd64(trailer, offset, size, count))
    return ScriptedPolicyError::TorchFailure;

  const auto files = archive.substr(0, offset);
  auto directory = archive.substr(offset, size);
  std::size_t expandedBytes = 0;
  llvm::StringSet<> names;
  llvm::StringRef root;
  for (std::size_t index = 0; index < count; ++index) {
    if (directory.size() < zipDirectoryFileBytes ||
        !hasSignature(directory, ZipSignature::DirectoryFile))
      return ScriptedPolicyError::TorchFailure;
    const auto *entry = directory.data();
    const auto flags = read16le(entry + 8);
    const auto method = read16le(entry + 10);
    const auto compressedLength = read32le(entry + 20);
    const auto length = read32le(entry + 24);
    const auto nameBytes = read16le(entry + 28);
    // torch.jit.save writes no directory extra fields or entry comments.
    const std::size_t entryBytes = zipDirectoryFileBytes + nameBytes;
    if (entryBytes > directory.size() || read16le(entry + 30) != 0 ||
        read16le(entry + 32) != 0 || read16le(entry + 34) != 0 ||
        (flags & ~0x0808u) != 0 || (method != 0 && method != 8))
      return ScriptedPolicyError::TorchFailure;
    if (length > maximumCorrectionPolicyPayloadBytes - expandedBytes)
      return ScriptedPolicyError::PayloadTooLarge;
    if (method == 0 && compressedLength != length)
      return ScriptedPolicyError::TorchFailure;
    expandedBytes += length;
    const llvm::StringRef name =
        directory.substr(zipDirectoryFileBytes, nameBytes);
    const auto [prefix, record] = name.split('/');
    if (index == 0)
      root = prefix;
    if (prefix.empty() || prefix != root || record.empty() ||
        name.contains('\0') || !names.insert(name.lower()).second ||
        !matchesLocalFile(files, entry, name))
      return ScriptedPolicyError::TorchFailure;
    directory.remove_prefix(entryBytes);
  }
  return directory.empty() ? ScriptedPolicyError::None
                           : ScriptedPolicyError::TorchFailure;
}

ScriptedPolicyArchiveHashes
hashPolicyArchive(caffe2::serialize::PyTorchStreamReader &reader) {
  auto records = reader.getAllRecords();
  std::sort(records.begin(), records.end());
  std::uint64_t codeBytes = 0;
  for (const auto &path : records)
    if (isCodeRecord(path))
      codeBytes += sizeof(std::uint64_t) + reader.getRecordSize(path);

  llvm::SHA256 architecture;
  hashPolicyLength(architecture, codeBytes);
  for (const auto &path : records)
    if (isCodeRecord(path))
      hashRecord(architecture, reader, path);

  // Pin record names and deserialization metadata in addition to code bytes.
  // Tensor storage data is free, but metadata fixes the size of each storage.
  auto loadRecords = architecture;
  for (const auto &path : records) {
    if (path == policyContractRecord || path == ".data/serialization_id" ||
        isDebugRecord(path))
      continue;
    hashPolicyLength(loadRecords, path.size());
    loadRecords.update(path);
    if (isCodeRecord(path))
      continue;
    if (isTensorStorage(path))
      hashPolicyLength(loadRecords, reader.getRecordSize(path));
    else
      hashRecord(loadRecords, reader, path);
  }
  return {architecture, loadRecords.final()};
}

} // namespace loom::learned
