#include "NativeAllocatorRuntime.h"

#include "Common/LLVMCallBoundary.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"

#include <cstdlib>
#include <cstring>
#include <system_error>

#if defined(__linux__) && defined(__x86_64__)
#include <dlfcn.h>
#include <link.h>
#endif

namespace loom::sim {

llvm::json::Object nativeAllocatorRuntimeEvidenceJson(
    const NativeAllocatorRuntimeEvidence &proof) {
  llvm::json::Object result{{"libc_path", proof.libcPath},
                            {"libc_sha256", proof.libcSha256},
                            {"libstdcxx_path", proof.libstdcxxPath},
                            {"libstdcxx_sha256", proof.libstdcxxSha256},
                            {"classifier_digest", proof.classifierDigest},
                            {"malloc_debug_loaded", false},
                            {"ld_preload_empty", true},
                            {"ld_audit_empty", true},
                            {"allocator_interposed", false}};
  if (proof.projectionContractDigest)
    result["projection_contract_digest"] = *proof.projectionContractDigest;
  return result;
}

namespace native_detail {
namespace {

llvm::Error refusal(const llvm::Twine &detail) {
  return llvm::createStringError(std::make_error_code(std::errc::not_supported),
                                 "native_allocator_runtime_unsupported: " +
                                     detail);
}

#if defined(__linux__) && defined(__x86_64__)
constexpr llvm::StringLiteral libcPath("/usr/lib/x86_64-linux-gnu/libc.so.6");
constexpr llvm::StringLiteral libcSha256(
    "4ebb1967c395ca547dcfeaeeab7a2819724604a331aede44e8a749a7e1a4628e");
constexpr llvm::StringLiteral libstdcxxPath(LOOM_NATIVE_LIBSTDCXX_PATH);
constexpr llvm::StringLiteral libstdcxxSha256(
    "9581ad615b7c073423f57b69a3b148a89f8ea76fc909124211f9007909b807a6");

std::string canonicalPath(const char *path) {
  llvm::SmallString<256> resolved;
  if (!path || !*path || llvm::sys::fs::real_path(path, resolved))
    return {};
  return resolved.str().str();
}

llvm::StringRef loadedSoname(const dl_phdr_info &info) {
  ElfW(Addr) stringTable = 0;
  ElfW(Xword) stringBytes = 0;
  std::optional<ElfW(Xword)> name;
  for (unsigned i = 0; i != info.dlpi_phnum; ++i) {
    const auto &segment = info.dlpi_phdr[i];
    if (segment.p_type != PT_DYNAMIC)
      continue;
    auto *entries =
        reinterpret_cast<const ElfW(Dyn) *>(info.dlpi_addr + segment.p_vaddr);
    for (size_t j = 0; j != segment.p_memsz / sizeof(*entries); ++j) {
      const auto &entry = entries[j];
      if (entry.d_tag == DT_NULL)
        break;
      if (entry.d_tag == DT_STRTAB)
        stringTable = entry.d_un.d_ptr;
      else if (entry.d_tag == DT_STRSZ)
        stringBytes = entry.d_un.d_val;
      else if (entry.d_tag == DT_SONAME)
        name = entry.d_un.d_val;
    }
  }
  if (!stringTable || !name || *name >= stringBytes)
    return {};
  auto inLoadedSegment = [&](ElfW(Addr) address) {
    for (unsigned i = 0; i != info.dlpi_phnum; ++i) {
      const auto &segment = info.dlpi_phdr[i];
      auto base = info.dlpi_addr + segment.p_vaddr;
      if (segment.p_type == PT_LOAD && (segment.p_flags & PF_R) &&
          address >= base && address - base < segment.p_memsz &&
          stringBytes <= segment.p_memsz - (address - base))
        return true;
    }
    return false;
  };
  if (!inLoadedSegment(stringTable))
    stringTable += info.dlpi_addr;
  if (!inLoadedSegment(stringTable))
    return {};
  auto *start = reinterpret_cast<const char *>(stringTable + *name);
  auto *end =
      static_cast<const char *>(std::memchr(start, '\0', stringBytes - *name));
  return end ? llvm::StringRef(start, end - start) : llvm::StringRef();
}

struct LoadedLibraries {
  const char *failure = nullptr;
  bool libc = false;
  bool libstdcxx = false;
};

int inspectLibrary(dl_phdr_info *info, std::size_t, void *context) {
  auto &loaded = *static_cast<LoadedLibraries *>(context);
  llvm::StringRef basename = llvm::sys::path::filename(info->dlpi_name);
  const auto soname = loadedSoname(*info);
  if (basename.starts_with("libc_malloc_debug.so") ||
      soname.starts_with("libc_malloc_debug.so")) {
    loaded.failure = "malloc-debug DSO is loaded";
    return 1;
  }
  const bool isLibc = basename == "libc.so.6" || soname == "libc.so.6";
  if (!isLibc && !basename.starts_with("libstdc++.so") &&
      soname != "libstdc++.so.6")
    return 0;
  const llvm::StringRef expectedPath = isLibc ? libcPath : libstdcxxPath;
  const llvm::StringRef expectedHash = isLibc ? libcSha256 : libstdcxxSha256;
  const auto path = canonicalPath(info->dlpi_name);
  bool &found = isLibc ? loaded.libc : loaded.libstdcxx;
  if (found || path.empty() || path != expectedPath) {
    loaded.failure = "loaded libc or libstdc++ path differs from the pin";
    return 1;
  }
  auto file = llvm::MemoryBuffer::getFile(path, false, false);
  if (!file || llvm::toHex(llvm::SHA256::hash((*file)->getBuffer().bytes()),
                           true) != expectedHash) {
    loaded.failure = "loaded libc or libstdc++ hash differs from the pin";
    return 1;
  }
  // Compare executable mapped segments as well as hashing the file on disk.
  // A file replaced after the loader opened it cannot supply the loaded code.
  auto bytes = (*file)->getBuffer();
  for (unsigned i = 0; i != info->dlpi_phnum; ++i) {
    const auto &segment = info->dlpi_phdr[i];
    if (segment.p_type != PT_LOAD || !(segment.p_flags & PF_X))
      continue;
    if (segment.p_offset > bytes.size() ||
        segment.p_filesz > bytes.size() - segment.p_offset ||
        std::memcmp(
            reinterpret_cast<const void *>(info->dlpi_addr + segment.p_vaddr),
            bytes.data() + segment.p_offset, segment.p_filesz)) {
      loaded.failure = "mapped allocator code differs from the pinned file";
      return 1;
    }
  }
  found = true;
  return 0;
}
#endif

} // namespace

llvm::Expected<std::optional<NativeAllocatorRuntimeEvidence>>
verifyNativeAllocatorRuntime(const llvm::Module &module,
                             llvm::StringRef projectionContractDigest) {
  const auto contract = classifyNativeAllocatorContract(module);
  if (projectionContractDigest.empty() && !contract.requiresRuntimeCheck())
    return std::nullopt;
  std::string digest = contract.digest();
  if (!projectionContractDigest.empty() &&
      (!contract.eligible() || digest != projectionContractDigest))
    return refusal(
        "native module differs from its projected allocator contract");

#if defined(__linux__) && defined(__x86_64__)
  for (const char *name : {"LD_PRELOAD", "LD_AUDIT"})
    if (const char *value = std::getenv(name); value && *value)
      return refusal(llvm::Twine(name) + " is set");
  LoadedLibraries loaded;
  dl_iterate_phdr(inspectLibrary, &loaded);
  if (loaded.failure)
    return refusal(loaded.failure);
  if (!loaded.libc || !loaded.libstdcxx)
    return refusal("pinned libc and libstdc++ must both be loaded");

  for (const auto &symbol : nativeAllocatorSymbols) {
    void *address = dlsym(RTLD_DEFAULT, symbol.name.data());
    void *versioned =
        dlvsym(RTLD_DEFAULT, symbol.name.data(), symbol.version.data());
    const bool hook = symbol.kind == NativeAllocatorSymbolKind::Hook;
    if (!address && !versioned && hook)
      continue;
    const llvm::StringRef expected =
        symbol.name.starts_with("_Z") ? libstdcxxPath : libcPath;
    auto fromPinnedLibrary = [&](void *binding) {
      Dl_info owner{};
      return binding && dladdr(binding, &owner) &&
             canonicalPath(owner.dli_fname) == expected;
    };
    if (hook ? (address && !fromPinnedLibrary(address)) ||
                   (versioned && !fromPinnedLibrary(versioned))
             : address != versioned || !fromPinnedLibrary(address))
      return refusal("allocator symbol has an interposing provider: " +
                     symbol.name);
  }
  return NativeAllocatorRuntimeEvidence{
      libcPath.str(),
      libcSha256.str(),
      libstdcxxPath.str(),
      libstdcxxSha256.str(),
      std::move(digest),
      projectionContractDigest.empty()
          ? std::nullopt
          : std::optional<std::string>(projectionContractDigest.str())};
#else
  return refusal("the audited allocator requires a Linux x86-64 host");
#endif
}

} // namespace native_detail
} // namespace loom::sim
