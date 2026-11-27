#include "Profile.h"

#include "Common/LoadedLibraries.h"
#include "Frontend/ContentRevision.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <sys/mman.h>
#include <unistd.h>

#include <map>

namespace loom::synthetic::detail {
namespace {

using llvm::StringRef;
using llvm::Twine;

constexpr StringRef clangRelease = "24.0.0git";
constexpr StringRef compilerRevision =
    "6279700538792da0c5a08e17babfe9b6e824c69f";
constexpr StringRef clangSha =
    "eb38172a2d5807bee2968217c8ea33b79f2f0c3280fe7629301ef3ab6620e676";
constexpr StringRef frontendRevision =
    "72080ad53c437b4c57815fe25748a98aeefe113ef436fb8cfabed8aa8ae2b2ed";
constexpr StringRef driverLibrariesSha =
    "c0a777f86811d71baf94eecde4af375e6f9c68ee77fcba0f8dead347e5330e0d";
constexpr StringRef projectionPassSha =
    "167bc388530fba84560d7250ecd185adbef3b3d93e8d09f610af9d56bed4eb19";
constexpr StringRef systemRelease =
    "GNU C Library 2.35 (Ubuntu 2.35-0ubuntu3.18)";
constexpr StringRef frontendTarget = "riscv64-unknown-elf";
constexpr StringRef hostTarget = "x86_64-unknown-linux-gnu";

constexpr StringRef frontendArguments[] = {
    "--target=riscv64-unknown-elf",
    "-march=rv64imafdc_zicsr_zifencei_zfh",
    "-mabi=lp64d",
    "-mcmodel=medany",
    "-mcpu=generic-rv64",
    "-std=c17",
    "-O1",
    "-gline-tables-only",
    "-ffp-contract=off",
    "-fno-math-errno",
    "-emit-llvm",
    "-S",
};
constexpr StringRef oracleArguments[] = {
    "--target=x86_64-unknown-linux-gnu",
    "-std=c17",
    "-O2",
    "-ffp-contract=off",
    "-fno-math-errno",
    "-Wl,--no-as-needed",
    "-lm",
};

struct LibraryPin {
  StringRef name, digest;
};
constexpr LibraryPin libraries[] = {
    {"libLLVM.so.24.0git",
     "d5019ccd7de66877029e01a9d3ed8a646dcf19621ecfc4c86f2cd28fa2dc1c24"},
    {"libclang-cpp.so.24.0git",
     "a8859cb504fafa0efe50d00df8d7e85b38b9b0c0428690d9be50a2d6a4dfaea2"},
    {"libc.so.6",
     "4ebb1967c395ca547dcfeaeeab7a2819724604a331aede44e8a749a7e1a4628e"},
    {"libm.so.6",
     "045fdb0436a8fb0d651f039e3444a9cbffc011d379c82b979cebf43571053eca"},
};

constexpr LibraryPin nativeLibraries[] = {
    libraries[0],
    libraries[2],
    libraries[3],
    {"ld-linux-x86-64.so.2",
     "a87fec14aeedb537d0b2a80c6a3308b82e774d86541dff4654a75ab1fd22df0a"},
    {"libMLIR.so.24.0git",
     "10386547413509f8a5f0f9f50a4dd7fd0c9d309a11f910ae985ab82990801054"},
    {"libcrypto.so.3",
     "615b3325f260f0ff8b13f9d1a1ebbec0e617df7f4ad24da6a8da22e2eac66adb"},
    {"libdl.so.2",
     "9cb9b7e3171939e7409e26773f44f3f22e200ec2e6936a5d7484a4f9b81d92f2"},
    {"libedit.so.0",
     "422928b3ffdd02ce611b44eba488405fe97f2f8f9b427755f240d1c37790f81b"},
    {"libgcc_s.so.1",
     "e1e904051f77f9569c2ea53c83bb4083c26575e0fbd4010e46f1cb8b21037ad1"},
    {"libncurses.so.6",
     "15e9977acadb25bbe3f3e9c0704efc2acdcc12895d69b349dfda3bfd89c969a4"},
    {"libpthread.so.0",
     "fbed9505adacada2abb37c6b43be2df6de81e742712c6025694ba48de62c7e78"},
    {"libstdc++.so.6",
     "9581ad615b7c073423f57b69a3b148a89f8ea76fc909124211f9007909b807a6"},
    {"libtinfo.so.6",
     "759a5278296f817fdf8d9f8b65881126dda3229ec1bdd40a0f1fe940c6ac1d03"},
    {"libzstd.so.1",
     "e32f1e98942e91193d137ae9d460adf8e8cfbf504c8a8aedfb5825576d53a801"},
};

llvm::Error mismatch(const Twine &message) {
  return llvm::createStringError(
      std::make_error_code(std::errc::invalid_argument),
      ("synthetic profile mismatch: " + message).str());
}

llvm::Error checkDigest(StringRef path, StringRef expected) {
  auto actual = digestFile(path);
  if (!actual)
    return mismatch(Twine(path) + ": " + llvm::toString(actual.takeError()));
  if (hexDigest(*actual) != expected)
    return mismatch(Twine(path) + " has SHA-256 " + hexDigest(*actual) +
                    ", expected " + expected);
  return llvm::Error::success();
}

llvm::Error checkLibraries(StringRef executable,
                           llvm::ArrayRef<LibraryPin> pins) {
  auto ldd = llvm::sys::findProgramByName("ldd");
  if (!ldd)
    return mismatch("cannot resolve the system ldd");
  auto listing = execute(*ldd, {executable});
  if (!listing)
    return mismatch(llvm::toString(listing.takeError()));
  for (const LibraryPin &library : pins) {
    std::optional<StringRef> path;
    for (StringRef line : llvm::split(StringRef(*listing), '\n')) {
      auto [name, rest] = line.trim().split(" => ");
      if (name == library.name)
        path = rest.split(" (").first;
    }
    if (!path)
      return mismatch(Twine(executable) + " does not resolve " + library.name);
    if (auto error = checkDigest(*path, library.digest))
      return error;
  }
  return llvm::Error::success();
}

using LibraryPaths = std::map<std::string, std::string>;

llvm::Expected<LibraryPaths> libraryPaths(const llvm::json::Array &paths) {
  LibraryPaths libraries;
  for (const auto &entry : paths) {
    auto path = entry.getAsString();
    if (!path || !llvm::sys::path::is_absolute(*path) ||
        !libraries.emplace(llvm::sys::path::filename(*path).str(), path->str())
             .second)
      return mismatch("invalid or ambiguous loaded library path");
  }
  return libraries;
}

llvm::Error verifyNativeLibraries() {
  auto loaded = libraryPaths(loom::loadedLibraryPaths());
  if (!loaded)
    return loaded.takeError();
  for (const auto &pin : nativeLibraries) {
    const auto found = loaded->find(pin.name.str());
    if (found == loaded->end())
      return mismatch(Twine("native frontend has not loaded ") + pin.name);
    if (auto error = checkDigest(found->second, pin.digest))
      return error;
  }
  return llvm::Error::success();
}

llvm::Error verifyDriverLibraries(StringRef driver) {
  auto report = execute(driver, {"--loom-frontend-libraries"});
  if (!report)
    return mismatch("driver loaded-library query failed: " +
                    llvm::toString(report.takeError()));
  auto json = llvm::json::parse(*report);
  if (!json)
    return mismatch("driver library evidence: " +
                    llvm::toString(json.takeError()));
  const auto *object = json->getAsObject();
  const auto *paths = object ? object->getArray("loaded") : nullptr;
  const auto pass =
      object ? object->getString("candidate_projection") : std::nullopt;
  const auto payload =
      object ? object->getString("relocatable_payload") : std::nullopt;
  if (!paths || !pass || !payload || object->size() != 3)
    return mismatch("driver loaded-library evidence has unexpected fields");
  auto loaded = libraryPaths(*paths);
  if (!loaded)
    return loaded.takeError();
  for (StringRef provider : {*pass, *payload}) {
    const auto found = loaded->find(llvm::sys::path::filename(provider).str());
    if (found == loaded->end() || found->second != provider)
      return mismatch(Twine("driver has not loaded frontend pass ") + provider);
  }
  if (auto error = checkDigest(*pass, projectionPassSha))
    return error;
  llvm::SHA256 hash;
  for (const auto &[name, path] : *loaded) {
    auto digest = digestFile(path);
    if (!digest)
      return mismatch(Twine(path) + ": " + llvm::toString(digest.takeError()));
    hash.update(name + " " + hexDigest(*digest) + "\n");
  }
  auto actual = hexDigest(hash.final());
  if (actual != driverLibrariesSha)
    return mismatch(Twine("driver loaded-library inventory has SHA-256 ") +
                    actual + ", expected " + driverLibrariesSha);
  return llvm::Error::success();
}

llvm::json::Array flagJson(llvm::ArrayRef<StringRef> flags) {
  llvm::json::Array result;
  for (StringRef flag : flags)
    result.push_back(flag);
  return result;
}

struct Capture {
  explicit Capture(const char *name) : fd(memfd_create(name, MFD_CLOEXEC)) {}
  ~Capture() {
    if (fd >= 0)
      close(fd);
  }
  Capture(const Capture &) = delete;
  Capture &operator=(const Capture &) = delete;

  std::string redirectPath() const {
    return "/proc/" + std::to_string(getpid()) + "/fd/" + std::to_string(fd);
  }
  llvm::Expected<std::string> read() const {
    auto bytes = llvm::MemoryBuffer::getFile(redirectPath());
    if (!bytes)
      return llvm::errorCodeToError(bytes.getError());
    return (*bytes)->getBuffer().str();
  }

  int fd;
};

} // namespace

llvm::ArrayRef<StringRef> frontendFlags() { return frontendArguments; }
llvm::ArrayRef<StringRef> oracleFlags() { return oracleArguments; }

llvm::json::Object frontendProfile() {
  llvm::json::Array flags = flagJson(frontendFlags());
  flags.push_back("-ffile-prefix-map=<attempt-directory>=/synthetic");
  flags.push_back("-fdebug-compilation-dir=/synthetic");
  llvm::json::Object linked;
  for (const auto &library : nativeLibraries)
    linked[library.name] = library.digest;
  return llvm::json::Object{{"compiler_revision", compilerRevision},
                            {"frontend_revision", frontendRevision},
                            {"native_libraries", std::move(linked)},
                            {"driver_libraries_sha256", driverLibrariesSha},
                            {"candidate_projection_sha256", projectionPassSha},
                            {"target", frontendTarget},
                            {"flags", std::move(flags)}};
}

llvm::json::Object oracleProfile() {
  llvm::json::Object linked;
  for (const auto &library : libraries)
    linked[library.name] = library.digest;
  return llvm::json::Object{{"compiler_release", clangRelease},
                            {"compiler_executable_sha256", clangSha},
                            {"c_library_release", systemRelease},
                            {"math_library_release", systemRelease},
                            {"target", hostTarget},
                            {"flags", flagJson(oracleFlags())},
                            {"linked_libraries", std::move(linked)}};
}

llvm::Error verifyProfile(const GenerationOptions &options) {
  if (StringRef(LOOM_ACTUAL_FRONTEND_REVISION) != frontendRevision)
    return mismatch("native frontend revision " LOOM_ACTUAL_FRONTEND_REVISION +
                    Twine(" differs from ") + frontendRevision);
  if (auto error = verifyNativeLibraries())
    return error;
  if (auto error = checkDigest(options.clang, clangSha))
    return error;
  if (auto error = checkLibraries(options.clang, libraries))
    return error;
  auto version = execute(options.clang, {"--version"});
  if (!version)
    return mismatch(llvm::toString(version.takeError()));
  if (!StringRef(*version).starts_with(
          ("clang version " + Twine(clangRelease)).str()) ||
      !StringRef(*version).contains(compilerRevision) ||
      !StringRef(*version).contains(("Target: " + Twine(hostTarget)).str()))
    return mismatch("pinned compiler release, revision or host target differs");
  for (const auto &library :
       llvm::ArrayRef<LibraryPin>(libraries).drop_front(2)) {
    auto flag = "-print-file-name=" + library.name.str();
    auto path = execute(options.clang, {oracleArguments[0], flag});
    if (!path)
      return mismatch(llvm::toString(path.takeError()));
    if (auto error = checkDigest(StringRef(*path).trim(), library.digest))
      return error;
  }
  auto driver = execute(options.loomCc, {"--loom-frontend-revision"});
  if (!driver)
    return mismatch(Twine("source frontend revision query failed: ") +
                    llvm::toString(driver.takeError()));
  if (StringRef(*driver).trim() != frontendRevision)
    return mismatch(Twine("source frontend revision differs: ") +
                    StringRef(*driver).trim());
  auto driverVersion = execute(options.loomCc, {"--version"});
  if (!driverVersion)
    return mismatch(llvm::toString(driverVersion.takeError()));
  if (!StringRef(*driverVersion).contains(compilerRevision))
    return mismatch("source compiler revision differs");
  return verifyDriverLibraries(options.loomCc);
}

llvm::Expected<std::string> execute(StringRef program,
                                    llvm::ArrayRef<StringRef> arguments,
                                    StringRef temporaryDirectory) {
  Capture output("loom-stdout"), errors("loom-stderr");
  if (output.fd < 0 || errors.fd < 0)
    return llvm::errorCodeToError(
        std::error_code(errno, std::generic_category()));
  const auto outPath = output.redirectPath(), errPath = errors.redirectPath();
  const std::optional<StringRef> redirects[] = {StringRef(), outPath, errPath};
  llvm::SmallVector<StringRef, 16> args{program};
  llvm::append_range(args, arguments);
  std::string message;
  llvm::SmallVector<StringRef, 4> env{"LC_ALL=C", "TZ=UTC",
                                      "PATH=/usr/bin:/bin"};
  const auto tmp = "TMPDIR=" + temporaryDirectory.str();
  if (!temporaryDirectory.empty())
    env.push_back(tmp);
  const int status = llvm::sys::ExecuteAndWait(program, args, env, redirects,
                                               180, 0, &message);
  if (status != 0) {
    auto diagnostic = errors.read();
    if (!diagnostic)
      return diagnostic.takeError();
    return llvm::createStringError(
        std::errc::io_error, "%s exited %d%s%s%s",
        llvm::sys::path::filename(program).str().c_str(), status,
        message.empty() ? "" : ": ", message.c_str(), diagnostic->c_str());
  }
  return output.read();
}

llvm::Error writeFile(StringRef path, StringRef bytes) {
  std::error_code error;
  llvm::raw_fd_ostream stream(path, error, llvm::sys::fs::OF_None);
  if (error)
    return llvm::createStringError(error, path);
  stream << bytes;
  stream.close();
  if (stream.has_error()) {
    error = stream.error();
    stream.clear_error();
    return llvm::createStringError(error, path);
  }
  return llvm::Error::success();
}
llvm::Expected<Digest> digestFile(StringRef path) {
  auto bytes = llvm::MemoryBuffer::getFile(path);
  if (!bytes)
    return llvm::errorCodeToError(bytes.getError());
  llvm::SHA256 hash;
  hash.update((*bytes)->getBuffer());
  return hash.final();
}

} // namespace loom::synthetic::detail
