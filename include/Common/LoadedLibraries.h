#ifndef LOOM_COMMON_LOADEDLIBRARIES_H
#define LOOM_COMMON_LOADEDLIBRARIES_H

#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#if defined(__linux__)
#include <link.h>
#endif

namespace loom {

/// A snapshot of paths reported by the current process's dynamic loader.
inline llvm::json::Array loadedLibraryPaths() {
  llvm::json::Array paths;
#if defined(__linux__)
  dl_iterate_phdr(
      [](dl_phdr_info *object, size_t, void *result) {
        llvm::StringRef path(object->dlpi_name);
        if (!path.empty() && path != "linux-vdso.so.1")
          static_cast<llvm::json::Array *>(result)->push_back(path.str());
        return 0;
      },
      &paths);
#endif
  return paths;
}

inline bool reportFrontendRuntime(int argc, char **argv,
                                  llvm::StringRef revision) {
  if (argc != 2)
    return false;
  llvm::StringRef option(argv[1]);
  if (option == "--loom-frontend-revision") {
    llvm::outs() << revision << '\n';
    return true;
  }
  if (option == "--loom-frontend-libraries") {
    llvm::outs() << llvm::json::Value(
                        llvm::json::Object{{"loaded", loadedLibraryPaths()}})
                 << '\n';
    return true;
  }
  return false;
}

} // namespace loom

#endif // LOOM_COMMON_LOADEDLIBRARIES_H
