#ifndef LOOM_TEST_FRONTEND_OWNERSHIPTESTFABRIC_H
#define LOOM_TEST_FRONTEND_OWNERSHIPTESTFABRIC_H

#include "ADG/Builtin.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"

inline const loom::fabric::FinalizedFabricRoot &builtinOwnershipTestFabric() {
  static const auto design = [] {
    llvm::SmallString<128> directory;
    if (auto error = llvm::sys::fs::createUniqueDirectory(
            "loom-ownership-test-fabric", directory))
      llvm::report_fatal_error(llvm::Twine("cannot create test Fabric store: ") +
                               error.message());
    llvm::scope_exit cleanup(
        [&] { (void)llvm::sys::fs::remove_directories(directory); });
    loom::ArtifactStore store(directory,
                              loom::ArtifactStore::Durability::Transient);
    auto fabric =
        loom::adg::buildBuiltinTarget(store, loom::adg::BuiltinTargetPreset::Small);
    if (!fabric)
      llvm::report_fatal_error(llvm::Twine(llvm::toString(fabric.takeError())));
    return std::move(*fabric);
  }();
  return design.roots().front();
}

#endif
