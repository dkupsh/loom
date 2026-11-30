#ifndef LOOM_SIMULATOR_NATIVEALLOCATORRUNTIME_H
#define LOOM_SIMULATOR_NATIVEALLOCATORRUNTIME_H

#include "Simulator/NativeSimulationOracle.h"

namespace llvm {
class Module;
}

namespace loom::sim::native_detail {

llvm::Expected<std::optional<NativeAllocatorRuntimeEvidence>>
verifyNativeAllocatorRuntime(const llvm::Module &module,
                             llvm::StringRef projectionContractDigest);

} // namespace loom::sim::native_detail

#endif // LOOM_SIMULATOR_NATIVEALLOCATORRUNTIME_H
