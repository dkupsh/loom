#ifndef LOOM_FRONTEND_RAISING_STRUCTUREDRAISING_H
#define LOOM_FRONTEND_RAISING_STRUCTUREDRAISING_H

#include "Frontend/IR/StructuredProgramArtifact.h"

#include "llvm/Support/Error.h"

#include <memory>

namespace llvm {
class Module;
} // namespace llvm

namespace loom::raising {

/// Controls mechanical LLVM-to-S0 raising only. Candidate-generating SCF
/// transforms intentionally remain outside this boundary.
struct StructuredRaisingOptions {
  bool allowUnregisteredDialects = false;
  bool verifyEach = true;
  bool applyPassManagerCommandLineOptions = false;
};

/// Canonicalizes exact call targets before LLVM import or native capture.
/// Uses explicit locally bound symbol aliases, pinned LLVM constant proofs,
/// and per-site exact callback bindings.
llvm::Error canonicalizeExactLlvmCalls(llvm::Module &module);

/// Imports one verified LLVM module, performs the exact mechanical raising
/// pipeline, and publishes the resulting immutable Structured Program view.
llvm::Expected<frontend::StructuredProgramCandidate>
raiseLlvmModuleToStructuredProgram(std::unique_ptr<llvm::Module> module,
                                   StructuredRaisingOptions options = {});

/// Runs the same mechanical raising transaction while retaining source
/// provenance and nonbinding candidate targets before finalization erases
/// locations and transient hints from canonical bytes.
llvm::Expected<frontend::FinalizedStructuredProgramProjection>
raiseLlvmModuleToStructuredProgramWithProjection(
    std::unique_ptr<llvm::Module> module,
    StructuredRaisingOptions options = {});

} // namespace loom::raising

#endif // LOOM_FRONTEND_RAISING_STRUCTUREDRAISING_H
