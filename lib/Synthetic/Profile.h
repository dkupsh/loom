#ifndef LOOM_SYNTHETIC_PROFILE_H
#define LOOM_SYNTHETIC_PROFILE_H

#include "Synthetic/Generation.h"

namespace loom::synthetic::detail {

llvm::Error verifyProfile(const GenerationOptions &options);
llvm::json::Object frontendProfile();
llvm::json::Object oracleProfile();

llvm::ArrayRef<llvm::StringRef> frontendFlags();
llvm::ArrayRef<llvm::StringRef> oracleFlags();

/// Execute without a shell, disk capture, or process-wide current-directory
/// changes.
llvm::Expected<std::string> execute(llvm::StringRef program,
                                    llvm::ArrayRef<llvm::StringRef> arguments,
                                    llvm::StringRef temporaryDirectory = {});
llvm::Error writeFile(llvm::StringRef path, llvm::StringRef bytes);
llvm::Expected<Digest> digestFile(llvm::StringRef path);

} // namespace loom::synthetic::detail

#endif // LOOM_SYNTHETIC_PROFILE_H
