#ifndef LOOM_SYNTHETIC_MANIFEST_H
#define LOOM_SYNTHETIC_MANIFEST_H

#include "Synthetic/Generation.h"

namespace loom::synthetic::detail {

llvm::Error validateRecord(const WorkloadRecord &record);
std::string workloadName(const WorkloadRequest &request);
bool sizeInRange(std::uint64_t observed, std::uint64_t target);

} // namespace loom::synthetic::detail

#endif // LOOM_SYNTHETIC_MANIFEST_H
