#ifndef LOOM_RUNTIME_GUESTSTACKABI_H
#define LOOM_RUNTIME_GUESTSTACKABI_H

#include <cstdint>

namespace loom::runtime {

inline constexpr std::uint64_t guestInvocationStackBytes = 64 * 1024;
inline constexpr std::uint64_t hostPrepassStagingBytes =
    guestInvocationStackBytes / 4;

} // namespace loom::runtime

#endif
