#ifndef LOOM_PNR_SPATIALCONSTRUCTIONCHECKS_H
#define LOOM_PNR_SPATIALCONSTRUCTIONCHECKS_H

#include <cstdlib>

namespace loom::pnr::detail {

inline bool verifyActionDomainUpdates() {
  static const bool enabled = [] {
    const char *value = std::getenv("LOOM_PNR_VERIFY_ACTION_DOMAIN");
    return value != nullptr && value[0] != '0';
  }();
  return enabled;
}

inline bool verifyTagContinuityExtension() {
  static const bool enabled = [] {
    const char *value = std::getenv("LOOM_PNR_VERIFY_TAG_CONTINUITY");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

} // namespace loom::pnr::detail

#endif // LOOM_PNR_SPATIALCONSTRUCTIONCHECKS_H
