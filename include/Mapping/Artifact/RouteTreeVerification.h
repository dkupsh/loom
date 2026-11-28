#ifndef LOOM_MAPPING_ARTIFACT_ROUTETREEVERIFICATION_H
#define LOOM_MAPPING_ARTIFACT_ROUTETREEVERIFICATION_H

#include "llvm/Support/Error.h"

namespace loom::mapping {

class SinkFreeRouteLeaf final : public llvm::ErrorInfo<SinkFreeRouteLeaf> {
public:
  inline static char ID = 0;

  void log(llvm::raw_ostream &stream) const override {
    stream << "route tree retains a sink-free leaf";
  }
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }
};

inline llvm::Error verifyRouteTreeLeaf(bool hasChild, bool hasSink) {
  if (!hasChild && !hasSink)
    return llvm::make_error<SinkFreeRouteLeaf>();
  return llvm::Error::success();
}

} // namespace loom::mapping

#endif // LOOM_MAPPING_ARTIFACT_ROUTETREEVERIFICATION_H
