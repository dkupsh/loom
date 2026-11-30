#ifndef LOOM_MAPPING_ARTIFACT_ROUTETREEVERIFICATION_H
#define LOOM_MAPPING_ARTIFACT_ROUTETREEVERIFICATION_H

#include "Common/ArtifactStore.h"

#include "llvm/Support/Error.h"

namespace loom::mapping {

class SinkFreeRouteLeaf final
    : public llvm::ErrorInfo<SinkFreeRouteLeaf, ArtifactError> {
public:
  inline static char ID = 0;

  SinkFreeRouteLeaf()
      : ErrorInfo(ArtifactErrorKind::Content,
                  "route tree retains a sink-free leaf") {}
};

inline llvm::Error verifyRouteTreeLeaf(bool hasChild, bool hasSink) {
  if (!hasChild && !hasSink)
    return llvm::make_error<SinkFreeRouteLeaf>();
  return llvm::Error::success();
}

} // namespace loom::mapping

#endif // LOOM_MAPPING_ARTIFACT_ROUTETREEVERIFICATION_H
