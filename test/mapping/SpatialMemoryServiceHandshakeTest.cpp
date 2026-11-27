#include "SpatialMemoryMappingArtifactTestSupport.h"

#include "llvm/Support/raw_ostream.h"

namespace loom::test {
void checkSpatialCorrectionMemoryClaims();
}

int main() {
  loom::test::completeMemorySpatialMappingRoundTrip(false);
  loom::test::completeMemorySpatialMappingRoundTrip(true);
  loom::test::checkSpatialCorrectionMemoryClaims();
  llvm::outs() << "spatial memory-service handshake tests passed\n";
  return 0;
}
