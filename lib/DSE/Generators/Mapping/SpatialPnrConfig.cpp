#include "DSE/SpatialPnrConfig.h"

namespace loom::dse {

llvm::Expected<pnr::ResolvedPnrConfigView>
projectDseSpatialPnrConfigView(const ResolvedConfig &config) {
  if (auto error = validateDseSpatialPnrProjection(config))
    return std::move(error);
  return pnr::projectResolvedSpatialPnrConfigView(config);
}

llvm::Expected<pnr::ResolvedPnrConfigView>
adoptDseSpatialPnrConfigView(llvm::ArrayRef<std::uint8_t> bytes,
                             const ComponentViewDigest &digest) {
  return pnr::adoptResolvedSpatialPnrConfigView(
      pnr::resolvedSpatialPnrConfigSchemaDescriptorBytes(), bytes, digest);
}

ResolvedDseConfigViewContract dseSpatialPnrConfigViewContract() {
  return {pnr::resolvedSpatialPnrConfigSchemaDescriptorBytes(),
          [](llvm::ArrayRef<std::uint8_t> bytes,
             const ComponentViewDigest &digest) -> llvm::Error {
            auto view = adoptDseSpatialPnrConfigView(bytes, digest);
            if (!view)
              return view.takeError();
            return llvm::Error::success();
          }};
}

} // namespace loom::dse
