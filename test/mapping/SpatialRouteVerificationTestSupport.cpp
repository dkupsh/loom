#include "SpatialRouteVerificationTestSupport.h"

#include "Fabric/Identity/FabricRefBytes.h"
#include "Mapping/IR/RouteTreeVerification.h"

#include "mlir/IR/Builders.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <utility>

namespace {

[[noreturn]] void fail(llvm::StringRef message) {
  llvm::errs() << "spatial route verification test: " << message << '\n';
  std::exit(1);
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    fail(llvm::toString(value.takeError()));
  return std::move(*value);
}

void requireSuccess(llvm::Error error) {
  if (error)
    fail(llvm::toString(std::move(error)));
}

} // namespace

void loom::test::rejectUnattachedSwitchBranch(
    ::mapping::SpatialOp root, const ArtifactStore &store,
    const mapping::FinalizedSpatialMapping &mapping,
    const fabric::FabricArtifactView &fabric) {
  auto *context = root.getContext();
  const auto routes = mapping.view().routeTrees();
  const auto occupied = [&](const auto &endpoint) {
    return llvm::any_of(routes, [&](const auto &route) {
      return llvm::any_of(route.nodes, [&](const auto &node) {
        return node.endpoint == endpoint;
      });
    });
  };
  for (auto [ordinal, route] : llvm::enumerate(
           root.getBody().front().getOps<::mapping::RouteTreeOp>())) {
    for (const auto &node : routes[ordinal].nodes) {
      const auto branch = llvm::find_if(
          fabric.physicalTraversals(), [&](const auto &traversal) {
            return traversal.reference.kind() ==
                       loom::fabric::FabricPhysicalTraversalKind::
                           SwitchTraversal &&
                   llvm::is_contained(traversal.sources, node.endpoint) &&
                   traversal.destinations.size() == 1 &&
                   !occupied(traversal.destinations.front());
          });
      if (branch == fabric.physicalTraversals().end())
        continue;
      const auto bytes = loom::fabric::canonicalFabricBytes(branch->reference);
      const std::vector<std::int8_t> signedBytes(bytes.begin(), bytes.end());
      auto traversal = ::mapping::FabricPhysicalTraversalRefAttr::get(
          context, mlir::DenseI8ArrayAttr::get(context, signedBytes));
      mlir::OpBuilder builder(context);
      builder.setInsertionPointToEnd(&route.getBody().front());
      ::mapping::RouteNodeOp::create(builder, route.getLoc(),
                                     routes[ordinal].nodes.size(),
                                     builder.getI64IntegerAttr(node.ordinal),
                                     traversal, builder.getArrayAttr({}));
      const auto &schema = loom::mapping::mappingArtifactSchema;
      const auto identity = take(store.put(
          schema,
          take(loom::mapping::writeCanonicalSpatialMappingAssembly(root))));
      auto imported = loom::mapping::importSpatialMapping(
          {schema.identity.str(), schema.version, identity}, store);
      if (imported)
        fail("strict SpatialMapping import accepted a sink-free switch branch");
      requireSuccess(
          llvm::handleErrors(imported.takeError(),
                             [](const loom::mapping::SinkFreeRouteLeaf &) {}));
      return;
    }
  }
  fail("switch route fixture has no unused outgoing crosspoint");
}
