#include "Dataflow/IR/DataflowOps.h"
#include "Dataflow/IR/DataflowServiceSchema.h"
#include "Dataflow/IR/OperationSchema.h"
#include "Fabric/IR/ImplementationFamily.h"

#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <set>

int main() {
  // Compute matching can only use schemas enabled by a Fabric implementation
  // family. Memory matching uses the canonical service schema of the actor.
  // Read the generated op-class name: several schemas can use one MLIR op.
  const llvm::StringRef names[] = {
#define LOOM_OPERATION_SCHEMA(Name, Id, WireTag, OpClass, ActorKind,           \
                              SemanticsCase, SelectorKind, SelectorValue,      \
                              ElementwiseDecomposable)                         \
  OpClass::getOperationName(),
#include "Dataflow/IR/OperationSchemas.inc"
  };
  assert(std::size(names) == dataflow::operationSchemaCount());
  std::set<llvm::StringRef> operations;
  for (std::uint32_t i = 0; i < std::size(names); ++i) {
    const auto schema = static_cast<dataflow::OperationSchemaId>(i);
    if (!fabric::implementationFamiliesFor(schema).empty()) {
      operations.insert(names[i]);
      continue;
    }
    if (dataflow::actorKind(schema) ==
        dataflow::CanonicalDataflowActorKind::Memory) {
      auto service = dataflow::semantics::getMemoryServiceKind(schema);
      if (!service) {
        llvm::consumeError(service.takeError());
        continue;
      }
      operations.insert(names[i]);
    }
  }
  if (operations.count("Composite") != 0)
    return 1;
  llvm::json::Array result;
  for (const auto name : operations)
    result.push_back(name);
  result.push_back("Composite");
  llvm::outs() << llvm::formatv("{0:2}\n",
                                llvm::json::Value(std::move(result)));
}
