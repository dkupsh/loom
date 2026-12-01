#ifndef LOOM_DATAFLOW_IR_CALLBACKHEAPSTORAGE_H
#define LOOM_DATAFLOW_IR_CALLBACKHEAPSTORAGE_H

#include "Common/LLVMCallBoundary.h"

#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <optional>
#include <set>

namespace dataflow::detail {

/// A flow-insensitive projection of storage in the resolved application
/// closure. Heap allocations are whole objects. Constant byte offsets keep
/// distinct pointer fields of a local descriptor from being conflated.
class CallbackHeapStorage {
  struct Location {
    mlir::Value object;
    std::optional<int64_t> offset;

    bool operator==(const Location &other) const {
      return object == other.object && offset == other.offset;
    }
  };

  struct Origins {
    llvm::SmallVector<Location, 2> locations;
    bool unknown = false;
  };

  class AliasTags;
  std::unique_ptr<AliasTags> aliasTags;
  const loom::LLVMCallBoundary &boundary;
  mlir::SymbolTableCollection &symbols;
  mlir::DataLayout layout;
  llvm::DenseMap<mlir::Value, Origins> origins;
  llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value>> aliases;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Value>> callResults;
  llvm::SmallPtrSet<mlir::Value, 8> heapObjects;
  llvm::SmallPtrSet<mlir::Operation *, 16> returnsToUnknown;
  llvm::DenseMap<mlir::Operation *, unsigned> operationOrder;
  std::set<unsigned> *pending = nullptr;
  struct StoreLocation {
    std::optional<int64_t> offset;
    mlir::LLVM::StoreOp store;
  };
  llvm::SmallVector<mlir::LLVM::StoreOp> stores;
  llvm::DenseMap<mlir::Value, llvm::SmallVector<StoreLocation>> writes;
  llvm::SmallPtrSet<mlir::Operation *, 8> projectedAccessors;
  llvm::SmallPtrSet<mlir::Value, 8> copiedObjects;
  llvm::SmallVector<mlir::Operation *> transfers;

  Origins get(mlir::Value value) const;
  static bool mergeOrigins(Origins &current, const Origins &incoming);
  bool merge(mlir::Value result, const Origins &incoming);
  bool propagate(mlir::Operation *operation);
  Origins shift(mlir::LLVM::GEPOp gep, Origins base) const;
  Origins read(mlir::LLVM::LoadOp load, const Origins &address) const;
  std::optional<Origins> evaluateAccessor(mlir::Value value,
                                          mlir::CallOpInterface call,
                                          mlir::LLVM::LLVMFuncOp callee,
                                          unsigned depth = 0) const;
  bool copiesWithinHeap(mlir::LLVM::StoreOp store) const;
  // Each check below records the bases from which an address distance
  // indexes. closeObjects admits them only when its finished closure covers
  // their storage, so the indexed pointers are aliases with checked uses.
  bool tracksStoredPointerLoads(mlir::LLVM::StoreOp store,
                               const Location &destination,
                               llvm::SmallVectorImpl<mlir::Value> &bases) const;
  bool isDistanceOnly(mlir::Value distance,
                      llvm::SmallVectorImpl<mlir::Value> &bases,
                      bool address = false) const;
  bool readsAddressOnly(mlir::LLVM::LoadOp load,
                        llvm::SmallVectorImpl<mlir::Value> &bases) const;
  bool isClosedAddressUse(mlir::OpOperand &use, bool containsCallback,
                          llvm::SmallVectorImpl<mlir::Value> &bases,
                          llvm::SmallVectorImpl<mlir::Value> &objects) const;
  bool closeObjects(llvm::ArrayRef<mlir::Value> contents, bool followTransfers,
                    llvm::ArrayRef<mlir::Value> indexedBases = {}) const;
  bool followContent(mlir::Value object,
                     llvm::SmallVectorImpl<mlir::Value> &objects,
                     llvm::SmallVectorImpl<mlir::Value> &values) const;

public:
  CallbackHeapStorage(
      mlir::ModuleOp module, mlir::LLVM::LLVMFuncOp entry,
      const llvm::SmallPtrSetImpl<mlir::Operation *> &reachable,
      const llvm::SmallPtrSetImpl<mlir::Operation *> &callbackEntries,
      const loom::LLVMCallBoundary &boundary,
      mlir::SymbolTableCollection &symbols);

  ~CallbackHeapStorage();

  bool followStoredAddress(mlir::LLVM::StoreOp store,
                           llvm::SmallVectorImpl<mlir::Value> &addresses) const;

  bool followStoredCallback(mlir::Value address,
                            llvm::SmallVectorImpl<mlir::Value> &values) const;
};

} // namespace dataflow::detail

#endif // LOOM_DATAFLOW_IR_CALLBACKHEAPSTORAGE_H
