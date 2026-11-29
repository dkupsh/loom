// Tokenize residual `llvm.load` / `llvm.store` ops inside construction-local
// `dataflow.graph` bodies into `dataflow.load` / `dataflow.store`. A selected
// root-relative access becomes capability-plus-index and loses its pointer
// arithmetic; an unmarked access retains the exact typed pointer expression.
// One graph memory input names the object-scoped service selected by the
// address root; the enclosing thread materializes that service before launch.

#include "Frontend/Lowering/GraphMemoryAddressing.h"
#include "Frontend/Lowering/LoopIndependence.h"
#include "Frontend/Lowering/Passes.h"

#include "GraphMemoryLowering.h"
#include "GraphRegionLowering.h"
#include "StreamOrdinal.h"

#include "Common/IndexWidth.h"
#include "Common/PointerLayout.h"
#include "Dataflow/IR/DataflowDialect.h"
#include "Dataflow/IR/DataflowOps.h"
#include "Dataflow/IR/OperationSchemaCodec.h"
#include "Frontend/IR/LoomDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace {

bool isGraphPtrBlockArg(::mlir::Value v, ::dataflow::GraphOp graph) {
  auto blockArg = ::llvm::dyn_cast<::mlir::BlockArgument>(v);
  if (!blockArg || blockArg.getOwner() != &graph.getBody().front())
    return false;
  return ::llvm::isa<::mlir::LLVM::LLVMPointerType>(blockArg.getType());
}

// The distinguished leading `none` block argument is the graph start firing
// token; it is separate from the payload-only FunctionType.
::mlir::Value getThreadCtrl(::dataflow::GraphOp graph) {
  ::mlir::Block &entry = graph.getBody().front();
  if (entry.getNumArguments() == 0)
    return {};
  ::mlir::Value first = entry.getArgument(0);
  return ::llvm::isa<::mlir::NoneType>(first.getType()) ? first
                                                        : ::mlir::Value{};
}

struct ImportedViewKey {
  ::mlir::Value ptr;
  ::mlir::Type elem;
  bool operator==(const ImportedViewKey &o) const {
    return ptr == o.ptr && elem == o.elem;
  }
};

struct ImportedViewKeyInfo {
  static ImportedViewKey getEmptyKey() { return {{}, {}}; }
  static ImportedViewKey getTombstoneKey() {
    return {::mlir::Value::getFromOpaquePointer((void *)1),
            ::mlir::Type::getFromOpaquePointer((void *)1)};
  }
  static unsigned getHashValue(const ImportedViewKey &k) {
    return ::llvm::hash_combine(::mlir::hash_value(k.ptr),
                                ::mlir::hash_value(k.elem));
  }
  static bool isEqual(const ImportedViewKey &a, const ImportedViewKey &b) {
    return a == b;
  }
};

::mlir::Value resolvePointerServiceRoot(
    ::mlir::Value pointer, ::dataflow::GraphOp graph,
    const ::loom::lowering::PointerServiceBindings &bindings = ::loom::lowering::PointerServiceBindings()) {
  return ::loom::lowering::resolveMemoryServiceBoundaryRoot(
      pointer,
      [&](::mlir::Value value) { return isGraphPtrBlockArg(value, graph); },
      bindings);
}

::mlir::FailureOr<::mlir::Type> storageElementType(::mlir::Operation *access,
                                                   ::mlir::Type dataType) {
  if (auto vector = ::llvm::dyn_cast<::mlir::VectorType>(dataType)) {
    if (vector.isScalable() || vector.getRank() == 0 ||
        vector.getNumElements() == 0) {
      access->emitError(
          "LLVM vector memory access requires a fixed nonempty lane shape");
      return ::mlir::failure();
    }
    return vector.getElementType();
  }
  auto pointerType = ::llvm::dyn_cast<::mlir::LLVM::LLVMPointerType>(dataType);
  if (!pointerType)
    return dataType;
  ::llvm::Expected<::loom::PointerLayout> layout =
      ::loom::resolvePointerLayout(access, pointerType.getAddressSpace());
  if (!layout) {
    access->emitError() << ::llvm::toString(layout.takeError());
    return ::mlir::failure();
  }
  if (layout->kind != ::loom::PointerLayoutKind::StableIntegral) {
    access->emitError(
        "pointer payload requires a stable integral representation provider");
    return ::mlir::failure();
  }
  return ::mlir::IntegerType::get(access->getContext(),
                                  layout->representationBits);
}

::mlir::FailureOr<::mlir::Value>
materializeLocalByteAddress(::mlir::Operation *access,
                            const ::loom::frontend::analysis::ResolvedLinearMemoryAddress
                                &resolved,
                            ::mlir::OpBuilder &builder) {
  if (resolved.elementAllocByteCount == 0 ||
      resolved.elementAllocByteCount >
          static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
      resolved.byteBias % static_cast<std::int64_t>(
                              resolved.elementAllocByteCount) != 0)
    return access->emitError(
        "loom-lower-graph-memory: local address is not element-aligned"),
           ::mlir::FailureOr<::mlir::Value>(::mlir::failure());

  const unsigned arithmeticBits = resolved.addressBitWidth;
  if (arithmeticBits == 0 || arithmeticBits > ::mlir::IntegerType::kMaxWidth)
    return access->emitError(
        "loom-lower-graph-memory: local address width is not representable"),
           ::mlir::FailureOr<::mlir::Value>(::mlir::failure());
  auto integerType = builder.getIntegerType(arithmeticBits);
  auto constant = [&](std::int64_t value) -> ::mlir::Value {
    return ::mlir::arith::ConstantOp::create(
        builder, access->getLoc(), integerType,
        builder.getIntegerAttr(integerType, value));
  };
  auto toArithmetic = [&](::mlir::Value value) -> ::mlir::Value {
    if (::llvm::isa<::mlir::IndexType>(value.getType()))
      return ::mlir::arith::IndexCastOp::create(builder, access->getLoc(),
                                                integerType, value);
    auto source = ::llvm::dyn_cast<::mlir::IntegerType>(value.getType());
    if (!source || !source.isSignless() || source.getWidth() > arithmeticBits)
      return {};
    if (source.getWidth() == arithmeticBits)
      return value;
    return ::mlir::arith::ExtSIOp::create(builder, access->getLoc(), integerType,
                                          value);
  };

  ::mlir::Value result = constant(resolved.byteBias);
  for (const auto &term : resolved.terms) {
    ::mlir::Value index = toArithmetic(term.index);
    if (!index)
      return access->emitError(
                 "loom-lower-graph-memory: local address index width is "
                 "not representable"),
             ::mlir::FailureOr<::mlir::Value>(::mlir::failure());
    if (term.byteStride != 1) {
      ::mlir::Value scale = constant(term.byteStride);
      auto multiply = ::mlir::arith::MulIOp::create(
          builder, access->getLoc(), index, scale);
      multiply.setOverflowFlags(::mlir::arith::IntegerOverflowFlags::nsw);
      index = multiply;
    }
    auto add = ::mlir::arith::AddIOp::create(builder, access->getLoc(), result,
                                             index);
    add.setOverflowFlags(::mlir::arith::IntegerOverflowFlags::nsw);
    result = add;
  }
  if (resolved.byteToElementShift != 0) {
    ::mlir::Value shift = constant(resolved.byteToElementShift);
    auto divide = ::mlir::arith::ShRSIOp::create(
        builder, access->getLoc(), result, shift);
    divide.setIsExact(true);
    result = divide;
  }
  return ::mlir::arith::IndexCastOp::create(builder, access->getLoc(),
                                            builder.getIndexType(), result)
      .getResult();
}

::mlir::Value getImportedMemrefView(
    ::dataflow::GraphOp graph,
    ::llvm::DenseMap<ImportedViewKey, ::mlir::Value, ImportedViewKeyInfo>
        &cache,
    ::mlir::Value ptr, ::mlir::Type elem, ::mlir::Location loc) {
  if (!isGraphPtrBlockArg(ptr, graph))
    return {};
  ImportedViewKey key{ptr, elem};
  if (auto it = cache.find(key); it != cache.end())
    return it->second;
  auto memrefTy = ::mlir::MemRefType::get({::mlir::ShapedType::kDynamic}, elem);
  ::mlir::BlockArgument view =
      graph.getBody().front().addArgument(memrefTy, loc);
  cache.try_emplace(key, view);
  return view;
}

struct CanonicalMemoryPort {
  ::loom::lowering::GraphMemoryInputSource source;
  ::mlir::Type type;
  ::mlir::Value transientValue;
  ::mlir::DictionaryAttr attrs;
  std::vector<std::uint8_t> typeKey;
};

::mlir::LogicalResult normalizeGraphMemoryPorts(
    ::dataflow::GraphOp graph,
    const ::llvm::DenseMap<ImportedViewKey, ::mlir::Value, ImportedViewKeyInfo>
        &importedViews,
    ::llvm::SmallVectorImpl<::loom::lowering::GraphMemoryInputSource>
        *sources) {
  ::llvm::ArrayRef<int32_t> segments = graph.getInputSegmentSizes();
  unsigned valueCount = static_cast<unsigned>(segments[0]);
  unsigned streamCount = static_cast<unsigned>(segments[1]);
  unsigned memoryCount = static_cast<unsigned>(segments[2]);
  unsigned firstMemoryInput = valueCount + streamCount;
  ::mlir::Block &entry = graph.getBody().front();

  ::llvm::SmallVector<::mlir::BlockArgument, 4> oldMemoryArgs;
  oldMemoryArgs.reserve(memoryCount);
  for (unsigned ordinal = 0; ordinal < memoryCount; ++ordinal)
    oldMemoryArgs.push_back(entry.getArgument(1 + firstMemoryInput + ordinal));

  ::mlir::Builder builder(graph.getContext());
  ::llvm::SmallVector<CanonicalMemoryPort, 4> ports;
  for (unsigned ordinal = 0; ordinal < memoryCount; ++ordinal) {
    ::mlir::BlockArgument source = oldMemoryArgs[ordinal];
    ::mlir::DictionaryAttr attrs =
        ::mlir::function_interface_impl::getArgAttrDict(
            graph, firstMemoryInput + ordinal);
    if (!attrs)
      attrs = builder.getDictionaryAttr({});

    auto appendPort = [&](::loom::lowering::GraphMemoryInputSource source,
                          ::mlir::Type type,
                          ::mlir::Value transient) -> ::mlir::LogicalResult {
      ::llvm::Expected<::loom::CanonicalSemanticBytes> encoded =
          ::dataflow::encodeCanonicalType(type);
      if (!encoded)
        return graph.emitError("cannot encode canonical graph memory type ")
               << type << ": " << ::llvm::toString(encoded.takeError());
      ports.push_back({source, type, transient, attrs,
                       std::vector<std::uint8_t>(encoded->bytes().begin(),
                                                 encoded->bytes().end())});
      return ::mlir::success();
    };

    if (::llvm::isa<::mlir::MemRefType, ::mlir::UnrankedMemRefType>(
            source.getType())) {
      if (::mlir::failed(appendPort(
              {::loom::lowering::GraphMemoryInputSourceKind::ExistingMemory,
               ordinal},
              source.getType(), source)))
        return ::mlir::failure();
      continue;
    }
    return graph.emitError("memory input #")
           << ordinal
           << " is not an explicit memory capability: " << source.getType();
  }

  ::llvm::DenseMap<::mlir::Value, unsigned> viewCounts;
  for (const auto &imported : importedViews)
    ++viewCounts[imported.first.ptr];
  for (const auto &imported : importedViews) {
    auto pointer = ::llvm::dyn_cast<::mlir::BlockArgument>(imported.first.ptr);
    if (!pointer || pointer.getOwner() != &entry ||
        pointer.getArgNumber() == 0 || pointer.getArgNumber() > valueCount)
      return graph.emitError(
          "pointer-addressed service root is not a graph value input");
    // One view retains its source root's distinctness. Multiple typed views
    // of that root can overlap, so none may claim a distinct hazard partition.
    ::llvm::SmallVector<::mlir::NamedAttribute, 1> portAttrs;
    if (viewCounts.lookup(imported.first.ptr) == 1)
      if (::mlir::DictionaryAttr pointerAttrs =
              ::mlir::function_interface_impl::getArgAttrDict(
                  graph, pointer.getArgNumber() - 1))
        if (::mlir::Attribute noAlias = pointerAttrs.get("llvm.noalias"))
          portAttrs.push_back(builder.getNamedAttr("llvm.noalias", noAlias));
    ::mlir::DictionaryAttr attrs = builder.getDictionaryAttr(portAttrs);
    ::llvm::Expected<::loom::CanonicalSemanticBytes> encoded =
        ::dataflow::encodeCanonicalType(imported.second.getType());
    if (!encoded)
      return graph.emitError("cannot encode pointer service memory type ")
             << imported.second.getType() << ": "
             << ::llvm::toString(encoded.takeError());
    ports.push_back(
        {{::loom::lowering::GraphMemoryInputSourceKind::PointerService,
          pointer.getArgNumber() - 1},
         imported.second.getType(),
         imported.second,
         attrs,
         std::vector<std::uint8_t>(encoded->bytes().begin(),
                                   encoded->bytes().end())});
  }

  ::llvm::sort(ports, [](const CanonicalMemoryPort &lhs,
                         const CanonicalMemoryPort &rhs) {
    if (lhs.source.kind != rhs.source.kind)
      return lhs.source.kind < rhs.source.kind;
    if (lhs.source.sourceOrdinal != rhs.source.sourceOrdinal)
      return lhs.source.sourceOrdinal < rhs.source.sourceOrdinal;
    return std::lexicographical_compare(lhs.typeKey.begin(), lhs.typeKey.end(),
                                        rhs.typeKey.begin(), rhs.typeKey.end());
  });

  ::llvm::SmallVector<::mlir::DictionaryAttr, 8> argumentAttrs;
  argumentAttrs.reserve(firstMemoryInput + ports.size());
  for (unsigned index = 0; index < firstMemoryInput; ++index) {
    ::mlir::DictionaryAttr attrs =
        ::mlir::function_interface_impl::getArgAttrDict(graph, index);
    argumentAttrs.push_back(attrs ? attrs : builder.getDictionaryAttr({}));
  }

  for (auto [index, port] : ::llvm::enumerate(ports)) {
    auto arg = entry.insertArgument(1 + firstMemoryInput + index, port.type,
                                    graph.getLoc());
    port.transientValue.replaceAllUsesWith(arg);
    argumentAttrs.push_back(port.attrs);
  }

  ::llvm::BitVector erase(entry.getNumArguments());
  for (::mlir::BlockArgument arg : oldMemoryArgs)
    erase.set(arg.getArgNumber());
  for (const auto &view : importedViews)
    erase.set(::llvm::cast<::mlir::BlockArgument>(view.second).getArgNumber());
  entry.eraseArguments(erase);

  ::llvm::SmallVector<::mlir::Type, 8> inputTypes;
  inputTypes.reserve(firstMemoryInput + ports.size());
  ::llvm::ArrayRef<::mlir::Type> oldInputs =
      graph.getFunctionType().getInputs();
  inputTypes.append(oldInputs.begin(), oldInputs.begin() + firstMemoryInput);
  for (const CanonicalMemoryPort &port : ports)
    inputTypes.push_back(port.type);
  graph.setFunctionType(builder.getFunctionType(
      inputTypes, graph.getFunctionType().getResults()));
  ::llvm::SmallVector<int32_t, 3> normalizedSegments{
      static_cast<int32_t>(valueCount), static_cast<int32_t>(streamCount),
      static_cast<int32_t>(ports.size())};
  graph.setInputSegments(normalizedSegments);
  ::mlir::function_interface_impl::setAllArgAttrDicts(graph, argumentAttrs);

  if (sources) {
    sources->clear();
    for (const CanonicalMemoryPort &port : ports)
      sources->push_back(port.source);
  }
  return ::mlir::success();
}

// Per-graph rewrite state bundle, threaded through tryRewriteOne to
// keep the call sites concise.
struct RewriteCtx {
  ::dataflow::GraphOp graph;
  ::mlir::Value ctrl;
  unsigned indexBits = 0;
  ::loom::lowering::PointerServiceBindings pointerServices;
  ::llvm::DenseMap<ImportedViewKey, ::mlir::Value, ImportedViewKeyInfo>
      importedViews;
  struct LocalAllocation {
    ::mlir::Value bytes;
    std::uint64_t byteCount = 0;
    bool aggregate = false;
  };
  ::llvm::DenseMap<::mlir::Value, LocalAllocation> localAllocations;
  ::llvm::DenseMap<ImportedViewKey, ::mlir::Value, ImportedViewKeyInfo>
      localViews;
};

::mlir::Type getAllocaLeafType(::mlir::Type type) {
  while (auto array = ::llvm::dyn_cast<::mlir::LLVM::LLVMArrayType>(type))
    type = array.getElementType();
  return type;
}

bool hasOnlyLocalAllocationUses(::mlir::Value base) {
  ::llvm::SmallVector<::mlir::Value> pending{base};
  while (!pending.empty()) {
    ::mlir::Value pointer = pending.pop_back_val();
    for (::mlir::OpOperand &use : pointer.getUses()) {
      ::mlir::Operation *user = use.getOwner();
      if (auto gep = ::llvm::dyn_cast<::mlir::LLVM::GEPOp>(user)) {
        pending.push_back(gep.getResult());
        continue;
      }
      if (::llvm::isa<::mlir::LLVM::LifetimeStartOp,
                      ::mlir::LLVM::LifetimeEndOp>(user))
        continue;
      if (auto load = ::llvm::dyn_cast<::mlir::LLVM::LoadOp>(user);
          load && load.getAddr() == pointer)
        continue;
      if (auto store = ::llvm::dyn_cast<::mlir::LLVM::StoreOp>(user);
          store && &store.getAddrMutable() == &use)
        continue;
      return false;
    }
  }
  return true;
}

::mlir::LogicalResult materializeLocalAllocations(RewriteCtx &ctx,
                                                  ::mlir::OpBuilder &builder) {
  ::llvm::SmallVector<::mlir::LLVM::AllocaOp, 8> allocas;
  ctx.graph.getBody().walk(
      [&](::mlir::LLVM::AllocaOp alloca) { allocas.push_back(alloca); });
  if (allocas.empty())
    return ::mlir::success();

  ::mlir::Block &entry = ctx.graph.getBody().front();
  builder.setInsertionPointToStart(&entry);
  for (::mlir::LLVM::AllocaOp alloca : allocas) {
    ::mlir::Type leaf = getAllocaLeafType(alloca.getElemType());
    auto aggregate = ::llvm::dyn_cast<::mlir::LLVM::LLVMStructType>(leaf);
    const bool scalar = ::llvm::isa<::mlir::IntegerType, ::mlir::Float16Type,
                                    ::mlir::BFloat16Type, ::mlir::Float32Type,
                                    ::mlir::Float64Type>(leaf);
    if (!scalar && (!aggregate || aggregate.isOpaque()))
      return alloca.emitOpError(
          "loom-lower-graph-memory: LLVM alloca type has no local storage "
          "representation");
    if (aggregate &&
        (alloca->getBlock() != &entry || !hasOnlyLocalAllocationUses(alloca)))
      return alloca.emitOpError(
          "loom-lower-graph-memory: local aggregate alloca must be "
          "nonescaping and allocated at graph entry");
    const auto byteCount =
        ::loom::frontend::analysis::projectFixedAllocationByteCount(alloca);
    if (!byteCount || *byteCount == 0 ||
        *byteCount > static_cast<std::uint64_t>(std::numeric_limits<int64_t>::max()))
      return alloca.emitOpError(
          "loom-lower-graph-memory: local alloca has no representable byte "
          "extent");
    auto byteType = ::mlir::IntegerType::get(ctx.graph.getContext(), 8);
    auto memrefType = ::mlir::MemRefType::get(
        {static_cast<int64_t>(*byteCount)}, byteType);
    ::mlir::IntegerAttr alignment;
    if (aggregate) {
      auto bytes =
          ::loom::frontend::analysis::projectAllocationAlignment(alloca);
      if (!bytes || *bytes == 0 ||
          *bytes >
              static_cast<std::uint64_t>(std::numeric_limits<int64_t>::max()))
        return alloca.emitOpError(
            "loom-lower-graph-memory: local aggregate alloca has no "
            "representable alignment");
      alignment = builder.getI64IntegerAttr(*bytes);
    }
    auto allocation = ::mlir::memref::AllocOp::create(
        builder, alloca.getLoc(), memrefType, ::mlir::ValueRange{}, alignment);
    ctx.localAllocations.try_emplace(
        alloca.getRes(),
        RewriteCtx::LocalAllocation{allocation.getMemref(), *byteCount,
                                    static_cast<bool>(aggregate)});
  }
  return ::mlir::success();
}

std::optional<std::uint64_t>
fixedStorageElementByteCount(::mlir::Operation *scope, ::mlir::Type type) {
  ::llvm::TypeSize size = ::mlir::DataLayout::closest(scope).getTypeSize(type);
  if (size.isScalable() || size.getFixedValue() == 0)
    return std::nullopt;
  return size.getFixedValue();
}

::mlir::Value getLocalMemrefView(RewriteCtx &ctx, ::mlir::Value root,
                                 ::mlir::Type element,
                                 ::mlir::Location loc,
                                 ::mlir::OpBuilder &builder) {
  ImportedViewKey key{root, element};
  if (auto it = ctx.localViews.find(key); it != ctx.localViews.end())
    return it->second;
  auto allocation = ctx.localAllocations.find(root);
  if (allocation == ctx.localAllocations.end())
    return {};
  auto elementBytes = fixedStorageElementByteCount(ctx.graph, element);
  if (!elementBytes || *elementBytes == 0 ||
      (!allocation->second.aggregate &&
       allocation->second.byteCount % *elementBytes != 0))
    return {};
  // A typed view covers complete elements. Any trailing aggregate bytes
  // belong to the same allocation and remain accessible through byte views.
  const std::uint64_t extent = allocation->second.byteCount / *elementBytes;
  if (extent == 0 ||
      extent > static_cast<std::uint64_t>(std::numeric_limits<int64_t>::max()))
    return {};
  auto resultType = ::mlir::MemRefType::get(
      {static_cast<int64_t>(extent)}, element);
  ::mlir::OpBuilder::InsertionGuard guard(builder);
  if (allocation->second.aggregate)
    builder.setInsertionPointAfter(allocation->second.bytes.getDefiningOp());
  auto zero = ::mlir::arith::ConstantIndexOp::create(builder, loc, 0);
  auto view = ::mlir::memref::ViewOp::create(
      builder, loc, resultType, allocation->second.bytes, zero, {});
  ctx.localViews.try_emplace(key, view.getResult());
  return view.getResult();
}

void ensurePointerValueServices(RewriteCtx &ctx) {
  ::llvm::DenseSet<::mlir::Value> representedPointers;
  for (const auto &view : ctx.importedViews)
    representedPointers.insert(view.first.ptr);

  const unsigned valueCount =
      static_cast<unsigned>(ctx.graph.getInputSegmentSizes()[0]);
  ::mlir::Block &entry = ctx.graph.getBody().front();
  ::mlir::Type byteType = ::mlir::IntegerType::get(ctx.graph.getContext(), 8);
  for (unsigned ordinal = 0; ordinal < valueCount; ++ordinal) {
    ::mlir::Value value = entry.getArgument(1 + ordinal);
    if (!::llvm::isa<::mlir::LLVM::LLVMPointerType>(value.getType()) ||
        representedPointers.contains(value))
      continue;
    (void)getImportedMemrefView(ctx.graph, ctx.importedViews, value, byteType,
                                ctx.graph.getLoc());
  }
}

enum class ElementOffsetArithmetic { SignedNoWrap, Modular };

::mlir::FailureOr<::mlir::Value>
materializeRootRelativeAddress(::mlir::Operation *access, ::mlir::Value pointer,
                               ::mlir::Type accessType, ::mlir::Value base,
                               ::mlir::OpBuilder &builder, unsigned indexBits,
                               ElementOffsetArithmetic arithmetic) {
  auto resolved = ::loom::frontend::analysis::resolveLinearMemoryAddress(
      pointer, accessType, indexBits);
  if (!resolved || resolved->terms.size() != resolved->elementTerms.size()) {
    access->emitError(
        "loom-lower-graph-memory: selected root-relative address has no "
        "exact canonical-index projection");
    return ::mlir::failure();
  }
  if (resolved->root != base &&
      !::loom::lowering::resolveFixedMemoryServiceBase(
          resolved->root, [&](::mlir::Value value) { return value == base; })) {
    access->emitError(
        "root-relative access needs an exact offset from the memory-service "
        "base");
    return ::mlir::failure();
  }

  ::mlir::Location loc = access->getLoc();
  auto integerType = builder.getIntegerType(indexBits);
  auto integerConstant = [&](std::int64_t value) -> ::mlir::Value {
    return ::mlir::arith::ConstantOp::create(
        builder, loc, integerType, builder.getIntegerAttr(integerType, value));
  };
  auto toCanonicalInteger = [&](::mlir::Value value) -> ::mlir::Value {
    if (::llvm::isa<::mlir::IndexType>(value.getType()))
      return ::mlir::arith::IndexCastOp::create(builder, loc, integerType,
                                                value);
    auto sourceType = ::llvm::dyn_cast<::mlir::IntegerType>(value.getType());
    if (!sourceType || !sourceType.isSignless() ||
        sourceType.getWidth() > indexBits)
      return {};
    if (sourceType.getWidth() < indexBits)
      return ::mlir::arith::ExtSIOp::create(builder, loc, integerType, value);
    return value;
  };

  ::mlir::Value result = integerConstant(resolved->elementBias);
  for (auto [byteTerm, elementTerm] :
       ::llvm::zip_equal(resolved->terms, resolved->elementTerms)) {
    (void)byteTerm;
    ::mlir::Value term = toCanonicalInteger(elementTerm.index);
    if (!term) {
      access->emitError(
          "loom-lower-graph-memory: root-relative address term exceeds the "
          "canonical index width");
      return ::mlir::failure();
    }
    if (elementTerm.exactSignedDivideShift != 0) {
      ::mlir::Value shift = integerConstant(elementTerm.exactSignedDivideShift);
      auto divide = ::mlir::arith::ShRSIOp::create(builder, loc, term, shift);
      divide.setIsExact(true);
      term = divide;
    }
    if (elementTerm.scale != 1) {
      ::mlir::Value scale = integerConstant(elementTerm.scale);
      auto multiply = ::mlir::arith::MulIOp::create(builder, loc, term, scale);
      if (arithmetic == ElementOffsetArithmetic::SignedNoWrap)
        multiply.setOverflowFlags(::mlir::arith::IntegerOverflowFlags::nsw);
      term = multiply;
    }
    auto add = ::mlir::arith::AddIOp::create(builder, loc, result, term);
    if (arithmetic == ElementOffsetArithmetic::SignedNoWrap)
      add.setOverflowFlags(::mlir::arith::IntegerOverflowFlags::nsw);
    result = add;
  }
  return ::mlir::arith::IndexCastOp::create(builder, loc,
                                            builder.getIndexType(), result)
      .getResult();
}

std::optional<::dataflow::AtomicOrdering>
convertAtomicOrdering(::mlir::LLVM::AtomicOrdering ordering) {
  switch (ordering) {
  case ::mlir::LLVM::AtomicOrdering::unordered:
    return ::dataflow::AtomicOrdering::Unordered;
  case ::mlir::LLVM::AtomicOrdering::monotonic:
    return ::dataflow::AtomicOrdering::Monotonic;
  case ::mlir::LLVM::AtomicOrdering::acquire:
    return ::dataflow::AtomicOrdering::Acquire;
  case ::mlir::LLVM::AtomicOrdering::release:
    return ::dataflow::AtomicOrdering::Release;
  case ::mlir::LLVM::AtomicOrdering::acq_rel:
    return ::dataflow::AtomicOrdering::AcqRel;
  case ::mlir::LLVM::AtomicOrdering::seq_cst:
    return ::dataflow::AtomicOrdering::SeqCst;
  case ::mlir::LLVM::AtomicOrdering::not_atomic:
    return std::nullopt;
  }
  return std::nullopt;
}

std::optional<::dataflow::SyncScopeRefAttr>
convertSyncScope(::mlir::MLIRContext *context,
                 std::optional<::llvm::StringRef> syncscope) {
  if (!syncscope || syncscope->empty() || *syncscope == "system")
    return ::dataflow::SyncScopeRefAttr::get(context,
                                             ::dataflow::SyncScopeKind::System);
  if (*syncscope == "singlethread" || *syncscope == "single_thread")
    return ::dataflow::SyncScopeRefAttr::get(
        context, ::dataflow::SyncScopeKind::SingleThread);
  return std::nullopt;
}

std::optional<::dataflow::AtomicRmwKind>
convertAtomicRmwKind(::mlir::LLVM::AtomicBinOp kind) {
  switch (kind) {
  case ::mlir::LLVM::AtomicBinOp::xchg:
    return ::dataflow::AtomicRmwKind::Xchg;
  case ::mlir::LLVM::AtomicBinOp::add:
    return ::dataflow::AtomicRmwKind::Add;
  case ::mlir::LLVM::AtomicBinOp::sub:
    return ::dataflow::AtomicRmwKind::Sub;
  case ::mlir::LLVM::AtomicBinOp::_and:
    return ::dataflow::AtomicRmwKind::And;
  case ::mlir::LLVM::AtomicBinOp::nand:
    return ::dataflow::AtomicRmwKind::Nand;
  case ::mlir::LLVM::AtomicBinOp::_or:
    return ::dataflow::AtomicRmwKind::Or;
  case ::mlir::LLVM::AtomicBinOp::_xor:
    return ::dataflow::AtomicRmwKind::Xor;
  case ::mlir::LLVM::AtomicBinOp::max:
    return ::dataflow::AtomicRmwKind::Max;
  case ::mlir::LLVM::AtomicBinOp::min:
    return ::dataflow::AtomicRmwKind::Min;
  case ::mlir::LLVM::AtomicBinOp::umax:
    return ::dataflow::AtomicRmwKind::UMax;
  case ::mlir::LLVM::AtomicBinOp::umin:
    return ::dataflow::AtomicRmwKind::UMin;
  case ::mlir::LLVM::AtomicBinOp::fadd:
    return ::dataflow::AtomicRmwKind::FAdd;
  case ::mlir::LLVM::AtomicBinOp::fsub:
    return ::dataflow::AtomicRmwKind::FSub;
  case ::mlir::LLVM::AtomicBinOp::fmax:
    return ::dataflow::AtomicRmwKind::FMax;
  case ::mlir::LLVM::AtomicBinOp::fmin:
    return ::dataflow::AtomicRmwKind::FMin;
  case ::mlir::LLVM::AtomicBinOp::uinc_wrap:
    return ::dataflow::AtomicRmwKind::UIncWrap;
  case ::mlir::LLVM::AtomicBinOp::udec_wrap:
    return ::dataflow::AtomicRmwKind::UDecWrap;
  case ::mlir::LLVM::AtomicBinOp::usub_cond:
    return ::dataflow::AtomicRmwKind::USubCond;
  case ::mlir::LLVM::AtomicBinOp::usub_sat:
    return ::dataflow::AtomicRmwKind::USubSat;
  case ::mlir::LLVM::AtomicBinOp::fmaximum:
    return ::dataflow::AtomicRmwKind::FMaximum;
  case ::mlir::LLVM::AtomicBinOp::fminimum:
    return ::dataflow::AtomicRmwKind::FMinimum;
  case ::mlir::LLVM::AtomicBinOp::fmaximumnum:
    return ::dataflow::AtomicRmwKind::FMaximumNum;
  case ::mlir::LLVM::AtomicBinOp::fminimumnum:
    return ::dataflow::AtomicRmwKind::FMinimumNum;
  }
  return std::nullopt;
}

template <typename AtomicOp>
std::optional<::dataflow::AtomicAccessContractAttr>
makeAtomicAccessContract(AtomicOp op, ::mlir::MLIRContext *context,
                         ::mlir::Type dataType) {
  auto ordering = convertAtomicOrdering(op.getOrdering());
  auto scope = convertSyncScope(context, op.getSyncscope());
  auto alignment = op.getAlignment();
  if (!ordering || !scope || !alignment || *alignment == 0 ||
      !::llvm::isPowerOf2_64(*alignment)) {
    op.emitError("loom-lower-graph-memory: atomic source requires a supported "
                 "ordering/scope and an explicit power-of-two alignment");
    return std::nullopt;
  }
  std::optional<::dataflow::VectorAtomicGranularity> granularity;
  if (auto vector = ::llvm::dyn_cast<::mlir::VectorType>(dataType)) {
    if (vector.isScalable() || vector.getRank() == 0 ||
        vector.getNumElements() == 0) {
      op.emitError(
          "loom-lower-graph-memory: scalable or empty atomic vector is "
          "not representable");
      return std::nullopt;
    }
    granularity = ::dataflow::VectorAtomicGranularity::WholePayload;
  }
  return ::dataflow::AtomicAccessContractAttr::get(
      context, *ordering, *scope, *alignment, granularity, op.getVolatile_());
}

struct LLVMMemoryAccess {
  ::mlir::Value address;
  ::mlir::Type payload;
  ::mlir::LLVM::AtomicOrdering ordering;
  bool isVolatile;
};

std::optional<LLVMMemoryAccess> getLLVMMemoryAccess(::mlir::Operation *op) {
  if (auto load = ::llvm::dyn_cast<::mlir::LLVM::LoadOp>(op))
    return LLVMMemoryAccess{load.getAddr(), load.getType(), load.getOrdering(),
                            load.getVolatile_()};
  if (auto store = ::llvm::dyn_cast<::mlir::LLVM::StoreOp>(op))
    return LLVMMemoryAccess{store.getAddr(), store.getValue().getType(),
                            store.getOrdering(), store.getVolatile_()};
  if (auto rmw = ::llvm::dyn_cast<::mlir::LLVM::AtomicRMWOp>(op))
    return LLVMMemoryAccess{rmw.getPtr(), rmw.getVal().getType(),
                            rmw.getOrdering(), rmw.getVolatile_()};
  if (auto cmp = ::llvm::dyn_cast<::mlir::LLVM::AtomicCmpXchgOp>(op))
    return LLVMMemoryAccess{cmp.getPtr(), cmp.getCmp().getType(),
                            cmp.getSuccessOrdering(), cmp.getVolatile_()};
  return std::nullopt;
}

// Translate the LLVM memory spelling while keeping all ordering, scope,
// alignment, volatility, and atomic-action semantics in Dataflow contracts.
bool tryRewriteOne(::mlir::Operation *op, ::mlir::OpBuilder &builder,
                   RewriteCtx &ctx) {
  if (auto fence = ::llvm::dyn_cast<::mlir::LLVM::FenceOp>(op)) {
    auto ordering = convertAtomicOrdering(fence.getOrdering());
    auto scope = convertSyncScope(ctx.graph.getContext(), fence.getSyncscope());
    if (!ordering || !scope) {
      fence.emitError("loom-lower-graph-memory: unsupported LLVM fence "
                      "ordering or synchronization scope");
      return false;
    }
    ::mlir::OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(fence);
    auto contract = ::dataflow::FenceContractAttr::get(ctx.graph.getContext(),
                                                       *ordering, *scope);
    ::dataflow::FenceOp::create(builder, fence.getLoc(), builder.getNoneType(),
                                ctx.ctrl, contract);
    fence.erase();
    return true;
  }

  auto access = getLLVMMemoryAccess(op);
  if (!access)
    return false;
  ::mlir::Value ptrArg = access->address;
  ::mlir::Type elemTy = access->payload;
  const bool isLoad = ::llvm::isa<::mlir::LLVM::LoadOp>(op);
  const bool isStore = ::llvm::isa<::mlir::LLVM::StoreOp>(op);
  const bool isRmw = ::llvm::isa<::mlir::LLVM::AtomicRMWOp>(op);

  ::mlir::Value root =
      resolvePointerServiceRoot(ptrArg, ctx.graph, ctx.pointerServices);
  bool localAllocation = false;
  std::optional<::loom::frontend::analysis::ResolvedLinearMemoryAddress>
      localAddress;
  auto offsetArithmetic = ElementOffsetArithmetic::SignedNoWrap;
  if (!root) {
    auto resolved = ::loom::frontend::analysis::resolveLinearMemoryAddress(
        ptrArg, elemTy, ctx.indexBits);
    if (!resolved) {
      auto pointerResolved =
          ::loom::frontend::analysis::resolveLinearPointerAddress(ptrArg,
                                                                   elemTy);
      if (!pointerResolved)
        return false;
      auto allocation = ctx.localAllocations.find(pointerResolved->root);
      if (allocation == ctx.localAllocations.end())
        return false;
      if (allocation->second.aggregate) {
        // Compute the displacement in its native width. A defined access to
        // this finite object fits the canonical index if the extent does.
        if (!::llvm::isUIntN(ctx.indexBits - 1, allocation->second.byteCount))
          return false;
        resolved = ::loom::frontend::analysis::resolveLinearMemoryAddress(
            ptrArg, elemTy, pointerResolved->llvmIndexBitWidth);
        if (!resolved)
          return false;
      } else {
        resolved = std::move(pointerResolved);
      }
    }
    root = resolved->root;
    localAllocation = ctx.localAllocations.contains(root);
    if (localAllocation)
      localAddress = std::move(resolved);
  }
  if (!root || (!localAllocation && !isGraphPtrBlockArg(root, ctx.graph)))
    return false;
  ::mlir::FailureOr<::mlir::Type> storage = storageElementType(op, elemTy);
  if (::mlir::failed(storage))
    return false;
  if (localAllocation && ctx.localAllocations.lookup(root).aggregate) {
    if (*storage != elemTy || !localAddress ||
        fixedStorageElementByteCount(ctx.graph, *storage) !=
            localAddress->elementAllocByteCount ||
        localAddress->accessByteCount != localAddress->elementAllocByteCount)
      return false;
    if (!::loom::frontend::analysis::provesExactRootRelativeOffset(
            *localAddress)) {
      const auto extent = ctx.localAllocations.lookup(root).byteCount;
      const unsigned llvmWidth = localAddress->llvmIndexBitWidth;
      if (!::llvm::isUIntN(std::min(ctx.indexBits, llvmWidth) - 1, extent) ||
          !::llvm::all_of(localAddress->gepsLeafToRoot, [](auto *operation) {
            using Flags = ::mlir::LLVM::GEPNoWrapFlags;
            auto gep = ::llvm::cast<::mlir::LLVM::GEPOp>(operation);
            return ::mlir::LLVM::bitEnumContainsAny(gep.getNoWrapFlags(),
                                                    Flags::inboundsFlag);
          }))
        return false;
      localAddress = ::loom::frontend::analysis::resolveLinearMemoryAddress(
          ptrArg, elemTy, llvmWidth);
      if (!localAddress)
        return false;
      // Inbounds steps stay inside this finite allocation. Reordering their
      // exact element terms can overflow an intermediate, so sum modulo the
      // native width and narrow only the final, bounded displacement.
      offsetArithmetic = ElementOffsetArithmetic::Modular;
    }
  }
  ::mlir::Location loc = op->getLoc();
  ::mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(op);
  ::mlir::Value address = ptrArg;
  ::mlir::Attribute rootRelative =
      op->getAttr(::loom::rootRelativeAddressAttrName);
  if (rootRelative || localAllocation) {
    if (rootRelative && !localAllocation &&
        !resolvePointerServiceRoot(ptrArg, ctx.graph)) {
      op->emitError("root-relative access through a stored pointer needs a "
                    "fixed base view");
      return false;
    }
    if (rootRelative && !::llvm::isa<::mlir::UnitAttr>(rootRelative)) {
      op->emitError("loom-lower-graph-memory: root-relative address marker is "
                    "malformed");
      return false;
    }
    if (localAllocation && localAddress && localAddress->elementTerms.empty()) {
      auto projected = materializeLocalByteAddress(op, *localAddress, builder);
      if (::mlir::failed(projected))
        return false;
      address = *projected;
    } else {
      const unsigned projectionBits =
          localAllocation && ctx.localAllocations.lookup(root).aggregate
              ? localAddress->addressBitWidth
              : ctx.indexBits;
      auto projected = materializeRootRelativeAddress(
          op, ptrArg, elemTy, root, builder, projectionBits, offsetArithmetic);
      if (::mlir::failed(projected))
        return false;
      address = *projected;
    }
  }
  ::mlir::Value mem;
  if (localAllocation) {
    mem = getLocalMemrefView(ctx, root, *storage, loc, builder);
  } else {
    mem = getImportedMemrefView(ctx.graph, ctx.importedViews, root, *storage,
                                loc);
  }
  if (!mem)
    return false;
  // A newly imported descriptor view denotes the same descriptor object.
  // Preserve that exact binding if this pointer payload load uses an element
  // index after its own address has been lowered.
  if (auto target = ctx.pointerServices.lookup(root))
    ctx.pointerServices.try_emplace(mem, target);
  if (isLoad) {
    auto load = ::llvm::cast<::mlir::LLVM::LoadOp>(op);
    auto lowered = ::dataflow::LoadOp::create(
        builder, loc, elemTy, builder.getNoneType(), mem, address, ctx.ctrl);
    if (load.getOrdering() == ::mlir::LLVM::AtomicOrdering::not_atomic) {
      lowered.setContractAttr(::dataflow::PlainAccessContractAttr::get(
          ctx.graph.getContext(), load.getVolatile_()));
    } else if (auto contract = makeAtomicAccessContract(
                   load, ctx.graph.getContext(), elemTy)) {
      lowered.setContractAttr(*contract);
    } else {
      lowered.erase();
      return false;
    }
    load.getResult().replaceAllUsesWith(lowered.getData());
  } else if (isStore) {
    auto store = ::llvm::cast<::mlir::LLVM::StoreOp>(op);
    auto lowered =
        ::dataflow::StoreOp::create(builder, loc, builder.getNoneType(), mem,
                                    address, store.getValue(), ctx.ctrl);
    if (store.getOrdering() == ::mlir::LLVM::AtomicOrdering::not_atomic) {
      lowered.setContractAttr(::dataflow::PlainAccessContractAttr::get(
          ctx.graph.getContext(), store.getVolatile_()));
    } else if (auto contract = makeAtomicAccessContract(
                   store, ctx.graph.getContext(), store.getValue().getType())) {
      lowered.setContractAttr(*contract);
    } else {
      lowered.erase();
      return false;
    }
  } else if (isRmw) {
    auto rmw = ::llvm::cast<::mlir::LLVM::AtomicRMWOp>(op);
    auto kind = convertAtomicRmwKind(rmw.getBinOp());
    auto access = makeAtomicAccessContract(rmw, ctx.graph.getContext(), elemTy);
    if (!kind || !access)
      return false;
    auto contract = ::dataflow::AtomicRmwContractAttr::get(
        ctx.graph.getContext(), *kind, *access);
    auto lowered = ::dataflow::AtomicRmwOp::create(
        builder, loc, elemTy, builder.getNoneType(), mem, address, rmw.getVal(),
        ctx.ctrl, {}, contract);
    rmw.getRes().replaceAllUsesWith(lowered.getOld());
  } else {
    auto cmp = ::llvm::cast<::mlir::LLVM::AtomicCmpXchgOp>(op);
    auto successOrdering = convertAtomicOrdering(cmp.getSuccessOrdering());
    auto failureOrdering = convertAtomicOrdering(cmp.getFailureOrdering());
    auto scope = convertSyncScope(ctx.graph.getContext(), cmp.getSyncscope());
    auto alignment = cmp.getAlignment();
    if (!successOrdering || !failureOrdering || !scope || !alignment ||
        *alignment == 0 || !::llvm::isPowerOf2_64(*alignment)) {
      cmp.emitError(
          "loom-lower-graph-memory: compare-exchange requires supported "
          "orderings/scope and an explicit power-of-two alignment");
      return false;
    }
    auto contract = ::dataflow::CompareExchangeContractAttr::get(
        ctx.graph.getContext(), *successOrdering, *failureOrdering, *scope,
        *alignment, std::nullopt, cmp.getWeak(), cmp.getVolatile_());
    auto lowered = ::dataflow::CmpXchgOp::create(
        builder, loc, cmp.getCmp().getType(), builder.getI1Type(),
        builder.getNoneType(), mem, address, cmp.getCmp(), cmp.getVal(),
        ctx.ctrl, {}, contract);
    ::mlir::Value packed =
        ::mlir::LLVM::UndefOp::create(builder, loc, cmp.getRes().getType());
    packed = ::mlir::LLVM::InsertValueOp::create(
        builder, loc, packed, lowered.getOld(), ::llvm::ArrayRef<int64_t>{0});
    packed = ::mlir::LLVM::InsertValueOp::create(builder, loc, packed,
                                                 lowered.getSuccess(),
                                                 ::llvm::ArrayRef<int64_t>{1});
    cmp.getRes().replaceAllUsesWith(packed);
  }
  op->erase();
  return true;
}

void eraseDeadPointerAddressing(::dataflow::GraphOp graph) {
  bool changed = true;
  while (changed) {
    changed = false;
    ::llvm::SmallVector<::mlir::LLVM::GEPOp, 8> dead;
    graph.getBody().walk([&](::mlir::LLVM::GEPOp gep) {
      if (gep->use_empty())
        dead.push_back(gep);
    });
    for (::mlir::LLVM::GEPOp gep : dead) {
      gep.erase();
      changed = true;
    }
  }
}

void eraseDeadLocalAllocations(::dataflow::GraphOp graph) {
  // LLVM lifetime markers describe the stack object that was replaced by the
  // graph-local memref allocation.  They carry no Dataflow effect and would
  // otherwise keep the source alloca live until residual-memory validation.
  ::llvm::SmallVector<::mlir::Operation *, 8> lifetimes;
  graph.getBody().walk([&](::mlir::Operation *op) {
    if (::llvm::isa<::mlir::LLVM::LifetimeStartOp,
                    ::mlir::LLVM::LifetimeEndOp>(op))
      lifetimes.push_back(op);
  });
  for (::mlir::Operation *lifetime : lifetimes)
    lifetime->erase();

  bool changed = true;
  while (changed) {
    changed = false;
    ::llvm::SmallVector<::mlir::LLVM::AllocaOp, 8> dead;
    graph.getBody().walk([&](::mlir::LLVM::AllocaOp alloca) {
      if (alloca.getRes().use_empty())
        dead.push_back(alloca);
    });
    for (::mlir::LLVM::AllocaOp alloca : dead) {
      alloca.erase();
      changed = true;
    }
  }
}

// The canonical index width of one graph, read at the exact scope that owns
// it. The pass boundary validates every graph before anything mutates, so a
// graph that cannot resolve one is simply left alone here.
std::optional<unsigned> getGraphIndexBits(::dataflow::GraphOp graph) {
  ::llvm::Expected<unsigned> bits = ::loom::getIndexBitWidth(graph);
  if (bits)
    return *bits;
  ::llvm::consumeError(bits.takeError());
  return std::nullopt;
}

unsigned sinkBranchSelectedMemory(::dataflow::GraphOp graph,
                                  ::mlir::OpBuilder &builder) {
  ::llvm::SmallVector<::mlir::Operation *, 4> effects;
  graph.getBody().walk([&](::mlir::Operation *op) {
    if (auto access = getLLVMMemoryAccess(op);
        access && !access->isVolatile &&
        access->ordering == ::mlir::LLVM::AtomicOrdering::not_atomic)
      effects.push_back(op);
  });

  unsigned rewritten = 0;
  for (::mlir::Operation *effect : effects) {
    auto load = ::llvm::dyn_cast<::mlir::LLVM::LoadOp>(effect);
    auto store = ::llvm::dyn_cast<::mlir::LLVM::StoreOp>(effect);
    auto selected = ::llvm::dyn_cast<::mlir::OpResult>(
        getLLVMMemoryAccess(effect)->address);
    if (!selected || !selected.hasOneUse())
      continue;
    if (!::llvm::isa<::mlir::LLVM::LLVMPointerType>(selected.getType()))
      continue;

    if (auto select =
            ::llvm::dyn_cast<::mlir::arith::SelectOp>(selected.getOwner())) {
      if (!load)
        continue;
      ::mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(load);
      auto cloneLoadAndYield = [&](::mlir::OpBuilder &bodyBuilder,
                                   ::mlir::Location loc,
                                   ::mlir::Value address) {
        ::mlir::IRMapping mapping;
        mapping.map(load.getAddr(), address);
        auto cloned = ::llvm::cast<::mlir::LLVM::LoadOp>(
            bodyBuilder.clone(*load.getOperation(), mapping));
        ::mlir::scf::YieldOp::create(bodyBuilder, loc, cloned.getResult());
      };
      auto thenBuilder = [&](::mlir::OpBuilder &bodyBuilder,
                             ::mlir::Location loc) {
        cloneLoadAndYield(bodyBuilder, loc, select.getTrueValue());
      };
      auto elseBuilder = [&](::mlir::OpBuilder &bodyBuilder,
                             ::mlir::Location loc) {
        cloneLoadAndYield(bodyBuilder, loc, select.getFalseValue());
      };
      auto branch = ::mlir::scf::IfOp::create(builder, load.getLoc(),
                                              select.getCondition(),
                                              thenBuilder, elseBuilder);
      load.getResult().replaceAllUsesWith(branch.getResult(0));
      load.erase();
      if (select->use_empty())
        select.erase();
      ++rewritten;
      continue;
    }

    auto branch = ::llvm::dyn_cast<::mlir::scf::IfOp>(selected.getOwner());
    if (!branch || branch.getElseRegion().empty() ||
        branch->getBlock() != effect->getBlock())
      continue;
    // Moving the effect onto the predecessor arms must preserve its ordering
    // and execute on precisely the paths that reach the original operation.
    auto *between = branch->getNextNode();
    while (between && between != effect && ::mlir::isPure(between))
      between = between->getNextNode();
    if (between != effect ||
        (store &&
         !::mlir::DominanceInfo().properlyDominates(store.getValue(), branch)))
      continue;

    unsigned resultIndex = selected.getResultNumber();
    ::mlir::scf::YieldOp thenYield = ::llvm::dyn_cast<::mlir::scf::YieldOp>(
        branch.getThenRegion().front().getTerminator());
    ::mlir::scf::YieldOp elseYield = ::llvm::dyn_cast<::mlir::scf::YieldOp>(
        branch.getElseRegion().front().getTerminator());
    if (!thenYield || !elseYield || resultIndex >= thenYield.getNumOperands() ||
        resultIndex >= elseYield.getNumOperands())
      continue;
    for (::mlir::scf::YieldOp yield : {thenYield, elseYield}) {
      ::mlir::IRMapping mapping;
      mapping.map(selected, yield.getOperand(resultIndex));
      ::mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(yield);
      ::mlir::Operation *cloned = builder.clone(*effect, mapping);
      if (load)
        yield.setOperand(resultIndex, cloned->getResult(0));
    }
    if (load) {
      selected.setType(load.getType());
      load.getResult().replaceAllUsesWith(selected);
      load.erase();
    } else {
      store.erase();
      ::mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(branch);
      ::llvm::SmallVector<::mlir::Type> resultTypes(branch.getResultTypes());
      resultTypes.erase(resultTypes.begin() + resultIndex);
      auto replacement = ::mlir::scf::IfOp::create(
          builder, branch.getLoc(), resultTypes, branch.getCondition(), true);
      replacement->setDiscardableAttrs(branch->getDiscardableAttrDictionary());
      for (auto [oldRegion, newRegion] :
           ::llvm::zip_equal(branch->getRegions(), replacement->getRegions()))
        newRegion.takeBody(oldRegion);
      thenYield->eraseOperand(resultIndex);
      elseYield->eraseOperand(resultIndex);
      unsigned nextResult = 0;
      for (auto [index, result] : ::llvm::enumerate(branch.getResults()))
        if (index != resultIndex)
          result.replaceAllUsesWith(replacement.getResult(nextResult++));
      branch.erase();
    }
    ++rewritten;
  }
  return rewritten;
}

::mlir::LogicalResult checkGraphRegionLoweringPreconditionsAfterMemorySinking(
    ::mlir::ModuleOp module) {
  ::mlir::OwningOpRef<::mlir::ModuleOp> scratch(
      ::mlir::cast<::mlir::ModuleOp>(module->clone()));
  ::mlir::OpBuilder builder(module.getContext());
  scratch->walk([&](::dataflow::GraphOp graph) {
    if (!graph.isExternal())
      (void)sinkBranchSelectedMemory(graph, builder);
  });
  return ::loom::lowering::checkGraphRegionLoweringPreconditions(*scratch);
}

::mlir::LogicalResult rewriteOneGraph(
    ::dataflow::GraphOp graph, ::mlir::OpBuilder &builder,
    ::llvm::SmallVectorImpl<::loom::lowering::GraphMemoryInputSource> *sources =
        nullptr,
    const ::loom::lowering::PointerServiceBindings &pointerServices = ::loom::lowering::PointerServiceBindings()) {
  ::mlir::Value ctrl = getThreadCtrl(graph);
  if (!ctrl)
    return graph.emitError(
        "loom-lower-graph-memory: graph entry has no start token");
  RewriteCtx ctx;
  ctx.graph = graph;
  ctx.ctrl = ctrl;
  ctx.pointerServices = pointerServices;
  auto indexBits = getGraphIndexBits(graph);
  if (!indexBits)
    return graph.emitError(
        "loom-lower-graph-memory: graph has no canonical index width");
  ctx.indexBits = *indexBits;

  if (::mlir::failed(materializeLocalAllocations(ctx, builder)))
    return ::mlir::failure();

  (void)sinkBranchSelectedMemory(graph, builder);

  // Collect rewrite targets up front so the walk is independent of
  // mutations performed by tryRewriteOne.
  ::llvm::SmallVector<::mlir::Operation *, 16> targets;
  graph.getBody().walk([&](::mlir::Operation *op) {
    if (::llvm::isa<::mlir::LLVM::LoadOp, ::mlir::LLVM::StoreOp,
                    ::mlir::LLVM::AtomicRMWOp, ::mlir::LLVM::AtomicCmpXchgOp,
                    ::mlir::LLVM::FenceOp>(op))
      targets.push_back(op);
    return ::mlir::WalkResult::advance();
  });

  for (::mlir::Operation *target : targets)
    (void)tryRewriteOne(target, builder, ctx);
  // Root-relative accesses no longer consume their LLVM address expression.
  // Retire that pure pointer chain before region lowering decides which values
  // cross a structured control boundary.
  eraseDeadPointerAddressing(graph);
  eraseDeadLocalAllocations(graph);
  ensurePointerValueServices(ctx);
  return normalizeGraphMemoryPorts(graph, ctx.importedViews, sources);
}

::mlir::LogicalResult checkResidualMemoryEffects(::dataflow::GraphOp graph) {
  ::mlir::WalkResult result = graph.getBody().walk([](::mlir::Operation *op)
                                                       -> ::mlir::WalkResult {
    bool lacksCompletion =
        ::llvm::isa<::mlir::LLVM::LoadOp, ::mlir::LLVM::StoreOp,
                    ::mlir::LLVM::AtomicRMWOp, ::mlir::LLVM::AtomicCmpXchgOp,
                    ::mlir::LLVM::FenceOp, ::mlir::LLVM::MemcpyOp,
                    ::mlir::LLVM::MemmoveOp, ::mlir::LLVM::MemsetOp,
                    ::mlir::LLVM::AllocaOp>(op);
    if (!lacksCompletion)
      return ::mlir::WalkResult::advance();

    auto error = op->emitError()
                 << "loom-lower-graph-memory: residual memory operation '"
                 << op->getName().getStringRef()
                 << "' has no explicit completion event or local-memory "
                    "normalization";
    if (auto access = getLLVMMemoryAccess(op)) {
      ::mlir::Value root = access->address;
      while (auto gep = root.getDefiningOp<::mlir::LLVM::GEPOp>())
        root = gep.getBase();
      auto producerName = [](::mlir::Value value) {
        if (auto *producer = value.getDefiningOp())
          return producer->getName().getStringRef();
        return ::llvm::cast<::mlir::BlockArgument>(value)
            .getOwner()
            ->getParentOp()
            ->getName()
            .getStringRef();
      };
      auto storage = storageElementType(op, access->payload);
      auto width =
          ::mlir::DataLayout::closest(op).getTypeSizeInBits(access->payload);
      std::string rootOperand;
      ::llvm::raw_string_ostream rootStream(rootOperand);
      root.printAsOperand(rootStream,
                          ::mlir::OpPrintingFlags().useLocalScope());
      error << " (address producer " << producerName(access->address)
            << ", address root " << rootOperand << " (" << producerName(root)
            << ')';
      if (::mlir::succeeded(storage))
        error << ", storage element " << *storage;
      error << ", payload width " << width.getKnownMinValue()
            << (width.isScalable() ? " scalable bits" : " bits") << ", effect "
            << op->getName().getStringRef() << ' '
            << ::mlir::LLVM::stringifyAtomicOrdering(access->ordering)
            << (access->isVolatile ? " volatile" : "") << ')';
    }
    return ::mlir::WalkResult::interrupt();
  });
  return result.wasInterrupted() ? ::mlir::failure() : ::mlir::success();
}

// One unusable index-width declaration fails the pass with its owner's reason,
// before any graph is rewritten.
::mlir::LogicalResult checkGraphIndexWidths(::mlir::ModuleOp module) {
  ::mlir::WalkResult result = module.walk([&](::dataflow::GraphOp graph) {
    if (graph.isExternal())
      return ::mlir::WalkResult::advance();
    ::llvm::Expected<unsigned> bits = ::loom::getIndexBitWidth(graph);
    if (bits)
      return ::mlir::WalkResult::advance();
    module.emitError("loom-lower-graph-memory: ")
        << ::llvm::toString(bits.takeError());
    return ::mlir::WalkResult::interrupt();
  });
  return result.wasInterrupted() ? ::mlir::failure() : ::mlir::success();
}

::mlir::LogicalResult checkNormalizedMemoryEffects(
    ::mlir::ModuleOp module,
    const ::loom::lowering::PointerServiceBindings &pointerServices) {
  ::mlir::IRMapping mapping;
  ::mlir::OwningOpRef<::mlir::ModuleOp> scratch(
      ::mlir::cast<::mlir::ModuleOp>(module->clone(mapping)));
  ::loom::lowering::PointerServiceBindings clonedServices;
  for (const auto &[descriptor, target] : pointerServices)
    clonedServices.try_emplace(mapping.lookup(descriptor),
                               mapping.lookup(target));
  ::mlir::OpBuilder builder(module.getContext());
  ::llvm::SmallVector<::dataflow::GraphOp, 8> graphs;
  scratch->walk([&](::dataflow::GraphOp graph) { graphs.push_back(graph); });
  for (auto graph : graphs) {
    if (!graph.isExternal() && ::mlir::failed(rewriteOneGraph(
                                   graph, builder, nullptr, clonedServices)))
      return ::mlir::failure();
  }
  for (auto graph : graphs) {
    if (!graph.isExternal() &&
        ::mlir::failed(checkResidualMemoryEffects(graph)))
      return ::mlir::failure();
  }
  return ::mlir::success();
}

struct LowerGraphMemoryPass
    : public ::mlir::PassWrapper<LowerGraphMemoryPass,
                                 ::mlir::OperationPass<::mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerGraphMemoryPass)

  ::llvm::StringRef getArgument() const final {
    return "loom-lower-graph-memory";
  }
  ::llvm::StringRef getDescription() const final {
    return "Lower graph-local memory accesses and recursively flatten "
           "structured graph regions with per-alias-partition memory "
           "frontiers.";
  }

  void getDependentDialects(::mlir::DialectRegistry &registry) const final {
    registry.insert<::mlir::arith::ArithDialect, ::mlir::func::FuncDialect,
                    ::mlir::LLVM::LLVMDialect, ::mlir::memref::MemRefDialect,
                    ::mlir::scf::SCFDialect, ::dataflow::DataflowDialect>();
  }

  void runOnOperation() final {
    if (::mlir::failed(::loom::lowering::lowerGraphMemory(getOperation())))
      signalPassFailure();
  }
};

} // namespace

namespace loom {
namespace lowering {

::mlir::LogicalResult lowerGraphMemory(
    ::mlir::ModuleOp module,
    ::llvm::SmallVectorImpl<GraphMemoryInputProjection> *projections,
    const PointerServiceBindings &pointerServices) {
  ::mlir::OpBuilder builder(module.getContext());

  // Resolve each graph's canonical index width before mutation, then prove the
  // complete lowering on a scratch module. The production mutation below is
  // therefore failure-atomic at its caller's publication boundary.
  if (::mlir::failed(checkGraphIndexWidths(module)) ||
      ::mlir::failed(
          checkGraphRegionLoweringPreconditionsAfterMemorySinking(module)) ||
      ::mlir::failed(checkNormalizedMemoryEffects(module, pointerServices)))
    return ::mlir::failure();

  ::llvm::SmallVector<::dataflow::GraphOp, 8> graphs;
  module.walk([&](::dataflow::GraphOp graph) { graphs.push_back(graph); });

  // Prove on the source access geometry before pointer accesses become
  // Dataflow memory actors. Normalization preserves these loop operations.
  ::llvm::SmallVector<::mlir::Operation *, 8> independentLoops;
  for (::dataflow::GraphOp graph : graphs)
    graph.walk([&](::mlir::scf::ForOp loop) {
      if (proveIndependentIterations(loop) ==
          ParallelDependenceResult::ProvenIndependent)
        independentLoops.push_back(loop.getOperation());
    });

  if (projections)
    projections->clear();
  for (::dataflow::GraphOp graph : graphs) {
    if (graph.isExternal())
      continue;
    ::llvm::SmallVector<GraphMemoryInputSource, 4> sources;
    if (::mlir::failed(rewriteOneGraph(
            graph, builder, projections ? &sources : nullptr, pointerServices)))
      return ::mlir::failure();
    if (projections)
      projections->push_back({graph, std::move(sources)});
  }

  for (::dataflow::GraphOp graph : graphs) {
    if (graph.isExternal())
      continue;
    std::optional<unsigned> indexBits = getGraphIndexBits(graph);
    if (!indexBits || ::mlir::failed(lowerGraphRegions(graph, *indexBits, independentLoops)))
      return ::mlir::failure();
  }
  return ::mlir::success();
}

std::unique_ptr<::mlir::Pass> createLowerGraphMemoryPass() {
  return std::make_unique<LowerGraphMemoryPass>();
}

void registerLowerGraphMemoryPass() {
  static bool once = []() {
    ::mlir::PassRegistration<LowerGraphMemoryPass>();
    return true;
  }();
  (void)once;
}

} // namespace lowering
} // namespace loom
