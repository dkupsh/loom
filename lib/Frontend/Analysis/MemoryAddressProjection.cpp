#include "Frontend/Analysis/MemoryAddressProjection.h"
#include "Common/PointerLayout.h"
#include "Frontend/Analysis/CountedLoopProjection.h"

#include "Dataflow/IR/DataflowOps.h"
#include "Frontend/IR/LoomOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"
#include "mlir/Target/LLVMIR/TypeToLLVM.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/MathExtras.h"

#include <limits>

namespace loom::frontend::analysis {
namespace {

std::optional<llvm::DataLayout>
getModuleLLVMDataLayout(mlir::Operation *scope) {
  auto layout = ::loom::resolveLLVMDataLayout(scope);
  if (!layout) {
    llvm::consumeError(layout.takeError());
    return std::nullopt;
  }
  return std::move(*layout);
}

std::optional<llvm::APInt> integerConstantValue(mlir::Value value) {
  llvm::APInt constant;
  if (mlir::matchPattern(value, mlir::m_ConstantInt(&constant)))
    return constant;
  if (auto operation = value.getDefiningOp<dataflow::ConstantOp>())
    if (auto integer =
            llvm::dyn_cast<mlir::IntegerAttr>(operation.getConstValue()))
      return integer.getValue();
  return std::nullopt;
}

class IntegerRangeProof final {
public:
  explicit IntegerRangeProof(unsigned indexWidth) : indexWidth(indexWidth) {}

  mlir::ConstantIntRanges infer(mlir::Value value, unsigned depth = 0) {
    const unsigned width = getWidth(value.getType());
    if (auto constant = integerConstantValue(value))
      return mlir::ConstantIntRanges::constant(constant->sextOrTrunc(width));
    if (depth == 32)
      return mlir::ConstantIntRanges::maxRange(width);
    if (auto found = ranges.find(value); found != ranges.end())
      return found->second;
    auto range = inferImpl(value, width, depth + 1);
    ranges.try_emplace(value, range);
    return range;
  }

private:
  unsigned getWidth(mlir::Type type) {
    if (auto integer = llvm::dyn_cast<mlir::IntegerType>(type))
      return integer.getWidth();
    return llvm::isa<mlir::IndexType>(type) ? indexWidth : 0;
  }

  std::optional<mlir::ConstantIntRanges>
  inferThreadArgument(mlir::BlockArgument argument, dataflow::ThreadOp thread,
                      unsigned depth) {
    if (!thread.isPrivate() || argument.getOwner() != &thread.getBody().front())
      return std::nullopt;
    auto module = thread->getParentOfType<mlir::ModuleOp>();
    auto uses = mlir::SymbolTable::getSymbolUses(thread, module);
    if (!uses || !llvm::hasSingleElement(*uses))
      return std::nullopt;
    auto launch =
        llvm::dyn_cast<dataflow::ThreadLaunchOp>(uses->begin()->getUser());
    if (!launch ||
        mlir::SymbolTable::lookupNearestSymbolFrom<dataflow::ThreadOp>(
            launch, launch.getCalleeAttr()) != thread)
      return std::nullopt;
    const unsigned ordinal = argument.getArgNumber();
    const unsigned inputs = thread.getFunctionType().getNumInputs();
    if (ordinal < inputs && ordinal < launch.getBodyOperands().size() &&
        launch.getBodyOperands()[ordinal].getType() == argument.getType())
      return infer(launch.getBodyOperands()[ordinal], depth);
    if (ordinal <= inputs || !argument.getType().isIndex())
      return std::nullopt;
    const unsigned dimension = ordinal - inputs - 1;
    if (dimension >= launch.getGridUpperBounds().size())
      return std::nullopt;
    auto bound = infer(launch.getGridUpperBounds()[dimension], depth);
    if (!bound.smax().isStrictlyPositive())
      return std::nullopt;
    return mlir::ConstantIntRanges::fromSigned(llvm::APInt(indexWidth, 0),
                                               bound.smax() - 1);
  }

  std::optional<mlir::ConstantIntRanges>
  inferWhileArgument(mlir::BlockArgument argument, mlir::scf::WhileOp loop,
                     unsigned width, unsigned depth) {
    auto projection = projectExactPostTestedCountedLoop(loop);
    if (!projection || !projection->upperBoundValue)
      return std::nullopt;
    const unsigned lane = argument.getArgNumber();
    const llvm::APInt distance =
        *projection->upperBoundValue - *projection->lowerBoundValue;
    if (lane == projection->inductionLane)
      return mlir::ConstantIntRanges::fromSigned(
          projection->lowerBoundValue->trunc(width),
          (*projection->upperBoundValue - *projection->stepValue).trunc(width));

    // The normalizer uses a zero-based additive offset lane. Reprove its
    // domain from the outlined loop, including the actual feedback edge.
    auto initial = integerConstantValue(loop.getInits()[lane]);
    auto update = loop.getConditionOp()
                      .getArgs()[lane]
                      .getDefiningOp<mlir::arith::AddIOp>();
    if (!initial || !initial->isZero() || !update)
      return std::nullopt;
    mlir::Value step;
    if (update.getLhs() == argument)
      step = update.getRhs();
    else if (update.getRhs() == argument)
      step = update.getLhs();
    if (!step)
      return std::nullopt;
    auto *stepOwner = step.getParentBlock()->getParentOp();
    if ((stepOwner == loop || loop->isAncestor(stepOwner)) &&
        !integerConstantValue(step))
      return std::nullopt;

    const auto stride = infer(step, depth);
    const unsigned wide = width + distance.getBitWidth() + 1;
    const auto iterations =
        (distance.udiv(*projection->stepValue) - 1).zext(wide);
    const auto low = stride.smin().isNegative()
                         ? stride.smin().sext(wide) * iterations
                         : llvm::APInt(wide, 0);
    const auto high = stride.smax().isStrictlyPositive()
                          ? stride.smax().sext(wide) * iterations
                          : llvm::APInt(wide, 0);
    if (!low.isSignedIntN(width) || !high.isSignedIntN(width))
      return std::nullopt;
    return mlir::ConstantIntRanges::fromSigned(low.trunc(width),
                                               high.trunc(width));
  }

  mlir::ConstantIntRanges inferImpl(mlir::Value value, unsigned width,
                                    unsigned depth) {
    auto result = mlir::ConstantIntRanges::maxRange(width);
    if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value)) {
      auto *owner = argument.getOwner()->getParentOp();
      if (auto spatial = llvm::dyn_cast<loom::SpatialRegionOp>(owner);
          spatial && argument.getArgNumber() < spatial->getNumOperands())
        return infer(spatial->getOperand(argument.getArgNumber()), depth);
      if (auto thread = llvm::dyn_cast<dataflow::ThreadOp>(owner))
        if (auto range = inferThreadArgument(argument, thread, depth))
          return *range;
      if (auto loop = llvm::dyn_cast<mlir::scf::ForOp>(owner);
          loop && value == loop.getInductionVar()) {
        auto lower = infer(loop.getLowerBound(), depth);
        auto upper = infer(loop.getUpperBound(), depth);
        if (loop.getUnsignedCmp() && lower.umin().ult(upper.umax()))
          return mlir::ConstantIntRanges::fromUnsigned(lower.umin(),
                                                       upper.umax() - 1);
        if (!loop.getUnsignedCmp() && lower.smin().slt(upper.smax()))
          return mlir::ConstantIntRanges::fromSigned(lower.smin(),
                                                     upper.smax() - 1);
      }
      auto loop = llvm::dyn_cast<mlir::scf::WhileOp>(owner);
      if (loop && argument.getOwner() == loop.getBeforeBody())
        if (auto range = inferWhileArgument(argument, loop, width, depth))
          return *range;
      return result;
    }

    auto operation = value.getDefiningOp();
    if (llvm::isa<mlir::arith::IndexCastOp, mlir::arith::IndexCastUIOp,
                  mlir::arith::TruncIOp>(operation)) {
      auto input = infer(operation->getOperand(0), depth);
      if (input.smin().getBitWidth() == width)
        return input;
      if (input.smin().getBitWidth() > width) {
        if (input.smin().isSignedIntN(width) &&
            input.smax().isSignedIntN(width))
          return mlir::ConstantIntRanges::fromSigned(input.smin().trunc(width),
                                                     input.smax().trunc(width));
        if (input.umax().isIntN(width))
          return mlir::ConstantIntRanges::fromUnsigned(
              input.umin().trunc(width), input.umax().trunc(width));
        return result;
      }
      return llvm::isa<mlir::arith::IndexCastOp>(operation)
                 ? mlir::intrange::extSIRange(input, width)
                 : mlir::intrange::extUIRange(input, width);
    }
    auto interface = llvm::dyn_cast<mlir::InferIntRangeInterface>(operation);
    if (!interface ||
        !llvm::all_of(operation->getOperandTypes(),
                      [&](auto type) { return getWidth(type) != 0; }))
      return result;
    llvm::SmallVector<mlir::ConstantIntRanges> operands;
    for (mlir::Value operand : operation->getOperands())
      operands.push_back(infer(operand, depth));
    interface.inferResultRanges(
        operands, [&](mlir::Value output, const auto &range) {
          if (output == value && range.smin().getBitWidth() == width &&
              range.smin().sle(range.smax()) && range.umin().ule(range.umax()))
            result = range;
        });
    return result;
  }

  unsigned indexWidth;
  llvm::DenseMap<mlir::Value, mlir::ConstantIntRanges> ranges;
};

class PowerOfTwoMultipleProof final {
public:
  explicit PowerOfTwoMultipleProof(unsigned shift) : shift(shift) {}

  bool prove(mlir::Value value) {
    if (shift == 0 || assumptions.contains(value))
      return true;
    if (!active.insert(value).second)
      return false;
    bool result = proveImpl(value);
    active.erase(value);
    return result;
  }

private:
  bool proveWhileInvariant(mlir::scf::WhileOp loop, unsigned ordinal,
                           mlir::BlockArgument beforeArgument) {
    if (ordinal >= loop.getInits().size() ||
        ordinal >= loop.getYieldOp().getNumOperands() ||
        !prove(loop.getInits()[ordinal]))
      return false;
    const bool inserted = assumptions.insert(beforeArgument).second;
    bool preserved = prove(loop.getYieldOp().getOperand(ordinal));
    if (inserted)
      assumptions.erase(beforeArgument);
    return preserved;
  }

  bool proveBlockArgument(mlir::BlockArgument argument) {
    auto loop = llvm::dyn_cast_or_null<mlir::scf::WhileOp>(
        argument.getOwner()->getParentOp());
    if (!loop)
      return false;
    const unsigned ordinal = argument.getArgNumber();
    if (argument.getOwner() == loop.getBeforeBody())
      return proveWhileInvariant(loop, ordinal, argument);
    if (argument.getOwner() == loop.getAfterBody() &&
        ordinal < loop.getConditionOp().getArgs().size())
      return prove(loop.getConditionOp().getArgs()[ordinal]);
    return false;
  }

  bool proveSelectionResult(mlir::Operation *selection, unsigned ordinal) {
    if (!selection || selection->getNumRegions() == 0)
      return false;
    for (mlir::Region &region : selection->getRegions()) {
      if (!region.hasOneBlock())
        return false;
      auto yield =
          llvm::dyn_cast<mlir::scf::YieldOp>(region.front().getTerminator());
      if (!yield || ordinal >= yield.getNumOperands() ||
          !prove(yield.getOperand(ordinal)))
        return false;
    }
    return true;
  }

  bool proveImpl(mlir::Value value) {
    if (std::optional<llvm::APInt> constant = integerConstantValue(value))
      return constant->isZero() || constant->countTrailingZeros() >= shift;
    if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value))
      return proveBlockArgument(argument);
    if (auto add = value.getDefiningOp<mlir::arith::AddIOp>())
      return prove(add.getLhs()) && prove(add.getRhs());
    if (auto subtract = value.getDefiningOp<mlir::arith::SubIOp>())
      return prove(subtract.getLhs()) && prove(subtract.getRhs());
    if (auto multiply = value.getDefiningOp<mlir::arith::MulIOp>())
      return prove(multiply.getLhs()) || prove(multiply.getRhs());
    if (auto extension = value.getDefiningOp<mlir::arith::ExtSIOp>())
      return prove(extension.getIn());
    if (auto extension = value.getDefiningOp<mlir::arith::ExtUIOp>())
      return prove(extension.getIn());
    if (auto truncation = value.getDefiningOp<mlir::arith::TruncIOp>()) {
      auto resultType = llvm::dyn_cast<mlir::IntegerType>(value.getType());
      return resultType && resultType.getWidth() >= shift &&
             prove(truncation.getIn());
    }
    if (auto leftShift = value.getDefiningOp<mlir::arith::ShLIOp>()) {
      if (prove(leftShift.getLhs()))
        return true;
      std::optional<llvm::APInt> amount =
          integerConstantValue(leftShift.getRhs());
      auto integerType = llvm::dyn_cast<mlir::IntegerType>(value.getType());
      return amount && integerType && amount->ult(integerType.getWidth()) &&
             amount->getZExtValue() >= shift;
    }
    if (auto loop = value.getDefiningOp<mlir::scf::WhileOp>()) {
      const unsigned ordinal =
          llvm::cast<mlir::OpResult>(value).getResultNumber();
      if (ordinal >= loop.getBeforeBody()->getNumArguments() ||
          ordinal >= loop.getConditionOp().getArgs().size())
        return false;
      auto beforeArgument = loop.getBeforeBody()->getArgument(ordinal);
      return proveWhileInvariant(loop, ordinal, beforeArgument) &&
             prove(loop.getConditionOp().getArgs()[ordinal]);
    }
    if (auto selection = value.getDefiningOp<mlir::scf::IfOp>())
      return proveSelectionResult(
          selection, llvm::cast<mlir::OpResult>(value).getResultNumber());
    if (auto selection = value.getDefiningOp<mlir::scf::IndexSwitchOp>())
      return proveSelectionResult(
          selection, llvm::cast<mlir::OpResult>(value).getResultNumber());
    return false;
  }

  unsigned shift;
  llvm::SmallDenseSet<mlir::Value, 8> assumptions;
  llvm::SmallDenseSet<mlir::Value, 16> active;
};

bool isSupportedElementType(mlir::Type type) {
  if (llvm::isa<mlir::IntegerType, mlir::Float16Type, mlir::BFloat16Type,
                mlir::Float32Type, mlir::Float64Type, mlir::Float80Type,
                mlir::Float128Type, mlir::LLVM::LLVMPointerType>(type))
    return true;
  auto array = llvm::dyn_cast<mlir::LLVM::LLVMArrayType>(type);
  return array && array.getNumElements() != 0 &&
         isSupportedElementType(array.getElementType());
}

std::optional<std::uint64_t>
getMLIRAllocByteSize(const mlir::DataLayout &layout, mlir::Type type) {
  llvm::TypeSize bytes = layout.getTypeSize(type);
  if (bytes.isScalable() || bytes.getFixedValue() == 0)
    return std::nullopt;
  std::uint64_t alignment = layout.getTypeABIAlignment(type);
  if (alignment == 0 ||
      bytes.getFixedValue() >
          std::numeric_limits<std::uint64_t>::max() - (alignment - 1))
    return std::nullopt;
  return llvm::alignTo(bytes.getFixedValue(), alignment);
}

std::optional<std::uint64_t>
getMLIRStoreByteSize(const mlir::DataLayout &layout, mlir::Type type) {
  if (!isSupportedElementType(type))
    return std::nullopt;
  llvm::TypeSize bytes = layout.getTypeSize(type);
  if (bytes.isScalable() || bytes.getFixedValue() == 0)
    return std::nullopt;
  return bytes.getFixedValue();
}

std::optional<std::uint64_t>
getLLVMAllocByteSize(const llvm::DataLayout &layout,
                     mlir::LLVM::TypeToLLVMIRTranslator &translator,
                     mlir::Type type) {
  llvm::Type *translated = translator.translateType(type);
  if (!translated || !translated->isSized())
    return std::nullopt;
  llvm::TypeSize bytes = layout.getTypeAllocSize(translated);
  if (bytes.isScalable() || bytes.getFixedValue() == 0)
    return std::nullopt;
  return bytes.getFixedValue();
}

std::optional<std::uint64_t>
getLLVMStoreByteSize(const llvm::DataLayout &layout,
                     mlir::LLVM::TypeToLLVMIRTranslator &translator,
                     mlir::Type type) {
  if (!isSupportedElementType(type))
    return std::nullopt;
  llvm::TypeSize bytes =
      layout.getTypeStoreSize(translator.translateType(type));
  if (bytes.isScalable() || bytes.getFixedValue() == 0)
    return std::nullopt;
  return bytes.getFixedValue();
}

struct ResolvedPointerRoot {
  mlir::Value root;
  mlir::Operation *scope = nullptr;
  std::optional<llvm::DataLayout> llvmDataLayout;
  std::uint64_t indexBitWidth = 0;
  llvm::SmallVector<mlir::LLVM::GEPOp, 4> gepsLeafToRoot;
};

std::optional<ResolvedPointerRoot>
resolvePointerRoot(mlir::Value pointer,
                   llvm::function_ref<bool(mlir::Value)> isBoundaryRoot) {
  llvm::SmallVector<mlir::LLVM::GEPOp, 4> gepsLeafToRoot;
  mlir::Value root = pointer;
  while (!isBoundaryRoot(root)) {
    auto gep = root.getDefiningOp<mlir::LLVM::GEPOp>();
    if (!gep)
      break;
    gepsLeafToRoot.push_back(gep);
    root = gep.getBase();
  }
  auto rootType = llvm::dyn_cast<mlir::LLVM::LLVMPointerType>(root.getType());
  if (!rootType)
    return std::nullopt;

  mlir::Operation *scope = pointer.getDefiningOp();
  if (!scope) {
    auto argument = llvm::dyn_cast<mlir::BlockArgument>(pointer);
    scope = argument ? argument.getOwner()->getParentOp() : nullptr;
  }
  if (!scope)
    return std::nullopt;

  std::optional<llvm::DataLayout> llvmDataLayout =
      getModuleLLVMDataLayout(scope);
  std::optional<std::uint64_t> indexBitWidth;
  if (llvmDataLayout)
    indexBitWidth =
        llvmDataLayout->getIndexSizeInBits(rootType.getAddressSpace());
  else
    indexBitWidth =
        mlir::DataLayout::closest(scope).getTypeIndexBitwidth(root.getType());
  if (!indexBitWidth || *indexBitWidth == 0 || *indexBitWidth > 64)
    return std::nullopt;
  return ResolvedPointerRoot{root, scope, std::move(llvmDataLayout),
                             *indexBitWidth, std::move(gepsLeafToRoot)};
}

std::optional<unsigned> getIntegralIndexBitWidth(const mlir::DataLayout &layout,
                                                 mlir::Type type) {
  if (auto integer = llvm::dyn_cast<mlir::IntegerType>(type)) {
    if (!integer.isSignless())
      return std::nullopt;
    return integer.getWidth();
  }
  if (!llvm::isa<mlir::IndexType>(type))
    return std::nullopt;
  llvm::TypeSize bits = layout.getTypeSizeInBits(type);
  if (bits.isScalable() || bits.getFixedValue() == 0)
    return std::nullopt;
  return static_cast<unsigned>(
      std::min<std::uint64_t>(bits.getFixedValue(), 64));
}

std::optional<std::uint64_t>
getStructElementOffset(const mlir::DataLayout &layout,
                       mlir::LLVM::LLVMStructType type, unsigned ordinal) {
  if (type.isOpaque() || ordinal >= type.getBody().size())
    return std::nullopt;
  std::uint64_t offset = 0;
  for (unsigned index = 0; index <= ordinal; ++index) {
    mlir::Type element = type.getBody()[index];
    std::optional<std::uint64_t> size = getMLIRAllocByteSize(layout, element);
    if (!size)
      return std::nullopt;
    std::uint64_t alignment =
        type.isPacked() ? 1 : layout.getTypeABIAlignment(element);
    if (alignment == 0 ||
        offset > std::numeric_limits<std::uint64_t>::max() - (alignment - 1))
      return std::nullopt;
    offset = llvm::alignTo(offset, alignment);
    if (index == ordinal)
      return offset;
    if (offset > std::numeric_limits<std::uint64_t>::max() - *size)
      return std::nullopt;
    offset += *size;
  }
  llvm_unreachable("struct element loop must return at the selected ordinal");
}

} // namespace

std::optional<ExactElementStrideScale>
resolveExactElementStrideScale(mlir::Value index, std::uint64_t byteStride,
                               std::uint64_t elementBytes) {
  constexpr std::uint64_t maxSigned =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  if (!index || byteStride == 0 || byteStride > maxSigned ||
      elementBytes == 0 || elementBytes > maxSigned ||
      !llvm::isPowerOf2_64(elementBytes))
    return std::nullopt;
  const unsigned elementShift = llvm::Log2_64(elementBytes);
  const unsigned strideShift =
      std::min<unsigned>(elementShift, llvm::countr_zero(byteStride));
  const unsigned exactSignedDivideShift = elementShift - strideShift;
  if (exactSignedDivideShift != 0) {
    auto indexType = llvm::dyn_cast<mlir::IntegerType>(index.getType());
    if (!indexType || !indexType.isSignless() ||
        exactSignedDivideShift >= indexType.getWidth())
      return std::nullopt;
  }
  if (!PowerOfTwoMultipleProof(exactSignedDivideShift).prove(index))
    return std::nullopt;
  return ExactElementStrideScale{
      static_cast<std::int64_t>(byteStride >> strideShift),
      exactSignedDivideShift};
}

static std::optional<ResolvedLinearMemoryAddress>
resolveLinearMemoryAddressImpl(
    mlir::Value pointer, mlir::Type accessType,
    std::optional<unsigned> canonicalIndexBits,
    llvm::function_ref<bool(mlir::Value)> isBoundaryRoot) {
  auto pointerRoot = resolvePointerRoot(pointer, isBoundaryRoot);
  if (!pointerRoot)
    return std::nullopt;
  const unsigned arithmeticBits =
      canonicalIndexBits ? *canonicalIndexBits : pointerRoot->indexBitWidth;
  if (arithmeticBits == 0 || arithmeticBits > mlir::IntegerType::kMaxWidth)
    return std::nullopt;
  llvm::SmallVector<mlir::LLVM::GEPOp, 4> leafToRoot =
      std::move(pointerRoot->gepsLeafToRoot);
  mlir::Value root = pointerRoot->root;
  // Record the address expression before proving it fits a mathematical
  // element coordinate. LLVM computes its byte address modulo the index width.

  mlir::Operation *scope = pointerRoot->scope;
  mlir::DataLayout dataLayout = mlir::DataLayout::closest(scope);
  std::optional<llvm::DataLayout> &llvmDataLayout = pointerRoot->llvmDataLayout;
  llvm::LLVMContext llvmContext;
  mlir::LLVM::TypeToLLVMIRTranslator translator(llvmContext);
  const std::uint64_t pointerIndexBits = pointerRoot->indexBitWidth;

  auto getAllocBytes = [&](mlir::Type type) {
    if (llvmDataLayout)
      return getLLVMAllocByteSize(*llvmDataLayout, translator, type);
    return getMLIRAllocByteSize(dataLayout, type);
  };
  auto getStoreBytes = [&](mlir::Type type) {
    if (llvmDataLayout)
      return getLLVMStoreByteSize(*llvmDataLayout, translator, type);
    return getMLIRStoreByteSize(dataLayout, type);
  };
  std::optional<std::uint64_t> elementBytes = getAllocBytes(accessType);
  std::optional<std::uint64_t> accessBytes = getStoreBytes(accessType);
  constexpr std::uint64_t maxSigned =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  if (!elementBytes || !accessBytes || *elementBytes > maxSigned ||
      *accessBytes > maxSigned || !llvm::isPowerOf2_64(*elementBytes))
    return std::nullopt;
  unsigned elementShift = llvm::Log2_64(*elementBytes);
  if (elementShift >= pointerIndexBits)
    return std::nullopt;

  ResolvedLinearMemoryAddress result;
  result.root = root;
  result.byteToElementShift = elementShift;
  result.elementAllocByteCount = *elementBytes;
  result.accessByteCount = *accessBytes;
  std::int64_t constantByteOffset = 0;

  for (mlir::LLVM::GEPOp gep : llvm::reverse(leafToRoot)) {
    auto rawIndices = gep.getRawConstantIndices();
    auto dynamicIndices = gep.getDynamicIndices();
    if (rawIndices.empty())
      return std::nullopt;
    std::size_t dynamicOrdinal = 0;
    mlir::Type indexedType = gep.getElemType();
    for (auto [position, rawIndex] : llvm::enumerate(rawIndices)) {
      std::optional<std::uint64_t> strideBytes;
      std::optional<std::uint64_t> fixedByteOffset;
      if (position == 0) {
        strideBytes = getAllocBytes(indexedType);
      } else if (auto array =
                     llvm::dyn_cast<mlir::LLVM::LLVMArrayType>(indexedType)) {
        indexedType = array.getElementType();
        strideBytes = getAllocBytes(indexedType);
      } else if (auto vector = llvm::dyn_cast<mlir::VectorType>(indexedType)) {
        indexedType = vector.getElementType();
        strideBytes = getAllocBytes(indexedType);
      } else if (auto structure =
                     llvm::dyn_cast<mlir::LLVM::LLVMStructType>(indexedType)) {
        if (rawIndex == mlir::LLVM::GEPOp::kDynamicIndex || rawIndex < 0 ||
            static_cast<std::size_t>(rawIndex) >= structure.getBody().size())
          return std::nullopt;
        if (llvmDataLayout) {
          auto *translated = llvm::dyn_cast_or_null<llvm::StructType>(
              translator.translateType(structure));
          if (!translated)
            return std::nullopt;
          fixedByteOffset = llvmDataLayout->getStructLayout(translated)
                                ->getElementOffset(rawIndex);
        } else {
          fixedByteOffset =
              getStructElementOffset(dataLayout, structure, rawIndex);
        }
        indexedType = structure.getBody()[rawIndex];
      } else {
        return std::nullopt;
      }

      if (fixedByteOffset) {
        if (*fixedByteOffset > maxSigned ||
            (canonicalIndexBits &&
             !llvm::isIntN(pointerIndexBits,
                           static_cast<std::int64_t>(*fixedByteOffset))) ||
            llvm::AddOverflow(constantByteOffset,
                              static_cast<std::int64_t>(*fixedByteOffset),
                              constantByteOffset))
          return std::nullopt;
        continue;
      }
      if (!strideBytes || *strideBytes > maxSigned ||
          !llvm::isIntN(pointerIndexBits,
                        static_cast<std::int64_t>(*strideBytes)) ||
          !llvm::isIntN(arithmeticBits,
                        static_cast<std::int64_t>(*strideBytes)))
        return std::nullopt;

      if (rawIndex == mlir::LLVM::GEPOp::kDynamicIndex) {
        if (dynamicOrdinal >= dynamicIndices.size())
          return std::nullopt;
        mlir::Value index = dynamicIndices[dynamicOrdinal++];
        std::optional<unsigned> indexBits;
        if (llvmDataLayout) {
          auto integer = llvm::dyn_cast<mlir::IntegerType>(index.getType());
          if (!integer || !integer.isSignless())
            return std::nullopt;
          indexBits = integer.getWidth();
        } else {
          indexBits = getIntegralIndexBitWidth(dataLayout, index.getType());
        }
        if (!indexBits || *indexBits > arithmeticBits)
          return std::nullopt;
        result.indexType =
            mlir::IntegerType::get(pointer.getContext(), arithmeticBits);
        result.terms.push_back(
            {index, static_cast<std::int64_t>(*strideBytes)});
        if (canonicalIndexBits) {
          if (llvm::isa<mlir::IndexType>(index.getType()) && *elementBytes != 1)
            return std::nullopt;
          std::optional<ExactElementStrideScale> elementScale =
              resolveExactElementStrideScale(index, *strideBytes,
                                             *elementBytes);
          if (!elementScale)
            return std::nullopt;
          result.elementTerms.push_back({index, elementScale->scale,
                                         elementScale->exactSignedDivideShift});
        }
        continue;
      }

      std::int64_t term = 0;
      if (llvm::MulOverflow(static_cast<std::int64_t>(rawIndex),
                            static_cast<std::int64_t>(*strideBytes), term) ||
          (canonicalIndexBits && !llvm::isIntN(pointerIndexBits, term)) ||
          llvm::AddOverflow(constantByteOffset, term, constantByteOffset))
        return std::nullopt;
    }
    if (dynamicOrdinal != dynamicIndices.size())
      return std::nullopt;
  }

  const bool elementAligned =
      constantByteOffset % static_cast<std::int64_t>(*elementBytes) == 0;
  if ((canonicalIndexBits && !elementAligned) ||
      !llvm::isIntN(pointerIndexBits, constantByteOffset) ||
      !llvm::isIntN(arithmeticBits, constantByteOffset))
    return std::nullopt;

  if (!result.indexType)
    result.indexType =
        mlir::IntegerType::get(pointer.getContext(), arithmeticBits);
  result.byteBias = constantByteOffset;
  if (elementAligned)
    result.elementBias =
        constantByteOffset / static_cast<std::int64_t>(*elementBytes);
  result.addressBitWidth = arithmeticBits;
  result.llvmIndexBitWidth = pointerIndexBits;
  for (mlir::LLVM::GEPOp gep : leafToRoot)
    result.gepsLeafToRoot.push_back(gep.getOperation());
  return result;
}

bool provesExactRootRelativeOffset(const ResolvedLinearMemoryAddress &address) {
  const unsigned canonicalBits = address.addressBitWidth;
  const unsigned llvmBits = address.llvmIndexBitWidth;
  if (canonicalBits > 64 || llvmBits > 64 ||
      llvmBits <= address.byteToElementShift ||
      address.terms.size() != address.elementTerms.size())
    return false;

  using Flags = mlir::LLVM::GEPNoWrapFlags;
  auto hasFlag = [](mlir::Operation *operation, Flags flag) {
    return mlir::LLVM::bitEnumContainsAny(
        llvm::cast<mlir::LLVM::GEPOp>(operation).getNoWrapFlags(), flag);
  };
  const auto &geps = address.gepsLeafToRoot;
  // Inbounds entails nusw for each GEP. Its nonzero steps stay in one
  // allocated object, whose extent cannot exceed the signed LLVM index
  // maximum. This bounds the complete displacement, not just each GEP.
  const bool withinObject = llvm::all_of(geps, [&](auto *operation) {
    return hasFlag(operation, Flags::inboundsFlag);
  });
  const bool singleSignedOffset = geps.size() == 1 &&
                                  llvm::cast<mlir::LLVM::GEPOp>(geps.front())
                                          .getRawConstantIndices()
                                          .size() == 1 &&
                                  hasFlag(geps.front(), Flags::nusw);
  const bool signedByteOffsets = withinObject || singleSignedOffset;
  const unsigned byteLimit = llvmBits - address.byteToElementShift;
  const auto byteMinimum = llvm::APInt::getSignedMinValue(byteLimit).sext(128);
  const auto byteMaximum = llvm::APInt::getSignedMaxValue(byteLimit).sext(128);
  llvm::APInt minimum(128, address.elementBias, true);
  llvm::APInt maximum = minimum;
  if (!minimum.isSignedIntN(canonicalBits))
    return false;

  IntegerRangeProof ranges(canonicalBits);
  for (const auto &term : address.elementTerms) {
    auto type = llvm::dyn_cast<mlir::IntegerType>(term.index.getType());
    if (!type || type.getWidth() > 64)
      return false;
    auto range = ranges.infer(term.index);
    if (!signedByteOffsets && (!range.smin().isSignedIntN(llvmBits) ||
                               !range.smax().isSignedIntN(llvmBits)))
      return false;
    const llvm::APInt scale(128, term.scale);
    auto low = range.smin().sext(128).ashr(term.exactSignedDivideShift) * scale;
    auto high =
        range.smax().sext(128).ashr(term.exactSignedDivideShift) * scale;
    // nusw also constrains signed index truncation and byte scaling. Check
    // each canonical intermediate in lowering's bias-first evaluation order.
    if (signedByteOffsets) {
      low = llvm::APIntOps::smax(low, byteMinimum);
      high = llvm::APIntOps::smin(high, byteMaximum);
    }
    if (low.sgt(high) || !low.isSignedIntN(canonicalBits) ||
        !high.isSignedIntN(canonicalBits))
      return false;
    minimum += low;
    maximum += high;
    if (!minimum.isSignedIntN(canonicalBits) ||
        !maximum.isSignedIntN(canonicalBits))
      return false;
  }
  return signedByteOffsets ||
         (minimum.isSignedIntN(byteLimit) && maximum.isSignedIntN(byteLimit));
}

std::optional<ResolvedLinearMemoryAddress>
resolveLinearMemoryAddress(mlir::Value pointer, mlir::Type accessType,
                           unsigned canonicalIndexBits) {
  return resolveLinearMemoryAddressImpl(pointer, accessType, canonicalIndexBits,
                                        [](mlir::Value) { return false; });
}

std::optional<ResolvedLinearMemoryAddress> resolveLinearMemoryAddress(
    mlir::Value pointer, mlir::Type accessType, unsigned canonicalIndexBits,
    llvm::function_ref<bool(mlir::Value)> isBoundaryRoot) {
  return resolveLinearMemoryAddressImpl(pointer, accessType, canonicalIndexBits,
                                        isBoundaryRoot);
}

std::optional<ResolvedLinearMemoryAddress>
resolveLinearPointerAddress(mlir::Value pointer, mlir::Type accessType) {
  return resolveLinearMemoryAddressImpl(pointer, accessType, std::nullopt,
                                        [](mlir::Value) { return false; });
}

std::optional<ResolvedLinearMemoryAddress> resolveLinearPointerAddress(
    mlir::Value pointer, mlir::Type accessType,
    llvm::function_ref<bool(mlir::Value)> isBoundaryRoot) {
  return resolveLinearMemoryAddressImpl(pointer, accessType, std::nullopt,
                                        isBoundaryRoot);
}

std::optional<std::uint64_t>
projectFixedAllocationByteCount(mlir::LLVM::AllocaOp allocation) {
  auto count = integerConstantValue(allocation.getArraySize());
  if (!count || count->isZero() || count->isNegative() ||
      count->getActiveBits() > 64)
    return std::nullopt;
  auto elementBytes =
      getFixedAllocationStride(allocation, allocation.getElemType());
  if (!elementBytes ||
      count->getZExtValue() >
          std::numeric_limits<std::uint64_t>::max() / *elementBytes)
    return std::nullopt;
  return count->getZExtValue() * *elementBytes;
}

std::optional<std::uint64_t>
projectAllocationAlignment(mlir::LLVM::AllocaOp allocation) {
  if (auto alignment = allocation.getAlignment(); alignment && *alignment)
    return alignment;
  mlir::Type type = allocation.getElemType();
  if (auto layout = getModuleLLVMDataLayout(allocation)) {
    llvm::LLVMContext context;
    mlir::LLVM::TypeToLLVMIRTranslator translator(context);
    if (auto *translated = translator.translateType(type);
        translated && translated->isSized())
      return layout->getABITypeAlign(translated).value();
    return std::nullopt;
  }
  return mlir::DataLayout::closest(allocation).getTypeABIAlignment(type);
}

std::optional<std::uint64_t> getFixedAllocationStride(mlir::Operation *scope,
                                                      mlir::Type type) {
  if (auto layout = getModuleLLVMDataLayout(scope)) {
    llvm::LLVMContext context;
    mlir::LLVM::TypeToLLVMIRTranslator translator(context);
    return getLLVMAllocByteSize(*layout, translator, type);
  }
  return getMLIRAllocByteSize(mlir::DataLayout::closest(scope), type);
}

std::optional<std::uint64_t>
getFixedStructFieldOffset(mlir::Operation *scope,
                          mlir::LLVM::LLVMStructType type, unsigned ordinal) {
  if (type.isOpaque() || ordinal >= type.getBody().size())
    return std::nullopt;
  if (auto layout = getModuleLLVMDataLayout(scope)) {
    llvm::LLVMContext context;
    mlir::LLVM::TypeToLLVMIRTranslator translator(context);
    auto *translated = llvm::dyn_cast_or_null<llvm::StructType>(
        translator.translateType(type));
    if (!translated || !translated->isSized())
      return std::nullopt;
    auto offset =
        layout->getStructLayout(translated)->getElementOffset(ordinal);
    return offset.isScalable() ? std::nullopt
                               : std::optional(offset.getFixedValue());
  }
  return getStructElementOffset(mlir::DataLayout::closest(scope), type,
                                ordinal);
}

} // namespace loom::frontend::analysis
