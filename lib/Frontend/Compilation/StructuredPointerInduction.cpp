#include "StructuredPointerInduction.h"

#include "Common/PointerLayout.h"
#include "Frontend/Analysis/CountedLoopProjection.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace loom::frontend::detail {
namespace {

bool isDefinedOutsideLoop(mlir::Value value, mlir::scf::WhileOp loop) {
  if (mlir::Operation *definition = value.getDefiningOp())
    return !loop->isAncestor(definition);
  auto argument = llvm::dyn_cast<mlir::BlockArgument>(value);
  mlir::Operation *owner =
      argument ? argument.getOwner()->getParentOp() : nullptr;
  return !owner || (owner != loop.getOperation() && !loop->isAncestor(owner));
}

struct UnitStepTermination final {
  unsigned lane;
  unsigned stateWidth;
};

std::optional<UnitStepTermination>
proveUnitStepTermination(mlir::scf::WhileOp loop) {
  mlir::Block *before = loop.getBeforeBody();
  mlir::Block *after = loop.getAfterBody();
  mlir::scf::ConditionOp condition = loop.getConditionOp();
  mlir::scf::YieldOp yield = loop.getYieldOp();
  auto compare = condition.getCondition().getDefiningOp<mlir::arith::CmpIOp>();
  if (!compare || compare->getParentRegion() != &loop.getBefore())
    return std::nullopt;

  for (unsigned lane = 0; lane < before->getNumArguments(); ++lane) {
    auto integer =
        llvm::dyn_cast<mlir::IntegerType>(before->getArgument(lane).getType());
    if (!integer || lane >= loop.getInits().size() ||
        lane >= condition.getArgs().size() ||
        lane >= after->getNumArguments() || lane >= yield.getResults().size() ||
        yield.getResults()[lane] != after->getArgument(lane))
      continue;

    auto update =
        condition.getArgs()[lane].getDefiningOp<mlir::arith::AddIOp>();
    if (!update || update->getParentRegion() != &loop.getBefore())
      continue;
    mlir::Value deltaValue;
    if (update.getLhs() == before->getArgument(lane))
      deltaValue = update.getRhs();
    else if (update.getRhs() == before->getArgument(lane))
      deltaValue = update.getLhs();
    else
      continue;
    mlir::IntegerAttr delta = getAddressIndexConstant(deltaValue);
    if (!delta || delta.getType() != integer ||
        (!delta.getValue().isOne() && !delta.getValue().isAllOnes()))
      continue;

    mlir::Value comparisonValue;
    if (compare.getLhs() == update.getResult())
      comparisonValue = compare.getRhs();
    else if (compare.getRhs() == update.getResult())
      comparisonValue = compare.getLhs();
    if (compare.getPredicate() == mlir::arith::CmpIPredicate::ne &&
        comparisonValue && isDefinedOutsideLoop(comparisonValue, loop))
      return UnitStepTermination{lane, integer.getWidth()};

    if (compare.getPredicate() == mlir::arith::CmpIPredicate::ne) {
      mlir::Value current = before->getArgument(lane);
      mlir::Value bound;
      if (compare.getLhs() == current)
        bound = compare.getRhs();
      else if (compare.getRhs() == current)
        bound = compare.getLhs();
      if (bound && isDefinedOutsideLoop(bound, loop))
        return UnitStepTermination{lane, integer.getWidth()};
    }

    if (delta.getValue().isOne() && comparisonValue &&
        isDefinedOutsideLoop(comparisonValue, loop)) {
      const bool updateOnLeft = compare.getLhs() == update.getResult();
      const bool updateOnRight = compare.getRhs() == update.getResult();
      const auto flags = update.getOverflowFlags();
      switch (compare.getPredicate()) {
      case mlir::arith::CmpIPredicate::slt:
        if (updateOnLeft && mlir::arith::bitEnumContainsAny(
                                flags, mlir::arith::IntegerOverflowFlags::nsw))
          return UnitStepTermination{lane, integer.getWidth()};
        break;
      case mlir::arith::CmpIPredicate::sgt:
        if (updateOnRight && mlir::arith::bitEnumContainsAny(
                                 flags, mlir::arith::IntegerOverflowFlags::nsw))
          return UnitStepTermination{lane, integer.getWidth()};
        break;
      case mlir::arith::CmpIPredicate::ult:
        if (updateOnLeft && mlir::arith::bitEnumContainsAny(
                                flags, mlir::arith::IntegerOverflowFlags::nuw))
          return UnitStepTermination{lane, integer.getWidth()};
        break;
      case mlir::arith::CmpIPredicate::ugt:
        if (updateOnRight && mlir::arith::bitEnumContainsAny(
                                 flags, mlir::arith::IntegerOverflowFlags::nuw))
          return UnitStepTermination{lane, integer.getWidth()};
        break;
      default:
        break;
      }
    }

    if (!delta.getValue().isAllOnes())
      continue;
    mlir::Value boundValue;
    bool countDown = false;
    switch (compare.getPredicate()) {
    case mlir::arith::CmpIPredicate::sgt:
    case mlir::arith::CmpIPredicate::ugt:
      countDown = compare.getLhs() == before->getArgument(lane);
      boundValue = compare.getRhs();
      break;
    case mlir::arith::CmpIPredicate::slt:
    case mlir::arith::CmpIPredicate::ult:
      countDown = compare.getRhs() == before->getArgument(lane);
      boundValue = compare.getLhs();
      break;
    default:
      break;
    }
    mlir::IntegerAttr one =
        boundValue ? getAddressIndexConstant(boundValue) : mlir::IntegerAttr{};
    if (countDown && one && one.getType() == integer && one.getValue().isOne())
      return UnitStepTermination{lane, integer.getWidth()};
  }
  return std::nullopt;
}

std::optional<llvm::APInt> constantGepIndex(mlir::LLVM::GEPOp gep) {
  auto indices = gep.getIndices();
  if (indices.size() != 1)
    return std::nullopt;
  auto index = indices[0];
  mlir::IntegerAttr constant =
      llvm::dyn_cast_if_present<mlir::IntegerAttr>(index);
  if (!constant)
    if (mlir::Value value = llvm::dyn_cast_if_present<mlir::Value>(index))
      constant = getAddressIndexConstant(value);
  return constant ? std::optional<llvm::APInt>(constant.getValue())
                  : std::nullopt;
}

mlir::Value invariantGepIndex(mlir::LLVM::GEPOp gep, mlir::scf::WhileOp loop) {
  auto indices = gep.getIndices();
  if (indices.size() != 1)
    return {};
  mlir::Value value = llvm::dyn_cast_if_present<mlir::Value>(indices[0]);
  if (!value || getAddressIndexConstant(value) ||
      !llvm::isa<mlir::IntegerType>(value.getType()))
    return {};
  return isDefinedOutsideLoop(value, loop) ? value : mlir::Value{};
}

bool collectPointerAccessElementType(
    mlir::Value pointer, mlir::Operation *ignored, mlir::Region *region,
    mlir::Type &accessType, bool &foundAccess,
    mlir::Operation *comparison = nullptr,
    mlir::Operation *forwardingCondition = nullptr) {
  for (mlir::OpOperand &use : pointer.getUses()) {
    if (use.getOwner() == ignored || use.getOwner() == comparison ||
        use.getOwner() == forwardingCondition)
      continue;
    if (!region->isAncestor(use.getOwner()->getParentRegion()))
      return false;
    mlir::Type current;
    if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(use.getOwner())) {
      if (load.getAddr() != pointer)
        return false;
      current = load.getResult().getType();
    } else if (auto store =
                   llvm::dyn_cast<mlir::LLVM::StoreOp>(use.getOwner())) {
      if (store.getAddr() != pointer)
        return false;
      current = store.getValue().getType();
    } else if (auto gep = llvm::dyn_cast<mlir::LLVM::GEPOp>(use.getOwner())) {
      if (gep.getBase() != pointer ||
          !collectPointerAccessElementType(gep.getResult(), ignored, region,
                                           accessType, foundAccess, comparison))
        return false;
      continue;
    } else {
      return false;
    }
    if (!accessType)
      accessType = current;
    else if (accessType != current)
      return false;
    foundAccess = true;
  }
  return true;
}

std::optional<mlir::Type> pointerLaneAccessElementType(
    mlir::BlockArgument pointer, mlir::LLVM::GEPOp update,
    mlir::Operation *feedback, mlir::Operation *comparison = nullptr,
    mlir::Operation *forwardingCondition = nullptr) {
  mlir::Type accessType;
  bool foundAccess = false;
  mlir::Region *region = pointer.getOwner()->getParent();
  if (!collectPointerAccessElementType(pointer, update.getOperation(), region,
                                       accessType, foundAccess, comparison,
                                       forwardingCondition) ||
      !collectPointerAccessElementType(update.getResult(), feedback, region,
                                       accessType, foundAccess, comparison) ||
      !foundAccess)
    return std::nullopt;
  return accessType;
}

// A condition can export the pre-update cursor in an extra exit lane. When
// the corresponding state is dead in the before region and the after region
// only forwards it, the lane can export the same pre-update offset.
bool collectPreviousPointerResults(
    mlir::scf::WhileOp loop, mlir::BlockArgument pointer,
    llvm::SmallVectorImpl<unsigned> &resultLanes) {
  auto condition = loop.getConditionOp();
  auto *before = loop.getBeforeBody();
  auto *after = loop.getAfterBody();
  auto yield = loop.getYieldOp();
  for (mlir::OpOperand &use : pointer.getUses()) {
    if (use.getOwner() != condition.getOperation())
      continue;
    unsigned ordinal = use.getOperandNumber() - 1;
    if (ordinal >= after->getNumArguments())
      return false;
    mlir::BlockArgument passed = after->getArgument(ordinal);
    if (ordinal < before->getNumArguments()) {
      if (!before->getArgument(ordinal).use_empty() ||
          ordinal >= yield.getNumOperands() || !passed.hasOneUse() ||
          yield.getOperand(ordinal) != passed)
        return false;
    } else if (!passed.use_empty()) {
      return false;
    }
    resultLanes.push_back(ordinal);
  }
  return true;
}

std::optional<llvm::APInt> constantElementStride(mlir::LLVM::GEPOp update,
                                                 const llvm::APInt &rawStride,
                                                 mlir::Type accessElementType) {
  std::optional<uint64_t> gepBytes =
      analysis::getFixedAllocationStride(update, update.getElemType());
  std::optional<uint64_t> accessBytes =
      analysis::getFixedAllocationStride(update, accessElementType);
  if (!gepBytes || !accessBytes)
    return std::nullopt;
  const unsigned width = rawStride.getBitWidth() + 65;
  llvm::APInt byteStride =
      rawStride.sext(width) * llvm::APInt(width, *gepBytes);
  llvm::APInt divisor(width, *accessBytes);
  if (!byteStride.srem(divisor).isZero())
    return std::nullopt;
  return byteStride.sdiv(divisor);
}

std::optional<loom::frontend::analysis::ExactElementStrideScale>
dynamicElementScale(mlir::LLVM::GEPOp update, mlir::Value invariantIndex,
                    mlir::Type accessElementType) {
  std::optional<uint64_t> gepBytes =
      analysis::getFixedAllocationStride(update, update.getElemType());
  std::optional<uint64_t> accessBytes =
      analysis::getFixedAllocationStride(update, accessElementType);
  if (!gepBytes || !accessBytes || !invariantIndex)
    return std::nullopt;
  return loom::frontend::analysis::resolveExactElementStrideScale(
      invariantIndex, *gepBytes, *accessBytes);
}

struct SignedRange final {
  llvm::APInt minimum;
  llvm::APInt maximum;
};

SignedRange fullSignedRange(unsigned width) {
  return SignedRange{llvm::APInt::getSignedMinValue(width),
                     llvm::APInt::getSignedMaxValue(width)};
}

std::optional<SignedRange> multiplySignedRanges(const SignedRange &lhs,
                                                const SignedRange &rhs,
                                                unsigned width) {
  const unsigned arithmeticWidth = width * 2;
  llvm::APInt products[] = {
      lhs.minimum.sext(arithmeticWidth) * rhs.minimum.sext(arithmeticWidth),
      lhs.minimum.sext(arithmeticWidth) * rhs.maximum.sext(arithmeticWidth),
      lhs.maximum.sext(arithmeticWidth) * rhs.minimum.sext(arithmeticWidth),
      lhs.maximum.sext(arithmeticWidth) * rhs.maximum.sext(arithmeticWidth)};
  llvm::APInt minimum = products[0];
  llvm::APInt maximum = products[0];
  for (const llvm::APInt &product : llvm::drop_begin(products)) {
    if (product.slt(minimum))
      minimum = product;
    if (product.sgt(maximum))
      maximum = product;
  }
  if (!minimum.isSignedIntN(width) || !maximum.isSignedIntN(width))
    return fullSignedRange(width);
  return SignedRange{minimum.trunc(width), maximum.trunc(width)};
}

std::optional<SignedRange> signedIndexRange(mlir::Value value) {
  auto type = llvm::dyn_cast<mlir::IntegerType>(value.getType());
  if (!type)
    return std::nullopt;
  const unsigned width = type.getWidth();
  if (mlir::IntegerAttr constant = getAddressIndexConstant(value))
    return SignedRange{constant.getValue(), constant.getValue()};
  if (auto extension = value.getDefiningOp<mlir::arith::ExtSIOp>()) {
    auto source =
        llvm::dyn_cast<mlir::IntegerType>(extension.getIn().getType());
    if (!source)
      return std::nullopt;
    if (std::optional<SignedRange> range = signedIndexRange(extension.getIn()))
      return SignedRange{range->minimum.sext(width),
                         range->maximum.sext(width)};
    return SignedRange{
        llvm::APInt::getSignedMinValue(source.getWidth()).sext(width),
        llvm::APInt::getSignedMaxValue(source.getWidth()).sext(width)};
  }
  if (auto extension = value.getDefiningOp<mlir::arith::ExtUIOp>()) {
    auto source =
        llvm::dyn_cast<mlir::IntegerType>(extension.getIn().getType());
    if (!source)
      return std::nullopt;
    if (std::optional<SignedRange> range = signedIndexRange(extension.getIn());
        range && !range->minimum.isNegative())
      return SignedRange{range->minimum.zext(width),
                         range->maximum.zext(width)};
    return SignedRange{llvm::APInt(width, 0),
                       llvm::APInt::getMaxValue(source.getWidth()).zext(width)};
  }
  if (auto shift = value.getDefiningOp<mlir::arith::ShLIOp>()) {
    mlir::IntegerAttr amount = getAddressIndexConstant(shift.getRhs());
    std::optional<SignedRange> source = signedIndexRange(shift.getLhs());
    if (!amount || !source || !amount.getValue().ult(width))
      return std::nullopt;
    const unsigned shiftAmount = amount.getValue().getZExtValue();
    bool minimumOverflow = false;
    bool maximumOverflow = false;
    llvm::APInt minimum = source->minimum.sshl_ov(shiftAmount, minimumOverflow);
    llvm::APInt maximum = source->maximum.sshl_ov(shiftAmount, maximumOverflow);
    if (!minimumOverflow && !maximumOverflow)
      return SignedRange{std::move(minimum), std::move(maximum)};
  }
  if (auto multiply = value.getDefiningOp<mlir::arith::MulIOp>()) {
    std::optional<SignedRange> lhs = signedIndexRange(multiply.getLhs());
    std::optional<SignedRange> rhs = signedIndexRange(multiply.getRhs());
    if (lhs && rhs)
      return multiplySignedRanges(*lhs, *rhs, width);
  }
  if (auto shift = value.getDefiningOp<mlir::arith::ShRUIOp>()) {
    mlir::IntegerAttr amount = getAddressIndexConstant(shift.getRhs());
    std::optional<SignedRange> source = signedIndexRange(shift.getLhs());
    if (!amount || !source || !amount.getValue().ult(width))
      return fullSignedRange(width);
    const unsigned shiftAmount = amount.getValue().getZExtValue();
    if (shiftAmount == 0)
      return source;
    if (!source->minimum.isNegative())
      return SignedRange{source->minimum.lshr(shiftAmount),
                         source->maximum.lshr(shiftAmount)};
    return SignedRange{llvm::APInt(width, 0),
                       llvm::APInt::getMaxValue(width).lshr(shiftAmount)};
  }
  if (auto bitAnd = value.getDefiningOp<mlir::arith::AndIOp>()) {
    mlir::IntegerAttr mask = getAddressIndexConstant(bitAnd.getLhs());
    if (!mask)
      mask = getAddressIndexConstant(bitAnd.getRhs());
    if (mask && !mask.getValue().isNegative())
      return SignedRange{llvm::APInt(width, 0), mask.getValue()};
  }
  return fullSignedRange(width);
}

bool enclosingGuardProvesNotEqual(mlir::scf::WhileOp loop, mlir::Value lhs,
                                  mlir::Value rhs) {
  mlir::Region *region = loop->getParentRegion();
  auto conditional =
      llvm::dyn_cast_or_null<mlir::scf::IfOp>(region->getParentOp());
  if (!conditional)
    return false;
  auto comparison =
      conditional.getCondition().getDefiningOp<mlir::arith::CmpIOp>();
  if (!comparison ||
      !((comparison.getLhs() == lhs && comparison.getRhs() == rhs) ||
        (comparison.getLhs() == rhs && comparison.getRhs() == lhs)))
    return false;
  const bool inThen = region == &conditional.getThenRegion();
  const bool inElse = region == &conditional.getElseRegion();
  return (inThen &&
          comparison.getPredicate() == mlir::arith::CmpIPredicate::ne) ||
         (inElse &&
          comparison.getPredicate() == mlir::arith::CmpIPredicate::eq);
}

std::optional<llvm::APInt>
proveMaximumUnitStepIterations(mlir::scf::WhileOp loop,
                               unsigned iterationLane) {
  if (auto counted = analysis::projectExactPostTestedCountedLoop(loop);
      counted && counted->inductionLane == iterationLane &&
      counted->upperBoundValue)
    return (*counted->upperBoundValue - *counted->lowerBoundValue)
        .udiv(*counted->stepValue);
  mlir::Block *before = loop.getBeforeBody();
  mlir::scf::ConditionOp condition = loop.getConditionOp();
  if (iterationLane >= before->getNumArguments() ||
      iterationLane >= loop.getInits().size() ||
      iterationLane >= condition.getArgs().size())
    return std::nullopt;

  mlir::BlockArgument induction = before->getArgument(iterationLane);
  auto update =
      condition.getArgs()[iterationLane].getDefiningOp<mlir::arith::AddIOp>();
  if (!update)
    return std::nullopt;
  mlir::Value deltaValue;
  if (update.getLhs() == induction)
    deltaValue = update.getRhs();
  else if (update.getRhs() == induction)
    deltaValue = update.getLhs();
  else
    return std::nullopt;
  mlir::IntegerAttr delta = getAddressIndexConstant(deltaValue);
  if (!delta || (!delta.getValue().isOne() && !delta.getValue().isAllOnes()))
    return std::nullopt;

  auto comparison =
      condition.getCondition().getDefiningOp<mlir::arith::CmpIOp>();
  if (!comparison ||
      comparison.getPredicate() != mlir::arith::CmpIPredicate::ne)
    return std::nullopt;
  mlir::Value bound;
  if (comparison.getLhs() == update.getResult())
    bound = comparison.getRhs();
  else if (comparison.getRhs() == update.getResult())
    bound = comparison.getLhs();
  else
    return std::nullopt;

  mlir::Value start = loop.getInits()[iterationLane];
  std::optional<SignedRange> startRange = signedIndexRange(start);
  std::optional<SignedRange> boundRange = signedIndexRange(bound);
  if (!startRange || !boundRange || startRange->minimum.isNegative() ||
      boundRange->minimum.isNegative())
    return std::nullopt;

  const bool guarded = enclosingGuardProvesNotEqual(loop, start, bound);
  llvm::APInt maximumDifference;
  if (delta.getValue().isAllOnes()) {
    if (startRange->minimum.slt(boundRange->maximum) ||
        (startRange->minimum == boundRange->maximum && !guarded))
      return std::nullopt;
    const unsigned arithmeticWidth = startRange->maximum.getBitWidth() + 1;
    maximumDifference = startRange->maximum.zext(arithmeticWidth) -
                        boundRange->minimum.zext(arithmeticWidth);
  } else {
    if (boundRange->minimum.slt(startRange->maximum) ||
        (boundRange->minimum == startRange->maximum && !guarded))
      return std::nullopt;
    const unsigned arithmeticWidth = boundRange->maximum.getBitWidth() + 1;
    maximumDifference = boundRange->maximum.zext(arithmeticWidth) -
                        startRange->minimum.zext(arithmeticWidth);
  }
  return maximumDifference.isZero()
             ? std::optional<llvm::APInt>{}
             : std::optional<llvm::APInt>{std::move(maximumDifference)};
}

bool scaledAccumulationFits(const SignedRange &range, uint64_t scale,
                            unsigned iterationWidth,
                            const std::optional<llvm::APInt> &maximumIterations,
                            unsigned width) {
  // The scale must be a positive signed value at the selected width before
  // an APInt of that width can represent it.
  if (scale == 0 || !llvm::isUIntN(width - 1, scale))
    return false;
  llvm::APInt scaleBits(width, scale);
  llvm::APInt maxIterations(width, 0);
  if (maximumIterations) {
    if (maximumIterations->isNegative() ||
        !maximumIterations->isSignedIntN(width))
      return false;
    maxIterations = maximumIterations->sextOrTrunc(width);
  } else {
    if (iterationWidth >= width - 1)
      return false;
    // A post-tested modular counter may return to its starting value only
    // after a full cycle. The failed-condition update is part of the domain.
    maxIterations.setBit(iterationWidth);
  }
  for (const llvm::APInt *endpoint : {&range.minimum, &range.maximum}) {
    if (!endpoint->isSignedIntN(width))
      return false;
    bool overflow = false;
    llvm::APInt scaled =
        endpoint->sextOrTrunc(width).smul_ov(scaleBits, overflow);
    if (overflow)
      return false;
    (void)scaled.smul_ov(maxIterations, overflow);
    if (overflow)
      return false;
  }
  return true;
}

bool pointerOffsetsFit(const PointerInductionLoop &loop, unsigned width) {
  // The pointer termination test subtracts the two invariant byte addresses
  // modulo their native width. Each memory lane still needs its own proof.
  if (loop.pointerTermination &&
      width != loop.pointerTermination->begin.addressBitWidth)
    return false;
  for (const PointerInductionLane &lane : loop.lanes) {
    if (const auto &advance = lane.stride.inboundsAdvance) {
      // Each update stays within the initial object. Its accumulated element
      // displacement therefore fits the native signed index width even when
      // the advance is computed by a nested loop.
      if (width != advance->llvmIndexBitWidth)
        return false;
      continue;
    }
    SignedRange range{llvm::APInt(1, 0), llvm::APInt(1, 0)};
    uint64_t scale = lane.stride.elementScale;
    if (lane.stride.constantElements) {
      range = SignedRange{*lane.stride.constantElements,
                          *lane.stride.constantElements};
      scale = 1;
    } else {
      std::optional<SignedRange> dynamic =
          signedIndexRange(lane.stride.invariantIndex);
      if (!dynamic)
        return false;
      range = std::move(*dynamic);
      if (lane.stride.exactSignedDivideShift != 0) {
        range.minimum = range.minimum.ashr(lane.stride.exactSignedDivideShift);
        range.maximum = range.maximum.ashr(lane.stride.exactSignedDivideShift);
      }
    }
    auto pointer = llvm::cast<mlir::LLVM::LLVMPointerType>(lane.base.getType());
    auto layout = resolvePointerLayout(lane.update, pointer.getAddressSpace());
    if (!layout) {
      llvm::consumeError(layout.takeError());
      return false;
    }
    auto bytes =
        analysis::getFixedAllocationStride(lane.update, lane.accessElementType);
    if (!bytes || !llvm::isPowerOf2_64(*bytes) ||
        llvm::Log2_64(*bytes) >= layout->addressBits)
      return false;
    const unsigned byteLimit = layout->addressBits - llvm::Log2_64(*bytes);
    // Every defined inbounds update keeps the induction pointer within its
    // initial object. Its total signed byte displacement therefore fits even
    // though the same fact need not hold for an unflagged induction update.
    const bool boundedByObject = mlir::LLVM::bitEnumContainsAny(
        lane.derivedNoWrapFlags, mlir::LLVM::GEPNoWrapFlags::inboundsFlag);
    if (loop.pointerTermination) {
      if (!boundedByObject || !lane.stride.constantElements ||
          !range.minimum.isSignedIntN(byteLimit))
        return false;
    } else if (!scaledAccumulationFits(
                   range, scale, loop.iterationStateWidth,
                   loop.maximumIterations,
                   boundedByObject ? width : std::min(width, byteLimit))) {
      // A native-width recurrence needs the exact stride and the inbounds
      // object proof, even when the integer trip count can cycle over its
      // entire width. A narrower recurrence still needs the range bound.
      if (!boundedByObject || width != layout->addressBits)
        return false;
      auto update = lane.update;
      auto advance = analysis::resolveLinearMemoryAddress(
          update.getResult(), lane.accessElementType, width);
      if (!advance || !analysis::provesExactRootRelativeOffset(*advance))
        return false;
    }
  }
  return true;
}

const PointerInductionLane *
findPointerResultLane(const PointerInductionLoop &loop, unsigned ordinal) {
  auto found = llvm::find_if(loop.lanes, [&](const PointerInductionLane &lane) {
    return lane.ordinal == ordinal ||
           llvm::is_contained(lane.previousResultLanes, ordinal);
  });
  return found == loop.lanes.end() ? nullptr : &*found;
}

mlir::Value buildDerivedPointer(mlir::OpBuilder &builder,
                                const PointerInductionLane &lane,
                                mlir::Value offset, mlir::Location location) {
  mlir::LLVM::GEPOp update = lane.update;
  auto derived = mlir::LLVM::GEPOp::create(
      builder, location, update.getResult().getType(), lane.accessElementType,
      lane.base, mlir::ValueRange{offset}, lane.derivedNoWrapFlags);
  derived->setDiscardableAttrs(update->getDiscardableAttrDictionary());
  return derived.getResult();
}

mlir::Value materializeElementStride(mlir::OpBuilder &builder,
                                     const PointerInductionLane &lane,
                                     mlir::IntegerType offsetType,
                                     mlir::Location location) {
  if (lane.stride.constantElements) {
    llvm::APInt bits =
        lane.stride.constantElements->sextOrTrunc(offsetType.getWidth());
    return mlir::arith::ConstantOp::create(
        builder, location, offsetType,
        mlir::IntegerAttr::get(offsetType, bits));
  }

  mlir::Value stride = lane.stride.invariantIndex;
  auto sourceType = llvm::cast<mlir::IntegerType>(stride.getType());
  if (sourceType.getWidth() < offsetType.getWidth())
    stride =
        mlir::arith::ExtSIOp::create(builder, location, offsetType, stride);
  else if (sourceType.getWidth() > offsetType.getWidth()) {
    auto trunc =
        mlir::arith::TruncIOp::create(builder, location, offsetType, stride);
    trunc.setOverflowFlags(mlir::arith::IntegerOverflowFlags::nsw);
    stride = trunc;
  }
  if (lane.stride.exactSignedDivideShift != 0) {
    auto shiftAmount = mlir::arith::ConstantOp::create(
        builder, location, offsetType,
        builder.getIntegerAttr(offsetType, lane.stride.exactSignedDivideShift));
    auto divide = mlir::arith::ShRSIOp::create(builder, location, stride,
                                               shiftAmount.getResult());
    divide.setIsExact(true);
    stride = divide;
  }
  if (lane.stride.elementScale == 1)
    return stride;
  auto scale = mlir::arith::ConstantOp::create(
      builder, location, offsetType,
      builder.getIntegerAttr(offsetType, lane.stride.elementScale));
  return mlir::arith::MulIOp::create(builder, location, stride, scale);
}

mlir::Value
materializeInboundsAdvance(mlir::OpBuilder &builder, mlir::Location loc,
                           const analysis::ResolvedLinearMemoryAddress &advance,
                           mlir::IntegerType type,
                           const mlir::IRMapping &mapping) {
  auto constant = [&](std::int64_t value) -> mlir::Value {
    return mlir::arith::ConstantOp::create(builder, loc, type,
                                           builder.getIntegerAttr(type, value));
  };
  mlir::Value offset = constant(advance.elementBias);
  for (const auto &term : advance.elementTerms) {
    mlir::Value index = mapping.lookupOrDefault(term.index);
    if (index.getType() != type)
      index = mlir::arith::ExtSIOp::create(builder, loc, type, index);
    if (term.exactSignedDivideShift) {
      auto divide = mlir::arith::ShRSIOp::create(
          builder, loc, index, constant(term.exactSignedDivideShift));
      divide.setIsExact(true);
      index = divide;
    }
    if (term.scale != 1)
      index = mlir::arith::MulIOp::create(builder, loc, index,
                                          constant(term.scale));
    offset = mlir::arith::AddIOp::create(builder, loc, offset, index);
  }
  return offset;
}

mlir::Value materializeByteOffset(
    mlir::OpBuilder &builder, mlir::Location location,
    const analysis::ResolvedLinearMemoryAddress &address,
    mlir::IntegerType type) {
  auto constant = [&](std::int64_t value) -> mlir::Value {
    return mlir::arith::ConstantOp::create(
        builder, location, type, builder.getIntegerAttr(type, value));
  };
  mlir::Value offset = constant(address.byteBias);
  for (const auto &term : address.terms) {
    mlir::Value index = term.index;
    auto sourceType = llvm::cast<mlir::IntegerType>(index.getType());
    if (sourceType.getWidth() < type.getWidth())
      index = mlir::arith::ExtSIOp::create(builder, location, type, index);
    if (term.byteStride != 1)
      index = mlir::arith::MulIOp::create(
          builder, location, index, constant(term.byteStride));
    offset = mlir::arith::AddIOp::create(builder, location, offset, index);
  }
  return offset;
}

} // namespace

std::optional<PointerInductionLoop>
analyzePointerInductionLoop(mlir::scf::WhileOp loop) {
  std::optional<UnitStepTermination> termination =
      proveUnitStepTermination(loop);
  auto pointerTermination = analysis::projectPointerLoopTermination(loop);
  if (!termination && !pointerTermination)
    return std::nullopt;

  mlir::Block *before = loop.getBeforeBody();
  mlir::Block *after = loop.getAfterBody();
  mlir::scf::ConditionOp condition = loop.getConditionOp();
  mlir::scf::YieldOp yield = loop.getYieldOp();
  PointerInductionLoop result{
      loop,
      termination ? termination->stateWidth
                  : pointerTermination->begin.addressBitWidth,
      termination ? proveMaximumUnitStepIterations(loop, termination->lane)
                  : std::nullopt,
      {},
      pointerTermination};
  for (unsigned lane = 0; lane < before->getNumArguments(); ++lane) {
    if (!llvm::isa<mlir::LLVM::LLVMPointerType>(
            before->getArgument(lane).getType()))
      continue;
    if (lane >= loop.getInits().size() || lane >= condition.getArgs().size() ||
        lane >= after->getNumArguments() || lane >= yield.getResults().size() ||
        loop.getInits()[lane].getType() !=
            before->getArgument(lane).getType() ||
        condition.getArgs()[lane].getType() !=
            before->getArgument(lane).getType() ||
        after->getArgument(lane).getType() !=
            before->getArgument(lane).getType() ||
        yield.getResults()[lane] != after->getArgument(lane))
      continue;

    auto update = condition.getArgs()[lane].getDefiningOp<mlir::LLVM::GEPOp>();
    if (!update || update->getParentRegion() != &loop.getBefore())
      continue;
    mlir::Value laneArgument = before->getArgument(lane);
    mlir::Value base = update.getBase();
    while (auto gep = base.getDefiningOp<mlir::LLVM::GEPOp>())
      base = gep.getBase();
    if (base != laneArgument)
      continue;
    unsigned feedbackUses = 0;
    for (mlir::OpOperand &use : update.getResult().getUses())
      if (use.getOwner() == condition.getOperation())
        ++feedbackUses;
    if (feedbackUses != 1)
      continue;
    llvm::SmallVector<unsigned, 2> previousResultLanes;
    if (!collectPreviousPointerResults(loop, before->getArgument(lane),
                                       previousResultLanes))
      continue;
    std::optional<mlir::Type> accessElementType = pointerLaneAccessElementType(
        before->getArgument(lane), update, condition,
        pointerTermination ? pointerTermination->comparison.getOperation()
                           : nullptr,
        condition);
    if (!accessElementType)
      continue;

    PointerInductionStride stride;
    auto flags = update.getNoWrapFlags();
    if (update.getBase() == laneArgument) {
      if (auto rawStride = constantGepIndex(update))
        stride.constantElements =
            constantElementStride(update, *rawStride, *accessElementType);
      else if (auto index = invariantGepIndex(update, loop)) {
        if (auto scale =
                dynamicElementScale(update, index, *accessElementType)) {
          stride.invariantIndex = index;
          stride.elementScale = static_cast<uint64_t>(scale->scale);
          stride.exactSignedDivideShift = scale->exactSignedDivideShift;
        }
      }
    }
    if (!stride.constantElements && !stride.invariantIndex &&
        !pointerTermination) {
      auto type =
          llvm::cast<mlir::LLVM::LLVMPointerType>(laneArgument.getType());
      auto layout = resolvePointerLayout(update, type.getAddressSpace());
      if (!layout) {
        llvm::consumeError(layout.takeError());
        continue;
      }
      using GepFlags = mlir::LLVM::GEPNoWrapFlags;
      auto advance = analysis::resolveLinearMemoryAddress(
          update, *accessElementType, layout->addressBits);
      if (!advance || !analysis::provesExactRootRelativeOffset(*advance) ||
          !llvm::all_of(advance->gepsLeafToRoot, [](mlir::Operation *op) {
            return mlir::LLVM::bitEnumContainsAny(
                llvm::cast<mlir::LLVM::GEPOp>(op).getNoWrapFlags(),
                GepFlags::inboundsFlag);
          }))
        continue;
      stride.inboundsAdvance = std::move(advance);
      flags = GepFlags::inbounds;
    }
    if (!stride.constantElements && !stride.invariantIndex &&
        !stride.inboundsAdvance)
      continue;
    result.lanes.push_back(PointerInductionLane{lane, loop.getInits()[lane],
                                                update, *accessElementType,
                                                std::move(stride), flags,
                                                std::move(previousResultLanes)});
  }
  if (result.lanes.empty() ||
      (pointerTermination &&
       llvm::none_of(result.lanes, [&](const PointerInductionLane &lane) {
         return lane.ordinal == pointerTermination->pointerLane;
       })))
    return std::nullopt;
  return result;
}

llvm::SmallVector<PointerInductionLoop, 4>
collectPointerInductionLoops(mlir::Operation *operation) {
  llvm::SmallVector<PointerInductionLoop, 4> loops;
  operation->walk([&](mlir::scf::WhileOp loop) {
    if (std::optional<PointerInductionLoop> plan =
            analyzePointerInductionLoop(loop))
      loops.push_back(std::move(*plan));
  });
  return loops;
}

const PointerInductionLane *findPointerLane(const PointerInductionLoop &loop,
                                            unsigned ordinal) {
  auto found = llvm::find_if(loop.lanes, [&](const PointerInductionLane &lane) {
    return lane.ordinal == ordinal;
  });
  return found == loop.lanes.end() ? nullptr : &*found;
}

std::optional<std::string> explainPointerIndexNarrowingRejection(
    llvm::ArrayRef<PointerInductionLoop> loops, unsigned width) {
  for (const PointerInductionLoop &loop : loops)
    if (!pointerOffsetsFit(loop, width))
      return "cannot prove a pointer induction offset fits the selected signed "
             "width";
  return std::nullopt;
}

void normalizeInferredCountedPointerAddresses(mlir::Operation *selection,
                                              unsigned width) {
  selection->walk([&](mlir::scf::ForOp loop) {
    auto iv =
        llvm::dyn_cast<mlir::IntegerType>(loop.getInductionVar().getType());
    auto lower = getAddressIndexConstant(loop.getLowerBound());
    auto step = getAddressIndexConstant(loop.getStep());
    if (!iv || iv.getWidth() > width || loop.getUnsignedCmp() || !lower ||
        !lower.getValue().isZero() || !step || !step.getValue().isOne())
      return;

    auto *yield = loop.getBody()->getTerminator();
    for (auto [ordinal, lane] : llvm::enumerate(loop.getRegionIterArgs())) {
      if (!loop.getResult(ordinal).use_empty() ||
          !llvm::isa<mlir::LLVM::LLVMPointerType>(lane.getType()))
        continue;
      auto update =
          yield->getOperand(ordinal).getDefiningOp<mlir::LLVM::GEPOp>();
      using Flags = mlir::LLVM::GEPNoWrapFlags;
      if (!update || update.getBase() != lane || !update->hasOneUse() ||
          !mlir::LLVM::bitEnumContainsAny(update.getNoWrapFlags(),
                                          Flags::inboundsFlag))
        continue;
      auto index = constantGepIndex(update);
      auto element = pointerLaneAccessElementType(lane, update, yield);
      if (!index || !element)
        continue;
      auto stride = constantElementStride(update, *index, *element);
      auto advance =
          analysis::resolveLinearMemoryAddress(update, *element, width);
      if (!stride || !stride->isSignedIntN(width) || !advance ||
          width != advance->llvmIndexBitWidth ||
          !analysis::provesExactRootRelativeOffset(*advance))
        continue;

      mlir::OpBuilder builder = mlir::OpBuilder::atBlockBegin(loop.getBody());
      auto loc = update.getLoc();
      auto type = builder.getIntegerType(width);
      mlir::Value iteration = loop.getInductionVar();
      if (iv != type)
        iteration = mlir::arith::ExtSIOp::create(builder, loc, type, iteration);
      auto scale = mlir::arith::ConstantOp::create(
          builder, loc, type,
          builder.getIntegerAttr(type, stride->sextOrTrunc(width)));
      mlir::Value offset =
          mlir::arith::MulIOp::create(builder, loc, iteration, scale);
      PointerInductionLane projection{static_cast<unsigned>(ordinal),
                                      loop.getInitArgs()[ordinal],
                                      update,
                                      *element,
                                      {},
                                      Flags::inbounds,
                                      {}};
      lane.replaceAllUsesExcept(
          buildDerivedPointer(builder, projection, offset, loc), update);
      // No use observes the exit pointer. Keeping this lane invariant makes
      // its dead feedback removable without changing the loop's block lineage.
      yield->setOperand(ordinal, lane);
      update.erase();
    }
  });
}

llvm::Expected<mlir::scf::WhileOp>
rewritePointerInductionLoop(const PointerInductionLoop &plan, unsigned width,
                            BlockReplacementObserver observeReplacement) {
  mlir::scf::WhileOp loop = plan.operation;
  mlir::OpBuilder builder(loop);
  mlir::IntegerType offsetType = builder.getIntegerType(width);
  auto zero =
      mlir::arith::ConstantOp::create(builder, loop.getLoc(), offsetType,
                                      builder.getIntegerAttr(offsetType, 0));

  mlir::Value terminationByteOffset;
  if (plan.pointerTermination) {
    auto termination = *plan.pointerTermination;
    auto begin = materializeByteOffset(builder, loop.getLoc(),
                                        termination.begin, offsetType);
    auto end = materializeByteOffset(builder, loop.getLoc(),
                                      termination.end, offsetType);
    terminationByteOffset =
        mlir::arith::SubIOp::create(builder, loop.getLoc(), end, begin);
  }

  llvm::SmallVector<mlir::Value, 4> inits(loop.getInits());
  llvm::SmallVector<mlir::Type, 4> resultTypes(loop.getResultTypes());
  for (const PointerInductionLane &lane : plan.lanes) {
    inits[lane.ordinal] = zero;
    resultTypes[lane.ordinal] = offsetType;
    for (unsigned previous : lane.previousResultLanes) {
      if (previous < inits.size())
        inits[previous] = zero;
      resultTypes[previous] = offsetType;
    }
  }

  llvm::Error observerError = llvm::Error::success();
  auto observe = [&](mlir::Block *source, mlir::Block *replacement) {
    if (observerError)
      return;
    observerError = observeReplacement(source, replacement);
  };
  auto observeNestedBlocks = [&](mlir::Block *source,
                                 const mlir::IRMapping &mapping) {
    for (mlir::Operation &operation : *source)
      operation.walk([&](mlir::Operation *nested) {
        for (mlir::Region &region : nested->getRegions())
          for (mlir::Block &block : region)
            if (mlir::Block *replacement = mapping.lookupOrNull(&block))
              observe(&block, replacement);
      });
  };

  auto buildBefore = [&](mlir::OpBuilder &bodyBuilder, mlir::Location location,
                         mlir::ValueRange arguments) {
    mlir::IRMapping mapping;
    for (unsigned ordinal = 0; ordinal < arguments.size(); ++ordinal) {
      if (const PointerInductionLane *lane = findPointerLane(plan, ordinal)) {
        mapping.map(loop.getBeforeBody()->getArgument(ordinal),
                    buildDerivedPointer(bodyBuilder, *lane, arguments[ordinal],
                                        location));
      } else {
        mapping.map(loop.getBeforeBody()->getArgument(ordinal),
                    arguments[ordinal]);
      }
    }

    llvm::SmallVector<mlir::Value, 4> nextOffsets(
        loop.getConditionOp().getArgs().size());
    llvm::SmallPtrSet<mlir::Operation *, 4> skippedUpdates;
    llvm::DenseMap<mlir::Operation *, const PointerInductionLane *>
        localAdvances;
    for (const PointerInductionLane &lane : plan.lanes) {
      mlir::LLVM::GEPOp update = lane.update;
      for (unsigned previous : lane.previousResultLanes)
        nextOffsets[previous] = arguments[lane.ordinal];
      skippedUpdates.insert(update.getOperation());
      if (lane.stride.inboundsAdvance) {
        localAdvances.try_emplace(update, &lane);
        continue;
      }
      mlir::Value stride = materializeElementStride(
          bodyBuilder, lane, offsetType, update.getLoc());
      nextOffsets[lane.ordinal] = mlir::arith::AddIOp::create(
          bodyBuilder, update.getLoc(), arguments[lane.ordinal], stride);
      mapping.map(update.getResult(),
                  buildDerivedPointer(bodyBuilder, lane,
                                      nextOffsets[lane.ordinal],
                                      update.getLoc()));
    }
    for (mlir::Operation &operation :
         loop.getBeforeBody()->without_terminator()) {
      if (plan.pointerTermination &&
          plan.pointerTermination->comparison == &operation) {
        auto termination = *plan.pointerTermination;
        const auto *lane = findPointerLane(plan, termination.pointerLane);
        const auto bytes = analysis::getFixedAllocationStride(
            lane->update, lane->accessElementType);
        mlir::Value offset = nextOffsets[termination.pointerLane];
        if (*bytes != 1) {
          auto scale = mlir::arith::ConstantOp::create(
              bodyBuilder, operation.getLoc(), offsetType,
              bodyBuilder.getIntegerAttr(offsetType, *bytes));
          offset = mlir::arith::MulIOp::create(
              bodyBuilder, operation.getLoc(), offset, scale);
        }
        auto predicate = termination.comparison.getPredicate() ==
                                 mlir::LLVM::ICmpPredicate::eq
                             ? mlir::arith::CmpIPredicate::eq
                             : mlir::arith::CmpIPredicate::ne;
        auto compare = mlir::arith::CmpIOp::create(
            bodyBuilder, operation.getLoc(), predicate, offset,
            terminationByteOffset);
        mapping.map(operation.getResult(0), compare.getResult());
      } else if (const auto *lane = localAdvances.lookup(&operation)) {
        auto loc = operation.getLoc();
        mlir::Value stride = materializeInboundsAdvance(
            bodyBuilder, loc, *lane->stride.inboundsAdvance, offsetType,
            mapping);
        auto &next = nextOffsets[lane->ordinal];
        next = mlir::arith::AddIOp::create(bodyBuilder, loc,
                                           arguments[lane->ordinal], stride);
        auto update = lane->update;
        mapping.map(update.getResult(),
                    buildDerivedPointer(bodyBuilder, *lane, next, loc));
      } else if (!skippedUpdates.contains(&operation)) {
        bodyBuilder.clone(operation, mapping);
      }
    }
    observe(loop.getBeforeBody(), bodyBuilder.getInsertionBlock());
    observeNestedBlocks(loop.getBeforeBody(), mapping);

    llvm::SmallVector<mlir::Value, 4> nextArguments;
    nextArguments.reserve(loop.getConditionOp().getArgs().size());
    for (auto [ordinal, value] :
         llvm::enumerate(loop.getConditionOp().getArgs())) {
      if (nextOffsets[ordinal])
        nextArguments.push_back(nextOffsets[ordinal]);
      else
        nextArguments.push_back(mapping.lookupOrDefault(value));
    }
    mlir::scf::ConditionOp::create(
        bodyBuilder, loop.getConditionOp().getLoc(),
        mapping.lookupOrDefault(loop.getConditionOp().getCondition()),
        nextArguments);
  };

  auto buildAfter = [&](mlir::OpBuilder &bodyBuilder, mlir::Location location,
                        mlir::ValueRange arguments) {
    mlir::IRMapping mapping;
    for (unsigned ordinal = 0; ordinal < arguments.size(); ++ordinal) {
      mlir::BlockArgument oldArgument =
          loop.getAfterBody()->getArgument(ordinal);
      if (const PointerInductionLane *lane = findPointerLane(plan, ordinal)) {
        bool hasPayloadUse =
            llvm::any_of(oldArgument.getUsers(), [&](mlir::Operation *user) {
              return user != loop.getYieldOp().getOperation();
            });
        if (hasPayloadUse)
          mapping.map(oldArgument,
                      buildDerivedPointer(bodyBuilder, *lane,
                                          arguments[ordinal], location));
      } else {
        mapping.map(oldArgument, arguments[ordinal]);
      }
    }
    for (mlir::Operation &operation : loop.getAfterBody()->without_terminator())
      bodyBuilder.clone(operation, mapping);
    observe(loop.getAfterBody(), bodyBuilder.getInsertionBlock());
    observeNestedBlocks(loop.getAfterBody(), mapping);

    llvm::SmallVector<mlir::Value, 4> yields;
    yields.reserve(loop.getYieldOp().getResults().size());
    for (auto [ordinal, value] :
         llvm::enumerate(loop.getYieldOp().getResults())) {
      if (findPointerResultLane(plan, ordinal))
        yields.push_back(arguments[ordinal]);
      else
        yields.push_back(mapping.lookupOrDefault(value));
    }
    mlir::scf::YieldOp::create(bodyBuilder, loop.getYieldOp().getLoc(), yields);
  };

  auto replacement = mlir::scf::WhileOp::create(
      builder, loop.getLoc(), resultTypes, inits, buildBefore, buildAfter);
  if (observerError) {
    replacement.erase();
    return std::move(observerError);
  }
  replacement->setDiscardableAttrs(loop->getDiscardableAttrDictionary());

  builder.setInsertionPointAfter(replacement);
  for (unsigned ordinal = 0; ordinal < loop.getNumResults(); ++ordinal) {
    if (const auto *lane = findPointerResultLane(plan, ordinal)) {
      if (!loop.getResult(ordinal).use_empty()) {
        mlir::Value pointer = buildDerivedPointer(
            builder, *lane, replacement.getResult(ordinal), loop.getLoc());
        loop.getResult(ordinal).replaceAllUsesWith(pointer);
      }
    } else {
      loop.getResult(ordinal).replaceAllUsesWith(
          replacement.getResult(ordinal));
    }
  }
  loop.erase();
  return replacement;
}

} // namespace loom::frontend::detail
