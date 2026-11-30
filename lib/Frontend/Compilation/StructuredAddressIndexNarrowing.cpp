#include "StructuredAddressIndexNarrowing.h"
#include "StructuredPointerInduction.h"

#include "Common/PointerLayout.h"
#include "Dataflow/IR/DataflowDialect.h"
#include "Frontend/Analysis/CountedLoopProjection.h"
#include "Frontend/Analysis/MemoryAddressProjection.h"
#include "Frontend/IR/LoomDialect.h"
#include "Frontend/Lowering/GraphMemoryAddressing.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <string>

namespace loom::frontend::detail {
char AddressIndexContractRejection::ID = 0;

mlir::IntegerAttr getAddressIndexConstant(mlir::Value value) {
  auto constant = value.getDefiningOp<mlir::arith::ConstantOp>();
  return constant ? llvm::dyn_cast<mlir::IntegerAttr>(constant.getValue())
                  : mlir::IntegerAttr{};
}

namespace {

llvm::Error invalid(const llvm::Twine &message) {
  return llvm::createStringError(
      llvm::inconvertibleErrorCode(),
      "ownership_candidate_invalid: canonical index materialization " +
          message);
}

llvm::Error reject(const llvm::Twine &message) {
  return llvm::make_error<AddressIndexContractRejection>(message.str());
}

bool fitsSignedWidth(mlir::IntegerAttr value, unsigned width) {
  return value && value.getValue().isSignedIntN(width);
}

/// Proves the exact post-tested counted-loop shape emitted by pinned
/// CFG-to-SCF structurization. The induction value used by the loop body is
/// start, start+step, ..., bound-step. A positive no-signed-wrap step and exact
/// landing on the constant bound make that complete domain finite and known.
bool provesPostTestedInductionDomain(mlir::Value value, unsigned targetWidth) {
  auto induction = llvm::dyn_cast<mlir::BlockArgument>(value);
  if (!induction)
    return false;
  auto loop = llvm::dyn_cast_or_null<mlir::scf::WhileOp>(
      induction.getOwner()->getParentOp());
  if (!loop || induction.getOwner() != loop.getBeforeBody())
    return false;

  std::optional<loom::frontend::analysis::ExactPostTestedCountedLoopProjection>
      projection =
          loom::frontend::analysis::projectExactPostTestedCountedLoop(loop);
  if (!projection || projection->inductionLane != induction.getArgNumber() ||
      !projection->lowerBoundValue || !projection->upperBoundValue ||
      !projection->stepValue)
    return false;

  auto sourceType = llvm::dyn_cast<mlir::IntegerType>(induction.getType());
  if (!sourceType || sourceType.getWidth() <= targetWidth)
    return false;
  llvm::APInt last = *projection->upperBoundValue - *projection->stepValue;
  return projection->lowerBoundValue->isSignedIntN(targetWidth) &&
         last.isSignedIntN(targetWidth);
}

// Clang commonly emits a counted scf.while with an unsigned or signed
// less-than test rather than the canonical `!=` form used by the exact
// post-tested-loop projection above.  A positive constant step from a
// constant non-negative start to a constant bound is still an exact finite
// domain: the condition is checked on the updated value, so no wrap can occur
// before the first value that fails the bound.  Keep this proof local to the
// induction value and require the complete comparison shape before narrowing.
bool provesBoundedWhileInductionDomain(mlir::Value value,
                                       unsigned targetWidth) {
  auto induction = llvm::dyn_cast<mlir::BlockArgument>(value);
  if (!induction)
    return false;
  auto loop = llvm::dyn_cast_or_null<mlir::scf::WhileOp>(
      induction.getOwner()->getParentOp());
  if (!loop || induction.getOwner() != loop.getBeforeBody())
    return false;
  auto integer = llvm::dyn_cast<mlir::IntegerType>(induction.getType());
  if (!integer || induction.getArgNumber() >= loop.getInits().size())
    return false;
  mlir::IntegerAttr lower =
      getAddressIndexConstant(loop.getInits()[induction.getArgNumber()]);
  if (!lower || lower.getType() != integer || lower.getValue().isNegative())
    return false;

  mlir::scf::ConditionOp condition = loop.getConditionOp();
  const unsigned lane = induction.getArgNumber();
  if (lane >= condition.getArgs().size() ||
      lane >= loop.getAfterBody()->getNumArguments() ||
      lane >= loop.getYieldOp().getNumOperands() ||
      loop.getYieldOp().getOperand(lane) !=
          loop.getAfterBody()->getArgument(lane))
    return false;
  auto update = condition.getArgs()[induction.getArgNumber()]
                    .getDefiningOp<mlir::arith::AddIOp>();
  if (!update || update->getParentRegion() != &loop.getBefore())
    return false;
  mlir::Value stepValue;
  if (update.getLhs() == induction)
    stepValue = update.getRhs();
  else if (update.getRhs() == induction)
    stepValue = update.getLhs();
  else
    return false;
  mlir::IntegerAttr step = getAddressIndexConstant(stepValue);
  if (!step || step.getType() != integer ||
      !step.getValue().isStrictlyPositive())
    return false;

  auto compare = condition.getCondition().getDefiningOp<mlir::arith::CmpIOp>();
  if (!compare || compare->getParentRegion() != &loop.getBefore())
    return false;
  mlir::Value boundValue;
  mlir::arith::CmpIPredicate predicate = compare.getPredicate();
  if (compare.getLhs() == update.getResult())
    boundValue = compare.getRhs();
  else if (compare.getRhs() == update.getResult()) {
    boundValue = compare.getLhs();
    // Exchange operands without negating the condition. An inclusive bound
    // visits the endpoint and cannot use this strict-bound domain proof.
    if (predicate == mlir::arith::CmpIPredicate::sgt)
      predicate = mlir::arith::CmpIPredicate::slt;
    else if (predicate == mlir::arith::CmpIPredicate::ugt)
      predicate = mlir::arith::CmpIPredicate::ult;
    else
      return false;
  } else {
    return false;
  }
  if (predicate != mlir::arith::CmpIPredicate::ult &&
      predicate != mlir::arith::CmpIPredicate::slt)
    return false;
  mlir::IntegerAttr bound = getAddressIndexConstant(boundValue);
  if (!bound || bound.getType() != integer)
    return false;

  const unsigned width = integer.getWidth();
  llvm::APInt lowerValue = lower.getValue();
  llvm::APInt boundValueBits = bound.getValue();
  llvm::APInt stepBits = step.getValue();
  if (predicate == mlir::arith::CmpIPredicate::slt) {
    if (!lowerValue.slt(boundValueBits) || stepBits.isNegative())
      return false;
    const llvm::APInt signedMaximum = llvm::APInt::getSignedMaxValue(width);
    if (boundValueBits.ugt(signedMaximum) || stepBits.ugt(signedMaximum) ||
        boundValueBits.ugt(signedMaximum - stepBits))
      return false;
  } else {
    if (!lowerValue.ult(boundValueBits))
      return false;
    const llvm::APInt unsignedMaximum = llvm::APInt::getMaxValue(width);
    // The condition is tested after the increment.  Requiring the bound and
    // one additional step to stay below the unsigned maximum rules out a
    // wrapped update that could re-enter the loop.
    if (stepBits.ugt(unsignedMaximum - boundValueBits))
      return false;
  }

  llvm::APInt start = lowerValue.zext(width + 1);
  llvm::APInt delta = stepBits.zext(width + 1);
  llvm::APInt last =
      start + (boundValueBits.zext(width + 1) - start - 1).udiv(delta) * delta;
  if (!last.isSignedIntN(width))
    return false;
  return lower.getValue().isSignedIntN(targetWidth) &&
         last.isSignedIntN(targetWidth);
}

bool provesForInductionDomain(mlir::Value value, unsigned targetWidth) {
  auto induction = llvm::dyn_cast<mlir::BlockArgument>(value);
  if (!induction)
    return false;
  auto loop = llvm::dyn_cast_or_null<mlir::scf::ForOp>(
      induction.getOwner()->getParentOp());
  if (!loop || induction.getOwner() != loop.getBody() ||
      induction != loop.getInductionVar())
    return false;

  auto sourceType = llvm::dyn_cast<mlir::IntegerType>(induction.getType());
  if (!sourceType || sourceType.getWidth() <= targetWidth)
    return false;
  mlir::IntegerAttr lower = getAddressIndexConstant(loop.getLowerBound());
  mlir::IntegerAttr upper = getAddressIndexConstant(loop.getUpperBound());
  mlir::IntegerAttr step = getAddressIndexConstant(loop.getStep());
  if (!lower || !upper || !step || lower.getType() != sourceType ||
      upper.getType() != sourceType || step.getType() != sourceType)
    return false;

  const unsigned arithmeticWidth = sourceType.getWidth() + 1;
  llvm::APInt lowerValue = lower.getValue().sext(arithmeticWidth);
  llvm::APInt upperValue = upper.getValue().sext(arithmeticWidth);
  llvm::APInt stepValue = step.getValue().sext(arithmeticWidth);
  if (lowerValue.isNegative() || !stepValue.isStrictlyPositive() ||
      !lowerValue.slt(upperValue))
    return false;
  llvm::APInt last =
      lowerValue + ((upperValue - lowerValue - 1).sdiv(stepValue) * stepValue);
  return lowerValue.isSignedIntN(targetWidth) && last.isSignedIntN(targetWidth);
}

bool provesSignedFit(mlir::Value value, unsigned targetWidth) {
  if (mlir::IntegerAttr constant = getAddressIndexConstant(value))
    return fitsSignedWidth(constant, targetWidth);

  if (auto extension = value.getDefiningOp<mlir::arith::ExtSIOp>()) {
    auto sourceType =
        llvm::dyn_cast<mlir::IntegerType>(extension.getIn().getType());
    if (sourceType && sourceType.getWidth() <= targetWidth)
      return true;
  }

  if (auto extension = value.getDefiningOp<mlir::arith::ExtUIOp>()) {
    auto sourceType =
        llvm::dyn_cast<mlir::IntegerType>(extension.getIn().getType());
    if (sourceType &&
        (sourceType.getWidth() < targetWidth ||
         (sourceType.getWidth() == targetWidth && extension.getNonNeg())))
      return true;
  }

  if (auto cast = value.getDefiningOp<mlir::arith::IndexCastOp>()) {
    auto sourceType = llvm::dyn_cast<mlir::IntegerType>(cast.getIn().getType());
    if (sourceType && sourceType.getWidth() <= targetWidth)
      return true;
    return provesSignedFit(cast.getIn(), targetWidth);
  }

  if (auto cast = value.getDefiningOp<mlir::arith::IndexCastUIOp>()) {
    auto sourceType = llvm::dyn_cast<mlir::IntegerType>(cast.getIn().getType());
    return sourceType && sourceType.getWidth() < targetWidth;
  }

  return provesPostTestedInductionDomain(value, targetWidth) ||
         provesBoundedWhileInductionDomain(value, targetWidth) ||
         provesForInductionDomain(value, targetWidth);
}

llvm::Error
materializeDataLayoutEndiannessProjectionImpl(mlir::ModuleOp module) {
  mlir::MLIRContext *context = module.getContext();
  mlir::StringAttr endiannessKey = mlir::StringAttr::get(
      context, mlir::DLTIDialect::kDataLayoutEndiannessKey);

  mlir::DataLayoutSpecInterface current = module.getDataLayoutSpec();
  bool hasEndianness = false;
  mlir::StringAttr expectedEndianness;
  if (current) {
    if (mlir::DataLayoutEntryInterface entry =
            current.getSpecForIdentifier(endiannessKey)) {
      auto declared = llvm::dyn_cast<mlir::StringAttr>(entry.getValue());
      if (!declared ||
          (declared.getValue() !=
               mlir::DLTIDialect::kDataLayoutEndiannessLittle &&
           declared.getValue() != mlir::DLTIDialect::kDataLayoutEndiannessBig))
        return invalid("has an unsupported explicit DLTI endianness");
      expectedEndianness = declared;
      hasEndianness = true;
    }
  }

  auto llvmLayout = module->getAttrOfType<mlir::StringAttr>("llvm.data_layout");
  if (!llvmLayout || llvmLayout.getValue().empty())
    return invalid("requires a nonempty LLVM DataLayout");
  auto parsedLayout = llvm::DataLayout::parse(llvmLayout.getValue());
  if (!parsedLayout)
    return invalid("cannot parse the LLVM DataLayout: " +
                   llvm::toString(parsedLayout.takeError()));
  mlir::StringAttr projectedEndianness = mlir::StringAttr::get(
      context, parsedLayout->isLittleEndian()
                   ? mlir::DLTIDialect::kDataLayoutEndiannessLittle
                   : mlir::DLTIDialect::kDataLayoutEndiannessBig);
  if (hasEndianness && expectedEndianness != projectedEndianness)
    return invalid("conflicts with the LLVM DataLayout endianness");
  expectedEndianness = projectedEndianness;

  if (hasEndianness)
    return llvm::Error::success();

  llvm::SmallVector<mlir::DataLayoutEntryInterface> entries;
  if (current)
    llvm::append_range(entries, current.getEntries());
  entries.push_back(
      mlir::DataLayoutEntryAttr::get(endiannessKey, expectedEndianness));
  module->setAttr(mlir::DLTIDialect::kDataLayoutAttrName,
                  mlir::DataLayoutSpecAttr::get(context, entries));
  return llvm::Error::success();
}

llvm::Error materializeIndexLayout(mlir::ModuleOp module, unsigned width) {
  if (width == 0 || width > mlir::IntegerType::kMaxWidth)
    return invalid("requires a representable nonzero fixed width");
  if (llvm::Error error = materializeDataLayoutEndiannessProjectionImpl(module))
    return error;

  mlir::MLIRContext *context = module.getContext();
  mlir::DataLayoutSpecInterface current = module.getDataLayoutSpec();
  mlir::DataLayoutEntryList indexEntries =
      current.getSpecForType<mlir::IndexType>();
  if (indexEntries.size() > 1)
    return invalid("found duplicate module index layout entries");
  if (!indexEntries.empty()) {
    auto declared =
        llvm::dyn_cast<mlir::IntegerAttr>(indexEntries.front().getValue());
    if (!declared || declared.getValue().getActiveBits() > 64 ||
        declared.getValue().getZExtValue() != width)
      return invalid("conflicts with the existing module index width");
    return llvm::Error::success();
  }

  llvm::SmallVector<mlir::DataLayoutEntryInterface> entries;
  llvm::append_range(entries, current.getEntries());
  entries.push_back(mlir::DataLayoutEntryAttr::get(
      mlir::IndexType::get(context),
      mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64), width)));
  module->setAttr(mlir::DLTIDialect::kDataLayoutAttrName,
                  mlir::DataLayoutSpecAttr::get(context, entries));
  return llvm::Error::success();
}

bool containsDynamicAddressIndex(mlir::Operation *operation) {
  bool found = false;
  operation->walk([&](mlir::LLVM::GEPOp gep) {
    for (mlir::Value index : gep.getDynamicIndices()) {
      if (getAddressIndexConstant(index))
        continue;
      found = true;
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return found;
}

std::optional<unsigned> explicitFixedIndexWidth(mlir::ModuleOp module) {
  mlir::DataLayoutSpecInterface spec = module.getDataLayoutSpec();
  if (!spec)
    return std::nullopt;
  mlir::DataLayoutEntryList entries = spec.getSpecForType<mlir::IndexType>();
  if (entries.size() != 1)
    return std::nullopt;
  auto declared = llvm::dyn_cast<mlir::IntegerAttr>(entries.front().getValue());
  if (!declared || declared.getValue().isZero() ||
      declared.getValue().getActiveBits() > 64 ||
      declared.getValue().getZExtValue() > mlir::IntegerType::kMaxWidth)
    return std::nullopt;
  return static_cast<unsigned>(declared.getValue().getZExtValue());
}

llvm::Expected<std::optional<unsigned>>
commonMemoryAddressWidth(mlir::Operation *selectedOperation) {
  std::optional<unsigned> commonWidth;
  llvm::Error error = llvm::Error::success();
  selectedOperation->walk([&](mlir::Operation *operation) {
    mlir::Value address;
    if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(operation))
      address = load.getAddr();
    else if (auto store = llvm::dyn_cast<mlir::LLVM::StoreOp>(operation))
      address = store.getAddr();
    else
      return mlir::WalkResult::advance();

    auto pointer =
        llvm::dyn_cast<mlir::LLVM::LLVMPointerType>(address.getType());
    if (!pointer) {
      error = invalid("found an LLVM memory access without a pointer address");
      return mlir::WalkResult::interrupt();
    }
    auto layout =
        ::loom::resolvePointerLayout(operation, pointer.getAddressSpace());
    if (!layout) {
      error = layout.takeError();
      return mlir::WalkResult::interrupt();
    }
    if (commonWidth && *commonWidth != layout->addressBits) {
      commonWidth.reset();
      return mlir::WalkResult::interrupt();
    }
    commonWidth = layout->addressBits;
    return mlir::WalkResult::advance();
  });
  if (error)
    return std::move(error);
  return commonWidth;
}

struct GepIndexUse final {
  mlir::LLVM::GEPOp operation;
  unsigned dynamicOrdinal;
  mlir::Value source;
};

mlir::scf::YieldOp selectionYield(mlir::Region &region) {
  if (!region.hasOneBlock())
    return {};
  return llvm::dyn_cast<mlir::scf::YieldOp>(region.front().getTerminator());
}

std::optional<mlir::Value>
findPointerCapabilityRoot(mlir::Value pointer,
                          llvm::DenseSet<mlir::Value> &visiting) {
  if (!pointer || !llvm::isa<mlir::LLVM::LLVMPointerType>(pointer.getType()) ||
      !visiting.insert(pointer).second)
    return std::nullopt;

  auto finish = [&](std::optional<mlir::Value> result) {
    visiting.erase(pointer);
    return result;
  };
  if (auto gep = pointer.getDefiningOp<mlir::LLVM::GEPOp>())
    return finish(findPointerCapabilityRoot(gep.getBase(), visiting));

  auto result = llvm::dyn_cast<mlir::OpResult>(pointer);
  if (!result)
    return finish(pointer);
  if (auto loop = llvm::dyn_cast<mlir::scf::WhileOp>(result.getOwner())) {
    std::optional<PointerInductionLoop> plan =
        analyzePointerInductionLoop(loop);
    if (!plan)
      return finish(std::nullopt);
    const PointerInductionLane *lane =
        findPointerLane(*plan, result.getResultNumber());
    return finish(lane ? findPointerCapabilityRoot(lane->base, visiting)
                       : std::nullopt);
  }
  if (!llvm::isa<mlir::scf::IfOp, mlir::scf::IndexSwitchOp>(result.getOwner()))
    return finish(pointer);

  std::optional<mlir::Value> common;
  for (mlir::Region &region : result.getOwner()->getRegions()) {
    mlir::scf::YieldOp yield = selectionYield(region);
    if (!yield || result.getResultNumber() >= yield.getNumOperands())
      return finish(std::nullopt);
    llvm::DenseSet<mlir::Value> pathVisiting = visiting;
    std::optional<mlir::Value> root = findPointerCapabilityRoot(
        yield.getOperand(result.getResultNumber()), pathVisiting);
    if (!root || (common && *common != *root))
      return finish(std::nullopt);
    common = *root;
  }
  return finish(common);
}

bool hasNormalizablePointerSelectionRoots(mlir::Operation *selection) {
  for (mlir::Value result : selection->getResults()) {
    if (!llvm::isa<mlir::LLVM::LLVMPointerType>(result.getType()))
      continue;
    if (!hasSinglePointerCapabilityRoot(result))
      return false;
  }
  return true;
}

struct PointerSelectionPath final {
  mlir::Value base;
  std::optional<mlir::OpFoldResult> offset;
  mlir::Type elementType;
  mlir::LLVM::GEPNoWrapFlags noWrapFlags = mlir::LLVM::GEPNoWrapFlags::none;
  mlir::LLVM::GEPOp sourceGep;
};

std::optional<PointerSelectionPath>
decomposePointerSelectionPath(mlir::Value pointer) {
  auto gep = pointer.getDefiningOp<mlir::LLVM::GEPOp>();
  if (!gep)
    return PointerSelectionPath{
        pointer, std::nullopt, {}, mlir::LLVM::GEPNoWrapFlags::none, {}};
  auto indices = gep.getIndices();
  if (indices.size() != 1)
    return std::nullopt;
  auto index = indices[0];
  mlir::OpFoldResult offset;
  if (mlir::Value value = llvm::dyn_cast_if_present<mlir::Value>(index))
    offset = value;
  else if (mlir::IntegerAttr constant =
               llvm::dyn_cast_if_present<mlir::IntegerAttr>(index))
    offset = constant;
  else
    return std::nullopt;
  return PointerSelectionPath{gep.getBase(), offset, gep.getElemType(),
                              gep.getNoWrapFlags(), gep};
}

mlir::Value materializeSelectedOffset(mlir::OpBuilder &builder,
                                      const PointerSelectionPath &path,
                                      mlir::IntegerType offsetType,
                                      mlir::Location location) {
  if (!path.offset)
    return mlir::arith::ConstantOp::create(
        builder, location, offsetType, builder.getIntegerAttr(offsetType, 0));
  mlir::IntegerAttr constant;
  if (llvm::isa<mlir::Attribute>(*path.offset))
    constant = llvm::dyn_cast<mlir::IntegerAttr>(
        llvm::cast<mlir::Attribute>(*path.offset));
  if (constant) {
    llvm::APInt value = constant.getValue().sextOrTrunc(offsetType.getWidth());
    return mlir::arith::ConstantOp::create(
        builder, location, offsetType,
        mlir::IntegerAttr::get(offsetType, value));
  }

  mlir::Value value = llvm::cast<mlir::Value>(*path.offset);
  auto integer = llvm::cast<mlir::IntegerType>(value.getType());
  if (integer.getWidth() < offsetType.getWidth())
    return mlir::arith::ExtSIOp::create(builder, location, offsetType, value);
  if (integer.getWidth() > offsetType.getWidth()) {
    auto trunc =
        mlir::arith::TruncIOp::create(builder, location, offsetType, value);
    trunc.setOverflowFlags(mlir::arith::IntegerOverflowFlags::nsw);
    return trunc;
  }
  return value;
}

llvm::Expected<bool> rewritePointerSelection(mlir::Operation *selection,
                                             unsigned width) {
  bool changed = false;
  mlir::IntegerType offsetType =
      mlir::IntegerType::get(selection->getContext(), width);
  for (unsigned ordinal = 0; ordinal < selection->getNumResults(); ++ordinal) {
    mlir::Value result = selection->getResult(ordinal);
    if (!llvm::isa<mlir::LLVM::LLVMPointerType>(result.getType()))
      continue;

    llvm::SmallVector<mlir::scf::YieldOp, 4> yields;
    llvm::SmallVector<PointerSelectionPath, 4> paths;
    for (mlir::Region &region : selection->getRegions()) {
      mlir::scf::YieldOp yield = selectionYield(region);
      if (!yield || ordinal >= yield.getNumOperands())
        return invalid("requires single-block pointer selection regions");
      std::optional<PointerSelectionPath> path =
          decomposePointerSelectionPath(yield.getOperand(ordinal));
      if (!path)
        return invalid("cannot express selected pointer as one capability "
                       "plus one integer offset");
      yields.push_back(yield);
      paths.push_back(*path);
    }

    if (paths.empty())
      return invalid("requires at least one pointer selection path");
    auto derivedExemplar = llvm::find_if(
        paths, [](const PointerSelectionPath &path) { return path.offset; });
    PointerSelectionPath exemplar =
        derivedExemplar == paths.end() ? paths.front() : *derivedExemplar;
    if (!exemplar.offset)
      exemplar.elementType = mlir::IntegerType::get(selection->getContext(), 8);
    for (const PointerSelectionPath &path : paths) {
      if (path.base != exemplar.base)
        return invalid("selected pointer paths do not share one capability");
      if (!path.offset)
        continue;
      if (path.elementType != exemplar.elementType ||
          path.noWrapFlags != exemplar.noWrapFlags)
        return invalid("selected pointer paths disagree on their exact "
                       "address contract");
      mlir::Type type;
      mlir::IntegerAttr constant;
      if (llvm::isa<mlir::Attribute>(*path.offset))
        constant = llvm::dyn_cast<mlir::IntegerAttr>(
            llvm::cast<mlir::Attribute>(*path.offset));
      if (constant)
        type = constant.getType();
      else if (mlir::Value value =
                   llvm::dyn_cast_if_present<mlir::Value>(*path.offset))
        type = value.getType();
      if (!llvm::isa<mlir::IntegerType>(type))
        return invalid("selected pointer offset is not integer-typed");
    }

    llvm::SmallVector<mlir::OpOperand *, 8> oldUses;
    mlir::Type pointerType = result.getType();
    for (mlir::OpOperand &use : result.getUses())
      oldUses.push_back(&use);
    for (auto [yield, path] : llvm::zip_equal(yields, paths)) {
      mlir::OpBuilder builder(yield);
      mlir::Value offset =
          materializeSelectedOffset(builder, path, offsetType, yield.getLoc());
      yield->setOperand(ordinal, offset);
    }
    result.setType(offsetType);

    mlir::OpBuilder builder(selection);
    builder.setInsertionPointAfter(selection);
    auto pointer = mlir::LLVM::GEPOp::create(
        builder, selection->getLoc(), pointerType, exemplar.elementType,
        exemplar.base, mlir::ValueRange{result}, exemplar.noWrapFlags);
    if (exemplar.sourceGep)
      pointer->setDiscardableAttrs(
          exemplar.sourceGep->getDiscardableAttrDictionary());
    for (mlir::OpOperand *use : oldUses)
      use->set(pointer.getResult());
    changed = true;
  }
  return changed;
}

llvm::Error rewritePointerSelections(mlir::Operation *operation,
                                     unsigned width) {
  llvm::SmallVector<mlir::Operation *, 4> selections;
  operation->walk([&](mlir::Operation *nested) {
    if (llvm::isa<mlir::scf::IfOp, mlir::scf::IndexSwitchOp>(nested) &&
        llvm::any_of(nested->getResultTypes(), [](mlir::Type type) {
          return llvm::isa<mlir::LLVM::LLVMPointerType>(type);
        }))
      selections.push_back(nested);
  });
  for (mlir::Operation *selection : llvm::reverse(selections)) {
    llvm::Expected<bool> rewritten = rewritePointerSelection(selection, width);
    if (!rewritten)
      return rewritten.takeError();
  }
  return llvm::Error::success();
}

std::optional<std::string> explainGepIndexNarrowingRejection(mlir::Value index,
                                                             unsigned width) {
  auto integer = llvm::dyn_cast<mlir::IntegerType>(index.getType());
  if (!integer)
    return "cannot prove a non-scalar GEP index narrowing";
  if (integer.getWidth() > width && !provesSignedFit(index, width))
    return "cannot prove a wide GEP index fits the selected signed width";
  return std::nullopt;
}

} // namespace

llvm::Error materializeDataLayoutEndiannessProjection(mlir::ModuleOp module) {
  if (!module)
    return invalid("requires a Structured Program module");
  return materializeDataLayoutEndiannessProjectionImpl(module);
}

std::optional<unsigned>
getExplicitFixedAddressIndexWidth(mlir::ModuleOp module) {
  return explicitFixedIndexWidth(module);
}

bool requiresCanonicalAddressIndexDecision(mlir::Operation *selectedOperation) {
  if (!selectedOperation)
    return false;
  auto pointerLoops = collectPointerInductionLoops(selectedOperation);
  return containsDynamicAddressIndex(selectedOperation) ||
         !pointerLoops.empty();
}

bool hasSinglePointerCapabilityRoot(mlir::Value pointer) {
  llvm::DenseSet<mlir::Value> visiting;
  return findPointerCapabilityRoot(pointer, visiting).has_value();
}

std::optional<std::string>
explainAddressStateNormalizationRejection(mlir::Operation *selectedOperation) {
  if (!selectedOperation)
    return "selected scope is absent";

  std::optional<std::string> rejection;
  auto containsMemoryCapability = [](mlir::TypeRange types) {
    return llvm::any_of(types, [](mlir::Type type) {
      return dataflow::DataflowDialect::isMemoryCapabilityType(type);
    });
  };
  selectedOperation->walk([&](mlir::Operation *operation) {
    if (auto loop = llvm::dyn_cast<mlir::scf::WhileOp>(operation)) {
      if ((containsMemoryCapability(loop.getInits().getTypes()) ||
           analysis::projectPointerLoopTermination(loop)) &&
          !analyzePointerInductionLoop(loop)) {
        rejection = "loop-carried memory capability has no canonical "
                    "capability-plus-offset normalization";
        return mlir::WalkResult::interrupt();
      }
    } else if (auto loop = llvm::dyn_cast<mlir::scf::ForOp>(operation)) {
      if (containsMemoryCapability(loop.getInitArgs().getTypes())) {
        rejection = "loop-carried memory capability has no canonical "
                    "capability-plus-offset normalization";
        return mlir::WalkResult::interrupt();
      }
    } else if (auto select = llvm::dyn_cast<mlir::scf::IfOp>(operation)) {
      if (containsMemoryCapability(select.getResultTypes()) &&
          !hasNormalizablePointerSelectionRoots(operation)) {
        rejection = "selected memory capability has no canonical "
                    "capability-plus-offset normalization";
        return mlir::WalkResult::interrupt();
      }
    } else if (auto select =
                   llvm::dyn_cast<mlir::scf::IndexSwitchOp>(operation)) {
      if (containsMemoryCapability(select.getResultTypes()) &&
          !hasNormalizablePointerSelectionRoots(operation)) {
        rejection = "selected memory capability has no canonical "
                    "capability-plus-offset normalization";
        return mlir::WalkResult::interrupt();
      }
    }
    return mlir::WalkResult::advance();
  });
  return rejection;
}

std::optional<std::string>
explainAddressIndexNarrowingRejection(mlir::Operation *selectedOperation,
                                      unsigned canonicalIndexWidth) {
  auto pointerLoops = collectPointerInductionLoops(selectedOperation);
  if (auto rejection = explainPointerIndexNarrowingRejection(
          pointerLoops, canonicalIndexWidth))
    return rejection;
  std::optional<std::string> rejection;
  selectedOperation->walk([&](mlir::LLVM::GEPOp gep) {
    for (mlir::Value index : gep.getDynamicIndices())
      if ((rejection =
               explainGepIndexNarrowingRejection(index, canonicalIndexWidth)))
        return mlir::WalkResult::interrupt();
    return mlir::WalkResult::advance();
  });
  return rejection;
}

llvm::Expected<mlir::Operation *>
materializeAddressIndexContract(mlir::ModuleOp module,
                                mlir::Operation *selectedOperation,
                                std::optional<unsigned> canonicalIndexWidth,
                                BlockReplacementObserver observeReplacement) {
  if (!selectedOperation)
    return invalid("requires a selected structured operation");
  if (auto rejection =
          explainAddressStateNormalizationRejection(selectedOperation))
    return reject(*rejection);
  std::optional<unsigned> effectiveWidth = canonicalIndexWidth;
  if (!canonicalIndexWidth) {
    if (requiresCanonicalAddressIndexDecision(selectedOperation))
      return invalid("requires an explicit canonical index width for LLVM "
                     "GEP operands");
    effectiveWidth = explicitFixedIndexWidth(module);
    if (!effectiveWidth) {
      auto derived = commonMemoryAddressWidth(selectedOperation);
      if (!derived)
        return derived.takeError();
      effectiveWidth = *derived;
      if (!effectiveWidth)
        return selectedOperation;
    }
  }
  if (*effectiveWidth == 0 || *effectiveWidth > mlir::IntegerType::kMaxWidth)
    return invalid("requires a representable nonzero fixed width");

  llvm::SmallVector<PointerInductionLoop, 4> pointerLoops =
      collectPointerInductionLoops(selectedOperation);
  if (auto rejection =
          explainPointerIndexNarrowingRejection(pointerLoops, *effectiveWidth))
    return reject(*rejection);

  llvm::SmallVector<GepIndexUse> uses;
  llvm::SmallVector<mlir::Value> sources;
  llvm::SmallPtrSet<mlir::Value, 8> seenSources;
  std::string proofFailure;
  selectedOperation->walk([&](mlir::LLVM::GEPOp gep) {
    for (auto [ordinal, index] : llvm::enumerate(gep.getDynamicIndices())) {
      if (auto rejection =
              explainGepIndexNarrowingRejection(index, *effectiveWidth)) {
        proofFailure = *rejection;
        return mlir::WalkResult::interrupt();
      }
      auto integer = llvm::cast<mlir::IntegerType>(index.getType());
      if (integer.getWidth() <= *effectiveWidth)
        continue;
      uses.push_back(GepIndexUse{gep, static_cast<unsigned>(ordinal), index});
      if (seenSources.insert(index).second)
        sources.push_back(index);
    }
    return mlir::WalkResult::advance();
  });
  if (!proofFailure.empty())
    return reject(proofFailure);
  if (llvm::Error error = materializeIndexLayout(module, *effectiveWidth))
    return error;

  mlir::OpBuilder builder(module.getContext());
  mlir::IntegerType narrowedType =
      mlir::IntegerType::get(module.getContext(), *effectiveWidth);
  llvm::DenseMap<mlir::Value, mlir::Value> narrowed;
  for (mlir::Value source : sources) {
    if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(source))
      builder.setInsertionPointToStart(argument.getOwner());
    else
      builder.setInsertionPointAfter(source.getDefiningOp());
    if (mlir::IntegerAttr constant = getAddressIndexConstant(source)) {
      llvm::APInt bits = constant.getValue().trunc(*effectiveWidth);
      auto attr = mlir::IntegerAttr::get(narrowedType, bits);
      auto narrowedConstant = mlir::arith::ConstantOp::create(
          builder, source.getLoc(), narrowedType, attr);
      narrowed.try_emplace(source, narrowedConstant.getResult());
      continue;
    }
    auto trunc = mlir::arith::TruncIOp::create(builder, source.getLoc(),
                                               narrowedType, source);
    trunc.setOverflowFlags(mlir::arith::IntegerOverflowFlags::nsw);
    narrowed.try_emplace(source, trunc.getResult());
  }

  for (GepIndexUse &use : uses) {
    llvm::SmallVector<mlir::Value> indices(use.operation.getDynamicIndices());
    indices[use.dynamicOrdinal] = narrowed.lookup(use.source);
    use.operation.getDynamicIndicesMutable().assign(indices);
  }

  while (!pointerLoops.empty()) {
    PointerInductionLoop &loop = pointerLoops.front();
    const bool replacesSelection =
        selectedOperation == loop.operation.getOperation();
    auto replacement =
        rewritePointerInductionLoop(loop, *effectiveWidth, observeReplacement);
    if (!replacement)
      return replacement.takeError();
    if (replacesSelection)
      selectedOperation = replacement->getOperation();
    pointerLoops = collectPointerInductionLoops(selectedOperation);
    if (auto rejection = explainPointerIndexNarrowingRejection(pointerLoops,
                                                               *effectiveWidth))
      return reject(*rejection);
  }
  if (llvm::Error error =
          rewritePointerSelections(selectedOperation, *effectiveWidth))
    return reject(llvm::toString(std::move(error)));
  if (!canonicalIndexWidth)
    normalizeInferredCountedPointerAddresses(selectedOperation,
                                             *effectiveWidth);

  llvm::SmallVector<mlir::Operation *, 8> rootRelativeAccesses;
  std::string addressFailure;
  auto isSelectionBoundaryRoot = [&](mlir::Value value) {
    if (!llvm::isa<mlir::LLVM::LLVMPointerType>(value.getType()))
      return false;
    if (mlir::Operation *definition = value.getDefiningOp())
      return definition != selectedOperation &&
             !selectedOperation->isAncestor(definition);
    auto argument = llvm::dyn_cast<mlir::BlockArgument>(value);
    mlir::Operation *owner =
        argument ? argument.getOwner()->getParentOp() : nullptr;
    return owner && (owner == selectedOperation ||
                     !selectedOperation->isAncestor(owner));
  };
  selectedOperation->walk([&](mlir::Operation *operation) {
    mlir::Value address;
    mlir::Type accessType;
    if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(operation)) {
      address = load.getAddr();
      accessType = load.getResult().getType();
    } else if (auto store = llvm::dyn_cast<mlir::LLVM::StoreOp>(operation)) {
      address = store.getAddr();
      accessType = store.getValue().getType();
    } else {
      return mlir::WalkResult::advance();
    }
    auto resolved = ::loom::frontend::analysis::resolveLinearMemoryAddress(
        address, accessType, *effectiveWidth, isSelectionBoundaryRoot);
    if (!resolved || resolved->terms.size() != resolved->elementTerms.size()) {
      if (canonicalIndexWidth) {
        addressFailure =
            "cannot prove an exact root-relative address projection";
        return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    }
    // An inferred address contract can retain the actual pointer on an
    // object service. A carried pointer may identify that object while
    // pointing past the service base on subsequent iterations.
    if (!canonicalIndexWidth &&
        lowering::resolveMemoryServiceBoundaryRoot(resolved->root,
                                                   isSelectionBoundaryRoot) &&
        !lowering::resolveFixedMemoryServiceBase(resolved->root,
                                                 isSelectionBoundaryRoot))
      return mlir::WalkResult::advance();
    rootRelativeAccesses.push_back(operation);
    return mlir::WalkResult::advance();
  });
  if (!addressFailure.empty())
    return reject(addressFailure);
  for (mlir::Operation *operation : rootRelativeAccesses)
    operation->setAttr(loom::rootRelativeAddressAttrName,
                       mlir::UnitAttr::get(module.getContext()));
  if (mlir::failed(mlir::verify(module)))
    return invalid("produced an invalid pointer-induction normalization");
  return selectedOperation;
}

void AddressIndexContractRejection::log(llvm::raw_ostream &stream) const {
  stream << message_;
}

std::error_code AddressIndexContractRejection::convertToErrorCode() const {
  return std::make_error_code(std::errc::not_supported);
}

} // namespace loom::frontend::detail
