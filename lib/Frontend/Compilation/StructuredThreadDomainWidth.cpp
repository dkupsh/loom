#include "StructuredAddressIndexNarrowing.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include <algorithm>
#include <optional>

namespace loom::frontend::detail {
namespace {

mlir::IntegerAttr integerConstant(mlir::Value value) {
  auto constant = value.getDefiningOp<mlir::arith::ConstantOp>();
  return constant ? llvm::dyn_cast<mlir::IntegerAttr>(constant.getValue())
                  : mlir::IntegerAttr{};
}

struct ThreadDomainSignedRange final {
  __int128 minimum = 0;
  __int128 maximum = 0;
};

std::optional<unsigned> semanticIntegerWidth(mlir::Type type,
                                             unsigned indexWidth) {
  if (llvm::isa<mlir::IndexType>(type))
    return indexWidth;
  if (auto integer = llvm::dyn_cast<mlir::IntegerType>(type))
    return integer.getWidth();
  return std::nullopt;
}

std::optional<ThreadDomainSignedRange>
fullThreadDomainSignedRange(unsigned width) {
  if (width == 0 || width > 64)
    return std::nullopt;
  const __int128 limit = static_cast<__int128>(1) << (width - 1);
  return ThreadDomainSignedRange{-limit, limit - 1};
}

std::optional<ThreadDomainSignedRange>
inferThreadDomainSignedRange(mlir::Value value, unsigned indexWidth);

std::optional<ThreadDomainSignedRange>
inferThreadDomainUnsignedExtensionRange(mlir::Value value, unsigned indexWidth,
                                        unsigned resultWidth) {
  auto sourceWidth = semanticIntegerWidth(value.getType(), indexWidth);
  if (!sourceWidth || *sourceWidth == 0 || *sourceWidth > 64 ||
      resultWidth == 0 || resultWidth > 64)
    return std::nullopt;
  __int128 minimum = 0;
  __int128 maximum = (static_cast<__int128>(1) << *sourceWidth) - 1;
  if (mlir::IntegerAttr constant = integerConstant(value)) {
    minimum = constant.getValue().getZExtValue();
    maximum = minimum;
  }
  auto destination = fullThreadDomainSignedRange(resultWidth);
  if (!destination || maximum > destination->maximum)
    return destination;
  return ThreadDomainSignedRange{minimum, maximum};
}

std::optional<ThreadDomainSignedRange>
projectThreadDomainSignedCast(ThreadDomainSignedRange source,
                              unsigned resultWidth) {
  auto destination = fullThreadDomainSignedRange(resultWidth);
  if (!destination)
    return std::nullopt;
  if (source.minimum < destination->minimum ||
      source.maximum > destination->maximum)
    return destination;
  return source;
}

std::optional<ThreadDomainSignedRange>
inferThreadDomainSignedRange(mlir::Value value, unsigned indexWidth) {
  auto resultWidth = semanticIntegerWidth(value.getType(), indexWidth);
  if (!resultWidth)
    return std::nullopt;
  if (mlir::IntegerAttr constant = integerConstant(value)) {
    if (constant.getValue().getBitWidth() > 64)
      return std::nullopt;
    const __int128 exact = constant.getValue().getSExtValue();
    return ThreadDomainSignedRange{exact, exact};
  }
  if (auto cast = value.getDefiningOp<mlir::arith::IndexCastOp>()) {
    auto source = inferThreadDomainSignedRange(cast.getIn(), indexWidth);
    return source ? projectThreadDomainSignedCast(*source, *resultWidth)
                  : std::nullopt;
  }
  if (auto cast = value.getDefiningOp<mlir::arith::IndexCastUIOp>())
    return inferThreadDomainUnsignedExtensionRange(cast.getIn(), indexWidth,
                                                   *resultWidth);
  if (auto extension = value.getDefiningOp<mlir::arith::ExtSIOp>()) {
    auto source = inferThreadDomainSignedRange(extension.getIn(), indexWidth);
    return source ? projectThreadDomainSignedCast(*source, *resultWidth)
                  : std::nullopt;
  }
  if (auto extension = value.getDefiningOp<mlir::arith::ExtUIOp>())
    return inferThreadDomainUnsignedExtensionRange(extension.getIn(),
                                                   indexWidth, *resultWidth);
  if (auto maximum = value.getDefiningOp<mlir::arith::MaxSIOp>()) {
    auto lhs = inferThreadDomainSignedRange(maximum.getLhs(), indexWidth);
    auto rhs = inferThreadDomainSignedRange(maximum.getRhs(), indexWidth);
    if (!lhs || !rhs)
      return std::nullopt;
    return ThreadDomainSignedRange{std::max(lhs->minimum, rhs->minimum),
                                   std::max(lhs->maximum, rhs->maximum)};
  }
  if (auto minimum = value.getDefiningOp<mlir::arith::MinSIOp>()) {
    auto lhs = inferThreadDomainSignedRange(minimum.getLhs(), indexWidth);
    auto rhs = inferThreadDomainSignedRange(minimum.getRhs(), indexWidth);
    if (!lhs || !rhs)
      return std::nullopt;
    return ThreadDomainSignedRange{std::min(lhs->minimum, rhs->minimum),
                                   std::min(lhs->maximum, rhs->maximum)};
  }
  if (auto select = value.getDefiningOp<mlir::arith::SelectOp>()) {
    auto trueRange =
        inferThreadDomainSignedRange(select.getTrueValue(), indexWidth);
    auto falseRange =
        inferThreadDomainSignedRange(select.getFalseValue(), indexWidth);
    if (!trueRange || !falseRange)
      return std::nullopt;
    return ThreadDomainSignedRange{
        std::min(trueRange->minimum, falseRange->minimum),
        std::max(trueRange->maximum, falseRange->maximum)};
  }
  return fullThreadDomainSignedRange(*resultWidth);
}

std::optional<ThreadDomainSignedRange>
inferThreadDomainSignedRange(mlir::OpFoldResult value, unsigned indexWidth) {
  if (auto dynamic = llvm::dyn_cast<mlir::Value>(value))
    return inferThreadDomainSignedRange(dynamic, indexWidth);
  auto integer =
      llvm::dyn_cast<mlir::IntegerAttr>(llvm::cast<mlir::Attribute>(value));
  if (!integer || integer.getValue().getBitWidth() > 64)
    return std::nullopt;
  const __int128 exact = integer.getValue().getSExtValue();
  return ThreadDomainSignedRange{exact, exact};
}

} // namespace

bool provesThreadDomainExtentFits(mlir::OpFoldResult lower,
                                  mlir::OpFoldResult upper,
                                  mlir::OpFoldResult step,
                                  unsigned targetWidth) {
  auto lowerRange = inferThreadDomainSignedRange(lower, targetWidth);
  auto upperRange = inferThreadDomainSignedRange(upper, targetWidth);
  auto stepRange = inferThreadDomainSignedRange(step, targetWidth);
  auto targetRange = fullThreadDomainSignedRange(targetWidth);
  if (!lowerRange || !upperRange || !stepRange || !targetRange ||
      stepRange->minimum <= 0 || lowerRange->minimum < targetRange->minimum ||
      lowerRange->maximum > targetRange->maximum ||
      upperRange->minimum < targetRange->minimum ||
      upperRange->maximum > targetRange->maximum ||
      stepRange->maximum > targetRange->maximum)
    return false;
  const __int128 maximumDistance = upperRange->maximum - lowerRange->minimum;
  const __int128 maximumExtent =
      maximumDistance <= 0
          ? 0
          : (maximumDistance + stepRange->minimum - 1) / stepRange->minimum;
  return maximumExtent <= targetRange->maximum;
}

} // namespace loom::frontend::detail
