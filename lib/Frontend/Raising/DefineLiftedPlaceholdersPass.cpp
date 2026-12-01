// Define the placeholders CFG-to-SCF structuring creates for a value on a path
// that never reads it.
//
// Structuring threads every value through the structured carries it creates,
// so a created path that has no source definition carries a placeholder. Loop
// exit normalization and loop uplift recognize that placeholder by its
// exceptional spelling. Once they have run, each remaining placeholder whose
// type arith.constant represents -- a signless integer, index, or floating
// scalar, or a fixed vector of those -- becomes a zero constant. No source
// execution reads it, so no source observation changes, and every later
// consumer of the Structured program -- the published graph, native source
// execution, and replay capture -- sees one defined value instead of
// resolving an exceptional one per use. The lift is the sole producer of the
// marker and removes any marker its input spells, and only a marked
// llvm.mlir.undef or ub.poison is replaced. Source undef and poison keep their
// meaning, and a placeholder of any other type keeps its exceptional spelling.

#include "Frontend/Raising/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/SmallVector.h"

namespace {

bool hasZeroConstant(::mlir::Type type) {
  if (auto vector = ::mlir::dyn_cast<::mlir::VectorType>(type))
    type = vector.isScalable() ? ::mlir::Type() : vector.getElementType();
  if (auto integer = ::mlir::dyn_cast_if_present<::mlir::IntegerType>(type))
    return integer.isSignless();
  return ::mlir::isa_and_present<::mlir::IndexType, ::mlir::FloatType>(type);
}

bool isExceptionalPlaceholder(::mlir::Operation *operation) {
  return ::mlir::isa<::mlir::LLVM::UndefOp, ::mlir::ub::PoisonOp>(operation);
}

struct DefineLiftedPlaceholdersPass
    : public ::mlir::PassWrapper<DefineLiftedPlaceholdersPass,
                                 ::mlir::OperationPass<::mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DefineLiftedPlaceholdersPass)

  ::llvm::StringRef getArgument() const final {
    return "loom-define-lifted-placeholders";
  }
  ::llvm::StringRef getDescription() const final {
    return "Define CFG-to-SCF placeholders that no source path reads";
  }

  void getDependentDialects(::mlir::DialectRegistry &registry) const final {
    registry.insert<::mlir::arith::ArithDialect>();
  }

  void runOnOperation() final {
    const ::llvm::StringRef marker = loom::raising::liftedPlaceholderAttrName();
    ::llvm::SmallVector<::mlir::Operation *> placeholders;
    getOperation()->walk([&](::mlir::Operation *operation) {
      if (operation->hasAttr(marker))
        placeholders.push_back(operation);
    });
    for (::mlir::Operation *placeholder : placeholders) {
      placeholder->removeAttr(marker);
      if (!isExceptionalPlaceholder(placeholder))
        continue;
      ::mlir::Type type = placeholder->getResult(0).getType();
      if (!hasZeroConstant(type))
        continue;
      ::mlir::OpBuilder builder(placeholder);
      auto zero = ::mlir::arith::ConstantOp::create(
          builder, placeholder->getLoc(),
          ::mlir::cast<::mlir::TypedAttr>(builder.getZeroAttr(type)));
      placeholder->getResult(0).replaceAllUsesWith(zero.getResult());
      placeholder->erase();
    }
  }
};

} // namespace

namespace loom {
namespace raising {

::llvm::StringRef liftedPlaceholderAttrName() {
  return "loom.lifted_placeholder";
}

std::unique_ptr<::mlir::Pass> createDefineLiftedPlaceholdersPass() {
  return std::make_unique<DefineLiftedPlaceholdersPass>();
}

void registerDefineLiftedPlaceholdersPass() {
  static bool once = []() {
    ::mlir::PassRegistration<DefineLiftedPlaceholdersPass>();
    return true;
  }();
  (void)once;
}

} // namespace raising
} // namespace loom
