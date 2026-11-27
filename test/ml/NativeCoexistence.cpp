#include "CpSatExactProtocol.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "ortools/sat/cp_model.h"

#include <array>

extern "C" bool loom_policy_native_joint() {
  using namespace loom::pnr::detail;
  using namespace operations_research;
  using namespace operations_research::sat;

  CpModelBuilder model;
  IntVar x = model.NewIntVar(Domain(0, 2));
  model.AddGreaterOrEqual(x, 1);
  const std::array<std::int64_t, 3> values{0, 1, 2};
  const std::array<CpSatCanonicalVariable, 1> variables{{{x.index(), values}}};
  auto solution = solveCanonicalCpSat(model.Build(), variables, std::nullopt,
                                      /*maxSolverCalls=*/3, /*randomSeed=*/7);
  if (!solution) {
    llvm::consumeError(solution.takeError());
    return false;
  }
  if (solution->kind != CpSatCanonicalResultKind::Assignment ||
      llvm::ArrayRef(solution->assignment) != llvm::ArrayRef<std::int64_t>({1}))
    return false;

  mlir::MLIRContext context;
  context.loadDialect<mlir::arith::ArithDialect, mlir::func::FuncDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    module {
      func.func @sum() -> i32 {
        %a = arith.constant 2 : i32
        %b = arith.constant 3 : i32
        %sum = arith.addi %a, %b : i32
        return %sum : i32
      }
    }
  )mlir",
                                                        &context);
  if (!module)
    return false;
  mlir::PassManager passes(&context);
  passes.addPass(mlir::createCanonicalizerPass());
  if (mlir::failed(passes.run(*module)))
    return false;
  bool folded = false;
  module->walk(
      [&](mlir::arith::ConstantIntOp op) { folded |= op.value() == 5; });
  return folded;
}
