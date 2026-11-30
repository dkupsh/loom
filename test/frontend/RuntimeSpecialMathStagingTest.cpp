#include "Frontend/Compilation/OwnershipCandidateGenerator.h"
#include "Frontend/Compilation/PreMappingCompilation.h"
#include "Frontend/Compilation/StructuredSchedule.h"
#include "OwnershipTestFabric.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <string>
#include <utility>

namespace {

[[noreturn]] void fail(const char *test, const std::string &message) {
  llvm::errs() << test << ": " << message << '\n';
  std::exit(EXIT_FAILURE);
}

template <typename T> T take(const char *test, llvm::Expected<T> value) {
  if (!value)
    fail(test, llvm::toString(value.takeError()));
  return std::move(*value);
}

loom::frontend::StructuredEntityRef
findCallable(const char *test,
             const loom::frontend::StructuredProgramCandidate &candidate,
             llvm::StringRef name) {
  auto view = take(test, candidate.view());
  for (const loom::frontend::StructuredEntity &entity :
       view.entities(loom::frontend::StructuredEntityKind::Operation)) {
    auto function =
        llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(entity.operation);
    if (function && function.getSymName() == name)
      return entity.reference;
  }
  fail(test, "raised Structured Program omitted the requested callable");
}

void runtimeSpecialMathStaging(const char *path) {
  const char *test = __func__;
  llvm::LLVMContext context;
  const auto &fabric = builtinOwnershipTestFabric();
  auto stage = [&](const loom::frontend::StructuredProgramCandidate &program,
                   llvm::StringRef callable) {
    loom::frontend::SpatialOwnershipDecisionPoint decision{
        loom::frontend::PointerAddressedAddressProjection{}};
    return loom::frontend::materializeStructuredSpatialOwnershipDecision(
        loom::InvocationRuntime::AttributeOnly, program,
        {findCallable(test, program, callable)}, decision, fabric, "main");
  };
  enum class Fixture { Disjoint, Overlapping, Oversized };
  auto materialize = [&](Fixture fixture) {
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseIRFile(path, diagnostic, context);
    if (!module)
      fail(test, "cannot read the runtime special-math fixture");
    for (llvm::Instruction &instruction :
         module->getFunction("main")->getEntryBlock()) {
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(&instruction);
          fixture == Fixture::Overlapping && call &&
          call->getCalledFunction() == module->getFunction("transform"))
        call->setArgOperand(0, call->getArgOperand(1));
      if (fixture == Fixture::Oversized && instruction.getName() == "size")
        instruction.setOperand(
            1, llvm::ConstantInt::get(instruction.getType(), 8191));
    }
    auto raised = take(test, loom::frontend::raiseLlvmModuleToStructured(
                                 std::move(module), fabric));
    return stage(raised.structuredProgram, "transform");
  };
  auto staged = take(test, materialize(Fixture::Disjoint));
  auto view = take(test, staged.structuredProgram.view());
  bool foundStaging = false;
  for (const auto &entity :
       view.entities(loom::frontend::StructuredEntityKind::Operation)) {
    auto loop = llvm::dyn_cast_or_null<mlir::scf::ForOp>(entity.operation);
    if (!loop)
      continue;
    auto owner = loop->getParentOfType<mlir::LLVM::LLVMFuncOp>();
    if (!owner || owner.getSymName() != "transform")
      continue;
    foundStaging = true;
    auto schedules =
        take(test, loom::frontend::enumerateStructuredScheduleDecisions(
                       staged.structuredProgram, fabric, 1, entity.reference));
    if (schedules.inspectedLoopScopes != 0)
      fail(test, "schedule discovery inspected the retained HostCore pre-pass");
  }
  if (!foundStaging)
    fail(test, "materialization did not retain a HostCore pre-pass");
  auto requireStagingRefusal = [&](auto candidate, llvm::StringRef reason) {
    if (candidate)
      fail(test, "accepted unsafe runtime special-math staging");
    auto unhandled = llvm::handleErrors(
        candidate.takeError(),
        [&](const loom::frontend::SpatialOwnershipCandidateRejection &error) {
          using Kind = loom::frontend::SpatialOwnershipCandidateRejectionKind;
          if (error.kind() != Kind::ExactFabricInadmissible ||
              !llvm::StringRef(error.message()).contains(reason))
            fail(test, error.message());
        });
    if (unhandled)
      fail(test, llvm::toString(std::move(unhandled)));
  };
  requireStagingRefusal(materialize(Fixture::Overlapping),
                        "may overlap graph writes");
  requireStagingRefusal(materialize(Fixture::Oversized),
                        "exceeds the HostCore module capacity");

  auto guarded = mlir::parseSourceString<mlir::ModuleOp>(
      R"mlir(
module attributes {
    llvm.data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128",
    llvm.target_triple = "riscv64-unknown-elf"} {
  llvm.func internal @bounded(%out: !llvm.ptr, %n: i32, %d: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %mask = arith.constant 63 : i32
    %nonzero = arith.cmpi ne, %d, %zero : i32
    scf.if %nonzero {
      %quotient = arith.divsi %n, %d : i32
      %upper = arith.andi %quotient, %mask : i32
      scf.for %i = %zero to %upper step %one : i32 {
        %value = arith.sitofp %i : i32 to f32
        %log = math.log %value : f32
        %dest = llvm.getelementptr inbounds %out[%i]
            : (!llvm.ptr, i32) -> !llvm.ptr, f32
        llvm.store %log, %dest : f32, !llvm.ptr
      }
    }
    llvm.return
  }
  llvm.func @main(%n: i32, %d: i32) -> i32 {
    %size = llvm.mlir.constant(64 : i32) : i32
    %out = llvm.alloca %size x f32 : (i32) -> !llvm.ptr
    llvm.call @bounded(%out, %n, %d) : (!llvm.ptr, i32, i32) -> ()
    %ok = llvm.mlir.constant(0 : i32) : i32
    llvm.return %ok : i32
  }
}
)mlir",
      staged.structuredProgram.module().getContext());
  if (!guarded)
    fail(test, "cannot parse the guarded extent fixture");
  auto stageGuarded = [&] {
    return stage(
        take(test, loom::frontend::finalizeStructuredProgram(*guarded)),
        "bounded");
  };
  requireStagingRefusal(
      stageGuarded(), "extent cannot be evaluated safely at the host boundary");

  // The same guard and bound can be staged when the operation can be
  // speculated.
  guarded->walk([](mlir::arith::DivSIOp divide) {
    mlir::OpBuilder builder(divide);
    auto add = mlir::arith::AddIOp::create(builder, divide.getLoc(),
                                           divide.getLhs(), divide.getRhs());
    divide.replaceAllUsesWith(add.getResult());
    divide.erase();
  });
  (void)take(test, stageGuarded());
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    fail("runtimeSpecialMathStaging",
         "expected a runtime special-math fixture");
  runtimeSpecialMathStaging(argv[1]);
  return EXIT_SUCCESS;
}
