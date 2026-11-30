#include "StructuredAddressIndexNarrowing.h"
#include "StructuredOwnershipAnalysis.h"

#include "Dataflow/IR/DataflowOps.h"
#include "Frontend/IR/LoomDialect.h"
#include "Frontend/Lowering/CanonicalDataflowLowering.h"
#include "Frontend/Lowering/GraphMemoryAddressing.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <string>

namespace {

[[noreturn]] void fail(const llvm::Twine &message) {
  llvm::errs() << "structuredAddressIndexNarrowing: " << message << '\n';
  std::exit(EXIT_FAILURE);
}

void normalizesAsymmetricPointerInduction() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::DLTIDialect,
                  mlir::LLVM::LLVMDialect, mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {
  llvm.data_layout = "e-m:e-p:64:64-i64:64-n32:64-S128"
} {
  llvm.func @kernel(%base: !llvm.ptr) -> !llvm.ptr {
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c4_i64 = arith.constant 4 : i64
    %result:4 = scf.while (%remaining = %c4_i32, %cursor = %base)
        : (i32, !llvm.ptr) -> (i32, !llvm.ptr, i32, !llvm.ptr) {
      %value = llvm.load %cursor : !llvm.ptr -> i32
      %next_cursor = llvm.getelementptr inbounds %cursor[%c4_i64]
          : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %next_remaining = arith.addi %remaining, %c-1_i32 : i32
      %more = arith.cmpi ne, %next_remaining, %c0_i32 : i32
      scf.condition(%more) %next_remaining, %next_cursor, %value, %cursor
          : i32, !llvm.ptr, i32, !llvm.ptr
    } do {
    ^bb0(%remaining: i32, %cursor: !llvm.ptr, %last: i32, %previous: !llvm.ptr):
      scf.yield %remaining, %cursor : i32, !llvm.ptr
    }
    llvm.return %result#3 : !llvm.ptr
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the asymmetric pointer-induction fixture");
  auto function = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("kernel");
  if (!function)
    fail("fixture omitted kernel");

  auto normalized = loom::frontend::detail::materializeAddressIndexContract(
      *module, function.getOperation(), 64,
      [](mlir::Block *, mlir::Block *) { return llvm::Error::success(); });
  if (!normalized)
    fail(llvm::toString(normalized.takeError()));

  mlir::scf::WhileOp loop;
  function.walk([&](mlir::scf::WhileOp candidate) { loop = candidate; });
  if (!loop || loop.getInits().size() != 2 || loop.getNumResults() != 4)
    fail("pointer induction did not preserve the asymmetric loop contract");
  auto initOffset =
      llvm::dyn_cast<mlir::IntegerType>(loop.getInits()[1].getType());
  auto resultOffset =
      llvm::dyn_cast<mlir::IntegerType>(loop.getResult(1).getType());
  if (!initOffset || initOffset.getWidth() != 64 || !resultOffset ||
      resultOffset.getWidth() != 64)
    fail("pointer induction did not materialize the selected offset width");
  if (loop.getResult(3).getType() != initOffset ||
      loop.getConditionOp().getArgs()[3] !=
          loop.getBeforeBody()->getArgument(1))
    fail("the exit lane did not preserve the pre-update offset");
  auto returned = llvm::cast<mlir::LLVM::ReturnOp>(
      function.getBody().front().getTerminator());
  auto pointer = returned.getArg().getDefiningOp<mlir::LLVM::GEPOp>();
  if (!pointer || pointer.getBase() != function.getArgument(0) ||
      !llvm::hasSingleElement(pointer.getDynamicIndices()) ||
      *pointer.getDynamicIndices().begin() != loop.getResult(3))
    fail("the exit pointer was not rebuilt from its original base");
}

void normalizesInvariantDynamicByteStride() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::DLTIDialect,
                  mlir::LLVM::LLVMDialect, mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {
  llvm.data_layout = "e-m:e-p:64:64-i64:64-n32:64-S128"
} {
  llvm.func @complex_stride(%input: !llvm.ptr, %output: !llvm.ptr,
                            %rows: i16) {
    %c0_i16 = arith.constant 0 : i16
    %c-1_i16 = arith.constant -1 : i16
    %c3_i64 = arith.constant 3 : i64
    %c4_i64 = arith.constant 4 : i64
    %c8_i64 = arith.constant 8 : i64
    %row_count = arith.extui %rows : i16 to i64
    %output_stride = arith.shli %row_count, %c3_i64
        overflow<nsw, nuw> : i64
    %result:3 = scf.while (%input_cursor = %input, %remaining = %rows,
                           %output_cursor = %output)
        : (!llvm.ptr, i16, !llvm.ptr) -> (!llvm.ptr, i16, !llvm.ptr) {
      %imaginary_input = llvm.getelementptr inbounds %input_cursor[%c4_i64]
          : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %real = llvm.load %input_cursor : !llvm.ptr -> f32
      %imaginary = llvm.load %imaginary_input : !llvm.ptr -> f32
      llvm.store %real, %output_cursor : f32, !llvm.ptr
      %imaginary_output = llvm.getelementptr inbounds %output_cursor[%c4_i64]
          : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %imaginary, %imaginary_output : f32, !llvm.ptr
      %next_input = llvm.getelementptr inbounds %input_cursor[%c8_i64]
          : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %next_output = llvm.getelementptr inbounds %output_cursor[%output_stride]
          : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %next_remaining = arith.addi %remaining, %c-1_i16 : i16
      %more = arith.cmpi ne, %next_remaining, %c0_i16 : i16
      scf.condition(%more) %next_input, %next_remaining, %next_output
          : !llvm.ptr, i16, !llvm.ptr
    } do {
    ^bb0(%input_cursor: !llvm.ptr, %remaining: i16,
         %output_cursor: !llvm.ptr):
      scf.yield %input_cursor, %remaining, %output_cursor
          : !llvm.ptr, i16, !llvm.ptr
    }
    llvm.return
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the dynamic byte-stride fixture");
  auto function =
      module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("complex_stride");
  if (!function)
    fail("dynamic byte-stride fixture omitted complex_stride");

  auto normalized = loom::frontend::detail::materializeAddressIndexContract(
      *module, function.getOperation(), 64,
      [](mlir::Block *, mlir::Block *) { return llvm::Error::success(); });
  if (!normalized)
    fail(llvm::toString(normalized.takeError()));

  mlir::scf::WhileOp loop;
  function.walk([&](mlir::scf::WhileOp candidate) { loop = candidate; });
  if (!loop)
    fail("dynamic byte-stride normalization removed the counted loop");
  for (mlir::Value init : loop.getInits())
    if (llvm::isa<mlir::LLVM::LLVMPointerType>(init.getType()))
      fail("dynamic byte stride retained raw pointer induction");
  bool sawExactElementProjection = false;
  function.walk([&](mlir::arith::ShRSIOp shift) {
    auto amount = shift.getRhs().getDefiningOp<mlir::arith::ConstantOp>();
    auto integer = amount ? llvm::dyn_cast<mlir::IntegerAttr>(amount.getValue())
                          : mlir::IntegerAttr{};
    sawExactElementProjection |=
        shift.getIsExact() && integer && integer.getValue() == 2;
  });
  if (!sawExactElementProjection)
    fail("dynamic byte stride lost its exact element projection");
}

void preservesNarrowSourceRangeThroughStrideWidening() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::DLTIDialect,
                  mlir::LLVM::LLVMDialect, mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {
  llvm.data_layout = "e-m:e-p:64:64-i64:64-n32:64-S128"
} {
  llvm.func @widened_complex_stride(%input: !llvm.ptr, %rows: i16) {
    %c0_i32 = arith.constant 0 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c1_i32 = arith.constant 1 : i32
    %rows_i32 = arith.extui %rows : i16 to i32
    %stride_i32 = arith.shli %rows_i32, %c1_i32
        overflow<nsw, nuw> : i32
    %stride_i64 = arith.extui %stride_i32 nneg : i32 to i64
    %result:2 = scf.while (%cursor = %input, %remaining = %rows_i32)
        : (!llvm.ptr, i32) -> (!llvm.ptr, i32) {
      %value = llvm.load %cursor : !llvm.ptr -> f32
      %next_cursor = llvm.getelementptr inbounds %cursor[%stride_i64]
          : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i8>
      %next_remaining = arith.addi %remaining, %c-1_i32 : i32
      %more = arith.cmpi ne, %next_remaining, %c0_i32 : i32
      scf.condition(%more) %next_cursor, %next_remaining : !llvm.ptr, i32
    } do {
    ^bb0(%cursor: !llvm.ptr, %remaining: i32):
      scf.yield %cursor, %remaining : !llvm.ptr, i32
    }
    llvm.return
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the widened stride-range fixture");
  auto function =
      module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("widened_complex_stride");
  if (!function)
    fail("widened stride-range fixture omitted its function");

  auto normalized = loom::frontend::detail::materializeAddressIndexContract(
      *module, function.getOperation(), 64,
      [](mlir::Block *, mlir::Block *) { return llvm::Error::success(); });
  if (!normalized)
    fail(llvm::toString(normalized.takeError()));

  mlir::scf::WhileOp loop;
  function.walk([&](mlir::scf::WhileOp candidate) { loop = candidate; });
  if (!loop)
    fail("widened stride-range normalization removed the counted loop");
  for (mlir::Value init : loop.getInits())
    if (llvm::isa<mlir::LLVM::LLVMPointerType>(init.getType()))
      fail("widened stride-range retained raw pointer induction");
}

void normalizesWideCarrierWithNarrowTripCount() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::DLTIDialect,
                  mlir::LLVM::LLVMDialect, mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {
  llvm.data_layout = "e-m:e-p:64:64-i64:64-n32:64-S128"
} {
  llvm.func @matrix_chunks(%base: !llvm.ptr, %rows: i16, %columns: i16) {
    %c0_i64 = arith.constant 0 : i64
    %c-1_i64 = arith.constant -1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c32_i64 = arith.constant 32 : i64
    %rows_i64 = arith.extui %rows : i16 to i64
    %columns_i64 = arith.extui %columns : i16 to i64
    %elements = arith.muli %rows_i64, %columns_i64
        overflow<nsw, nuw> : i64
    %chunks = arith.shrui %elements, %c2_i64 : i64
    %empty = arith.cmpi eq, %chunks, %c0_i64 : i64
    scf.if %empty {
    } else {
      %result:2 = scf.while (%cursor = %base, %remaining = %chunks)
          : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
        %value = llvm.load %cursor : !llvm.ptr -> f64
        %next_cursor = llvm.getelementptr inbounds %cursor[%c32_i64]
            : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %next_remaining = arith.addi %remaining, %c-1_i64
            overflow<nsw> : i64
        %more = arith.cmpi ne, %next_remaining, %c0_i64 : i64
        scf.condition(%more) %next_cursor, %next_remaining : !llvm.ptr, i64
      } do {
      ^bb0(%cursor: !llvm.ptr, %remaining: i64):
        scf.yield %cursor, %remaining : !llvm.ptr, i64
      }
    }
    llvm.return
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the narrow trip-count fixture");
  auto function = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("matrix_chunks");
  if (!function)
    fail("narrow trip-count fixture omitted its function");

  auto normalized = loom::frontend::detail::materializeAddressIndexContract(
      *module, function.getOperation(), 64,
      [](mlir::Block *, mlir::Block *) { return llvm::Error::success(); });
  if (!normalized)
    fail(llvm::toString(normalized.takeError()));

  function.walk([&](mlir::scf::WhileOp loop) {
    for (mlir::Value init : loop.getInits())
      if (llvm::isa<mlir::LLVM::LLVMPointerType>(init.getType()))
        fail("narrow trip-count proof retained raw pointer induction");
  });
}

void normalizesConditionallyExecutedPointerInduction() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::DLTIDialect,
                  mlir::LLVM::LLVMDialect, mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {
  llvm.data_layout = "e-m:e-p:64:64-i64:64-n32:64-S128"
} {
  llvm.func @conditional_induction(%base: !llvm.ptr, %count: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c4_i64 = arith.constant 4 : i64
    %skip = arith.cmpi eq, %count, %c0_i32 : i32
    %selected = scf.if %skip -> (!llvm.ptr) {
      scf.yield %base : !llvm.ptr
    } else {
      %result:2 = scf.while (%cursor = %base, %remaining = %count)
          : (!llvm.ptr, i32) -> (!llvm.ptr, i32) {
        %value = llvm.load %cursor : !llvm.ptr -> i32
        %next_cursor = llvm.getelementptr inbounds %cursor[%c4_i64]
            : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %next_remaining = arith.addi %remaining, %c-1_i32 : i32
        %more = arith.cmpi ne, %next_remaining, %c0_i32 : i32
        scf.condition(%more) %next_cursor, %next_remaining
            : !llvm.ptr, i32
      } do {
      ^bb0(%cursor: !llvm.ptr, %remaining: i32):
        scf.yield %cursor, %remaining : !llvm.ptr, i32
      }
      scf.yield %result#0 : !llvm.ptr
    }
    %tail = llvm.load %selected : !llvm.ptr -> i32
    %same = scf.if %skip -> (!llvm.ptr) {
      scf.yield %base : !llvm.ptr
    } else {
      scf.yield %base : !llvm.ptr
    }
    %same_value = llvm.load %same : !llvm.ptr -> i32
    llvm.return
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the conditional pointer-induction fixture");
  auto function =
      module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("conditional_induction");
  if (!function)
    fail("conditional pointer-induction fixture omitted its function");

  auto normalized = loom::frontend::detail::materializeAddressIndexContract(
      *module, function.getOperation(), 64,
      [](mlir::Block *, mlir::Block *) { return llvm::Error::success(); });
  if (!normalized)
    fail(llvm::toString(normalized.takeError()));

  function.walk([&](mlir::scf::WhileOp loop) {
    for (mlir::Value init : loop.getInits())
      if (llvm::isa<mlir::LLVM::LLVMPointerType>(init.getType()))
        fail("conditional normalization retained raw pointer induction");
  });
  function.walk([&](mlir::scf::IfOp select) {
    for (mlir::Type type : select.getResultTypes())
      if (llvm::isa<mlir::LLVM::LLVMPointerType>(type))
        fail("conditional normalization retained a selected capability");
  });
}

void normalizesUnsignedBoundedWhileIndexWithoutOverflowFlags() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::DLTIDialect,
                  mlir::LLVM::LLVMDialect, mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {
  llvm.data_layout = "e-m:e-p:64:64-i64:64-n32:64-S128"
} {
  llvm.func @bounded_index(%base: !llvm.ptr) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c64_i64 = arith.constant 64 : i64
    %result = scf.while (%index = %c0_i64) : (i64) -> i64 {
      %pointer = llvm.getelementptr inbounds %base[%index]
          : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %value = llvm.load %pointer : !llvm.ptr -> i8
      %next = arith.addi %index, %c1_i64 : i64
      %more = arith.cmpi ult, %next, %c64_i64 : i64
      scf.condition(%more) %next : i64
    } do {
    ^bb0(%index: i64):
      scf.yield %index : i64
    }
    llvm.return
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the unsigned bounded-while fixture");
  auto function = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("bounded_index");
  if (!function)
    fail("unsigned bounded-while fixture omitted bounded_index");

  auto normalized = loom::frontend::detail::materializeAddressIndexContract(
      *module, function.getOperation(), 32,
      [](mlir::Block *, mlir::Block *) { return llvm::Error::success(); });
  if (!normalized)
    fail(llvm::toString(normalized.takeError()));

  bool sawNarrowIndex = false;
  function.walk([&](mlir::LLVM::GEPOp gep) {
    auto indices = gep.getDynamicIndices();
    if (indices.size() != 1)
      return;
    auto integer = llvm::dyn_cast<mlir::IntegerType>(indices.front().getType());
    sawNarrowIndex |= integer && integer.getWidth() == 32;
  });
  if (!sawNarrowIndex)
    fail("bounded unsigned while index was not narrowed");
}

void preservesReversedComparisonEndpoints() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::DLTIDialect,
                  mlir::LLVM::LLVMDialect, mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  for (bool isUnsigned : {false, true}) {
    for (bool reversed : {false, true}) {
      for (bool inclusive : {false, true}) {
        std::string predicate = isUnsigned ? "u" : "s";
        predicate += reversed ? "g" : "l";
        predicate += inclusive ? "e" : "t";
        std::string source = R"mlir(
module attributes {llvm.data_layout = "e-p:64:64"} {
  llvm.func @endpoint(%base: !llvm.ptr) {
    %start = arith.constant 2147483647 : i64
    %bound = arith.constant 2147483648 : i64
    %one = arith.constant 1 : i64
    %result = scf.while (%index = %start) : (i64) -> i64 {
      %address = llvm.getelementptr %base[%index]
          : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %value = llvm.load %address : !llvm.ptr -> i8
      %next = arith.addi %index, %one : i64
      %more = arith.cmpi )mlir";
        source +=
            predicate + ", " + (reversed ? "%bound, %next" : "%next, %bound");
        source += R"mlir( : i64
      scf.condition(%more) %next : i64
    } do {
    ^bb0(%index: i64):
      scf.yield %index : i64
    }
    llvm.return
  }
}
)mlir";
        auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
        if (!module)
          fail("cannot parse comparison endpoint fixture");
        auto function =
            module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("endpoint");
        auto rejection =
            loom::frontend::detail::explainAddressIndexNarrowingRejection(
                function, 32);
        // Strict comparisons visit only INT32_MAX. Inclusive comparisons also
        // visit INT32_MAX+1, which cannot be represented by the signed index.
        if (rejection.has_value() != inclusive)
          fail("comparison operand order changed the narrowing endpoint");
        auto normalized =
            loom::frontend::detail::materializeAddressIndexContract(
                *module, function, 32, [](mlir::Block *, mlir::Block *) {
                  return llvm::Error::success();
                });
        if (bool(normalized) == inclusive)
          fail("materialization disagreed with the comparison endpoint proof");
        if (!normalized)
          llvm::consumeError(normalized.takeError());
      }
    }
  }
}

void normalizesInboundsLoopDependentAdvance() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::DLTIDialect,
                  mlir::LLVM::LLVMDialect, mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {llvm.data_layout = "e-p:64:64"} {
  llvm.func @kernel(%base: !llvm.ptr, %count: i16) {
    %one = arith.constant 1 : i16
    %minus_one = arith.constant -1 : i16
    %placeholder = llvm.mlir.undef : !llvm.ptr
    %result:3 = scf.while (%remaining = %count, %cursor = %base,
                           %unused = %placeholder)
        : (i16, !llvm.ptr, !llvm.ptr) -> (i16, !llvm.ptr, !llvm.ptr) {
      %value = llvm.load %cursor : !llvm.ptr -> i32
      %advance = arith.extui %remaining : i16 to i64
      %shifted = llvm.getelementptr inbounds %cursor[%advance]
          : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %next = llvm.getelementptr inbounds %shifted[1]
          : (!llvm.ptr) -> !llvm.ptr, i32
      %decremented = arith.addi %remaining, %minus_one : i16
      %more = arith.cmpi ne, %remaining, %one : i16
      scf.condition(%more) %decremented, %next, %unused
          : i16, !llvm.ptr, !llvm.ptr
    } do {
    ^bb0(%remaining: i16, %cursor: !llvm.ptr, %unused: !llvm.ptr):
      scf.yield %remaining, %cursor, %unused : i16, !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the loop-dependent pointer advance fixture");
  auto observe = [](mlir::Block *, mlir::Block *) {
    return llvm::Error::success();
  };
  auto kernel = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("kernel");
  auto narrow = loom::frontend::detail::materializeAddressIndexContract(
      *module, kernel, 32, observe);
  if (narrow)
    fail("loop-dependent advance used a narrower index without a proof");
  llvm::consumeError(narrow.takeError());
  auto native = loom::frontend::detail::materializeAddressIndexContract(
      *module, kernel, 64, observe);
  if (!native)
    fail(llvm::toString(native.takeError()));

  mlir::scf::WhileOp loop;
  kernel.walk([&](mlir::scf::WhileOp candidate) { loop = candidate; });
  if (!loop || !loop.getResult(1).getType().isInteger(64) ||
      !llvm::isa<mlir::LLVM::LLVMPointerType>(loop.getResult(2).getType()))
    fail("the inbounds advance did not become an exact element recurrence");
}

void specializesEffectfulPointerContinuation() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::LLVM::LLVMDialect,
                  mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module {
  llvm.func @kernel(%a: !llvm.ptr, %b: !llvm.ptr, %choice: i1) -> i32 {
    %base = scf.if %choice -> (!llvm.ptr) {
      scf.yield %a : !llvm.ptr
    } else {
      scf.yield %b : !llvm.ptr
    }
    %field = llvm.getelementptr inbounds %base[1]
        : (!llvm.ptr) -> !llvm.ptr, i32
    %value = llvm.load %field : !llvm.ptr -> i32
    llvm.store %value, %field : i32, !llvm.ptr
    llvm.return %value : i32
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the pointer-continuation fixture");
  auto kernel = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("kernel");
  auto specialized =
      loom::frontend::detail::specializePointerServiceContinuations(
          kernel,
          [](const mlir::IRMapping &) { return llvm::Error::success(); });
  if (!specialized)
    fail(llvm::toString(specialized.takeError()));
  if (!*specialized || mlir::failed(mlir::verify(*module)))
    fail("the guarded memory continuation did not verify");
  auto branch = llvm::cast<mlir::scf::IfOp>(kernel.getBody().front().front());
  if (!branch.getResult(0).getType().isInteger(32))
    fail("the continuation did not preserve its scalar result");
  for (auto [ordinal, region] : llvm::enumerate(branch->getRegions())) {
    auto &body = region.front();
    auto gep = llvm::cast<mlir::LLVM::GEPOp>(body.front());
    auto load = llvm::cast<mlir::LLVM::LoadOp>(gep->getNextNode());
    auto store = llvm::cast<mlir::LLVM::StoreOp>(load->getNextNode());
    if (gep.getBase() != kernel.getArgument(ordinal) ||
        load.getAddr() != gep.getResult() ||
        store.getAddr() != gep.getResult() ||
        store.getValue() != load.getResult())
      fail("the guarded continuation changed service root or effect order");
  }
}

void preservesContinuationWithOneInductionBase() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::DLTIDialect,
                  mlir::LLVM::LLVMDialect, mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {llvm.data_layout = "e-p:64:64"} {
  llvm.func @kernel(%base: !llvm.ptr, %skip: i1) -> i32 {
    %count = arith.constant 4 : i32
    %zero = arith.constant 0 : i32
    %minus_one = arith.constant -1 : i32
    %cursor = scf.if %skip -> (!llvm.ptr) {
      scf.yield %base : !llvm.ptr
    } else {
      %result:2 = scf.while (%remaining = %count, %pointer = %base)
          : (i32, !llvm.ptr) -> (i32, !llvm.ptr) {
        %element = llvm.load %pointer : !llvm.ptr -> i32
        %next = llvm.getelementptr inbounds %pointer[1]
            : (!llvm.ptr) -> !llvm.ptr, i32
        %decremented = arith.addi %remaining, %minus_one : i32
        %more = arith.cmpi ne, %decremented, %zero : i32
        scf.condition(%more) %decremented, %next : i32, !llvm.ptr
      } do {
      ^bb0(%remaining: i32, %pointer: !llvm.ptr):
        scf.yield %remaining, %pointer : i32, !llvm.ptr
      }
      scf.yield %result#1 : !llvm.ptr
    }
    %value = llvm.load %cursor : !llvm.ptr -> i32
    llvm.return %value : i32
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the common-base continuation fixture");
  auto kernel = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("kernel");
  auto specialized =
      loom::frontend::detail::specializePointerServiceContinuations(
          kernel,
          [](const mlir::IRMapping &) { return llvm::Error::success(); });
  if (!specialized)
    fail(llvm::toString(specialized.takeError()));
  if (*specialized)
    fail("pointer induction with one memory base duplicated its continuation");
  auto normalized = loom::frontend::detail::materializeAddressIndexContract(
      *module, kernel, 64,
      [](mlir::Block *, mlir::Block *) { return llvm::Error::success(); });
  if (!normalized)
    fail(llvm::toString(normalized.takeError()));
  auto read = llvm::cast<mlir::LLVM::LoadOp>(
      kernel.getBody().front().getTerminator()->getPrevNode());
  auto address = read.getAddr().getDefiningOp<mlir::LLVM::GEPOp>();
  if (!address || address.getBase() != kernel.getArgument(0))
    fail("the shared continuation lost its invariant memory base");
}

void refusesToSinkStoreAcrossLoad() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::LLVM::LLVMDialect,
                  mlir::scf::SCFDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module {
  llvm.func @kernel(%a: !llvm.ptr, %b: !llvm.ptr, %choice: i1, %data: i32) {
    %selected = scf.if %choice -> (!llvm.ptr) {
      scf.yield %a : !llvm.ptr
    } else {
      scf.yield %b : !llvm.ptr
    }
    %loaded = llvm.load %a : !llvm.ptr -> i32
    llvm.store %data, %selected : i32, !llvm.ptr
    llvm.return
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the effect ordering fixture");
  auto kernel = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("kernel");
  auto &block = kernel.getBody().front();
  auto store =
      llvm::cast<mlir::LLVM::StoreOp>(block.getTerminator()->getPrevNode());
  if (loom::lowering::getSinkableMemorySelection(store))
    fail("the store can cross an intervening load");
  llvm::SmallVector<mlir::Operation *> body;
  for (auto &operation : block.without_terminator())
    body.push_back(&operation);
  llvm::SmallVector<mlir::Value> inputs(block.getArguments());
  if (!loom::frontend::detail::explainPointerAddressedMemoryRejection(body,
                                                                      inputs))
    fail("ownership accepted a branch-selected store graph lowering cannot "
         "sink");
}

void reportsSurvivingExceptionalMemoryAddress() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::DLTIDialect,
                  mlir::LLVM::LLVMDialect, mlir::scf::SCFDialect,
                  dataflow::DataflowDialect, loom::LoomDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @kernel(%start: none, %base: !llvm.ptr,
                                 %cond: i1, %guard: i1, %value: i32) -> ()
      attributes {input_segments = array<i32: 4, 0, 0>,
                  result_segments = array<i32: 0, 0, 0>} {
    %placeholder = llvm.mlir.undef : !llvm.ptr
    %selected = scf.if %cond -> (!llvm.ptr) {
      scf.yield %base : !llvm.ptr
    } else {
      scf.yield %placeholder : !llvm.ptr
    }
    scf.if %guard {
      llvm.store %value, %selected : i32, !llvm.ptr
    }
    dataflow.graph.return %start : none
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the exceptional memory fixture");
  bool refused = false;
  auto error = llvm::handleErrors(
      loom::lowering::lowerStructuredModuleInPlace(*module),
      [&](const loom::lowering::ExceptionalGraphMemoryAddress &) {
        refused = true;
      });
  if (error)
    fail(llvm::toString(std::move(error)));
  if (!refused)
    fail("retained exceptional memory address lacked a typed refusal");
}

} // namespace

int main() {
  normalizesAsymmetricPointerInduction();
  normalizesInvariantDynamicByteStride();
  preservesNarrowSourceRangeThroughStrideWidening();
  normalizesWideCarrierWithNarrowTripCount();
  normalizesConditionallyExecutedPointerInduction();
  normalizesUnsignedBoundedWhileIndexWithoutOverflowFlags();
  normalizesInboundsLoopDependentAdvance();
  specializesEffectfulPointerContinuation();
  preservesContinuationWithOneInductionBase();
  refusesToSinkStoreAcrossLoad();
  reportsSurvivingExceptionalMemoryAddress();
  preservesReversedComparisonEndpoints();
  llvm::outs() << "structured address index narrowing anchor passed\n";
  return EXIT_SUCCESS;
}
