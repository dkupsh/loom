#include "OwnershipTestFabric.h"
#include "SimulationPointerCapture.h"
#include "StructuredProgramWorkloadCapture.h"

#include "ADG/Builtin.h"
#include "Common/ArtifactStore.h"
#include "Dataflow/IR/DataflowOps.h"
#include "Frontend/Compilation/OwnershipCandidateGenerator.h"
#include "Frontend/Compilation/PreMappingCompilation.h"
#include "Frontend/IR/LoomDialect.h"
#include "Frontend/Lowering/CanonicalDataflowLowering.h"
#include "Simulator/SimulationArtifacts.h"
#include "Simulator/SourceBackedDfgValidation.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstdlib>
#include <memory>
#include <string>
#include <system_error>

namespace {

[[noreturn]] void fail(const std::string &message) {
  llvm::errs() << "pointerServiceBoundary: " << message << '\n';
  std::exit(EXIT_FAILURE);
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    fail(llvm::toString(value.takeError()));
  return std::move(*value);
}

std::unique_ptr<llvm::Module> parseCursor(llvm::LLVMContext &context) {
  constexpr llvm::StringLiteral source = R"llvm(
target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "riscv64-unknown-unknown-elf"

define internal i32 @cursor(ptr %descriptor) {
entry:
  %pointer = load ptr, ptr %descriptor, align 8
  %value = load i16, ptr %pointer, align 1
  %extended = zext i16 %value to i32
  %next = getelementptr inbounds i8, ptr %pointer, i64 2
  store ptr %next, ptr %descriptor, align 8
  ret i32 %extended
}

define i32 @main() {
entry:
  %bytes = alloca [2 x i8], align 1
  %descriptor = alloca ptr, align 8
  store i16 4660, ptr %bytes, align 1
  store ptr %bytes, ptr %descriptor, align 8
  %value = call i32 @cursor(ptr %descriptor)
  %actual = load ptr, ptr %descriptor, align 8
  %expected = getelementptr inbounds i8, ptr %bytes, i64 2
  %packed.matches = icmp eq i32 %value, 4660
  %cursor.matches = icmp eq ptr %actual, %expected
  %matches = and i1 %packed.matches, %cursor.matches
  %status = select i1 %matches, i32 0, i32 1
  ret i32 %status
}
)llvm";
  llvm::SMDiagnostic diagnostic;
  auto buffer = llvm::MemoryBuffer::getMemBuffer(source, "<pointer-cursor>");
  auto module = llvm::parseIR(buffer->getMemBufferRef(), diagnostic, context);
  if (module)
    return module;
  std::string message;
  llvm::raw_string_ostream stream(message);
  diagnostic.print("pointerServiceBoundary", stream);
  fail(stream.str());
}

std::unique_ptr<llvm::Module>
parsePostTestedPointerLoop(llvm::LLVMContext &context) {
  constexpr llvm::StringLiteral source = R"llvm(
target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "riscv64-unknown-unknown-elf"

define internal void @copy(ptr %source, ptr %destination, i16 %count) {
entry:
  %remaining.initial = zext i16 %count to i64
  br label %loop

loop:
  %remaining = phi i64 [ %remaining.initial, %entry ], [ %remaining.next, %loop ]
  %source.current = phi ptr [ %source, %entry ], [ %source.next, %loop ]
  %destination.current = phi ptr [ %destination, %entry ], [ %destination.next, %loop ]
  %value = load double, ptr %source.current, align 8
  store double %value, ptr %destination.current, align 8
  ; The updates may wrap, so the native-width inbounds proof does not apply.
  %source.next = getelementptr i8, ptr %source.current, i64 8
  %destination.next = getelementptr i8, ptr %destination.current, i64 8
  %remaining.next = add i64 %remaining, -1
  %more = icmp ne i64 %remaining.next, 0
  br i1 %more, label %loop, label %exit

exit:
  ret void
}

define i32 @main() {
entry:
  %source = alloca [2 x double], align 8
  %destination = alloca [2 x double], align 8
  %source.0 = getelementptr [2 x double], ptr %source, i64 0, i64 0
  %source.1 = getelementptr [2 x double], ptr %source, i64 0, i64 1
  store double 1.250000e+00, ptr %source.0, align 8
  store double 2.500000e+00, ptr %source.1, align 8
  call void @copy(ptr %source.0, ptr %destination, i16 2)
  %destination.1 = getelementptr [2 x double], ptr %destination, i64 0, i64 1
  %result = load double, ptr %destination.1, align 8
  %matches = fcmp oeq double %result, 2.500000e+00
  %status = select i1 %matches, i32 0, i32 1
  ret i32 %status
}
)llvm";
  llvm::SMDiagnostic diagnostic;
  auto buffer =
      llvm::MemoryBuffer::getMemBuffer(source, "<post-tested-pointer-loop>");
  auto module = llvm::parseIR(buffer->getMemBufferRef(), diagnostic, context);
  if (module)
    return module;
  std::string message;
  llvm::raw_string_ostream stream(message);
  diagnostic.print("postTestedPointerLoop", stream);
  fail(stream.str());
}

loom::frontend::StructuredEntityRef
findCallable(const loom::frontend::StructuredProgramCandidate &program,
             llvm::StringRef name) {
  auto view = take(program.view());
  for (const loom::frontend::StructuredEntity &entity :
       view.entities(loom::frontend::StructuredEntityKind::Operation)) {
    auto function =
        llvm::dyn_cast_or_null<mlir::LLVM::LLVMFuncOp>(entity.operation);
    if (function && function.getSymName() == name)
      return entity.reference;
  }
  fail("Structured Program omitted " + name.str());
}

loom::frontend::MaterializedOwnershipCandidate lowerPointerAddressedCandidate(
    const loom::frontend::StructuredProgramCandidate &program,
    const loom::frontend::SpatialOwnershipScope &scope,
    const loom::frontend::SpatialOwnershipDecisionPoint &decision,
    const loom::fabric::FinalizedFabricRoot &fabric) {
  auto unsupported = loom::frontend::materializeSpatialOwnershipDecision(
      loom::InvocationRuntime::NativeJit, program, scope, decision, fabric,
      /*entrySymbol=*/{});
  if (unsupported)
    fail("builtin Fabric admitted a direct pointer-addressed GEP");
  const std::string message = llvm::toString(unsupported.takeError());
  if (!llvm::StringRef(message).contains("llvm.getelementptr"))
    fail("direct GEP rejection lost its exact actor: " + message);

  auto structured =
      take(loom::frontend::materializeStructuredSpatialOwnershipDecision(
          loom::InvocationRuntime::NativeJit, program, scope, decision, fabric,
          /*entrySymbol=*/{}));
  auto projected = take(
      loom::lowering::lowerStructuredProgramToCanonicalDataflowWithProjection(
          structured.structuredProgram));
  return loom::frontend::MaterializedOwnershipCandidate{
      std::move(structured.structuredProgram),
      std::move(projected.artifact),
      std::move(projected.spatialGraphs),
      std::move(structured.ownedSpatialRegion),
      std::move(structured.blockActivityLineage),
      std::move(structured.sourceProvenance)};
}

void pointerServiceBoundary() {
  llvm::SmallString<128> directory;
  if (std::error_code error = llvm::sys::fs::createUniqueDirectory(
          "loom-pointer-service-boundary", directory))
    fail("cannot create artifact store: " + error.message());
  loom::ArtifactStore store(directory);
  auto design = take(loom::adg::buildBuiltinTarget(
      store, loom::adg::BuiltinTargetPreset::Small));

  llvm::LLVMContext context;
  auto compiled = take(loom::frontend::compileLlvmModuleToPreMapping(
      parseCursor(context), design.roots().front().reference(), store));
  loom::frontend::SpatialOwnershipScope scope{
      findCallable(compiled.structuredProgram, "cursor")};
  auto domain = take(loom::frontend::enumerateSpatialOwnershipDecisionDomain(
      compiled.structuredProgram, scope.selection));
  if (domain.size() != 1)
    fail("pointer cursor has an ambiguous ownership decision");
  auto candidate = take(loom::frontend::materializeSpatialOwnershipDecision(
      loom::InvocationRuntime::NativeJit, compiled.structuredProgram, scope,
      domain.front(), design.roots().front(), "main"));

  auto cursor =
      candidate.structuredProgram.module().lookupSymbol<mlir::LLVM::LLVMFuncOp>(
          "cursor");
  if (!cursor)
    fail("candidate lost the LLVM callable authority");
  mlir::LLVM::LoadOp pointerLoad;
  mlir::LLVM::GEPOp advance;
  mlir::LLVM::StoreOp writeback;
  dataflow::ThreadLaunchOp launch;
  dataflow::ThreadWaitOp wait;
  cursor.getBody().walk([&](mlir::Operation *operation) {
    if (auto load = llvm::dyn_cast<mlir::LLVM::LoadOp>(operation))
      if (llvm::isa<mlir::LLVM::LLVMPointerType>(load.getResult().getType()))
        pointerLoad = load;
    if (auto gep = llvm::dyn_cast<mlir::LLVM::GEPOp>(operation))
      advance = gep;
    if (auto store = llvm::dyn_cast<mlir::LLVM::StoreOp>(operation))
      writeback = store;
    if (auto start = llvm::dyn_cast<dataflow::ThreadLaunchOp>(operation))
      launch = start;
    if (auto retire = llvm::dyn_cast<dataflow::ThreadWaitOp>(operation))
      wait = retire;
  });
  if (!pointerLoad || !launch || !wait || !advance || !writeback ||
      advance.getBase() != pointerLoad.getResult() ||
      writeback.getAddr() != pointerLoad.getAddr() ||
      writeback.getValue() != advance.getResult() ||
      !pointerLoad->isBeforeInBlock(launch) || !launch->isBeforeInBlock(wait) ||
      !wait->isBeforeInBlock(advance) || !advance->isBeforeInBlock(writeback))
    fail("packed read does not precede the original cursor writeback");

  unsigned services = 0;
  candidate.canonicalDataflow.module().walk(
      [&](dataflow::MemoryServiceOp) { ++services; });
  if (services != 1)
    fail("packed read did not acquire the pointee memory service");

  const auto &view = candidate.canonicalDataflow.view();
  if (view.graphs().size() != 1)
    fail("pointer cursor did not publish one canonical graph");
  auto graph = llvm::dyn_cast_or_null<dataflow::GraphOp>(view.graphs()[0].op);
  if (!graph || graph.getFunctionType().getNumResults() != 1 ||
      !graph.getFunctionType().getResult(0).isInteger(32))
    fail("pointer cursor graph lost its scalar result");
  unsigned loads = 0;
  unsigned stores = 0;
  unsigned geps = 0;
  graph.getBody().walk([&](mlir::Operation *operation) {
    loads += llvm::isa<dataflow::LoadOp>(operation);
    stores += llvm::isa<dataflow::StoreOp>(operation);
    geps += llvm::isa<mlir::LLVM::GEPOp>(operation);
    if (llvm::isa<mlir::LLVM::LoadOp, mlir::LLVM::StoreOp>(operation))
      fail("canonical graph retained an imperative memory operation");
  });
  if (loads != 1 || stores != 0 || geps != 0)
    fail("packed read graph contains an unexpected memory or pointer actor");

  auto sourceView = take(compiled.structuredProgram.view());
  loom::sim::StructuredProgramSimulationWorkload workloadDraft{
      findCallable(compiled.structuredProgram, "main")};
  workloadDraft.observableContract.returnValue = true;
  auto workload =
      take(loom::sim::finalizeSimulationWorkload(workloadDraft, sourceView));
  loom::sim::StructuredProgramSimulationRuntimeInputDraft runtimeDraft{
      workload.identity()};
  auto runtimeInput = take(loom::sim::finalizeSimulationRuntimeInput(
      runtimeDraft, workload, sourceView));
  auto replay = take(loom::sim::validateSourceBackedDfgReplay(
      loom::InvocationRuntime::NativeJit, compiled.structuredProgram, candidate,
      workload, runtimeInput,
      {/*maxWavefrontSteps=*/1000, /*maxEventCount=*/10000,
       /*maxRetainedCaptureBytes=*/1024 * 1024}));
  if (replay.status != loom::sim::SourceBackedDfgValidationStatus::Equivalent ||
      replay.dynamicActivations != 1 || replay.eventCount == 0)
    fail("pointer cursor replay did not prove one nonempty equivalent graph: "
         "status=" +
         std::to_string(static_cast<unsigned>(replay.status)) +
         ", activations=" + std::to_string(replay.dynamicActivations) +
         ", value_lanes=" + std::to_string(replay.valueLanesCompared) +
         ", memory_bytes=" + std::to_string(replay.memoryBytesCompared) +
         ", events=" + std::to_string(replay.eventCount));

  if (std::error_code error = llvm::sys::fs::remove_directories(directory))
    fail("cannot remove artifact store: " + error.message());
}

void addressConstantSurvivesServicePrelude() {
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  registry.insert<dataflow::DataflowDialect, loom::LoomDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {
  llvm.data_layout = "e-p:64:64-p3:32:32",
  llvm.target_triple = "riscv64-unknown-unknown-elf",
  dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32>>
} {
  llvm.func @fixed(%descriptor: !llvm.ptr, %element: i32) -> i32 {
    %back = arith.constant -4 : i64
    %base = llvm.load %descriptor : !llvm.ptr -> !llvm.ptr<3>
    %next = llvm.getelementptr inbounds %base[%element]
        : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i32
    %prev = llvm.getelementptr inbounds %next[%back]
        : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    %value = llvm.load %prev : !llvm.ptr<3> -> i32
    llvm.return %value : i32
  }
  llvm.func @fixed_bounded(%descriptor: !llvm.ptr, %element: i16) -> i32 {
    %back = arith.constant -4 : i64
    %base = llvm.load %descriptor : !llvm.ptr -> !llvm.ptr<3>
    %next = llvm.getelementptr inbounds %base[%element]
        : (!llvm.ptr<3>, i16) -> !llvm.ptr<3>, i32
    %prev = llvm.getelementptr inbounds %next[%back]
        : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i8
    %value = llvm.load %prev : !llvm.ptr<3> -> i32
    llvm.return %value : i32
  }
  llvm.func @unknown(%descriptor: !llvm.ptr, %byte: i32) -> i32 {
    %base = llvm.load %descriptor : !llvm.ptr -> !llvm.ptr<3>
    %address = llvm.getelementptr %base[%byte]
        : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    %value = llvm.load %address : !llvm.ptr<3> -> i32
    llvm.return %value : i32
  }
  llvm.func @scaled(%descriptor: !llvm.ptr, %element: i32) -> i32 {
    %scale = arith.constant 12 : i32
    %bytes = arith.muli %element, %scale overflow<nsw> : i32
    %base = llvm.load %descriptor : !llvm.ptr -> !llvm.ptr<3>
    %address = llvm.getelementptr inbounds %base[%bytes]
        : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    %value = llvm.load %address : !llvm.ptr<3> -> i32
    llvm.return %value : i32
  }
  llvm.func @unprojectable_capture(%descriptor: !llvm.ptr, %element: i32)
      -> i32 {
    %scale = arith.constant 12 : i32
    %one_element = arith.constant 4 : i32
    %scaled = arith.muli %element, %scale overflow<nsw> : i32
    %bytes = arith.addi %scaled, %one_element overflow<nsw> : i32
    %base = llvm.load %descriptor : !llvm.ptr -> !llvm.ptr<3>
    %address = llvm.getelementptr inbounds %base[%bytes]
        : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    %value = llvm.load %address : !llvm.ptr<3> -> i32
    llvm.return %value : i32
  }
  llvm.func @out_of_index_range(%descriptor: !llvm.ptr, %element: i32) -> i32 {
    %back = arith.constant -4 : i64
    %base = llvm.load %descriptor : !llvm.ptr -> !llvm.ptr
    %next = llvm.getelementptr inbounds %base[%element]
        : (!llvm.ptr, i32) -> !llvm.ptr, i32
    %prev = llvm.getelementptr inbounds %next[%back]
        : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %value = llvm.load %prev : !llvm.ptr -> i32
    llvm.return %value : i32
  }
  llvm.func @fits_narrower_index(%descriptor: !llvm.ptr, %element: i16) -> i32 {
    %back = arith.constant -4 : i64
    %base = llvm.load %descriptor : !llvm.ptr -> !llvm.ptr
    %next = llvm.getelementptr inbounds %base[%element]
        : (!llvm.ptr, i16) -> !llvm.ptr, i32
    %prev = llvm.getelementptr inbounds %next[%back]
        : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %value = llvm.load %prev : !llvm.ptr -> i32
    llvm.return %value : i32
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the byte-offset ownership fixture");
  auto program = take(loom::frontend::finalizeStructuredProgram(*module));
  const auto project = [&](llvm::StringRef name, bool pointerAddressed) {
    const auto function = findCallable(program, name);
    auto domain = take(loom::frontend::enumerateSpatialOwnershipDecisionDomain(
        program, function));
    if (domain.size() != 2 || domain.front().rootRelativeIndexWidth() != 32 ||
        !domain.back().addressProjection ||
        !std::holds_alternative<
            loom::frontend::PointerAddressedAddressProjection>(
            *domain.back().addressProjection))
      fail("explicit index width changed the exact address domain");
    return loom::frontend::materializeStructuredSpatialOwnershipDecision(
        loom::InvocationRuntime::NativeJit, program, {function},
        pointerAddressed ? domain.back() : domain.front(),
        builtinOwnershipTestFabric(), /*entrySymbol=*/{});
  };

  for (llvm::StringRef name : {"fixed", "fixed_bounded"}) {
    auto fixed = take(project(name, false));
    auto lowered = take(
        loom::lowering::lowerStructuredProgramToCanonicalDataflowWithProjection(
            fixed.structuredProgram));
    if (lowered.artifact.view().graphs().size() != 1)
      fail("the aligned displacement did not reach one canonical graph");
    unsigned indexedLoads = 0;
    bool sawNegativeDisplacement = false;
    for (const auto &actor : lowered.artifact.view().actors()) {
      if (auto load = llvm::dyn_cast<dataflow::LoadOp>(actor.op))
        indexedLoads += load.getAddr().getType().isIndex();
      if (auto constant = llvm::dyn_cast<dataflow::ConstantOp>(actor.op))
        if (auto integer =
                llvm::dyn_cast<mlir::IntegerAttr>(constant.getConstValue()))
          sawNegativeDisplacement |= integer.getValue().isAllOnes();
      if (llvm::isa<mlir::LLVM::GEPOp, mlir::LLVM::LoadOp>(actor.op))
        fail("the exact projection left its source GEP or raw load in the "
             "graph");
    }
    if (indexedLoads != 1 || !sawNegativeDisplacement)
      fail("the graph did not retain the signed element displacement");
  }

  auto scaled = take(project("scaled", false));
  auto loweredScale = take(
      loom::lowering::lowerStructuredProgramToCanonicalDataflowWithProjection(
          scaled.structuredProgram));
  bool sawSourceScale = false;
  bool sawExactDivision = false;
  for (const auto &actor : loweredScale.artifact.view().actors()) {
    if (auto scale = llvm::dyn_cast<mlir::arith::MulIOp>(actor.op))
      sawSourceScale |=
          scale.getOverflowFlags() == mlir::arith::IntegerOverflowFlags::nsw;
    if (auto shift = llvm::dyn_cast<mlir::arith::ShRSIOp>(actor.op))
      sawExactDivision |= shift.getIsExact();
  }
  if (!sawSourceScale || !sawExactDivision)
    fail("the dynamic scale lost its source overflow or exact division flags");

  const auto requireRefusal = [&](llvm::StringRef name,
                                  llvm::StringRef diagnostic) {
    auto refused = project(name, false);
    if (refused)
      fail("an unproved byte offset became a root-relative index");
    bool typedRefusal = false;
    llvm::Error unhandled = llvm::handleErrors(
        refused.takeError(),
        [&](const loom::frontend::SpatialOwnershipCandidateRejection &failure) {
          typedRefusal =
              failure.kind() ==
                  loom::frontend::SpatialOwnershipCandidateRejectionKind::
                      NonFinalizable &&
              llvm::StringRef(failure.message()).contains(diagnostic);
        });
    if (unhandled)
      fail(llvm::toString(std::move(unhandled)));
    if (!typedRefusal)
      fail("the unproved offset had no typed address-projection refusal");
  };
  requireRefusal("unknown", "root-relative address projection");
  requireRefusal("unprojectable_capture", "selected Spatial boundary");
  requireRefusal("out_of_index_range",
                 "LLVM address and canonical index widths");
  auto fits = take(project("fits_narrower_index", false));
  (void)take(
      loom::lowering::lowerStructuredProgramToCanonicalDataflowWithProjection(
          fits.structuredProgram));

  auto pointer = take(project("unknown", true));
  auto preserved = take(
      loom::lowering::lowerStructuredProgramToCanonicalDataflowWithProjection(
          pointer.structuredProgram));
  bool sawExactPointer = false;
  for (const auto &actor : preserved.artifact.view().actors())
    if (auto load = llvm::dyn_cast<dataflow::LoadOp>(actor.op))
      if (auto type = llvm::dyn_cast<mlir::LLVM::LLVMPointerType>(
              load.getAddr().getType()))
        sawExactPointer |= type.getAddressSpace() == 3;
  if (!sawExactPointer)
    fail("the independent pointer-addressed projection lost address space 3");
}

void equalWidthWrappingProjectionRefused() {
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  registry.insert<dataflow::DataflowDialect, loom::LoomDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  enum class OffsetForm { Captured, Local, Immediate, Absent };
  for (auto form : {OffsetForm::Captured, OffsetForm::Local,
                    OffsetForm::Immediate, OffsetForm::Absent}) {
    for (unsigned width : {32u, 64u}) {
      const std::string bits = std::to_string(width);
      const std::string integer = "i" + bits;
      std::string source =
          "module attributes {llvm.data_layout = \"e-p:" + bits + ":" + bits +
          "\", dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, " + bits +
          ">>} {\n";
      for (bool bounded : {false, true}) {
        const std::string input = bounded ? "i16" : integer;
        source +=
            "llvm.func @" + std::string(bounded ? "fitting" : "wrapping") +
            "(%descriptor: !llvm.ptr, %element: " + input + ") -> i32 {\n";
        if (form == OffsetForm::Captured)
          source += "%back = arith.constant -4 : " + integer + "\n";
        source += "%base = llvm.load %descriptor : !llvm.ptr -> !llvm.ptr\n"
                  "%next = llvm.getelementptr %base[%element] : (!llvm.ptr, " +
                  input + ") -> !llvm.ptr, i32\n";
        if (form == OffsetForm::Local)
          source += "%back = arith.constant -4 : " + integer + "\n";
        if (form == OffsetForm::Immediate)
          source += "%prev = llvm.getelementptr %next[-4] : (!llvm.ptr) -> "
                    "!llvm.ptr, i8\n";
        else if (form != OffsetForm::Absent)
          source += "%prev = llvm.getelementptr %next[%back] : (!llvm.ptr, " +
                    integer + ") -> !llvm.ptr, i8\n";
        source += "%value = llvm.load " +
                  std::string(form == OffsetForm::Absent ? "%next" : "%prev") +
                  " : !llvm.ptr -> i32\n"
                  "llvm.return %value : i32\n}\n";
      }
      source += "}\n";
      auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
      if (!module)
        fail("cannot parse equal-width wrapping fixture");
      auto program = take(loom::frontend::finalizeStructuredProgram(*module));
      for (bool bounded : {false, true}) {
        auto function = findCallable(program, bounded ? "fitting" : "wrapping");
        auto domain =
            take(loom::frontend::enumerateSpatialOwnershipDecisionDomain(
                program, function));
        if (domain.size() != 2 ||
            domain.front().rootRelativeIndexWidth() != width)
          fail("wrapping fixture lost its independent address projections");
        auto relative =
            loom::frontend::materializeStructuredSpatialOwnershipDecision(
                loom::InvocationRuntime::NativeJit, program, {function},
                domain.front(), builtinOwnershipTestFabric(),
                /*entrySymbol=*/{});
        if (bounded) {
          auto candidate = take(std::move(relative));
          (void)take(
              loom::lowering::
                  lowerStructuredProgramToCanonicalDataflowWithProjection(
                      candidate.structuredProgram));
          continue;
        }
        // At element 2^(address bits-2)+1, the first GEP wraps to base+4.
        // When there is a second GEP, it returns to base.
        if (relative)
          fail("defined wrapping byte arithmetic became an unbounded index");
        bool typedRefusal = false;
        auto error = llvm::handleErrors(
            relative.takeError(),
            [&](const loom::frontend::SpatialOwnershipCandidateRejection
                    &failure) {
              typedRefusal =
                  failure.kind() ==
                      loom::frontend::SpatialOwnershipCandidateRejectionKind::
                          NonFinalizable &&
                  (llvm::StringRef(failure.message())
                       .contains("LLVM address and canonical index widths") ||
                   llvm::StringRef(failure.message())
                       .contains("root-relative address projection"));
            });
        if (error)
          fail(llvm::toString(std::move(error)));
        if (!typedRefusal)
          fail("wrapping offset did not receive a typed projection refusal");
        auto pointer =
            take(loom::frontend::materializeStructuredSpatialOwnershipDecision(
                loom::InvocationRuntime::NativeJit, program, {function},
                domain.back(), builtinOwnershipTestFabric(),
                /*entrySymbol=*/{}));
        auto lowered =
            take(loom::lowering::
                     lowerStructuredProgramToCanonicalDataflowWithProjection(
                         pointer.structuredProgram));
        unsigned geps = 0;
        for (const auto &actor : lowered.artifact.view().actors())
          geps += llvm::isa<mlir::LLVM::GEPOp>(actor.op);
        if (geps != (form == OffsetForm::Absent ? 1u : 2u))
          fail("pointer-addressed fallback lost the wrapping GEP path");
      }
    }
  }
}

void exactPointerAddressingFallback() {
  llvm::SmallString<128> directory;
  if (std::error_code error = llvm::sys::fs::createUniqueDirectory(
          "loom-pointer-addressing-fallback", directory))
    fail("cannot create artifact store: " + error.message());
  loom::ArtifactStore store(directory);
  auto design = take(loom::adg::buildBuiltinTarget(
      store, loom::adg::BuiltinTargetPreset::Small));

  llvm::LLVMContext context;
  auto compiled = take(loom::frontend::compileLlvmModuleToPreMapping(
      parsePostTestedPointerLoop(context), design.roots().front().reference(),
      store));
  loom::frontend::SpatialOwnershipScope scope{
      findCallable(compiled.structuredProgram, "copy")};
  auto domain = take(loom::frontend::enumerateSpatialOwnershipDecisionDomain(
      compiled.structuredProgram, scope.selection));

  std::optional<loom::frontend::SpatialOwnershipDecisionPoint> rootRelative;
  std::optional<loom::frontend::SpatialOwnershipDecisionPoint> pointerAddressed;
  for (const auto &decision : domain) {
    if (!decision.addressProjection || decision.directCallSpecializationShape)
      continue;
    if (const auto *root =
            std::get_if<loom::frontend::RootRelativeAddressProjection>(
                &*decision.addressProjection);
        root && root->canonicalIndexWidth == 64)
      rootRelative = decision;
    if (std::holds_alternative<
            loom::frontend::PointerAddressedAddressProjection>(
            *decision.addressProjection))
      pointerAddressed = decision;
  }
  if (!rootRelative || !pointerAddressed)
    fail("address decision domain omitted an exact projection");

  auto normalized = loom::frontend::materializeSpatialOwnershipDecision(
      loom::InvocationRuntime::NativeJit, compiled.structuredProgram, scope,
      *rootRelative, design.roots().front(),
      /*entrySymbol=*/{});
  if (normalized)
    fail("unproven root-relative pointer induction was accepted");
  std::string message = llvm::toString(normalized.takeError());
  if (message.find("pointer induction offset") == std::string::npos)
    fail("root-relative rejection lost its proof failure: " + message);

  auto candidate =
      lowerPointerAddressedCandidate(compiled.structuredProgram, scope,
                                     *pointerAddressed, design.roots().front());
  const auto &view = candidate.canonicalDataflow.view();
  if (view.graphs().size() != 1 || view.actors().empty())
    fail("pointer-addressed decision did not publish a nonempty graph");

  bool sawPointerCarry = false;
  bool sawPointerLoad = false;
  bool sawPointerStore = false;
  bool sawTypedGep = false;
  for (const dataflow::CanonicalActorView &actor : view.actors()) {
    if (auto carry = llvm::dyn_cast<dataflow::CarryOp>(actor.op))
      sawPointerCarry |= dataflow::DataflowDialect::isPointerValueType(
          carry.getOutput().getType());
    if (auto load = llvm::dyn_cast<dataflow::LoadOp>(actor.op))
      sawPointerLoad |= dataflow::DataflowDialect::isPointerValueType(
          load.getAddr().getType());
    if (auto store = llvm::dyn_cast<dataflow::StoreOp>(actor.op))
      sawPointerStore |= dataflow::DataflowDialect::isPointerValueType(
          store.getAddr().getType());
    sawTypedGep |= llvm::isa<mlir::LLVM::GEPOp>(actor.op);
  }
  if (!sawPointerCarry || !sawPointerLoad || !sawPointerStore || !sawTypedGep)
    fail("pointer-addressed graph lost its exact address representation");

  auto sourceView = take(compiled.structuredProgram.view());
  loom::sim::StructuredProgramSimulationWorkload workloadDraft{
      findCallable(compiled.structuredProgram, "main")};
  workloadDraft.observableContract.returnValue = true;
  auto workload =
      take(loom::sim::finalizeSimulationWorkload(workloadDraft, sourceView));
  loom::sim::StructuredProgramSimulationRuntimeInputDraft runtimeDraft{
      workload.identity()};
  auto runtimeInput = take(loom::sim::finalizeSimulationRuntimeInput(
      runtimeDraft, workload, sourceView));
  auto replay = take(loom::sim::validateSourceBackedDfgReplay(
      loom::InvocationRuntime::NativeJit, compiled.structuredProgram, candidate,
      workload, runtimeInput,
      {/*maxWavefrontSteps=*/1000, /*maxEventCount=*/10000,
       /*maxRetainedCaptureBytes=*/1024 * 1024}));
  if (replay.status != loom::sim::SourceBackedDfgValidationStatus::Equivalent ||
      replay.dynamicActivations != 1 || replay.eventCount == 0)
    fail("pointer-addressed replay was not exactly equivalent");

  if (std::error_code error = llvm::sys::fs::remove_directories(directory))
    fail("cannot remove artifact store: " + error.message());
}

void adjacentMemoryRootCapture() {
  using namespace loom::sim::native_detail;
  std::array<std::uint8_t, 8> bytes{1, 2, 3, 4, 5, 6, 7, 8};
  for (auto *provenBase :
       {static_cast<std::uint8_t *>(nullptr), bytes.data(), bytes.data() + 4}) {
    WorkloadCaptureContext context;
    context.rootCount = 1;
    context.maxRetainedBytes = bytes.size();
    context.runtimeObjects = {{bytes.data(), 4, {}, {}},
                              {bytes.data() + 4, 4, {}, {}}};
    activeWorkloadCapture = &context;
    workloadCaptureBegin();
    workloadCaptureMemoryRoot(0, bytes.data() + 4, provenBase);
    activeWorkloadCapture = nullptr;
    const auto &capture = *context.captures.front();
    if (!provenBase) {
      if (context.errorCode != std::make_error_code(std::errc::not_supported) ||
          !capture.objects.empty())
        fail("an ambiguous address acquired an object without provenance");
      continue;
    }
    const bool first = provenBase == bytes.data();
    if (context.error || capture.objects.size() != 1 ||
        capture.memoryRootByteOffsets.size() != 1 ||
        capture.memoryRootByteOffsets.front() != (first ? 4 : 0) ||
        capture.objects.front().initialBytes.front() != (first ? 1 : 5))
      fail("capture ignored the proved base at a shared object boundary");
  }
}

void captureAllocationBasesThroughCalls() {
  mlir::MLIRContext context;
  context.loadDialect<mlir::LLVM::LLVMDialect>();
  context.loadDialect<mlir::scf::SCFDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module {
  llvm.mlir.global internal @table(0 : i64) : i64
  llvm.mlir.global internal constant @constant_descriptor() : !llvm.struct<(i64, ptr)> {
    %table = llvm.mlir.addressof @table : !llvm.ptr
    %interior = llvm.getelementptr %table[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %empty = llvm.mlir.undef : !llvm.struct<(i64, ptr)>
    %descriptor = llvm.insertvalue %interior, %empty[1] : !llvm.struct<(i64, ptr)>
    llvm.return %descriptor : !llvm.struct<(i64, ptr)>
  }
  llvm.func @capture(i64, !llvm.ptr, !llvm.ptr)
  llvm.func internal @initialize(%descriptor: !llvm.ptr, %enabled: i1) {
    scf.if %enabled {
      %source = llvm.mlir.addressof @constant_descriptor : !llvm.ptr
      %field = llvm.getelementptr %source[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i64, ptr)>
      %interior = llvm.load %field : !llvm.ptr -> !llvm.ptr
      llvm.store %interior, %descriptor : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
  llvm.func internal @selected(%slice: !llvm.ptr, %descriptor: !llvm.ptr,
                                %unproved: !llvm.ptr) {
    %zero = llvm.mlir.constant(0 : i64) : i64
    %none = llvm.mlir.zero : !llvm.ptr
    %table = llvm.load %descriptor : !llvm.ptr -> !llvm.ptr
    llvm.call @capture(%zero, %slice, %none) : (i64, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @capture(%zero, %table, %none) : (i64, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @capture(%zero, %unproved, %none) : (i64, !llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }
  llvm.func @entry(%unproved: !llvm.ptr) {
    %one = llvm.mlir.constant(1 : i64) : i64
    %allocation = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %next_allocation = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %descriptor = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    %slice = llvm.getelementptr %allocation[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %next = llvm.getelementptr %next_allocation[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %true = llvm.mlir.constant(true) : i1
    llvm.call @initialize(%descriptor, %true) : (!llvm.ptr, i1) -> ()
    llvm.call @selected(%slice, %descriptor, %unproved) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @selected(%next, %descriptor, %unproved) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse native allocation base fixture");
  loom::sim::native_detail::bindWorkloadCaptureAllocationBases(
      *module, "capture", "entry", {"capture"});
  if (mlir::failed(mlir::verify(*module)))
    fail("closed allocation base forwarding does not verify");
  auto selected = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("selected");
  auto entry = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("entry");
  llvm::SmallVector<mlir::Value> bases;
  selected.walk([&](mlir::LLVM::CallOp call) {
    bases.push_back(call.getCalleeOperands()[2]);
  });
  if (bases.size() != 3 || selected.getNumArguments() != 4 ||
      bases[0] != selected.getArgument(3))
    fail("an interior argument lost its caller allocation base");
  auto global = bases[1].getDefiningOp<mlir::LLVM::AddressOfOp>();
  if (!global || global.getGlobalName() != "table")
    fail("a completed initializer lost its descriptor allocation base");
  if (!bases[2].getDefiningOp<mlir::LLVM::ZeroOp>())
    fail("an outside entry argument acquired an allocation base");
  entry.walk([&](mlir::LLVM::CallOp call) {
    if (call.getCallee() != "selected")
      return;
    auto slice =
        call.getCalleeOperands().front().getDefiningOp<mlir::LLVM::GEPOp>();
    if (!slice || call.getCalleeOperands().back() != slice.getBase())
      fail("the direct call did not pass the originating allocation");
  });
}

void captureAllocationBaseFromWriterInvocation() {
  mlir::MLIRContext context;
  context.loadDialect<mlir::LLVM::LLVMDialect>();
  context.loadDialect<mlir::scf::SCFDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module {
  llvm.mlir.global internal @writer_allocation(0 : i64) : i64
  llvm.mlir.global internal @reader_allocation(0 : i64) : i64
  llvm.func @capture(i64, !llvm.ptr, !llvm.ptr)
  llvm.func internal @store_or_capture(%base: !llvm.ptr,
                                       %descriptor: !llvm.ptr, %write: i1) {
    scf.if %write {
      %end = llvm.getelementptr %base[8] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %end, %descriptor : !llvm.ptr, !llvm.ptr
    } else {
      %pointer = llvm.load %descriptor : !llvm.ptr -> !llvm.ptr
      %site = llvm.mlir.constant(0 : i64) : i64
      %unknown = llvm.mlir.zero : !llvm.ptr
      llvm.call @capture(%site, %pointer, %unknown) : (i64, !llvm.ptr, !llvm.ptr) -> ()
    }
    llvm.return
  }
  llvm.func @entry() {
    %one = llvm.mlir.constant(1 : i64) : i64
    %descriptor = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    %writer = llvm.mlir.addressof @writer_allocation : !llvm.ptr
    %reader = llvm.mlir.addressof @reader_allocation : !llvm.ptr
    %write = llvm.mlir.constant(true) : i1
    %read = llvm.mlir.constant(false) : i1
    llvm.call @store_or_capture(%writer, %descriptor, %write) : (!llvm.ptr, !llvm.ptr, i1) -> ()
    llvm.call @store_or_capture(%reader, %descriptor, %read) : (!llvm.ptr, !llvm.ptr, i1) -> ()
    llvm.return
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse writer invocation fixture");

  auto entry = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("entry");
  auto callee =
      module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("store_or_capture");
  auto reader = llvm::cast<mlir::LLVM::CallOp>(
      entry.getBody().front().getTerminator()->getPrevNode());
  mlir::LLVM::LoadOp descriptorLoad;
  callee.walk([&](mlir::LLVM::LoadOp load) { descriptorLoad = load; });
  auto base = loom::sim::capture_detail::nativeCaptureAllocationBase(
      descriptorLoad.getResult(), "entry", {reader});
  auto global =
      base ? base.getDefiningOp<mlir::LLVM::AddressOfOp>()
           : mlir::LLVM::AddressOfOp{};
  if (!global || global.getGlobalName() != "writer_allocation")
    fail("descriptor origin did not resolve in the writer invocation");
}

} // namespace

int main() {
  if (llvm::InitializeNativeTarget() ||
      llvm::InitializeNativeTargetAsmPrinter())
    fail("cannot initialize the native target");
  pointerServiceBoundary();
  addressConstantSurvivesServicePrelude();
  equalWidthWrappingProjectionRefused();
  exactPointerAddressingFallback();
  adjacentMemoryRootCapture();
  captureAllocationBasesThroughCalls();
  captureAllocationBaseFromWriterInvocation();
  llvm::outs() << "pointer service boundary anchor passed\n";
  return EXIT_SUCCESS;
}
