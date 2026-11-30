#include "OwnershipTestFabric.h"

#include "Synthetic/ShapeWitness.h"

#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Dataflow/IR/DataflowDialect.h"
#include "Frontend/Compilation/OwnershipCandidateGenerator.h"
#include "Frontend/Raising/StructuredRaising.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Parser/Parser.h"

#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace loom::synthetic;

[[noreturn]] void fail(const llvm::Twine &message) {
  llvm::errs() << message << '\n';
  std::exit(EXIT_FAILURE);
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    fail(llvm::toString(value.takeError()));
  return std::move(*value);
}

void verifySourceWitness(
    const loom::frontend::FinalizedStructuredProgramProjection &raised,
    llvm::StringRef source, llvm::StringRef symbol,
    const ShapeWitnessRequest &request, bool shouldMatch) {
  auto callables = take(loom::frontend::resolveDefinedLlvmCallables(
      raised.artifact, {symbol.str()}));
  auto decisions = take(loom::frontend::enumerateSpatialOwnershipDecisionDomain(
      raised.artifact, callables.front()));
  InstanceSourceRange range{source, 1, std::numeric_limits<unsigned>::max()};
  InstanceSource instance{llvm::ArrayRef<InstanceSourceRange>(range)};
  bool finalized = false;
  bool matched = false;
  for (const auto &decision : decisions) {
    auto candidate =
        loom::frontend::materializeStructuredSpatialOwnershipDecision(
            loom::InvocationRuntime::NativeJit, raised.artifact,
            {callables.front()}, decision, builtinOwnershipTestFabric(),
            /*entrySymbol=*/{}, raised.sourceProvenance);
    if (!candidate) {
      llvm::consumeError(candidate.takeError());
      continue;
    }
    auto lowered =
        loom::lowering::lowerStructuredProgramToCanonicalDataflowWithProjection(
            candidate->structuredProgram, {}, {}, candidate->sourceProvenance);
    if (!lowered) {
      llvm::consumeError(lowered.takeError());
      continue;
    }
    const auto &view = lowered->artifact.view();
    auto attributed = take(
        attributeWitnessActors(view, lowered->sourceProvenance, {instance}));
    if (attributed.front().empty())
      fail(llvm::Twine(symbol) + " has no attributed actors");
    finalized = true;
    auto witness = take(findShapeWitness(view, attributed.front(), request));
    matched |= witness.has_value();
  }
  if (!finalized)
    fail(llvm::Twine(symbol) + " did not produce a finalized graph");
  if (matched != shouldMatch)
    fail(llvm::Twine(symbol) + (matched ? " has an invalid shape witness"
                                        : " did not preserve the shape"));
}

void verifyGraphWitnesses() {
  std::string source;
  llvm::raw_string_ostream ir(source);
  ir << R"mlir(
module {
  dataflow.graph private @chain(%ctrl: none, %a: i32, %b: i32) -> i32
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 1, 0, 0>} {
    %x0 = arith.xori %a, %b : i32
)mlir";
  for (unsigned i = 1; i < 64; ++i)
    ir << "    %x" << i << " = arith.xori %x" << i - 1 << ", %b : i32\n";
  ir << R"mlir(
    %ret:2 = dataflow.sync %ctrl, %x63 : (none, i32) -> (none, i32)
    dataflow.graph.return %ret#0, %ret#1 : none, i32
  }
}
)mlir";

  mlir::DialectRegistry registry;
  registry.insert<dataflow::DataflowDialect, mlir::arith::ArithDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  if (!module)
    fail("could not parse SIMD chain");
  auto artifact = take(dataflow::finalizeCanonicalDataflow(module.get()));
  const auto &view = artifact.view();
  std::vector<dataflow::ActorRef> actors;
  for (const auto &actor : view.actors())
    actors.push_back(actor.ref);

  auto xori = *dataflow::findOperationSchema("arith.xori");
  auto maxLanes = take(findShapeWitness(view, actors, SimdBandShape{32, xori}));
  if (!maxLanes || maxLanes->actors.size() != 32)
    fail("SIMD chain must admit the 32 pairwise nonadjacent lanes");
  if (take(findShapeWitness(view, actors, SimdBandShape{33, xori})))
    fail("SIMD chain cannot contain 33 pairwise nonadjacent lanes");

  auto empty = take(findShapeWitness(view, {}, RandomDagShape{}));
  if (!empty || !empty->actors.empty())
    fail("RandomDag must accept an empty attributed set");
  auto requireInvalid = [&](dataflow::ActorRef ref,
                            llvm::StringRef diagnostic) {
    auto invalid =
        findShapeWitness(view, {actors.front(), ref}, RandomDagShape{});
    if (invalid || !llvm::StringRef(llvm::toString(invalid.takeError()))
                        .contains(diagnostic))
      fail(llvm::Twine("RandomDag must reject ") + diagnostic);
  };
  requireInvalid({artifact.identity(),
                  dataflow::ActorId(std::numeric_limits<std::uint64_t>::max())},
                 "entity ID out of range");
  auto foreign = artifact.identity().bytes();
  foreign.front() ^= 1;
  requireInvalid(
      {take(loom::ArtifactIdentity::fromBytes(foreign)), actors.front().entity},
      "foreign-artifact reference");

  std::string cyclicSource;
  llvm::raw_string_ostream cyclicIr(cyclicSource);
  cyclicIr << R"mlir(
module {
  dataflow.graph private @cycle(%ctrl: none, %a: i32, %b: i32) -> i32
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 1, 0, 0>} {
    %c0 = arith.xori %c1, %c1 : i32
    %c1 = arith.xori %c0, %c0 : i32
    %x0 = arith.xori %a, %a : i32
)mlir";
  for (unsigned i = 1; i < 33; ++i)
    cyclicIr << "    %x" << i << " = arith.xori %x" << i - 1
             << ", %x" << i - 1 << " : i32\n";
  cyclicIr << R"mlir(
    %join = arith.xori %c0, %x32 : i32
    %ret:2 = dataflow.sync %ctrl, %b : (none, i32) -> (none, i32)
    dataflow.graph.return %ret#0, %ret#1 : none, i32
  }
}
)mlir";
  auto cyclicModule =
      mlir::parseSourceString<mlir::ModuleOp>(cyclicSource, &context);
  if (!cyclicModule)
    fail("could not parse cyclic reconvergence fixture");
  auto cyclicArtifact =
      take(dataflow::finalizeCanonicalDataflow(cyclicModule.get()));
  std::vector<dataflow::ActorRef> cyclicActors;
  for (const auto &actor : cyclicArtifact.view().actors())
    cyclicActors.push_back(actor.ref);
  if (take(findShapeWitness(cyclicArtifact.view(), cyclicActors,
                            ReconvergentShape{1, 32})))
    fail("disconnected cyclic branches cannot have a common split");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    fail("expected an LLVM IR path");
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  auto module = llvm::parseIRFile(argv[1], diagnostic, context);
  if (!module) {
    diagnostic.print(argv[0], llvm::errs());
    return EXIT_FAILURE;
  }
  auto *compaction = module->getFunction("compaction");
  if (!compaction || !compaction->getSubprogram())
    fail("compaction source locations are missing");
  std::string source = compaction->getSubprogram()->getFilename().str();
  auto raised =
      take(loom::raising::raiseLlvmModuleToStructuredProgramWithProjection(
          std::move(module)));
  verifySourceWitness(raised, source, "compaction", CompactionShape{}, true);
  for (llvm::StringRef symbol :
       {"transformed_arm", "transformed_feedback", "unconditional_increment"})
    verifySourceWitness(raised, source, symbol, CompactionShape{}, false);
  verifySourceWitness(raised, source, "transformed_accumulator",
                      AccumulateShape{}, false);
  verifyGraphWitnesses();
}
