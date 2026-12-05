#include "SpatialRuntimeCounterexampleExactRepairTestSupport.h"

#include "SpatialCandidateSelectionTestSupport.h"
#include "SpatialPathFinderClosureTestSupport.h"
#include "TechMappingCandidateTestSupport.h"
#include "TemporalMappingFabricTestSupport.h"

#include "ADG/Builder.h"
#include "ADG/FuLibrary.h"
#include "Common/ArtifactStore.h"
#include "Config/ResolvedConfig.h"
#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Dataflow/IR/DataflowDialect.h"
#include "Dataflow/IR/DataflowReferenceCodec.h"
#include "Fabric/Artifact/FabricArtifact.h"
#include "Fabric/IR/FabricDialect.h"
#include "Fabric/IR/OperationResourceContract.h"
#include "Fabric/IR/UsePatternValue.h"
#include "Fabric/Identity/FabricPhysicalTiming.h"
#include "Fabric/Identity/FabricRefBytes.h"
#include "Mapping/Artifact/MappingArtifact.h"
#include "Mapping/Artifact/MappingConstraintSet.h"
#include "Mapping/IR/MappingDialect.h"
#include "Mapping/IR/MappingOps.h"
#include "Mapping/Tech/TechMappingConfig.h"
#include "Mapping/Tech/TechMappingGenerator.h"
#include "PnR/MappingObjective.h"
#include "PnR/SpatialActionDomain.h"
#include "PnR/SpatialActionExecutor.h"
#include "PnR/SpatialAnnealingSearch.h"
#include "PnR/SpatialCanonicalSeed.h"
#include "PnR/SpatialExactRepair.h"
#include "PnR/SpatialGlobalRoutingClosure.h"
#include "PnR/SpatialLocalTransferAdoption.h"
#include "PnR/SpatialMappingMaterializer.h"
#include "PnR/SpatialMappingSelectionProjection.h"
#include "PnR/SpatialMappingWarmSeed.h"
#include "PnR/SpatialNetRouter.h"
#include "PnR/SpatialPathFinderRouter.h"
#include "PnR/SpatialPnrGenerator.h"
#include "PnR/SpatialPnrProblem.h"
#include "PnR/SpatialRouteCostState.h"

#include "SpatialBindingRelationModel.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace loom::test {
namespace {

[[noreturn]] void fail(const llvm::Twine &message) {
  llvm::errs() << "spatial runtime-counterexample exact repair test: "
               << message << '\n';
  std::exit(1);
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    fail(llvm::toString(value.takeError()));
  return std::move(*value);
}

void requireSuccess(llvm::Error error) {
  if (error)
    fail(llvm::toString(std::move(error)));
}

class ExactRepairTemporaryDirectory final {
public:
  ExactRepairTemporaryDirectory() {
    llvm::SmallString<128> path;
    if (std::error_code error = llvm::sys::fs::createUniqueDirectory(
            "loom-spatial-runtime-exact-repair", path))
      fail("cannot create exact-repair ArtifactStore directory: " +
           error.message());
    path_ = path.str().str();
  }

  ~ExactRepairTemporaryDirectory() {
    if (std::error_code error = llvm::sys::fs::remove_directories(path_))
      llvm::errs() << "cannot remove exact-repair test directory: "
                   << error.message() << '\n';
  }

  llvm::StringRef path() const { return path_; }

private:
  std::string path_;
};

mlir::MLIRContext makeExactRepairContext() {
  mlir::DialectRegistry registry;
  registry.insert<::dataflow::DataflowDialect, ::mapping::MappingDialect,
                  ::fabric::FabricDialect, mlir::arith::ArithDialect,
                  mlir::DLTIDialect, mlir::func::FuncDialect,
                  mlir::LLVM::LLVMDialect, mlir::memref::MemRefDialect>();
  return mlir::MLIRContext(registry, mlir::MLIRContext::Threading::DISABLED);
}

dataflow::CanonicalDataflowArtifact
buildRegisterFifoDataflow(mlir::MLIRContext &context) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @chain(%start: none, %lhs: i32, %rhs: i32) -> i32
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 1, 0, 0>} {
    %sum = arith.addi %lhs, %rhs : i32
    %retired:2 = dataflow.sync %start, %sum
        : (none, i32) -> (none, i32)
    dataflow.graph.return values(%retired#1 : i32) streams() memories()
        complete(%retired#0 : none)
  }
  dataflow.thread private @worker domain(#dataflow.thread_domain<dense>)(
      %lhs: i32, %rhs: i32) ctrl (%ctrl: none) {
    %result, %done = dataflow.graph.launch @chain deps(%ctrl)
        values(%lhs, %rhs) stream_inputs() memories() stream_outputs()
        : (none, i32, i32) -> (i32, none)
    dataflow.thread.yield %done : none
  }
  func.func private @host() {
    %lhs = arith.constant 7 : i32
    %rhs = arith.constant 11 : i32
    %thread = dataflow.thread.launch @worker(%lhs, %rhs)
        : (i32, i32) -> !dataflow.thread_token
    return
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse register-FIFO Dataflow fixture");
  return take(dataflow::finalizeCanonicalDataflow(*module));
}

/// A chain of adds retired through the token-sync FU. Two adds on the
/// fixture's single ALU would pair through that FU's own register FIFO, which
/// closes a combinational ready cycle by itself; three adds on two ALUs admit
/// two individually acyclic pairings whose union closes a cycle through both.
dataflow::CanonicalDataflowArtifact
buildChainedAddDataflow(mlir::MLIRContext &context, std::size_t addCount) {
  std::string body = "    %sum0 = arith.addi %lhs, %rhs : i32\n";
  for (std::size_t add = 1; add < addCount; ++add)
    body += "    %sum" + std::to_string(add) + " = arith.addi %sum" +
            std::to_string(add - 1) + ", %rhs : i32\n";
  const std::string source = R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @chain(%start: none, %lhs: i32, %rhs: i32) -> i32
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 1, 0, 0>} {
)mlir" + body +
                             "    %retired:2 = dataflow.sync %start, %sum" +
                             std::to_string(addCount - 1) + R"mlir(
        : (none, i32) -> (none, i32)
    dataflow.graph.return values(%retired#1 : i32) streams() memories()
        complete(%retired#0 : none)
  }
  dataflow.thread private @worker domain(#dataflow.thread_domain<dense>)(
      %lhs: i32, %rhs: i32) ctrl (%ctrl: none) {
    %result, %done = dataflow.graph.launch @chain deps(%ctrl)
        values(%lhs, %rhs) stream_inputs() memories() stream_outputs()
        : (none, i32, i32) -> (i32, none)
    dataflow.thread.yield %done : none
  }
  func.func private @host() {
    %lhs = arith.constant 7 : i32
    %rhs = arith.constant 11 : i32
    %thread = dataflow.thread.launch @worker(%lhs, %rhs)
        : (i32, i32) -> !dataflow.thread_token
    return
  }
}
)mlir";
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  if (!module)
    fail("cannot parse chained-add register-FIFO Dataflow fixture");
  return take(dataflow::finalizeCanonicalDataflow(*module));
}

fabric::FinalizedFabricRoot buildRegisterFifoFabric(
    const ArtifactStore &store, bool feedbackBypassable = true,
    std::size_t aluCount = 1, std::uint32_t residentContexts = 3,
    bool externalFeedback = true, bool fullFeedback = false) {
  using namespace adg;

  const PortType bits128 = take(PortType::bits(128));
  const PortType tagged128 = take(PortType::taggedBits(128, 4));
  const std::vector<PortType> moduleTypes(4, tagged128);
  DesignBuilder builder(store);
  auto spatial = take(builder.createSpatialCore("runtime-exact-register-fifo",
                                                moduleTypes, moduleTypes));
  std::vector<SpatialValue> peInputs;
  peInputs.reserve(moduleTypes.size());
  std::vector<SpatialBackedge> feedback;
  feedback.reserve(moduleTypes.size());
  if (fullFeedback) {
    std::vector<SpatialValue> switchInputs;
    for (std::size_t input = 0; input < moduleTypes.size(); ++input)
      switchInputs.push_back(take(spatial.input(input)));
    for (std::size_t input = 0; input < moduleTypes.size(); ++input) {
      feedback.push_back(take(spatial.createBackedge(tagged128)));
      switchInputs.push_back(feedback.back().value());
    }
    const std::vector<std::vector<std::uint32_t>> connected(
        moduleTypes.size(), {0, 1, 2, 3, 4, 5, 6, 7});
    const auto selected = take(spatial.addSwitch(
        switchInputs,
        SwitchSpec::temporal(
            std::vector<PortType>(switchInputs.size(), tagged128), moduleTypes,
            connected, 12,
            ::fabric::TemporalSwitchFixedPriority{{0, 1, 2, 3, 4, 5, 6, 7}})));
    peInputs.assign(selected.values().begin(), selected.values().end());
  }
  for (std::size_t input = 0; !fullFeedback && input < moduleTypes.size();
       ++input) {
    if (!externalFeedback) {
      peInputs.push_back(take(spatial.input(input)));
      continue;
    }
    auto backedge = take(spatial.createBackedge(tagged128));
    auto selected = take(spatial.addSwitch(
        {take(spatial.input(input)), backedge.value()},
        SwitchSpec::temporal({tagged128, tagged128}, {tagged128}, {{0, 1}}, 2,
                             ::fabric::TemporalSwitchFixedPriority{{0, 1}})));
    peInputs.push_back(selected.front());
    feedback.push_back(std::move(backedge));
  }
  auto pe = take(spatial.addPe(
      peInputs,
      PeSpec::temporal(
          std::vector<PortType>(4, bits128), moduleTypes,
          TemporalPeParameters{residentContexts,
                               FuConfigurationMode::PerInstruction,
                               ::fabric::OperandBufferMode::PerInstruction, 2,
                               TemporalRegisterFifoParameters{2, 2, 2}})));
  std::vector<PeValue> fuInputs;
  fuInputs.reserve(moduleTypes.size());
  for (std::size_t input = 0; input < moduleTypes.size(); ++input)
    fuInputs.push_back(take(pe.input(input)));
  for (std::size_t alu = 0; alu < aluCount; ++alu)
    requireSuccess(addCoreAluFu(
        pe, llvm::ArrayRef<PeValue>(fuInputs).take_front(3),
        ::fabric::ResolvedIndexWidthSet::get(
            {::fabric::ResolvedIndexWidth::I64})));
  addTokenSyncFu(pe, fuInputs, bits128,
                 ::fabric::oneCycleElasticOperationResourceContract());
  requireSuccess(pe.close());
  std::vector<SpatialValue> outputs;
  outputs.reserve(moduleTypes.size());
  for (std::size_t output = 0; output < moduleTypes.size(); ++output) {
    if (!externalFeedback) {
      outputs.push_back(take(pe.output(output)));
      continue;
    }
    auto fanout = take(spatial.addSwitch(
        {take(pe.output(output))},
        SwitchSpec::temporal({tagged128}, {tagged128, tagged128}, {{0}, {0}}, 2,
                             std::nullopt)));
    SpatialValue buffered =
        take(spatial.addFifo(fanout[0],
                             FifoSpec{tagged128, 2, feedbackBypassable,
                                      std::nullopt}))
            .value();
    requireSuccess(
        spatial.resolveBackedge(std::move(feedback[output]), buffered));
    outputs.push_back(fanout[1]);
  }
  requireSuccess(spatial.close(outputs));
  auto design = take(std::move(builder).finalize());
  if (design.roots().size() != 1)
    fail("register-FIFO Fabric fixture did not publish one root");
  return design.roots().front();
}

bool mappingRejected(
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const mapping::TechMappingView &techMapping,
    const fabric::FabricArtifactView &fabric,
    const mapping::SpatialMappingConstraintSetView &constraints,
    const mapping::SpatialMappingView &candidateMapping) {
  bool rejected = false;
  llvm::handleAllErrors(
      mapping::admitSpatialMappingConstraints(dataflow, techMapping, fabric,
                                              constraints, candidateMapping),
      [&](const mapping::SpatialMappingConstraintRejection &) {
        rejected = true;
      },
      [&](const llvm::ErrorInfoBase &error) { fail(error.message()); });
  return rejected;
}

using FrozenProblemFactory =
    std::function<llvm::Expected<pnr::FrozenSpatialPnrProblemHandle>(
        const mapping::SpatialMappingConstraintSetView &)>;

struct RepairEnvironment final {
  const ::dataflow::CanonicalDataflowProgramView &dataflow;
  const mapping::TechMappingView &techMapping;
  const fabric::FabricArtifactView &fabric;
  const mapping::FinalizedSpatialMappingConstraintSet &parentConstraints;
  const mapping::FinalizedSpatialMapping &parentMapping;
  const pnr::ResolvedPnrConfigView &pnrConfig;
  const ArtifactStore &store;
  FrozenProblemFactory freeze;
};

struct RepairedMapping final {
  mapping::FinalizedSpatialMapping mapping;
  pnr::SpatialExactRepairResult repair;
};

bool exactRepairResultsEqual(const pnr::SpatialExactRepairResult &lhs,
                             const pnr::SpatialExactRepairResult &rhs) {
  return lhs.kind == rhs.kind && lhs.regionDecisions == rhs.regionDecisions &&
         lhs.logicalSolverCalls == rhs.logicalSolverCalls &&
         lhs.actionCount == rhs.actionCount &&
         lhs.endpointExpansions == rhs.endpointExpansions &&
         lhs.routeExpansions == rhs.routeExpansions &&
         lhs.fallbackReplayExpansions == rhs.fallbackReplayExpansions &&
         lhs.keptFallbackAtRouteExpansionLimit ==
             rhs.keptFallbackAtRouteExpansionLimit &&
         lhs.negotiationIterations == rhs.negotiationIterations &&
         lhs.detail == rhs.detail;
}

llvm::Expected<bool>
parentSelectionsHold(const mapping::SpatialMappingView &parent,
                     const pnr::SpatialCandidateState &candidate) {
  std::vector<const pnr::RouteTreeState *> routes;
  std::vector<llvm::ArrayRef<std::optional<llvm::APInt>>> tags;
  const auto logicalNets = candidate.problem().transfers().logicalNets();
  routes.reserve(logicalNets.size());
  tags.reserve(logicalNets.size());
  for (pnr::PnrIndex logicalNet = 0; logicalNet < logicalNets.size();
       ++logicalNet) {
    routes.push_back(&candidate.routeTree(logicalNet));
    tags.push_back(candidate.tagValues(logicalNet));
  }
  return pnr::spatialMappingSelectionEqualsCandidate(parent, candidate, routes,
                                                     tags);
}

mapping::FinalizedSpatialMappingConstraintSet
finalizeNoGood(const RepairEnvironment &environment,
               llvm::ArrayRef<mapping::SpatialNoGoodLiteral> literals) {
  return take(mapping::finalizeSpatialRuntimeCounterexampleConstraintSet(
      environment.parentConstraints.reference(), literals, environment.store));
}

RepairedMapping
repairOnce(llvm::StringRef name, const RepairEnvironment &environment,
           const mapping::FinalizedSpatialMappingConstraintSet &constraints) {
  auto problem = take(environment.freeze(constraints.view()));
  auto warm = take(pnr::projectFinalizedSpatialMappingWarmSeed(
      environment.parentMapping, problem));
  if (warm.parentMappingIdentity() !=
      environment.parentMapping.reference().artifact)
    fail(name + ": warm seed lost its exact parent identity");
  auto candidate = take(warm.materializeCandidate());
  requireSuccess(candidate->verify());
  if (candidate->runtimeCounterexampleViolation() != 1 ||
      !candidate->firstRuntimeCounterexampleViolation())
    fail(name + ": warm parent did not expose one exact no-good witness");
  if (!take(parentSelectionsHold(environment.parentMapping.view(), *candidate)))
    fail(name + ": warm parent changed a persistent Mapping selection");
  if (candidate->atomicCapacityOveruse() != 0 ||
      candidate->unroutedObligationCount() != 0 ||
      candidate->routeCapacityOveruse() != 0 ||
      candidate->tagResidentCapacityOveruse() != 0 ||
      candidate->tagUnassignedCount() != 0 ||
      candidate->tagConflictCount() != 0 ||
      candidate->hardProgressViolation() != 0)
    fail(name + ": warm parent contains an unrelated hard violation");

  const pnr::PnrIndex clause =
      *candidate->firstRuntimeCounterexampleViolation();
  pnr::SpatialExactRepairScratch exactRepair;
  pnr::DeterministicPnrRandomStream stream =
      pnr::DeterministicPnrRandomStream::create(
          problem->config().policy().determinism.masterSeed, 0,
          pnr::PnrRandomStreamPurpose::ExactRepair);
  const pnr::SpatialExactRepairResult repaired = take(exactRepair.repair(
      *candidate, 0,
      problem->config().policy().search.exactRepair.maxSolverCalls,
      problem->config().policy().search.exactRepair.maxRouteExpansions, stream,
      {}, clause));
  if (repaired.kind != pnr::SpatialExactRepairResultKind::Repaired ||
      repaired.actionCount == 0)
    fail(name + ": exact repair did not commit a finite literal breaker " +
         llvm::Twine(static_cast<std::uint32_t>(repaired.kind)) +
         " (solver calls " + llvm::Twine(repaired.solverCalls) + ", actions " +
         llvm::Twine(repaired.actionCount) + "): " + repaired.detail);
  if (candidate->runtimeCounterexampleViolation() != 0 ||
      candidate->firstRuntimeCounterexampleViolation())
    fail(name + ": committed repair retained its primary no-good witness");
  const auto stale = take(exactRepair.repair(
      *candidate, 0,
      problem->config().policy().search.exactRepair.maxSolverCalls,
      problem->config().policy().search.exactRepair.maxRouteExpansions, stream,
      {}, clause));
  if (stale.kind != pnr::SpatialExactRepairResultKind::ProofNotEstablished ||
      stale.logicalSolverCalls != 0 || stale.solverCalls != 0 ||
      stale.actionCount != 0)
    fail(name + ": an inactive exact no-good admitted a repair");
  if (take(parentSelectionsHold(environment.parentMapping.view(), *candidate)))
    fail(name + ": repaired candidate is a semantic no-op");
  requireSuccess(candidate->verify());

  std::array<std::uint64_t, pnr::spatialPnrWorkKindCount> planned{}, consumed{};
  std::array<pnr::SpatialPnrWorkCounterRef, pnr::spatialPnrWorkKindCount>
      counters{};
  for (std::size_t kind = 0; kind < counters.size(); ++kind)
    counters[kind] = {&planned[kind], &consumed[kind]};
  pnr::SpatialGlobalRoutingClosureScratch finalClosure;
  requireSuccess(
      finalClosure.run(*candidate, pnr::SpatialPnrWorkLedgerView(counters)));
  if (planned[static_cast<unsigned>(
          pnr::SpatialPnrWorkKind::EndpointExpansion)] != 0 ||
      planned[static_cast<unsigned>(
          pnr::SpatialPnrWorkKind::NegotiationIteration)] != 0)
    fail(name + ": final global closure searched after a completed repair");

  auto finalized = take(pnr::finalizeSpatialMappingCandidate(
      *candidate, environment.dataflow, environment.techMapping,
      environment.fabric, constraints.view(), environment.store));
  if (finalized.reference() == environment.parentMapping.reference())
    fail(name + ": repaired candidate republished its exact parent");
  requireSuccess(mapping::admitSpatialMappingConstraints(
      environment.dataflow, environment.techMapping, environment.fabric,
      constraints.view(), finalized.view()));
  return {std::move(finalized), repaired};
}

RepairedMapping repairDeterministically(
    llvm::StringRef name, const RepairEnvironment &environment,
    llvm::ArrayRef<mapping::SpatialNoGoodLiteral> literals) {
  const auto constraints = finalizeNoGood(environment, literals);
  if (!mappingRejected(environment.dataflow, environment.techMapping,
                       environment.fabric, constraints.view(),
                       environment.parentMapping.view()))
    fail(name + ": no-good does not reject the exact parent Mapping");
  RepairedMapping first = repairOnce(name, environment, constraints);
  const RepairedMapping repeated =
      repairOnce((name + ".replay").str(), environment, constraints);
  if (first.mapping.reference() != repeated.mapping.reference() ||
      !exactRepairResultsEqual(first.repair, repeated.repair))
    fail(
        name + ": repeated warm repair changed its result or child Mapping " +
        "(mapping equal " +
        llvm::Twine(first.mapping.reference() == repeated.mapping.reference()) +
        ", first kind " +
        llvm::Twine(static_cast<std::uint32_t>(first.repair.kind)) +
        ", repeated kind " +
        llvm::Twine(static_cast<std::uint32_t>(repeated.repair.kind)) +
        ", first region " + llvm::Twine(first.repair.regionDecisions) +
        ", repeated region " + llvm::Twine(repeated.repair.regionDecisions) +
        ", first logical solver calls " +
        llvm::Twine(first.repair.logicalSolverCalls) +
        ", repeated logical solver calls " +
        llvm::Twine(repeated.repair.logicalSolverCalls) + ", first actions " +
        llvm::Twine(first.repair.actionCount) + ", repeated actions " +
        llvm::Twine(repeated.repair.actionCount) +
        ", first endpoint expansions " +
        llvm::Twine(first.repair.endpointExpansions) +
        ", repeated endpoint expansions " +
        llvm::Twine(repeated.repair.endpointExpansions) +
        ", first negotiation iterations " +
        llvm::Twine(first.repair.negotiationIterations) +
        ", repeated negotiation iterations " +
        llvm::Twine(repeated.repair.negotiationIterations) + ")");
  return first;
}

void requireBudgetRollback(
    llvm::StringRef name, const RepairEnvironment &environment,
    llvm::ArrayRef<mapping::SpatialNoGoodLiteral> literals) {
  const auto constraints = finalizeNoGood(environment, literals);
  auto problem = take(environment.freeze(constraints.view()));
  auto warm = take(pnr::projectFinalizedSpatialMappingWarmSeed(
      environment.parentMapping, problem));
  auto candidate = take(warm.materializeCandidate());
  if (candidate->runtimeCounterexampleViolation() != 1)
    fail(name + ": rollback fixture has no live no-good witness");
  const pnr::PnrIndex clause =
      *candidate->firstRuntimeCounterexampleViolation();
  pnr::SpatialExactRepairScratch exactRepair;
  pnr::DeterministicPnrRandomStream stream =
      pnr::DeterministicPnrRandomStream::create(
          problem->config().policy().determinism.masterSeed, 0,
          pnr::PnrRandomStreamPurpose::ExactRepair);
  const auto outcome = take(exactRepair.repair(
      *candidate, 0, 1,
      problem->config().policy().search.exactRepair.maxRouteExpansions, stream,
      {}, clause));
  if (outcome.kind !=
          pnr::SpatialExactRepairResultKind::UnknownBudgetExhausted ||
      outcome.logicalSolverCalls != 1)
    fail(name + ": one-call breaker budget returned the wrong typed outcome");
  if (candidate->runtimeCounterexampleViolation() != 1 ||
      !take(parentSelectionsHold(environment.parentMapping.view(), *candidate)))
    fail(name + ": exhausted repair did not restore the exact warm parent");
  requireSuccess(candidate->verify());
}

bool literalHolds(const RepairEnvironment &environment,
                  const mapping::SpatialNoGoodLiteral &literal,
                  const mapping::SpatialMappingView &candidate) {
  const auto singleton = finalizeNoGood(environment, {literal});
  return mappingRejected(environment.dataflow, environment.techMapping,
                         environment.fabric, singleton.view(), candidate);
}

pnr::PnrIndex logicalNetOrdinal(
    const pnr::FrozenSpatialPnrProblem &problem,
    const ::dataflow::CanonicalGraphProducerEndpointRef &producer) {
  const auto nets = problem.transfers().logicalNets();
  const auto found =
      llvm::find_if(nets, [&](const pnr::FrozenSpatialLogicalNet &net) {
        return net.producer == producer;
      });
  if (found == nets.end())
    fail("parent RouteTree producer has no frozen logical net");
  return static_cast<pnr::PnrIndex>(found - nets.begin());
}

llvm::ArrayRef<pnr::PnrIndex>
terminalChoices(const pnr::FrozenSpatialPnrProblem &problem,
                pnr::FrozenSpatialTerminalBinding binding) {
  if (binding.kind == pnr::FrozenSpatialTerminalBindingKind::PortDemand)
    return problem.bindingRelations().portAttachmentChoices(binding.index);
  return problem.bindingRelations().graphBoundaryAttachmentChoices(
      binding.index);
}

bool terminalHasAlternative(
    const pnr::FrozenSpatialPnrProblem &problem,
    pnr::FrozenSpatialTerminalBinding binding,
    const fabric::FabricTransportEndpointRef &selected,
    const std::optional<fabric::FabricPhysicalTraversalRef> &excludedLocal =
        std::nullopt) {
  const auto options = problem.ports().attachmentOptions();
  const auto endpoints = problem.routing().routingEndpoints();
  const auto traversals = problem.routing().traversals();
  for (pnr::PnrIndex choice : terminalChoices(problem, binding)) {
    if (choice >= options.size())
      fail("terminal attachment choice is out of range");
    const auto &option = options[choice];
    if (option.endpoint >= endpoints.size() ||
        (option.localTraversal && *option.localTraversal >= traversals.size()))
      fail("terminal attachment option names a foreign route element");
    if (excludedLocal && option.localTraversal &&
        traversals[*option.localTraversal].reference == *excludedLocal)
      continue;
    if (endpoints[option.endpoint].reference != selected || excludedLocal)
      return true;
  }
  return false;
}

struct AttachmentAnchor final {
  mapping::SpatialTransferAttachmentEqualsLiteral literal;
  pnr::PnrIndex logicalNet = 0;
  pnr::FrozenSpatialTerminalBinding binding;
};

std::optional<AttachmentAnchor>
findAttachmentAnchor(const mapping::SpatialMappingView &mappingView,
                     const pnr::FrozenSpatialPnrProblem &problem,
                     pnr::FrozenSpatialTerminalBindingKind bindingKind,
                     bool source) {
  const auto &transfers = problem.transfers();
  for (const auto &route : mappingView.routeTrees()) {
    const pnr::PnrIndex logicalNet =
        logicalNetOrdinal(problem, route.logicalNet);
    if (source) {
      const auto binding = transfers.logicalNetSourceBindings()[logicalNet];
      if (binding.kind != bindingKind ||
          !terminalHasAlternative(problem, binding, route.rootEndpoint))
        continue;
      return AttachmentAnchor{{mapping::SpatialConstraintTransferTerminal{
                                   route.logicalNet, std::nullopt},
                               route.rootEndpoint},
                              logicalNet,
                              binding};
    }
    const auto &net = transfers.logicalNets()[logicalNet];
    for (const auto &sink : route.sinks) {
      const auto frozenSinks =
          transfers.logicalNetSinks().slice(net.sinkOffset, net.sinkCount);
      const auto found = llvm::find(frozenSinks, sink.sink);
      if (found == frozenSinks.end() || sink.nodeOrdinal >= route.nodes.size())
        fail("parent RouteTree sink is absent from its frozen logical net");
      const auto localSink =
          static_cast<pnr::PnrIndex>(found - frozenSinks.begin());
      const auto binding =
          transfers.logicalNetSinkBindings()[net.sinkOffset + localSink];
      const auto &endpoint = route.nodes[sink.nodeOrdinal].endpoint;
      if (binding.kind != bindingKind ||
          !terminalHasAlternative(problem, binding, endpoint))
        continue;
      return AttachmentAnchor{{mapping::SpatialConstraintTransferTerminal{
                                   route.logicalNet, sink.sink},
                               endpoint},
                              logicalNet,
                              binding};
    }
  }
  return std::nullopt;
}

struct TraversalAnchor final {
  mapping::SpatialNetUsesTraversalLiteral literal;
  enum class Position : std::uint8_t { SourceLocal, Internal, SinkLocal };
  Position position = Position::Internal;
};

std::optional<TraversalAnchor>
findTraversalAnchor(const mapping::SpatialMappingView &mappingView,
                    TraversalAnchor::Position position, bool sinkQualified) {
  for (const auto &route : mappingView.routeTrees()) {
    if (position == TraversalAnchor::Position::SourceLocal &&
        route.localTraversal) {
      std::optional<::dataflow::CanonicalGraphConsumerEndpointRef> sink;
      if (sinkQualified) {
        if (route.sinks.empty())
          continue;
        sink = route.sinks.front().sink;
      }
      return TraversalAnchor{{route.logicalNet, sink, *route.localTraversal},
                             position};
    }
    if (position == TraversalAnchor::Position::SinkLocal) {
      for (const auto &sink : route.sinks)
        if (sink.localTraversal)
          return TraversalAnchor{
              {route.logicalNet, sink.sink, *sink.localTraversal}, position};
      continue;
    }
    if (position != TraversalAnchor::Position::Internal)
      continue;
    for (const auto &node : route.nodes) {
      if (!node.incomingTraversal)
        continue;
      std::optional<::dataflow::CanonicalGraphConsumerEndpointRef> sink;
      if (sinkQualified) {
        const auto selected = llvm::find_if(
            route.sinks, [&](const mapping::SpatialRouteSinkView &candidate) {
              if (candidate.nodeOrdinal >= route.nodes.size())
                return false;
              for (std::optional<std::uint64_t> cursor = candidate.nodeOrdinal;
                   cursor; cursor = route.nodes[*cursor].parentOrdinal)
                if (*cursor == node.ordinal)
                  return true;
              return false;
            });
        if (selected == route.sinks.end())
          continue;
        sink = selected->sink;
      }
      return TraversalAnchor{{route.logicalNet, sink, *node.incomingTraversal},
                             position};
    }
  }
  return std::nullopt;
}

mapping::SpatialNetTagEqualsLiteral
findTagAnchor(const mapping::SpatialMappingView &mapping) {
  for (const auto &segment : mapping.physicalTagSegments()) {
    if (segment.routeTreeOrdinal >= mapping.routeTrees().size() ||
        segment.resourceUseOrdinal >= mapping.resourceUses().size())
      fail("parent Physical Tag segment has a foreign owner");
    const auto &assignments =
        mapping.resourceUses()[segment.resourceUseOrdinal].sharingAssignments;
    if (assignments.size() != 1)
      continue;
    const auto *tag =
        std::get_if<::fabric::PhysicalTagPatternValue>(&assignments.front());
    if (!tag)
      continue;
    return {mapping.routeTrees()[segment.routeTreeOrdinal].logicalNet,
            segment.segmentOrdinal, tag->value};
  }
  fail("tagged parent Mapping has no exact route-local Physical Tag");
}

void requireLiteralBroken(llvm::StringRef name,
                          const RepairEnvironment &environment,
                          const mapping::SpatialNoGoodLiteral &literal,
                          const mapping::SpatialMappingView &child) {
  if (literalHolds(environment, literal, child))
    fail(name + ": repaired child retained the selected literal");
}

void exerciseAttachmentCases(const RepairEnvironment &environment,
                             const pnr::FrozenSpatialPnrProblem &problem) {
  struct Case final {
    pnr::FrozenSpatialTerminalBindingKind kind;
    bool source;
    llvm::StringLiteral name;
  };
  const Case cases[] = {
      {pnr::FrozenSpatialTerminalBindingKind::PortDemand, true,
       "attachment.source.port"},
      {pnr::FrozenSpatialTerminalBindingKind::GraphBoundary, true,
       "attachment.source.boundary"},
      {pnr::FrozenSpatialTerminalBindingKind::PortDemand, false,
       "attachment.sink.port"},
      {pnr::FrozenSpatialTerminalBindingKind::GraphBoundary, false,
       "attachment.sink.boundary"},
  };
  std::vector<std::pair<const Case *, AttachmentAnchor>> anchors;
  anchors.reserve(std::size(cases));
  for (const Case &testCase : cases) {
    auto anchor = findAttachmentAnchor(environment.parentMapping.view(),
                                       problem, testCase.kind, testCase.source);
    if (!anchor)
      fail(testCase.name +
           ": real parent fixture has no alternate exact terminal choice");
    anchors.emplace_back(&testCase, std::move(*anchor));
  }
  const auto rollback = llvm::find_if(anchors, [&](const auto &entry) {
    const auto domains = problem.localTransfers().domains();
    return entry.second.logicalNet < domains.size() &&
           domains[entry.second.logicalNet].optionCount == 0;
  });
  if (rollback == anchors.end())
    fail("attachment rollback fixture has no net without a local bypass");
  requireBudgetRollback(
      "attachment.rollback", environment,
      {mapping::SpatialNoGoodLiteral{rollback->second.literal}});

  for (const auto &[testCase, anchor] : anchors) {
    const mapping::SpatialNoGoodLiteral literal = anchor.literal;
    const RepairedMapping child =
        repairDeterministically(testCase->name, environment, {literal});
    requireLiteralBroken(testCase->name, environment, literal,
                         child.mapping.view());
  }
}

void exerciseTraversalCase(llvm::StringRef name,
                           const RepairEnvironment &environment,
                           const TraversalAnchor &anchor) {
  const mapping::SpatialNoGoodLiteral literal = anchor.literal;
  const RepairedMapping child =
      repairDeterministically(name, environment, {literal});
  requireLiteralBroken(name, environment, literal, child.mapping.view());
}

} // namespace

void exerciseSpatialRuntimeCounterexampleExactRepair(
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const mapping::TechMappingView &techMapping,
    const fabric::FabricArtifactView &fabric,
    const mapping::FinalizedSpatialMappingConstraintSet &parentConstraints,
    const mapping::FinalizedSpatialMapping &parentMapping,
    const fabric::FabricPhysicalTimingProfileView &physicalTiming,
    const pnr::ResolvedPnrConfigView &pnrConfig, const ArtifactStore &store) {
  const RepairEnvironment environment{
      dataflow,
      techMapping,
      fabric,
      parentConstraints,
      parentMapping,
      pnrConfig,
      store,
      [&](const mapping::SpatialMappingConstraintSetView &constraints) {
        return pnr::freezeSpatialPnrProblem(dataflow, techMapping, fabric,
                                            physicalTiming, pnrConfig,
                                            constraints);
      }};
  const auto baseProblem = take(environment.freeze(parentConstraints.view()));
  exerciseAttachmentCases(environment, *baseProblem);

  auto wholeTree = findTraversalAnchor(
      parentMapping.view(), TraversalAnchor::Position::Internal, false);
  if (!wholeTree)
    wholeTree = findTraversalAnchor(
        parentMapping.view(), TraversalAnchor::Position::SourceLocal, false);
  if (!wholeTree)
    wholeTree = findTraversalAnchor(
        parentMapping.view(), TraversalAnchor::Position::SinkLocal, false);
  if (!wholeTree)
    fail("traversal.whole-tree: real parent has no selected traversal");
  exerciseTraversalCase("traversal.whole-tree", environment, *wholeTree);

  ResolvedConfig sequentialResolved = buildSpatialPnrTestResolvedConfig();
  auto &sequentialSearch = sequentialResolved.dse.spatialPnr.search;
  sequentialSearch.exactRepair = pnrConfig.policy().search.exactRepair;
  auto &slot = std::get<ResolvedSpatialPnrAnnealingSearch>(
      std::get<ResolvedSpatialPnrSlotSearch>(sequentialSearch.searchMode));
  slot.options = ResolvedSpatialAnnealingOptions{
      SpatialGreedyPlacement{}, SpatialMovementAnnealing{std::nullopt},
      SpatialSequentialRouting{}};
  const auto sequentialConfig =
      take(pnr::projectResolvedSpatialPnrConfigView(sequentialResolved));
  const RepairEnvironment sequential{
      dataflow,
      techMapping,
      fabric,
      parentConstraints,
      parentMapping,
      sequentialConfig,
      store,
      [&](const mapping::SpatialMappingConstraintSetView &constraints) {
        return pnr::freezeSpatialPnrProblem(dataflow, techMapping, fabric,
                                            physicalTiming, sequentialConfig,
                                            constraints);
      }};
  exerciseTraversalCase("traversal.sequential-final-closure", sequential,
                        *wholeTree);

  auto source = findAttachmentAnchor(
      parentMapping.view(), *baseProblem,
      pnr::FrozenSpatialTerminalBindingKind::GraphBoundary, true);
  auto sink = findAttachmentAnchor(
      parentMapping.view(), *baseProblem,
      pnr::FrozenSpatialTerminalBindingKind::PortDemand, false);
  if (!source || !sink)
    fail("mixed clause has no source and sink attachment anchors");
  const mapping::SpatialNoGoodLiteral traversal = wholeTree->literal;
  const mapping::SpatialNoGoodLiteral sourceAttachment = source->literal;
  const mapping::SpatialNoGoodLiteral sinkAttachment = sink->literal;
  const mapping::SpatialNoGoodLiteral exactParent =
      mapping::SpatialMappingIdentityEqualsLiteral{parentMapping.reference(),
                                                   nullptr};
  const RepairedMapping mixed = repairDeterministically(
      "mixed.traversal-attachment", environment,
      {traversal, sourceAttachment, sinkAttachment, exactParent});
  if (literalHolds(environment, traversal, mixed.mapping.view()) &&
      literalHolds(environment, sourceAttachment, mixed.mapping.view()) &&
      literalHolds(environment, sinkAttachment, mixed.mapping.view()) &&
      literalHolds(environment, exactParent, mixed.mapping.view()))
    fail("mixed clause repair did not break any exact literal");
}

void exerciseSpatialTaggedRuntimeCounterexampleExactRepair(
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const mapping::TechMappingView &techMapping,
    const fabric::FabricArtifactView &fabric,
    const mapping::FinalizedSpatialMappingConstraintSet &parentConstraints,
    const mapping::FinalizedSpatialMapping &parentMapping,
    const pnr::ResolvedPnrConfigView &pnrConfig, const ArtifactStore &store) {
  const RepairEnvironment environment{
      dataflow,
      techMapping,
      fabric,
      parentConstraints,
      parentMapping,
      pnrConfig,
      store,
      [&](const mapping::SpatialMappingConstraintSetView &constraints) {
        return pnr::freezeSpatialPnrProblem(dataflow, techMapping, fabric,
                                            pnrConfig, constraints);
      }};

  const mapping::SpatialNoGoodLiteral tag = findTagAnchor(parentMapping.view());
  const RepairedMapping tagChild =
      repairDeterministically("tag.route-local", environment, {tag});
  requireLiteralBroken("tag.route-local", environment, tag,
                       tagChild.mapping.view());

  const auto sourceLocal = findTraversalAnchor(
      parentMapping.view(), TraversalAnchor::Position::SourceLocal, false);
  const auto sinkLocal = findTraversalAnchor(
      parentMapping.view(), TraversalAnchor::Position::SinkLocal, true);
  const auto branch = findTraversalAnchor(
      parentMapping.view(), TraversalAnchor::Position::Internal, true);
  if (!sourceLocal || !sinkLocal || !branch)
    fail("tagged parent does not expose source-local, sink-local, and "
         "sink-qualified traversal positions");
  exerciseTraversalCase("traversal.source-local", environment, *sourceLocal);
  exerciseTraversalCase("traversal.sink-local", environment, *sinkLocal);
  exerciseTraversalCase("traversal.sink-qualified", environment, *branch);

  const mapping::SpatialNoGoodLiteral traversal = branch->literal;
  const mapping::SpatialNoGoodLiteral exactParent =
      mapping::SpatialMappingIdentityEqualsLiteral{parentMapping.reference(),
                                                   nullptr};
  const RepairedMapping mixed = repairDeterministically(
      "mixed.traversal-tag", environment, {traversal, tag, exactParent});
  if (literalHolds(environment, traversal, mixed.mapping.view()) &&
      literalHolds(environment, tag, mixed.mapping.view()) &&
      literalHolds(environment, exactParent, mixed.mapping.view()))
    fail("mixed traversal/tag repair retained every exact literal");
}

struct ChainedAddProblem final {
  dataflow::CanonicalDataflowArtifact dataflow;
  mapping::FinalizedTechMapping tech;
  mapping::FinalizedSpatialMappingConstraintSet constraints;
  pnr::FrozenSpatialPnrProblemHandle problem;
};

ChainedAddProblem freezeChainedAddProblem(
    ArtifactStore &store, mlir::MLIRContext &context,
    const fabric::FinalizedFabricRoot &fabric, std::size_t addCount,
    const ResolvedConfig &pnrResolved = buildSpatialPnrTestResolvedConfig()) {
  auto dataflowArtifact = buildChainedAddDataflow(context, addCount);
  (void)take(dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  const auto &dataflow = dataflowArtifact.view();

  ResolvedConfig resolved = defaultResolvedConfig();
  resolved.dse.techMapping.candidatePublicationLimit = 1;
  const auto techConfig =
      take(mapping::projectResolvedTechMappingConfigView(resolved));
  const std::array<::dataflow::GraphRef, 1> covers = {
      dataflow.graphs().front().ref};
  auto generated = mapping::generateTechMappings(
      {dataflow, covers, fabric.view(), techConfig, store});
  const auto *techCandidates =
      std::get_if<mapping::GeneratedTechMappings>(&generated);
  if (!techCandidates || techCandidates->candidates.size() != 1)
    fail("chained-add register-FIFO fixture did not generate one TechMapping");
  auto tech = take(
      mapping::importTechMapping(techCandidates->candidates.front(), store));
  auto constraints = buildSpatialMappingConstraints(
      context, dataflow, tech.view(), fabric.view(), store);
  const auto pnrConfig =
      take(pnr::projectResolvedSpatialPnrConfigView(pnrResolved));
  auto problem = take(pnr::freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric.view(), pnrConfig, constraints.view()));
  return {std::move(dataflowArtifact), std::move(tech), std::move(constraints),
          std::move(problem)};
}

/// The frozen local-transfer domain never admits a pairing that closes a
/// combinational cycle through its own producer and consumer placements:
/// two adds on one elastic ALU keep only the external route, while the
/// cross-FU pairing into the token-sync FU survives and seeds acyclic.
void exerciseStaticallyClosedRegisterFifoDomain(
    ArtifactStore &store, mlir::MLIRContext &context,
    const fabric::FinalizedFabricRoot &fabric) {
  const ChainedAddProblem chain =
      freezeChainedAddProblem(store, context, fabric, /*addCount=*/2);
  const auto &problem = chain.problem;
  const auto &localTransfers = problem->localTransfers();
  if (localTransfers.closedOptionCount() == 0)
    fail("single-ALU chain admitted its self-closing register-FIFO pairing");
  for (const pnr::FrozenSpatialRegisterFifoTransferOption &option :
       localTransfers.options())
    if (option.writer.fu == option.reader.fu)
      fail("frozen local-transfer domain admits a same-FU pairing");
  pnr::SpatialPathFinderSeedWorkSummary work;
  auto seed = take(pnr::createCanonicalPathFinderSpatialSeed(problem, work));
  if (seed.candidate->selectedHandshakeViolation() != 0)
    fail("closed pairings left the frozen domain but the seed is cyclic");
  bool pairs = false;
  for (pnr::PnrIndex logicalNet = 0;
       logicalNet < problem->transfers().logicalNets().size(); ++logicalNet)
    pairs |= seed.candidate->usesRegisterFifo(logicalNet);
  if (!pairs)
    fail("static closure also removed the cross-FU register-FIFO pairing");
  requireSuccess(seed.candidate->verify());

}

/// Routes the register-FIFO net `selectedNet` of `candidate` externally
/// through the feedback-matched sink attachment of the fixture, so the
/// candidate keeps a legal external route where the local pairing was.
void routeRegisterFifoNetExternally(
    const pnr::FrozenSpatialPnrProblemHandle &problem,
    pnr::SpatialCandidateState &candidate, pnr::PnrIndex selectedNet) {
  constexpr pnr::PnrIndex temporalPePortCount = 4;
  const auto &selectedLogicalNet =
      problem->transfers().logicalNets()[selectedNet];
  if (selectedLogicalNet.sinkCount != 1)
    fail("register-FIFO fixture local net does not have one sink");
  const pnr::PnrIndex sourceEndpoint =
      candidate.logicalNetSourceEndpoint(selectedNet);
  const auto endpoints = problem->routing().routingEndpoints();
  if (sourceEndpoint >= endpoints.size() ||
      endpoints[sourceEndpoint].reference.ordinal < temporalPePortCount)
    fail("register-FIFO fixture source is not a PE output endpoint");
  const auto &sourceReference = endpoints[sourceEndpoint].reference;
  const auto sinkBinding =
      problem->transfers()
          .logicalNetSinkBindings()[selectedLogicalNet.sinkOffset];
  std::optional<pnr::PnrIndex> feedbackSinkOption;
  for (pnr::PnrIndex option : terminalChoices(*problem, sinkBinding)) {
    if (option >= problem->ports().attachmentOptions().size())
      fail("register-FIFO sink attachment choice is out of range");
    const pnr::PnrIndex endpoint =
        problem->ports().attachmentOptions()[option].endpoint;
    if (endpoint >= endpoints.size())
      fail("register-FIFO sink attachment endpoint is out of range");
    const auto &reference = endpoints[endpoint].reference;
    if (reference.owner == sourceReference.owner &&
        reference.ordinal == sourceReference.ordinal - temporalPePortCount) {
      feedbackSinkOption = option;
      break;
    }
  }
  if (!feedbackSinkOption)
    fail("register-FIFO fixture has no feedback-matched sink attachment");

  auto routeCosts = take(pnr::SpatialRouteCostState::create(candidate));
  pnr::SpatialNetRouterScratch router;
  requireSuccess(router.prepare(*problem));
  const std::array<pnr::PnrIndex, 1> routedNets = {selectedNet};
  requireSuccess(router.beginConstraintSweep(routedNets));
  pnr::SpatialCandidateScratch candidateScratch;
  requireSuccess(candidateScratch.prepare(*problem));
  auto externalMove = take(candidate.beginMove(candidateScratch));
  requireSuccess(routeCosts.selectLogicalNet(selectedNet));
  requireSuccess(
      externalMove.setRegisterFifoTransfer(selectedNet, std::nullopt));
  if (sinkBinding.kind == pnr::FrozenSpatialTerminalBindingKind::PortDemand)
    requireSuccess(
        externalMove.setPortAttachment(sinkBinding.index, *feedbackSinkOption));
  else
    requireSuccess(externalMove.setGraphBoundaryAttachment(
        sinkBinding.index, *feedbackSinkOption));
  take(router.routeWholeNet(
      externalMove, candidate, routeCosts, selectedNet,
      problem->config().policy().search.routing.endpointExpansionLimit));
  requireSuccess(routeCosts.acceptSelectedLogicalNet());
  requireSuccess(router.finishConstraintNet(selectedNet));
  if (!take(externalMove.close()))
    fail("external parent route closes a combinational handshake cycle");
  requireSuccess(externalMove.commit());
  if (candidate.usesRegisterFifo(selectedNet) ||
      candidate.routeTree(selectedNet).isUnrouted())
    fail("external parent transition did not materialize one routed net");
  requireSuccess(candidate.verify());
}

/// Routes the fixture's seeded register-FIFO net externally and returns the
/// net together with the option the seed had selected for it.
std::pair<pnr::PnrIndex, pnr::PnrIndex>
routeSeededRegisterFifoNetExternally(
    const pnr::FrozenSpatialPnrProblemHandle &problem,
    pnr::SpatialCandidateState &candidate) {
  pnr::PnrIndex pairedNet = pnr::getInvalidPnrIndex();
  for (pnr::PnrIndex logicalNet = 0;
       logicalNet < problem->transfers().logicalNets().size(); ++logicalNet)
    if (candidate.usesRegisterFifo(logicalNet))
      pairedNet = logicalNet;
  if (pairedNet == pnr::getInvalidPnrIndex() ||
      !take(pnr::spatialMappingViolationsAreZero(candidate)))
    fail("adoption fixture seed is not a feasible paired candidate");
  const pnr::PnrIndex pairedOption = candidate.registerFifoTransfer(pairedNet);
  routeRegisterFifoNetExternally(problem, candidate, pairedNet);
  if (!take(pnr::spatialMappingViolationsAreZero(candidate)))
    fail("external disposition did not leave a feasible routed candidate");
  return {pairedNet, pairedOption};
}

/// Routing the seeded pairing externally leaves a feasible candidate whose
/// local-transfer domain still admits it. The selected total ordering is the
/// adoption authority: with the traversal-claim measure selected, the
/// fixture's external route claims less than the pairing and the sweep
/// declines the resident alternative; with only violations selected, the
/// pairing ties the external route and the sweep adopts it under the current
/// placements without touching any other decision.
void exerciseAdmittedRegisterFifoAdoption(
    const dataflow::CanonicalDataflowProgramView &dataflow,
    const mapping::TechMappingView &tech,
    const fabric::FabricArtifactView &fabric,
    const mapping::SpatialMappingConstraintSetView &constraints,
    const ResolvedConfig &pnrResolved) {
  const auto freeze = [&](const ResolvedConfig &config) {
    return take(pnr::freezeSpatialPnrProblem(
        dataflow, tech, fabric,
        take(pnr::projectResolvedSpatialPnrConfigView(config)), constraints));
  };
  {
    const auto problem = freeze(pnrResolved);
    pnr::SpatialPathFinderSeedWorkSummary work;
    auto seed = take(pnr::createSpatialRestartSeed(problem, 0, work));
    pnr::SpatialCandidateState &candidate = *seed.candidate;
    const auto [pairedNet, pairedOption] =
        routeSeededRegisterFifoNetExternally(problem, candidate);
    const auto externalObjective =
        take(problem->objectiveProgram().evaluate(candidate));
    pnr::SpatialLocalTransferAdoptionScratch adoption;
    pnr::SpatialLocalTransferAdoptionStatistics statistics;
    pnr::SpatialActionExecutorScratch executor;
    requireSuccess(adoption.run(candidate, 0, statistics, executor));
    if (statistics.probes != 1 || statistics.adopted != 0 ||
        candidate.usesRegisterFifo(pairedNet) ||
        candidate.routeTree(pairedNet).isUnrouted())
      fail("adoption sweep adopted a pairing that worsens the selected "
           "total ordering");
    requireSuccess(candidate.verify());
    if (take(problem->objectiveProgram().evaluate(candidate)).codes() !=
        externalObjective.codes())
      fail("declined adoption changed the candidate objective");
  }
  {
    ResolvedConfig tie = pnrResolved;
    tie.dse.objectiveCatalogs.dimensions.erase(
        llvm::find_if(tie.dse.objectiveCatalogs.dimensions,
                      [](const auto &dimension) {
                        return std::holds_alternative<
                            ResolvedMappingMeasureObjectiveSource>(
                            dimension.source);
                      }),
        tie.dse.objectiveCatalogs.dimensions.end());
    tie.dse.objectiveCatalogs.weightedLevels = {{{{0, 1}, {1, 1}}}};
    const auto problem = freeze(tie);
    pnr::SpatialPathFinderSeedWorkSummary work;
    auto seed = take(pnr::createSpatialRestartSeed(problem, 0, work));
    pnr::SpatialCandidateState &candidate = *seed.candidate;
    const auto [pairedNet, pairedOption] =
        routeSeededRegisterFifoNetExternally(problem, candidate);
    const auto externalObjective =
        take(problem->objectiveProgram().evaluate(candidate));
    pnr::SpatialLocalTransferAdoptionScratch adoption;
    pnr::SpatialLocalTransferAdoptionStatistics statistics;
    pnr::SpatialActionExecutorScratch executor;
    requireSuccess(adoption.run(candidate, 0, statistics, executor));
    if (statistics.probes != 1 || statistics.adopted != 1 ||
        statistics.relocated != 0 || !candidate.usesRegisterFifo(pairedNet) ||
        candidate.registerFifoTransfer(pairedNet) != pairedOption ||
        !candidate.routeTree(pairedNet).isUnrouted())
      fail("adoption sweep did not restore the admitted resident pairing");
    requireSuccess(candidate.verify());
    if (take(problem->objectiveProgram().compareSelectedRank(
            take(problem->objectiveProgram().evaluate(candidate)), {},
            externalObjective, {})) != 0)
      fail("tied adoption changed the selected total ordering");
  }
}

void exerciseRelocatingSequentialAdoption(ArtifactStore &store,
                                          mlir::MLIRContext &context,
                                          ResolvedConfig resolved) {
  using namespace pnr;
  auto &objective = resolved.dse.objectiveCatalogs;
  objective.dimensions.erase(
      llvm::find_if(objective.dimensions, [](const auto &dimension) {
        return std::holds_alternative<ResolvedMappingMeasureObjectiveSource>(
            dimension.source);
      }));
  objective.weightedLevels = {{{{0, 1}, {1, 1}}}};
  const auto fabric = buildRegisterFifoFabric(
      store, /*feedbackBypassable=*/false, /*aluCount=*/2,
      /*residentContexts=*/4, /*externalFeedback=*/true, /*fullFeedback=*/true);
  const auto chain =
      freezeChainedAddProblem(store, context, fabric, 2, resolved);
  const auto &problem = chain.problem;
  const auto placements = problem->realizations().computePlacements();
  const auto &bindings = problem->bindingRelations();
  const auto hasTwoFus = [&](PnrIndex realization) {
    const auto choices = bindings.computeChoices(realization);
    return llvm::any_of(choices, [&](const auto &choice) {
      return placements[choice.placement].fu !=
             placements[choices.front().placement].fu;
    });
  };
  const auto options = problem->localTransfers().options();
  const auto pair = llvm::find_if(options, [&](const auto &option) {
    return hasTwoFus(option.producerRealization) &&
           hasTwoFus(option.consumerRealization);
  });
  if (pair == options.end())
    fail("relocating adoption fixture has no cross-ALU pairing");
  SpatialPathFinderSeedWorkSummary work;
  auto seed = take(createSpatialRestartSeed(problem, 0, work));
  auto &candidate = *seed.candidate;
  const auto producerFu =
      placements[candidate.computeBinding(pair->producerRealization).placement]
          .fu;
  const auto consumer = candidate.computeBinding(pair->consumerRealization);
  if (placements[consumer.placement].fu != producerFu) {
    SpatialActionDomainScratch domain;
    requireSuccess(domain.prepare(*problem));
    requireSuccess(domain.rebuild(candidate));
    const auto choices = domain.view().realizationChoices;
    const auto sameFu = llvm::find_if(choices, [&](const auto &action) {
      const auto *choice = std::get_if<SpatialComputeBindingAction>(&action);
      return choice && choice->realization == pair->consumerRealization &&
             placements[choice->placement].fu == producerFu;
    });
    if (sameFu == choices.end())
      fail("relocating adoption fixture cannot occupy one ALU initially");
    SpatialActionExecutorScratch setup;
    requireSuccess(setup.prepare(candidate));
    auto probe = take(setup.probe(candidate, *sameFu));
    requireSuccess(probe.commit());
  }
  if (!take(spatialMappingViolationsAreZero(candidate)) ||
      candidate.usesRegisterFifo(pair->logicalNet) ||
      candidate.routeTree(pair->logicalNet).isUnrouted())
    fail("relocating adoption requires a feasible, external same-ALU route");

  const auto route = [&](PnrIndex net) {
    const auto &tree = candidate.routeTree(net);
    return tree.isUnrouted() ? llvm::SmallVector<RouteTreeNode>{}
                             : llvm::to_vector(tree.nodeStorage());
  };
  std::vector<llvm::SmallVector<RouteTreeNode>> priorRoutes;
  for (PnrIndex net = 0; net < problem->transfers().logicalNets().size(); ++net)
    priorRoutes.push_back(route(net));
  const auto original = llvm::to_vector(candidate.computeBindingSelections());
  struct SweepObservation {
    const SpatialCandidateState &candidate;
    PnrIndex pairedNet;
    std::vector<bool> &released;
  };
  std::vector<bool> released(priorRoutes.size());
  const SweepObservation observation{candidate, pair->logicalNet, released};
  const ExecutionControlView observe{
      &observation, [](const void *context) {
        const auto &state = *static_cast<const SweepObservation *>(context);
        if (state.candidate.usesRegisterFifo(state.pairedNet))
          for (PnrIndex net = 0; net < state.released.size(); ++net)
            if (state.candidate.routeTree(net).isUnrouted())
              state.released[net] = true;
        return false;
      }};
  SpatialLocalTransferAdoptionScratch adoption;
  SpatialLocalTransferAdoptionStatistics statistics;
  SpatialActionExecutorScratch executor;
  requireSuccess(adoption.run(candidate, 0, statistics, executor, observe));
  if (!statistics.probes || statistics.relocated != 1 ||
      !candidate.usesRegisterFifo(pair->logicalNet) ||
      !candidate.routeTree(pair->logicalNet).isUnrouted() ||
      executor.endpointExpansionCount() == 0 ||
      executor.negotiationIterationCount() != 0)
    fail("sequential adoption did not relocate a realization and reroute");
  bool reroutedIncident = false;
  bool preservedUnrelated = false;
  for (PnrIndex net = 0; net < priorRoutes.size(); ++net) {
    const auto &before = priorRoutes[net];
    if (before.empty() || candidate.usesRegisterFifo(net))
      continue;
    const bool incident =
        llvm::any_of(problem->ports().portDemands(), [&](const auto &demand) {
          return demand.logicalNet == net &&
                 demand.kind == FrozenSpatialPortDemandKind::Compute &&
                 original[demand.realization].placement !=
                     candidate.computeBinding(demand.realization).placement;
        });
    const auto after = route(net);
    if (after.empty() || (!incident && (released[net] || before != after)))
      fail("sequential adoption lost an external tree outside its reroute "
           "scope");
    reroutedIncident |= incident && released[net];
    preservedUnrelated |= !incident;
  }
  if (!reroutedIncident || !preservedUnrelated)
    fail("sequential adoption fixture lost its incident or unrelated witness");
  requireSuccess(candidate.verify());
  requireSuccess(executor.verifyCandidateProjection());
  llvm::outs()
      << "sequential register-FIFO relocation and incident reroute passed\n";
}

void exerciseIndependentVerificationRefusal(
    const RepairEnvironment &environment, mlir::MLIRContext &context) {
  using namespace pnr;
  const auto timing = take(
      fabric::projectNormalizedFabricPhysicalTimingProfile(environment.fabric));
  SpatialPnrGenerationInputs inputs{
      environment.dataflow,  environment.techMapping,
      environment.fabric,    timing,
      environment.pnrConfig, environment.parentConstraints.view(),
      environment.store};
  const auto control = generateSpatialMappings(inputs);
  const auto *accepted = std::get_if<GeneratedSpatialMappings>(&control);
  if (!accepted || accepted->candidates.size() != 1)
    fail("independent verification control did not publish one Mapping");
  const mapping::SpatialNoGoodLiteral literal =
      mapping::SpatialMappingIdentityEqualsLiteral{accepted->candidates.front(),
                                                   nullptr};
  const auto rejected = finalizeNoGood(environment, literal);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(
      llvm::toStringRef(rejected.canonicalBytes().bytes()), &context);
  if (!module)
    fail("cannot parse independent verification refusal constraint");
  const auto root = *module->getOps<::mapping::ConstraintsSpatialOp>().begin();
  // Simulate a frozen projection that missed the no-good. Reuse the control
  // identity for cache admission while giving the independent verifier the
  // genuine restrictive clause.
  const auto verifierInput =
      take(mapping::SpatialMappingConstraintSetView::import(
          inputs.constraints.identity(), root, inputs.dataflow,
          inputs.techMapping, inputs.fabric, inputs.store));
  SpatialPnrGenerationInputs probe{
      inputs.dataflow, inputs.techMapping, inputs.fabric, inputs.physicalTiming,
      inputs.config,   verifierInput,      inputs.store};
  probe.preparedActiveProblem = take(environment.freeze(inputs.constraints));
  unsigned publications = 0;
  const auto observe = [&](const auto &, const auto &, auto) {
    ++publications;
  };
  probe.observePublication = observe;
  const auto outcome = generateSpatialMappings(probe);
  const auto *failure = std::get_if<InternalSpatialPnrGeneration>(&outcome);
  if (!failure ||
      failure->reason !=
          InternalSpatialPnrGenerationReason::CandidateFinalization ||
      failure->accounting.finalizedRestarts != 0 ||
      failure->accounting.publicationSlots != 1 || publications != 0 ||
      !llvm::StringRef(failure->diagnostic)
           .contains("this Mapping repeats the recorded counterexample"))
    fail(
        "independent verification refusal lost its typed outcome or published");
  llvm::outs() << "independent verification rejected publication with its "
                  "typed outcome\n";
}

/// Two individually acyclic pairings on two ALUs close a mutual handshake
/// cycle: the initializer pairs each chained add with its already placed
/// producer on the other ALU, so the seed carries the cycle. The witness
/// Action cuts exactly one register-FIFO disposition on the witnessed cycle,
/// routes that net externally, and leaves the other pairing in place;
/// rollback restores the cyclic selection.
void exerciseSelectedRegisterFifoHandshakeCut(
    ArtifactStore &store, mlir::MLIRContext &context,
    const fabric::FinalizedFabricRoot &fabric) {
  const ChainedAddProblem chain =
      freezeChainedAddProblem(store, context, fabric, /*addCount=*/3);
  const auto &problem = chain.problem;
  pnr::SpatialPathFinderSeedWorkSummary work;
  auto seed = take(pnr::createCanonicalPathFinderSpatialSeed(problem, work));
  pnr::SpatialCandidateState &candidate = *seed.candidate;
  std::vector<pnr::PnrIndex> cycleNets;
  for (pnr::PnrIndex logicalNet = 0;
       logicalNet < problem->transfers().logicalNets().size(); ++logicalNet)
    if (candidate.usesRegisterFifo(logicalNet) &&
        candidate.registerFifoTransferContributesToHandshakeCycle(logicalNet))
      cycleNets.push_back(logicalNet);
  if (candidate.selectedHandshakeViolation() != 1 || cycleNets.size() != 2)
    fail("alternating ALU pairings did not seed a mutual handshake cycle");
  requireSuccess(candidate.verify());

  pnr::SpatialActionDomainScratch actionDomain;
  requireSuccess(actionDomain.prepare(*problem));
  requireSuccess(actionDomain.rebuild(candidate));
  std::optional<pnr::SpatialMappingAction> witnessAction;
  for (const pnr::SpatialTransportRoutingAction &choice :
       actionDomain.view().transportChoices) {
    const auto *witness =
        std::get_if<pnr::SpatialWitnessRegionRoutingAction>(&choice);
    if (!witness ||
        witness->witnessKind !=
            ResolvedPnrViolationKind::SelectedHandshakeViolation ||
        witness->witnessOrdinal != 0)
      continue;
    witnessAction = pnr::SpatialTransportRoutingAction{*witness};
    break;
  }
  if (!witnessAction)
    fail("mutual register-FIFO cycle has no atomic handshake witness Action");

  const auto pairedNets = [&]() {
    return static_cast<int>(candidate.usesRegisterFifo(cycleNets[0])) +
           static_cast<int>(candidate.usesRegisterFifo(cycleNets[1]));
  };
  pnr::SpatialActionExecutorScratch executor;
  requireSuccess(executor.prepare(candidate));
  auto rollbackProbe = take(executor.probe(
      candidate, *witnessAction,
      pnr::SpatialActionExecutionContext::FinalClosure));
  if (rollbackProbe.isSemanticNoop() ||
      candidate.selectedHandshakeViolation() != 0 || pairedNets() != 1)
    fail("witness probe did not cut exactly one pairing of the cycle");
  requireSuccess(rollbackProbe.discard());
  if (pairedNets() != 2 || candidate.selectedHandshakeViolation() != 1)
    fail("witness rollback did not restore the mutual cycle");
  requireSuccess(candidate.verify());

  auto commitProbe = take(executor.probe(
      candidate, *witnessAction,
      pnr::SpatialActionExecutionContext::FinalClosure));
  requireSuccess(commitProbe.commit());
  const pnr::PnrIndex cut =
      candidate.usesRegisterFifo(cycleNets[0]) ? cycleNets[1] : cycleNets[0];
  if (pairedNets() != 1 || candidate.routeTree(cut).isUnrouted() ||
      candidate.selectedHandshakeViolation() != 0)
    fail("witness commit did not route exactly one cut net externally");
  requireSuccess(candidate.verify());
}

mapping::FinalizedSpatialMappingConstraintSet pinRepairBindings(
    const ArtifactStore &store, mlir::MLIRContext &context,
    const ::dataflow::CanonicalDataflowProgramView &dataflow,
    const mapping::TechMappingView &tech,
    const fabric::FabricArtifactView &fabric,
    const pnr::SpatialCandidateState &candidate,
    llvm::ArrayRef<std::pair<pnr::PnrIndex, pnr::PnrIndex>> alternateSources) {
  mlir::OpBuilder builder(&context);
  const auto loc = builder.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(loc);
  builder.setInsertionPointToStart(module->getBody());
  const auto bytes = [&](llvm::ArrayRef<std::uint8_t> value) {
    std::vector<std::int8_t> signedBytes(value.begin(), value.end());
    return builder.getDenseI8ArrayAttr(signedBytes);
  };
  const auto identity = [&](const ArtifactIdentity &value) {
    return ::mapping::ArtifactIdentityAttr::get(&context, bytes(value.bytes()));
  };
  auto root = ::mapping::ConstraintsSpatialOp::create(
      builder, loc, identity(dataflow.identity()), identity(tech.identity()),
      identity(fabric.identity()));
  root.getBody().emplaceBlock();
  builder.setInsertionPointToStart(&root.getBody().front());
  using Projection = ::mapping::SpatialConstraintProjection;
  const auto restrict = [&](Projection projection, mlir::Attribute subject,
                            llvm::ArrayRef<mlir::Attribute> values) {
    ::mapping::ConstraintDomainRestrictionOp::create(
        builder, loc,
        ::mapping::SpatialConstraintProjectionKeyAttr::get(
            &context, static_cast<std::uint32_t>(projection)),
        subject, builder.getArrayAttr(values));
  };
  const auto &problem = candidate.problem();
  const auto &realizations = problem.realizations();
  for (auto [ordinal, binding] :
       llvm::enumerate(candidate.computeBindingSelections())) {
    const auto subject = ::mapping::ComputeRealizationRefAttr::get(
        &context, realizations.computeRealizations()[ordinal].reference.entity);
    const auto &placement = realizations.computePlacements()[binding.placement];
    restrict(Projection::ComputePlacement, subject,
             {::mapping::FabricFuOccurrenceRefAttr::get(
                 &context, bytes(fabric::canonicalFabricBytes(placement.fu)))});
    restrict(Projection::ComputeInstructionContext, subject,
             {::mapping::InstructionContextRefAttr::get(
                 &context, bytes(fabric::canonicalFabricBytes(
                               realizations.computeInstructionContexts()
                                   [binding.instructionContext])))});
  }
  const auto &transfers = problem.transfers();
  const auto endpoints = problem.routing().routingEndpoints();
  for (pnr::PnrIndex logicalNet = 0;
       logicalNet < transfers.logicalNets().size(); ++logicalNet) {
    const auto &net = transfers.logicalNets()[logicalNet];
    const auto producer = ::mapping::GraphProducerEndpointRefAttr::get(
        &context, bytes(take(dataflow::encodeDataflowReference(
                      dataflow.identity(), net.producer))));
    const auto pinEndpoint = [&](::mapping::GraphConsumerEndpointRefAttr sink,
                                 pnr::PnrIndex endpoint) {
      const auto attr = [&](pnr::PnrIndex endpoint) {
        return ::mapping::FabricTransportEndpointRefAttr::get(
            &context,
            bytes(fabric::canonicalFabricBytes(endpoints[endpoint].reference)));
      };
      llvm::SmallVector<mlir::Attribute, 2> values{attr(endpoint)};
      if (!sink)
        for (auto [net, alternate] : alternateSources)
          if (net == logicalNet)
            values.push_back(attr(alternate));
      restrict(
          Projection::SpatialTransferAttachment,
          ::mapping::SpatialTransferTerminalAttr::get(&context, producer, sink),
          values);
    };
    pinEndpoint({}, candidate.logicalNetSourceEndpoint(logicalNet));
    for (pnr::PnrIndex sink = 0; sink < net.sinkCount; ++sink) {
      const auto consumer = ::mapping::GraphConsumerEndpointRefAttr::get(
          &context, bytes(take(dataflow::encodeDataflowReference(
                        dataflow.identity(),
                        transfers.logicalNetSinks()[net.sinkOffset + sink]))));
      pinEndpoint(consumer, candidate.logicalNetSinkEndpoint(logicalNet, sink));
    }
  }
  return take(mapping::finalizeSpatialMappingConstraintSet(root, dataflow, tech,
                                                           fabric, store));
}

void exerciseExhaustedHandshakeRepair(ArtifactStore &store,
                                      mlir::MLIRContext &context) {
  const auto fabric = buildRegisterFifoFabric(
      store, /*feedbackBypassable=*/false, /*aluCount=*/2,
      /*residentContexts=*/4, /*externalFeedback=*/false);
  const auto chain = freezeChainedAddProblem(store, context, fabric, 3);
  pnr::SpatialPathFinderSeedWorkSummary work;
  auto seed =
      take(pnr::createCanonicalPathFinderSpatialSeed(chain.problem, work));
  const auto constraints =
      pinRepairBindings(store, context, chain.dataflow.view(),
                        chain.tech.view(), fabric.view(), *seed.candidate);
  const auto pinned = take(pnr::freezeSpatialPnrProblem(
      chain.dataflow.view(), chain.tech.view(), fabric.view(),
      chain.problem->config(), constraints.view()));
  seed = take(pnr::createCanonicalPathFinderSpatialSeed(pinned, work));
  auto &candidate = *seed.candidate;
  if (candidate.selectedHandshakeViolation() != 1)
    fail("bounded handshake repair fixture has no selected cycle");
  auto stream = pnr::DeterministicPnrRandomStream::create(
      pinned->config().policy().determinism.masterSeed, 0,
      pnr::PnrRandomStreamPurpose::ExactRepair);
  pnr::SpatialExactRepairScratch repair;
  const auto &policy = pinned->config().policy().search.exactRepair;
  const auto result = take(repair.repair(candidate, 0, policy.maxSolverCalls,
                                         policy.maxRouteExpansions, stream));
  if (result.kind != pnr::SpatialExactRepairResultKind::RoutingIncomplete ||
      result.logicalSolverCalls == 0 ||
      candidate.selectedHandshakeViolation() != 1)
    fail(llvm::Twine("cyclic assignment search returned ") +
         llvm::Twine(static_cast<std::uint32_t>(result.kind)) + " after " +
         llvm::Twine(result.logicalSolverCalls) + " calls: " + result.detail);
  requireSuccess(candidate.verify());
  llvm::outs() << "bounded selected-cycle repair ended after "
               << result.logicalSolverCalls << " logical solver calls\n";
}

void exerciseRuntimeCutExpansionAtBudget(ArtifactStore &store,
                                         mlir::MLIRContext &context) {
  constexpr llvm::StringLiteral source = R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @sync(%start: none, %a: i32, %b: i32) -> (i32, i32)
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 2, 0, 0>} {
    %left:2 = dataflow.sync %start, %a : (none, i32) -> (none, i32)
    %right:2 = dataflow.sync %start, %b : (none, i32) -> (none, i32)
    dataflow.graph.return values(%left#1, %right#1 : i32, i32)
        streams() memories() complete(%left#0, %right#0 : none, none)
  }
}
)mlir";
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  if (!module)
    fail("cannot parse the fixed-terminal cut Dataflow");
  auto dataflowArtifact = take(dataflow::finalizeCanonicalDataflow(*module));
  take(dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  const auto &dataflow = dataflowArtifact.view();

  using namespace adg;
  const auto bits = take(PortType::bits(128));
  DesignBuilder builder(store);
  auto spatial = take(builder.createSpatialCore(
      "fixed-terminal-cut", std::vector<PortType>(6, bits),
      std::vector<PortType>(8, bits)));
  // Input 1 is the current ingress of the sync operand. Its alternate
  // ingress 3 reaches the same operand only through the FIFO already used
  // by the independent sync operand outside the initial repair region.
  const auto shared = take(
      spatial.addSwitch({take(spatial.input(2)), take(spatial.input(3))},
                        SwitchSpec::spatial({bits, bits}, {bits}, {{0, 1}})));
  const auto fifo =
      take(spatial.addFifo(shared[0], FifoSpec{bits, 1, false, std::nullopt}));
  const auto fork = take(spatial.addSwitch(
      {fifo.value()}, SwitchSpec::spatial({bits}, {bits, bits}, {{0}, {0}})));
  const auto operand = take(
      spatial.addSwitch({take(spatial.input(1)), fork[0]},
                        SwitchSpec::spatial({bits, bits}, {bits}, {{0, 1}})));
  const auto start = take(
      spatial.addSwitch({take(spatial.input(0))},
                        SwitchSpec::spatial({bits}, {bits, bits}, {{0}, {0}})));
  const auto unused0 = take(
      spatial.addSwitch({take(spatial.input(4))},
                        SwitchSpec::spatial({bits}, {bits, bits}, {{0}, {0}})));
  const auto unused1 = take(
      spatial.addSwitch({take(spatial.input(5))},
                        SwitchSpec::spatial({bits}, {bits, bits}, {{0}, {0}})));
  const std::vector<PortType> peTypes(4, bits);
  std::vector<SpatialValue> outputs;
  for (unsigned side = 0; side != 2; ++side) {
    auto pe = take(spatial.addPe({start[side], side == 0 ? operand[0] : fork[1],
                                  unused0[side], unused1[side]},
                                 PeSpec::spatial(peTypes, peTypes)));
    std::vector<PeValue> inputs;
    for (unsigned index = 0; index != 4; ++index)
      inputs.push_back(take(pe.input(index)));
    addTokenSyncFu(pe, inputs, bits,
                   ::fabric::oneCycleElasticOperationResourceContract());
    requireSuccess(pe.close());
    for (unsigned index = 0; index != 4; ++index)
      outputs.push_back(take(pe.output(index)));
  }
  requireSuccess(spatial.close(outputs));
  const auto design = take(std::move(builder).finalize());
  const auto &fabric = design.roots().front().view();
  const auto timing =
      take(fabric::projectNormalizedFabricPhysicalTimingProfile(fabric));

  ResolvedConfig resolved = buildSpatialPnrTestResolvedConfig();
  resolved.dse.techMapping.candidatePublicationLimit = 1;
  const auto techConfig =
      take(mapping::projectResolvedTechMappingConfigView(resolved));
  const std::array covers = {dataflow.graphs().front().ref};
  const auto generated = mapping::generateTechMappings(
      {dataflow, covers, fabric, techConfig, store});
  const auto *techCandidates =
      std::get_if<mapping::GeneratedTechMappings>(&generated);
  if (!techCandidates || techCandidates->candidates.size() != 1)
    fail("fixed-terminal cut fixture did not generate one TechMapping");
  const auto tech = take(
      mapping::importTechMapping(techCandidates->candidates.front(), store));
  const auto emptyConstraints = buildSpatialMappingConstraints(
      context, dataflow, tech.view(), fabric, store);
  const auto config = take(pnr::projectResolvedSpatialPnrConfigView(resolved));
  const auto freeze =
      [&](const mapping::SpatialMappingConstraintSetView &constraints) {
        return pnr::freezeSpatialPnrProblem(dataflow, tech.view(), fabric,
                                            timing, config, constraints);
      };
  const auto problem = take(freeze(emptyConstraints.view()));
  const auto candidate = take(pnr::createCanonicalSpatialCandidate(problem));
  pnr::SpatialCandidateScratch scratch;
  requireSuccess(scratch.prepare(*problem));
  auto move = take(candidate->beginMove(scratch));
  const auto endpoints = problem->routing().routingEndpoints();
  const auto options = problem->ports().attachmentOptions();
  const auto &transfers = problem->transfers();
  std::array<pnr::PnrIndex, 2> operandOwners{};
  for (auto [net, record] : llvm::enumerate(transfers.logicalNets())) {
    const auto *ingress =
        std::get_if<::dataflow::GraphIngressTokenRef>(&record.producer);
    if (!ingress)
      continue;
    const auto *value =
        std::get_if<::dataflow::GraphValueInputTokenRef>(ingress);
    if (!value)
      continue;
    const auto sink = transfers.logicalNetSinkBindings()[record.sinkOffset];
    operandOwners[value->ordinal] =
        problem->ports().portDemands()[sink.index].realization;
  }
  const auto &realizations = problem->realizations();
  const auto moduleAttachments = fabric.moduleBoundaryTransportAttachments();
  for (std::size_t side = 0; side != operandOwners.size(); ++side) {
    const pnr::PnrIndex owner = operandOwners[side];
    const auto output = llvm::find_if(moduleAttachments, [&](const auto &item) {
      return item.boundary.direction == fabric::FabricPortDirection::Output &&
             item.boundary.ordinal == side * 4 + 1;
    });
    if (output == moduleAttachments.end())
      fail("cut fixture lost a sync result port");
    const auto &realization = realizations.computeRealizations()[owner];
    const auto choices = realizations.computePlacements().slice(
        realization.placementOffset, realization.placementCount);
    const auto placement = llvm::find_if(choices, [&](const auto &choice) {
      return fabric::FabricTransportEndpointOwnerRef::of(choice.parentPe) ==
             output->endpoint.owner;
    });
    if (placement == choices.end())
      fail("cut fixture lost a sync placement");
    const auto relative = placement - choices.begin();
    requireSuccess(
        move.setComputeBinding(owner, realization.placementOffset + relative,
                               placement->contextOffset));
    for (auto [ordinal, demand] :
         llvm::enumerate(problem->ports().portDemands())) {
      if (demand.realization != owner)
        continue;
      const auto &domain =
          problem->ports()
              .placementDomains()[demand.placementDomainOffset + relative];
      const auto port =
          std::visit([](const auto &terminal) { return terminal.ordinal; },
                     demand.terminal);
      const auto desired =
          port + (std::holds_alternative<::dataflow::ActorTokenResultRef>(
                      demand.terminal)
                      ? 4
                      : 0);
      const auto available = options.slice(domain.attachmentOptionOffset,
                                           domain.attachmentOptionCount);
      const auto attachment = llvm::find_if(available, [&](const auto &option) {
        return endpoints[option.endpoint].reference.ordinal == desired;
      });
      if (attachment == available.end())
        fail("cut fixture lost a sync terminal");
      requireSuccess(move.setPortAttachment(
          ordinal,
          domain.attachmentOptionOffset + (attachment - available.begin())));
    }
  }
  std::optional<std::pair<pnr::PnrIndex, pnr::PnrIndex>> alternate;
  for (auto [ordinal, boundary] :
       llvm::enumerate(problem->ports().graphBoundaries())) {
    std::uint64_t physicalPort = 0;
    auto direction = fabric::FabricPortDirection::Input;
    if (const auto *ingress =
            std::get_if<::dataflow::GraphIngressTokenRef>(&boundary.terminal)) {
      if (const auto *value =
              std::get_if<::dataflow::GraphValueInputTokenRef>(ingress)) {
        physicalPort = value->ordinal + 1;
        if (value->ordinal == 0) {
          const auto option = take(moduleBoundaryAttachmentOption(
              fabric, *problem, boundary, direction, 3));
          alternate = {boundary.logicalNet,
                       problem->ports().attachmentOptions()[option].endpoint};
        }
      }
    } else {
      direction = fabric::FabricPortDirection::Output;
      const auto &egress =
          std::get<::dataflow::GraphEgressTokenRef>(boundary.terminal);
      if (const auto *value =
              std::get_if<::dataflow::GraphValueOutputTokenRef>(&egress))
        physicalPort = value->ordinal * 4 + 1;
      else
        physicalPort =
            std::get<::dataflow::GraphCompletionFrontierTokenRef>(egress)
                .ordinal *
            4;
    }
    requireSuccess(move.setGraphBoundaryAttachment(
        ordinal, take(moduleBoundaryAttachmentOption(
                     fabric, *problem, boundary, direction, physicalPort))));
  }
  if (!alternate || !take(move.close()))
    fail("fixed-terminal cut fixture has no alternate acyclic attachment");
  requireSuccess(move.commit());
  auto costs = take(pnr::SpatialRouteCostState::create(*candidate));
  pnr::SpatialPathFinderRouterScratch router;
  requireSuccess(router.prepare(*problem));
  take(router.routeToClosure(*candidate, scratch, costs, {10000, 4, 4, 1}, {}));
  const auto pinned = pinRepairBindings(store, context, dataflow, tech.view(),
                                        fabric, *candidate, *alternate);
  const auto parent = take(pnr::finalizeSpatialMappingCandidate(
      *candidate, dataflow, tech.view(), fabric, pinned.view(), store));
  const RepairEnvironment environment{dataflow, tech.view(), fabric, pinned,
                                      parent,   config,      store,  freeze};
  const auto net = alternate->first;
  const auto &producer = problem->transfers().logicalNets()[net].producer;
  const mapping::SpatialNoGoodLiteral literal =
      mapping::SpatialTransferAttachmentEqualsLiteral{
          {producer, std::nullopt},
          endpoints[candidate->logicalNetSourceEndpoint(net)].reference};
  const auto constraints = finalizeNoGood(environment, {literal});
  const auto repairProblem = take(freeze(constraints.view()));
  auto warm =
      take(pnr::projectFinalizedSpatialMappingWarmSeed(parent, repairProblem));
  auto repairCandidate = take(warm.materializeCandidate());
  const auto clause = repairCandidate->firstRuntimeCounterexampleViolation();
  if (!clause)
    fail("fixed-terminal cut fixture has no live runtime clause");

  using ResultKind = pnr::SpatialExactRepairResultKind;
  struct BudgetCase {
    std::uint64_t solverCalls;
    std::uint64_t routeExpansions;
    ResultKind expected;
  };
  const auto routeBudget =
      config.policy().search.exactRepair.maxRouteExpansions;
  const BudgetCase cases[] = {
      {3, routeBudget, ResultKind::UnknownBudgetExhausted},
      {4, routeBudget, ResultKind::RegionInfeasibleUnderFixedBoundary},
      {4, 1, ResultKind::RouteExpansionBudgetExhausted},
  };
  for (const auto &test : cases) {
    std::uint64_t planned = 0;
    std::uint64_t consumed = 0;
    std::uint64_t plannedEndpoints = 0;
    std::uint64_t consumedEndpoints = 0;
    std::uint64_t plannedIterations = 0;
    std::uint64_t consumedIterations = 0;
    std::array<pnr::SpatialPnrWorkCounterRef, pnr::spatialPnrWorkKindCount>
        counters{};
    counters[static_cast<std::size_t>(
        pnr::SpatialPnrWorkKind::ExactRepairSolverCall)] = {&planned,
                                                            &consumed};
    counters[static_cast<std::size_t>(
        pnr::SpatialPnrWorkKind::EndpointExpansion)] = {&plannedEndpoints,
                                                        &consumedEndpoints};
    counters[static_cast<std::size_t>(
        pnr::SpatialPnrWorkKind::NegotiationIteration)] = {&plannedIterations,
                                                           &consumedIterations};
    auto stream = pnr::DeterministicPnrRandomStream::create(
        config.policy().determinism.masterSeed, 0,
        pnr::PnrRandomStreamPurpose::ExactRepair);
    pnr::SpatialExactRepairScratch repair;
    const auto result = take(repair.repair(
        *repairCandidate, 0, test.solverCalls, test.routeExpansions, stream,
        pnr::SpatialPnrWorkLedgerView(counters), clause));
    const bool routeBudgetExceeded =
        test.expected == ResultKind::RouteExpansionBudgetExhausted;
    if (result.kind != test.expected ||
        (routeBudgetExceeded ? result.routeExpansions != test.routeExpansions
                             : result.logicalSolverCalls != test.solverCalls) ||
        result.logicalSolverCalls != planned || planned != consumed ||
        result.endpointExpansions != consumedEndpoints ||
        result.negotiationIterations != consumedIterations ||
        plannedEndpoints != consumedEndpoints ||
        plannedIterations != consumedIterations ||
        !repairCandidate->runtimeCounterexampleClauseViolated(*clause) ||
        !take(parentSelectionsHold(parent.view(), *repairCandidate)))
      fail("fixed-terminal repair returned inconsistent result or work: " +
           llvm::Twine(result.logicalSolverCalls) + " logical calls, " +
           llvm::Twine(result.endpointExpansions) + " expansions, " +
           result.detail);
    requireSuccess(repairCandidate->verify());
  }
}

void exerciseSpatialRegisterFifoRuntimeCounterexampleExactRepair() {
  ExactRepairTemporaryDirectory directory;
  ArtifactStore store(directory.path());
  mlir::MLIRContext context = makeExactRepairContext();
  exerciseRuntimeCutExpansionAtBudget(store, context);
  exerciseSpatialPathFinderRouteAlternatives(store, context);

  auto dataflowArtifact = buildRegisterFifoDataflow(context);
  const auto dataflowReference =
      take(dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  (void)dataflowReference;
  const auto &dataflow = dataflowArtifact.view();
  const auto fabric = buildRegisterFifoFabric(store);
  exerciseStaticallyClosedRegisterFifoDomain(
      store, context,
      buildRegisterFifoFabric(store, /*feedbackBypassable=*/false));
  exerciseSelectedRegisterFifoHandshakeCut(
      store, context,
      buildRegisterFifoFabric(store, /*feedbackBypassable=*/false,
                              /*aluCount=*/2, /*residentContexts=*/4));
  exerciseExhaustedHandshakeRepair(store, context);

  ResolvedConfig resolved = defaultResolvedConfig();
  resolved.dse.techMapping.candidatePublicationLimit = 1;
  const auto techConfig =
      take(mapping::projectResolvedTechMappingConfigView(resolved));
  const std::array<::dataflow::GraphRef, 1> covers = {
      dataflow.graphs().front().ref};
  auto generated = mapping::generateTechMappings(
      {dataflow, covers, fabric.view(), techConfig, store});
  const auto *techCandidates =
      std::get_if<mapping::GeneratedTechMappings>(&generated);
  if (!techCandidates || techCandidates->candidates.size() != 1)
    fail("register-FIFO fixture did not generate one TechMapping");
  const auto tech = take(
      mapping::importTechMapping(techCandidates->candidates.front(), store));
  const auto constraints = buildSpatialMappingConstraints(
      context, dataflow, tech.view(), fabric.view(), store);

  ResolvedConfig pnrResolved = buildSpatialPnrTestResolvedConfig();
  pnrResolved.dse.spatialPnr.search.exactRepair = {
      ResolvedPnrExactRepairKind::CpSat, 256, 1024, UINT64_MAX};
  const auto pnrConfig =
      take(pnr::projectResolvedSpatialPnrConfigView(pnrResolved));
  auto problem = take(pnr::freezeSpatialPnrProblem(
      dataflow, tech.view(), fabric.view(), pnrConfig, constraints.view()));
  exerciseAdmittedRegisterFifoAdoption(dataflow, tech.view(), fabric.view(),
                                       constraints.view(), pnrResolved);
  auto sequentialResolved = pnrResolved;
  auto &slot = std::get<ResolvedSpatialPnrAnnealingSearch>(
      std::get<ResolvedSpatialPnrSlotSearch>(
          sequentialResolved.dse.spatialPnr.search.searchMode));
  slot.options = ResolvedSpatialAnnealingOptions{
      SpatialGreedyPlacement{}, SpatialMovementAnnealing{std::nullopt},
      SpatialSequentialRouting{}};
  exerciseAdmittedRegisterFifoAdoption(dataflow, tech.view(), fabric.view(),
                                       constraints.view(), sequentialResolved);
  exerciseRelocatingSequentialAdoption(store, context, sequentialResolved);
  pnr::SpatialPathFinderSeedWorkSummary work;
  auto seed = take(pnr::createCanonicalPathFinderSpatialSeed(problem, work));
  pnr::PnrIndex selectedNet = pnr::getInvalidPnrIndex();
  for (pnr::PnrIndex logicalNet = 0;
       logicalNet < problem->transfers().logicalNets().size(); ++logicalNet)
    if (seed.candidate->usesRegisterFifo(logicalNet)) {
      selectedNet = logicalNet;
      break;
    }
  if (selectedNet == pnr::getInvalidPnrIndex())
    fail("real register-FIFO fixture selected no local transfer");
  const pnr::PnrIndex selectedRegisterFifoOption =
      seed.candidate->registerFifoTransfer(selectedNet);

  routeRegisterFifoNetExternally(problem, *seed.candidate, selectedNet);
  pnr::SpatialActionExecutorScratch dispositionExecutor;
  requireSuccess(dispositionExecutor.prepare(*seed.candidate));
  const pnr::SpatialMappingAction registerFifoAction =
      pnr::SpatialTransportRoutingAction{pnr::SpatialWholeNetRoutingAction{
          selectedNet, pnr::SpatialWholeNetDispositionKind::RegisterFifo,
          selectedRegisterFifoOption}};
  auto dispositionProbe = take(dispositionExecutor.probe(
      *seed.candidate, registerFifoAction,
      pnr::SpatialActionExecutionContext::FinalClosure));
  if (dispositionProbe.isSemanticNoop() ||
      !seed.candidate->usesRegisterFifo(selectedNet))
    fail("ordinary external-to-register-FIFO action did not change its net");
  requireSuccess(dispositionProbe.discard());
  if (seed.candidate->usesRegisterFifo(selectedNet) ||
      seed.candidate->routeTree(selectedNet).isUnrouted())
    fail("register-FIFO action rollback did not restore the external parent");
  requireSuccess(seed.candidate->verify());
  auto parentMapping = take(pnr::finalizeSpatialMappingCandidate(
      *seed.candidate, dataflow, tech.view(), fabric.view(), constraints.view(),
      store));
  const auto &producer =
      problem->transfers().logicalNets()[selectedNet].producer;
  const auto parentRoute =
      llvm::find_if(parentMapping.view().routeTrees(),
                    [&](const mapping::SpatialRouteTreeView &route) {
                      return route.logicalNet == producer;
                    });
  if (parentRoute == parentMapping.view().routeTrees().end())
    fail("external parent Mapping lost its selected local-transfer net");
  std::optional<fabric::FabricPhysicalTraversalRef> traversal;
  if (parentRoute->localTraversal)
    traversal = parentRoute->localTraversal;
  for (const auto &node : parentRoute->nodes)
    if (!traversal && node.incomingTraversal)
      traversal = node.incomingTraversal;
  for (const auto &sink : parentRoute->sinks)
    if (!traversal && sink.localTraversal)
      traversal = sink.localTraversal;
  if (!traversal)
    fail("external parent route selected no traversal to forbid");

  const RepairEnvironment environment{
      dataflow,
      tech.view(),
      fabric.view(),
      constraints,
      parentMapping,
      pnrConfig,
      store,
      [&](const mapping::SpatialMappingConstraintSetView &candidate) {
        return pnr::freezeSpatialPnrProblem(
            dataflow, tech.view(), fabric.view(), pnrConfig, candidate);
      }};
  sequentialResolved.dse.spatialPnr.search.initializer.seedAttemptCount = 1;
  const auto verificationConfig =
      take(pnr::projectResolvedSpatialPnrConfigView(sequentialResolved));
  const RepairEnvironment verification{
      dataflow,
      tech.view(),
      fabric.view(),
      constraints,
      parentMapping,
      verificationConfig,
      store,
      [&](const mapping::SpatialMappingConstraintSetView &candidate) {
        return pnr::freezeSpatialPnrProblem(dataflow, tech.view(),
                                            fabric.view(), verificationConfig,
                                            candidate);
      }};
  exerciseIndependentVerificationRefusal(verification, context);
  const mapping::SpatialNoGoodLiteral routeLiteral =
      mapping::SpatialNetUsesTraversalLiteral{producer, std::nullopt,
                                              *traversal};
  const RepairedMapping child = repairDeterministically(
      "disposition.external-to-register-fifo", environment, {routeLiteral});
  const bool selectedRegisterFifo = llvm::any_of(
      child.mapping.view().registerFifoTransfers(),
      [&](const mapping::SpatialRegisterFifoTransferView &transfer) {
        return transfer.logicalNet == producer;
      });
  if (!selectedRegisterFifo)
    fail("exact repair did not use the real register-FIFO breaker");
  requireLiteralBroken("disposition.external-to-register-fifo", environment,
                       routeLiteral, child.mapping.view());
}

} // namespace loom::test
