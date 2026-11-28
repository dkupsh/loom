// Publishes one real correction problem into an Artifact store and prints the
// exact configs and problem references a Python environment adopts.
//
// Usage: loom-correction-environment-fixture <store-directory>

#include "ADG/Builder.h"
#include "Config/ResolvedConfig.h"
#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Dataflow/IR/DataflowDialect.h"
#include "Fabric/Artifact/FabricArtifactCodec.h"
#include "Fabric/IR/OperationResourceContract.h"
#include "Fabric/Identity/FabricPhysicalTiming.h"
#include "Mapping/Artifact/MappingArtifact.h"
#include "Mapping/Artifact/MappingConstraintSet.h"
#include "Mapping/IR/MappingDialect.h"
#include "Mapping/Tech/TechMappingConfig.h"
#include "Mapping/Tech/TechMappingGenerator.h"
#include "PnR/CorrectionEnvironment.h"
#include "PnR/PnrConfig.h"
#include "PnR/SpatialPnrProblem.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <limits>

namespace {

using loom::ArtifactIdentity;
using loom::ArtifactRootReference;
using loom::ArtifactSchemaDescriptor;
using loom::ArtifactStore;
using loom::ResolvedConfig;
using loom::ResolvedPnrViolationKind;
namespace adg = loom::adg;
namespace lfabric = loom::fabric;
namespace lmapping = loom::mapping;
namespace pnr = loom::pnr;

[[noreturn]] void fail(const llvm::Twine &message) {
  llvm::errs() << "correction environment fixture: " << message << '\n';
  std::exit(1);
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    fail(llvm::toString(value.takeError()));
  return std::move(*value);
}

void require(llvm::Error error) {
  if (error)
    fail(llvm::toString(std::move(error)));
}

::dataflow::CanonicalDataflowArtifact buildJoin(mlir::MLIRContext &context) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @join(%start: none, %a: i32, %b: i32)
      -> (i32, i32, i32)
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 3, 0, 0>} {
    %joined:3 = dataflow.sync %start, %a, %b : (none, i32, i32) -> (none, i32, i32)
    dataflow.graph.return values(%joined#1, %joined#2, %a : i32, i32, i32)
        streams() memories() complete(%joined#0 : none)
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the join Dataflow");
  return take(::dataflow::finalizeCanonicalDataflow(*module));
}

/// Two interchangeable sync PEs reached over buffered paths of different
/// lengths, so the one anchor has two placements with distinct timing.
lfabric::FinalizedFabricRoot buildTwoPlacementFabric(ArtifactStore &store) {
  const auto bits = take(adg::PortType::bits(128));
  const auto narrow = take(adg::PortType::bits(32));
  adg::DesignBuilder design(store);
  auto core = take(design.createSpatialCore("correction-two-placements",
                                            {bits, bits, bits},
                                            {bits, bits, bits, bits}));
  const auto buffered = [&](adg::SpatialValue value, unsigned depth) {
    return take(core.addFifo(value, {bits, depth, false, std::nullopt}))
        .value();
  };
  const auto addSwitch = [&](std::vector<adg::SpatialValue> values,
                             unsigned outputs,
                             std::vector<std::vector<std::uint32_t>> inputs) {
    return take(core.addSwitch(
        values, adg::SwitchSpec::spatial(
                    std::vector<adg::PortType>(values.size(), bits),
                    std::vector<adg::PortType>(outputs, bits), inputs)));
  };
  auto late = take(core.input(0));
  for (unsigned stage = 0; stage != 6; ++stage)
    late = buffered(late, 1);
  const auto splitA = addSwitch({take(core.input(1))}, 3, {{0}, {0}, {0}});
  const auto splitB = addSwitch({take(core.input(2))}, 2, {{0}, {0}});
  const std::vector<std::vector<std::uint32_t>> alternatives(2, {0, 1});
  const auto first =
      addSwitch({buffered(splitA[0], 1), buffered(buffered(splitA[1], 1), 1)},
                alternatives.size(), alternatives);
  auto longDetour = splitB[1];
  for (unsigned stage = 0; stage != 12; ++stage)
    longDetour = addSwitch({longDetour}, 1, {{0}})[0];
  const auto second =
      addSwitch({buffered(splitB[0], 1), buffered(longDetour, 6)},
                alternatives.size(), alternatives);
  const auto addSync = [&](llvm::ArrayRef<adg::SpatialValue> inputs) {
    auto pe = take(core.addPe(
        inputs, adg::PeSpec::spatial({bits, bits, bits}, {bits, bits, bits})));
    auto fu = take(
        pe.addFu({take(pe.input(0)), take(pe.input(1)), take(pe.input(2))},
                 adg::FuSpec{{narrow, narrow, narrow}, {bits, bits, bits}}));
    auto sync = take(fu.addOperation(
        {take(fu.input(0)), take(fu.input(1)), take(fu.input(2))},
        adg::OperationCapabilitySpec{
            ::fabric::ImplementationFamilyId::TokenSync,
            ::fabric::RoutedTokenParams{128, 3},
            {::dataflow::OperationSchemaId::DataflowSync},
            {narrow, narrow, narrow},
            ::fabric::oneCycleElasticOperationResourceContract()}));
    require(fu.addCapabilityTemplate({{sync}, {}}));
    require(fu.close(
        {take(sync.output(0)), take(sync.output(1)), take(sync.output(2))}));
    require(pe.close());
    return std::array{take(pe.output(0)), take(pe.output(1)),
                      take(pe.output(2))};
  };
  const auto branch = addSwitch({late}, 2, {{0}, {0}});
  const auto a = addSync({branch[0], first[0], second[0]});
  const auto b = addSync({branch[1], first[1], second[1]});
  std::array<adg::SpatialValue, 3> output;
  for (unsigned i = 0; i != output.size(); ++i)
    output[i] = addSwitch({a[i], b[i]}, 1, {{0, 1}})[0];
  require(
      core.close({buffered(output[0], 1), output[1], output[2], splitA[2]}));
  return take(std::move(design).finalize()).roots().front();
}

/// The annealing counterpart of the learned config below.
ResolvedConfig annealingConfig() {
  ResolvedConfig resolved = loom::defaultResolvedConfig();
  resolved.dse.techMapping.candidatePublicationLimit = 1;
  resolved.dse.spatialPnr.temporaryViolations.admitted = {
      ResolvedPnrViolationKind::UnroutedObligation,
      ResolvedPnrViolationKind::CapacityOveruse};
  auto &search = resolved.dse.spatialPnr.search;
  search.initializer.seedAttemptCount = 4;
  search.routing.negotiationIterationLimit = 8;
  search.annealingSearch().actionProposal = {0, 1, 0};
  search.annealingSearch().annealing.calibrationProposalCount = 1;
  search.annealingSearch().annealing.fallbackTemperature = 1;
  search.annealingSearch().annealing.minimumTemperature = 1;
  search.annealingSearch().annealing.coolingRatio = {1, 2};
  search.annealingSearch().annealing.proposalsPerLevelBase = 1;
  search.annealingSearch().annealing.proposalsPerMovableDecision = 0;
  search.exactRepair = {loom::ResolvedPnrExactRepairKind::Disabled, 0, 0};
  search.completionGoal =
      loom::ResolvedPnrCompletionGoal::ExhaustConfiguredWork;
  // Violation level first, then the operand-arrival measure level.
  auto &catalogs = resolved.dse.objectiveCatalogs;
  const auto mismatch =
      loom::resolvedPnrViolationKindCount +
      static_cast<std::uint32_t>(
          pnr::MappingMeasureKind::OperandArrivalMismatchCycles);
  catalogs.weightedLevels = {{{{mismatch, 1}}}, {{{0, 1}, {1, 1}}}};
  catalogs.totalOrderings = {{{1, 0}}};
  resolved.dse.spatialPnr.objectiveSelection = {0, 1};
  return resolved;
}

ResolvedConfig learnedConfig(const ResolvedConfig &annealing,
                             std::uint64_t stepLimitFloor) {
  auto learned = annealing;
  learned.dse.spatialPnr.search.searchMode = loom::ResolvedSpatialPnrSlotSearch{
      loom::ResolvedPnrCorrectionPolicy{stepLimitFloor, 0, 3}};
  return learned;
}

llvm::json::Object configJson(const pnr::ResolvedPnrConfigView &config) {
  return llvm::json::Object{
      {"descriptor", llvm::toHex(config.schemaDescriptorBytes(), true)},
      {"bytes", llvm::toHex(config.canonicalViewBytes(), true)},
      {"digest", llvm::toHex(config.digest().bytes(), true)}};
}

llvm::json::Object referenceJson(const ArtifactSchemaDescriptor &schema,
                                 const ArtifactIdentity &identity) {
  return llvm::json::Object{
      {"schema_identity", schema.identity.str()},
      {"schema_version",
       llvm::json::Array{schema.version.major, schema.version.minor}},
      {"artifact", llvm::toHex(identity.bytes(), true)}};
}

llvm::json::Object referenceJson(const ArtifactRootReference &reference) {
  return llvm::json::Object{
      {"schema_identity", reference.schemaIdentity},
      {"schema_version", llvm::json::Array{reference.schemaVersion.major,
                                           reference.schemaVersion.minor}},
      {"artifact", llvm::toHex(reference.artifact.bytes(), true)}};
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    fail("usage: loom-correction-environment-fixture <store-directory>");
  ArtifactStore store(argv[1]);
  mlir::DialectRegistry registry;
  registry.insert<::dataflow::DataflowDialect, mlir::arith::ArithDialect,
                  ::mapping::MappingDialect, mlir::DLTIDialect,
                  mlir::func::FuncDialect, mlir::LLVM::LLVMDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);

  const auto dataflowArtifact = buildJoin(context);
  (void)take(::dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  const auto &dataflow = dataflowArtifact.view();
  const auto fabric = buildTwoPlacementFabric(store);
  const auto annealing = annealingConfig();
  const auto learned = learnedConfig(annealing, 4);
  // A step limit beyond the correction run's native decision capacity.
  const auto unbounded =
      learnedConfig(annealing, std::numeric_limits<std::uint64_t>::max());

  const auto techConfig =
      take(lmapping::projectResolvedTechMappingConfigView(learned));
  const std::array<::dataflow::GraphRef, 1> covers = {
      dataflow.graphs().front().ref};
  auto techOutcome = lmapping::generateTechMappings(
      {dataflow, covers, fabric.view(), techConfig, store});
  const auto *generated =
      std::get_if<lmapping::GeneratedTechMappings>(&techOutcome);
  if (!generated || generated->candidates.size() != 1)
    fail("TechMapping did not publish exactly one candidate");
  const auto tech =
      take(lmapping::importTechMapping(generated->candidates.front(), store));
  const auto constraints =
      take(lmapping::finalizeEmptySpatialMappingConstraintSet(
          dataflow, tech.view(), fabric.view(), store));
  const auto timing = take(
      lfabric::projectNormalizedFabricPhysicalTimingProfile(fabric.view()));
  const auto timingRef =
      take(lfabric::publishFabricPhysicalTimingProfile(timing, store));
  const auto learnedView =
      take(pnr::projectResolvedSpatialPnrConfigView(learned));
  const auto annealingView =
      take(pnr::projectResolvedSpatialPnrConfigView(annealing));
  const auto problem = take(
      pnr::freezeSpatialPnrProblem(dataflow, tech.view(), fabric.view(), timing,
                                   learnedView, constraints.view()));

  llvm::json::Object output{
      {"config", configJson(learnedView)},
      {"counterpart", configJson(annealingView)},
      {"unbounded_config",
       configJson(take(pnr::projectResolvedSpatialPnrConfigView(unbounded)))},
      {"problem",
       llvm::json::Object{
           {"dataflow", referenceJson(::dataflow::canonicalDataflowSchema,
                                      problem->dataflowIdentity())},
           {"tech_mapping", referenceJson(lmapping::mappingArtifactSchema,
                                          problem->techMappingIdentity())},
           {"fabric", referenceJson(lfabric::fabricArtifactSchema,
                                    problem->fabricIdentity())},
           {"constraints", referenceJson(lmapping::mappingConstraintSetSchema,
                                         problem->constraintSetIdentity())},
           {"physical_timing_profile", referenceJson(timingRef)},
           {"physical_timing_digest",
            llvm::toHex(problem->routing().physicalTimingProfileDigestBytes(),
                        true)}}}};
  llvm::outs() << llvm::json::Value(std::move(output)) << '\n';
  return 0;
}
