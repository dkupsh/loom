// Publishes one real correction problem into an Artifact store and prints the
// exact configs and problem references a Python environment adopts.
//
// Usage: loom-correction-environment-fixture <store-directory>

#include "../../python/loomml/SpatialEvaluationPublications.h"
#include "ADG/Builder.h"
#include "ADG/Builtin.h"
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
#include "PnR/SpatialPnrGenerator.h"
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

::dataflow::CanonicalDataflowArtifact
buildFeedback(mlir::MLIRContext &context) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>} {
  dataflow.graph private @feedback(%start: none, %phase: i1) -> ()
      attributes {input_segments = array<i32: 1, 0, 0>,
                  result_segments = array<i32: 0, 0, 0>} {
    %carried = dataflow.carry %phase, %start, %lanes#1 : none
    %lanes:2 = dataflow.demux %phase, %carried : (i1, none) -> (none, none)
    dataflow.graph.return values() streams() memories() complete(%lanes#0 : none)
  }
}
)mlir",
                                                        &context);
  if (!module)
    fail("cannot parse the feedback Dataflow");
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

::dataflow::CanonicalDataflowArtifact buildSyncChain(mlir::MLIRContext &context,
                                                     unsigned count) {
  std::string text;
  llvm::raw_string_ostream ir(text);
  ir << "module attributes {dlti.dl_spec = "
        "#dlti.dl_spec<#dlti.dl_entry<index, 64>>} {\n"
        "dataflow.graph private @sync_chain(%start: none, %a: i32) -> i32 "
        "attributes {input_segments = array<i32: 1, 0, 0>, "
        "result_segments = array<i32: 1, 0, 0>} {\n";
  for (unsigned i = 0; i != count; ++i) {
    ir << "%sync" << i << ":2 = dataflow.sync ";
    if (i)
      ir << "%sync" << i - 1 << "#0, %sync" << i - 1 << "#1";
    else
      ir << "%start, %a";
    ir << " : (none, i32) -> (none, i32)\n";
  }
  ir << "dataflow.graph.return values(%sync" << count - 1
     << "#1 : i32) streams() memories() complete(%sync" << count - 1
     << "#0 : none)\n}}\n";
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module)
    fail("cannot parse the sync chain");
  return take(::dataflow::finalizeCanonicalDataflow(*module));
}

/// Two independent lane switches and buffered PE outputs allow any chain
/// order while leaving each PE's resident claim exclusive.
lfabric::FinalizedFabricRoot buildSyncCrossbar(ArtifactStore &store,
                                               unsigned sites,
                                               unsigned bitWidth = 128) {
  const auto bits = take(adg::PortType::bits(bitWidth));
  const auto payload = take(adg::PortType::bits(32));
  const std::vector types(2, bits);
  adg::DesignBuilder design(store);
  auto core =
      take(design.createSpatialCore("correction-sync-crossbar", types, types));
  std::array<std::vector<adg::SpatialBackedge>, 2> feedback;
  std::array<std::vector<adg::SpatialValue>, 2> outputs;
  for (unsigned lane = 0; lane != types.size(); ++lane) {
    std::vector<adg::SpatialValue> inputs{take(core.input(lane))};
    for (unsigned i = 0; i != sites; ++i) {
      feedback[lane].push_back(take(core.createBackedge(bits)));
      inputs.push_back(feedback[lane].back().value());
    }
    auto ordinals = llvm::seq<unsigned>(inputs.size());
    std::vector<unsigned> sources(ordinals.begin(), ordinals.end());
    auto routes = take(core.addSwitch(
        inputs, adg::SwitchSpec::spatial(std::vector(inputs.size(), bits),
                                         std::vector(inputs.size(), bits),
                                         std::vector(inputs.size(), sources))));
    llvm::append_range(outputs[lane], routes.values());
  }
  for (unsigned i = 0; i != sites; ++i) {
    auto pe = take(core.addPe({outputs[0][i], outputs[1][i]},
                              adg::PeSpec::spatial(types, types)));
    auto fu = take(pe.addFu({take(pe.input(0)), take(pe.input(1))},
                            adg::FuSpec{{payload, payload}, types}));
    auto sync = take(fu.addOperation(
        {take(fu.input(0)), take(fu.input(1))},
        adg::OperationCapabilitySpec{
            ::fabric::ImplementationFamilyId::TokenSync,
            ::fabric::RoutedTokenParams{bitWidth, 2},
            {::dataflow::OperationSchemaId::DataflowSync},
            {payload, payload},
            ::fabric::oneCycleElasticOperationResourceContract()}));
    require(fu.addCapabilityTemplate({{sync}, {}}));
    require(fu.close({take(sync.output(0)), take(sync.output(1))}));
    require(pe.close());
    for (unsigned lane = 0; lane != types.size(); ++lane) {
      auto value = take(
          core.addFifo(take(pe.output(lane)), {bits, 1, false, std::nullopt}));
      require(
          core.resolveBackedge(std::move(feedback[lane][i]), value.value()));
    }
  }
  require(core.close({outputs[0].back(), outputs[1].back()}));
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

llvm::json::Object
problemJson(const ::dataflow::CanonicalDataflowArtifact &dataflowArtifact,
            const lfabric::FinalizedFabricRoot &fabric,
            const ResolvedConfig &config, const ArtifactStore &store,
            mlir::MLIRContext *proveEmptyDomain = nullptr) {
  (void)take(::dataflow::publishCanonicalDataflow(dataflowArtifact, store));
  const auto &dataflow = dataflowArtifact.view();
  const auto techConfig =
      take(lmapping::projectResolvedTechMappingConfigView(config));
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
  const auto constraints = [&] {
    if (!proveEmptyDomain)
      return take(lmapping::finalizeEmptySpatialMappingConstraintSet(
          dataflow, tech.view(), fabric.view(), store));
    const auto attr = [](const ArtifactIdentity &identity) {
      std::string text;
      llvm::raw_string_ostream stream(text);
      stream << "#mapping.artifact_identity<[";
      llvm::interleaveComma(identity.bytes(), stream, [&](auto byte) {
        stream << static_cast<int>(static_cast<std::int8_t>(byte));
      });
      stream << "]>";
      return text;
    };
    const std::string text =
        "module { mapping.constraints.spatial dataflow(" +
        attr(dataflow.identity()) + ") tech_mapping(" +
        attr(tech.view().identity()) + ") fabric(" +
        attr(fabric.view().identity()) +
        ") { mapping.constraint.domain_restriction "
        "projection(compute_placement) "
        "subject(#mapping.compute_realization_ref<" +
        std::to_string(tech.view().computeRealizations().front().entityId) +
        ">) admissible_domain([]) } }";
    auto module =
        mlir::parseSourceString<mlir::ModuleOp>(text, proveEmptyDomain);
    if (!module)
      fail("cannot parse the empty placement domain");
    return take(lmapping::finalizeSpatialMappingConstraintSet(
        *module->getOps<::mapping::ConstraintsSpatialOp>().begin(), dataflow,
        tech.view(), fabric.view(), store));
  }();
  const auto timing = take(
      lfabric::projectNormalizedFabricPhysicalTimingProfile(fabric.view()));
  const auto timingRef =
      take(lfabric::publishFabricPhysicalTimingProfile(timing, store));
  return llvm::json::Object{
      {"dataflow",
       referenceJson(::dataflow::canonicalDataflowSchema, dataflow.identity())},
      {"tech_mapping", referenceJson(generated->candidates.front())},
      {"fabric",
       referenceJson(lfabric::fabricArtifactSchema, fabric.view().identity())},
      {"constraints", referenceJson(constraints.reference())},
      {"physical_timing_profile", referenceJson(timingRef)},
      {"physical_timing_digest", llvm::toHex(timing.digest().bytes(), true)}};
}

void checkEvaluationPublications() {
  const auto config = loom::defaultResolvedConfig();
  const auto &catalogs = config.dse.objectiveCatalogs;
  const auto &ordering = config.dse.spatialPnr.objectiveSelection;
  const auto program =
      take(pnr::MappingObjectiveProgram::get(catalogs, ordering));
  const auto vectors = take(loom::dse::ObjectiveProgram::get(catalogs));
  auto good = vectors.makeVector();
  auto worse = vectors.makeVector();
  std::array<std::uint64_t, loom::resolvedPnrViolationKindCount> violations{};
  std::array<std::uint64_t, pnr::mappingMeasureKindCount> measures{};
  require(vectors.evaluate({violations, measures, {}}, good));
  measures[static_cast<unsigned>(
      pnr::MappingMeasureKind::OperandArrivalMismatchCycles)] = 1;
  require(vectors.evaluate({violations, measures, {}}, worse));
  if (take(program.compareSelectedRank(good, {}, worse, {})) >= 0)
    fail("fixture needs two different objective ranks");

  const auto reference = [](std::uint8_t byte) {
    std::array<std::uint8_t, 32> digest{};
    digest.fill(byte);
    const auto schema = lmapping::mappingArtifactSchema;
    return ArtifactRootReference{schema.identity.str(), schema.version,
                                 take(ArtifactIdentity::fromBytes(digest))};
  };
  const auto first = reference(3);
  const auto tied = reference(2);
  const auto better = reference(1);
  const auto unretained = reference(4);

  using Clock = loomml::EvaluationClock;
  using Publication = loomml::SpatialEvaluationPublication;
  const Clock::time_point deadline{std::chrono::milliseconds(10)};
  const Clock::duration tick{1};
  const std::array<Publication, 4> mixed{{
      {better, good, deadline + tick},
      {tied, worse, deadline - tick},
      {first, worse, deadline - 2 * tick},
      {unretained, good, deadline - 3 * tick},
  }};
  // The observer can report out of timestamp order across restart workers.
  const pnr::InterruptedSpatialPnrGeneration interrupted{
      {first, tied, better}, {}, {}, std::nullopt};
  const auto accepted = take(loomml::selectSpatialEvaluationPublications(
      mixed, interrupted.candidates, program, deadline));
  if (!accepted.best || accepted.best->root != tied ||
      accepted.first != deadline - 2 * tick)
    fail("expected the on-time interrupted Mapping, canonical tie and first "
         "time");
  const auto withMoreTime = take(loomml::selectSpatialEvaluationPublications(
      mixed, interrupted.candidates, program, deadline + 2 * tick));
  if (!withMoreTime.best || withMoreTime.best->root != better ||
      withMoreTime.first != accepted.first)
    fail("the better Mapping should win with sufficient budget");

  const std::array<Publication, 2> lateOnly{{
      {first, worse, deadline},
      {better, good, deadline + tick},
  }};
  const std::array lateRetained{first, better};
  const auto rejected = take(loomml::selectSpatialEvaluationPublications(
      lateOnly, lateRetained, program, deadline));
  if (rejected.best || rejected.first != Clock::time_point::max())
    fail("the late-only interrupted Mapping leaked into evaluation");
  const auto boundary = take(loomml::selectSpatialEvaluationPublications(
      llvm::ArrayRef(lateOnly).take_front(), interrupted.candidates, program,
      deadline));
  if (boundary.best || boundary.first != Clock::time_point::max())
    fail("a publication at the deadline leaked into evaluation");
  llvm::outs() << "deterministic publication admission passed (on-time "
                  "interruption, late better, late only, exact deadline, "
                  "canonical tie, out-of-order delivery)\n";
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && llvm::StringRef(argv[1]) == "--evaluation-publications") {
    checkEvaluationPublications();
    return 0;
  }
  const bool corpus = argc == 3 && llvm::StringRef(argv[2]) == "--corpus";
  const bool trace = argc == 3 && llvm::StringRef(argv[2]) == "--trace";
  const bool evaluation =
      argc == 3 && llvm::StringRef(argv[2]) == "--evaluation";
  if (argc == 4 && llvm::StringRef(argv[2]) == "--verify-spatial") {
    const auto identity = take(ArtifactIdentity::fromBytes(
        llvm::arrayRefFromStringRef(llvm::fromHex(argv[3]))));
    const auto schema = lmapping::mappingArtifactSchema;
    (void)take(lmapping::importSpatialMapping(
        {schema.identity.str(), schema.version, identity},
        ArtifactStore(argv[1])));
    return 0;
  }
  if (argc != 2 && !corpus && !trace && !evaluation)
    fail("usage: loom-correction-environment-fixture <store-directory> "
         "[--corpus|--trace|--evaluation]");
  ArtifactStore store(argv[1]);
  mlir::DialectRegistry registry;
  registry.insert<::dataflow::DataflowDialect, mlir::arith::ArithDialect,
                  ::mapping::MappingDialect, mlir::DLTIDialect,
                  mlir::func::FuncDialect, mlir::LLVM::LLVMDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);

  const auto encode = [](const ResolvedConfig &config) {
    return configJson(take(pnr::projectResolvedSpatialPnrConfigView(config)));
  };
  const auto annealing = annealingConfig();
  const auto learned = learnedConfig(annealing, 4);
  const auto unbounded =
      learnedConfig(annealing, std::numeric_limits<std::uint64_t>::max());
  llvm::json::Object output{
      {"config", encode(learned)},
      {"counterpart", encode(annealing)},
      {"unbounded_config", encode(unbounded)},
      {"step_limited_config", encode(learnedConfig(annealing, 2))},
      {"problem", problemJson(buildJoin(context),
                              buildTwoPlacementFabric(store), learned, store)}};
  if (trace) {
    const auto wide = buildSyncCrossbar(store, 2, 32768);
    const auto chain = buildSyncChain(context, 2);
    output["wide"] = problemJson(chain, wide, learned, store);
    output["proof"] = problemJson(chain, wide, learned, store, &context);
  }
  if (evaluation)
    output["wide"] =
        problemJson(buildSyncChain(context, 3),
                    buildSyncCrossbar(store, 3, 32768), learned, store);
  if (corpus) {
    adg::DesignBuilder feedbackDesign(store);
    auto feedbackCore = take(adg::expandBuiltinSpatialCore(
        feedbackDesign, adg::BuiltinTargetPreset::Small));
    require(feedbackCore.spatialCore.close(feedbackCore.outputs));
    const auto feedbackFabric = take(std::move(feedbackDesign).finalize());
    output["feedback"] = problemJson(
        buildFeedback(context), feedbackFabric.roots().front(), learned, store);
    constexpr unsigned chainLength = 9;
    const auto crossbar = buildSyncCrossbar(store, chainLength + 1);
    output["crossbar"] = problemJson(buildSyncChain(context, chainLength),
                                     crossbar, learned, store);
    output["small_crossbar"] =
        problemJson(buildSyncChain(context, 2), crossbar, learned, store);
    auto debt = learned;
    constexpr auto proofDebt = ResolvedPnrViolationKind::ProgressProofDebt;
    debt.dse.objectiveCatalogs.weightedLevels[1].terms.push_back(
        {static_cast<std::uint32_t>(proofDebt), 1});
    output["strict_debt_config"] = encode(debt);
    debt.dse.spatialPnr.temporaryViolations.admitted.push_back(proofDebt);
    output["admitted_debt_config"] = encode(debt);
    auto limited = annealing;
    limited.dse.spatialPnr.search.routing.endpointExpansionLimit = 1;
    limited.dse.spatialPnr.search.annealingSearch().actionProposal = {1, 0, 0};
    limited.dse.spatialPnr.search.annealingSearch()
        .annealing.proposalsPerLevelBase = 16;
    output["limited_counterpart"] = encode(limited);
    output["limited_config"] = encode(learnedConfig(limited, 4));
    auto routeBudget = limited;
    routeBudget.dse.spatialPnr.search.exactRepair = {
        loom::ResolvedPnrExactRepairKind::CpSat, 256, 1024, 1};
    output["route_budget_counterpart"] = encode(routeBudget);
    output["route_budget_config"] = encode(learnedConfig(routeBudget, 4));
    // An AnnealingFailure root does not name its counterpart, so this
    // counterpart admits the same root digests with different starts.
    auto recalibrated = limited;
    recalibrated.dse.spatialPnr.search.annealingSearch()
        .annealing.calibrationProposalCount = 2;
    output["recalibrated_counterpart"] = encode(recalibrated);
    auto unrepresentableCalibration = limited;
    unrepresentableCalibration.dse.spatialPnr.search.annealingSearch()
        .annealing.calibrationProposalCount =
        std::numeric_limits<std::uint64_t>::max();
    output["unrepresentable_calibration_counterpart"] =
        encode(unrepresentableCalibration);
    auto oversizedCalibration = limited;
    oversizedCalibration.dse.spatialPnr.search.annealingSearch()
        .annealing.calibrationProposalCount = UINT64_C(1) << 29;
    output["oversized_calibration_counterpart"] = encode(oversizedCalibration);
    auto allocationFailure = limited;
    auto &allocationPolicy =
        allocationFailure.dse.spatialPnr.search.annealingSearch().annealing;
    allocationPolicy.calibrationProposalCount = 4093;
    output["allocation_failure_counterpart"] = encode(allocationFailure);
    output["calibration_fault_bytes"] =
        static_cast<std::int64_t>(allocationPolicy.calibrationProposalCount *
                                  sizeof(loom::dse::ObjectiveWideValue));
    auto oversizedProposals = limited;
    oversizedProposals.dse.spatialPnr.search.annealingSearch()
        .annealing.proposalsPerMovableDecision =
        std::numeric_limits<std::uint64_t>::max();
    output["oversized_proposals_counterpart"] = encode(oversizedProposals);
    auto overflow = learned;
    overflow.dse.spatialPnr.search.searchMode =
        loom::ResolvedSpatialPnrSlotSearch{loom::ResolvedPnrCorrectionPolicy{
            4, std::numeric_limits<std::uint64_t>::max(), 3}};
    output["overflow_config"] = encode(overflow);
  }
  llvm::outs() << llvm::json::Value(std::move(output)) << '\n';
  return 0;
}
