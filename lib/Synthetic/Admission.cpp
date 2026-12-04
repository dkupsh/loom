#include "Synthetic/Generation.h"

#include "Emission.h"
#include "Manifest.h"
#include "Profile.h"

#include "ADG/Builtin.h"
#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Dataflow/IR/DataflowGraphValidation.h"
#include "Frontend/Compilation/OwnershipCandidateGenerator.h"
#include "Frontend/Compilation/StructuredSpecialMathAccuracy.h"
#include "Frontend/Raising/StructuredRaising.h"

#include "mlir/IR/Diagnostics.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <atomic>
#include <set>
#include <thread>
#include <tuple>

namespace loom::synthetic {
namespace {

// A workload is compiled at most this many times: its request and the
// retries its size misses lead to.
constexpr unsigned maximumAttempts = 5;

using detail::Emission;
using llvm::StringRef;
using llvm::json::Array;
using llvm::json::Object;

std::string path(StringRef directory, StringRef name) {
  llvm::SmallString<256> result(directory);
  llvm::sys::path::append(result, name);
  return result.str().str();
}

llvm::Expected<std::string> absoluteDirectory(StringRef directory) {
  llvm::SmallString<256> output(directory);
  if (auto ec = llvm::sys::fs::make_absolute(output))
    return llvm::createStringError(ec, output);
  llvm::sys::path::remove_dots(output, true);
  return output.str().str();
}

std::string attemptDirectory(StringRef root, StringRef workload,
                             std::size_t ordinal) {
  return path(path(path(root, "workloads"), workload),
              "attempt-" + std::to_string(ordinal));
}

Digest digestBytes(StringRef bytes) {
  llvm::SHA256 hash;
  hash.update(bytes);
  return hash.final();
}

enum class AddressPreference { Default, Wide, Pointer };

AddressPreference addressPreference(const WorkloadTree &tree) {
  if (const auto *instance = std::get_if<ArchetypeInstance>(&tree.node)) {
    using A = SyntheticArchetype;
    switch (instance->archetype()) {
    case A::Strided:
    case A::ScatterUpdate:
    case A::TableLookup:
    case A::Worklist:
      return AddressPreference::Pointer;
    case A::MemoryCarried:
      return AddressPreference::Wide;
    default:
      return AddressPreference::Default;
    }
  }
  auto preference = AddressPreference::Default;
  for (const auto &child : tree.children)
    preference = std::max(preference, addressPreference(child));
  return preference;
}

llvm::Expected<frontend::MaterializedStructuredOwnershipCandidate>
selectExactMath(frontend::MaterializedStructuredOwnershipCandidate candidate) {
  for (;;) {
    auto domain = frontend::enumerateStructuredSpecialMathAccuracyDecisions(
        candidate.structuredProgram);
    if (!domain)
      return domain.takeError();
    if (domain->empty())
      return candidate;
    auto exact = llvm::find_if(*domain, [](const auto &decision) {
      return decision.accuracy == SpecialMathAccuracyTier::CorrectlyRounded;
    });
    if (exact == domain->end())
      return llvm::createStringError(
          std::errc::invalid_argument,
          "frontend does not offer exact special math");
    auto child = frontend::materializeStructuredSpecialMathAccuracyDecision(
        std::move(candidate), *exact);
    if (!child)
      return child.takeError();
    candidate = std::move(*child);
  }
}

llvm::Expected<adg::FinalizedFabricDesign> buildAdmissionFabric() {
  llvm::SmallString<128> directory;
  if (auto ec = llvm::sys::fs::createUniqueDirectory("loom-synthetic-fabric",
                                                    directory))
    return llvm::createStringError(ec, "cannot create synthetic Fabric store");
  llvm::scope_exit cleanup(
      [&] { (void)llvm::sys::fs::remove_directories(directory); });
  ArtifactStore store(directory, ArtifactStore::Durability::Transient);
  return adg::buildBuiltinTarget(store, adg::BuiltinTargetPreset::Small);
}

llvm::Expected<lowering::ProjectedCanonicalDataflow>
compileSynthetic(const GenerationOptions &options, StringRef directory,
                 const WorkloadTree &tree,
                 const fabric::FinalizedFabricRoot &fabric) {
  std::string mapping = "-ffile-prefix-map=" + directory.str() + "=/synthetic";
  std::string source = path(directory, detail::sourceName);
  llvm::SmallVector<StringRef, 16> arguments(detail::frontendFlags());
  arguments.append(
      {mapping, "-fdebug-compilation-dir=/synthetic", source, "-o", "-"});
  auto compiled = detail::execute(options.loomCc, arguments);
  if (!compiled)
    return compiled.takeError();
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  auto module =
      llvm::parseIR(llvm::MemoryBufferRef(*compiled, "/synthetic/workload.ll"),
                    diagnostic, context);
  if (!module)
    return llvm::createStringError(
        std::make_error_code(std::errc::invalid_argument),
        diagnostic.getMessage());
  auto raised = raising::raiseLlvmModuleToStructuredProgramWithProjection(
      std::move(module));
  if (!raised)
    return raised.takeError();
  auto callables =
      frontend::resolveDefinedLlvmCallables(raised->artifact, {"kernel"});
  if (!callables)
    return callables.takeError();
  auto decisions = frontend::enumerateSpatialOwnershipDecisionDomain(
      raised->artifact, callables->front());
  if (!decisions)
    return decisions.takeError();
  const auto preference = addressPreference(tree);
  if (preference != AddressPreference::Default)
    std::stable_partition(decisions->begin(), decisions->end(),
                          [&](const auto &decision) {
                            if (preference == AddressPreference::Pointer)
                              return decision.isPointerAddressed();
                            return decision.rootRelativeIndexWidth() == 64;
                          });
  std::string errors, diagnostics;
  auto capture = [&](mlir::Diagnostic &detail) {
    llvm::raw_string_ostream stream(diagnostics);
    stream << '\n' << detail.getLocation() << ": ";
    detail.print(stream);
    return mlir::success();
  };
  mlir::ScopedDiagnosticHandler ownershipDiagnostics(
      raised->artifact.module()->getContext(), capture);
  auto addDiagnostic = [&](llvm::Error error) {
    if (!errors.empty())
      errors += '\n';
    errors += llvm::toString(std::move(error));
    errors += diagnostics;
  };
  for (const auto &decision : *decisions) {
    diagnostics.clear();
    auto candidate = frontend::materializeStructuredSpatialOwnershipDecision(
        InvocationRuntime::NativeJit, raised->artifact, {callables->front()},
        decision, fabric,
        /*entrySymbol=*/{}, raised->sourceProvenance);
    if (!candidate) {
      addDiagnostic(candidate.takeError());
      continue;
    }
    auto exact = selectExactMath(std::move(*candidate));
    if (!exact) {
      addDiagnostic(exact.takeError());
      continue;
    }
    mlir::ScopedDiagnosticHandler loweringDiagnostics(
        exact->structuredProgram.module()->getContext(), capture);
    auto lowered =
        lowering::lowerStructuredProgramToCanonicalDataflowWithProjection(
            exact->structuredProgram, {}, {}, exact->sourceProvenance);
    if (!lowered) {
      auto error = lowered.takeError();
      if (error.isA<dataflow::GraphValidationBudgetExceeded>())
        return std::move(error);
      addDiagnostic(std::move(error));
      continue;
    }
    if (!lowered->artifact.view().graphs().empty())
      return lowered;
  }
  return llvm::createStringError(
      std::make_error_code(std::errc::invalid_argument),
      "ordinary frontend produced no graph\n" + errors);
}

struct OracleRun {
  std::string expected;
  std::string error;
};

OracleRun runOracle(const GenerationOptions &options, StringRef directory) {
  auto source = path(directory, detail::sourceName);
  auto executable = path(directory, "temporary.host");
  llvm::FileRemover cleanup(executable);
  llvm::SmallVector<StringRef, 16> arguments(detail::oracleFlags());
  arguments.append({source, "-o", executable});
  auto built = detail::execute(options.clang, arguments, directory);
  if (!built)
    return {"", llvm::toString(built.takeError())};
  auto expected = detail::execute(executable, {});
  if (!expected)
    return {"", llvm::toString(expected.takeError())};
  StringRef checksum(*expected);
  if (!checksum.consume_back("\n") || checksum.empty() ||
      !llvm::all_of(checksum, [](char c) { return c >= '0' && c <= '9'; }))
    return {"", "host output is not a decimal checksum followed by newline"};
  auto actual = detail::execute(executable, {});
  if (!actual)
    return {std::move(*expected), llvm::toString(actual.takeError())};
  if (*actual != *expected)
    return {std::move(*expected),
            "repeat execution produced a different checksum"};
  return {std::move(*expected), ""};
}

llvm::Expected<std::vector<ShapeWitness>>
matchInstances(const lowering::ProjectedCanonicalDataflow &lowered,
               const Emission &emission) {
  std::vector<InstanceSourceRange> ranges;
  ranges.reserve(2 * emission.instances.size());
  for (const auto &instance : emission.instances) {
    ranges.push_back(
        {detail::sourceLocation, instance.range.first, instance.range.last});
    ranges.push_back(
        {detail::sourceName, instance.range.first, instance.range.last});
  }
  std::vector<InstanceSource> locations;
  for (std::size_t i = 0; i < ranges.size(); i += 2)
    locations.push_back(
        {llvm::ArrayRef<InstanceSourceRange>(ranges).slice(i, 2)});
  const auto &view = lowered.artifact.view();
  auto actors =
      attributeWitnessActors(view, lowered.sourceProvenance, locations);
  if (!actors)
    return actors.takeError();
  std::vector<ShapeWitness> witnesses;
  for (auto [index, instance] : llvm::enumerate(emission.instances)) {
    auto witness = findShapeWitness(view, (*actors)[index], instance.shape);
    if (!witness)
      return witness.takeError();
    if (!*witness)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "instance %zu has no surviving shape witness (%zu owned actors)",
          index, (*actors)[index].size());
    witnesses.push_back(std::move(**witness));
  }
  return witnesses;
}

Array lineRange(detail::LineRange range) {
  return Array{range.first, range.last};
}

Array describeEmission(const Emission &emission) {
  Array instances;
  for (const auto &instance : emission.instances) {
    Object data{{"source_lines", lineRange(instance.range)}};
    if (instance.dagEdges)
      data["dag_edges"] = *instance.dagEdges;
    if (const auto &scatter = instance.scatter)
      data["scatter"] =
          Object{{"initialization_lines", lineRange(scatter->initialization)},
                 {"measured_lines", lineRange(scatter->measured)},
                 {"initialization_updates", scatter->initializationUpdates},
                 {"measured_updates", scatter->measuredUpdates},
                 {"conflicts", scatter->conflicts}};
    instances.push_back(std::move(data));
  }
  return instances;
}

void normalize(std::string &diagnostic, StringRef directory) {
  std::size_t position = 0;
  while ((position = diagnostic.find(directory.str(), position)) !=
         std::string::npos) {
    diagnostic.replace(position, directory.size(), "/synthetic");
    position += StringRef("/synthetic").size();
  }
}

llvm::Expected<std::optional<AdmittedWorkload>>
attemptWorkload(const GenerationOptions &options, StringRef directory,
                WorkloadAttempt &attempt, std::uint64_t target,
                std::uint64_t seed, const ArtifactStore *store,
                const fabric::FinalizedFabricRoot &fabric) {
  if (auto ec = llvm::sys::fs::create_directories(directory))
    return llvm::createStringError(ec, directory);
  auto emission = detail::emitWorkload(attempt.realized, seed);
  attempt.emission = describeEmission(emission);
  if (auto error = detail::writeFile(path(directory, detail::sourceName),
                                     emission.source))
    return std::move(error);
  attempt.files.emplace(detail::sourceName.str(), digestBytes(emission.source));
  auto reject = [&](SyntheticRejection reason,
                    std::string diagnostic) -> std::optional<AdmittedWorkload> {
    normalize(diagnostic, directory);
    attempt.rejection = reason;
    attempt.diagnostic = std::move(diagnostic);
    return std::nullopt;
  };
  auto compiled = compileSynthetic(options, directory, attempt.realized, fabric);
  if (!compiled) {
    auto error = compiled.takeError();
    auto reason = error.isA<dataflow::GraphValidationBudgetExceeded>()
                      ? SyntheticRejection::ValidationBudgetExceeded
                      : SyntheticRejection::CompileFailed;
    return reject(reason, llvm::toString(std::move(error)));
  }
  auto oracle = runOracle(options, directory);
  if (!oracle.expected.empty()) {
    if (auto error =
            detail::writeFile(path(directory, "expected.txt"), oracle.expected))
      return std::move(error);
    attempt.files.emplace("expected.txt", digestBytes(oracle.expected));
  }
  if (!oracle.error.empty())
    return reject(SyntheticRejection::HostRunFailed, std::move(oracle.error));
  auto witnesses = matchInstances(*compiled, emission);
  if (!witnesses)
    return reject(SyntheticRejection::ShapeNotPreserved,
                  llvm::toString(witnesses.takeError()));
  auto signatures = computeSignatures(compiled->artifact.view());
  attempt.observedSize = signatures.size;
  if (!sizeWindow(target).contains(signatures.size))
    return reject(SyntheticRejection::SizeOutOfRange,
                  "compiled size outside 80–120% of target");
  if (store) {
    auto published = dataflow::publishCanonicalDataflow(compiled->artifact,
                                                         *store);
    if (!published)
      return published.takeError();
  }
  return AdmittedWorkload{std::move(signatures), std::move(*witnesses)};
}

// The attempt after a size rejection, or none when the sizing rule reaches
// only trees already attempted.
std::optional<WorkloadTree>
nextAttempt(llvm::ArrayRef<WorkloadAttempt> attempts, std::uint64_t target) {
  std::vector<SizedAttempt> sized;
  for (const auto &attempt : attempts)
    sized.push_back({&attempt.realized, *attempt.observedSize});
  return resize(sized, target);
}

llvm::Error generateOne(WorkloadRecord &record,
                        const GenerationOptions &options,
                        const ArtifactStore *store,
                        const fabric::FinalizedFabricRoot &fabric) {
  WorkloadTree realized = record.request.tree;
  for (unsigned ordinal = 0; ordinal < maximumAttempts; ++ordinal) {
    WorkloadAttempt attempt{std::move(realized), {}, {}, {}, {}, {}};
    auto admitted = attemptWorkload(
        options,
        attemptDirectory(options.outputDirectory, record.name, ordinal),
        attempt, record.request.targetSize, record.request.seed, store, fabric);
    if (!admitted)
      return admitted.takeError();
    record.attempts.push_back(std::move(attempt));
    const auto &last = record.attempts.back();
    if (*admitted) {
      record.admitted = std::move(**admitted);
      return llvm::Error::success();
    }
    record.rejection = last.rejection;
    if (last.rejection != SyntheticRejection::SizeOutOfRange ||
        ordinal + 1 == maximumAttempts)
      return llvm::Error::success();
    auto next = nextAttempt(record.attempts, record.request.targetSize);
    if (!next)
      return llvm::Error::success();
    realized = std::move(*next);
    record.rejection.reset();
  }
  llvm_unreachable("bounded attempt count");
}

struct OrderedRecord {
  std::string tree;
  WorkloadRecord record;
  auto key() const {
    return std::tie(tree, record.request.targetSize, record.request.seed);
  }
};

bool isNonzero(const Digest &digest) { return digest != Digest{}; }

} // namespace

std::string detail::workloadName(const WorkloadRequest &request) {
  return hexDigest(digestBytes(canonicalJson(serializeIdentity(request))));
}

llvm::Error detail::validateRecord(const WorkloadRecord &record) {
  auto invalid = [](StringRef message) {
    return llvm::createStringError(
        std::make_error_code(std::errc::invalid_argument), message);
  };
  if (auto error = validateRequest(record.request))
    return error;
  if (record.name != workloadName(record.request))
    return invalid("workload record name does not match its identity");
  if (record.attempts.empty() || record.attempts.size() > maximumAttempts ||
      record.admitted.has_value() == record.rejection.has_value() ||
      record.attempts.back().rejection != record.rejection ||
      record.duplicateTopology.has_value() !=
          (record.rejection == SyntheticRejection::DuplicateTopology) ||
      (record.duplicateTopology && !isNonzero(*record.duplicateTopology)))
    return invalid("invalid workload outcome or attempt sequence");
  WorkloadTree expected = record.request.tree;
  std::optional<Emission> emission;
  for (auto [ordinal, attempt] : llvm::enumerate(record.attempts)) {
    if (auto error = validateRequest(
            {attempt.realized, record.request.targetSize, record.request.seed}))
      return error;
    if (canonicalJson(serializeTree(expected)) !=
        canonicalJson(serializeTree(attempt.realized)))
      return invalid("attempt realized tree differs from deterministic sizing");
    emission = emitWorkload(attempt.realized, record.request.seed);
    if (attempt.emission != describeEmission(*emission))
      return invalid(
          "attempt source metadata differs from deterministic emission");
    const auto source = attempt.files.find(sourceName.str());
    const auto oracle = attempt.files.find("expected.txt");
    if (attempt.files.size() != 1u + (oracle != attempt.files.end()) ||
        source == attempt.files.end() ||
        source->second != digestBytes(emission->source) ||
        (oracle != attempt.files.end() && !isNonzero(oracle->second)))
      return invalid("invalid attempt file inventory or digest");
    using R = SyntheticRejection;
    const auto reason = attempt.rejection;
    if (reason && llvm::none_of(syntheticRejectionSpellings,
                                [&](const SyntheticRejectionSpelling &entry) {
                                  return entry.rejection == *reason;
                                }))
      return invalid("unknown workload rejection");
    const bool beforeOracle =
        reason == R::CompileFailed || reason == R::ValidationBudgetExceeded;
    const bool sized = !reason || reason == R::SizeOutOfRange ||
                       reason == R::DuplicateTopology;
    const bool hasOracle = oracle != attempt.files.end();
    if (sized != attempt.observedSize.has_value() ||
        (beforeOracle && hasOracle) ||
        (!beforeOracle && reason != R::HostRunFailed && !hasOracle) ||
        (attempt.diagnostic.empty() !=
         (!reason || reason == R::DuplicateTopology)))
      return invalid("attempt metadata is inconsistent with the failed check");
    if (sized &&
        (!*attempt.observedSize ||
         sizeWindow(record.request.targetSize)
                 .contains(*attempt.observedSize) ==
             (reason == R::SizeOutOfRange)))
      return invalid("attempt size is inconsistent with its outcome");
    // Generation stops exactly where the sizing rule does.
    std::optional<WorkloadTree> next;
    if (ordinal + 1 < maximumAttempts && reason == R::SizeOutOfRange)
      next =
          nextAttempt(llvm::ArrayRef(record.attempts).take_front(ordinal + 1),
                      record.request.targetSize);
    if (next.has_value() != (ordinal + 1 < record.attempts.size()))
      return invalid("incorrect workload size retry sequence");
    if (next)
      expected = std::move(*next);
  }
  if (!record.admitted)
    return llvm::Error::success();
  const auto &[signatures, witnesses] = *record.admitted;
  if (signatures.size != *record.attempts.back().observedSize ||
      !isNonzero(signatures.semantic.bytes()) ||
      !isNonzero(signatures.topology) || signatures.graphs.empty() ||
      witnesses.size() != emission->instances.size())
    return invalid("invalid admitted size, signatures or witness inventory");
  std::set<std::uint64_t> entities;
  std::optional<std::uint64_t> previous;
  for (const auto &graph : signatures.graphs) {
    if (!isNonzero(graph.topology) ||
        (previous && graph.graph.value() <= *previous) ||
        !entities.insert(graph.graph.value()).second)
      return invalid("invalid graph signatures");
    previous = graph.graph.value();
  }
  for (auto [index, witness] : llvm::enumerate(witnesses)) {
    if (witness.actors.empty() != std::holds_alternative<RandomDagShape>(
                                      emission->instances[index].shape))
      return invalid("invalid instance witness cardinality");
    previous.reset();
    for (const auto &actor : witness.actors) {
      if (actor.artifact != signatures.semantic ||
          (previous && actor.entity.value() <= *previous) ||
          !entities.insert(actor.entity.value()).second)
        return invalid("invalid or shared instance witness actor");
      previous = actor.entity.value();
    }
  }
  return llvm::Error::success();
}

llvm::Expected<SyntheticWorkloadManifest>
generateWorkloads(llvm::ArrayRef<WorkloadRequest> requests,
                  const GenerationOptions &options,
                  const ArtifactStore *store) {
  if (requests.empty() || !options.workers || options.outputDirectory.empty())
    return llvm::createStringError(
        std::errc::invalid_argument,
        "generation requires requests, a directory and workers");
  std::vector<OrderedRecord> ordered;
  for (const WorkloadRequest &request : requests) {
    if (auto error = validateRequest(request))
      return std::move(error);
    ordered.push_back(
        {canonicalJson(serializeTree(request.tree)),
         {detail::workloadName(request), request, {}, {}, {}, {}}});
  }
  llvm::sort(ordered, [](const auto &lhs, const auto &rhs) {
    return lhs.key() < rhs.key();
  });
  if (std::adjacent_find(ordered.begin(), ordered.end(),
                         [](const auto &lhs, const auto &rhs) {
                           return lhs.key() == rhs.key();
                         }) != ordered.end())
    return llvm::createStringError(std::errc::invalid_argument,
                                   "duplicate requested identity");
  if (auto error = detail::verifyProfile(options))
    return std::move(error);

  auto output = absoluteDirectory(options.outputDirectory);
  if (!output)
    return output.takeError();
  if (auto ec =
          llvm::sys::fs::create_directory(*output, /*IgnoreExisting=*/false))
    return llvm::createStringError(ec, *output);
  GenerationOptions resolved = options;
  resolved.outputDirectory = *output;

  auto fabric = buildAdmissionFabric();
  if (!fabric)
    return fabric.takeError();
  std::atomic_size_t next{0};
  std::vector<std::string> failures(ordered.size());
  auto worker = [&] {
    for (;;) {
      auto index = next.fetch_add(1, std::memory_order_relaxed);
      if (index >= ordered.size())
        return;
      if (auto error = generateOne(ordered[index].record, resolved, store,
                                   fabric->roots().front()))
        failures[index] = llvm::toString(std::move(error));
    }
  };
  std::vector<std::thread> workers;
  for (unsigned i = 1;
       i < std::min<std::size_t>(options.workers, ordered.size()); ++i)
    workers.emplace_back(worker);
  worker();
  for (auto &thread : workers)
    thread.join();
  for (const auto &failure : failures)
    if (!failure.empty())
      return llvm::createStringError(std::make_error_code(std::errc::io_error),
                                     failure);

  SyntheticWorkloadManifest manifest;
  std::set<Digest> topologies;
  for (auto &entry : ordered) {
    auto &record = entry.record;
    if (record.admitted &&
        !topologies.insert(record.admitted->signatures.topology).second) {
      record.duplicateTopology = record.admitted->signatures.topology;
      record.admitted.reset();
      record.rejection = SyntheticRejection::DuplicateTopology;
      record.attempts.back().rejection = record.rejection;
    }
    manifest.workloads.push_back(std::move(record));
  }
  auto pendingManifest = path(*output, "manifest.json.next");
  llvm::FileRemover cleanup(pendingManifest);
  if (auto error =
          detail::writeFile(pendingManifest, manifest.canonicalBytes()))
    return std::move(error);
  if (auto ec = llvm::sys::fs::rename(pendingManifest,
                                      path(*output, "manifest.json")))
    return llvm::createStringError(
        ec, "cannot publish synthetic workload manifest");
  return manifest;
}

llvm::Expected<dataflow::CanonicalDataflowArtifact>
compileAdmittedDataflow(const WorkloadRecord &record,
                        const GenerationOptions &options) {
  if (!record.admitted)
    return llvm::createStringError(std::errc::invalid_argument,
                                   "workload record is not admitted");
  if (auto error = detail::validateRecord(record))
    return std::move(error);
  if (auto error = detail::verifyProfile(options))
    return std::move(error);
  auto output = absoluteDirectory(options.outputDirectory);
  if (!output)
    return output.takeError();
  const auto &last = record.attempts.back();
  auto directory =
      attemptDirectory(*output, record.name, record.attempts.size() - 1);
  for (StringRef file :
       {detail::sourceName, llvm::StringLiteral("expected.txt")}) {
    auto expected = last.files.find(file.str());
    if (expected == last.files.end())
      return llvm::createStringError(
          std::errc::invalid_argument,
          "admitted attempt omits a source or oracle digest");
    auto actual = detail::digestFile(path(directory, file));
    if (!actual)
      return actual.takeError();
    if (*actual != expected->second)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "admitted attempt source or oracle digest differs");
  }
  auto fabric = buildAdmissionFabric();
  if (!fabric)
    return fabric.takeError();
  auto compiled =
      compileSynthetic(options, directory, last.realized, fabric->roots().front());
  if (!compiled)
    return compiled.takeError();
  auto signatures = computeSignatures(compiled->artifact.view());
  if (canonicalJson(serializeSignatures(signatures)) !=
      canonicalJson(serializeSignatures(record.admitted->signatures)))
    return llvm::createStringError(
        std::errc::invalid_argument,
        "recompiled Dataflow signatures or size differ from the manifest");
  auto witnesses = matchInstances(
      *compiled, detail::emitWorkload(last.realized, record.request.seed));
  if (!witnesses)
    return witnesses.takeError();
  for (auto [index, witness] : llvm::enumerate(*witnesses))
    if (witness.actors != record.admitted->witnesses[index].actors)
      return llvm::createStringError(
          std::errc::invalid_argument,
          "recompiled instance witness differs from the manifest");
  return std::move(compiled->artifact);
}

} // namespace loom::synthetic
