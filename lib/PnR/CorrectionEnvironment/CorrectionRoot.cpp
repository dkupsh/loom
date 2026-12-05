#include "CorrectionEnvironmentInternal.h"

#include "Common/ArtifactLocalReference.h"
#include "Fabric/Artifact/FabricArtifact.h"
#include "Generator/SpatialPnrExecution.h"
#include "Generator/SpatialPnrRestart.h"
#include "PnR/SpatialAnnealingSearch.h"
#include "PnR/SpatialCanonicalSeed.h"
#include "PnR/SpatialPnrStages.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Endian.h"

#include <atomic>
#include <map>
#include <memory>
#include <mutex>

namespace loom::pnr {
namespace {

using namespace correction_detail;
using Failure = CorrectionEnvironmentFailure;
using Owner = InternalSpatialPnrGenerationReason;

using ProblemKey = std::vector<std::uint8_t>;
using SeedKey = std::pair<ProblemKey, std::uint32_t>;
using RootKey =
    std::tuple<SeedKey, std::size_t, std::vector<std::pair<PnrIndex, PnrIndex>>,
               std::optional<ComponentViewDigest::Storage>>;

llvm::Error generationError(const InternalSpatialPnrGeneration &failure) {
  Failure kind = Failure::OwnerInternal;
  if (failure.abort) {
    switch (*failure.abort) {
    case SpatialPnrExecutionAbort::ResourceExhausted:
      kind = Failure::ResourceExhausted;
      break;
    case SpatialPnrExecutionAbort::ArtifactIO:
      kind = Failure::ArtifactIO;
      break;
    case SpatialPnrExecutionAbort::ArtifactIntegrity:
      kind = Failure::ProblemImport;
      break;
    }
  }
  return llvm::make_error<CorrectionEnvironmentError>(kind, failure.diagnostic,
                                                      failure.reason);
}

bool isExecutionAbort(Failure kind) {
  return kind == Failure::ResourceExhausted || kind == Failure::ArtifactIO;
}

struct CachedError final {
  Failure kind;
  std::string diagnostic;
  std::optional<Owner> owner = std::nullopt;

  llvm::Error error() const {
    return llvm::make_error<CorrectionEnvironmentError>(kind, diagnostic,
                                                        owner);
  }

  static CachedError take(llvm::Error error) {
    CachedError saved{Failure::OwnerInternal, {}, Owner::Correction};
    llvm::handleAllErrors(
        std::move(error), [&](const CorrectionEnvironmentError &failure) {
          std::string message;
          llvm::raw_string_ostream stream(message);
          failure.log(stream);
          saved = {failure.kind(), std::move(message), failure.owner()};
        });
    return saved;
  }
};

template <typename Key, typename Value> class Memo final {
public:
  template <typename Build>
  llvm::Expected<Value> get(const Key &key, Build build) {
    std::shared_ptr<Entry> entry;
    {
      std::lock_guard<std::mutex> lock(mapMutex_);
      auto &slot = entries_[key];
      if (!slot)
        slot = std::make_shared<Entry>();
      entry = slot;
    }
    // Each identity is serialized independently, so unrelated problems can
    // be prepared concurrently. A caller keeps its entry alive across clear.
    std::lock_guard<std::mutex> lock(entry->mutex);
    if (!entry->value) {
      auto result = build();
      if (!result)
        return result.takeError();
      entry->value.emplace(std::move(*result));
    }
    return *entry->value;
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mapMutex_);
    entries_.clear();
  }

private:
  struct Entry final {
    std::mutex mutex;
    std::optional<Value> value;
  };
  std::mutex mapMutex_;
  std::map<Key, std::shared_ptr<Entry>> entries_;
};

struct RestartStart final {
  SpatialCandidateCapture capture;
  std::vector<dse::ObjectiveWideValue> measures;
  RootWork work;
};

using SeedResult = std::variant<RestartStart, CachedError>;
using RootResult = std::variant<PreparedCorrectionRootHandle, CachedError>;

ProblemKey keyFor(const ResolvedCorrectionEnvironmentView &view,
                  const CorrectionProblemRef &problem) {
  ProblemKey key;
  llvm::append_range(key, view.identity().fingerprint.bytes());
  llvm::append_range(key, view.config().digest().bytes());
  for (const auto *ref :
       {&problem.dataflow, &problem.techMapping, &problem.fabric,
        &problem.constraints, &problem.physicalTimingProfile})
    llvm::append_range(key, encodeArtifactRootReference(*ref));
  llvm::append_range(key, problem.physicalTimingDigest.bytes());
  return key;
}

CorrectionRootReplay replayFor(const ResolvedCorrectionEnvironmentView &view,
                               const CorrectionProblemRef &problem) {
  const auto &objective = mappingObjectiveRegistryDescriptor();
  const auto descriptor = view.config().schemaDescriptorBytes();
  return {std::string(descriptor.begin(), descriptor.end()),
          view.config().digest(),
          spatialPnrFreezeDescriptor().str(),
          objective.identity.str(),
          {objective.schemaMajor, objective.schemaMinor},
          problem.physicalTimingProfile,
          problem.physicalTimingDigest,
          spatialCorrectionDescriptor.str()};
}

llvm::Error problemImportError(llvm::Error error,
                               Owner owner = Owner::FrozenModelConstruction) {
  if (const auto kind = classifyArtifactError(error)) {
    switch (*kind) {
    case ArtifactErrorKind::Content:
      return fail(Failure::ProblemImport, llvm::toString(std::move(error)));
    case ArtifactErrorKind::StoreIO:
      return ownerError(owner, std::move(error));
    }
  }
  return fail(Failure::Precondition, llvm::toString(std::move(error)));
}

template <typename Run>
auto withProblemInputs(const CorrectionProblemRef &problem,
                       const ArtifactStore &store,
                       const ResolvedPnrConfigView &config, Run run)
    -> decltype(run(std::declval<SpatialPnrGenerationInputs>())) {
  auto dataflow = ::dataflow::importCanonicalDataflow(problem.dataflow, store);
  if (!dataflow)
    return problemImportError(dataflow.takeError());
  auto fabric = fabric::importEntireFabricRoot(problem.fabric, store);
  if (!fabric)
    return problemImportError(fabric.takeError());
  auto techMapping = mapping::importTechMapping(
      problem.techMapping, dataflow->view(), fabric->view(), store);
  if (!techMapping)
    return problemImportError(techMapping.takeError());
  auto constraints = mapping::importSpatialMappingConstraintSet(
      problem.constraints, dataflow->view(), techMapping->view(),
      fabric->view(), store);
  if (!constraints)
    return problemImportError(constraints.takeError());
  auto timing = fabric::importFabricPhysicalTimingProfile(
      problem.physicalTimingProfile, fabric->view(), store);
  if (!timing)
    return problemImportError(timing.takeError());
  if (timing->digest() != problem.physicalTimingDigest)
    return fail(Failure::ProblemImport,
                "physical timing profile digest mismatch");

  SpatialPnrGenerationInputs inputs{
      dataflow->view(), techMapping->view(), fabric->view(), *timing,
      config,           constraints->view(), store};
  inputs.emitTopologyQualityDiagnostic = false;
  return run(inputs);
}

llvm::Expected<CorrectionProblemAdmission>
freezeProblem(SpatialPnrGenerationInputs inputs,
              std::atomic<std::uint64_t> &problemFreezes) {
  const auto &policy = *inputs.config.policy().search.correctionPolicy();
  if (auto limit = spatialCorrectionInputStepLimit(policy, inputs.techMapping);
      !limit)
    return SpatialPnrGenerationOutcome{InvalidSpatialPnrGeneration{
        InvalidSpatialPnrGenerationReason::FrozenInput,
        {},
        llvm::toString(limit.takeError())}};

  ++problemFreezes;
  auto checked = prepareSpatialPnrRestarts(inputs);
  if (auto *ready = std::get_if<SpatialPnrPreparedProblem>(&checked))
    return std::move(ready->problem);
  if (auto *rejected = std::get_if<SpatialPnrGenerationOutcome>(&checked)) {
    if (const auto *error = std::get_if<InternalSpatialPnrGeneration>(rejected);
        error && error->abort)
      return generationError(*error);
    return std::move(*rejected);
  }
  return llvm::make_error<CorrectionEnvironmentError>(
      Failure::OwnerInternal,
      "uncontrolled pre-restart checks were interrupted",
      Owner::FrozenModelConstruction);
}

llvm::Expected<dse::ObjectiveVector>
coldObjective(const SpatialCandidateState &candidate) {
  if (auto error = candidate.verify())
    return error;
  return candidate.problem().objectiveProgram().evaluate(candidate);
}

llvm::Expected<RestartStart>
constructRestartStart(const ResolvedCorrectionEnvironmentView &view,
                      const FrozenSpatialPnrProblemHandle &problem,
                      std::uint32_t ordinal) {
  SpatialPathFinderSeedWorkSummary summary;
  auto seed = createPathFinderSpatialSeed(problem, ordinal, summary);
  if (!seed) {
    auto [kind, diagnostic] =
        detail::classifySpatialRestartSeedFailure(seed.takeError());
    using Kind = detail::SpatialRestartSeedFailureKind;
    switch (kind) {
    case Kind::ProvenInfeasible:
      return fail(Failure::SeedProvenInfeasible, diagnostic);
    case Kind::SemanticLimit:
      return fail(Failure::SeedWorkLimit, diagnostic);
    case Kind::Rejected:
      return fail(Failure::SeedRejected, diagnostic);
    case Kind::Interrupted:
    case Kind::Internal:
      return llvm::make_error<CorrectionEnvironmentError>(
          Failure::OwnerInternal, std::move(diagnostic),
          Owner::SeedConstruction);
    }
    llvm_unreachable("unknown Spatial seed failure");
  }
  auto objective = coldObjective(*seed->candidate);
  if (!objective)
    return ownerError(Owner::SeedConstruction, objective.takeError());
  auto measures = weightedLevels(problem->objectiveProgram(), *objective,
                                 view.measureLevels());
  if (!measures)
    return ownerError(Owner::SeedConstruction, measures.takeError());

  SpatialActionExecutorScratch executor;
  if (auto error = executor.prepare(*seed->candidate))
    return ownerError(Owner::SeedConstruction, std::move(error));
  auto capture = executor.captureCandidate();
  if (!capture)
    return ownerError(Owner::SeedConstruction, capture.takeError());
  RootWork work;
  const auto save = [&](SpatialPnrWorkKind kind, std::uint64_t planned,
                        std::uint64_t consumed) {
    work.planned[static_cast<unsigned>(kind)] = planned;
    work.consumed[static_cast<unsigned>(kind)] = consumed;
  };
  save(SpatialPnrWorkKind::SeedAttempt, summary.plannedSeedAttempts,
       summary.seedAttempts);
  save(SpatialPnrWorkKind::InitializerAssignment,
       summary.plannedInitializerAssignmentAttempts,
       summary.initializerAssignmentAttempts);
  save(SpatialPnrWorkKind::EndpointExpansion, summary.plannedEndpointExpansions,
       summary.endpointExpansions);
  save(SpatialPnrWorkKind::NegotiationIteration,
       summary.plannedNegotiationIterations, summary.negotiationIterations);
  save(SpatialPnrWorkKind::ConsecutiveNoProgressIteration,
       summary.plannedConsecutiveNoProgressIterations,
       summary.consecutiveNoProgressIterations);
  save(SpatialPnrWorkKind::NoProgressTrendTransition,
       summary.plannedNoProgressTrendTransitions,
       summary.noProgressTrendTransitions);
  return RestartStart{std::move(*capture), std::move(*measures), work};
}

llvm::Expected<SpatialCandidateStateHandle>
constructCandidate(const FrozenSpatialPnrProblemHandle &problem,
                   const CorrectionRootRecipe &recipe,
                   llvm::ArrayRef<ResolvedAssignmentBinding> assignment,
                   const ResolvedPnrConfigView *counterpart,
                   const SeedResult &seed,
                   SpatialActionExecutorScratch &executor, RootWork &work) {
  const auto ordinal = restartOrdinal(recipe);
  if (std::holds_alternative<CorrectionRestartStart>(recipe) ||
      std::holds_alternative<CorrectionAnnealingFailure>(recipe)) {
    if (const auto *error = std::get_if<CachedError>(&seed))
      return error->error();
    const auto &start = std::get<RestartStart>(seed);
    work = start.work;
    auto candidate = executor.restoreCandidate(start.capture, work.ledger());
    if (!candidate)
      return ownerError(Owner::SeedConstruction, candidate.takeError());
    if (std::holds_alternative<CorrectionAnnealingFailure>(recipe)) {
      SpatialAnnealingSearchScratch annealing;
      auto result = annealing.run(
          *candidate, ordinal, counterpart->policy().search.annealingSearch(),
          {}, work.ledger());
      if (!result) {
        auto error = result.takeError();
        if (error.isA<SpatialAnnealingScratchExhausted>())
          return llvm::make_error<CorrectionEnvironmentError>(
              Failure::ResourceExhausted, llvm::toString(std::move(error)),
              Owner::Annealing);
        return ownerError(Owner::Annealing, std::move(error));
      }
      if (result->interrupted)
        return llvm::make_error<CorrectionEnvironmentError>(
            Failure::OwnerInternal, "uncontrolled annealing was interrupted",
            Owner::Annealing);
      if (result->bestFeasibleIncumbentRestored)
        return fail(Failure::AnnealingFeasible,
                    "annealing retained a feasible incumbent");
      if (auto error = executor.prepare(**candidate, work.ledger()))
        return ownerError(Owner::Annealing, std::move(error));
    }
    return std::move(*candidate);
  }

  auto start = createSpatialCorrectionStart(problem, executor, work.ledger());
  if (!start)
    return ownerError(Owner::SeedConstruction, start.takeError());
  switch (start->kind) {
  case SpatialCorrectionStartKind::Interrupted:
    return llvm::make_error<CorrectionEnvironmentError>(
        Failure::OwnerInternal,
        "uncontrolled fixed-binding start was interrupted",
        Owner::SeedConstruction);
  case SpatialCorrectionStartKind::UnplacedRealizations:
    return fail(Failure::UnplacedRealizations,
                "fixed-binding start could not bind singletons");
  case SpatialCorrectionStartKind::Ready:
    break;
  }
  if (auto error = applyAssignment(*start->candidate, executor, assignment))
    return error;
  return std::move(start->candidate);
}

} // namespace

SpatialPnrGenerationOutcome generateSpatialMappingsFromRefs(
    const CorrectionProblemRef &problem, CorrectionConfigBytes config,
    const ArtifactStore &store, const SpatialPnrCorrectionInputs *correction,
    std::uint32_t workers,
    std::optional<std::uint64_t> maximumCandidatePublications,
    ExecutionControlView control, ExecutionResourceBudget budget,
    SpatialPnrPublicationObserver observePublication) {
  auto view = adoptResolvedSpatialPnrConfigView(config.descriptor, config.bytes,
                                                config.digest);
  if (!view)
    return SpatialPnrGenerationOutcome{InvalidSpatialPnrGeneration{
        InvalidSpatialPnrGenerationReason::FrozenInput,
        {},
        llvm::toString(view.takeError())}};
  auto outcome =
      withProblemInputs(problem, store, *view,
                        [&](SpatialPnrGenerationInputs inputs)
                            -> llvm::Expected<SpatialPnrGenerationOutcome> {
                          inputs.correction = correction;
                          inputs.candidateWorkerCount = workers;
                          inputs.maximumCandidatePublications =
                              maximumCandidatePublications;
                          inputs.executionControl = control;
                          inputs.executionBudget = budget;
                          inputs.observePublication = observePublication;
                          return generateSpatialMappings(inputs);
                        });
  if (outcome)
    return std::move(*outcome);
  auto failure = CachedError::take(outcome.takeError());
  if (failure.kind == Failure::ArtifactIO)
    return InternalSpatialPnrGeneration{Owner::FrozenModelConstruction,
                                        {},
                                        std::move(failure.diagnostic),
                                        SpatialPnrExecutionAbort::ArtifactIO};
  return InvalidSpatialPnrGeneration{
      InvalidSpatialPnrGenerationReason::FrozenInput,
      {},
      std::move(failure.diagnostic)};
}

std::uint32_t
correctionConstructionWorkerCount(const ResolvedPnrConfigView &counterpart,
                                  std::uint32_t requestedWorkers,
                                  std::uint64_t memoryBytes) {
  const auto calibrationBytes =
      SpatialAnnealingSearchScratch::calibrationReservationBytes(
          counterpart.policy().search.annealingSearch().annealing);
  if (!calibrationBytes)
    return requestedWorkers;
  return std::min(requestedWorkers, detail::memoryLimitedWorkerCount(
                                        memoryBytes, *calibrationBytes));
}

struct CorrectionRootCache::Storage final {
  Memo<ProblemKey, CorrectionProblemAdmission> problems;
  Memo<SeedKey, SeedResult> seeds;
  Memo<RootKey, RootResult> roots;
  std::atomic<std::uint64_t> problemFreezes{0};
  std::atomic<std::uint64_t> rootConstructions{0};
  std::atomic<std::uint64_t> restartStartConstructions{0};
};

CorrectionRootCache::CorrectionRootCache()
    : storage_(std::make_unique<Storage>()) {}

CorrectionRootCache::~CorrectionRootCache() = default;

CorrectionRootCache &CorrectionRootCache::process() {
  static CorrectionRootCache instance;
  return instance;
}

void CorrectionRootCache::releaseRoots() { storage_->roots.clear(); }

CorrectionRoot
PreparedCorrectionRoot::record(CorrectionFeasibilityLabel label) const {
  auto result = record_;
  result.feasibility = label;
  return result;
}

llvm::Expected<std::vector<std::uint8_t>> PreparedCorrectionRoot::start() const {
  std::vector<std::uint8_t> bytes;
  if (auto error = capture_.encode(bytes))
    return ownerError(Owner::Correction, std::move(error));
  for (const std::uint64_t consumed : facts_.consumedWork) {
    std::uint8_t word[sizeof(consumed)];
    llvm::support::endian::write64le(word, consumed);
    llvm::append_range(bytes, word);
  }
  return bytes;
}

llvm::Error verifyCorrectionProblemInputs(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionProblemRef &problem, const ArtifactStore &store) {
  return withProblemInputs(problem, store, view.config(), [](auto) -> llvm::Error {
    return llvm::Error::success();
  });
}

llvm::Expected<CorrectionProblemAdmission> CorrectionRootCache::prepareProblem(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionProblemRef &problem, const ArtifactStore &store) {
  return storage_->problems.get(keyFor(view, problem), [&] {
    return withProblemInputs(problem, store, view.config(), [&](auto inputs) {
      return freezeProblem(inputs, storage_->problemFreezes);
    });
  });
}

llvm::Expected<CorrectionCounterpartResult>
CorrectionRootCache::counterpartResult(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionProblemRef &ref, const ArtifactStore &store,
    const ResolvedPnrConfigView &counterpart) {
  if (auto error = view.validateCounterpart(counterpart))
    return std::move(error);
  auto admission = prepareProblem(view, ref, store);
  if (!admission)
    return admission.takeError();
  const auto *problem = std::get_if<FrozenSpatialPnrProblemHandle>(&*admission);
  if (!problem)
    return fail(Failure::ProblemRejected,
                "problem failed a provider pre-restart check");

  return withProblemInputs(
      ref, store, counterpart,
      [&](SpatialPnrGenerationInputs inputs)
          -> llvm::Expected<CorrectionCounterpartResult> {
        auto outcome = generateSpatialMappings(inputs);
        if (const auto *error =
                std::get_if<InternalSpatialPnrGeneration>(&outcome))
          return generationError(*error);
        if (std::holds_alternative<InterruptedSpatialPnrGeneration>(outcome))
          return llvm::make_error<CorrectionEnvironmentError>(
              Failure::OwnerInternal,
              "uncontrolled counterpart was interrupted", Owner::Annealing);
        const auto *generated = std::get_if<GeneratedSpatialMappings>(&outcome);
        CorrectionCounterpartResult result;
        if (const auto *incomplete =
                std::get_if<IncompleteSpatialPnrGeneration>(&outcome))
          result.terminationCause = incomplete->terminationCause;
        if (!generated)
          return result;
        result.terminationCause = generated->terminationCause;
        for (const auto &reference : generated->candidates) {
          auto mapped = mapping::importSpatialMapping(reference, store);
          if (!mapped)
            return problemImportError(mapped.takeError(),
                                      Owner::CandidateVerification);
          CorrectionAssignment assignment{{}, 0};
          for (const auto &binding : mapped->view().computeBindings())
            assignment.bindings.push_back(
                {mapping::TechComputeRealizationRef{binding.realization},
                 CorrectionComputeValueKey{binding.occurrence,
                                           binding.context}});
          for (const auto &binding : mapped->view().memoryEngineBindings())
            assignment.bindings.push_back(
                {mapping::TechMemoryRealizationRef{binding.realization},
                 binding.occurrence});
          auto resolved = resolveAssignment(**problem, assignment);
          if (!resolved)
            return ownerError(Owner::CandidateVerification,
                              resolved.takeError());
          CorrectionWitness witness{reference, {}, {}};
          for (const auto &binding : *resolved) {
            if (binding.domainSize > 1)
              witness.anchorBindings.push_back(witness.bindings.size());
            witness.bindings.push_back(binding.key);
          }
          result.witnesses.push_back(std::move(witness));
        }
        return result;
      });
}

llvm::Expected<PreparedCorrectionRootHandle> CorrectionRootCache::prepare(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionProblemRef &ref, const CorrectionRootRecipe &recipe,
    const ArtifactStore &store, const ResolvedPnrConfigView *counterpart) {
  const auto ordinal = restartOrdinal(recipe);
  if (ordinal >= view.config().policy().search.initializer.seedAttemptCount)
    return fail(Failure::RestartOrdinal,
                "root restart ordinal is outside C's slots");
  const bool isAnnealing =
      std::holds_alternative<CorrectionAnnealingFailure>(recipe);
  if (isAnnealing) {
    if (!counterpart)
      return fail(Failure::CounterpartConfig,
                  "root requires an annealing counterpart");
    if (auto error = view.validateCounterpart(*counterpart))
      return std::move(error);
  }

  auto admission = prepareProblem(view, ref, store);
  if (!admission)
    return admission.takeError();
  const auto *problem = std::get_if<FrozenSpatialPnrProblemHandle>(&*admission);
  if (!problem) {
    const auto &outcome = std::get<SpatialPnrGenerationOutcome>(*admission);
    if (const auto *internal =
            std::get_if<InternalSpatialPnrGeneration>(&outcome))
      return generationError(*internal);
    return llvm::make_error<CorrectionEnvironmentError>(
        Failure::ProblemRejected, "problem failed a provider pre-restart check",
        std::nullopt, outcome);
  }

  std::vector<ResolvedAssignmentBinding> assignment;
  CorrectionRootRecipe canonicalRecipe = recipe;
  if (const auto *listed = std::get_if<CorrectionAssignment>(&recipe)) {
    auto resolved = resolveAssignment(**problem, *listed);
    if (!resolved)
      return resolved.takeError();
    assignment = std::move(*resolved);
    auto &keys = std::get<CorrectionAssignment>(canonicalRecipe).bindings;
    keys.clear();
    for (const auto &binding : assignment)
      keys.push_back(binding.key);
  }
  SeedKey seedKey{keyFor(view, ref), ordinal};
  const auto build = [&]() -> llvm::Expected<PreparedCorrectionRootHandle> {
    ++storage_->rootConstructions;
    auto seed =
        storage_->seeds.get(seedKey, [&]() -> llvm::Expected<SeedResult> {
          ++storage_->restartStartConstructions;
          auto start = constructRestartStart(view, *problem, ordinal);
          if (!start) {
            auto saved = CachedError::take(start.takeError());
            if (isExecutionAbort(saved.kind))
              return saved.error();
            return saved;
          }
          return std::move(*start);
        });
    if (!seed)
      return seed.takeError();
    if (const auto *error = std::get_if<CachedError>(&*seed))
      if (error->kind == Failure::OwnerInternal)
        return error->error();
    SpatialActionExecutorScratch executor;
    RootWork work;
    auto candidate = constructCandidate(*problem, canonicalRecipe, assignment,
                                        counterpart, *seed, executor, work);
    if (!candidate)
      return candidate.takeError();
    auto objective = coldObjective(**candidate);
    if (!objective)
      return ownerError(Owner::Correction, objective.takeError());
    if (objective->codes() != executor.currentObjective().codes())
      return fail(Failure::Objective,
                  "cold and incremental start objectives differ");

    auto anchor =
        [&]() -> llvm::Expected<std::vector<dse::ObjectiveWideValue>> {
      if (const auto *start = std::get_if<RestartStart>(&*seed))
        return start->measures;
      return weightedLevels((*problem)->objectiveProgram(), *objective,
                            view.measureLevels());
    }();
    if (!anchor)
      return ownerError(Owner::Correction, anchor.takeError());

    auto capture =
        std::holds_alternative<CorrectionRestartStart>(canonicalRecipe)
            ? llvm::Expected<SpatialCandidateCapture>(
                  std::get<RestartStart>(*seed).capture)
            : executor.captureCandidate();
    if (!capture)
      return ownerError(Owner::Correction, capture.takeError());
    SpatialCorrectionRun run(ordinal);
    if (auto error = run.start(*capture))
      return ownerError(Owner::Correction, std::move(error));
    if (run.statistics().ending)
      return fail(Failure::RunStartEnding, "correction ends at run start");
    auto facts = rootFacts(**candidate, run.anchors().size(), work);
    if (!facts)
      return ownerError(Owner::Correction, facts.takeError());
    if (std::holds_alternative<CorrectionAssignment>(canonicalRecipe) &&
        facts->unplaced == 0) {
      const auto &admitted =
          view.config().policy().temporaryViolations.admitted;
      for (const auto &[kind, spelling] : mappingViolationDescriptors())
        if (facts->violations[static_cast<std::size_t>(kind)] != 0 &&
            !llvm::is_contained(admitted, kind))
          return fail(Failure::AssignmentIntrinsicInvalid,
                      "full assignment has a disallowed violation: " +
                          spelling);
    }

    return PreparedCorrectionRootHandle(new PreparedCorrectionRoot(
        {ref, std::move(canonicalRecipe), replayFor(view, ref),
         std::vector<std::uint64_t>(objective->codes().begin(),
                                    objective->codes().end()),
         std::move(*anchor), CorrectionFeasibilityLabel::Unknown},
        std::move(*facts), view.identity(), std::move(*capture)));
  };
  RootKey key{seedKey,
              recipe.index(),
              {},
              isAnnealing ? std::optional(counterpart->digest().bytes())
                          : std::nullopt};
  for (const auto &binding : assignment)
    std::get<2>(key).emplace_back(binding.realization, binding.value);
  auto result = storage_->roots.get(key, [&]() -> llvm::Expected<RootResult> {
    auto prepared = build();
    if (!prepared) {
      auto saved = CachedError::take(prepared.takeError());
      if (isExecutionAbort(saved.kind))
        return saved.error();
      return saved;
    }
    return std::move(*prepared);
  });
  if (!result)
    return result.takeError();
  if (const auto *error = std::get_if<CachedError>(&*result))
    return error->error();
  return std::get<PreparedCorrectionRootHandle>(std::move(*result));
}

llvm::Expected<PreparedCorrectionRootHandle> CorrectionRootCache::validate(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionEnvironmentIdentity &identity, const CorrectionRoot &record,
    const ArtifactStore &store, const ResolvedPnrConfigView *counterpart) {
  if (auto error = view.validateIdentity(identity))
    return std::move(error);
  if (!(record.replay == replayFor(view, record.problem)))
    return fail(Failure::ReplayDescriptor,
                "recorded root replay does not match");
  auto prepared =
      prepare(view, record.problem, record.recipe, store, counterpart);
  if (!prepared)
    return prepared.takeError();
  if ((*prepared)->record_.objectiveCodes != record.objectiveCodes)
    return fail(Failure::Objective, "recorded root objective does not match");
  if ((*prepared)->record_.qualityAnchor != record.qualityAnchor)
    return fail(Failure::QualityAnchor,
                "recorded root quality anchor does not match");
  return std::move(*prepared);
}

llvm::Expected<PreparedCorrectionRootHandle> CorrectionRootCache::restore(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionEnvironmentIdentity &identity, const CorrectionRoot &record,
    llvm::ArrayRef<std::uint8_t> start, const ArtifactStore &store) {
  if (auto error = view.validateIdentity(identity))
    return std::move(error);
  if (!(record.replay == replayFor(view, record.problem)))
    return fail(Failure::ReplayDescriptor,
                "recorded root replay does not match");
  auto admission = prepareProblem(view, record.problem, store);
  if (!admission)
    return admission.takeError();
  const auto *problem = std::get_if<FrozenSpatialPnrProblemHandle>(&*admission);
  if (!problem)
    return fail(Failure::MalformedStart,
                "persisted start names a problem that fails its checks");
  const auto malformed = [](const llvm::Twine &reason) {
    return fail(Failure::MalformedStart, "persisted start " + reason);
  };

  llvm::ArrayRef<std::uint8_t> bytes = start;
  auto capture = SpatialCandidateCapture::decode(*problem, bytes);
  if (!capture)
    return malformed("does not decode: " +
                     llvm::toString(capture.takeError()));
  std::array<std::uint64_t, pnrWorkUnitCount> consumed;
  if (bytes.size() != consumed.size() * sizeof(std::uint64_t))
    return malformed("has a malformed work record");
  for (auto [unit, value] : llvm::enumerate(consumed))
    value = llvm::support::endian::read64le(bytes.data() +
                                            unit * sizeof(std::uint64_t));

  SpatialCorrectionRun run(restartOrdinal(record.recipe));
  if (auto error = run.start(*capture))
    return ownerError(Owner::Correction, std::move(error));
  auto objective = coldObjective(run.candidate());
  if (!objective)
    return malformed("does not verify: " +
                     llvm::toString(objective.takeError()));
  if (objective->codes() != run.objective().codes())
    return malformed("has differing cold and incremental objectives");
  if (objective->codes() != llvm::ArrayRef(record.objectiveCodes))
    return malformed("does not reproduce its recorded objective");
  if (run.statistics().ending)
    return malformed("ends at run start");
  auto facts = rootFacts(run.candidate(), run.anchors().size(), RootWork{});
  if (!facts)
    return ownerError(Owner::Correction, facts.takeError());
  facts->consumedWork = consumed;
  auto saved = record;
  saved.feasibility = CorrectionFeasibilityLabel::Unknown;
  return PreparedCorrectionRootHandle(
      new PreparedCorrectionRoot(std::move(saved), std::move(*facts),
                                 view.identity(), std::move(*capture)));
}

CorrectionCacheStatistics CorrectionRootCache::statistics() const {
  return {storage_->problemFreezes.load(), storage_->rootConstructions.load(),
          storage_->restartStartConstructions.load()};
}

} // namespace loom::pnr
