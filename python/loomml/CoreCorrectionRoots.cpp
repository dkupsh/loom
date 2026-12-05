// loomml._core.correction roots: construction, records, and corpus
// admission by replay or by persisted start.

#include "CoreCorrectionBoundary.h"

#include "Common/IndexWidth.h"
#include "Fabric/Identity/FabricRefBytes.h"
#include "PnR/SpatialConstructionChecks.h"

#include <nanobind/operators.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

namespace loomml::correction {
namespace {

//===----------------------------------------------------------------------===//
// Root construction and corpus adoption
//===----------------------------------------------------------------------===//

nb::object prepareRoot(CorrectionRootCache &cache,
                       const ResolvedCorrectionEnvironmentView &view,
                       const CorrectionProblemRef &problem,
                       const RootRecipe &recipe, const ArtifactStore &store,
                       const std::optional<ConfigBytes> &counterpart) {
  std::optional<ResolvedPnrConfigView> annealing;
  if (counterpart)
    annealing = take(
        unlocked([&] { return view.adoptCounterpart(counterpart->view()); }));
  auto prepared = unlocked([&] {
    return cache.prepare(view, problem, recipe.value, store,
                         annealing ? &*annealing : nullptr);
  });
  if (!prepared) {
    auto failure = capture(prepared.takeError());
    if (failure.reason &&
        familyOf(*failure.reason) == FailureFamily::RootRejection)
      return nb::cast(RootRejection{*failure.reason});
    raiseFailure(failure);
  }
  return nb::cast(PreparedRoot{std::move(*prepared)});
}

nb::object checkProblem(CorrectionRootCache &cache,
                        const ResolvedCorrectionEnvironmentView &view,
                        const CorrectionProblemRef &problem,
                        const ArtifactStore &store) {
  auto admission = take(
      unlocked([&] { return cache.prepareProblem(view, problem, store); }));
  const auto *rejected = std::get_if<SpatialPnrGenerationOutcome>(&admission);
  if (!rejected)
    return nb::none();
  return std::visit(
      [](const auto &failure) -> nb::object {
        using Outcome = std::decay_t<decltype(failure)>;
        if constexpr (std::is_same_v<Outcome, ProvenInfeasibleSpatialMapping>)
          return nb::cast(failure.proofKind);
        else if constexpr (std::is_same_v<Outcome, GeneratedSpatialMappings> ||
                           std::is_same_v<Outcome,
                                          InterruptedSpatialPnrGeneration>)
          llvm_unreachable("unexpected uncontrolled pre-restart outcome");
        else
          return nb::cast(failure.reason);
      },
      *rejected);
}

template <typename Ref> Ref decodeAssignmentRef(const nb::bytes &value) {
  auto decoded = loom::fabric::decodeFabricRef<Ref>(bytesOf(value));
  if (!decoded) {
    llvm::consumeError(decoded.takeError());
    raisePrecondition("invalid canonical Fabric reference in assignment");
  }
  return std::move(*decoded);
}

/// One admitted root file as Python supplies it, with its persisted start
/// when the admission restores starts.
struct RootFileInput final {
  CorrectionFileSha256 digest;
  std::vector<std::uint8_t> bytes;
  std::vector<std::uint8_t> start;
};

Corpus admitCorpus(decltype(&CorrectionCorpus::adopt) admission,
                   const ResolvedCorrectionEnvironmentView &view,
                   const CorrectionEnvironmentIdentity &identity,
                   const ConfigBytes &config, const ConfigBytes &counterpart,
                   CorrectionSplit split,
                   const std::vector<RootFileInput> &files, nb::object decode,
                   const ArtifactStore &store,
                   const std::pair<std::string, std::string> &replay,
                   CorrectionRootCache *construction) {
  auto &cache = construction ? *construction : CorrectionRootCache::process();
  std::vector<CorrectionAdmittedRootFile> admitted;
  for (const auto &file : files)
    admitted.push_back({file.digest, file.bytes, file.start});
  if (!files.empty() && !PyCallable_Check(decode.ptr()))
    raisePrecondition("a root decoder is callable");
  PendingException pending;
  // A decoder that forks leaves the child inside this in-flight adoption, so
  // the child stops before any native work that may wait on inherited locks.
  const auto forkedDuringDecode = [] {
    return llvm::make_error<CorrectionEnvironmentError>(
        Failure::Precondition, "the process forked during root decoding");
  };
  const auto decoder = [&](llvm::ArrayRef<std::uint8_t> bytes)
      -> llvm::Expected<CorrectionRoot> {
    nb::gil_scoped_acquire acquire;
    std::optional<CorrectionRoot> root;
    try {
      // Every Python object of the call, and so every finalizer it may run,
      // is released before the process is checked.
      nb::object decoded = decode(bytesOf(bytes));
      // Checked before conversion, which can itself run Python.
      if (forkedDuringNativeWork.load())
        return forkedDuringDecode();
      const RootRecord *record = nullptr;
      if (nb::try_cast(decoded, record) && record)
        root = record->value;
    } catch (...) {
      if (forkedDuringNativeWork.load())
        return forkedDuringDecode();
      return pending.hold();
    }
    if (forkedDuringNativeWork.load())
      return forkedDuringDecode();
    if (!root)
      return llvm::make_error<CorrectionEnvironmentError>(
          Failure::MalformedRoot, "a root decoder returns a RootRecord");
    return std::move(*root);
  };
  auto corpus = unlocked([&] {
    return admission(view, identity, config.view(), counterpart.view(), split,
                     {replay.first, replay.second}, admitted, decoder, store,
                     cache);
  });
  if (forkedDuringNativeWork.load()) {
    if (!corpus)
      llvm::consumeError(corpus.takeError());
    pending.discard();
    raisePrecondition("the process forked during corpus adoption");
  }
  if (!corpus)
    pending.rethrow(corpus.takeError());
  return Corpus{std::move(*corpus)};
}

Corpus replayCorpus(const ResolvedCorrectionEnvironmentView &view,
                    const CorrectionEnvironmentIdentity &identity,
                    const ConfigBytes &config, const ConfigBytes &counterpart,
                    CorrectionSplit split,
                    const std::vector<std::pair<nb::bytes, nb::bytes>> &files,
                    nb::object decode, const ArtifactStore &store,
                    const std::pair<std::string, std::string> &replay,
                    CorrectionRootCache *construction) {
  std::vector<RootFileInput> inputs;
  for (const auto &[digest, bytes] : files)
    inputs.push_back({sha256Of(digest), bytesOf(bytes), {}});
  return admitCorpus(&CorrectionCorpus::replay, view, identity, config,
                     counterpart, split, inputs, std::move(decode), store,
                     replay, construction);
}

Corpus adoptCorpus(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionEnvironmentIdentity &identity, const ConfigBytes &config,
    const ConfigBytes &counterpart, CorrectionSplit split,
    const std::vector<std::tuple<nb::bytes, nb::bytes, nb::bytes>> &files,
    nb::object decode, const ArtifactStore &store,
    const std::pair<std::string, std::string> &replay,
    CorrectionRootCache *construction) {
  std::vector<RootFileInput> inputs;
  for (const auto &[digest, bytes, start] : files)
    inputs.push_back({sha256Of(digest), bytesOf(bytes), bytesOf(start)});
  return admitCorpus(&CorrectionCorpus::adopt, view, identity, config,
                     counterpart, split, inputs, std::move(decode), store,
                     replay, construction);
}

} // namespace

void bindRoots(nb::module_ &module) {
  using Binding = CorrectionAssignmentBinding;
  nb::class_<Binding>(module, "AssignmentBinding")
      .def_static(
          "compute",
          [](std::uint64_t entity, nb::bytes occurrence, nb::bytes context) {
            return Binding{
                loom::mapping::TechComputeRealizationRef{entity},
                CorrectionComputeValueKey{
                    decodeAssignmentRef<loom::fabric::FabricFuOccurrenceRef>(
                        occurrence),
                    decodeAssignmentRef<loom::fabric::InstructionContextRef>(
                        context)}};
          },
          nb::arg("entity"), nb::arg("occurrence"), nb::arg("context"))
      .def_static(
          "memory",
          [](std::uint64_t entity, nb::bytes occurrence) {
            return Binding{
                loom::mapping::TechMemoryRealizationRef{entity},
                decodeAssignmentRef<loom::fabric::FabricMemoryOccurrenceRef>(
                    occurrence)};
          },
          nb::arg("entity"), nb::arg("occurrence"))
      .def_prop_ro("entity",
                   [](const Binding &binding) {
                     return std::visit([](auto ref) { return ref.entity; },
                                       binding.realization);
                   })
      .def_prop_ro(
          "occurrence",
          [](const Binding &binding) {
            if (const auto *compute =
                    std::get_if<CorrectionComputeValueKey>(&binding.value))
              return bytesOf(
                  loom::fabric::canonicalFabricBytes(compute->occurrence));
            return bytesOf(loom::fabric::canonicalFabricBytes(
                std::get<loom::fabric::FabricMemoryOccurrenceRef>(
                    binding.value)));
          })
      .def_prop_ro(
          "context",
          [](const Binding &binding) -> nb::object {
            if (const auto *compute =
                    std::get_if<CorrectionComputeValueKey>(&binding.value))
              return bytesOf(
                  loom::fabric::canonicalFabricBytes(compute->context));
            return nb::none();
          })
      .def(nb::self == nb::self);
  nb::class_<CorrectionWitness>(module, "Witness")
      .def_ro("reference", &CorrectionWitness::reference)
      .def_ro("bindings", &CorrectionWitness::bindings)
      .def_ro("anchor_bindings", &CorrectionWitness::anchorBindings);
  nb::class_<RootRecipe>(module, "RootRecipe")
      .def_static("empty",
                  [](std::uint32_t ordinal) {
                    return RootRecipe{CorrectionEmpty{ordinal}};
                  })
      .def_static("restart_start",
                  [](std::uint32_t ordinal) {
                    return RootRecipe{CorrectionRestartStart{ordinal}};
                  })
      .def_static("annealing_failure",
                  [](std::uint32_t ordinal) {
                    return RootRecipe{CorrectionAnnealingFailure{ordinal}};
                  })
      .def_static(
          "assignment",
          [](std::vector<Binding> bindings, std::uint32_t ordinal) {
            return RootRecipe{
                CorrectionAssignment{std::move(bindings), ordinal}};
          },
          nb::arg("bindings"), nb::arg("restart_ordinal"))
      .def_prop_ro("bindings",
                   [](const RootRecipe &recipe) {
                     if (const auto *assignment =
                             std::get_if<CorrectionAssignment>(&recipe.value))
                       return assignment->bindings;
                     return std::vector<Binding>{};
                   })
      .def_prop_ro("restart_ordinal",
                   [](const RootRecipe &recipe) {
                     return std::visit(
                         [](const auto &value) { return value.restartOrdinal; },
                         recipe.value);
                   })
      .def_prop_ro("kind",
                   [](const RootRecipe &recipe) {
                     return static_cast<RecipeKind>(recipe.value.index());
                   })
      .def("__eq__", [](const RootRecipe &a, const RootRecipe &b) {
        return a.value == b.value;
      });

  nb::class_<CorrectionRootReplay>(module, "RootReplay")
      .def(
          "__init__",
          [](CorrectionRootReplay *self, std::string spatialConfigDescriptor,
             const nb::bytes &spatialConfigDigest, std::string freezeDescriptor,
             std::string objectiveRegistry,
             std::pair<std::uint32_t, std::uint32_t> objectiveRegistryVersion,
             ArtifactRootReference physicalTimingProfile,
             const nb::bytes &physicalTimingDigest,
             std::string correctionDescriptor) {
            new (self) CorrectionRootReplay{std::move(spatialConfigDescriptor),
                                            viewDigestOf(spatialConfigDigest),
                                            std::move(freezeDescriptor),
                                            std::move(objectiveRegistry),
                                            {objectiveRegistryVersion.first,
                                             objectiveRegistryVersion.second},
                                            std::move(physicalTimingProfile),
                                            viewDigestOf(physicalTimingDigest),
                                            std::move(correctionDescriptor)};
          },
          nb::arg("spatial_config_descriptor"),
          nb::arg("spatial_config_digest"), nb::arg("freeze_descriptor"),
          nb::arg("objective_registry"), nb::arg("objective_registry_version"),
          nb::arg("physical_timing_profile"), nb::arg("physical_timing_digest"),
          nb::arg("correction_descriptor"))
      .def_ro("spatial_config_descriptor",
              &CorrectionRootReplay::spatialConfigDescriptor)
      .def_prop_ro("spatial_config_digest",
                   [](const CorrectionRootReplay &replay) {
                     return bytesOf(replay.spatialConfigDigest.bytes());
                   })
      .def_ro("freeze_descriptor", &CorrectionRootReplay::freezeDescriptor)
      .def_ro("objective_registry", &CorrectionRootReplay::objectiveRegistry)
      .def_prop_ro("objective_registry_version",
                   [](const CorrectionRootReplay &replay) {
                     return std::pair(replay.objectiveRegistryVersion.major,
                                      replay.objectiveRegistryVersion.minor);
                   })
      .def_ro("physical_timing_profile",
              &CorrectionRootReplay::physicalTimingProfile)
      .def_prop_ro("physical_timing_digest",
                   [](const CorrectionRootReplay &replay) {
                     return bytesOf(replay.physicalTimingDigest.bytes());
                   })
      .def_ro("correction_descriptor",
              &CorrectionRootReplay::correctionDescriptor);

  // The corpus owner's codec reads and writes these fields; adoption
  // validates every decoded record against a fresh construction.
  nb::class_<RootRecord>(module, "RootRecord")
      .def(
          "__init__",
          [](RootRecord *self, CorrectionProblemRef problem,
             const RootRecipe &recipe, CorrectionRootReplay replay,
             std::vector<std::uint64_t> objectiveCodes,
             const std::vector<std::pair<std::uint64_t, std::uint64_t>>
                 &qualityAnchor,
             CorrectionFeasibilityLabel feasibility) {
            std::vector<dse::ObjectiveWideValue> anchor;
            for (const auto &[high, low] : qualityAnchor)
              anchor.push_back({high, low});
            new (self) RootRecord{{std::move(problem), recipe.value,
                                   std::move(replay), std::move(objectiveCodes),
                                   std::move(anchor), feasibility}};
          },
          nb::arg("problem"), nb::arg("recipe"), nb::arg("replay"),
          nb::arg("objective_codes"), nb::arg("quality_anchor"),
          nb::arg("feasibility"))
      .def_prop_ro(
          "problem",
          [](const RootRecord &record) { return record.value.problem; })
      .def_prop_ro("recipe",
                   [](const RootRecord &record) {
                     return RootRecipe{record.value.recipe};
                   })
      .def_prop_ro("replay",
                   [](const RootRecord &record) { return record.value.replay; })
      .def_prop_ro(
          "objective_codes",
          [](const RootRecord &record) { return record.value.objectiveCodes; })
      .def_prop_ro(
          "quality_anchor",
          [](const RootRecord &record) {
            std::vector<std::pair<std::uint64_t, std::uint64_t>> anchor;
            for (const auto &value : record.value.qualityAnchor)
              anchor.emplace_back(value.high, value.low);
            return anchor;
          })
      .def_prop_ro("feasibility", [](const RootRecord &record) {
        return record.value.feasibility;
      });
  nb::class_<RootRejection>(module, "RootRejection")
      .def_ro("reason", &RootRejection::reason);
  module.def(
      "mapping_violation_keys",
      [] {
        std::array<std::string, resolvedPnrViolationKindCount> keys;
        for (const auto &[kind, spelling] : mappingViolationDescriptors())
          keys[static_cast<std::size_t>(kind)] = spelling.str();
        return keys;
      },
      "Mapping violation keys indexed by their native ordinal.");
  nb::class_<CorrectionRootFacts>(module, "RootFacts")
      .def_ro("assignment", &CorrectionRootFacts::assignment)
      .def_ro("anchors", &CorrectionRootFacts::anchors)
      .def_ro("nets", &CorrectionRootFacts::nets)
      .def_ro("unplaced", &CorrectionRootFacts::unplaced)
      .def_ro("resident_occurrences", &CorrectionRootFacts::residentOccurrences)
      .def_ro("occupied_resident_occurrences",
              &CorrectionRootFacts::occupiedResidentOccurrences)
      .def_prop_ro("violations",
                   [](const CorrectionRootFacts &facts) {
                     nb::dict counts;
                     for (const auto &[kind, spelling] :
                          mappingViolationDescriptors())
                       counts[nb::str(spelling.data(), spelling.size())] =
                           facts.violations[static_cast<std::size_t>(kind)];
                     return counts;
                   })
      .def_ro("consumed_work", &CorrectionRootFacts::consumedWork);
  nb::class_<PreparedRoot>(module, "PreparedRoot")
      .def_prop_ro(
          "facts",
          [](const PreparedRoot &root) -> const CorrectionRootFacts & {
            return root.handle->facts();
          },
          nb::rv_policy::reference_internal)
      .def("record",
           [](const PreparedRoot &root, CorrectionFeasibilityLabel label) {
             return RootRecord{root.handle->record(label)};
           })
      .def_prop_ro("start", [](const PreparedRoot &root) {
        return bytesOf(take(unlocked([&] { return root.handle->start(); })));
      });
  nb::class_<Corpus>(module, "Corpus")
      .def_static("replay", &replayCorpus, nb::arg("view"),
                  nb::arg("identity"), nb::arg("config"),
                  nb::arg("counterpart"), nb::arg("split"), nb::arg("files"),
                  nb::arg("decode").none(), nb::arg("store"), nb::arg("replay"),
                  nb::arg("construction").none() = nb::none(),
                  "Admit roots by constructing them again through "
                  "`construction`, or the process cache. Only start "
                  "verification replays roots.")
      .def_static("adopt", &adoptCorpus, nb::arg("view"), nb::arg("identity"),
                  nb::arg("config"), nb::arg("counterpart"), nb::arg("split"),
                  nb::arg("files"), nb::arg("decode").none(), nb::arg("store"),
                  nb::arg("replay"),
                  nb::arg("construction").none() = nb::none(),
                  "Admit roots by restoring each (digest, root, start) "
                  "file's persisted start through `construction`, or the "
                  "process cache.")
      .def(
          "root",
          [](const Corpus &corpus, const nb::bytes &digest) {
            const auto *root = corpus.handle->root(sha256Of(digest));
            if (!root)
              raisePrecondition("the corpus admits no root with this digest");
            return PreparedRoot{*root};
          },
          nb::arg("digest"))
      .def_static("current_replay", [] {
        const auto replay = CorrectionCorpusReplay::current();
        return std::pair(replay.correction.str(), replay.annealing.str());
      })
      .def_static("validate_replay",
                  [](const std::pair<std::string, std::string> &replay) {
                    check(CorrectionCorpusReplay{replay.first,
                                                 replay.second}.validate());
                  })
      .def_prop_ro(
          "identity",
          [](const Corpus &corpus) { return corpus.handle->identity(); })
      .def_prop_ro("split",
                   [](const Corpus &corpus) { return corpus.handle->split(); });
  const auto counterpartResult =
      [](CorrectionRootCache &cache,
         const ResolvedCorrectionEnvironmentView &view,
         const CorrectionProblemRef &problem, const ArtifactStore &store,
         const ConfigBytes &counterpart) {
        return take(
            unlocked([&]() -> llvm::Expected<CorrectionCounterpartResult> {
              auto config = view.adoptCounterpart(counterpart.view());
              if (!config)
                return config.takeError();
              return cache.counterpartResult(view, problem, store, *config);
            }));
      };
  nb::class_<CorrectionCounterpartResult>(module, "CounterpartResult")
      .def_ro("witnesses", &CorrectionCounterpartResult::witnesses)
      .def_ro("termination_cause",
              &CorrectionCounterpartResult::terminationCause);
  nb::class_<CorrectionRootCache>(module, "RootConstruction")
      .def(nb::init<>())
      .def("prepare_root", &prepareRoot, nb::arg("view"), nb::arg("problem"),
           nb::arg("recipe"), nb::arg("store"),
           nb::arg("counterpart") = nb::none())
      .def("check_problem", &checkProblem, nb::arg("view"), nb::arg("problem"),
           nb::arg("store"))
      .def("counterpart_result", counterpartResult, nb::arg("view"),
           nb::arg("problem"), nb::arg("store"), nb::arg("counterpart"))
      .def(
          "counterpart_witnesses",
          [counterpartResult](CorrectionRootCache &cache,
                              const ResolvedCorrectionEnvironmentView &view,
                              const CorrectionProblemRef &problem,
                              const ArtifactStore &store,
                              const ConfigBytes &counterpart) {
            return counterpartResult(cache, view, problem, store, counterpart)
                .witnesses;
          },
          nb::arg("view"), nb::arg("problem"), nb::arg("store"),
          nb::arg("counterpart"))
      .def(
          "release_roots",
          [](CorrectionRootCache &cache) {
            unlocked([&] { cache.releaseRoots(); });
          },
          "Drop every retained prepared root once it is verified or "
          "rejected.");
  module.def("construction_native_environment", [] {
    nb::dict result;
    result["index_width"] = take(unlocked([] { return getIndexBitWidth(nullptr); }));
    result["verify_action_domain"] = loom::pnr::detail::verifyActionDomainUpdates();
    result["verify_tag_continuity"] = loom::pnr::detail::verifyTagContinuityExtension();
    return result;
  });
  module.def("verify_problem_inputs",
             [](const ResolvedCorrectionEnvironmentView &view,
                const CorrectionProblemRef &problem, const std::string &directory) {
               auto error = unlocked([&] {
                 return verifyCorrectionProblemInputs(view, problem,
                                                      ArtifactStore(directory));
               });
               if (error)
                 raiseFailure(capture(std::move(error)));
             });
  module.def("construction_worker_count",
             [](const ResolvedCorrectionEnvironmentView &view,
                const ConfigBytes &counterpart, std::uint32_t workers,
                std::uint64_t memoryBytes) {
               auto config = take(unlocked(
                   [&] { return view.adoptCounterpart(counterpart.view()); }));
               return correctionConstructionWorkerCount(config, workers,
                                                        memoryBytes);
             });
  auto process =
      nb::cast(&CorrectionRootCache::process(), nb::rv_policy::reference);
  for (const char *method :
       {"prepare_root", "check_problem", "counterpart_witnesses"})
    module.attr(method) = process.attr(method);
}

} // namespace loomml::correction
