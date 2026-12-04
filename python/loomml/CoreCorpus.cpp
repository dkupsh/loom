#include "ADG/BuiltinDescriptor.h"
#include "Common/ArtifactLocalReference.h"
#include "Common/ArtifactStore.h"
#include "Common/ArtifactText.h"
#include "Common/BlobStore.h"
#include "Config/ResolvedConfig.h"
#include "DSE/FabricTemplateCandidateGenerator.h"
#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Fabric/Artifact/FabricArtifact.h"
#include "Fabric/Identity/FabricPhysicalTiming.h"
#include "Mapping/Artifact/MappingConstraintSet.h"
#include "Mapping/Tech/TechMappingGenerator.h"
#include "PnR/CorrectionRoot.h"
#include "Synthetic/Generation.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <stdexcept>
#include <variant>

namespace nb = nanobind;

namespace loomml {
namespace {

using namespace loom;
namespace hw = loom::fabric;
namespace tech = loom::mapping;
namespace syn = loom::synthetic;

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    throw std::invalid_argument(llvm::toString(value.takeError()));
  return std::move(*value);
}

enum class Owner {
  FabricTemplate,
  PhysicalTiming,
  Dataflow,
  TechMapping,
  ConstraintSet,
};

enum class Reason {
  TemplateFailed,
  MissingSpatialCore,
  TimingProjectionFailed,
  TimingPublicationFailed,
  DataflowImportFailed,
  DataflowPublicationFailed,
  SignatureMismatch,
  ProvenInfeasible,
  ProofNotEstablished,
  Interrupted,
  EmptyGraphCover,
  ForeignGraphReference,
  UnresolvedGraphReference,
  NonCanonicalGraphCover,
  GraphCoverHasNoActors,
  MatchRowDerivationFailed,
  CandidateFinalizationFailed,
  CandidateImportFailed,
  ConstraintPublicationFailed,
  // Appended so the existing Python enum values stay stable.
  MemoryOccurrenceAssignmentBudgetExceeded,
};

struct Failure {
  Owner owner;
  Reason reason;
  std::string detail;
};

Failure failed(Owner owner, Reason reason, llvm::Error error) {
  return {owner, reason, llvm::toString(std::move(error))};
}

struct FabricSpec {
  adg::BuiltinTargetScale scale;

  std::uint64_t capacity() const {
    return scale.spatialPeCount + std::uint64_t(scale.temporalPeCount) *
                                      scale.temporalResidentContexts;
  }
};

// Corpus Fabrics run from 2x2 to 32x32 resident sites. Every corpus Fabric
// keeps at least one Spatial and one Temporal site, so the temporal site count
// lies in [1, dimension^2 - 1]; the smallest dimension is the smallest mesh
// that holds both.
constexpr unsigned minimumCorpusFabricDimension = 2;
constexpr unsigned maximumCorpusFabricDimension = 32;

FabricSpec fabricSpec(unsigned dimension, unsigned variant,
                      unsigned temporalSites, unsigned expensivePermille) {
  if (dimension < minimumCorpusFabricDimension ||
      dimension > maximumCorpusFabricDimension || variant < 1 || variant > 4 ||
      !temporalSites || temporalSites >= dimension * dimension ||
      expensivePermille > 1000)
    throw std::invalid_argument("invalid corpus Fabric axes");
  const auto &base = adg::builtinSmallTarget.scale;
  auto scale = base;
  scale.meshDimension = dimension;
  scale.spatialMeshLanesPerDirection = variant;
  scale.temporalMeshLanesPerDirection = variant;
  const auto siteCount = dimension * dimension;
  scale.spatialPeCount = siteCount - temporalSites;
  scale.temporalPeCount = temporalSites;
  scale.spatialMemoryCount *=
      adg::builtinCeilDiv(scale.spatialPeCount, base.spatialPeCount);
  scale.temporalMemoryCount *=
      adg::builtinCeilDiv(temporalSites, base.temporalPeCount);
  scale.spatialFuOccurrences =
      adg::builtinBalancedFuOccurrences(scale.spatialPeCount);
  scale.temporalFuOccurrences =
      adg::builtinBalancedFuOccurrences(temporalSites);
  const auto expensiveSites = siteCount * expensivePermille / 1000;
  // Apportion the total by schedule, giving a tied remainder to Spatial.
  scale.spatialFuOccurrences.specialMath =
      (expensiveSites * scale.spatialPeCount + siteCount / 2) / siteCount;
  scale.temporalFuOccurrences.specialMath =
      expensiveSites - scale.spatialFuOccurrences.specialMath;
  return {scale};
}

struct Timing {
  ArtifactRootReference reference;
  ComponentViewDigest digest;
};

struct Fabric {
  ArtifactRootReference reference;
  hw::FabricArtifactView view;
  std::variant<Timing, Failure> timing;
};

std::variant<Timing, Failure> publishTiming(const hw::FabricArtifactView &view,
                                            const ArtifactStore &store) {
  auto timing = hw::projectNormalizedFabricPhysicalTimingProfile(view);
  if (!timing)
    return failed(Owner::PhysicalTiming, Reason::TimingProjectionFailed,
                  timing.takeError());
  auto published = hw::publishFabricPhysicalTimingProfile(*timing, store);
  if (!published)
    return failed(Owner::PhysicalTiming, Reason::TimingPublicationFailed,
                  published.takeError());
  return Timing{std::move(*published), timing->digest()};
}

std::variant<Fabric, Failure> buildFabric(const FabricSpec &spec,
                                          const ArtifactStore &store,
                                          const std::string &blobDirectory) {
  const auto &descriptor = adg::builtinSmallTarget;
  auto config = dse::resolveFabricTemplateConfig(
      descriptor.templateIdentity, descriptor.schemaMajor,
      descriptor.schemaMinor, spec.scale);
  if (!config)
    return failed(Owner::FabricTemplate, Reason::TemplateFailed,
                  config.takeError());
  auto binding = dse::resolveFabricTemplateCandidateGeneratorBinding(*config);
  if (!binding)
    return failed(Owner::FabricTemplate, Reason::TemplateFailed,
                  binding.takeError());
  auto output = dse::invokeCandidateGenerator({}, *binding, store,
                                              BlobStore(blobDirectory));
  if (!output)
    return failed(Owner::FabricTemplate, Reason::TemplateFailed,
                  output.takeError());
  const auto *completed =
      std::get_if<dse::CompletedCandidateGeneratorResult>(&output->outcome);
  if (!completed || completed->outputBindings.size() != 1 ||
      completed->outputBindings.front().artifacts.size() != 1)
    return Failure{Owner::FabricTemplate, Reason::TemplateFailed,
                   "fabric_template did not publish one System root"};
  auto system = hw::importEntireFabricRoot(
      completed->outputBindings.front().artifacts.front(), store);
  if (!system)
    return failed(Owner::FabricTemplate, Reason::TemplateFailed,
                  system.takeError());
  const auto modules = system->view().importedModules();
  if (modules.size() != 1)
    return Failure{
        Owner::FabricTemplate, Reason::MissingSpatialCore,
        "fabric_template did not publish a unique SpatialCore module"};
  const auto &view = modules.front();
  std::uint64_t capacity = 0;
  for (auto pe : view.peOccurrences()) {
    const auto schedule = view.peSchedule(pe);
    capacity += schedule == ::fabric::Schedule::Spatial
                    ? 1
                    : view.peResidentContextCount(pe);
  }
  if (capacity != spec.capacity())
    return Failure{
        Owner::FabricTemplate, Reason::TemplateFailed,
        "published Fabric PE capacity differs from the requested scale"};
  return Fabric{{hw::fabricArtifactSchema.identity.str(),
                 hw::fabricArtifactSchema.version, view.identity()},
                view,
                publishTiming(view, store)};
}

struct SyntheticSelection {
  std::string name;
  std::string identity;
  std::optional<ArtifactRootReference> dataflow;
  std::string signatures;
  std::optional<syn::SyntheticRejection> rejection;
};

ArtifactRootReference dataflowReference(const ArtifactIdentity &identity) {
  return {dataflow::canonicalDataflowSchema.identity.str(),
          dataflow::canonicalDataflowSchema.version, identity};
}

std::vector<SyntheticSelection> readManifest(const std::string &bytes) {
  auto manifest = take(syn::parseSyntheticWorkloadManifest(bytes));
  std::vector<SyntheticSelection> rows;
  rows.reserve(manifest.workloads.size());
  for (const auto &row : manifest.workloads) {
    SyntheticSelection entry{
        row.name,
        syn::canonicalJson(syn::serializeIdentity(row.request)),
        {},
        {},
        row.rejection};
    if (row.admitted) {
      const auto &signatures = row.admitted->signatures;
      entry.dataflow = dataflowReference(signatures.semantic);
      entry.signatures =
          syn::canonicalJson(syn::serializeSignatures(signatures));
    }
    rows.push_back(std::move(entry));
  }
  return rows;
}

ArtifactRootReference decodeReference(const std::string &hex) {
  auto bytes = take(parseArtifactLocalPayloadHex(hex));
  auto decoded = take(decodeArtifactRootReferencePrefix(bytes));
  if (bytes.size() != decoded.byteCount)
    throw std::invalid_argument("trailing bytes in Dataflow reference");
  return std::move(decoded.reference);
}

std::optional<Failure> importWorkload(const ArtifactRootReference &reference,
                                      const std::string &signatures,
                                      const std::string &sourceDirectory,
                                      const ArtifactStore &destination) {
  auto artifact = dataflow::importCanonicalDataflow(
      reference, ArtifactStore(sourceDirectory));
  if (!artifact)
    return failed(Owner::Dataflow, Reason::DataflowImportFailed,
                  artifact.takeError());
  auto computed = syn::computeSignatures(artifact->view());
  if (computed.graphs.empty() ||
      syn::canonicalJson(syn::serializeSignatures(computed)) != signatures)
    return Failure{
        Owner::Dataflow, Reason::SignatureMismatch,
        "the selected Dataflow does not match its manifest signatures"};
  auto published = dataflow::publishCanonicalDataflow(*artifact, destination);
  if (!published)
    return failed(Owner::Dataflow, Reason::DataflowPublicationFailed,
                  published.takeError());
  return std::nullopt;
}

struct MappingFailure {
  Failure error;
  std::optional<ArtifactRootReference> candidate;
};

struct GraphResult {
  std::uint64_t graph;
  std::vector<pnr::CorrectionProblemRef> problems;
  std::vector<MappingFailure> failures;
};

Failure techFailure(const tech::TechMappingGenerationOutcome &outcome) {
  if (std::holds_alternative<tech::ProvenInfeasibleTechMapping>(outcome))
    return {Owner::TechMapping, Reason::ProvenInfeasible, {}};
  if (const auto *incomplete =
          std::get_if<tech::IncompleteTechMappingGeneration>(&outcome)) {
    switch (incomplete->reason) {
    case tech::IncompleteTechMappingGenerationReason::ProofNotEstablished:
      return {Owner::TechMapping, Reason::ProofNotEstablished, {}};
    case tech::IncompleteTechMappingGenerationReason::
        MemoryOccurrenceAssignmentBudgetExceeded:
      return {Owner::TechMapping,
              Reason::MemoryOccurrenceAssignmentBudgetExceeded,
              {}};
    }
  }
  if (const auto *interrupted =
          std::get_if<tech::InterruptedTechMappingGeneration>(&outcome))
    return {
        Owner::TechMapping, Reason::Interrupted,
        tech::techMappingInterruptionStageSpelling(interrupted->snapshot.stage)
            .str()};
  if (const auto *invalid =
          std::get_if<tech::InvalidTechMappingGeneration>(&outcome)) {
    using InvalidReason = tech::InvalidTechMappingGenerationReason;
    switch (invalid->reason) {
    case InvalidReason::EmptyGraphCover:
      return {Owner::TechMapping, Reason::EmptyGraphCover, invalid->diagnostic};
    case InvalidReason::ForeignGraphReference:
      return {Owner::TechMapping, Reason::ForeignGraphReference,
              invalid->diagnostic};
    case InvalidReason::UnresolvedGraphReference:
      return {Owner::TechMapping, Reason::UnresolvedGraphReference,
              invalid->diagnostic};
    case InvalidReason::NonCanonicalGraphCover:
      return {Owner::TechMapping, Reason::NonCanonicalGraphCover,
              invalid->diagnostic};
    case InvalidReason::GraphCoverHasNoActors:
      return {Owner::TechMapping, Reason::GraphCoverHasNoActors,
              invalid->diagnostic};
    }
  }
  const auto &internal = std::get<tech::InternalTechMappingGeneration>(outcome);
  const auto reason = internal.reason ==
                              tech::InternalTechMappingGenerationReason::
                                  MatchRowDerivationFailed
                          ? Reason::MatchRowDerivationFailed
                          : Reason::CandidateFinalizationFailed;
  return {Owner::TechMapping, reason, internal.diagnostic};
}

using MappingResult = std::variant<std::vector<GraphResult>, Failure>;

MappingResult populate(const ArtifactRootReference &reference,
                       const Fabric &fabric,
                       const tech::ResolvedTechMappingConfigView &config,
                       const std::vector<std::uint64_t> &graphs,
                       const ArtifactStore &store) {
  if (const auto *failure = std::get_if<Failure>(&fabric.timing))
    return *failure;
  const auto &timing = std::get<Timing>(fabric.timing);
  auto artifact = dataflow::importCanonicalDataflow(reference, store);
  if (!artifact)
    return failed(Owner::Dataflow, Reason::DataflowImportFailed,
                  artifact.takeError());

  std::vector<GraphResult> results;
  results.reserve(graphs.size());
  for (auto id : graphs) {
    auto &result = results.emplace_back(GraphResult{id, {}, {}});
    const dataflow::GraphRef graph{reference.artifact, dataflow::GraphId(id)};
    const auto &view = artifact->view();
    const auto &hardware = fabric.view;
    auto outcome =
        tech::generateTechMappings({view, {graph}, hardware, config, store});
    const auto *generated = std::get_if<tech::GeneratedTechMappings>(&outcome);
    if (!generated) {
      result.failures.push_back({techFailure(outcome), std::nullopt});
      continue;
    }
    for (const auto &candidate : generated->candidates) {
      auto mapping = tech::importTechMapping(candidate, store);
      if (!mapping) {
        result.failures.push_back(
            {failed(Owner::TechMapping, Reason::CandidateImportFailed,
                    mapping.takeError()),
             candidate});
        continue;
      }
      auto constraints = tech::finalizeEmptySpatialMappingConstraintSet(
          view, mapping->view(), hardware, store);
      if (!constraints) {
        result.failures.push_back(
            {failed(Owner::ConstraintSet, Reason::ConstraintPublicationFailed,
                    constraints.takeError()),
             candidate});
        continue;
      }
      result.problems.push_back({reference, candidate, fabric.reference,
                                 constraints->reference(), timing.reference,
                                 timing.digest});
    }
  }
  return results;
}

nb::bytes bytes(llvm::ArrayRef<std::uint8_t> value) {
  return nb::bytes(value.data(), value.size());
}

} // namespace

void bindCorpus(nb::module_ &core) {
  nb::class_<BlobStore>(core, "BlobStore")
      .def("__init__", [](BlobStore *self, const std::string &root) {
        new (self) BlobStore(root);
      })
      .def("put", [](const BlobStore &store, nb::bytes bytes) {
        return formatBlobDigestHex(take(store.put(
            {reinterpret_cast<const std::uint8_t *>(bytes.c_str()), bytes.size()})));
      })
      .def("get", [](const BlobStore &store, const std::string &hex,
                     std::uint64_t maximumBytes) {
        auto bytes = take(store.get(take(parseBlobDigestHex(hex)), maximumBytes));
        return nb::bytes(reinterpret_cast<const char *>(bytes.data()),
                         bytes.size());
      });

  auto module = core.def_submodule("corpus");
  nb::enum_<Owner>(module, "Owner")
      .value("FabricTemplate", Owner::FabricTemplate)
      .value("PhysicalTiming", Owner::PhysicalTiming)
      .value("Dataflow", Owner::Dataflow)
      .value("TechMapping", Owner::TechMapping)
      .value("ConstraintSet", Owner::ConstraintSet);
  nb::enum_<Reason>(module, "Reason")
      .value("TemplateFailed", Reason::TemplateFailed)
      .value("MissingSpatialCore", Reason::MissingSpatialCore)
      .value("TimingProjectionFailed", Reason::TimingProjectionFailed)
      .value("TimingPublicationFailed", Reason::TimingPublicationFailed)
      .value("DataflowImportFailed", Reason::DataflowImportFailed)
      .value("DataflowPublicationFailed", Reason::DataflowPublicationFailed)
      .value("SignatureMismatch", Reason::SignatureMismatch)
      .value("ProvenInfeasible", Reason::ProvenInfeasible)
      .value("ProofNotEstablished", Reason::ProofNotEstablished)
      .value("Interrupted", Reason::Interrupted)
      .value("EmptyGraphCover", Reason::EmptyGraphCover)
      .value("ForeignGraphReference", Reason::ForeignGraphReference)
      .value("UnresolvedGraphReference", Reason::UnresolvedGraphReference)
      .value("NonCanonicalGraphCover", Reason::NonCanonicalGraphCover)
      .value("GraphCoverHasNoActors", Reason::GraphCoverHasNoActors)
      .value("MatchRowDerivationFailed", Reason::MatchRowDerivationFailed)
      .value("CandidateFinalizationFailed", Reason::CandidateFinalizationFailed)
      .value("CandidateImportFailed", Reason::CandidateImportFailed)
      .value("ConstraintPublicationFailed", Reason::ConstraintPublicationFailed)
      .value("MemoryOccurrenceAssignmentBudgetExceeded",
             Reason::MemoryOccurrenceAssignmentBudgetExceeded);
  nb::class_<Failure>(module, "Failure")
      .def_ro("owner", &Failure::owner)
      .def_ro("reason", &Failure::reason)
      .def_ro("detail", &Failure::detail);
  nb::class_<FabricSpec>(module, "FabricSpec")
      .def_prop_ro("capacity", &FabricSpec::capacity);
  nb::class_<Fabric>(module, "Fabric").def_ro("reference", &Fabric::reference);
  nb::class_<MappingFailure>(module, "MappingFailure")
      .def_ro("error", &MappingFailure::error)
      .def_ro("candidate", &MappingFailure::candidate);
  nb::class_<GraphResult>(module, "GraphResult")
      .def_ro("graph", &GraphResult::graph)
      .def_ro("problems", &GraphResult::problems)
      .def_ro("failures", &GraphResult::failures);
  nb::class_<tech::ResolvedTechMappingConfigView>(module, "TechMappingConfig")
      .def_prop_ro("descriptor",
                   [](const tech::ResolvedTechMappingConfigView &config) {
                     return bytes(config.schemaDescriptorBytes());
                   })
      .def_prop_ro("canonical_bytes",
                   [](const tech::ResolvedTechMappingConfigView &config) {
                     return bytes(config.canonicalViewBytes());
                   })
      .def_prop_ro("digest",
                   [](const tech::ResolvedTechMappingConfigView &config) {
                     return bytes(config.digest().bytes());
                   });
  auto rejection =
      nb::enum_<syn::SyntheticRejection>(module, "SyntheticRejection");
  for (const syn::SyntheticRejectionSpelling &entry :
       syn::syntheticRejectionSpellings)
    rejection.value(entry.spelling.data(), entry.rejection);
  nb::class_<SyntheticSelection>(module, "SyntheticSelection")
      .def_ro("name", &SyntheticSelection::name)
      .def_ro("identity", &SyntheticSelection::identity)
      .def_ro("dataflow", &SyntheticSelection::dataflow)
      .def_ro("signatures", &SyntheticSelection::signatures)
      .def_ro("rejection", &SyntheticSelection::rejection);
  module.attr("generator_revision") = syn::generatorVersion.str().c_str();

  module.def("fabric_spec", fabricSpec);
  module.def("build_fabric", buildFabric,
             nb::call_guard<nb::gil_scoped_release>());
  module.def(
      "tech_mapping_config",
      [](const std::string &profile) {
        return take(tech::projectResolvedTechMappingConfigView(
            take(resolveConfigProfile(profile))));
      },
      nb::call_guard<nb::gil_scoped_release>());
  module.def("canonical_request", [](const std::string &json) {
    auto request = take(syn::parseRequest(take(llvm::json::parse(json))));
    return std::make_pair(syn::canonicalJson(syn::serializeIdentity(request)),
                          syn::canonicalJson(syn::serializeLineage(request)));
  });
  module.def("read_synthetic_manifest", readManifest,
             nb::call_guard<nb::gil_scoped_release>());
  module.def("decode_reference", decodeReference);
  module.def("import_workload", importWorkload,
             nb::call_guard<nb::gil_scoped_release>());
  module.def("populate", populate, nb::call_guard<nb::gil_scoped_release>());
}
} // namespace loomml
