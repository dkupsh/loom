#ifndef LOOM_TEST_PNR_CORRECTIONENVIRONMENTTESTSUPPORT_H
#define LOOM_TEST_PNR_CORRECTIONENVIRONMENTTESTSUPPORT_H

#include "Fabric/Artifact/FabricArtifactCodec.h"
#include "PnR/CorrectionEnvironment.h"

#include "llvm/Support/SHA256.h"

namespace loom::pnr::test {

inline CorrectionConfigBytes configBytes(const ResolvedPnrConfigView &config) {
  return {config.schemaDescriptorBytes(), config.canonicalViewBytes(),
          config.digest()};
}

inline CorrectionProblemRef
correctionProblemRef(const FrozenSpatialPnrProblem &problem,
                     const ArtifactRootReference &timing) {
  const auto makeRef = [](const ArtifactSchemaDescriptor &schema,
                          const ArtifactIdentity &identity) {
    return ArtifactRootReference{schema.identity.str(), schema.version,
                                 identity};
  };
  return {
      makeRef(::dataflow::canonicalDataflowSchema, problem.dataflowIdentity()),
      makeRef(mapping::mappingArtifactSchema, problem.techMappingIdentity()),
      makeRef(fabric::fabricArtifactSchema, problem.fabricIdentity()),
      makeRef(mapping::mappingConstraintSetSchema,
              problem.constraintSetIdentity()),
      timing,
      llvm::cantFail(ComponentViewDigest::fromBytes(
          problem.routing().physicalTimingProfileDigestBytes()))};
}

struct CorrectionPolicyFixture final {
  llvm::StringRef artifactStore;
  llvm::StringRef blobStore;
  llvm::StringRef policyIdentity;
  llvm::StringRef badScoresIdentity;
  llvm::StringRef report;
};

void checkCorrectionPolicyInference(const CorrectionPolicyFixture &fixture,
                                    const ResolvedConfig &annealingBase,
                                    const ResolvedConfig &learned,
                                    const FrozenSpatialPnrProblemHandle &frozen,
                                    const CorrectionProblemRef &problem,
                                    const ArtifactStore &store);

inline bool sameObservation(const CorrectionObservation &a,
                            const CorrectionObservation &b) {
  return a.nodes.columns() == b.nodes.columns() &&
         std::tie(a.arcs.source, a.arcs.target, a.arcs.kind,
                  a.arcs.attribute) == std::tie(b.arcs.source, b.arcs.target,
                                                b.arcs.kind,
                                                b.arcs.attribute) &&
         a.global == b.global && a.classSupport == b.classSupport &&
         std::tie(a.domainExclusions.anchor, a.domainExclusions.occurrence,
                  a.domainExclusions.context) ==
             std::tie(b.domainExclusions.anchor, b.domainExclusions.occurrence,
                      b.domainExclusions.context);
}

template <typename T>
bool hasFailure(llvm::Expected<T> result, CorrectionEnvironmentFailure kind) {
  if (result)
    return false;
  bool matched = false;
  auto remaining = llvm::handleErrors(
      result.takeError(), [&](const CorrectionEnvironmentError &error) {
        matched = error.kind() == kind;
      });
  llvm::consumeError(std::move(remaining));
  return matched;
}

/// The test transport binds byte-exact file IDs to prepared typed records.
struct CorrectionTestRootFile final {
  std::vector<std::uint8_t> bytes;
  CorrectionRoot record;

  CorrectionAdmittedRootFile input() const {
    return {llvm::SHA256::hash(bytes), bytes, {}};
  }
};

inline llvm::Expected<std::shared_ptr<const CorrectionCorpus>>
replayTestCorpus(const ResolvedCorrectionEnvironmentView &view,
                const ResolvedPnrConfigView &counterpart, CorrectionSplit split,
                llvm::ArrayRef<CorrectionTestRootFile> files,
                const ArtifactStore &store) {
  std::vector<CorrectionAdmittedRootFile> inputs;
  for (const auto &file : files)
    inputs.push_back(file.input());
  return CorrectionCorpus::replay(
      view, view.identity(), configBytes(view.config()),
      configBytes(counterpart), split, CorrectionCorpusReplay::current(),
      inputs,
      [&](llvm::ArrayRef<std::uint8_t> bytes)
          -> llvm::Expected<CorrectionRoot> {
        for (const auto &file : files)
          if (llvm::ArrayRef(file.bytes) == bytes)
            return file.record;
        return llvm::createStringError(std::errc::invalid_argument,
                                       "unrecognized test root file");
      },
      store, CorrectionRootCache::process());
}

void checkCorrectionEnvironmentRoots(
    const ResolvedConfig &annealingBase, const ResolvedConfig &learned,
    const FrozenSpatialPnrProblem &routed,
    const FrozenSpatialPnrProblem &refused,
    const FrozenSpatialPnrProblem &unconstrained,
    const FrozenSpatialPnrProblem &noAnchors,
    const ArtifactRootReference &timing, SpatialCorrectionAction action,
    const ArtifactStore &store);

void checkCorrectionEnvironmentTail(const ResolvedConfig &annealingBase,
                                    const ResolvedConfig &learned,
                                    const CorrectionProblemRef &problem,
                                    const ArtifactStore &store);

void checkCorrectionEnvironmentIncumbent(const ResolvedConfig &annealingBase,
                                         const ResolvedConfig &learned,
                                         const CorrectionProblemRef &problem,
                                         const ArtifactStore &store);

} // namespace loom::pnr::test

#endif
