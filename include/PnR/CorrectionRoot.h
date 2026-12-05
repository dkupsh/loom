#ifndef LOOM_PNR_CORRECTIONROOT_H
#define LOOM_PNR_CORRECTIONROOT_H

#include "PnR/CorrectionEnvironmentView.h"
#include "PnR/SpatialCorrection.h"

namespace loom::pnr {

struct CorrectionProblemRef final {
  ArtifactRootReference dataflow;
  ArtifactRootReference techMapping;
  ArtifactRootReference fabric;
  ArtifactRootReference constraints;
  ArtifactRootReference physicalTimingProfile;
  ComponentViewDigest physicalTimingDigest;

  friend bool operator==(const CorrectionProblemRef &a,
                         const CorrectionProblemRef &b) {
    return a.dataflow == b.dataflow && a.techMapping == b.techMapping &&
           a.fabric == b.fabric && a.constraints == b.constraints &&
           a.physicalTimingProfile == b.physicalTimingProfile &&
           a.physicalTimingDigest == b.physicalTimingDigest;
  }
};

/// Resolves the ordinary Spatial invocation's exact inputs in the store.
SpatialPnrGenerationOutcome generateSpatialMappingsFromRefs(
    const CorrectionProblemRef &problem, CorrectionConfigBytes config,
    const ArtifactStore &store, const SpatialPnrCorrectionInputs *correction,
    std::uint32_t workers,
    std::optional<std::uint64_t> maximumCandidatePublications,
    ExecutionControlView control = {}, ExecutionResourceBudget budget = {},
    SpatialPnrPublicationObserver observePublication = {});

using CorrectionRealizationKey =
    std::variant<mapping::TechComputeRealizationRef,
                 mapping::TechMemoryRealizationRef>;

struct CorrectionComputeValueKey final {
  fabric::FabricFuOccurrenceRef occurrence;
  fabric::InstructionContextRef context;

  friend bool operator==(const CorrectionComputeValueKey &a,
                         const CorrectionComputeValueKey &b) {
    return a.occurrence == b.occurrence && a.context == b.context;
  }
};

using CorrectionValueKey =
    std::variant<CorrectionComputeValueKey, fabric::FabricMemoryOccurrenceRef>;

struct CorrectionAssignmentBinding final {
  CorrectionRealizationKey realization;
  CorrectionValueKey value;

  friend bool operator==(const CorrectionAssignmentBinding &a,
                         const CorrectionAssignmentBinding &b) {
    return a.realization == b.realization && a.value == b.value;
  }
};

struct CorrectionEmpty final {
  std::uint32_t restartOrdinal;
  friend bool operator==(CorrectionEmpty a, CorrectionEmpty b) {
    return a.restartOrdinal == b.restartOrdinal;
  }
};

struct CorrectionRestartStart final {
  std::uint32_t restartOrdinal;
  friend bool operator==(CorrectionRestartStart a, CorrectionRestartStart b) {
    return a.restartOrdinal == b.restartOrdinal;
  }
};

struct CorrectionAnnealingFailure final {
  std::uint32_t restartOrdinal;
  friend bool operator==(CorrectionAnnealingFailure a,
                         CorrectionAnnealingFailure b) {
    return a.restartOrdinal == b.restartOrdinal;
  }
};

struct CorrectionAssignment final {
  std::vector<CorrectionAssignmentBinding> bindings;
  std::uint32_t restartOrdinal;

  friend bool operator==(const CorrectionAssignment &a,
                         const CorrectionAssignment &b) {
    return a.bindings == b.bindings && a.restartOrdinal == b.restartOrdinal;
  }
};

using CorrectionRootRecipe =
    std::variant<CorrectionEmpty, CorrectionRestartStart,
                 CorrectionAnnealingFailure, CorrectionAssignment>;

struct CorrectionRootReplay final {
  std::string spatialConfigDescriptor;
  ComponentViewDigest spatialConfigDigest;
  std::string freezeDescriptor;
  std::string objectiveRegistry;
  SchemaVersion objectiveRegistryVersion;
  ArtifactRootReference physicalTimingProfile;
  ComponentViewDigest physicalTimingDigest;
  std::string correctionDescriptor;

  friend bool operator==(const CorrectionRootReplay &a,
                         const CorrectionRootReplay &b) {
    return a.spatialConfigDescriptor == b.spatialConfigDescriptor &&
           a.spatialConfigDigest == b.spatialConfigDigest &&
           a.freezeDescriptor == b.freezeDescriptor &&
           a.objectiveRegistry == b.objectiveRegistry &&
           a.objectiveRegistryVersion == b.objectiveRegistryVersion &&
           a.physicalTimingProfile == b.physicalTimingProfile &&
           a.physicalTimingDigest == b.physicalTimingDigest &&
           a.correctionDescriptor == b.correctionDescriptor;
  }
};

using CorrectionViolationCounts =
    std::array<std::uint64_t, resolvedPnrViolationKindCount>;

enum class CorrectionFeasibilityLabel : std::uint8_t { WitnessKnown, Unknown };

/// In-memory root record shared with the corpus owner, which owns file
/// encoding.
struct CorrectionRoot final {
  CorrectionProblemRef problem;
  CorrectionRootRecipe recipe;
  CorrectionRootReplay replay;
  std::vector<std::uint64_t> objectiveCodes;
  std::vector<dse::ObjectiveWideValue> qualityAnchor;
  CorrectionFeasibilityLabel feasibility;
};

struct CorrectionRootFacts final {
  std::vector<CorrectionAssignmentBinding> assignment;
  std::uint64_t anchors;
  std::uint64_t nets;
  std::uint64_t unplaced;
  CorrectionViolationCounts violations;
  std::uint64_t residentOccurrences;
  std::uint64_t occupiedResidentOccurrences;
  std::array<std::uint64_t, pnrWorkUnitCount> consumedWork;
};

class PreparedCorrectionRoot;
using PreparedCorrectionRootHandle =
    std::shared_ptr<const PreparedCorrectionRoot>;

class PreparedCorrectionRoot final {
public:
  CorrectionRoot record(CorrectionFeasibilityLabel label) const;
  const CorrectionRootFacts &facts() const { return facts_; }
  const CorrectionEnvironmentIdentity &identity() const { return identity_; }
  const FrozenSpatialPnrProblem &problem() const { return *capture_.problem(); }
  /// The persisted start: the capture's canonical bytes followed by the work
  /// its construction consumed, one u64 per work unit.
  llvm::Expected<std::vector<std::uint8_t>> start() const;

private:
  PreparedCorrectionRoot(CorrectionRoot record, CorrectionRootFacts facts,
                         CorrectionEnvironmentIdentity identity,
                         SpatialCandidateCapture capture)
      : record_(std::move(record)), facts_(std::move(facts)),
        identity_(std::move(identity)), capture_(std::move(capture)) {}

  CorrectionRoot record_;
  CorrectionRootFacts facts_;
  CorrectionEnvironmentIdentity identity_;
  SpatialCandidateCapture capture_;

  friend class CorrectionRootCache;
  friend class CorrectionEnvironment;
};

struct CorrectionCacheStatistics final {
  std::uint64_t problemFreezes;
  std::uint64_t rootConstructions;
  std::uint64_t restartStartConstructions;
};

using CorrectionProblemAdmission =
    std::variant<FrozenSpatialPnrProblemHandle, SpatialPnrGenerationOutcome>;

struct CorrectionWitness final {
  ArtifactRootReference reference;
  std::vector<CorrectionAssignmentBinding> bindings;
  std::vector<std::size_t> anchorBindings;
};

struct CorrectionCounterpartResult final {
  std::vector<CorrectionWitness> witnesses;
  std::optional<mapping_debug::ClosureStatus> terminationCause;
};

/// Sizes the corpus problem pool for one counterpart calibration per worker.
/// The counterpart has already passed structural validation.
std::uint32_t
correctionConstructionWorkerCount(const ResolvedPnrConfigView &counterpart,
                                  std::uint32_t requestedWorkers,
                                  std::uint64_t memoryBytes);

/// Retains problem freezes and restart seeds for its lifetime, and prepared
/// roots until `releaseRoots`. A corpus construction job owns one per
/// problem: verifying a constructed root replays it from this cache, and the
/// job releases each root once it is verified or rejected. Adoption in a
/// training process uses the process cache.
/// Import the exact input artifact closure without freezing or constructing it.
llvm::Error verifyCorrectionProblemInputs(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionProblemRef &problem, const ArtifactStore &store);

class CorrectionRootCache final {
public:
  CorrectionRootCache();
  ~CorrectionRootCache();
  static CorrectionRootCache &process();

  llvm::Expected<CorrectionProblemAdmission>
  prepareProblem(const ResolvedCorrectionEnvironmentView &view,
                 const CorrectionProblemRef &problem,
                 const ArtifactStore &store);

  /// Run the ordinary counterpart once and project only its published
  /// mappings. Anchor positions are in canonical frozen realization order.
  llvm::Expected<CorrectionCounterpartResult>
  counterpartResult(const ResolvedCorrectionEnvironmentView &view,
                    const CorrectionProblemRef &problem,
                    const ArtifactStore &store,
                    const ResolvedPnrConfigView &counterpart);

  llvm::Expected<PreparedCorrectionRootHandle>
  prepare(const ResolvedCorrectionEnvironmentView &view,
          const CorrectionProblemRef &problem,
          const CorrectionRootRecipe &recipe, const ArtifactStore &store,
          const ResolvedPnrConfigView *counterpart = nullptr);

  llvm::Expected<PreparedCorrectionRootHandle>
  validate(const ResolvedCorrectionEnvironmentView &view,
           const CorrectionEnvironmentIdentity &identity,
           const CorrectionRoot &record, const ArtifactStore &store,
           const ResolvedPnrConfigView *counterpart = nullptr);

  /// Restores a recorded root from its persisted start without constructing
  /// it. The problem is frozen through this cache; the start must decode,
  /// reproduce the recorded objective, and not end at run start.
  llvm::Expected<PreparedCorrectionRootHandle>
  restore(const ResolvedCorrectionEnvironmentView &view,
          const CorrectionEnvironmentIdentity &identity,
          const CorrectionRoot &record, llvm::ArrayRef<std::uint8_t> start,
          const ArtifactStore &store);

  /// Drops every retained prepared root; a later prepare constructs again.
  void releaseRoots();

  CorrectionCacheStatistics statistics() const;

private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
};

} // namespace loom::pnr

#endif
