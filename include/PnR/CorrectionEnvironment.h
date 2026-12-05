#ifndef LOOM_PNR_CORRECTIONENVIRONMENT_H
#define LOOM_PNR_CORRECTIONENVIRONMENT_H

#include "PnR/CorrectionObservation.h"
#include "PnR/CorrectionRoot.h"

#include <functional>
#include <map>

namespace loom::pnr {

using CorrectionFileSha256 = std::array<std::uint8_t, 32>;

enum class CorrectionSplit : std::uint8_t { Train, Validation, Test };

struct CorrectionEpisodeId final {
  std::uint64_t runSeed;
  std::uint64_t envRunnerIndex;
  std::uint64_t vectorIndex;
  std::uint64_t localEpisodeIndex;

  friend bool operator==(const CorrectionEpisodeId &a,
                         const CorrectionEpisodeId &b) {
    return a.runSeed == b.runSeed && a.envRunnerIndex == b.envRunnerIndex &&
           a.vectorIndex == b.vectorIndex &&
           a.localEpisodeIndex == b.localEpisodeIndex;
  }
};

struct CorrectionRootIdentity final {
  CorrectionProblemRef problem;
  CorrectionRootRecipe recipe;
  CorrectionFileSha256 fileSha256;

  friend bool operator==(const CorrectionRootIdentity &a,
                         const CorrectionRootIdentity &b) {
    return a.problem == b.problem && a.recipe == b.recipe &&
           a.fileSha256 == b.fileSha256;
  }
};

/// The manifest owner supplies exactly its admitted rows. The decoder must
/// strictly import the root record from the supplied file bytes.
using CorrectionRootDecoder = llvm::function_ref<llvm::Expected<CorrectionRoot>(
    llvm::ArrayRef<std::uint8_t>)>;

struct CorrectionAdmittedRootFile final {
  CorrectionFileSha256 fileSha256;
  llvm::ArrayRef<std::uint8_t> bytes;
  /// The root's persisted start. Only adoption reads it.
  llvm::ArrayRef<std::uint8_t> start;
};

struct CorrectionCorpusReplay final {
  llvm::StringRef correction;
  llvm::StringRef annealing;

  static CorrectionCorpusReplay current();
  llvm::Error validate() const;
};

class CorrectionCorpus final {
public:
  /// Admits each root by constructing it again through `cache`. Only start
  /// verification replays roots.
  static llvm::Expected<std::shared_ptr<const CorrectionCorpus>>
  replay(const ResolvedCorrectionEnvironmentView &view,
         const CorrectionEnvironmentIdentity &identity,
         CorrectionConfigBytes config, CorrectionConfigBytes counterpart,
         CorrectionSplit split, CorrectionCorpusReplay replay,
         llvm::ArrayRef<CorrectionAdmittedRootFile> files,
         CorrectionRootDecoder decode, const ArtifactStore &store,
         CorrectionRootCache &cache);

  /// Admits each root by restoring its persisted start through `cache`.
  static llvm::Expected<std::shared_ptr<const CorrectionCorpus>>
  adopt(const ResolvedCorrectionEnvironmentView &view,
        const CorrectionEnvironmentIdentity &identity,
        CorrectionConfigBytes config, CorrectionConfigBytes counterpart,
        CorrectionSplit split, CorrectionCorpusReplay replay,
        llvm::ArrayRef<CorrectionAdmittedRootFile> files,
        CorrectionRootDecoder decode, const ArtifactStore &store,
        CorrectionRootCache &cache);

  const CorrectionEnvironmentIdentity &identity() const { return identity_; }
  CorrectionSplit split() const { return split_; }
  /// The admitted root with this file digest, or null.
  const PreparedCorrectionRootHandle *
  root(const CorrectionFileSha256 &fileSha256) const;

private:
  CorrectionCorpus(CorrectionEnvironmentIdentity identity,
                   CorrectionSplit split)
      : identity_(std::move(identity)), split_(split) {}

  struct Entry final {
    CorrectionRootIdentity identity;
    PreparedCorrectionRootHandle prepared;
  };

  using Admission = llvm::function_ref<
      llvm::Expected<PreparedCorrectionRootHandle>(
          const CorrectionRoot &, const CorrectionAdmittedRootFile &,
          const ResolvedPnrConfigView &annealing)>;
  static llvm::Expected<std::shared_ptr<const CorrectionCorpus>>
  admit(const ResolvedCorrectionEnvironmentView &view,
        const CorrectionEnvironmentIdentity &identity,
        CorrectionConfigBytes config, CorrectionConfigBytes counterpart,
        CorrectionSplit split, CorrectionCorpusReplay replay,
        llvm::ArrayRef<CorrectionAdmittedRootFile> files,
        CorrectionRootDecoder decode, Admission prepare);

  CorrectionEnvironmentIdentity identity_;
  CorrectionSplit split_;
  std::map<CorrectionFileSha256, Entry> roots_;

  friend class CorrectionEnvironment;
};

/// One episode-keyed stream, usable only during the training owner's draw.
class CorrectionRootRandomStream final {
public:
  CorrectionRootRandomStream(const CorrectionRootRandomStream &) = delete;
  CorrectionRootRandomStream &
  operator=(const CorrectionRootRandomStream &) = delete;

  std::uint64_t nextU64();
  llvm::Expected<std::uint64_t> nextBounded(std::uint64_t upperBound);

private:
  explicit CorrectionRootRandomStream(const CorrectionEpisodeId &id);
  std::array<std::uint8_t, 32> key_;
  std::uint64_t words_ = 0;
  friend class CorrectionEnvironment;
};

struct CorrectionRootDistribution final {
  CorrectionEnvironmentIdentity identity;
  CorrectionSplit split;
  std::vector<CorrectionFileSha256> support;
  /// The distribution, including any hierarchy and weights, belongs to
  /// training. The native draw returns an identifier in its declared support.
  std::function<llvm::Expected<CorrectionFileSha256>(
      CorrectionRootRandomStream &)>
      draw;
};

struct CorrectionResetInfo final {
  CorrectionRootIdentity root;
};

struct CorrectionTerminalInfo final {
  dse::ObjectiveVector objective;
  CorrectionViolationCounts violations;
  std::optional<double> qualityTarget;
};

struct CorrectionStepInfo final {
  SpatialCorrectionProbeOutcome outcome;
  SpatialCorrectionResolution resolution;
  dse::ObjectiveDifferenceSign energyDifferenceSign;
  std::optional<SpatialCorrectionEnding> ending;
  std::optional<SpatialCorrectionHandoffKind> handoff;
  std::optional<CorrectionTerminalInfo> terminal;
};

/// Logged decision counts for the training value heads.
using CorrectionEnvironmentClock = std::array<float, 4>;

struct CorrectionResetResult final {
  const CorrectionObservation *observation;
  const CorrectionEnvironmentClock *clock;
  CorrectionResetInfo info;
};

struct CorrectionStepResult final {
  const CorrectionObservation *observation;
  const CorrectionEnvironmentClock *clock;
  double reward;
  bool terminated;
  bool truncated;
  CorrectionStepInfo info;
};

struct CorrectionResetStatistics final {
  std::uint64_t restores = 0;
  std::uint64_t draws = 0;
  std::uint64_t randomWords = 0;
};

/// One instance belongs to one thread. Observation pointers and their member
/// buffers are borrowed through the next step or reset.
class CorrectionEnvironment final {
public:
  static llvm::Expected<std::unique_ptr<CorrectionEnvironment>>
  create(ResolvedCorrectionEnvironmentView view,
         std::shared_ptr<const CorrectionCorpus> corpus, CorrectionSplit split,
         CorrectionEpisodeId nextEpisode,
         const CorrectionEnvironmentIdentity &checkpointIdentity);
  ~CorrectionEnvironment();

  llvm::Error installDistribution(CorrectionRootDistribution distribution);
  llvm::Expected<CorrectionResetResult>
  reset(std::optional<CorrectionFileSha256> overrideRoot = std::nullopt);
  llvm::Expected<CorrectionStepResult> step(SpatialCorrectionAction action);

  /// The owner-produced observation for policy scoring during an episode.
  const CorrectionObservation *activeObservation() const;

  const CorrectionEpisodeId &nextEpisode() const { return nextEpisode_; }
  const CorrectionResetStatistics &resetStatistics() const {
    return statistics_;
  }

private:
  CorrectionEnvironment(ResolvedCorrectionEnvironmentView view,
                        std::shared_ptr<const CorrectionCorpus> corpus,
                        CorrectionEpisodeId nextEpisode);

  struct Episode;
  ResolvedCorrectionEnvironmentView view_;
  std::shared_ptr<const CorrectionCorpus> corpus_;
  CorrectionEpisodeId nextEpisode_;
  std::optional<CorrectionRootDistribution> distribution_;
  std::unique_ptr<Episode> episode_;
  CorrectionResetStatistics statistics_;
  CorrectionObservation observation_;
  CorrectionEnvironmentClock clock_{};
};

} // namespace loom::pnr

#endif
