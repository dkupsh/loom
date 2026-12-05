#ifndef LOOM_PNR_CORRECTIONENVIRONMENTVIEW_H
#define LOOM_PNR_CORRECTIONENVIRONMENTVIEW_H

#include "Evaluation/ModelParameterBundle.h"
#include "PnR/PnrConfig.h"
#include "PnR/SpatialPnrGenerator.h"

namespace loom::pnr {

inline constexpr llvm::StringLiteral correctionEnvironmentDescriptor =
    "loom.ml.correction_environment 2.0";

enum class CorrectionEnvironmentFailure : std::uint8_t {
  MalformedView,
  FingerprintMismatch,
  ConfigMismatch,
  PolicyContract,
  SlotSearch,
  CompletionGoal,
  MixedLevel,
  InterleavedLevels,
  UnweightedTemporaryViolation,
  ViolationCode,
  ProblemImport,
  ProblemRejected,
  CounterpartConfig,
  RestartOrdinal,
  ReplayDescriptor,
  Objective,
  QualityAnchor,
  AssignmentKey,
  DuplicateAssignmentKey,
  AssignmentIntrinsicInvalid,
  AssignmentWorkLimit,
  AssignmentNoop,
  SeedProvenInfeasible,
  SeedRejected,
  SeedWorkLimit,
  AnnealingFeasible,
  UnplacedRealizations,
  RunStartEnding,
  MalformedRoot,
  MalformedStart,
  RootDigest,
  RootMembership,
  SplitMismatch,
  Distribution,
  EpisodeIndexExhausted,
  Precondition,
  OwnerInternal,
  RewardCapacity,
  ResourceExhausted,
  ArtifactIO,
};

class CorrectionEnvironmentError final
    : public llvm::ErrorInfo<CorrectionEnvironmentError> {
public:
  static char ID;

  CorrectionEnvironmentError(
      CorrectionEnvironmentFailure kind, std::string diagnostic,
      std::optional<InternalSpatialPnrGenerationReason> owner = std::nullopt,
      std::optional<SpatialPnrGenerationOutcome> problemFailure = std::nullopt)
      : kind_(kind), diagnostic_(std::move(diagnostic)), owner_(owner),
        problemFailure_(std::move(problemFailure)) {}

  CorrectionEnvironmentFailure kind() const { return kind_; }
  std::optional<InternalSpatialPnrGenerationReason> owner() const {
    return owner_;
  }
  const std::optional<SpatialPnrGenerationOutcome> &problemFailure() const {
    return problemFailure_;
  }
  void log(llvm::raw_ostream &stream) const override;
  std::error_code convertToErrorCode() const override;

private:
  CorrectionEnvironmentFailure kind_;
  std::string diagnostic_;
  std::optional<InternalSpatialPnrGenerationReason> owner_;
  std::optional<SpatialPnrGenerationOutcome> problemFailure_;
};

struct CorrectionConfigBytes final {
  llvm::ArrayRef<std::uint8_t> descriptor;
  llvm::ArrayRef<std::uint8_t> bytes;
  ComponentViewDigest digest;
};

struct CorrectionEnvironmentIdentity final {
  ComponentViewDigest fingerprint;
  ComponentViewDigest configDigest;
  std::string environmentDescriptor;

  friend bool operator==(const CorrectionEnvironmentIdentity &a,
                         const CorrectionEnvironmentIdentity &b) {
    return a.fingerprint == b.fingerprint && a.configDigest == b.configDigest &&
           a.environmentDescriptor == b.environmentDescriptor;
  }
};

class ResolvedCorrectionEnvironmentView final {
public:
  /// Produces the canonical view using the correction profile's contract.
  static llvm::Expected<ResolvedCorrectionEnvironmentView>
  project(CorrectionConfigBytes config);

  /// Adopts the view independently of the supplied config's canonical bytes.
  static llvm::Expected<ResolvedCorrectionEnvironmentView>
  adopt(llvm::StringRef descriptor, llvm::ArrayRef<std::uint8_t> bytes,
        CorrectionConfigBytes config);

  llvm::ArrayRef<std::uint8_t> canonicalViewBytes() const { return bytes_; }
  const evaluation::ModelParameterContractRef &policyContract() const {
    return contract_;
  }
  const ResolvedPnrConfigView &config() const { return config_; }
  const CorrectionEnvironmentIdentity &identity() const { return identity_; }
  llvm::ArrayRef<std::uint32_t> violationLevels() const { return violations_; }
  llvm::ArrayRef<std::uint32_t> measureLevels() const { return measures_; }

  llvm::Error
  validateIdentity(const CorrectionEnvironmentIdentity &other) const;

  /// Adopts the one counterpart config, which differs from C only in its
  /// Spatial slot search.
  llvm::Expected<ResolvedPnrConfigView>
  adoptCounterpart(CorrectionConfigBytes counterpart) const;

  /// Checks whether the counterpart differs only in the Spatial slot search.
  llvm::Error
  validateCounterpart(const ResolvedPnrConfigView &counterpart) const;

private:
  ResolvedCorrectionEnvironmentView(
      std::vector<std::uint8_t> bytes,
      evaluation::ModelParameterContractRef contract,
      ResolvedPnrConfigView config, CorrectionEnvironmentIdentity identity,
      std::vector<std::uint32_t> violations,
      std::vector<std::uint32_t> measures)
      : bytes_(std::move(bytes)), contract_(std::move(contract)),
        config_(std::move(config)), identity_(std::move(identity)),
        violations_(std::move(violations)), measures_(std::move(measures)) {}

  std::vector<std::uint8_t> bytes_;
  evaluation::ModelParameterContractRef contract_;
  ResolvedPnrConfigView config_;
  CorrectionEnvironmentIdentity identity_;
  std::vector<std::uint32_t> violations_;
  std::vector<std::uint32_t> measures_;
};

} // namespace loom::pnr

#endif
