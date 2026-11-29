#include "CorrectionEnvironmentInternal.h"

#include "PnR/SpatialAnnealingSearch.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Endian.h"

namespace loom::pnr {
namespace {

using Failure = CorrectionEnvironmentFailure;
using correction_detail::fail;

llvm::ArrayRef<std::uint8_t> bytesOf(llvm::StringRef value) {
  return llvm::ArrayRef(reinterpret_cast<const std::uint8_t *>(value.data()),
                        value.size());
}

const evaluation::ModelParameterContractRef &policyContractRef() {
  static const auto contract =
      llvm::cantFail(evaluation::ModelParameterContractRef::get(
          "loom.pnr.correction_policy", {1, 0}, 0));
  return contract;
}

std::vector<std::uint8_t> encodeView(const ComponentViewDigest &digest) {
  const auto contract =
      evaluation::canonicalModelParameterContractReferenceBytes(
          policyContractRef());
  std::vector<std::uint8_t> bytes(digest.bytes().begin(), digest.bytes().end());
  llvm::append_range(bytes, contract);
  return bytes;
}

llvm::Error partitionLevels(const ResolvedPnrConfigView &config,
                            std::vector<std::uint32_t> &violations,
                            std::vector<std::uint32_t> &measures) {
  const auto &catalog = config.selectedObjectiveCatalogs();
  const auto &policy = config.policy();
  std::array<bool, resolvedPnrViolationKindCount> weighted{};
  const auto &ordering =
      catalog.totalOrderings[policy.objectiveSelection.selectedTotalOrdering];
  for (auto level : ordering.weightedLevels) {
    bool hasViolation = false;
    bool hasMeasure = false;
    for (const auto &term : catalog.weightedLevels[level].terms) {
      const auto &dimension = catalog.dimensions[term.dimension];
      const auto *violation =
          std::get_if<ResolvedMappingViolationObjectiveSource>(
              &dimension.source);
      if (!violation) {
        hasMeasure = true;
        continue;
      }
      hasViolation = true;
      if (dimension.direction != ResolvedObjectiveDirection::Minimize ||
          !(dimension.origin == resolvedObjectiveInteger(0)) ||
          !(dimension.quantum == resolvedObjectiveInteger(1)) ||
          dimension.lowerIndex != 0)
        return fail(Failure::ViolationCode, "invalid violation objective code");
      if (term.weight > 0)
        weighted[static_cast<unsigned>(violation->kind)] = true;
    }
    if (hasViolation && hasMeasure)
      return fail(Failure::MixedLevel, "a level mixes violations and measures");
    if (hasViolation && !measures.empty())
      return fail(Failure::InterleavedLevels, "a violation follows a measure");
    (hasViolation ? violations : measures).push_back(level);
  }
  for (auto kind : policy.temporaryViolations.admitted)
    if (!weighted[static_cast<unsigned>(kind)])
      return fail(Failure::UnweightedTemporaryViolation,
                  "a temporary violation has no positive weight");
  return llvm::Error::success();
}

} // namespace

char CorrectionEnvironmentError::ID;

void CorrectionEnvironmentError::log(llvm::raw_ostream &stream) const {
  stream << diagnostic_;
}

std::error_code CorrectionEnvironmentError::convertToErrorCode() const {
  return llvm::inconvertibleErrorCode();
}

llvm::Expected<ResolvedCorrectionEnvironmentView>
ResolvedCorrectionEnvironmentView::project(CorrectionConfigBytes config) {
  return adopt(correctionEnvironmentDescriptor, encodeView(config.digest),
               config);
}

llvm::Expected<ResolvedCorrectionEnvironmentView>
ResolvedCorrectionEnvironmentView::adopt(llvm::StringRef descriptor,
                                         llvm::ArrayRef<std::uint8_t> bytes,
                                         CorrectionConfigBytes supplied) {
  if (descriptor != correctionEnvironmentDescriptor ||
      bytes.size() < ComponentViewDigest::byteSize)
    return fail(Failure::MalformedView, "invalid correction environment view");
  if (bytes.take_front(ComponentViewDigest::byteSize) !=
      llvm::ArrayRef(supplied.digest.bytes()))
    return fail(Failure::ConfigMismatch, "view names another Spatial config");
  auto canonical = encodeView(supplied.digest);
  if (bytes != llvm::ArrayRef(canonical))
    return fail(Failure::PolicyContract,
                "view selects another policy contract");
  auto config = adoptResolvedSpatialPnrConfigView(
      supplied.descriptor, supplied.bytes, supplied.digest);
  if (!config)
    return fail(Failure::MalformedView, llvm::toString(config.takeError()));
  const auto &search = config->policy().search;
  if (!search.correctionPolicy())
    return fail(Failure::SlotSearch, "environment requires learned correction");
  if (search.completionGoal != ResolvedPnrCompletionGoal::ExhaustConfiguredWork)
    return fail(Failure::CompletionGoal,
                "environment requires exhaustive search");

  std::vector<std::uint32_t> violations, measures;
  if (auto error = partitionLevels(*config, violations, measures))
    return std::move(error);
  // Frame the profile descriptor separately from the canonical view bytes.
  std::vector<std::uint8_t> fingerprintBytes(4);
  llvm::support::endian::write32be(fingerprintBytes.data(),
                                   spatialCorrectionDescriptor.size());
  llvm::append_range(fingerprintBytes, bytesOf(spatialCorrectionDescriptor));
  llvm::append_range(fingerprintBytes, canonical);
  auto fingerprint =
      computeComponentViewDigest(bytesOf(descriptor), fingerprintBytes);
  if (!fingerprint)
    return fail(Failure::MalformedView,
                llvm::toString(fingerprint.takeError()));
  return ResolvedCorrectionEnvironmentView(
      std::move(canonical), policyContractRef(), std::move(*config),
      {*fingerprint, supplied.digest, descriptor.str()}, std::move(violations),
      std::move(measures));
}

llvm::Error ResolvedCorrectionEnvironmentView::validateIdentity(
    const CorrectionEnvironmentIdentity &other) const {
  if (other.configDigest != identity_.configDigest)
    return fail(Failure::ConfigMismatch,
                "Spatial configuration digest mismatch");
  if (other.fingerprint != identity_.fingerprint ||
      other.environmentDescriptor != identity_.environmentDescriptor)
    return fail(Failure::FingerprintMismatch,
                "correction environment fingerprint mismatch");
  return llvm::Error::success();
}

static llvm::Error validateCounterpartConfig(
    const ResolvedCorrectionEnvironmentView &view,
    const ResolvedPnrConfigView &counterpart) {
  if (counterpart.domain() != PnrConfigDomain::Spatial ||
      counterpart.policy().search.correctionPolicy() ||
      !sameSpatialPnrConfigOutsideSlotSearch(view.config(), counterpart))
    return fail(Failure::CounterpartConfig,
                "counterpart must differ only in its Spatial slot search");
  const auto &annealing = counterpart.policy().search.annealingSearch().annealing;
  if (auto error = SpatialAnnealingSearchScratch::validateCalibrationCapacity(
          annealing))
    return fail(Failure::CounterpartConfig, llvm::toString(std::move(error)));
  return llvm::Error::success();
}

llvm::Error ResolvedCorrectionEnvironmentView::validateCounterpartForAnnealing(
    const ResolvedPnrConfigView &counterpart) const {
  if (auto error = validateCounterpartConfig(*this, counterpart))
    return error;
  const auto &annealing = counterpart.policy().search.annealingSearch().annealing;
  if (auto error = SpatialAnnealingSearchScratch::validateCalibrationReservation(
          annealing))
    return correction_detail::ownerError(
        InternalSpatialPnrGenerationReason::Annealing, std::move(error));
  return llvm::Error::success();
}

llvm::Expected<ResolvedPnrConfigView>
ResolvedCorrectionEnvironmentView::adoptCounterpart(
    CorrectionConfigBytes counterpart) const {
  auto config = adoptResolvedSpatialPnrConfigView(
      counterpart.descriptor, counterpart.bytes, counterpart.digest);
  if (!config)
    return fail(Failure::CounterpartConfig, llvm::toString(config.takeError()));
  if (auto error = validateCounterpartConfig(*this, *config))
    return std::move(error);
  return config;
}

} // namespace loom::pnr
