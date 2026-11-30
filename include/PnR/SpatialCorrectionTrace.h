#ifndef LOOM_PNR_SPATIALCORRECTIONTRACE_H
#define LOOM_PNR_SPATIALCORRECTIONTRACE_H

#include "Common/ComponentViewDigest.h"
#include "PnR/SpatialCorrection.h"
#include "PnR/SpatialPnrGenerator.h"

#include <tuple>

namespace loom::pnr {

inline constexpr ArtifactSchemaDescriptor spatialCorrectionTraceSchema{
    "loom.spatial_pnr.correction_trace", {1, 0}};

struct SpatialCorrectionTraceDescriptor final {
  std::string identity;
  SchemaVersion version;

  auto key() const { return std::tie(identity, version); }
  friend bool operator==(const SpatialCorrectionTraceDescriptor &lhs,
                         const SpatialCorrectionTraceDescriptor &rhs) {
    return lhs.key() == rhs.key();
  }
};

struct SpatialCorrectionTraceView final {
  SpatialCorrectionTraceDescriptor descriptor;
  ComponentViewDigest digest;

  auto key() const { return std::tie(descriptor, digest); }
  friend bool operator==(const SpatialCorrectionTraceView &lhs,
                         const SpatialCorrectionTraceView &rhs) {
    return lhs.key() == rhs.key();
  }
};

struct SpatialCorrectionTraceRoots final {
  ArtifactRootReference dataflow;
  ArtifactRootReference techMapping;
  ArtifactRootReference fabric;
  ArtifactRootReference constraints;

  auto key() const {
    return std::tie(dataflow, techMapping, fabric, constraints);
  }
  friend bool operator==(const SpatialCorrectionTraceRoots &lhs,
                         const SpatialCorrectionTraceRoots &rhs) {
    return lhs.key() == rhs.key();
  }
};

struct SpatialCorrectionTraceInvocation final {
  SpatialCorrectionTraceRoots roots;
  SpatialCorrectionTraceView config;
  SpatialCorrectionTraceView physicalTiming;
  SpatialCorrectionTraceDescriptor freeze;
  SpatialCorrectionTraceDescriptor objective;
  SpatialCorrectionTraceDescriptor correction;
  std::optional<std::uint64_t> publicationCap;

  auto key() const {
    return std::tie(roots, config, physicalTiming, freeze, objective,
                    correction, publicationCap);
  }
  friend bool operator==(const SpatialCorrectionTraceInvocation &lhs,
                         const SpatialCorrectionTraceInvocation &rhs) {
    return lhs.key() == rhs.key();
  }
};

struct SpatialCorrectionTraceComputeValue final {
  fabric::FabricFuOccurrenceRef occurrence;
  fabric::InstructionContextRef context;

  auto key() const { return std::tie(occurrence, context); }
  friend bool operator==(const SpatialCorrectionTraceComputeValue &lhs,
                         const SpatialCorrectionTraceComputeValue &rhs) {
    return lhs.key() == rhs.key();
  }
};

using SpatialCorrectionTraceAnchor =
    std::variant<mapping::TechComputeRealizationRef,
                 mapping::TechMemoryRealizationRef>;
using SpatialCorrectionTraceValue =
    std::variant<SpatialCorrectionTraceComputeValue,
                 fabric::FabricMemoryOccurrenceRef>;

struct SpatialCorrectionTraceDecision final {
  SpatialCorrectionTraceAnchor anchor;
  SpatialCorrectionTraceValue value;

  auto key() const { return std::tie(anchor, value); }
  friend bool operator==(const SpatialCorrectionTraceDecision &lhs,
                         const SpatialCorrectionTraceDecision &rhs) {
    return lhs.key() == rhs.key();
  }
};

enum class SpatialCorrectionSlotStop : std::uint8_t {
  Completed = 0,
  Interrupted = 1,
  SuffixFailed = 2,
};

struct SpatialCorrectionTraceSlot final {
  std::uint64_t restartOrdinal;
  std::vector<SpatialCorrectionTraceDecision> decisions;
  std::optional<SpatialCorrectionEnding> ending;
  SpatialCorrectionSlotStop stop;

  auto key() const { return std::tie(restartOrdinal, decisions, ending, stop); }
  friend bool operator==(const SpatialCorrectionTraceSlot &lhs,
                         const SpatialCorrectionTraceSlot &rhs) {
    return lhs.key() == rhs.key();
  }
};

struct SpatialCorrectionTraceInterrupted final {
  friend bool operator==(SpatialCorrectionTraceInterrupted,
                         SpatialCorrectionTraceInterrupted) {
    return true;
  }
};
struct SpatialCorrectionTraceUnsupported final {
  friend bool operator==(SpatialCorrectionTraceUnsupported,
                         SpatialCorrectionTraceUnsupported) {
    return true;
  }
};

using SpatialCorrectionTraceOutcome =
    std::variant<PnrGenerationTermination, SpatialPnrInfeasibilityProofKind,
                 IncompleteSpatialPnrGenerationReason,
                 SpatialCorrectionTraceInterrupted,
                 SpatialCorrectionTraceUnsupported>;

struct SpatialCorrectionTrace final {
  SpatialCorrectionTraceInvocation invocation;
  ArtifactRootReference policyBundle;
  SpatialCorrectionTraceOutcome outcome;
  std::vector<ArtifactRootReference> candidates;
  std::vector<SpatialCorrectionTraceSlot> slots;

  auto key() const {
    return std::tie(invocation, policyBundle, outcome, candidates, slots);
  }
  friend bool operator==(const SpatialCorrectionTrace &lhs,
                         const SpatialCorrectionTrace &rhs) {
    return lhs.key() == rhs.key();
  }
};

SpatialCorrectionTraceInvocation
describeSpatialCorrectionTraceInvocation(const SpatialPnrGenerationInputs &);

/// Projects the closed semantic outcome carried by a trace, if publishable.
std::optional<SpatialCorrectionTraceOutcome>
describeSpatialCorrectionTraceOutcome(const SpatialPnrGenerationOutcome &);

llvm::Expected<CanonicalSemanticBytes>
encodeSpatialCorrectionTrace(const SpatialCorrectionTrace &trace);

/// Strict canonical decode. This only interprets the trace wire. The
/// invocation-specific domain, configuration and slot checks belong to replay.
llvm::Expected<SpatialCorrectionTrace>
decodeSpatialCorrectionTrace(const CanonicalSemanticBytes &bytes);

/// Resolves the four problem roots. Policy provenance and expected Mapping
/// outputs are carried as references and are independent of store residency.
llvm::Expected<SpatialCorrectionTrace>
importSpatialCorrectionTrace(const ArtifactRootReference &reference,
                             const ArtifactStore &store);

} // namespace loom::pnr

#endif // LOOM_PNR_SPATIALCORRECTIONTRACE_H
