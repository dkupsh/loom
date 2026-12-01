#include "SpatialPnrRestart.h"

#include "Common/ArtifactLocalReference.h"
#include "Evaluation/ModelParameterBundle.h"
#include "Fabric/Artifact/FabricArtifactLocalReference.h"
#include "Mapping/IR/MappingSchema.h"
#include "SpatialBindingRelationModel.h"
#include "SpatialCorrectionInternal.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Endian.h"

namespace loom::pnr {
namespace {

enum class OutcomeTag : std::uint8_t {
  Generated = 0,
  ProvenInfeasible = 1,
  Incomplete = 2,
  Interrupted = 3,
  Unsupported = 4,
};

enum class DecisionTag : std::uint8_t { Compute = 0, Memory = 1 };
enum class Presence : std::uint8_t { Absent = 0, Present = 1 };

llvm::Error invalid(const llvm::Twine &message) {
  return artifactContentError("Spatial correction trace: " + message);
}

ArtifactRootReference root(const ArtifactSchemaDescriptor &schema,
                           const ArtifactIdentity &identity) {
  return {schema.identity.str(), schema.version, identity};
}

bool hasSchema(const ArtifactRootReference &reference,
               const ArtifactSchemaDescriptor &schema) {
  return reference.schemaIdentity == schema.identity &&
         reference.schemaVersion == schema.version;
}

std::array<ArtifactRootReference const *, 4>
problemRoots(const SpatialCorrectionTraceRoots &roots) {
  return {&roots.dataflow, &roots.techMapping, &roots.fabric,
          &roots.constraints};
}

llvm::Error resolveProblemRoots(const SpatialCorrectionTraceRoots &roots,
                                const ArtifactStore &store) {
  for (const auto *problem : problemRoots(roots)) {
    auto resolved = store.get(*problem);
    if (!resolved)
      return resolved.takeError();
  }
  return llvm::Error::success();
}

SpatialCorrectionTraceDescriptor describeVersion(llvm::StringRef spelling,
                                                 char separator = '.') {
  auto [identityAndMajor, minor] = spelling.rsplit('.');
  auto [identity, major] = identityAndMajor.rsplit(separator);
  SchemaVersion version;
  if (major.getAsInteger(10, version.major) ||
      minor.getAsInteger(10, version.minor))
    llvm_unreachable("invalid version in a registered descriptor");
  return {identity.str(), version};
}

SpatialCorrectionTraceView describeView(llvm::ArrayRef<std::uint8_t> descriptor,
                                        const ComponentViewDigest &digest) {
  return {describeVersion(llvm::toStringRef(descriptor)), digest};
}

// The trace uses three fixed-width Fabric reference types. Their payload
// widths come from the owner codec, including its nested entity kind tags.
template <typename Ref> std::size_t fabricReferenceSize() {
  static const auto bytes =
      sizeof(std::uint32_t) + fabric::canonicalFabricBytes(Ref{}).size();
  return bytes;
}

class Writer final {
public:
  void append(llvm::ArrayRef<std::uint8_t> bytes) {
    bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
  }
  template <typename Enum> void tag(Enum value) {
    bytes_.push_back(static_cast<std::uint8_t>(value));
  }
  template <typename Integer> void integer(Integer value) {
    std::uint8_t data[sizeof(value)];
    llvm::support::endian::write<Integer, llvm::endianness::big>(data, value);
    append(data);
  }
  void reference(const ArtifactRootReference &reference) {
    append(encodeArtifactRootReference(reference));
  }
  void descriptor(const SpatialCorrectionTraceDescriptor &descriptor) {
    integer<std::uint64_t>(descriptor.identity.size());
    append(llvm::arrayRefFromStringRef(descriptor.identity));
    integer(descriptor.version.major);
    integer(descriptor.version.minor);
  }
  void view(const SpatialCorrectionTraceView &view) {
    descriptor(view.descriptor);
    append(view.digest.bytes());
  }
  template <typename Ref> void fabricReference(const Ref &ref) {
    integer(fabric::fabricArtifactLocalReferenceKindOrdinal(
        fabric::FabricArtifactLocalReferenceKindTraits<Ref>::kind));
    append(fabric::canonicalFabricBytes(ref));
  }

  CanonicalSemanticBytes take() {
    return CanonicalSemanticBytes(std::move(bytes_));
  }

private:
  std::vector<std::uint8_t> bytes_;
};

class Reader final {
public:
  explicit Reader(llvm::ArrayRef<std::uint8_t> bytes) : bytes_(bytes) {}

  template <typename Integer> llvm::Expected<Integer> integer() {
    auto data = take(sizeof(Integer));
    if (!data)
      return data.takeError();
    return llvm::support::endian::read<Integer, llvm::endianness::big>(
        data->data());
  }
  template <typename Enum> llvm::Expected<Enum> tag(Enum last) {
    auto byte = integer<std::uint8_t>();
    if (!byte)
      return byte.takeError();
    if (*byte > static_cast<std::uint8_t>(last))
      return invalid("unknown tag");
    return static_cast<Enum>(*byte);
  }
  llvm::Expected<std::uint64_t> count(std::size_t minimumItemBytes) {
    auto length = integer<std::uint64_t>();
    if (!length)
      return length.takeError();
    if (*length > bytes_.size() / minimumItemBytes)
      return invalid("truncated list or string");
    return *length;
  }
  llvm::Expected<ArtifactRootReference> reference() {
    auto decoded = decodeArtifactRootReferencePrefix(bytes_);
    if (!decoded)
      return decoded.takeError();
    bytes_ = bytes_.drop_front(decoded->byteCount);
    return std::move(decoded->reference);
  }
  llvm::Expected<SpatialCorrectionTraceDescriptor> descriptor() {
    auto length = count(1);
    if (!length)
      return length.takeError();
    auto identity = take(*length);
    if (!identity)
      return identity.takeError();
    auto major = integer<std::uint32_t>();
    if (!major)
      return major.takeError();
    auto minor = integer<std::uint32_t>();
    if (!minor)
      return minor.takeError();
    return SpatialCorrectionTraceDescriptor{llvm::toStringRef(*identity).str(),
                                            {*major, *minor}};
  }
  llvm::Expected<SpatialCorrectionTraceView> view() {
    auto descriptorValue = descriptor();
    if (!descriptorValue)
      return descriptorValue.takeError();
    auto bytes = take(ComponentViewDigest::byteSize);
    if (!bytes)
      return bytes.takeError();
    auto digest = ComponentViewDigest::fromBytes(*bytes);
    if (!digest)
      return digest.takeError();
    return SpatialCorrectionTraceView{std::move(*descriptorValue), *digest};
  }
  template <typename Ref> llvm::Expected<Ref> fabricReference() {
    auto kind = integer<std::uint32_t>();
    if (!kind)
      return kind.takeError();
    if (*kind != fabric::fabricArtifactLocalReferenceKindOrdinal(
                     fabric::FabricArtifactLocalReferenceKindTraits<Ref>::kind))
      return invalid("wrong Fabric local reference kind");
    auto payload = take(fabricReferenceSize<Ref>() - sizeof(std::uint32_t));
    if (!payload)
      return payload.takeError();
    return fabric::decodeFabricRef<Ref>(*payload);
  }
  template <typename Value, typename Read>
  llvm::Expected<std::optional<Value>> optional(Read read) {
    auto present = tag(Presence::Present);
    if (!present)
      return present.takeError();
    if (*present == Presence::Absent)
      return std::optional<Value>{};
    auto value = read();
    if (!value)
      return value.takeError();
    return std::optional<Value>{std::move(*value)};
  }
  template <typename Value, typename Read>
  llvm::Expected<std::vector<Value>> list(std::size_t minimumItemBytes,
                                          Read read) {
    auto length = count(minimumItemBytes);
    if (!length)
      return length.takeError();
    std::vector<Value> values;
    for (std::uint64_t i = 0; i < *length; ++i) {
      auto value = read();
      if (!value)
        return value.takeError();
      values.push_back(std::move(*value));
    }
    return values;
  }

  bool empty() const { return bytes_.empty(); }

private:
  llvm::Expected<llvm::ArrayRef<std::uint8_t>> take(std::size_t length) {
    if (length > bytes_.size())
      return invalid("truncated field");
    auto result = bytes_.take_front(length);
    bytes_ = bytes_.drop_front(length);
    return result;
  }

  llvm::ArrayRef<std::uint8_t> bytes_;
};

void writeOutcome(Writer &writer,
                  const SpatialCorrectionTraceOutcome &outcome) {
  if (auto *generated = std::get_if<PnrGenerationTermination>(&outcome)) {
    writer.tag(OutcomeTag::Generated);
    writer.tag(*generated);
  } else if (auto *proof =
                 std::get_if<SpatialPnrInfeasibilityProofKind>(&outcome)) {
    writer.tag(OutcomeTag::ProvenInfeasible);
    writer.tag(*proof);
  } else if (auto *incomplete =
                 std::get_if<IncompleteSpatialPnrGenerationReason>(&outcome)) {
    writer.tag(OutcomeTag::Incomplete);
    writer.tag(*incomplete);
  } else if (std::holds_alternative<SpatialCorrectionTraceInterrupted>(
                 outcome)) {
    writer.tag(OutcomeTag::Interrupted);
  } else {
    writer.tag(OutcomeTag::Unsupported);
  }
}

template <typename Reason>
llvm::Expected<SpatialCorrectionTraceOutcome> readReason(Reader &reader,
                                                         Reason last) {
  auto reason = reader.tag(last);
  if (!reason)
    return reason.takeError();
  return SpatialCorrectionTraceOutcome{*reason};
}

llvm::Expected<SpatialCorrectionTraceOutcome> readOutcome(Reader &reader) {
  auto tag = reader.tag(OutcomeTag::Unsupported);
  if (!tag)
    return tag.takeError();
  switch (*tag) {
  case OutcomeTag::Generated:
    return readReason(reader, PnrGenerationTermination::ProofNotEstablished);
  case OutcomeTag::ProvenInfeasible:
    return readReason(
        reader, SpatialPnrInfeasibilityProofKind::GraphBoundaryEndpointHall);
  case OutcomeTag::Incomplete:
    return readReason(
        reader, IncompleteSpatialPnrGenerationReason::SemanticLimitReached);
  case OutcomeTag::Interrupted:
    return SpatialCorrectionTraceOutcome{SpatialCorrectionTraceInterrupted{}};
  case OutcomeTag::Unsupported:
    return SpatialCorrectionTraceOutcome{SpatialCorrectionTraceUnsupported{}};
  }
  llvm_unreachable("unknown outcome tag");
}

void writeDecision(Writer &writer,
                   const SpatialCorrectionTraceDecision &decision) {
  if (auto *compute =
          std::get_if<mapping::TechComputeRealizationRef>(&decision.anchor)) {
    writer.tag(DecisionTag::Compute);
    writer.integer(compute->entity);
  } else {
    writer.tag(DecisionTag::Memory);
    writer.integer(
        std::get<mapping::TechMemoryRealizationRef>(decision.anchor).entity);
  }
  if (auto *compute =
          std::get_if<SpatialCorrectionTraceComputeValue>(&decision.value)) {
    writer.tag(DecisionTag::Compute);
    writer.fabricReference(compute->occurrence);
    writer.fabricReference(compute->context);
  } else {
    writer.tag(DecisionTag::Memory);
    writer.fabricReference(
        std::get<fabric::FabricMemoryOccurrenceRef>(decision.value));
  }
}

llvm::Expected<SpatialCorrectionTraceDecision> readDecision(Reader &reader) {
  auto anchor = reader.tag(DecisionTag::Memory);
  if (!anchor)
    return anchor.takeError();
  auto entity = reader.integer<std::uint64_t>();
  if (!entity)
    return entity.takeError();
  SpatialCorrectionTraceAnchor realization =
      *anchor == DecisionTag::Compute
          ? SpatialCorrectionTraceAnchor{mapping::TechComputeRealizationRef{
                *entity}}
          : SpatialCorrectionTraceAnchor{
                mapping::TechMemoryRealizationRef{*entity}};
  auto value = reader.tag(DecisionTag::Memory);
  if (!value)
    return value.takeError();
  if (*value == DecisionTag::Compute) {
    auto fu = reader.fabricReference<fabric::FabricFuOccurrenceRef>();
    if (!fu)
      return fu.takeError();
    auto context = reader.fabricReference<fabric::InstructionContextRef>();
    if (!context)
      return context.takeError();
    return SpatialCorrectionTraceDecision{
        std::move(realization),
        SpatialCorrectionTraceComputeValue{*fu, *context}};
  }
  auto memory = reader.fabricReference<fabric::FabricMemoryOccurrenceRef>();
  if (!memory)
    return memory.takeError();
  return SpatialCorrectionTraceDecision{std::move(realization), *memory};
}

llvm::Expected<SpatialCorrectionTraceSlot> readSlot(Reader &reader) {
  auto ordinal = reader.integer<std::uint64_t>();
  if (!ordinal)
    return ordinal.takeError();
  // Both tags, the anchor entity, and at least one Fabric local kind.
  auto decisions = reader.list<SpatialCorrectionTraceDecision>(
      1 + 8 + 1 + 4, [&] { return readDecision(reader); });
  if (!decisions)
    return decisions.takeError();
  auto ending = reader.optional<SpatialCorrectionEnding>(
      [&] { return reader.tag(SpatialCorrectionEnding::FirstFeasible); });
  if (!ending)
    return ending.takeError();
  auto stop = reader.tag(SpatialCorrectionSlotStop::SuffixFailed);
  if (!stop)
    return stop.takeError();
  return SpatialCorrectionTraceSlot{*ordinal, std::move(*decisions), *ending,
                                    *stop};
}

llvm::Expected<SpatialCorrectionTrace> readTrace(Reader &reader) {
  auto dataflow = reader.reference();
  if (!dataflow)
    return dataflow.takeError();
  auto techMapping = reader.reference();
  if (!techMapping)
    return techMapping.takeError();
  auto fabric = reader.reference();
  if (!fabric)
    return fabric.takeError();
  auto constraints = reader.reference();
  if (!constraints)
    return constraints.takeError();
  auto bundle = reader.reference();
  if (!bundle)
    return bundle.takeError();
  auto config = reader.view();
  if (!config)
    return config.takeError();
  auto timing = reader.view();
  if (!timing)
    return timing.takeError();
  auto freeze = reader.descriptor();
  if (!freeze)
    return freeze.takeError();
  auto objective = reader.descriptor();
  if (!objective)
    return objective.takeError();
  auto correction = reader.descriptor();
  if (!correction)
    return correction.takeError();
  auto cap = reader.optional<std::uint64_t>(
      [&] { return reader.integer<std::uint64_t>(); });
  if (!cap)
    return cap.takeError();
  auto outcome = readOutcome(reader);
  if (!outcome)
    return outcome.takeError();
  auto candidates =
      reader.list<ArtifactRootReference>(4 + 4 + 4 + ArtifactIdentity::byteSize,
                                         [&] { return reader.reference(); });
  if (!candidates)
    return candidates.takeError();
  auto slots = reader.list<SpatialCorrectionTraceSlot>(
      8 + 8 + 1 + 1, [&] { return readSlot(reader); });
  if (!slots)
    return slots.takeError();
  return SpatialCorrectionTrace{{{std::move(*dataflow), std::move(*techMapping),
                                  std::move(*fabric), std::move(*constraints)},
                                 std::move(*config),
                                 std::move(*timing),
                                 std::move(*freeze),
                                 std::move(*objective),
                                 std::move(*correction),
                                 *cap},
                                std::move(*bundle),
                                *outcome,
                                std::move(*candidates),
                                std::move(*slots)};
}

llvm::Error validateTrace(const SpatialCorrectionTrace &trace) {
  const auto &[roots, config, timing, freeze, objective, correction, cap] =
      trace.invocation;
  if (!hasSchema(roots.dataflow, ::dataflow::canonicalDataflowSchema) ||
      !hasSchema(roots.techMapping, mapping::mappingArtifactSchema) ||
      !hasSchema(roots.fabric, fabric::fabricArtifactSchema) ||
      !hasSchema(roots.constraints, mapping::mappingConstraintSetSchema) ||
      !hasSchema(trace.policyBundle, evaluation::modelParameterBundleSchema))
    return invalid("wrong root reference schema");
  if (config.descriptor.identity.empty() ||
      timing.descriptor.identity.empty() || freeze.identity.empty() ||
      objective.identity.empty() || correction.identity.empty())
    return invalid("empty descriptor identity");
  if (cap && *cap == 0)
    return invalid("invalid publication cap");
  if (const auto *termination =
          std::get_if<PnrGenerationTermination>(&trace.outcome);
      termination &&
      *termination > PnrGenerationTermination::ProofNotEstablished)
    return invalid("invalid provider termination");
  if (const auto *proof =
          std::get_if<SpatialPnrInfeasibilityProofKind>(&trace.outcome);
      proof &&
      *proof > SpatialPnrInfeasibilityProofKind::GraphBoundaryEndpointHall)
    return invalid("invalid infeasibility proof kind");
  if (const auto *reason =
          std::get_if<IncompleteSpatialPnrGenerationReason>(&trace.outcome);
      reason &&
      *reason > IncompleteSpatialPnrGenerationReason::SemanticLimitReached)
    return invalid("invalid incompleteness reason");

  const ArtifactRootReference *previous = nullptr;
  for (const auto &candidate : trace.candidates) {
    if (!hasSchema(candidate, mapping::mappingArtifactSchema) ||
        (previous && !artifactRootReferenceLess(*previous, candidate)))
      return invalid("candidate references must form a canonical set");
    previous = &candidate;
  }

  std::optional<std::uint64_t> previousOrdinal;
  for (const auto &slot : trace.slots) {
    if ((previousOrdinal && slot.restartOrdinal <= *previousOrdinal) ||
        (slot.ending &&
         *slot.ending > SpatialCorrectionEnding::FirstFeasible) ||
        slot.stop > SpatialCorrectionSlotStop::SuffixFailed)
      return invalid("invalid slot order, ending or stop");
    previousOrdinal = slot.restartOrdinal;
  }
  return llvm::Error::success();
}

} // namespace

SpatialCorrectionTraceInvocation describeSpatialCorrectionTraceInvocation(
    const SpatialPnrGenerationInputs &inputs) {
  const auto &objective = mappingObjectiveRegistryDescriptor();
  return {
      {root(::dataflow::canonicalDataflowSchema, inputs.dataflow.identity()),
       root(mapping::mappingArtifactSchema, inputs.techMapping.identity()),
       root(fabric::fabricArtifactSchema, inputs.fabric.identity()),
       root(mapping::mappingConstraintSetSchema,
            inputs.constraints.identity())},
      describeView(inputs.config.schemaDescriptorBytes(),
                   inputs.config.digest()),
      describeView(inputs.physicalTiming.schemaDescriptorBytes(),
                   inputs.physicalTiming.digest()),
      describeVersion(spatialPnrFreezeDescriptor()),
      {objective.identity.str(),
       {objective.schemaMajor, objective.schemaMinor}},
      describeVersion(spatialCorrectionDescriptor, ' '),
      inputs.maximumCandidatePublications};
}

std::optional<SpatialCorrectionTraceOutcome>
describeSpatialCorrectionTraceOutcome(
    const SpatialPnrGenerationOutcome &outcome) {
  if (const auto *generated = std::get_if<GeneratedSpatialMappings>(&outcome))
    return generated->termination;
  if (const auto *proof = std::get_if<ProvenInfeasibleSpatialMapping>(&outcome))
    return proof->proofKind;
  if (const auto *incomplete =
          std::get_if<IncompleteSpatialPnrGeneration>(&outcome))
    return incomplete->reason;
  if (std::holds_alternative<InterruptedSpatialPnrGeneration>(outcome))
    return SpatialCorrectionTraceInterrupted{};
  if (std::holds_alternative<UnsupportedSpatialPnrGeneration>(outcome))
    return SpatialCorrectionTraceUnsupported{};
  return std::nullopt;
}

llvm::Expected<CanonicalSemanticBytes>
encodeSpatialCorrectionTrace(const SpatialCorrectionTrace &trace) {
  if (auto error = validateTrace(trace))
    return std::move(error);
  const auto &invocation = trace.invocation;
  Writer writer;
  for (const auto *reference : problemRoots(invocation.roots))
    writer.reference(*reference);
  writer.reference(trace.policyBundle);
  writer.view(invocation.config);
  writer.view(invocation.physicalTiming);
  writer.descriptor(invocation.freeze);
  writer.descriptor(invocation.objective);
  writer.descriptor(invocation.correction);
  writer.tag(invocation.publicationCap ? Presence::Present : Presence::Absent);
  if (invocation.publicationCap)
    writer.integer(*invocation.publicationCap);
  writeOutcome(writer, trace.outcome);
  writer.integer<std::uint64_t>(trace.candidates.size());
  for (const auto &candidate : trace.candidates)
    writer.reference(candidate);
  writer.integer<std::uint64_t>(trace.slots.size());
  for (const auto &slot : trace.slots) {
    writer.integer(slot.restartOrdinal);
    writer.integer<std::uint64_t>(slot.decisions.size());
    for (const auto &decision : slot.decisions)
      writeDecision(writer, decision);
    writer.tag(slot.ending ? Presence::Present : Presence::Absent);
    if (slot.ending)
      writer.tag(*slot.ending);
    writer.tag(slot.stop);
  }
  return writer.take();
}

llvm::Expected<SpatialCorrectionTrace>
decodeSpatialCorrectionTrace(const CanonicalSemanticBytes &bytes) {
  Reader reader(bytes.bytes());
  auto trace = readTrace(reader);
  if (!trace)
    return artifactContentError(trace.takeError());
  if (!reader.empty())
    return invalid("trailing bytes");
  auto encoded = encodeSpatialCorrectionTrace(*trace);
  if (!encoded)
    return encoded.takeError();
  if (encoded->bytes() != bytes.bytes())
    return invalid("noncanonical bytes");
  return trace;
}

std::size_t detail::maximumSpatialCorrectionTraceDecisionWireBytes() {
  return 1 + sizeof(std::uint64_t) + 1 +
         std::max(fabricReferenceSize<fabric::FabricFuOccurrenceRef>() +
                      fabricReferenceSize<fabric::InstructionContextRef>(),
                  fabricReferenceSize<fabric::FabricMemoryOccurrenceRef>());
}

llvm::Expected<ArtifactRootReference>
detail::publishSpatialCorrectionTrace(const SpatialCorrectionTrace &trace,
                                      const ArtifactStore &store) {
  auto bytes = encodeSpatialCorrectionTrace(trace);
  if (!bytes)
    return bytes.takeError();
  if (auto error = resolveProblemRoots(trace.invocation.roots, store))
    return std::move(error);
  auto identity = store.put(spatialCorrectionTraceSchema, *bytes);
  if (!identity)
    return identity.takeError();
  return root(spatialCorrectionTraceSchema, *identity);
}

llvm::Expected<SpatialCorrectionTrace>
importSpatialCorrectionTrace(const ArtifactRootReference &reference,
                             const ArtifactStore &store) {
  if (!hasSchema(reference, spatialCorrectionTraceSchema))
    return invalid("wrong trace schema");
  auto bytes = store.get(reference);
  if (!bytes)
    return bytes.takeError();
  auto trace = decodeSpatialCorrectionTrace(*bytes);
  if (!trace)
    return trace.takeError();
  if (auto error = resolveProblemRoots(trace->invocation.roots, store))
    return std::move(error);
  return trace;
}

llvm::Expected<SpatialCorrectionTrace>
detail::admitSpatialCorrectionReplay(const ArtifactRootReference &reference,
                                     const SpatialPnrGenerationInputs &inputs) {
  auto trace = importSpatialCorrectionTrace(reference, inputs.store);
  if (!trace)
    return trace.takeError();
  if (!(trace->invocation == describeSpatialCorrectionTraceInvocation(inputs)))
    return invalid("recorded invocation differs from the current inputs");

  const auto &search = inputs.config.policy().search;
  const auto restartCount = search.initializer.seedAttemptCount;
  const bool interrupted =
      std::holds_alternative<SpatialCorrectionTraceInterrupted>(trace->outcome);
  const bool firstVerified = search.completionGoal ==
                             ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
  for (const auto &slot : trace->slots) {
    if (slot.restartOrdinal >= restartCount)
      return invalid("restart ordinal exceeds configured work");
    if (slot.stop == SpatialCorrectionSlotStop::Interrupted && !interrupted &&
        !firstVerified)
      return invalid("interrupted slot in uninterrupted exhaustive replay");
    if (slot.stop == SpatialCorrectionSlotStop::SuffixFailed && !firstVerified)
      return invalid("suffix failure requires FirstVerifiedCandidate");
  }
  if (!interrupted && !firstVerified && !trace->slots.empty() &&
      trace->slots.size() != restartCount)
    return invalid("exhaustive replay requires every configured restart");
  return trace;
}

llvm::Expected<
    std::vector<std::optional<detail::SpatialRecordedCorrectionSlot>>>
detail::resolveSpatialCorrectionReplay(const SpatialCorrectionTrace &trace,
                                       const FrozenSpatialPnrProblem &problem,
                                       std::uint64_t inputStepLimit) {
  const auto &index = problem.realizations();
  const auto &model = problem.bindingRelations();
  const auto anchors = spatialCorrectionAnchors(problem);
  llvm::DenseMap<std::uint64_t, PnrIndex> computeAnchors, memoryAnchors;
  for (const auto &[ordinal, anchor] : llvm::enumerate(anchors)) {
    if (anchor.kind == SpatialRealizationKind::Compute)
      computeAnchors.try_emplace(
          index.computeRealizations()[anchor.realization].reference.entity,
          ordinal);
    else
      memoryAnchors.try_emplace(
          index.memoryRealizations()[anchor.realization].reference.entity,
          ordinal);
  }
  const auto resolve = [&](const SpatialCorrectionTraceDecision &decision)
      -> llvm::Expected<SpatialCorrectionAction> {
    if (const auto *compute =
            std::get_if<mapping::TechComputeRealizationRef>(&decision.anchor)) {
      const auto anchor = computeAnchors.find(compute->entity);
      if (anchor == computeAnchors.end())
        return invalid("recorded compute realization is not a frozen anchor");
      const auto &value =
          std::get<SpatialCorrectionTraceComputeValue>(decision.value);
      for (const auto &[ordinal, choice] : llvm::enumerate(
               model.computeChoices(anchors[anchor->second].realization)))
        if (index.computePlacements()[choice.placement].fu ==
                value.occurrence &&
            index.computeInstructionContexts()[choice.instructionContext] ==
                value.context)
          return SpatialCorrectionAction{anchor->second,
                                         static_cast<PnrIndex>(ordinal)};
    } else {
      const auto &memory =
          std::get<mapping::TechMemoryRealizationRef>(decision.anchor);
      const auto anchor = memoryAnchors.find(memory.entity);
      if (anchor == memoryAnchors.end())
        return invalid("recorded memory realization is not a frozen anchor");
      const auto &value =
          std::get<fabric::FabricMemoryOccurrenceRef>(decision.value);
      for (const auto &[ordinal, choice] : llvm::enumerate(
               model.memoryChoices(anchors[anchor->second].realization)))
        if (index.memoryPlacements()[choice.placement].memory == value)
          return SpatialCorrectionAction{anchor->second,
                                         static_cast<PnrIndex>(ordinal)};
    }
    return invalid("recorded value is outside the frozen anchor domain");
  };

  std::vector<std::optional<SpatialRecordedCorrectionSlot>> slots(
      problem.config().policy().search.initializer.seedAttemptCount);
  for (const auto &slot : trace.slots) {
    if (slot.decisions.size() > inputStepLimit)
      return invalid("recorded decisions exceed configured work");
    auto &ready = slots[slot.restartOrdinal];
    if (slot.stop == SpatialCorrectionSlotStop::Completed) {
      ready.emplace();
      ready->ending = slot.ending;
      ready->decisions.reserve(slot.decisions.size());
    }
    for (const auto &decision : slot.decisions) {
      auto action = resolve(decision);
      if (!action)
        return action.takeError();
      if (ready)
        ready->decisions.push_back(*action);
    }
  }
  return slots;
}

} // namespace loom::pnr
