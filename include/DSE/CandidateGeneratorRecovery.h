#ifndef LOOM_DSE_CANDIDATEGENERATORRECOVERY_H
#define LOOM_DSE_CANDIDATEGENERATORRECOVERY_H

#include "Common/BlobDigest.h"
#include "DSE/CandidateGenerator.h"
#include "DSE/ExecutionJournal.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

namespace loom {
class ArtifactStore;
class BlobStore;
} // namespace loom

namespace loom::dse {

inline constexpr llvm::StringLiteral
    candidateGeneratorFinalizedWorkRecordSchemaIdentity =
        "loom.dse.candidate_generator_finalized_work";
/// Version 1.2 carries each lineage edge's generator-declared rank. Records
/// of earlier versions predate those ranks and are refused at admission.
inline constexpr SchemaVersion
    candidateGeneratorFinalizedWorkRecordSchemaVersion{1, 2};

/// Publishes the immutable owner record for one already validated terminal
/// in-process Generate result. The returned digest is nonsemantic recovery
/// material and never identifies a candidate or formal selection. It reuses
/// the inputs the generator boundary adopted for the invocation.
llvm::Expected<BlobDigest> publishCandidateGeneratorFinalizedWorkRecord(
    const DseRunKey &runKey, const WorkUnitKey &workUnit,
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    const CandidateGeneratorAdoptedInputs &adopted,
    const CandidateGeneratorProviderResult &result,
    const ArtifactStore &artifactStore, const BlobStore &blobStore);

/// Strictly imports one owner record against the complete expected invocation
/// closure and revalidates all referenced output material. Contracted inputs
/// are adopted again through their Artifact-family importer.
llvm::Expected<CandidateGeneratorProviderResult>
importCandidateGeneratorFinalizedWorkRecord(
    SchemaVersion recordVersion, const BlobDigest &recordDigest,
    const DseRunKey &runKey,
    const WorkUnitKey &workUnit,
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    const ArtifactStore &artifactStore, const BlobStore &blobStore);

/// Lineage replay of one owner record. The record is decoded against the
/// complete expected invocation closure without adopting contracted inputs,
/// and replayCandidateGeneratorInvocation re-executes it, so replay needs no
/// policy runtime and no bundle payload. A record that carries no replayable
/// decisions is recovered by importCandidateGeneratorFinalizedWorkRecord.
llvm::Expected<CandidateGeneratorProviderResult>
replayCandidateGeneratorFinalizedWorkRecord(
    SchemaVersion recordVersion, const BlobDigest &recordDigest,
    const DseRunKey &runKey, const WorkUnitKey &workUnit,
    llvm::ArrayRef<CandidateGeneratorInputBinding> inputs,
    const ResolvedCandidateGeneratorBinding &binding,
    const ArtifactStore &artifactStore, const BlobStore &blobStore,
    const CandidateGeneratorInvocationView &invocation = {});

} // namespace loom::dse

#endif // LOOM_DSE_CANDIDATEGENERATORRECOVERY_H
