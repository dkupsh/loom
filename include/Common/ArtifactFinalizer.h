#ifndef LOOM_COMMON_ARTIFACTFINALIZER_H
#define LOOM_COMMON_ARTIFACTFINALIZER_H

#include "Common/Artifact.h"

namespace loom {

ArtifactIdentity
finalizeArtifactIdentity(const ArtifactSchemaDescriptor &schema,
                         const CanonicalSemanticBytes &canonicalBytes);

/// Derives the identity of canonicalBytes under schema and seals both.
FinalizedArtifact finalizeArtifact(const ArtifactSchemaDescriptor &schema,
                                   CanonicalSemanticBytes canonicalBytes);

} // namespace loom

#endif // LOOM_COMMON_ARTIFACTFINALIZER_H
