"""Python projection of the Common-owned exact Artifact root reference.

The canonical JSON form is owned by ``lib/Common/ArtifactText.cpp``: an object
with exactly ``schema``, ``schema_version`` (canonical ``X.Y`` uint32 spelling)
and ``artifact`` (64 lowercase hexadecimal characters). The canonical order is
``artifactRootReferenceLess`` in ``lib/Common/ArtifactLocalReference.cpp``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parents[1]

_SCHEMA_VERSION_COMPONENT = re.compile(r"0|[1-9][0-9]*")
_UINT32_MAX = (1 << 32) - 1
_ARTIFACT_IDENTITY = re.compile(r"[0-9a-f]{64}")
_REFERENCE_FIELDS = frozenset({"schema", "schema_version", "artifact"})


def owned_schema(relative_path: str, name: str) -> tuple[str, str]:
    """Derive an artifact schema version from its C++ semantic owner.

    The named descriptor constant is the only version authority; this
    parser is a mechanical derivation and fails loudly when the owner
    moves or the descriptor shape changes, instead of drifting on a
    hand-copied constant.
    """
    source = (ROOT / relative_path).read_text(encoding="utf-8")
    anchor = source.find(f'"{name}"')
    if anchor < 0:
        raise RuntimeError(f"schema owner {relative_path} does not define {name}")
    version = re.search(r"\{\s*(\d+)\s*,\s*(\d+)\s*\}", source[anchor:])
    if version is None:
        raise RuntimeError(f"schema owner {relative_path} has no version for {name}")
    return (name, f"{version.group(1)}.{version.group(2)}")


def _schema_version_components(version: object) -> tuple[int, int] | None:
    if not isinstance(version, str):
        return None
    parts = version.split(".")
    if len(parts) != 2 or any(
        _SCHEMA_VERSION_COMPONENT.fullmatch(part) is None for part in parts
    ):
        return None
    major, minor = (int(part) for part in parts)
    if major > _UINT32_MAX or minor > _UINT32_MAX:
        return None
    return major, minor


def validate_artifact_root_reference(
    value: object,
    what: str,
    expected_schema: tuple[str, str] | None = None,
) -> Mapping[str, object]:
    """Return ``value`` when it is one exact canonical root reference."""
    if not isinstance(value, Mapping) or set(value) != _REFERENCE_FIELDS:
        raise ValueError(f"{what} is not an exact artifact reference")
    schema = value["schema"]
    if not isinstance(schema, str) or not schema or not schema.isascii():
        raise ValueError(f"{what} has an invalid schema identity")
    if _schema_version_components(value["schema_version"]) is None:
        raise ValueError(f"{what} has an invalid schema version")
    artifact = value["artifact"]
    if not isinstance(artifact, str) or _ARTIFACT_IDENTITY.fullmatch(artifact) is None:
        raise ValueError(f"{what} has a noncanonical artifact identity")
    if expected_schema is not None and (schema, value["schema_version"]) != (
        expected_schema
    ):
        raise ValueError(f"{what} has a foreign artifact schema")
    return value


def artifact_root_reference_order(
    reference: Mapping[str, object],
) -> tuple[str, int, int, str]:
    """Canonical order key of a validated reference.

    The ASCII schema identity compares bytewise, the version numerically, and
    the fixed-width lowercase identity text in the same order as its bytes.
    """
    major, minor = (int(part) for part in str(reference["schema_version"]).split("."))
    return (str(reference["schema"]), major, minor, str(reference["artifact"]))
