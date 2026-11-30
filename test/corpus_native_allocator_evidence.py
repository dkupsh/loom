"""Read the optional proof emitted by nativeAllocatorRuntimeEvidenceJson."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_OWNER = Path(__file__).resolve().parents[1] / "lib/Simulator/NativeAllocatorRuntime.cpp"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_REQUIRED_STATES = {
    "malloc_debug_loaded": False,
    "ld_preload_empty": True,
    "ld_audit_empty": True,
    "allocator_interposed": False,
}
_IDENTITIES = {
    "libc_path", "libc_sha256", "libstdcxx_path", "libstdcxx_sha256",
    "classifier_digest",
}
_PROJECTION = "projection_contract_digest"


@dataclass(frozen=True)
class NativeAllocatorRuntimeEvidence:
    libc_path: str
    libc_sha256: str
    libstdcxx_path: str
    libstdcxx_sha256: str
    classifier_digest: str
    projection_contract_digest: str | None


def _owned_pin(owner: str, name: str, spelling: str) -> str:
    pin, = re.findall(rf'constexpr llvm::StringLiteral {name}\(\s*"({spelling})"\);', owner)
    return pin


_owner_source = _OWNER.read_text(encoding="utf-8")
_LIBC_PATH = _owned_pin(_owner_source, "libcPath", r'/[^"]+')
_LIBC_SHA256 = _owned_pin(_owner_source, "libcSha256", _DIGEST.pattern)
_LIBSTDCXX_SHA256 = _owned_pin(_owner_source, "libstdcxxSha256", _DIGEST.pattern)


def _exact_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"non-JSON constant {value!r}")


def read_native_evidence_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"),
                      object_pairs_hook=_exact_object, parse_constant=_invalid_constant)


def parse_native_allocator_runtime(value: object) -> NativeAllocatorRuntimeEvidence:
    required = _IDENTITIES | _REQUIRED_STATES.keys()
    if not isinstance(value, dict) or set(value) not in (required, required | {_PROJECTION}):
        raise ValueError("invalid native allocator runtime fields")
    if any(value[key] is not expected for key, expected in _REQUIRED_STATES.items()):
        raise ValueError("invalid native allocator runtime state")
    if (value["libc_path"], value["libc_sha256"], value["libstdcxx_sha256"]) != (
        _LIBC_PATH, _LIBC_SHA256, _LIBSTDCXX_SHA256,
    ):
        raise ValueError("native allocator runtime libraries differ from their pins")

    # The native libstdc++ path is canonicalized at configure time. It can
    # differ between producers, so check its spelling without resolving it
    # against the machine that happens to read the receipt.
    libstdcxx = value["libstdcxx_path"]
    if (
        not isinstance(libstdcxx, str)
        or not libstdcxx.startswith("/")
        or any(part in ("", ".", "..") for part in libstdcxx[1:].split("/"))
        or any(ord(char) < 32 or 127 <= ord(char) <= 159 or 0xD800 <= ord(char) <= 0xDFFF
               for char in libstdcxx)
        or libstdcxx == _LIBC_PATH
    ):
        raise ValueError("noncanonical native allocator runtime libstdc++ path")

    classifier = value["classifier_digest"]
    if not isinstance(classifier, str) or _DIGEST.fullmatch(classifier) is None:
        raise ValueError("invalid native allocator runtime classifier digest")
    projection = value.get(_PROJECTION)
    if _PROJECTION in value and projection != classifier:
        raise ValueError("native allocator runtime projection differs from the classifier")
    return NativeAllocatorRuntimeEvidence(
        _LIBC_PATH, _LIBC_SHA256, libstdcxx, _LIBSTDCXX_SHA256, classifier, projection,
    )
