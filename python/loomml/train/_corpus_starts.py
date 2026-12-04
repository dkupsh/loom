"""Persisted correction starts and the receipts that admit them for one build.

Verification replays every admitted root once and writes its start here. Every
other process restores the starts a receipt names and never replays a root.
"""

import hashlib
import os
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import loomml._core

from . import _corpus_codec as codec

REPLAY_SCHEMA = "loom.ml.correction_start_replay 1.0"
RECEIPT_SCHEMA = "loom.ml.correction_start_receipt 1.0"
VERIFY_COMMAND = "python -m loomml.train.verify_starts"
_STARTS = "starts"


class CorrectionStartReceiptError(ValueError):
    """No receipt admits a manifest's persisted starts for the loaded build."""


def start_name(root, data):
    """The SHA-256 of a root file's digest followed by its start's bytes."""
    return hashlib.sha256(bytes.fromhex(root) + data).hexdigest()


@cache
def build_sha256():
    """SHA-256 of the loaded native module file, the build a receipt admits."""
    return hashlib.sha256(Path(loomml._core.__file__).read_bytes()).hexdigest()


def _write_atomically(path, data, *, exclusive=False):
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@dataclass(frozen=True)
class StartLocation:
    """The starts of one corpus for one environment, replay, and native build.

    The directory is named by the SHA-256 of its replay identity, which alone
    names the build, under the corpus directory unless an explicit start
    directory overrides it. Corpora with different counterpart configs can
    share it and admit the same root digest with different starts, so each
    start file is named by `start_name` over its root and its bytes. Each
    manifest's receipt, named by the manifest digest it admits, maps every
    admitted root to its start file's name.
    """

    corpus_directory: Path
    start_directory: Path | None
    environment_fingerprint: bytes
    replay: tuple[str, str]
    receipt_snapshot: Path | None = None

    @property
    def directory(self):
        identity = {
            "schema": REPLAY_SCHEMA,
            "environment_fingerprint": self.environment_fingerprint.hex(),
            "replay": list(self.replay),
            "build_sha256": build_sha256(),
        }
        base = self.corpus_directory if self.start_directory is None else self.start_directory
        return Path(base) / hashlib.sha256(codec.canonical_bytes(identity)).hexdigest()

    def _refuse(self, reason):
        override = ("" if self.start_directory is None
                    else f" --start-directory {self.start_directory}")
        return CorrectionStartReceiptError(
            f"{reason}; run `{VERIFY_COMMAND} {self.corpus_directory} --workers N{override}`"
            " with this build before training on this corpus"
        )

    def _receipt_path(self, manifest_digest, snapshot=None):
        snapshot = self.receipt_snapshot if snapshot is None else snapshot
        directory = self.directory if snapshot is None else snapshot / self.directory.name
        return directory / f"{manifest_digest}.json"

    def read(self, manifest_digest, roots):
        """Return the start of exactly the listed roots, checked against the receipt."""
        try:
            data = self._receipt_path(manifest_digest).read_bytes()
        except FileNotFoundError:
            raise self._refuse("no correction start receipt admits this manifest for the "
                               "loaded build") from None
        try:
            receipt = codec.decode_json(data)
        except ValueError:
            raise self._refuse("correction start receipt is malformed") from None
        starts = receipt.get("starts") if isinstance(receipt, dict) else None
        if (not isinstance(starts, dict)
                or receipt != {"schema": RECEIPT_SCHEMA, "manifest_digest": manifest_digest,
                               "starts": starts}):
            raise self._refuse("correction start receipt does not match this manifest")
        if starts.keys() != set(roots):
            omitted, foreign = sorted(set(roots) - starts.keys()), sorted(starts.keys() - set(roots))
            reason = (f"omits admitted root {omitted[0]}" if omitted
                      else f"names root {foreign[0]} that this manifest does not admit")
            raise self._refuse(f"correction start receipt {reason}")
        files, result = self.directory / _STARTS, {}
        for root in roots:
            name = starts[root]
            try:
                codec.hex_digest(name)
            except (TypeError, ValueError):
                raise self._refuse(
                    f"correction start receipt names a malformed start of root {root}") from None
            try:
                start = (files / name).read_bytes()
            except OSError as error:
                raise self._refuse(f"correction start of root {root} is unreadable: {error}") from None
            if start_name(root, start) != name:
                raise self._refuse(f"correction start of root {root} differs from its receipt")
            result[root] = start
        return result

    def write_start(self, root, data):
        """Write one verified start atomically under its name and return the name.

        A start without a receipt admits nothing, so verification writes each
        start as soon as it verifies.
        """
        files = self.directory / _STARTS
        files.mkdir(parents=True, exist_ok=True)
        name = start_name(root, data)
        _write_atomically(files / name, data)
        return name

    def write_receipt(self, manifest_digest, names, *, snapshot=None):
        """Admit written starts for one manifest. Only a complete verification calls this."""
        receipt = {"schema": RECEIPT_SCHEMA, "manifest_digest": manifest_digest,
                   "starts": dict(sorted(names.items()))}
        path = self._receipt_path(manifest_digest, snapshot)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomically(path, codec.canonical_bytes(receipt))
