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


@cache
def build_sha256():
    """SHA-256 of the loaded native module file, the build a receipt admits."""
    return hashlib.sha256(Path(loomml._core.__file__).read_bytes()).hexdigest()


def _write_atomically(path, data):
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class StartLocation:
    """The starts of one corpus for one environment, replay, and native build.

    The directory is named by the SHA-256 of its replay identity, under the
    corpus directory unless an explicit start directory overrides it. Start
    files are named by their SHA-256 and each manifest's receipt by the
    manifest digest it admits.
    """

    corpus_directory: Path
    start_directory: Path | None
    environment_fingerprint: bytes
    replay: tuple[str, str]

    @property
    def identity(self):
        return {
            "schema": REPLAY_SCHEMA,
            "environment_fingerprint": self.environment_fingerprint.hex(),
            "replay": list(self.replay),
            "build_sha256": build_sha256(),
        }

    @property
    def directory(self):
        base = self.corpus_directory if self.start_directory is None else self.start_directory
        return Path(base) / hashlib.sha256(codec.canonical_bytes(self.identity)).hexdigest()

    def _refuse(self, reason):
        override = ("" if self.start_directory is None
                    else f" --start-directory {self.start_directory}")
        return CorrectionStartReceiptError(
            f"{reason}; run `{VERIFY_COMMAND} {self.corpus_directory} --workers N{override}`"
            " with this build before training on this corpus"
        )

    def read(self, manifest_digest, roots):
        """Return each listed root's start, checked against its SHA-256."""
        try:
            data = (self.directory / f"{manifest_digest}.json").read_bytes()
        except FileNotFoundError:
            raise self._refuse("no correction start receipt admits this manifest for the "
                               "loaded build") from None
        try:
            receipt = codec.decode_json(data)
        except ValueError:
            raise self._refuse("correction start receipt is malformed") from None
        starts = receipt.get("starts") if isinstance(receipt, dict) else None
        if (not isinstance(starts, dict)
                or receipt != {**self.identity, "schema": RECEIPT_SCHEMA,
                               "manifest_digest": manifest_digest, "starts": starts}):
            raise self._refuse("correction start receipt does not match this manifest and build")
        files, result = self.directory / _STARTS, {}
        for root in roots:
            if root not in starts:
                raise self._refuse(f"correction start receipt omits admitted root {root}")
            try:
                result[root] = codec.read_digest_file(files, starts[root])
            except (OSError, ValueError) as error:
                raise self._refuse(f"correction start of root {root} is unreadable: {error}") from None
        return result

    def write_starts(self, starts):
        """Write each start file atomically under its SHA-256; return their names."""
        files = self.directory / _STARTS
        files.mkdir(parents=True, exist_ok=True)
        names = {}
        for root, data in starts.items():
            names[root] = hashlib.sha256(data).hexdigest()
            _write_atomically(files / names[root], data)
        return names

    def write_receipt(self, manifest_digest, names):
        """Admit written starts for one manifest. Only a complete verification calls this."""
        receipt = {**self.identity, "schema": RECEIPT_SCHEMA,
                   "manifest_digest": manifest_digest, "starts": dict(sorted(names.items()))}
        _write_atomically(self.directory / f"{manifest_digest}.json", codec.canonical_bytes(receipt))
