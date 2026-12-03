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

    The directory is named by the SHA-256 of its replay identity, which alone
    names the build, under the corpus directory unless an explicit start
    directory overrides it. Each start file is named by the root it starts,
    and each manifest's receipt, named by the manifest digest it admits, maps
    every admitted root to its start's SHA-256.
    """

    corpus_directory: Path
    start_directory: Path | None
    environment_fingerprint: bytes
    replay: tuple[str, str]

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

    def read(self, manifest_digest, roots):
        """Return the start of exactly the listed roots, checked against the receipt."""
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
            try:
                start = (files / root).read_bytes()
            except OSError as error:
                raise self._refuse(f"correction start of root {root} is unreadable: {error}") from None
            if hashlib.sha256(start).hexdigest() != starts[root]:
                raise self._refuse(f"correction start of root {root} differs from its receipt")
            result[root] = start
        return result

    def write_starts(self, starts):
        """Write each root's start atomically under the root; return their SHA-256s."""
        files = self.directory / _STARTS
        files.mkdir(parents=True, exist_ok=True)
        for root, data in starts.items():
            _write_atomically(files / root, data)
        return {root: hashlib.sha256(data).hexdigest() for root, data in starts.items()}

    def write_receipt(self, manifest_digest, digests):
        """Admit written starts for one manifest. Only a complete verification calls this."""
        receipt = {"schema": RECEIPT_SCHEMA, "manifest_digest": manifest_digest,
                   "starts": dict(sorted(digests.items()))}
        _write_atomically(self.directory / f"{manifest_digest}.json", codec.canonical_bytes(receipt))
