"""Persisted correction starts and the receipts that admit them for one build.

Verification replays every admitted root once and writes its start here. Every
other process restores the starts a receipt names and never replays a root.
"""

import fcntl
import hashlib
import os
import shutil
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
_PUBLICATIONS = "corpus-publications"
_CURRENT = "current-corpus"


class CorrectionStartReceiptError(ValueError):
    """No receipt admits a manifest's persisted starts for the loaded build."""


def start_name(root, data):
    """The SHA-256 of a root file's digest followed by its start's bytes."""
    return hashlib.sha256(bytes.fromhex(root) + data).hexdigest()


@cache
def build_sha256():
    """SHA-256 of the loaded native module file, the build a receipt admits."""
    return hashlib.sha256(Path(loomml._core.__file__).read_bytes()).hexdigest()


def _sync_directory(directory):
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _make_durable_directories(directory):
    """Create a directory and its missing parents, syncing each new entry."""
    missing = []
    while not directory.is_dir():
        missing.append(directory)
        directory = directory.parent
    for path in reversed(missing):
        path.mkdir(exist_ok=True)
        _sync_directory(path.parent)


def _write_atomically(path, data, *, exclusive=False, sync=True, sync_directory=True):
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            if sync:
                stream.flush()
                os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
        if sync and sync_directory:
            _sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def current_publication(directory):
    try:
        name = (directory / _CURRENT).read_text(encoding="ascii")
    except FileNotFoundError:
        return None
    if not name.startswith("generation-") or Path(name).name != name:
        raise ValueError("invalid correction corpus publication")
    return publication_path(directory, name)


def publication_path(directory, name):
    return directory / _PUBLICATIONS / name


def _contains_files(directory, files):
    try:
        return all((directory / name).read_bytes() == data for name, data in files.items())
    except FileNotFoundError:
        return False


def _sync_tree(directory):
    for entry in directory.iterdir():
        if entry.is_dir():
            _sync_tree(entry)
        else:
            with entry.open("rb") as stream:
                os.fsync(stream.fileno())
    _sync_directory(directory)


def _sync_directories(directories):
    for directory in directories:
        if directory.is_dir():
            _sync_directory(directory)


def publish_generation(directory, files, *, manifests=None, require_current=False,
                       durable_directories=()):
    """Publish a complete immutable generation under one atomic pointer."""
    _make_durable_directories(directory)
    with (directory / ".publication.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        current = current_publication(directory)
        compatible = (current is not None
                      and (manifests is None or _contains_files(current, manifests)))
        if require_current and not compatible:
            raise ValueError("verify the corpus published in this directory")
        if compatible and _contains_files(current, files):
            # An earlier attempt may have switched the pointer and then failed
            # to sync its directory.
            _sync_directories(durable_directories)
            _sync_directory(directory)
            return current

        publications = directory / _PUBLICATIONS
        publications.mkdir(exist_ok=True)
        staged = Path(tempfile.mkdtemp(dir=publications, prefix="generation-"))
        try:
            if compatible:
                shutil.copytree(current, staged, dirs_exist_ok=True, copy_function=os.link)
            for name, data in files.items():
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                _write_atomically(target, data, sync=False)
            _sync_tree(staged)
            _sync_directory(publications)
            _sync_directories(durable_directories)
            _write_atomically(directory / _CURRENT, staged.name.encode("ascii"))
        except BaseException as error:
            # A pointer-directory fsync may fail after the pointer was switched.
            # In that case live readers can already see the complete generation.
            try:
                if current_publication(directory) != staged:
                    shutil.rmtree(staged)
                    _sync_directory(publications)
            except OSError as cleanup:
                error.add_note(f"cannot discard staged corpus {staged}: {cleanup}")
            raise
        return staged


def receipt_bytes(manifest_digest, names):
    return codec.canonical_bytes({
        "schema": RECEIPT_SCHEMA, "manifest_digest": manifest_digest, "starts": names,
    })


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
    corpus_digest: str | None = None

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

    @property
    def receipt_set(self):
        return self.directory / "receipt-sets" / self.corpus_digest

    def _receipt_path(self, manifest_digest):
        directory = self.directory
        if self.receipt_snapshot is not None:
            directory = self.receipt_snapshot / directory.name
        elif self.corpus_digest is not None:
            directory = current_publication(self.receipt_set) or directory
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
        _make_durable_directories(files)
        name = start_name(root, data)
        _write_atomically(files / name, data, sync_directory=False)
        return name
