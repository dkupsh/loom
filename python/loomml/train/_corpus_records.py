"""Publish and reuse completed correction construction jobs."""

import hashlib
import marshal
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import CodeType

from loomml._source_snapshot import ConstructionSourceError, construction_source_digest

from . import _corpus_codec as codec
from ._corpus_starts import _sync_directory, _write_atomically, start_name


_SCHEMA = "loom.ml.correction_construction_record 1.4"
_RESULT_FIELDS = {"admitted", "rejected", "starts"}

# Process-launch inputs read by index lowering, diagnostics, and Spatial PnR
# construction. Product, simulator, and RLlib subprocess controls are outside
# the root construction path.
_CONSTRUCTION_ENVIRONMENT = (
    "GLIBC_TUNABLES",
    "LD_LIBRARY_PATH",
    "LOOM_INDEX_WIDTH",
    "LOOM_PNR_VERIFY_ACTION_DOMAIN",
    "LOOM_PNR_VERIFY_TAG_CONTINUITY",
    "LOOM_VERBOSE_LEVEL",
    "PYTHONHASHSEED",
)
_INTERPOSERS = ("LD_PRELOAD", "LD_AUDIT")


class ConstructionRecordError(ValueError):
    """A problem's construction record or a file it names failed verification."""

    def __init__(self, record, reason):
        self.record = record
        super().__init__(f"correction construction record {record}: {reason}")


class ConstructionEnvironmentError(ValueError):
    """A construction environment input could not be identified."""


@dataclass(frozen=True)
class ConstructionResult:
    admitted: list
    rejected: list
    starts: dict
    recordable: bool


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _portable_code(code):
    return code.replace(
        co_filename="",
        co_consts=tuple(_portable_code(value) if isinstance(value, CodeType) else value
                        for value in code.co_consts),
    )


def construction_implementation(construct):
    """Bind the pinned package and the executing job's entry point."""
    return _sha256(codec.canonical_bytes({
        "python": sys.version,
        "source_snapshot": construction_source_digest(),
        "entry_point": _sha256(marshal.dumps(_portable_code(construct.__code__), 2)),
    }))


def construction_environment():
    environment = {name: os.environ.get(name) for name in _CONSTRUCTION_ENVIRONMENT}
    for name in _INTERPOSERS:
        paths = os.environ.get(name, "").replace(":", " ").split()
        if any(not Path(path).is_absolute() for path in paths):
            raise ConstructionEnvironmentError(f"{name} requires absolute library paths")
        try:
            environment[name] = [_sha256(Path(path).read_bytes()) for path in paths]
        except OSError as error:
            raise ConstructionEnvironmentError(f"cannot identify {name} library: {error}") from error
    return environment


def _link(source, target):
    try:
        os.link(source, target)
    except FileExistsError:
        if not source.samefile(target) and source.read_bytes() != target.read_bytes():
            raise ValueError(f"existing file differs from {source}: {target}") from None


class ConstructionRecords:
    def __init__(self, directory, roots, starts):
        self.directory = directory
        self.roots = roots
        self.starts = starts
        for path in (directory / "roots", directory / "starts", starts):
            path.mkdir(parents=True, exist_ok=True)
        _sync_directory(directory.parent)

    def get_or_construct(self, fields, construct, *, verify_inputs=None):
        key = {"schema": _SCHEMA, **fields}
        path = self.directory / f"{_sha256(codec.canonical_bytes(key))}.json"
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        except OSError as error:
            raise ConstructionRecordError(path, error) from error
        else:
            if verify_inputs is not None:
                verify_inputs()
            construction_source_digest()
            return self._reuse(path, key)

        outcome = construct()
        admitted, rejected, starts = outcome.admitted, outcome.rejected, outcome.starts
        if not outcome.recordable:
            return admitted, rejected, starts
        result = {"admitted": admitted, "rejected": rejected, "starts": starts}
        data = codec.canonical_bytes({
            **key, **result, "result_sha256": _sha256(codec.canonical_bytes(result)),
        })
        try:
            for digest, name in starts.items():
                _link(self.roots / digest, self.directory / "roots" / digest)
                _link(self.starts / name, self.directory / "starts" / name)
            if starts:
                _sync_directory(self.directory / "roots")
                _sync_directory(self.directory / "starts")
            construction_source_digest()
            try:
                _write_atomically(path, data, exclusive=True)
            except FileExistsError:
                self._reuse(path, key, expected=data)
        except (ConstructionRecordError, ConstructionSourceError):
            raise
        except (OSError, ValueError) as error:
            raise ConstructionRecordError(path, error) from error
        return admitted, rejected, starts

    def _reuse(self, path, key, *, expected=None):
        try:
            data = path.read_bytes()
            if expected is not None and data != expected:
                raise ValueError("concurrent construction produced a different result")
            record = codec.decode_json(data)
            if (not isinstance(record, dict)
                    or record.keys() != key.keys() | _RESULT_FIELDS | {"result_sha256"}
                    or codec.canonical_bytes({name: record[name] for name in key})
                    != codec.canonical_bytes(key)):
                raise ValueError("key fields differ")
            result = {name: record[name] for name in _RESULT_FIELDS}
            if _sha256(codec.canonical_bytes(result)) != record["result_sha256"]:
                raise ValueError("result digest differs")
            admitted, rejected, starts = result["admitted"], result["rejected"], result["starts"]
            problem = key["problem"]["problem"]
            for rows in (admitted, rejected):
                if not isinstance(rows, list):
                    raise ValueError("expected an ordered list of results")
                for order, row in rows:
                    if (not isinstance(order, list) or len(order) != 2
                            or any(type(value) is not int for value in order)
                            or row.get("candidate_root", row)["problem"] != problem):
                        raise ValueError("invalid construction result row")
            digests = {row["root_file_sha256"] for _, row in admitted}
            if not isinstance(starts, dict) or starts.keys() != digests or len(digests) != len(admitted):
                raise ValueError("starts must name exactly the admitted roots")
            roots = self.directory / "roots"
            start_pool = self.directory / "starts"
            for digest, name in starts.items():
                codec.read_digest_file(roots, digest)
                codec.hex_digest(name)
                if start_name(digest, (start_pool / name).read_bytes()) != name:
                    raise ValueError(f"start of root {digest} differs from {name}")
            for digest, name in starts.items():
                _link(roots / digest, self.roots / digest)
                _link(start_pool / name, self.starts / name)
            return ([(tuple(order), row) for order, row in admitted],
                    [(tuple(order), row) for order, row in rejected], starts)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as error:
            raise ConstructionRecordError(path, error) from error
