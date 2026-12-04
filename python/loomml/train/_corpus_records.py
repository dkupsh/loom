"""Publish and reuse completed correction construction jobs."""

import hashlib
import os

from . import _corpus_codec as codec
from ._corpus_starts import _write_atomically, start_name


_SCHEMA = "loom.ml.correction_construction_record 1.0"
_RESULT_FIELDS = {"admitted", "rejected", "starts"}


class ConstructionRecordError(ValueError):
    """A problem's construction record or a file it names failed verification."""

    def __init__(self, record, reason):
        self.record = record
        super().__init__(f"correction construction record {record}: {reason}")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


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

    def get_or_construct(self, fields, construct):
        key = {"schema": _SCHEMA, **fields}
        path = self.directory / f"{_sha256(codec.canonical_bytes(key))}.json"
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        except OSError as error:
            raise ConstructionRecordError(path, error) from error
        else:
            return self._reuse(path, key)

        admitted, rejected, starts = construct()
        result = {"admitted": admitted, "rejected": rejected, "starts": starts}
        data = codec.canonical_bytes({
            **key, **result, "result_sha256": _sha256(codec.canonical_bytes(result)),
        })
        try:
            for digest, name in starts.items():
                _link(self.roots / digest, self.directory / "roots" / digest)
                _link(self.starts / name, self.directory / "starts" / name)
            try:
                _write_atomically(path, data, exclusive=True)
            except FileExistsError:
                self._reuse(path, key, expected=data)
        except ConstructionRecordError:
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
