"""Own the installed Python source used during this process."""

import hashlib
import json
import sys
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path


class ConstructionSourceError(ValueError):
    """The installed source differs from the Python construction implementation."""


_PACKAGE = Path(__file__).absolute().parent


def _read_sources():
    return {path.relative_to(_PACKAGE).as_posix(): path.read_bytes()
            for path in _PACKAGE.rglob("*.py")}


def _sourceless_modules():
    # A legacy .pyc beside its package imports without source, so its code
    # cannot be pinned. Bytecode under __pycache__ never imports without source.
    return sorted(path.relative_to(_PACKAGE).as_posix() for path in _PACKAGE.rglob("*.pyc")
                  if path.parent.name != "__pycache__")


_SOURCES = _read_sources()
_SOURCELESS = _sourceless_modules()
_DIGEST = hashlib.sha256(json.dumps({
    path: hashlib.sha256(source).hexdigest() for path, source in _SOURCES.items()
}, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class _SnapshotLoader(SourceFileLoader):
    def __init__(self, name, path, source):
        super().__init__(name, path)
        self._source = source

    def get_code(self, fullname):
        # Bypass timestamp-based bytecode caches. The digest covers the exact
        # bytes compiled here, even when a submodule is imported lazily.
        return self.source_to_code(self._source, self.path)


class _LoomSourceFinder:
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("loomml."):
            return None
        spec = PathFinder.find_spec(fullname, path)
        if spec is None or not isinstance(spec.loader, SourceFileLoader):
            return None
        origin = Path(spec.origin).absolute()
        if origin.is_relative_to(_PACKAGE):
            relative = origin.relative_to(_PACKAGE).as_posix()
        elif origin.resolve().is_relative_to(_PACKAGE.resolve()):
            relative = origin.resolve().relative_to(_PACKAGE.resolve()).as_posix()
        else:
            raise ConstructionSourceError(f"LoomML source is outside the pinned package: {origin}")
        try:
            source = _SOURCES[relative]
        except KeyError:
            raise ConstructionSourceError(f"LoomML source added after import: {relative}") from None
        spec.loader = _SnapshotLoader(fullname, spec.origin, source)
        return spec


sys.meta_path.insert(0, _LoomSourceFinder())


def construction_source_digest():
    """Return the pinned identity after checking that the installation still matches."""
    try:
        sourceless = _SOURCELESS or _sourceless_modules()
        unchanged = _read_sources() == _SOURCES
    except OSError as error:
        raise ConstructionSourceError(f"cannot verify installed LoomML sources: {error}") from error
    if sourceless:
        raise ConstructionSourceError(
            f"LoomML modules without source cannot be pinned: {', '.join(sourceless)}")
    if not unchanged:
        raise ConstructionSourceError("LoomML sources changed after import. Start a new process.")
    return _DIGEST
