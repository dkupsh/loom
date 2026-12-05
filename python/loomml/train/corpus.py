"""Populate the split problems that correction root construction consumes.

A lineage supplies a requested synthetic composition tree. Its pairings
specify Fabric names, fractions of resident PE capacity in parts per thousand,
and seed offsets. Every split is generated in one invocation of the ordinary
synthetic owner, whose executable verifies the pinned host profile in its own
process.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import resource
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from pathlib import Path

import numpy as np

from loomml._source_snapshot import ConstructionSourceError as ConstructionSourceError
from loomml._source_snapshot import construction_source_digest
from loomml._core import corpus as native
from loomml._core import correction as core
from loomml._core.correction import ArtifactRootReference, ArtifactStore, ConfigBytes
from loomml._core.correction import EnvironmentView, ProblemRef
from loomml.env.correction import contract_observation
from loomml.real_inventory import RealFailure, StaleRealInventory

from . import _corpus_codec as codec
from ._corpus_codec import canonical_json as _json
from ._corpus_codec import config as _config
from ._corpus_codec import problem as _problem
from ._corpus_codec import reference as _reference
from ._corpus_records import ConstructionEnvironmentError as ConstructionEnvironmentError
from ._corpus_records import ConstructionRecordError as ConstructionRecordError
from ._corpus_records import ConstructionResult
from ._corpus_records import ConstructionRecords as _ConstructionRecords
from ._corpus_records import construction_environment, construction_implementation
from ._corpus_starts import (
    StartLocation, _write_atomically, build_sha256, current_publication,
    publication_path, publish_generation, receipt_bytes,
)


class Split(str, Enum):
    TRAIN = "Train"
    VALIDATION = "Validation"
    TEST = "Test"


class CellKind(str, Enum):
    ARCHETYPE = "archetype"
    COMBINATOR = "combinator"


class WorkloadKind(str, Enum):
    REAL = "real"
    SYNTHETIC = "synthetic"


class Collision(str, Enum):
    REAL_SIGNATURE = "RealSignature"
    CROSS_SPLIT_SIGNATURE = "CrossSplitSignature"
    DUPLICATE_TOPOLOGY = "DuplicateTopology"


class _SignatureKind(Enum):
    SEMANTIC = 1
    TOPOLOGY = 2


@dataclass(frozen=True)
class Fabric:
    name: str
    split: Split
    dimension: int
    interconnect: int
    temporal_sites: int
    expensive_site_permille: int
    real_workload_fraction: tuple[int, int] = (1, 1)

    def __post_init__(self):
        _check_real_workload_fraction(self.real_workload_fraction)


def _check_real_workload_fraction(fraction):
    if (not isinstance(fraction, tuple) or len(fraction) != 2
            or any(type(part) is not int for part in fraction)
            or not 0 < fraction[0] <= fraction[1]):
        raise ValueError("real_workload_fraction must be a rational in (0, 1]")


class FabricSelectionError(ValueError):
    """A Fabric selection cannot be derived from its population."""


@dataclass(frozen=True)
class FabricSelection:
    dimensions: frozenset[int]

    def __post_init__(self):
        if (not isinstance(self.dimensions, frozenset) or not self.dimensions
                or any(type(value) is not int or value < 1 for value in self.dimensions)):
            raise ValueError("select a nonempty frozenset of positive Fabric dimensions")


@dataclass(frozen=True)
class Pairing:
    fabric: str
    capacity_permille: int
    seed_offset: int


@dataclass(frozen=True)
class Lineage:
    split: Split
    tree: dict[str, object]
    pairings: tuple[Pairing, ...]


@dataclass(frozen=True, order=True)
class Cell:
    kind: CellKind
    name: str
    size_bin: int


@dataclass(frozen=True)
class CellTarget:
    split: Split
    cell: Cell
    target: int


@dataclass(frozen=True)
class ListedAssignment:
    problem: ProblemRef
    bindings: tuple[core.AssignmentBinding, ...]


@dataclass(frozen=True)
class CorpusConfig:
    seed: int
    fabrics: tuple[Fabric, ...]
    lineages: tuple[Lineage, ...]
    tech_mapping: native.TechMappingConfig
    correction: ConfigBytes
    counterpart: ConfigBytes | str
    # The smallest compiled size the synthetic generator reaches; no pairing
    # targets a smaller workload.
    minimum_target_size: int = field(kw_only=True)
    cell_target: int = 100
    cell_targets: tuple[CellTarget, ...] = ()
    construction_work_limits: Mapping[core.WorkUnit, int] = field(default_factory=dict)
    assignments: tuple[ListedAssignment, ...] = ()


@dataclass(frozen=True)
class SyntheticTools:
    generator: Path
    clang: Path
    loom_cc: Path


@dataclass(frozen=True, order=True)
class WorkloadRef:
    identity: str
    kind: WorkloadKind
    application: str | None = None


@dataclass(frozen=True)
class Problem:
    ref: ProblemRef
    workloads: tuple[WorkloadRef, ...]


@dataclass(frozen=True)
class SplitPopulation:
    split: Split
    problems: tuple[Problem, ...]
    canonical_bytes: bytes

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes).hexdigest()


_POPULATION_SCHEMA = "loom.ml.correction_problem_population 1.2"
_CORPUS_SCHEMA = "loom.ml.correction_corpus 1.2"
_LEGACY_POPULATION_SCHEMA = "loom.ml.correction_problem_population 1.1"
_LEGACY_CORPUS_SCHEMA = "loom.ml.correction_corpus 1.1"
_ROOT_FILES = "roots"
# Transitions of the fixed-action rollout that verification compares per root.
_ROLLOUT_STEPS = 8
# Failing roots a verification failure note names.
_LISTED_FAILURES = 8
_SYNTHETIC_MANIFESTS = "synthetic-manifests"


def _manifest_path(directory, split):
    return directory / f"{split.value.lower()}.manifest.json"


def _population_path(directory, split):
    return directory / f"{split.value.lower()}.population.json"


def _manifest_replay(payload):
    return (payload.get("correction_replay_descriptor", ""),
            payload.get("annealing_replay_descriptor", ""))


def read_correction_root(directory: Path, digest: bytes) -> core.RootRecord:
    """Read a root by its checked corpus file identity."""
    return codec.decode_root(codec.read_digest_file(
        Path(directory) / _ROOT_FILES, digest.hex(),
    ))


@dataclass(frozen=True)
class CorrectionCorpusManifest:
    split: Split
    canonical_bytes: bytes
    publication: str | None = field(default=None, compare=False, repr=False)
    corpus_digest: str | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        payload = codec.decode_json(self.canonical_bytes)
        if (payload["schema"] not in (_CORPUS_SCHEMA, _LEGACY_CORPUS_SCHEMA)
                or not isinstance(self.split, Split)
                or payload["split"] != self.split.value):
            raise ValueError("corpus manifest schema or split mismatch")
        core.Corpus.validate_replay(_manifest_replay(payload))

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes).hexdigest()

    def _read_admitted(self, directory, payload):
        """Read every admitted root file and check it against its digest."""
        for digest in payload["synthetic_manifests"]:
            codec.read_digest_file(directory / _SYNTHETIC_MANIFESTS, digest)
        files, rows = [], {}
        problems = {_json(row["problem"]) for row in payload["problems"]}
        for row in payload["admitted"]:
            digest = row["root_file_sha256"]
            if _json(row["problem"]) not in problems:
                raise ValueError("admitted root must name a problem of this split")
            if digest in rows:
                raise ValueError("corpus repeats an admitted root")
            rows[digest] = row
            files.append((codec.hex_digest(digest),
                          codec.read_digest_file(directory / _ROOT_FILES, digest)))
        return rows, files

    def _inputs(self, directory, start_directory):
        """Read this manifest's admitted rows and the native inputs that admit them."""
        payload = json.loads(self.canonical_bytes)
        config = codec.decode_config(payload["config"])
        view = core.EnvironmentView.project(config)
        if payload["environment_descriptor_version"] != view.identity.environment_descriptor:
            raise ValueError("corpus environment descriptor mismatch")
        rows, files = self._read_admitted(directory, payload)
        override = None if start_directory is None else Path(start_directory).resolve()
        receipt_snapshot = None
        if self.publication is not None and (override is None or override == directory.resolve()):
            receipt_snapshot = publication_path(directory, self.publication)
        location = StartLocation(
            directory, override, view.identity.fingerprint, _manifest_replay(payload),
            receipt_snapshot, self.corpus_digest,
        )
        return _AdmissionInputs(
            self, view, config, codec.decode_config(payload["counterpart_config"]),
            rows, dict(files), ArtifactStore(str(directory / "artifact-store")), location,
        )

    def check_starts(self, directory: Path, start_directory: Path | None = None) -> None:
        """Check every admitted root file and its persisted start without restoring it."""
        inputs = self._inputs(Path(directory), start_directory)
        for data in inputs.files.values():
            _decode_admitted(inputs.rows, data)
        inputs.location.read(self.digest, inputs.rows)

    def adopt(self, directory: Path, start_directory: Path | None = None,
              roots: Iterable[str] | None = None) -> core.Corpus:
        """Restore the starts admitted by this split's manifest without replay.

        `roots` names admitted root digests to restore; by default, every one.
        """
        inputs = self._inputs(Path(directory), start_directory)
        starts = inputs.location.read(self.digest, inputs.rows)
        restored = (inputs.files.keys() if roots is None
                    else [codec.hex_digest(root) for root in roots])
        corpus = inputs.admit(core.Corpus.adopt, [
            (raw, inputs.files[raw], starts[raw.hex()]) for raw in restored
        ])
        for raw in restored:
            _check_start_facts(inputs.rows[raw.hex()], corpus.root(raw).facts)
        return corpus


@dataclass(frozen=True)
class _AdmissionInputs:
    manifest: CorrectionCorpusManifest
    view: EnvironmentView
    config: ConfigBytes
    counterpart: ConfigBytes
    rows: dict
    files: dict
    store: ArtifactStore
    location: StartLocation

    def admit(self, native_admission, files):
        payload = json.loads(self.manifest.canonical_bytes)
        return native_admission(
            self.view, self.view.identity, self.config, self.counterpart,
            core.Split[self.manifest.split.name], files,
            lambda data: _decode_admitted(self.rows, data)[1], self.store,
            _manifest_replay(payload),
        )

    def verify(self, raw):
        """Verify one admitted root's start against its replay and manifest row."""
        start, facts = _verify_start(self.admit, self.view, self.manifest.split,
                                     raw, self.files[raw])
        _check_start_facts(self.rows[raw.hex()], facts)
        return start


def _verify_start(admit, view, split, raw, data):
    """Replay one root, restore its encoded start, and compare the two.

    `admit(native_admission, files)` admits root files under the corpus
    inputs. Returns the start and its restored facts.
    """
    files = [(raw, data)]
    replayed = admit(core.Corpus.replay, files)
    start = replayed.root(raw).start
    restored = admit(core.Corpus.adopt, [(raw, data, start)])
    if restored.root(raw).start != start:
        raise _start_mismatch(raw, "its restored start encodes differently")
    facts = restored.root(raw).facts
    if _facts_record(facts) != _facts_record(replayed.root(raw).facts):
        raise _start_mismatch(raw, "its restored start facts differ")
    _compare_rollouts(view, split, replayed, restored, raw)
    return start, facts


def _start_mismatch(raw, reason):
    return ValueError(f"persisted start of root {raw.hex()} differs from its replay: {reason}")


def _facts_record(facts):
    return (list(facts.assignment), facts.anchors, facts.nets, facts.unplaced,
            dict(facts.violations), facts.resident_occurrences,
            facts.occupied_resident_occurrences, list(facts.consumed_work))


def _check_start_facts(row, facts):
    if facts.resident_occurrences == 0:
        raise ValueError("correction root occupancy fraction requires resident occurrences")
    if any(_json(row.get(key)) != _json(value)
           for key, value in _manifest_start_facts(facts).items()):
        raise ValueError("correction root facts disagree with its manifest row")


def _observed(observation):
    return {name: values.copy() for name, values in observation.items()}


def _transition_record(result):
    observation, reward, terminated, truncated, info = result
    terminal = info.terminal
    return (
        _observed(observation), reward, terminated, truncated, info.outcome,
        info.resolution, info.energy_difference_sign, info.ending, info.handoff,
        None if terminal is None else (terminal.objective, terminal.violations,
                                       terminal.quality_target),
    )


def _same_records(left, right):
    if type(left) is dict:
        return (type(right) is dict and left.keys() == right.keys()
                and all(left[name].dtype == right[name].dtype
                        and np.array_equal(left[name], right[name]) for name in left))
    if type(left) is tuple:
        return (type(right) is tuple and len(left) == len(right)
                and all(_same_records(a, b) for a, b in zip(left, right)))
    return left == right


def _rollout_action(observation, step):
    """A fixed supported action that depends only on the observation and step."""
    anchors = int(np.count_nonzero(observation["node_movable"] == 1))
    for offset in range(anchors):
        anchor = (step + offset) % anchors
        supported = np.flatnonzero(
            core.candidate_set(contract_observation(observation), anchor)["supported"]
        )
        if supported.size:
            return anchor, int(supported[(7 * step) % supported.size])
    return None


def _compare_rollouts(view, split, replayed, restored, raw):
    """Reset both starts and take the same fixed actions, comparing every transition."""
    environments = [core.Environment(view, corpus, core.Split[split.name],
                                     core.EpisodeId(0, 0, 0, 0), view.identity)
                    for corpus in (replayed, restored)]
    observations = [_observed(environment.reset(raw)[0]) for environment in environments]
    if not _same_records(*observations):
        raise _start_mismatch(raw, "its reset observations differ")
    for step in range(_ROLLOUT_STEPS):
        action = _rollout_action(observations[0], step)
        if action is None:
            return
        records = [_transition_record(environment.step(*action)) for environment in environments]
        if not _same_records(*records):
            raise _start_mismatch(raw, f"fixed-action step {step} differs")
        observations = [record[0] for record in records]
        if records[0][2]:
            return


def _decode_admitted(rows, data):
    record = codec.decode_root(data)
    row = rows[hashlib.sha256(data).hexdigest()]
    if (row["problem"] != codec.problem(record.problem)
            or row["source"] != codec.SOURCE_NAMES[record.recipe.kind]
            or row["feasibility"] != codec.feasibility(record.feasibility)):
        raise ValueError("root file disagrees with its manifest row")
    return row, record


def _manifest_start_facts(facts):
    return {
        "anchor_count": facts.anchors,
        "net_count": facts.nets,
        "start_occupied_resident_occurrence_count": facts.occupied_resident_occurrences,
        "resident_occurrence_count": facts.resident_occurrences,
        "start_unplaced_count": facts.unplaced,
        "start_violation_counts": facts.violations,
    }


@dataclass(frozen=True)
class CorrectionCorpus:
    manifests: tuple[CorrectionCorpusManifest, ...]

    def __post_init__(self):
        if tuple(manifest.split for manifest in self.manifests) != tuple(Split):
            raise ValueError("a corpus requires Train, Validation, and Test manifests in order")
        payloads = [json.loads(manifest.canonical_bytes) for manifest in self.manifests]
        _check_shared_config(payloads)
        if payloads[0]["environment_descriptor_version"] != core.ENVIRONMENT_DESCRIPTOR:
            raise ValueError("corpus environment descriptor mismatch")

    @property
    def digest(self) -> str:
        return hashlib.sha256(b"".join(bytes.fromhex(manifest.digest)
                                       for manifest in self.manifests)).hexdigest()

    @classmethod
    def open(cls, directory: Path) -> CorrectionCorpus:
        directory = Path(directory)
        snapshot = current_publication(directory)
        # Legacy corpora published the manifests directly.
        return cls._open_publication(snapshot or directory, snapshot.name if snapshot else None)

    @classmethod
    def _open_publication(cls, directory, publication):
        manifests = [(split, _manifest_path(directory, split).read_bytes()) for split in Split]
        digest = hashlib.sha256(b"".join(hashlib.sha256(data).digest()
                                        for _, data in manifests)).hexdigest()
        return cls(tuple(CorrectionCorpusManifest(
            split, data, publication, digest,
        ) for split, data in manifests))

    def manifest(self, split: Split) -> CorrectionCorpusManifest:
        if not isinstance(split, Split):
            raise ValueError("select a typed correction corpus split")
        return self.manifests[tuple(Split).index(split)]

    def verify_starts(self, directory: Path, *, workers: int | None = None,
                      start_directory: Path | None = None) -> Path:
        """Replay every admitted root once and persist its start for the loaded build.

        Each start is restored, compared with its replay through a fixed-action
        rollout, and written as soon as it verifies. A manifest's receipt is
        written only after every root of the corpus verifies. Construction
        verifies a new corpus itself; this serves an existing corpus or a new
        build.
        """
        directory = Path(directory).resolve(strict=True)
        published = CorrectionCorpus.open(directory)
        if published != self:
            raise ValueError("verify the corpus published in this directory")
        inputs = [manifest._inputs(directory, start_directory) for manifest in published.manifests]
        workers = core.construction_worker_count(
            inputs[0].view, inputs[0].counterpart, _worker_count(workers),
            _available_worker_memory())
        jobs = [(split, raw) for split in inputs for raw in split.files]
        location = inputs[0].location

        def verify(split, raw):
            return location.write_start(raw.hex(), split.verify(raw))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(verify, split, raw) for split, raw in jobs]
        failures = [(raw, future.exception()) for (_, raw), future in zip(jobs, futures)
                    if future.exception() is not None]
        if failures:
            # The first failure keeps its typed distinction; the note counts
            # every failing root and names the first few.
            first = failures[0][1]
            listed = "; ".join(f"{raw.hex()}: {error}"
                               for raw, error in failures[:_LISTED_FAILURES])
            first.add_note(
                f"{len(failures)} of {len(jobs)} roots fail start verification: {listed}")
            raise first
        names = {raw.hex(): future.result() for (_, raw), future in zip(jobs, futures)}
        if location.receipt_snapshot is None:
            publish_generation(location.receipt_set, self._receipt_files(names),
                               durable_directories=(location.receipt_set.parent,
                                                    *self._durable_starts(location)))
        else:
            self._publish(directory, location, names, verifying=True)
        return location.directory

    def _receipt_files(self, names):
        files = {}
        for manifest in self.manifests:
            admitted = json.loads(manifest.canonical_bytes)["admitted"]
            files[Path(f"{manifest.digest}.json")] = receipt_bytes(manifest.digest, {
                row["root_file_sha256"]: names[row["root_file_sha256"]] for row in admitted},
            )
        return files

    @staticmethod
    def _durable_starts(location):
        replay = location.directory
        return replay / "starts", replay, replay.parent

    def _publish(self, directory, location, names, *, verifying=False):
        manifests = {_manifest_path(Path(), manifest.split): manifest.canonical_bytes
                     for manifest in self.manifests}
        receipts = {Path(location.directory.name) / name: data
                    for name, data in self._receipt_files(names).items()}
        durable = (directory / _ROOT_FILES, directory / _SYNTHETIC_MANIFESTS,
                   *self._durable_starts(location))
        return publish_generation(directory, {**manifests, **receipts}, manifests=manifests,
                                  require_current=verifying, durable_directories=durable)


class RootAdmissionReason(Enum):
    WORK_LIMIT = "ConstructionWorkLimit"
    DUPLICATE = "DuplicateStart"


@dataclass(frozen=True)
class _Request:
    split: Split
    fabric: str
    cells: frozenset[Cell]


_Failure = RealFailure | native.Failure | native.SyntheticRejection


@dataclass(frozen=True)
class _Workload:
    ref: WorkloadRef
    split: Split
    fabrics: tuple[str, ...]
    dataflow: ArtifactRootReference | None = None
    signatures: str = ""
    source: Path | None = None
    cells: frozenset[Cell] = frozenset()
    failure: _Failure | None = None


def _cells(tree, size_bin):
    if "archetype" in tree:
        yield Cell(CellKind.ARCHETYPE, tree["archetype"], size_bin)
    else:
        yield Cell(CellKind.COMBINATOR, tree["combinator"], size_bin)
        for child in tree["children"]:
            yield from _cells(child, size_bin)


def _check_minimum_target_size(value):
    if type(value) is not int or value < 1:
        raise ValueError("the minimum target size must be a positive integer")


def _target_size(capacity, capacity_permille, minimum_target_size):
    # Round a nonzero fraction up to a whole resident compute slot.
    return max((capacity * capacity_permille + 999) // 1000, minimum_target_size)


def _plan(config):
    if not 0 <= config.seed < 2**64 or config.cell_target < 0:
        raise ValueError("the corpus seed must be uint64 and the cell target nonnegative")
    _check_minimum_target_size(config.minimum_target_size)
    fabrics = {}
    variants = {}
    for fabric in config.fabrics:
        if not isinstance(fabric.split, Split) or not fabric.name or fabric.name in fabrics:
            raise ValueError("each Fabric needs a unique name and typed split")
        if variants.setdefault(fabric.interconnect, fabric.split) is not fabric.split:
            raise ValueError("an interconnect variant cannot span splits")
        fabrics[fabric.name] = native.fabric_spec(
            fabric.dimension, fabric.interconnect, fabric.temporal_sites,
            fabric.expensive_site_permille,
        )
    if [sum(owner is split for owner in variants.values()) for split in Split] != [2, 1, 1]:
        raise ValueError("interconnect variants must be distributed 2/1/1 across splits")
    fabric_splits = {fabric.name: fabric.split for fabric in config.fabrics}
    requests = {}
    lineage_splits = {}
    for lineage in config.lineages:
        if not isinstance(lineage.split, Split) or not lineage.pairings:
            raise ValueError("each lineage needs a typed split and at least one pairing")
        for pair in lineage.pairings:
            if fabric_splits.get(pair.fabric) is not lineage.split:
                raise ValueError("a pairing must name a Fabric of the lineage split")
            if not 1 <= pair.capacity_permille <= 1000 or not 0 <= pair.seed_offset < 2**64:
                raise ValueError("invalid capacity fraction or seed offset")
            target = _target_size(fabrics[pair.fabric].capacity, pair.capacity_permille,
                                  config.minimum_target_size)
            identity, lineage_id = native.canonical_request(_json({
                "tree": lineage.tree,
                "target_size": target,
                "seed": (config.seed + pair.seed_offset) % 2**64,
            }))
            if lineage_splits.setdefault(lineage_id, lineage.split) is not lineage.split:
                raise ValueError("a synthetic lineage cannot span splits")
            if identity in requests:
                raise ValueError("a synthetic identity must have exactly one pairing")
            tree = json.loads(identity)["tree"]
            requests[identity] = _Request(
                lineage.split, pair.fabric,
                frozenset(_cells(tree, (target - 1).bit_length())),
            )
    if set(lineage_splits.values()) != set(Split):
        raise ValueError("each split needs a synthetic pool")
    targets = {split: {} for split in Split}
    for request in requests.values():
        for cell in request.cells:
            targets[request.split][cell] = config.cell_target
    explicit = set()
    for target in config.cell_targets:
        key = target.split, target.cell
        if (
            not isinstance(target.split, Split) or not isinstance(target.cell.kind, CellKind)
            or target.cell.size_bin < 0 or not target.cell.name or target.target < 0
            or key in explicit
        ):
            raise ValueError("invalid or duplicate cell target")
        explicit.add(key)
        targets[target.split][target.cell] = target.target
    return fabrics, requests, lineage_splits, targets


def _read_real(path, fabrics):
    document = json.loads(path.read_bytes())
    revision = document.get("generator_revision")
    if revision != native.generator_revision:
        raise StaleRealInventory(revision, native.generator_revision)
    rows = document["workloads"]
    ranked = sorted(rows, key=lambda row: (
        hashlib.sha256(row["identity"].encode("utf-8")).digest(), row["identity"],
    ))
    ranks = {row["identity"]: rank for rank, row in enumerate(ranked)}
    limits = [(fabric.name, math.ceil(len(rows) * Fraction(*fabric.real_workload_fraction)))
              for fabric in fabrics]
    identities = set()
    for row in sorted(rows, key=lambda row: row["identity"]):
        identity = row["identity"]
        if not identity or identity in identities:
            raise ValueError(f"invalid or duplicate real workload identity {identity!r}")
        identities.add(identity)
        paired = tuple(name for name, limit in limits if ranks[identity] < limit)
        ref = WorkloadRef(identity, WorkloadKind.REAL, row.get("application"))
        report = row.get("failure", row.get("signature_failure"))
        if report is not None:
            failure = RealFailure(report["category"])
            yield _Workload(ref, Split.TEST, paired, failure=failure)
        elif "signatures" not in row:
            yield _Workload(ref, Split.TEST, paired,
                            failure=RealFailure.MISSING_SIGNATURES)
        else:
            signatures = _json(row["signatures"])
            try:
                selection = row["dataflow"]
                reference = native.decode_reference(selection["root"])
                source = path.parent / selection["store"]
            except (KeyError, TypeError, ValueError):
                yield _Workload(ref, Split.TEST, paired, signatures=signatures,
                                failure=RealFailure.INVALID_SELECTION)
            else:
                yield _Workload(ref, Split.TEST, paired, reference, signatures, source)


def _generate(split, requests, tools, directory, source, workers):
    identities = {identity for identity, request in requests.items() if request.split is split}
    request_file = directory / f"{split.value.lower()}-requests.json"
    request_file.write_text(_json([json.loads(identity) for identity in sorted(identities)]),
                            encoding="utf-8")
    output = directory / split.value.lower()
    subprocess.run(
        [tools.generator.resolve(), "generate", request_file, output, tools.clang.resolve(),
         tools.loom_cc.resolve(), str(workers), source],
        check=True, stdout=subprocess.PIPE, text=True,
    )
    manifest = (output / "manifest.json").read_bytes()
    rows = native.read_synthetic_manifest(manifest.decode("utf-8"))
    if len(rows) != len(identities) or {row.identity for row in rows} != identities:
        raise ValueError("synthetic manifest does not describe the requested pool")
    workloads = []
    duplicates = []
    pairings = []
    for row in rows:
        request = requests[row.identity]
        ref = WorkloadRef(row.name, WorkloadKind.SYNTHETIC)
        pairings.append({"workload": row.name, "fabric": request.fabric})
        if row.rejection is native.SyntheticRejection.DuplicateTopology:
            duplicates.append(ref)
        elif row.rejection is not None:
            workloads.append(_Workload(ref, split, (request.fabric,), failure=row.rejection))
        else:
            workloads.append(_Workload(ref, split, (request.fabric,), row.dataflow,
                                       row.signatures, source, request.cells))
    return workloads, duplicates, pairings, hashlib.sha256(manifest).hexdigest()


def _collisions(workloads: Sequence[_Workload]):
    """Exclude synthetic program and graph signatures shared with real or other splits."""
    whole = defaultdict(set)
    graph = defaultdict(set)
    real_whole = set()
    real_graph = set()
    decoded = {}
    for workload in workloads:
        signatures = json.loads(workload.signatures)
        program_keys = (
            (_SignatureKind.SEMANTIC, signatures["dataflow_signature"]),
            (_SignatureKind.TOPOLOGY, signatures["opcode_free_topology_signature"]),
        )
        graph_keys = tuple((row["graph"], row["signature"])
                           for row in signatures["graph_topology_signatures"])
        decoded[workload.ref] = program_keys, graph_keys
        if workload.ref.kind is WorkloadKind.REAL:
            real_whole.update(program_keys)
            real_graph.update(signature for _, signature in graph_keys)
        else:
            for key in program_keys:
                whole[key].add(workload.split)
            for _, signature in graph_keys:
                graph[signature].add(workload.split)

    kept = {}
    excluded = {split: [] for split in Split}
    for workload in workloads:
        program_keys, graph_keys = decoded[workload.ref]
        if workload.ref.kind is WorkloadKind.REAL:
            kept[workload.ref] = tuple(graph_id for graph_id, _ in graph_keys)
            continue
        if any(key in real_whole for key in program_keys):
            excluded[workload.split].append((workload.ref, None, Collision.REAL_SIGNATURE))
            continue
        if any(len(whole[key]) > 1 for key in program_keys):
            excluded[workload.split].append(
                (workload.ref, None, Collision.CROSS_SPLIT_SIGNATURE),
            )
            continue
        retained = []
        for graph_id, signature in graph_keys:
            if signature in real_graph:
                reason = Collision.REAL_SIGNATURE
            elif len(graph[signature]) > 1:
                reason = Collision.CROSS_SPLIT_SIGNATURE
            else:
                retained.append(graph_id)
                continue
            excluded[workload.split].append((workload.ref, graph_id, reason))
        if retained:
            kept[workload.ref] = tuple(retained)
    return kept, excluded


def _workload(ref):
    result = {"identity": ref.identity, "kind": ref.kind.value}
    if ref.application is not None:
        result["application"] = ref.application
    return result


def _failure(workload, fabric_name, fabric, failure, graph=None, candidate=None):
    if isinstance(failure, RealFailure):
        owner, reason = failure.owner.value, failure.value
    elif isinstance(failure, native.SyntheticRejection):
        owner, reason = "SyntheticGeneration", failure.name
    else:
        owner, reason = failure.owner.name, failure.reason.name
    return {
        "workload": _workload(workload.ref),
        "fabric": {"name": fabric_name,
                   "reference": _reference(fabric.reference) if isinstance(fabric, native.Fabric)
                   else None},
        "graph": graph,
        "candidate": _reference(candidate) if candidate is not None else None,
        "owner": owner,
        "reason": reason,
    }


def _worker_count(workers):
    if workers is None:
        workers = len(os.sched_getaffinity(0))
    if not 1 <= workers < 2**32:
        raise ValueError("workers must be a positive uint32")
    return workers


def _available_worker_memory():
    page_bytes = os.sysconf("SC_PAGE_SIZE")
    available = max(0, os.sysconf("SC_AVPHYS_PAGES")) * page_bytes
    address_limit, _ = resource.getrlimit(resource.RLIMIT_AS)
    if address_limit != resource.RLIM_INFINITY:
        try:
            mapped_pages = int(Path("/proc/self/statm").read_text().split()[0])
        except FileNotFoundError:
            mapped_pages = 0
        available = min(available, max(0, address_limit - mapped_pages * page_bytes))
    return available


def populate(
    config: CorpusConfig,
    real_inventory: Path,
    tools: SyntheticTools,
    output: Path,
    *,
    workers: int | None = None,
) -> dict[Split, SplitPopulation]:
    """Publish exact problem inputs and deterministic population manifests.

    The output directory must be new. Completed split manifests are suitable
    inputs to root construction. The returned problem entries also retain
    the native references for in-process construction.
    """
    workers = _worker_count(workers)
    fabric_specs, requests, lineage_splits, targets = _plan(config)
    environment = EnvironmentView.project(config.correction)
    counterpart = (environment.counterpart_from_preset(config.counterpart)
                   if isinstance(config.counterpart, str) else config.counterpart)
    environment.validate_counterpart(counterpart)
    test_fabrics = sorted((f for f in config.fabrics if f.split is Split.TEST),
                          key=lambda fabric: fabric.name)
    workloads = list(_read_real(Path(real_inventory), test_fabrics))
    directory = Path(output).resolve()
    directory.mkdir()
    generated_store = directory / "synthetic-store"
    generated_store.mkdir()
    store_path = directory / "artifact-store"
    store_path.mkdir()
    store = ArtifactStore(str(store_path))

    synthetic_digests = {}
    duplicates = {}
    pairings = {}
    for split in Split:
        generated, duplicates[split], pairings[split], synthetic_digests[split] = _generate(
            split, requests, tools, directory, generated_store, workers,
        )
        workloads.extend(generated)

    # Signed selections remain collision evidence if their Artifact becomes
    # unavailable to the mapper. Unsigned inventory rows have no signatures.
    retained, excluded = _collisions([w for w in workloads if w.signatures])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fabrics = dict(zip(fabric_specs, pool.map(
            lambda spec: native.build_fabric(spec, store, str(store_path)),
            fabric_specs.values(),
        ), strict=True))

        def import_workload(workload):
            if workload.failure is not None:
                return workload.failure
            return native.import_workload(
                workload.dataflow, workload.signatures, str(workload.source), store,
            )

        failures = {split: [] for split in Split}
        selected = []
        inputs = [w for w in workloads if w.fabrics and (w.failure is not None or w.ref in retained)]
        for workload, failure in zip(inputs, pool.map(import_workload, inputs), strict=True):
            if failure is None:
                selected.append(workload)
            else:
                for name in workload.fabrics:
                    failures[workload.split].append(_failure(workload, name, fabrics[name], failure))
        admitted = {split: dict.fromkeys(targets[split], 0) for split in Split}
        pairs = []
        for workload in selected:
            graphs = retained[workload.ref]
            for cell in workload.cells:
                admitted[workload.split][cell] += 1
            for name in workload.fabrics:
                if isinstance(fabrics[name], native.Failure):
                    failures[workload.split].append(
                        _failure(workload, name, fabrics[name], fabrics[name]),
                    )
                else:
                    pairs.append((workload, name, graphs))

        def map_pair(pair):
            workload, name, graphs = pair
            return native.populate(workload.dataflow, fabrics[name], config.tech_mapping,
                                   graphs, store)

        problems = {split: {} for split in Split}
        for (workload, name, _), result in zip(pairs, pool.map(map_pair, pairs), strict=True):
            if isinstance(result, native.Failure):
                failures[workload.split].append(
                    _failure(workload, name, fabrics[name], result),
                )
                continue
            for graph in result:
                for failure in graph.failures:
                    failures[workload.split].append(_failure(
                        workload, name, fabrics[name], failure.error, graph.graph, failure.candidate,
                    ))
                for problem in graph.problems:
                    key = _json(_problem(problem))
                    reference, provenance = problems[workload.split].setdefault(key, (problem, set()))
                    provenance.add(workload.ref)

    populations = {}
    for split in Split:
        exclusions = excluded[split] + [
            (ref, None, Collision.DUPLICATE_TOPOLOGY) for ref in duplicates[split]
        ]
        split_problems = tuple(
            Problem(reference, tuple(sorted(provenance)))
            for _, (reference, provenance) in sorted(problems[split].items())
        )
        payload = {
            "schema": _POPULATION_SCHEMA,
            "split": split.value,
            "config": _config(config.correction),
            "counterpart_config": _config(counterpart),
            "tech_mapping_config": _config(config.tech_mapping),
            "environment_descriptor_version": environment.identity.environment_descriptor,
            "synthetic_manifests": [synthetic_digests[split]],
            "synthetic_pairings": pairings[split],
            "fabrics": [
                {"name": fabric.name, "dimension": fabric.dimension,
                 "interconnect": fabric.interconnect, "temporal_sites": fabric.temporal_sites,
                 "expensive_site_permille": fabric.expensive_site_permille,
                 "real_workload_fraction": fabric.real_workload_fraction,
                 "capacity": fabric_specs[fabric.name].capacity,
                 "reference": _reference(fabrics[fabric.name].reference)
                 if isinstance(fabrics[fabric.name], native.Fabric) else None}
                for fabric in sorted(config.fabrics, key=lambda fabric: fabric.name)
                if fabric.split is split
            ],
            "lineages": sorted(
                (json.loads(lineage) for lineage, owner in lineage_splits.items() if owner is split),
                key=_json,
            ),
            "cell_coverage": [
                {"cell": {"kind": cell.kind.value, "name": cell.name, "size_bin": cell.size_bin},
                 "target": target, "admitted": admitted[split][cell]}
                for cell, target in sorted(targets[split].items())
            ],
            "excluded_workloads": sorted(
                ({"workload": _workload(ref), "graph": graph, "reason": reason.value}
                 for ref, graph, reason in exclusions), key=_json,
            ),
            "failed_pairs": sorted(failures[split], key=_json),
            "problems": [
                {"problem": _problem(problem.ref),
                 "workloads": [_workload(ref) for ref in problem.workloads]}
                for problem in split_problems
            ],
            "generator_revision": native.generator_revision,
            "corpus_seed": config.seed,
            "minimum_target_size": config.minimum_target_size,
        }
        canonical_bytes = _json(payload).encode("utf-8")
        populations[split] = SplitPopulation(split, split_problems, canonical_bytes)
        path = _population_path(directory, split)
        pending = path.with_suffix(".json.next")
        pending.write_bytes(canonical_bytes)
        pending.replace(path)
    return populations


def _check_shared_config(payloads):
    for row in payloads:
        _check_minimum_target_size(row["minimum_target_size"])
    first = payloads[0]
    for key in ("schema", "config", "counterpart_config", "environment_descriptor_version",
                "generator_revision", "corpus_seed", "minimum_target_size"):
        if any(row[key] != first[key] for row in payloads[1:]):
            raise ValueError(f"corpus split manifests disagree on {key}")


def _population_selection(payloads):
    dimensions = None
    selected = ["selection" in payload for payload in payloads]
    if not any(selected):
        return dimensions
    if not all(selected):
        raise ValueError("population split manifests disagree on Fabric selection")
    for payload in payloads:
        field = payload["selection"]
        if (not isinstance(field, dict)
                or field.keys() != {"fabric_dimensions", "population_sha256"}
                or not isinstance(field["population_sha256"], str)
                or not isinstance(field["fabric_dimensions"], list)
                or any(type(value) is not int for value in field["fabric_dimensions"])):
            raise ValueError("invalid population Fabric selection")
        current = FabricSelection(frozenset(field["fabric_dimensions"])).dimensions
        if sorted(current) != field["fabric_dimensions"]:
            raise ValueError("population Fabric selection dimensions must be sorted and unique")
        codec.hex_digest(field["population_sha256"])
        if dimensions is not None and current != dimensions:
            raise ValueError("population split manifests disagree on Fabric selection")
        dimensions = current
    _check_fabric_dimensions(payloads, dimensions)
    for payload in payloads:
        if any(_selected_problems(payload, dimensions, include_selected=False)):
            raise ValueError("population has a problem outside its Fabric selection")
    return dimensions


def _read_populations(directory):
    populations = []
    for split in Split:
        data = _population_path(directory, split).read_bytes()
        payload = codec.decode_json(data)
        if (payload["schema"] not in (_POPULATION_SCHEMA, _LEGACY_POPULATION_SCHEMA)
                or payload["split"] != split.value):
            raise ValueError("population manifest schema or split mismatch")
        for fabric in payload["fabrics"]:
            if "real_workload_fraction" in fabric or payload["schema"] == _POPULATION_SCHEMA:
                fraction = fabric.get("real_workload_fraction")
                _check_real_workload_fraction(tuple(fraction) if isinstance(fraction, list)
                                              else fraction)
        populations.append((data, payload))
    payloads = [payload for _, payload in populations]
    _check_shared_config(payloads)
    return populations, _population_selection(payloads)


def _check_fabric_dimensions(payloads, dimensions):
    available = {fabric["dimension"] for payload in payloads for fabric in payload["fabrics"]}
    if not dimensions <= available:
        raise ValueError("Fabric selection names a dimension outside the population")


def _selected_problems(payload, dimensions, *, include_selected=True):
    fabric_dimensions = {_json(fabric["reference"]): fabric["dimension"]
                         for fabric in payload["fabrics"] if fabric["reference"] is not None}
    for row in payload["problems"]:
        dimension = fabric_dimensions.get(_json(row["problem"]["fabric"]))
        if dimension is None:
            raise ValueError("population problem names a Fabric outside its split")
        if (dimension in dimensions) == include_selected:
            yield row


def select_population(directory: Path, selection: FabricSelection, output: Path) -> None:
    """Derive a Fabric subset and hard-link the parent inputs into a new directory."""
    if not isinstance(selection, FabricSelection):
        raise TypeError("select a typed FabricSelection")
    directory = Path(directory).resolve()
    populations, parent_selection = _read_populations(directory)
    if parent_selection is not None:
        raise FabricSelectionError("select from a full parent population")
    payloads = [payload for _, payload in populations]
    _check_fabric_dimensions(payloads, selection.dimensions)

    for data, payload in populations:
        payload["problems"] = list(_selected_problems(payload, selection.dimensions))
        payload["selection"] = {
            "fabric_dimensions": sorted(selection.dimensions),
            "population_sha256": hashlib.sha256(data).hexdigest(),
        }
    inputs = ("artifact-store", "synthetic-store", *(split.value.lower() for split in Split))
    output = Path(output)
    resolved = output.resolve()
    if any(resolved.is_relative_to(directory / name) for name in inputs):
        raise ValueError("selected population output must be outside the parent input trees")
    output.mkdir()
    for name in inputs:
        shutil.copytree(directory / name, output / name, copy_function=os.link)
    for split, payload in zip(Split, payloads, strict=True):
        _write_atomically(_population_path(output, split), codec.canonical_bytes(payload))


def _witness_assignments(seed, witness):
    bindings = witness.bindings
    anchors = witness.anchor_bindings
    size = len(anchors)
    for count in (2, 4, 8, (size + 7) // 8, (size + 3) // 4):
        if count >= size:
            continue
        key = hashlib.sha256(
            b"loom.ml.correction_corpus.witness_removals.1.0" + seed.to_bytes(8, "big")
            + witness.reference.artifact + count.to_bytes(8, "big")
        ).digest()
        # Rank each anchor by its stream word and draw without replacement.
        drawn = sorted(anchors, key=lambda anchor: hashlib.sha256(
            key + anchor.to_bytes(8, "big"),
        ).digest())[:count]
        removed = set(drawn)
        yield core.RootRecipe.assignment(
            [binding for position, binding in enumerate(bindings) if position not in removed], 0,
        )


def _native_reason(reason, owner=None):
    return {"kind": type(reason).__name__, "code": reason.name,
            **({"owner": owner.name} if owner is not None else {})}


def _admission_reason(reason, **details):
    return {"kind": type(reason).__name__, "code": reason.value, **details}


def _recordable_outcome(outcome):
    return isinstance(outcome, (
        core.InfeasibilityProof, core.UnsupportedProblem, core.IncompleteProblem,
        core.InvalidProblem, core.PreparedRoot, core.RootRejection,
    ))


def _construct_problem(problem_row, split, view, config, counterpart, seed, listed, limits,
                       store, roots, replay, location):
    """Construct, admit, and verify one problem's roots.

    Returns the admitted and rejected rows and the name of each admitted
    root's start. Each admitted root verifies by replaying from this job's
    cache, so no root is constructed twice, and its start is written at
    once. The cache releases each root once it is verified or rejected.
    """
    problem = codec.decode_problem(problem_row)
    construction = core.RootConstruction()
    reason = construction.check_problem(view, problem, store)
    if reason is not None:
        rejected = [((-1, 0), {"problem": problem_row, "reason": _native_reason(reason)})]
        return ConstructionResult([], rejected, {}, _recordable_outcome(reason))

    admitted, rejected, names = [], [], {}
    recordable = True
    try:
        result = construction.counterpart_result(view, problem, store, counterpart)
        witnesses = result.witnesses
        if result.termination_cause is not None:
            kind = core.RecipeKind.ASSIGNMENT
            rejected.append(((kind.value, -1), {
                "problem": problem_row,
                "source": codec.SOURCE_NAMES[kind],
                "reason": _native_reason(result.termination_cause),
            }))
    except core.OwnerInternalError as error:
        recordable = _recordable_outcome(error)
        kind = core.RecipeKind.ASSIGNMENT
        rejected.append(((kind.value, -1), {
            "problem": problem_row,
            "source": codec.SOURCE_NAMES[kind],
            "reason": _native_reason(error.reason, getattr(error, "owner", None)),
        }))
        witnesses = ()
    label = (core.FeasibilityLabel.WITNESS_KNOWN if witnesses
             else core.FeasibilityLabel.UNKNOWN)
    witness_recipes = (recipe for witness in witnesses
                       for recipe in _witness_assignments(seed, witness))
    seen = {}

    def admit_files(native_admission, files):
        return native_admission(view, view.identity, config, counterpart, core.Split[split.name],
                                files, codec.decode_root, store, replay, construction)

    def admit(recipe):
        try:
            consider(recipe)
        finally:
            construction.release_roots()

    def consider(recipe):
        nonlocal recordable
        annealing = recipe.kind is core.RecipeKind.ANNEALING_FAILURE
        try:
            root = construction.prepare_root(view, problem, recipe, store,
                                             counterpart if annealing else None)
        except core.OwnerInternalError as error:
            root = error
        if (annealing and isinstance(root, core.RootRejection)
                and root.reason is core.Failure.ANNEALING_FEASIBLE):
            return
        order = (recipe.kind.value, recipe.restart_ordinal)
        reason = _candidate_rejection(root, limits)
        if reason is None:
            facts = root.facts
            start = (recipe.restart_ordinal, tuple((entry.entity, entry.occurrence, entry.context)
                                                  for entry in facts.assignment))
            if start in seen:
                reason = _admission_reason(RootAdmissionReason.DUPLICATE,
                                           admitted_root=seen[start])
        if reason is not None:
            recordable &= _recordable_outcome(root)
            rejected.append((order, {"candidate_root": {"problem": problem_row,
                                                        "recipe": codec.recipe(recipe)},
                                     "reason": reason}))
            return
        data = codec.encode_root(root.record(label))
        digest = hashlib.sha256(data).hexdigest()
        _write_atomically(roots / digest, data, sync_directory=False)
        verified, _ = _verify_start(admit_files, view, split, bytes.fromhex(digest), data)
        names[digest] = location.write_start(digest, verified)
        seen[start] = digest
        admitted.append((order, {
            "root_file_sha256": digest,
            "problem": problem_row,
            "source": codec.SOURCE_NAMES[recipe.kind],
            "feasibility": codec.feasibility(label),
            **_manifest_start_facts(facts),
        }))
    for make in (core.RootRecipe.empty, core.RootRecipe.restart_start,
                 core.RootRecipe.annealing_failure):
        for ordinal in range(view.restart_count):
            admit(make(ordinal))
    for recipe in itertools.chain(witness_recipes, listed):
        admit(recipe)
    return ConstructionResult(admitted, rejected, names, recordable)


def _candidate_rejection(root, limits):
    if isinstance(root, core.RootRejection):
        return _native_reason(root.reason)
    if isinstance(root, core.OwnerInternalError):
        return _native_reason(root.reason, root.owner)
    consumed = root.facts.consumed_work
    exceeded = [{"unit": unit.name, "limit": limit, "consumed": consumed[unit.value]}
                for unit, limit in limits if consumed[unit.value] > limit]
    if exceeded:
        return _admission_reason(RootAdmissionReason.WORK_LIMIT, exceeded=exceeded)
    return None


def construct_roots(
    directory: Path, *, assignments: Sequence[ListedAssignment] = (),
    construction_work_limits: Mapping[core.WorkUnit, int] | None = None,
    workers: int | None = None,
    records: Path | None = None,
) -> CorrectionCorpus:
    """Construct, admit, and verify roots.

    Each completed problem is recorded under `records`, which defaults to
    `directory / "construction-records"`. Manifests and receipts publish
    after every job completes.
    """
    directory = Path(directory).resolve()
    workers = _worker_count(workers)
    limits = tuple((construction_work_limits or {}).items())
    if any(not isinstance(unit, core.WorkUnit) or type(limit) is not int or not 0 <= limit < 2**64
           for unit, limit in limits):
        raise ValueError("construction limits are uint64 ceilings on named Spatial work units")
    limits = sorted(limits, key=lambda item: item[0].value)

    inputs, selection = _read_populations(directory)
    populations = [payload for _, payload in inputs]
    settings = populations[0]
    config = codec.decode_config(settings["config"])
    view = core.EnvironmentView.project(config)
    if settings["environment_descriptor_version"] != view.identity.environment_descriptor:
        raise ValueError("population environment descriptor mismatch")
    counterpart = codec.decode_config(settings["counterpart_config"])
    workers = core.construction_worker_count(
        view, counterpart, workers, _available_worker_memory())
    seed = settings["corpus_seed"]
    assignments_by_problem = defaultdict(list)
    for assignment in assignments:
        key = _json(_problem(assignment.problem))
        assignments_by_problem[key].append(core.RootRecipe.assignment(assignment.bindings, 0))
    problems = [(split, row) for split, population in zip(Split, populations, strict=True)
                for row in population["problems"]]
    problem_keys = {_json(row["problem"]) for _, row in problems}
    if len(problem_keys) != len(problems):
        raise ValueError("corpus problems must be unique across the split populations")
    if assignments_by_problem.keys() - problem_keys:
        raise ValueError("an assignment must name a generated corpus problem")

    roots = directory / _ROOT_FILES
    roots.mkdir(exist_ok=True)
    synthetic_manifests = directory / _SYNTHETIC_MANIFESTS
    synthetic_manifests.mkdir(exist_ok=True)
    store_directory = str(directory / "artifact-store")
    store = ArtifactStore(store_directory)

    manifests, names = [], {}
    replay = core.Corpus.current_replay()
    correction_replay, annealing_replay = replay
    location = StartLocation(directory, None, view.identity.fingerprint, replay)
    record_pool = _ConstructionRecords(
        directory / "construction-records" if records is None else Path(records).resolve(),
        roots, location.directory / "starts",
    )
    key_fields = {
        "config_sha256": hashlib.sha256(config.canonical_bytes).hexdigest(),
        "counterpart_sha256": hashlib.sha256(counterpart.canonical_bytes).hexdigest(),
        "corpus_seed": seed,
        "replay": list(replay),
        "build_sha256": build_sha256(),
        "python_implementation_sha256": construction_implementation(_construct_problem),
        "construction_environment": construction_environment(),
        "native_environment": core.construction_native_environment(),
        "numpy_version": np.__version__,
        "environment_fingerprint": view.identity.fingerprint.hex(),
        "exact_repair_max_route_expansions": view.exact_repair_max_route_expansions,
        "construction_work_limits": [[unit.name, limit] for unit, limit in limits],
    }

    def construct(job):
        split, row = job
        problem = row["problem"]
        listed = assignments_by_problem.get(_json(problem), ())
        fields = {**key_fields, "problem": row, "split": split.value,
                  "listed_assignments": [codec.recipe(recipe) for recipe in listed]}
        return record_pool.get_or_construct(fields, lambda: _construct_problem(
            problem, split, view, config, counterpart, seed, listed, limits,
            store, roots, replay, location,
        ), verify_inputs=lambda: core.verify_problem_inputs(
            view, codec.decode_problem(problem), store_directory,
        ))

    schema = (_LEGACY_CORPUS_SCHEMA
              if settings["schema"] == _LEGACY_POPULATION_SCHEMA and selection is None
              else _CORPUS_SCHEMA)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(construct, problems)
        for split, payload in zip(Split, populations, strict=True):
            admitted, rejected = [], []
            for _ in payload["problems"]:
                accepted, refused, written = next(results)
                admitted.extend(accepted)
                rejected.extend(refused)
                names.update(written)
            digest, = payload["synthetic_manifests"]
            data = (directory / split.value.lower() / "manifest.json").read_bytes()
            if hashlib.sha256(data).digest() != codec.hex_digest(digest):
                raise ValueError("synthetic manifest digest mismatch")
            _write_atomically(synthetic_manifests / digest, data, sync_directory=False)
            # Problem jobs are independent. The stable sort restores the
            # source and slot order without losing order inside a listing.
            for name in ("tech_mapping_config", "synthetic_pairings", "fabrics"):
                del payload[name]
            payload.update(schema=schema,
                           correction_replay_descriptor=correction_replay,
                           annealing_replay_descriptor=annealing_replay,
                           admitted=[row for _, row in sorted(admitted, key=lambda entry: entry[0])],
                           rejected=[row for _, row in sorted(rejected, key=lambda entry: entry[0])])
            manifests.append(CorrectionCorpusManifest(split, codec.canonical_bytes(payload)))

    construction_source_digest()
    corpus = CorrectionCorpus(tuple(manifests))
    snapshot = corpus._publish(directory, location, names)
    return CorrectionCorpus._open_publication(snapshot, snapshot.name)


def build(config: CorpusConfig, real_inventory: Path, tools: SyntheticTools, output: Path,
          *, workers: int | None = None) -> CorrectionCorpus:
    """Populate the exact problems and publish the three correction manifests."""
    populate(config, real_inventory, tools, output, workers=workers)
    return construct_roots(output, assignments=config.assignments,
                           construction_work_limits=config.construction_work_limits,
                           workers=workers)
