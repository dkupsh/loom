"""Populate the split problems that correction root construction consumes.

A lineage supplies a requested synthetic composition tree. Its pairings
specify Fabric names, fractions of resident PE capacity in parts per thousand,
and seed offsets. Every split is generated in one invocation of the ordinary
synthetic owner, whose executable verifies the pinned host profile in its own
process.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from loomml._core import corpus as native
from loomml._core.correction import ArtifactRootReference, ArtifactStore, ConfigBytes
from loomml._core.correction import EnvironmentView, ProblemRef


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
    DUPLICATE_GRAPH = "DuplicateGraph"
    DUPLICATE_TOPOLOGY = "DuplicateTopology"


class _SignatureKind(Enum):
    SEMANTIC = 1
    TOPOLOGY = 2


class RealFailure(Enum):
    """Failure categories from the real inventory and their producing owners."""

    COMPILE = ("compile", "Compiler")
    LLVM_ARTIFACT = ("llvm-artifact", "LLVMArtifact")
    RAISE = ("raise", "Raise")
    S0_ARTIFACT = ("s0-artifact", "S0Artifact")
    VERIFY = ("verify", "Verify")
    PRE_MAPPING = ("pre-mapping", "PreMapping")
    D0_ARTIFACT = ("d0-artifact", "PreMapping")
    FINAL_LINK = ("final-link", "FinalLink")
    FINAL_LINK_ARTIFACT = ("final-link-artifact", "FinalLink")
    PAYLOAD_IMPORT = ("payload-import", "PayloadImport")
    LINKED_LLVM_ARTIFACT = ("linked-llvm-artifact", "PayloadImport")
    DFG_SIM = ("dfg-sim", "DataflowSimulator")
    DFG_SIM_ARTIFACT = ("dfg-sim-artifact", "DataflowSimulator")
    SOURCE_COVERAGE = ("source-coverage", "CorpusInventory")
    TARGET_PROFILE_UNSUPPORTED = ("target-profile-unsupported", "TargetProfile")
    WORKLOAD_PROVIDER_UNAVAILABLE = ("workload-provider-unavailable", "WorkloadProvider")
    TIMEOUT = ("timeout", "CorpusGate")
    INTERNAL = ("internal", "CorpusGate")
    PORTFOLIO_ADMISSION = ("PortfolioAdmissionFailed", "PortfolioAdmission")
    PORTFOLIO_LINK = ("FinalLinkFailed", "FinalLink")
    PORTFOLIO_PAYLOAD = ("PayloadImportFailed", "PayloadImport")
    PORTFOLIO_PRE_MAPPING = ("PreMappingFailed", "PreMapping")
    SIGNATURE = ("SignatureFailed", "SyntheticSignatures")
    MISSING_SIGNATURES = ("MissingSignatures", "RealInventory")
    INVALID_SELECTION = ("InvalidDataflowSelection", "RealInventory")
    UNRECOGNIZED = ("UnrecognizedFailure", "RealInventory")

    @classmethod
    def decode(cls, category):
        return next((reason for reason in cls if reason.value[0] == category), cls.UNRECOGNIZED)


@dataclass(frozen=True)
class Fabric:
    name: str
    split: Split
    dimension: int
    interconnect: int
    temporal_sites: int
    expensive_site_permille: int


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
class CorpusConfig:
    seed: int
    fabrics: tuple[Fabric, ...]
    lineages: tuple[Lineage, ...]
    tech_mapping: native.TechMappingConfig
    correction: ConfigBytes
    counterpart: ConfigBytes
    cell_target: int = 100
    cell_targets: tuple[CellTarget, ...] = ()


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


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _cells(tree, size_bin):
    if "archetype" in tree:
        yield Cell(CellKind.ARCHETYPE, tree["archetype"], size_bin)
    else:
        yield Cell(CellKind.COMBINATOR, tree["combinator"], size_bin)
        for child in tree["children"]:
            yield from _cells(child, size_bin)


def _plan(config):
    if not 0 <= config.seed < 2**64 or config.cell_target < 0:
        raise ValueError("the corpus seed must be uint64 and the cell target nonnegative")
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
            # Round a nonzero fraction up to a whole resident compute slot.
            target = (fabrics[pair.fabric].capacity * pair.capacity_permille + 999) // 1000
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
    rows = json.loads(path.read_bytes())["workloads"]
    identities = set()
    for row in sorted(rows, key=lambda row: row["identity"]):
        identity = row["identity"]
        if not identity or identity in identities:
            raise ValueError(f"invalid or duplicate real workload identity {identity!r}")
        identities.add(identity)
        ref = WorkloadRef(identity, WorkloadKind.REAL, row.get("application"))
        report = row.get("failure", row.get("signature_failure"))
        if report is not None:
            failure = RealFailure.decode(report["category"])
            yield _Workload(ref, Split.TEST, fabrics, failure=failure)
        elif "signatures" not in row:
            yield _Workload(ref, Split.TEST, fabrics,
                            failure=RealFailure.MISSING_SIGNATURES)
        else:
            signatures = _json(row["signatures"])
            try:
                selection = row["dataflow"]
                reference = native.decode_reference(selection["root"])
                source = path.parent / selection["store"]
            except (KeyError, TypeError, ValueError):
                yield _Workload(ref, Split.TEST, fabrics, signatures=signatures,
                                failure=RealFailure.INVALID_SELECTION)
            else:
                yield _Workload(ref, Split.TEST, fabrics, reference, signatures, source)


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
    """Decide all cross-split collisions before keeping any same-split graph."""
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
    seen = {split: set() for split in Split}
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
            elif signature in seen[workload.split]:
                reason = Collision.DUPLICATE_GRAPH
            else:
                seen[workload.split].add(signature)
                retained.append(graph_id)
                continue
            excluded[workload.split].append((workload.ref, graph_id, reason))
        if retained:
            kept[workload.ref] = tuple(retained)
    return kept, excluded


def _reference(reference):
    return {
        "schema_identity": reference.schema_identity,
        "schema_version": list(reference.schema_version),
        "artifact": reference.artifact.hex(),
    }


def _problem(problem):
    return {
        "dataflow": _reference(problem.dataflow),
        "tech_mapping": _reference(problem.tech_mapping),
        "fabric": _reference(problem.fabric),
        "constraints": _reference(problem.constraints),
        "physical_timing_profile": _reference(problem.physical_timing_profile),
        "physical_timing_digest": problem.physical_timing_digest.hex(),
    }


def _workload(ref):
    result = {"identity": ref.identity, "kind": ref.kind.value}
    if ref.application is not None:
        result["application"] = ref.application
    return result


def _config(config):
    return {"descriptor": config.descriptor.hex(), "digest": config.digest.hex(),
            "canonical_bytes": config.canonical_bytes.hex()}


def _failure(workload, fabric_name, fabric, failure, graph=None, candidate=None):
    if isinstance(failure, RealFailure):
        reason, owner = failure.value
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
    if workers is None:
        workers = len(os.sched_getaffinity(0))
    if not 1 <= workers < 2**32:
        raise ValueError("workers must be a positive uint32")
    fabric_specs, requests, lineage_splits, targets = _plan(config)
    environment = EnvironmentView.project(config.correction)
    environment.validate_counterpart(config.counterpart)
    test_fabrics = tuple(sorted(f.name for f in config.fabrics if f.split is Split.TEST))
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
        inputs = [w for w in workloads if w.failure is not None or w.ref in retained]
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
            "schema": "loom.ml.correction_problem_population 1.0",
            "split": split.value,
            "config": _config(config.correction),
            "counterpart_config": _config(config.counterpart),
            "tech_mapping_config": _config(config.tech_mapping),
            "environment_descriptor_version": environment.identity.environment_descriptor,
            "synthetic_manifests": [synthetic_digests[split]],
            "synthetic_pairings": pairings[split],
            "fabrics": [
                {"name": fabric.name, "dimension": fabric.dimension,
                 "interconnect": fabric.interconnect, "temporal_sites": fabric.temporal_sites,
                 "expensive_site_permille": fabric.expensive_site_permille,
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
        }
        canonical_bytes = _json(payload).encode("utf-8")
        populations[split] = SplitPopulation(split, split_problems, canonical_bytes)
        path = directory / f"{split.value.lower()}.population.json"
        pending = path.with_suffix(".json.next")
        pending.write_bytes(canonical_bytes)
        pending.replace(path)
    return populations
