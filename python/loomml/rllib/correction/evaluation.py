"""CPU-only Validation and Test drivers for deployed correction bundles."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import inf
import os
from pathlib import Path
import platform
import sys

from loomml._core import BlobStore, correction as native
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus, Split, WorkloadKind

from .bundle_export import CorrectionBundleExport, verify_correction_bundle_export
from .cpu_scoring import ActorExportError, run_canonical_cpu_worker
from .curriculum import CorrectionCurriculum
from .sampling import CorrectionRunFormatError
from .training_state import CheckpointIdentity, CheckpointProvenance


class CorrectionEvaluationError(ValueError):
    """An evaluation input or its evidence failed verification."""


@dataclass(frozen=True, slots=True)
class CorrectionValidationResult:
    selected: CorrectionBundleExport
    canonical_bytes: bytes


@dataclass(frozen=True, slots=True)
class CorrectionTestClaim:
    path: Path
    digest: str


_OUTCOMES = {
    native.SpatialPnrGenerated: "Generated",
    native.SpatialPnrProvenInfeasible: "ProvenInfeasible",
    native.SpatialPnrIncomplete: "Incomplete",
    native.SpatialPnrInterrupted: "Interrupted",
    native.SpatialPnrUnsupported: "Unsupported",
    native.SpatialPnrInvalid: "Invalid",
    native.SpatialPnrInternalError: "InternalError",
}
_ARMS = ("learned", "annealing")
_EXHAUST = "exhaust_configured_work"
_FIRST = "first_verified_candidate"


def _verified_exports(exports, corpus_directory, checkpoint_store, export_store):
    """Verify the export handoffs in the caller's process, before any worker starts.

    The worker receives only verified handoffs and the corpus digest they
    were verified against.
    """
    try:
        if any(type(export) is not CorrectionBundleExport for export in exports):
            raise CorrectionEvaluationError("evaluation requires a correction bundle export handoff")
        corpus = CorrectionCorpus.open(Path(corpus_directory).resolve())
        store = BlobStore(str(Path(export_store).resolve()))
        verified = []
        for export in exports:
            verified.append(verify_correction_bundle_export(
                export.identity, export_store=store,
                checkpoint_store=str(Path(checkpoint_store).resolve()),
                bundle_root=export.bundle_root, provenance=export.provenance,
                corpus_digest=corpus.digest,
            ))
        for earlier, later in zip(verified, verified[1:]):
            if earlier.provenance.chain[0] not in later.provenance.chain[1:]:
                raise CorrectionEvaluationError(
                    "Validation exports must be distinct and oldest first on one verified lineage"
                )
        return corpus.digest, tuple(verified)
    except (CorrectionEvaluationError, CorrectionRunFormatError):
        raise
    except (OSError, KeyError, TypeError, ValueError, native.CorrectionError) as error:
        raise CorrectionEvaluationError(str(error)) from error


def _export_reference(export):
    return {
        "export_identity": export.identity,
        "bundle_root": codec.reference(export.bundle_root),
        "checkpoint_provenance": [
            {"identity": entry.identity, "corpus_digest": entry.corpus_digest}
            for entry in export.provenance.chain
        ],
        "start_directory": export.start_directory,
    }


def _request(exports, corpus_directory, checkpoint_store, export_store, bundle_blob_store,
             deadline_ms, workers):
    if type(deadline_ms) is not int or not 0 <= deadline_ms < 2**64:
        raise CorrectionEvaluationError("deadline_ms must be an unsigned 64-bit integer")
    if type(workers) is not int or not 1 <= workers < 2**32:
        raise CorrectionEvaluationError("workers must be a positive 32-bit integer")
    corpus_digest, exports = _verified_exports(exports, corpus_directory, checkpoint_store,
                                               export_store)
    return exports, {
        "exports": [_export_reference(export) for export in exports],
        "corpus_digest": corpus_digest,
        "corpus_directory": str(Path(corpus_directory).resolve()),
        "bundle_blob_store": str(Path(bundle_blob_store).resolve()),
        "deadline_ms": deadline_ms,
        "workers": workers,
    }


def _run_worker(mode, request):
    try:
        raw = run_canonical_cpu_worker(
            __name__, "_cpu_evaluation", mode, payload=codec.canonical_bytes(request),
            timeout_seconds=None,
        )
    except ActorExportError as error:
        raise CorrectionEvaluationError(f"{mode} CPU process failed: {error}") from error
    result = codec.decode_json(raw)
    if "error" in result:
        raise CorrectionEvaluationError(result["error"])
    return result, raw


def rank_validation_checkpoints(
    exports, *, corpus_directory, checkpoint_store, export_store, bundle_blob_store,
    deadline_ms, workers=1,
):
    """Rank oldest-first exports from one lineage in a fresh CPU process.

    The bundle roots must reside in the corpus's Artifact Store. The two
    trusted BlobStore locations come from the caller independently of the
    handoffs. The returned ranking is evidence for checkpoint selection.
    Validation roots restore from the persisted starts of the start
    directory the exports' checkpoint run used.
    """
    exports = tuple(exports)
    if not exports:
        raise CorrectionEvaluationError("Validation requires an exported checkpoint")
    exports, request = _request(exports, corpus_directory, checkpoint_store, export_store,
                                bundle_blob_store, deadline_ms, workers)
    result, raw = _run_worker("Validation", request)
    return CorrectionValidationResult(exports[result["ranking"][0]["checkpoint_ordinal"]], raw)


def run_test_claim(
    export, *, corpus_directory, checkpoint_store, export_store, bundle_blob_store,
    claim_directory, deadline_ms, workers=1,
):
    """Run one Test claim per bundle in the designated claim directory.

    Use the corpus's Artifact Store when exporting the bundle. It also holds
    all Mappings and correction traces produced by the comparison. A claim
    reserves its bundle directory before invoking PnR. If its worker exits
    mid-claim, the reservation records the attempt and the result remains
    incomplete.
    """
    _, request = _request((export,), corpus_directory, checkpoint_store, export_store,
                          bundle_blob_store, deadline_ms, workers)
    request["claim_directory"] = str(Path(claim_directory).resolve())
    result, _ = _run_worker("Test", request)
    return CorrectionTestClaim(Path(result["path"]), result["digest"])


def _request_exports(request, corpus, artifacts):
    """Rebuild the handoffs the caller verified against this corpus.

    Each bundle root must be present in this process's Artifact Store before
    evaluation reserves anything.
    """
    if corpus.digest != request["corpus_digest"]:
        raise CorrectionEvaluationError("corpus differs from the one its exports were verified against")
    exports = [CorrectionBundleExport(
        row["export_identity"], codec.decode_reference(row["bundle_root"]),
        CheckpointProvenance(tuple(CheckpointIdentity(**entry)
                                   for entry in row["checkpoint_provenance"])),
        row["start_directory"],
    ) for row in request["exports"]]
    for export in exports:
        artifacts.require_model_parameter_bundle_root(export.bundle_root)
    return exports


def _problems(corpus):
    """Check exact problem membership before using either holdout."""
    populations, seen = {}, set()
    for manifest in corpus.manifests:
        rows = codec.decode_json(manifest.canonical_bytes)["problems"]
        population = {}
        for row in rows:
            ref = codec.decode_problem(row["problem"])
            identity = codec.canonical_bytes(codec.problem(ref))
            if identity in seen or identity != codec.canonical_bytes(row["problem"]):
                raise CorrectionEvaluationError("duplicate or noncanonical corpus problem")
            seen.add(identity)
            population[identity] = (row, ref)
        populations[manifest.split] = tuple(population[key] for key in sorted(population))
    return populations


def _checked_configs(manifest):
    payload = codec.decode_json(manifest.canonical_bytes)
    learned = codec.decode_config(payload["config"])
    annealing = codec.decode_config(payload["counterpart_config"])
    view = native.EnvironmentView.project(learned)
    view.validate_counterpart(annealing)
    if view.identity.environment_descriptor != payload["environment_descriptor_version"]:
        raise CorrectionEvaluationError("corpus environment descriptor mismatch")
    return view, dict(zip(_ARMS, (learned, annealing), strict=True))


def _outcome_row(outcome, problem, config, artifacts, bundle):
    row = {"outcome": _OUTCOMES[type(outcome)]}
    for key in ("reason", "proof_kind", "termination", "abort"):
        value = getattr(outcome, key, None)
        if value is not None:
            row[key] = value.name
    trace = getattr(outcome, "correction_trace", None)
    if trace is not None:
        if bundle is None:
            raise CorrectionEvaluationError("annealing published a correction trace")
        native.verify_spatial_correction_trace(trace, problem, config, artifacts, bundle, outcome)
        row["trace_root"] = codec.reference(trace)
    return row


def _rate(successes, attempts):
    return {"verified": successes, "problems": attempts,
            "rate": successes / attempts if attempts else None}


def _cut_values(model):
    geometry = [None if cut == inf else {
        "anchor_net_product": cut.anchor_net_product,
        "occupancy": [cut.occupancy.numerator, cut.occupancy.denominator],
    } for cut in model.geometry_cuts]
    burden = [None if cut == inf else [cut.numerator, cut.denominator]
              for cut in model.burden_cuts]
    return {"geometry": geometry, "burden": burden}


def _root_diagnostics(manifest, directory, starts, view, train, artifacts, blobs, exports):
    payload = codec.decode_json(manifest.canonical_bytes)
    admitted = manifest.adopt(directory, starts)
    environment = native.Environment(
        view, admitted, native.Split.VALIDATION,
        native.EpisodeId(payload["corpus_seed"], 0, 0, 0), view.identity,
    )
    roots = sorted(payload["admitted"], key=lambda row: row["root_file_sha256"])
    rows = [(row["root_file_sha256"], train.validation_cell(row)) for row in roots]
    for export in exports:
        policy = native.load_policy_bundle(export.bundle_root, artifacts, blobs)
        groups, result = defaultdict(lambda: [0, 0]), []
        for root, cell in rows:
            digest = codec.hex_digest(root)
            seed = int.from_bytes(digest[:8], "big")
            environment.reset(digest)
            sampler = native.PolicySampler(seed)
            record = {"root_file_sha256": root, "sampling_seed": seed}
            try:
                terminated = False
                while not terminated:
                    action = native.sample_policy_action(environment, policy, sampler)
                    _, _, terminated, truncated, info = environment.step(*action)
                    if truncated:
                        raise CorrectionEvaluationError("Validation episode was truncated")
                record["ending"] = info.ending.name
                record["handoff"] = info.handoff.name if info.handoff is not None else None
                recovered = info.handoff == native.Handoff.FEASIBLE
            except (native.CorrectionError, ValueError) as error:
                record["error"] = str(error)
                recovered = False
            group = (codec.SOURCE_NAMES[cell.source], cell.size_class,
                     cell.geometry_band.value, cell.burden_band.value)
            groups[group][0] += int(recovered)
            groups[group][1] += 1
            result.append(record)
        yield {
            "roots": result,
            "groups": [
                {"source": source, "size_class": size, "geometry_band": geometry,
                 "burden_band": burden, "feasible_handoffs": feasible,
                 "episodes": episodes, "rate": feasible / episodes}
                for (source, size, geometry, burden), (feasible, episodes) in sorted(groups.items())
            ],
        }


def _validation(corpus, directory, problems, artifacts, blobs, exports, deadline_ms, workers):
    manifest = corpus.manifest(Split.VALIDATION)
    # Every export's record carries its checkpoint run's start directory.
    start_directories = {export.start_directory for export in exports}
    if len(start_directories) != 1:
        raise CorrectionEvaluationError("Validation exports name different start directories")
    starts, = start_directories
    view, configs = _checked_configs(manifest)
    if not problems:
        raise CorrectionEvaluationError("Validation requires a nonempty problem population")
    train = CorrectionCurriculum(corpus.manifest(Split.TRAIN))
    diagnostics = _root_diagnostics(manifest, directory, starts, view, train, artifacts, blobs,
                                    exports)
    ranking = []
    for index, (export, recovery) in enumerate(zip(exports, diagnostics, strict=True)):
        results = []
        for row, problem in problems:
            outcome, best, _, wall_ns = native.evaluate_spatial_mappings(
                problem, configs["learned"], artifacts, blobs, export.bundle_root,
                workers, deadline_ms,
            )
            results.append({
                "problem": row["problem"],
                **_outcome_row(outcome, problem, configs["learned"], artifacts, export.bundle_root),
                "verified": best is not None,
                "wall_time_ns": wall_ns,
                "work": _work_accounting(outcome),
            })
        ranking.append({
            **_export_reference(export),
            "checkpoint_ordinal": index,
            "verified_mapping_rate": _rate(sum(row["verified"] for row in results), len(problems)),
            "problem_outcomes": results,
            "root_recovery": recovery,
        })
    ranking.sort(key=lambda row: (-row["verified_mapping_rate"]["verified"],
                                  row["checkpoint_ordinal"]))
    return {
        "schema": "loom.ml.correction_validation 1.0",
        "corpus_digest": corpus.digest,
        "validation_manifest_digest": manifest.digest,
        "train_manifest_digest": corpus.manifest(Split.TRAIN).digest,
        "train_cuts": _cut_values(train),
        "deadline_ms": deadline_ms,
        "workers": workers,
        "process_id": os.getpid(),
        "ranking": ranking,
    }


def _work_accounting(outcome):
    accounting = outcome.accounting
    return {name: getattr(accounting, name) for name in dir(accounting) if not name.startswith("_")}


def _test_run(problem, config, artifacts, blobs, bundle, workers, deadline_ms, goal):
    outcome, best, first_ns, wall_ns = native.evaluate_spatial_mappings(
        problem, config, artifacts, blobs, bundle, workers, deadline_ms,
    )
    row = {
        **_outcome_row(outcome, problem, config, artifacts, bundle),
        "mapping_root": codec.reference(best[0]) if best is not None else None,
        "wall_time_ns": wall_ns,
        "work": _work_accounting(outcome),
    }
    if goal == _FIRST:
        row["first_verified_candidate_wall_time_ns"] = first_ns
    return row, best


def _paired_objectives(learned, annealing):
    if learned is None or annealing is None:
        return None
    paired, order = {}, {}
    for arm, (reference, codes, wide_levels) in zip(_ARMS, (learned, annealing), strict=True):
        levels = [(high << 64) | low for high, low in wide_levels]
        paired[arm] = {"objective_codes": codes, "weighted_levels": levels}
        order[arm] = (levels, reference.schema_identity, reference.schema_version, reference.artifact)
    paired["better_arm"] = None if order["learned"] == order["annealing"] else min(order, key=order.get)
    return paired


def _workload_kind(row):
    kinds = {WorkloadKind(workload["kind"]) for workload in row["workloads"]}
    if len(kinds) != 1:
        raise CorrectionEvaluationError("a Test problem must have one workload kind")
    return kinds.pop()


def _test_report(rows):
    return {
        "verified_mapping_rates": {
            arm: _rate(sum(row["runs"][_EXHAUST][arm]["mapping_root"] is not None
                           for row in rows), len(rows)) for arm in _ARMS
        },
        "problems": rows,
    }


def _test_claim(corpus, manifest, configs, problems, artifacts, blobs, export, deadline_ms, workers):
    groups = {kind: [] for kind in WorkloadKind}
    for kind, row, problem in problems:
        runs, primary_best = {}, {}
        for goal, goal_configs in configs.items():
            runs[goal] = {}
            for arm, config in goal_configs.items():
                result, best = _test_run(
                    problem, config, artifacts, blobs,
                    export.bundle_root if arm == "learned" else None,
                    workers, deadline_ms, goal,
                )
                runs[goal][arm] = result
                if goal == _EXHAUST:
                    primary_best[arm] = best
        groups[kind].append({
            **row, "runs": runs,
            "paired_objectives": _paired_objectives(**primary_best),
        })

    host = platform.uname()._asdict()
    host["logical_cpu_count"] = os.cpu_count()
    host["available_cpu_count"] = len(os.sched_getaffinity(0))
    host["python_version"] = platform.python_version()
    return {
        "schema": "loom.ml.correction_test_claim 1.0",
        **_export_reference(export),
        "corpus_digest": corpus.digest,
        "test_manifest_digest": manifest.digest,
        "deadline_ms": deadline_ms,
        "workers": workers,
        "comparison_budget": "equal_per_problem_wall_time",
        "host": host,
        "configs": {goal: {arm: codec.config(config) for arm, config in goal_configs.items()}
                    for goal, goal_configs in configs.items()},
        "real": _test_report(groups[WorkloadKind.REAL]),
        "synthetic_holdout": _test_report(groups[WorkloadKind.SYNTHETIC]),
    }


def _cpu_evaluation(mode):
    """Entrypoint for the canonical worker. It owns all mutable evaluation state."""
    try:
        request = codec.decode_json(sys.stdin.buffer.read())
        directory = Path(request["corpus_directory"])
        corpus = CorrectionCorpus.open(directory)
        artifacts = native.ArtifactStore(str(directory / "artifact-store"))
        blobs = BlobStore(request["bundle_blob_store"])
        deadline_ms, workers = request["deadline_ms"], request["workers"]
        native.validate_spatial_deadline(deadline_ms)
        exports = _request_exports(request, corpus, artifacts)
        problems = _problems(corpus)
        # Validation uses the Test manifest for corpus identity and split membership.
        # Test input artifacts and Validation root episodes are accessed only by
        # their respective drivers.
        if mode == "Validation":
            result = _validation(corpus, directory, problems[Split.VALIDATION], artifacts,
                                 blobs, exports, deadline_ms, workers)
        elif mode == "Test":
            manifest = corpus.manifest(Split.TEST)
            _, primary = _checked_configs(manifest)
            configs = {_EXHAUST: primary, _FIRST: {
                arm: config.first_verified_candidate() for arm, config in primary.items()
            }}
            test = [(_workload_kind(row), row, problem) for row, problem in problems[Split.TEST]]
            if not test:
                raise CorrectionEvaluationError("Test requires a nonempty problem population")
            export, = exports
            parent = Path(request["claim_directory"])
            parent.mkdir(parents=True, exist_ok=True)
            reserved = parent / export.bundle_root.artifact.hex()
            try:
                reserved.mkdir()
            except FileExistsError as error:
                raise CorrectionEvaluationError("a Test claim already exists for this bundle") from error
            claim = _test_claim(corpus, manifest, configs, test, artifacts, blobs,
                                export, deadline_ms, workers)
            raw = codec.canonical_bytes(claim)
            pending, output = reserved / "claim.pending", reserved / "claim.json"
            pending.write_bytes(raw)
            pending.replace(output)
            result = {"path": str(output), "digest": sha256(raw).hexdigest()}
        else:
            raise CorrectionEvaluationError("unknown correction evaluation mode")
        return codec.canonical_bytes(result)
    except (OSError, KeyError, TypeError, ValueError, native.CorrectionError) as error:
        return codec.canonical_bytes({"error": str(error)})
