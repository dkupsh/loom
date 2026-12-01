"""Exercise the ordinary PnR entry point with a cold policy bundle."""

import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path


def run_worker(site, fixture, mapping_fixture, work):
    sys.path.insert(0, str(site))
    from loomml import _core
    from loomml._core import correction as core

    assert "torch" not in sys.modules
    artifact_dir = work / "artifacts"
    blob_dir = work / "blobs"
    artifacts = core.ArtifactStore(str(artifact_dir))
    blobs = core.BlobStore(str(blob_dir))
    info = json.loads(subprocess.check_output(
        [fixture, artifact_dir, "--corpus"], text=True
    ))

    pre_restart = json.loads(subprocess.check_output(
        [fixture, artifact_dir, "--trace"], text=True
    ))
    trace_schema = "loom.spatial_pnr.correction_trace"
    identity_domain = b"loom.artifact.identity.v1\x00"

    def trace_names():
        prefix = identity_domain + struct.pack(">I", len(trace_schema)) + trace_schema.encode()
        names = set()
        for path in artifact_dir.iterdir():
            if path.is_file():
                with path.open("rb") as stream:
                    if stream.read(len(prefix)) == prefix:
                        names.add(path.name)
        return names

    def object_bytes(reference):
        object_path = artifact_dir / reference.artifact.hex()
        stored = object_path.read_bytes()
        assert hashlib.sha256(stored).digest() == reference.artifact
        return stored

    def frame_trace(semantic):
        return (identity_domain + struct.pack(">I", len(trace_schema)) + trace_schema.encode()
                + struct.pack(">IIQ", 1, 0, len(semantic)) + semantic)

    def write_trace(semantic):
        framed = frame_trace(semantic)
        identity = hashlib.sha256(framed).digest()
        (artifact_dir / identity.hex()).write_bytes(framed)
        return core.ArtifactRootReference(trace_schema, (1, 0), identity)

    def zero_slot_trace(result, root, outcome_bytes):
        trace = result.correction_trace
        assert trace.schema_identity == trace_schema
        assert trace.schema_version == (1, 0)

        def root_bytes(reference):
            name = reference["schema_identity"].encode()
            return (struct.pack(">I", len(name)) + name
                    + struct.pack(">II", *reference["schema_version"])
                    + bytes.fromhex(reference["artifact"]))

        def descriptor(name, major, minor):
            name = name.encode()
            return struct.pack(">Q", len(name)) + name + struct.pack(">II", major, minor)

        config = pre_restart["config"]
        semantic = b"".join(root_bytes(root[name]) for name in (
            "dataflow", "tech_mapping", "fabric", "constraints",
        ))
        semantic += root_bytes({
            "schema_identity": "loom.model_parameter_bundle",
            "schema_version": (1, 0),
            "artifact": valid,
        })
        semantic += descriptor("loom.spatial_pnr.config", 16, 0)
        semantic += bytes.fromhex(config["digest"])
        semantic += descriptor("loom.fabric.physical_timing_profile", 1, 0)
        semantic += bytes.fromhex(root["physical_timing_digest"])
        semantic += descriptor("loom.spatial_pnr.freeze", 2, 28)
        semantic += descriptor("loom.mapping.pnr.objective", 3, 5)
        semantic += descriptor("loom.spatial_pnr.correction", 2, 3)
        semantic += b"\x00" + outcome_bytes + struct.pack(">QQ", 0, 0)
        assert object_bytes(trace) == frame_trace(semantic)
        return semantic[:-(len(outcome_bytes) + 16)]

    def ref(row):
        return core.ArtifactRootReference(
            row["schema_identity"], tuple(row["schema_version"]),
            bytes.fromhex(row["artifact"]),
        )

    def problem(row):
        return core.ProblemRef(
            *(ref(row[name]) for name in (
                "dataflow", "tech_mapping", "fabric", "constraints",
                "physical_timing_profile",
            )),
            bytes.fromhex(row["physical_timing_digest"]),
        )

    def config(row):
        return core.ConfigBytes(*(bytes.fromhex(row[key]) for key in (
            "descriptor", "bytes", "digest",
        )))

    valid, wrong, bad_scores = (work / "bundle-refs").read_text().splitlines()

    def bundle(identity):
        return core.ArtifactRootReference(
            "loom.model_parameter_bundle", (1, 0), bytes.fromhex(identity),
        )

    def invoke(policy=None, *, cfg="config", root="problem", rows=info,
               artifact_store=artifacts, **options):
        return _core.generate_spatial_mappings(
            problem(rows[root]), config(rows[cfg]), artifact_store, blobs,
            None if policy is None else bundle(policy), **options,
        )

    def invalid(result, diagnostic):
        assert isinstance(result, core.SpatialPnrInvalid), type(result)
        assert result.reason == core.InvalidProblem.FrozenInput
        assert diagnostic in result.diagnostic, result.diagnostic
        assert result.accounting.seed_attempt_slots == 0
        assert result.accounting.planned_correction_steps == 0

    before = trace_names()
    invalid(invoke(), "requires one policy bundle or correction trace")
    invalid(invoke("00" * 32), "missing")
    invalid(invoke(wrong), "parameter contract is unregistered")
    invalid(invoke(valid, cfg="counterpart"), "require learned correction")
    invalid(invoke(valid, cfg="overflow_config", root="small_crossbar"), "overflows")
    exact = info["problem"]
    missing_dataflow = dict(exact["dataflow"], artifact="00" * 32)
    invalid(invoke(valid, rows=dict(info, problem=dict(exact, dataflow=missing_dataflow))),
            "missing")
    mixed_constraints = dict(exact, constraints=pre_restart["wide"]["constraints"])
    invalid(invoke(valid, rows=dict(info, problem=mixed_constraints)), "MappingConstraintSet is bound")
    invalid(invoke(valid, rows=dict(pre_restart), root="proof", workers=0),
            "worker count")
    wrong_timing = dict(exact, physical_timing_digest="00" * 32)
    invalid(invoke(valid, rows=dict(info, problem=wrong_timing)),
            "physical timing profile digest mismatch")
    io_failure = invoke(valid, artifact_store=core.ArtifactStore(str(work / "policy.pt")))
    assert isinstance(io_failure, core.SpatialPnrInternalError), type(io_failure)
    assert io_failure.reason == core.OwnerReason.FROZEN_MODEL_CONSTRUCTION
    assert io_failure.abort == core.SpatialPnrExecutionAbort.ArtifactIO
    assert io_failure.accounting.seed_attempt_slots == 0

    interrupted = invoke(valid, timeout_ms=0)
    assert isinstance(interrupted, core.SpatialPnrInterrupted)
    assert interrupted.accounting.planned_correction_steps == 0
    snapshot = interrupted.snapshot
    assert snapshot.stage == core.SpatialPnrInterruptionStage.InputAdmission
    assert snapshot.frontier.restart_ordinal is None
    assert snapshot.frontier.seed_attempt_slots == snapshot.frontier.correction_steps == 0
    assert snapshot.best_selected_rank is None
    assert snapshot.closure_residual.retained_candidates == 0
    assert snapshot.closure_residual.violation_values is None
    assert snapshot.resources.active_wall_time_ns >= 0
    assert snapshot.resources.allocated_memory_bytes >= 0
    assert snapshot.resources.current_resident_memory_bytes is None or (
        snapshot.resources.current_resident_memory_bytes > 0
    )
    assert snapshot.resources.peak_resident_memory_bytes is None or (
        snapshot.resources.peak_resident_memory_bytes > 0
    )
    assert snapshot.resources.process_cpu_time_delta_ns is None or (
        snapshot.resources.process_cpu_time_delta_ns >= 0
    )

    assert interrupted.correction_trace is None
    assert trace_names() == before
    failure = invoke(bad_scores)
    assert isinstance(failure, core.SpatialPnrInternalError), type(failure)
    assert failure.reason == core.OwnerReason.CORRECTION
    assert "logits violate support or finiteness" in failure.diagnostic
    assert failure.accounting.correction_steps == 0
    assert failure.accounting.publication_slots == 0
    assert trace_names() == before

    static = invoke(valid, root="wide", rows=pre_restart)
    assert isinstance(static, core.SpatialPnrUnsupported), getattr(
        static, "diagnostic", type(static)
    )
    assert static.reason == core.UnsupportedProblem.ObservationUnrepresentable
    assert static.accounting.seed_attempt_slots == 0
    wide_trace_invocation = zero_slot_trace(static, pre_restart["wide"], b"\x04")
    proof = invoke(valid, root="proof", rows=pre_restart)
    assert isinstance(proof, core.SpatialPnrProvenInfeasible), getattr(
        proof, "diagnostic", type(proof)
    )
    assert proof.proof_kind == core.InfeasibilityProof.FrozenActiveProblem
    assert proof.accounting.seed_attempt_slots == 0
    proof_trace_invocation = zero_slot_trace(proof, pre_restart["proof"], b"\x01\x01")
    assert len(trace_names() - before) == 2
    for root, inferred, header in (("wide", static, wide_trace_invocation),
                                   ("proof", proof, proof_trace_invocation)):
        replayed = invoke(root=root, rows=pre_restart,
                          correction_trace=inferred.correction_trace)
        assert type(replayed) is type(inferred), getattr(replayed, "diagnostic", None)
        assert replayed.accounting.seed_attempt_slots == 0
        if root == "proof":
            assert replayed.proof_kind == inferred.proof_kind
        recorded_stop = write_trace(header + b"\x03" + struct.pack(">QQ", 0, 0))
        stopped_replay = invoke(root=root, rows=pre_restart, correction_trace=recorded_stop)
        assert isinstance(stopped_replay, core.SpatialPnrInterrupted)
        assert stopped_replay.accounting.seed_attempt_slots == 0
        assert stopped_replay.candidates == []
        impossible_slot = write_trace(
            header + b"\x03" + struct.pack(">QQQQBB", 0, 1, 0, 0, 0, 1)
        )
        refused_replay = invoke(root=root, rows=pre_restart, correction_trace=impossible_slot)
        assert isinstance(refused_replay, core.SpatialPnrInvalid)
        assert refused_replay.reason == core.InvalidProblem.CorrectionTraceMismatch
        assert "did not reach restart processing" in refused_replay.diagnostic

    incomplete = invoke(valid, root="crossbar", workers=2)
    assert isinstance(incomplete, core.SpatialPnrIncomplete), type(incomplete)
    assert incomplete.reason == core.IncompleteProblem.SemanticLimitReached
    assert incomplete.accounting.seed_attempt_slots == 4
    assert incomplete.correction_trace.schema_identity == trace_schema
    assert incomplete.correction_trace.artifact.hex() in trace_names()

    report = work / "native-inference.json"
    subprocess.run(
        [mapping_fixture, "correction-policy-fixture", artifact_dir, blob_dir,
         valid, bad_scores, report],
        check=True,
    )
    native = json.loads(report.read_text())
    learned = invoke(valid, rows=native, workers=2)
    assert isinstance(learned, core.SpatialPnrGenerated), getattr(
        learned, "diagnostic", type(learned)
    )
    assert learned.accounting.correction_steps > learned.accounting.seed_attempt_slots
    assert learned.accounting.initializer_assignment_attempts == 0
    assert learned.accounting.final_closure_attempts > 0
    assert learned.accounting.finalized_restarts >= len(learned.candidates) > 0
    assert learned.correction_trace.schema_identity == trace_schema
    assert learned.correction_trace.artifact.hex() in trace_names()
    replay_dir = work / "replay-without-bundle"
    replay_dir.mkdir()
    candidate_ids = {row.artifact.hex() for row in learned.candidates}
    for path in artifact_dir.iterdir():
        if path.is_file() and path.name not in {valid, wrong, bad_scores} | candidate_ids:
            shutil.copyfile(path, replay_dir / path.name)
    assert not any((replay_dir / identity).exists() for identity in candidate_ids | {valid})
    replay_store = core.ArtifactStore(str(replay_dir))
    for workers in (1, 2, 4):
        replayed = _core.generate_spatial_mappings(
            problem(native["problem"]), config(native["config"]), replay_store,
            workers=workers, correction_trace=learned.correction_trace,
        )
        assert isinstance(replayed, core.SpatialPnrGenerated), getattr(replayed, "diagnostic", None)
        assert {row.artifact.hex() for row in replayed.candidates} == candidate_ids
        assert replayed.termination == learned.termination
        work_fields = [name for name in dir(learned.accounting) if not name.startswith("_")]
        assert work_fields and all(
            getattr(replayed.accounting, name) == getattr(learned.accounting, name)
            for name in work_fields
        )
    assert not (replay_dir / valid).exists()
    invalid(invoke(valid, rows=native, correction_trace=learned.correction_trace),
            "requires one policy bundle or correction trace")
    invalid(invoke(rows=native, correction_trace=learned.correction_trace,
                   maximum_candidate_publications=1), "invocation differs")
    stopped_replay = invoke(rows=native, correction_trace=learned.correction_trace, timeout_ms=0)
    assert isinstance(stopped_replay, core.SpatialPnrInterrupted)
    assert stopped_replay.snapshot.stage == core.SpatialPnrInterruptionStage.InputAdmission
    annealed = invoke(cfg="counterpart", rows=native)
    assert isinstance(annealed, core.SpatialPnrGenerated), getattr(
        annealed, "diagnostic", type(annealed)
    )
    assert annealed.correction_trace is None
    candidates = {row.artifact.hex() for row in learned.candidates + annealed.candidates}
    for identity in candidates.union(native["candidates"]):
        subprocess.run(
            [fixture, artifact_dir, "--verify-spatial", identity], check=True,
        )

    blob = blob_dir / hashlib.sha256((work / "policy.pt").read_bytes()).hexdigest()
    blob.unlink()
    invalid(invoke(valid), "blob")
    blob.write_bytes(b"corrupt")
    invalid(invoke(valid), "blob")
    (work / "published-replay.json").write_text(json.dumps({
        "trace": learned.correction_trace.artifact.hex(),
        "problem": native["problem"],
        "config": native["config"],
        "bundle": valid,
        "candidates": sorted(candidate_ids),
        "work": {name: getattr(learned.accounting, name) for name in work_fields},
        "other_published_traces": [
            {"trace": row.correction_trace.artifact.hex(), "problem": roots[name], "config": roots["config"]}
            for row, roots, name in (
                (static, pre_restart, "wide"), (proof, pre_restart, "proof"),
                (incomplete, info, "crossbar"),
            )
        ],
    }, indent=2) + "\n")
    print("learned Spatial PnR passed trace publication, admission, and cold verification")


def publish_fixture_bundles(site, author, work):
    sys.path.insert(0, str(site))
    import torch
    from loomml.rllib.correction.actor import CorrectionActor, OPERATION_TABLE_FILENAME
    from loomml.rllib.correction.actor import script_actor

    for directory in (work / "artifacts", work / "blobs"):
        directory.mkdir(parents=True, exist_ok=True)
    contract = subprocess.check_output([author, "--contract"], text=True).strip()
    operations = site / "loomml" / "rllib" / "correction" / OPERATION_TABLE_FILENAME
    torch.manual_seed(17)
    actor = CorrectionActor(operations)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()

    def publish(name):
        archive = work / name
        archive.write_bytes(script_actor(actor, loom_contract=contract))
        return subprocess.check_output(
            [author, archive, work, "--bundle-refs"], text=True
        ).splitlines()

    valid, wrong = publish("policy.pt")
    # This parameter is admissible and finite. During value scoring the
    # contracted scale turns its supported logit into an infinity.
    with torch.no_grad():
        actor.core.hardware_head[-1].bias.fill_(torch.finfo(torch.float32).max)
    bad_scores, _ = publish("bad-scores.pt")
    (work / "bundle-refs").write_text(f"{valid}\n{wrong}\n{bad_scores}\n")
    return valid, bad_scores


def main(site, fixture, mapping_fixture, author, work):
    publish_fixture_bundles(site, author, work)
    subprocess.run(
        [sys.executable, "-BI", __file__, "--worker", site, fixture,
         mapping_fixture, work],
        check=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        run_worker(*(Path(value).resolve() for value in sys.argv[2:]))
    else:
        main(*(Path(value).resolve() for value in sys.argv[1:]))
