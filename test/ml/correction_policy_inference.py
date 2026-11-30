"""Exercise the ordinary PnR entry point with a cold policy bundle."""

import hashlib
import json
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

    invalid(invoke(), "requires one policy bundle or correction trace")
    invalid(invoke("00" * 32), "missing")
    invalid(invoke(wrong), "parameter contract is unregistered")
    invalid(invoke(valid, cfg="counterpart"), "require learned correction")
    invalid(invoke(valid, cfg="overflow_config", root="small_crossbar"), "overflows")
    exact = info["problem"]
    missing_dataflow = dict(exact["dataflow"], artifact="00" * 32)
    invalid(invoke(valid, rows=dict(info, problem=dict(exact, dataflow=missing_dataflow))),
            "missing")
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

    failure = invoke(bad_scores)
    assert isinstance(failure, core.SpatialPnrInternalError), type(failure)
    assert failure.reason == core.OwnerReason.CORRECTION
    assert "logits violate support or finiteness" in failure.diagnostic
    assert failure.accounting.correction_steps == 0
    assert failure.accounting.publication_slots == 0

    report = work / "native-inference.json"
    subprocess.run(
        [mapping_fixture, "correction-policy-fixture", artifact_dir, blob_dir,
         valid, report],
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
    annealed = invoke(cfg="counterpart", rows=native)
    assert isinstance(annealed, core.SpatialPnrGenerated), getattr(
        annealed, "diagnostic", type(annealed)
    )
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
    print("learned Spatial PnR passed scoring, admission, and cold verification")


def main(site, fixture, mapping_fixture, author, work):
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
