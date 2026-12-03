"""Evaluate only admitted CPU fixtures, with authenticated exporter handoffs."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parent)]

import torch

from correction_bundle_export_joint import fixture_checkpoint, make_validation, refusal
from correction_policy_inference import publish_fixture_bundles
from correction_sampling_joint import prepare_corpus
from loomml._core import BlobStore, correction as native, generate_spatial_mappings
from loomml.env.correction import ACTION_SPACE, OBSERVATION_SPACE
from loomml.rllib.correction import evaluation
from loomml.rllib.correction.bundle_export import export_correction_bundle
from loomml.rllib.correction.curriculum import CorrectionCurriculum
from loomml.rllib.correction.module import CorrectionRLModule
from loomml.rllib.correction.outcome_targets import OUTCOME_PRIORS, outcome_priors_from_manifest
from loomml.rllib.correction.sampling import CorrectionCurriculumBinding, encode_sampling_identity
from loomml.rllib.correction.training_state import CHECKPOINT_MANIFEST
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus, Split, _manifest_start_facts


def fixture_corpus(directory, fixture, mapping_fixture, author, work):
    config, _, _, _ = prepare_corpus(directory, fixture)
    view = make_validation(directory, fixture, config)
    train_path = directory / "train.manifest.json"
    test_path = directory / "test.manifest.json"
    train = codec.decode_json(train_path.read_bytes())
    validation = codec.decode_json((directory / "validation.manifest.json").read_bytes())
    test = codec.decode_json(test_path.read_bytes())
    start = train["admitted"].pop(0)
    train["problems"].pop(0)
    # Keep this fixture's problem in Test only. Its root is irrelevant to
    # Test and can be absent when the problems are evaluated.
    test["admitted"].append(start)
    store = directory / "artifact-store"
    blobs = work / "pair-input"
    site = Path(sys.argv[1])
    valid, bad_scores = publish_fixture_bundles(site, author, blobs)
    # Reuse the independently verified native join with its constrained
    # attachment domains to give the two Test providers a paired result.
    paired_path = blobs / "pair.json"
    for identity in (valid, bad_scores):
        shutil.copyfile(blobs / "artifacts" / identity, store / identity)
    try:
        subprocess.run([mapping_fixture, "correction-policy-fixture", store,
                        blobs / "blobs", valid, bad_scores, paired_path], check=True)
    finally:
        for identity in (valid, bad_scores):
            (store / identity).unlink()
    pair = json.loads(paired_path.read_bytes())["problem"]
    wide = json.loads(subprocess.check_output([fixture, store, "--evaluation"]))["wide"]
    absent = dict(start["problem"], dataflow=dict(start["problem"]["dataflow"], artifact="0" * 64))
    for name, problem in (("join", start["problem"]), ("wide", wide),
                          ("absent", absent), ("pair", pair)):
        test["problems"].append({
            "problem": problem, "workloads": [{"identity": name, "kind": "synthetic"}],
        })
    graphs = [{row["problem"]["dataflow"]["artifact"] for row in split["problems"]}
              for split in (train, validation, test)]
    assert not (graphs[0] & graphs[1] or graphs[0] & graphs[2] or graphs[1] & graphs[2])

    # Two additional admitted Train starts give equal finite geometry cuts.
    artifacts = native.ArtifactStore(str(store))
    problem_row = train["problems"][0]["problem"]
    problem = codec.decode_problem(problem_row)
    counterpart = codec.decode_config(train["counterpart_config"])
    witness = native.counterpart_witnesses(view, problem, artifacts, counterpart)[0]
    for anchor in witness.anchor_bindings:
        recipe = native.RootRecipe.assignment([witness.bindings[anchor]], 0)
        prepared = native.prepare_root(view, problem, recipe, artifacts, counterpart)
        assert isinstance(prepared, native.PreparedRoot)
        record = prepared.record(native.FeasibilityLabel.UNKNOWN)
        raw = codec.encode_root(record)
        digest = sha256(raw).hexdigest()
        (directory / "roots" / digest).write_bytes(raw)
        train["admitted"].append({
            "root_file_sha256": digest, "problem": problem_row, "source": "Assignment",
            "feasibility": codec.feasibility(record.feasibility),
            **_manifest_start_facts(prepared.facts),
        })
    train_path.write_bytes(codec.canonical_bytes(train))
    test_path.write_bytes(codec.canonical_bytes(test))
    CorrectionCorpus.open(directory).verify_starts(directory, workers=1)
    return view, start


def fixture_exports(directory, work, view):
    corpus = CorrectionCorpus.open(directory)
    seal = encode_sampling_identity(CorrectionCurriculumBinding(
        corpus.digest, view.identity.fingerprint,
    ))
    torch.manual_seed(376)
    module = CorrectionRLModule(
        observation_space=OBSERVATION_SPACE, action_space=ACTION_SPACE,
        model_config={OUTCOME_PRIORS: outcome_priors_from_manifest(corpus.manifest(Split.TRAIN))},
    )
    args = {key: work / key for key in ("checkpoint_store", "export_store", "bundle_blob_store")}
    for path in args.values():
        path.mkdir()
    checkpoint_store = BlobStore(str(args["checkpoint_store"]))
    export_args = {
        "corpus_directory": directory,
        "checkpoint_store": args["checkpoint_store"],
        "export_store": BlobStore(str(args["export_store"])),
        "artifact_store": native.ArtifactStore(str(directory / "artifact-store")),
        "bundle_blob_store": BlobStore(str(args["bundle_blob_store"])),
    }
    early, late, sibling, independent = (work / name for name in
                                         ("earlier", "later", "sibling", "independent"))
    fixture_checkpoint(early, checkpoint_store, seal, module.get_state(), directory)
    first = export_correction_bundle(early, **export_args)
    record = codec.decode_json((early / CHECKPOINT_MANIFEST).read_bytes())
    record["parent_checkpoint_identity"] = first.provenance.checkpoint_identity
    intermediate = checkpoint_store.put(codec.canonical_bytes(record))

    def export_child(source, destination):
        shutil.copytree(source, destination)
        manifest = destination / CHECKPOINT_MANIFEST
        child = codec.decode_json(manifest.read_bytes())
        child["parent_checkpoint_identity"] = intermediate
        raw = codec.canonical_bytes(child)
        manifest.write_bytes(raw)
        checkpoint_store.put(raw)
        return export_correction_bundle(destination, **export_args)

    second = export_child(early, late)
    torch.manual_seed(377)
    independent_module = CorrectionRLModule(
        observation_space=OBSERVATION_SPACE, action_space=ACTION_SPACE,
        model_config={OUTCOME_PRIORS: outcome_priors_from_manifest(corpus.manifest(Split.TRAIN))},
    )
    fixture_checkpoint(independent, checkpoint_store, seal, independent_module.get_state(), directory)
    cold = export_correction_bundle(independent, **export_args)
    branch = export_child(independent, sibling)
    assert second.provenance.chain[1:] == branch.provenance.chain[1:]
    assert not set(second.provenance.chain) & set(cold.provenance.chain)
    return corpus, (first, second, branch, cold), dict(args, corpus_directory=directory)


def validation_controls(directory, corpus, exports, args, test_start, work):
    # Hide the Test-only Dataflow object during Validation. The digests of
    # the sealed manifests stay intact.
    artifact_store = directory / "artifact-store"
    test_input = artifact_store / test_start["problem"]["dataflow"]["artifact"]
    hidden = work / "hidden-test-input"
    test_input.rename(hidden)
    try:
        validation = evaluation.rank_validation_checkpoints(exports[:2], deadline_ms=3000, **args)
    finally:
        hidden.rename(test_input)
    report = codec.decode_json(validation.canonical_bytes)
    assert report["process_id"] != os.getpid()
    assert report["corpus_digest"] == corpus.digest
    assert report["validation_manifest_digest"] == corpus.manifest(Split.VALIDATION).digest
    assert report["train_manifest_digest"] == corpus.manifest(Split.TRAIN).digest
    assert validation.selected == exports[0]
    assert [row["checkpoint_ordinal"] for row in report["ranking"]] == [0, 1]
    assert report["ranking"][0]["verified_mapping_rate"] == report["ranking"][1]["verified_mapping_rate"]
    curriculum = CorrectionCurriculum(corpus.manifest(Split.TRAIN))
    assert report["train_cuts"] == evaluation._cut_values(curriculum)
    lower, upper = report["train_cuts"]["geometry"]
    assert lower is not None and lower == upper
    admitted = codec.decode_json(corpus.manifest(Split.VALIDATION).canonical_bytes)["admitted"]
    for row in report["ranking"]:
        assert row["verified_mapping_rate"]["problems"] == 2
        diagnostics = row["root_recovery"]
        assert len(diagnostics["roots"]) == len(admitted) == 64
        assert all("error" not in root for root in diagnostics["roots"]), diagnostics["roots"]
        assert sum(group["episodes"] for group in diagnostics["groups"]) == len(admitted)
        assert {group["geometry_band"] for group in diagnostics["groups"]} <= {0, 2}
        assert sum(group["feasible_handoffs"] for group in diagnostics["groups"]) == sum(
            root["handoff"] == "FEASIBLE" for root in diagnostics["roots"]
        )
        expected_groups = {}
        for start in admitted:
            cell = curriculum.validation_cell(start)
            key = (start["source"], cell.size_class, cell.geometry_band.value, cell.burden_band.value)
            expected_groups[key] = expected_groups.get(key, 0) + 1
        assert {
            (row["source"], row["size_class"], row["geometry_band"], row["burden_band"]):
            row["episodes"] for row in diagnostics["groups"]
        } == expected_groups
    (work / "validation.json").write_bytes(validation.canonical_bytes)
    first, second, sibling, independent = exports
    assert second.provenance.chain[2:] == first.provenance.chain
    for pair in ((second, first), (first, first), (second, sibling), (sibling, second),
                 (second, independent), (independent, second)):
        request = evaluation._request(pair, **args, deadline_ms=0, workers=1)
        stdin = SimpleNamespace(buffer=BytesIO(codec.canonical_bytes(request)))
        with patch.object(sys, "stdin", stdin), patch.object(evaluation, "_validation") as run:
            refused = codec.decode_json(evaluation._cpu_evaluation("Validation"))
        run.assert_not_called()
        assert "distinct and oldest first on one verified lineage" in refused["error"]
    print("verified lineage controls passed (ancestor gap tie, reversed, duplicate, "
          "both sibling orders, both independent orders)")
    return validation.selected


def validation_deadline_control(corpus, directory, exports, args):
    earlier, later = exports[:2]
    grant = 2
    elapsed_ns = 2_000_091
    retained = SimpleNamespace(candidates=("retained",),
                               accounting=SimpleNamespace(finalized_restarts=1))
    admitted = (retained, ("on-time",), 1_999_999, elapsed_ns)
    late = (retained, None, None, elapsed_ns)
    problems = evaluation._problems(corpus)[Split.VALIDATION]
    artifacts = native.ArtifactStore(str(directory / "artifact-store"))
    blobs = BlobStore(str(args["bundle_blob_store"]))
    with (
        patch.object(evaluation, "_root_diagnostics", return_value=iter(({}, {}))),
        patch.object(evaluation, "_outcome_row", return_value={"outcome": "Interrupted"}),
        patch.object(native, "evaluate_spatial_mappings", side_effect=(late, late, admitted, late)),
    ):
        report = evaluation._validation(corpus, directory, problems, artifacts, blobs,
                                        (earlier, later), grant, 1)
    rows = report["ranking"]
    assert [row["checkpoint_ordinal"] for row in rows] == [1, 0]
    assert [row["verified_mapping_rate"]["verified"] for row in rows] == [1, 0]
    assert all(row["verified_mapping_rate"]["problems"] == 2 for row in rows)
    for row in rows:
        for result in row["problem_outcomes"]:
            assert result["outcome"] == "Interrupted" and result["wall_time_ns"] == elapsed_ns
            assert result["work"] == {"finalized_restarts": 1}
    print("Validation publication admission passed (on-time checkpoint 1/2 beats late-only 0/2)")


def test_controls(directory, corpus, export, args, fixture, test_start, work):
    # Test never evaluates Validation roots or the admitted Test root.
    validation = codec.decode_json(corpus.manifest(Split.VALIDATION).canonical_bytes)
    for row in [test_start, *validation["admitted"]]:
        (directory / "roots" / row["root_file_sha256"]).unlink()

    args = dict(args, claim_directory=work / "claims", deadline_ms=4000)
    error = evaluation.CorrectionEvaluationError
    forged = replace(export, provenance=replace(export.provenance, chain=export.provenance.chain[:1]))
    refusal("complete verified checkpoint chain",
            lambda: evaluation.run_test_claim(forged, **args), error)
    refusal("deadline_ms", lambda: evaluation.run_test_claim(
        export, **dict(args, deadline_ms=-1)), error)
    refusal("monotonic clock", lambda: evaluation.run_test_claim(
        export, **dict(args, deadline_ms=2**64 - 1)), error)
    assert not args["claim_directory"].exists()
    claim = evaluation.run_test_claim(export, **args)
    raw = claim.path.read_bytes()
    assert claim.digest == sha256(raw).hexdigest()
    report = codec.decode_json(raw)
    assert report["bundle_root"] == codec.reference(export.bundle_root)
    assert report["export_identity"] == export.identity
    assert report["checkpoint_provenance"][0]["identity"] == export.provenance.checkpoint_identity
    assert all(row["corpus_digest"] == corpus.digest for row in report["checkpoint_provenance"])
    assert report["test_manifest_digest"] == corpus.manifest(Split.TEST).digest
    assert report["deadline_ms"] == args["deadline_ms"]
    assert report["comparison_budget"] == "equal_per_problem_wall_time"
    assert report["host"]["available_cpu_count"] > 0
    assert report["real"]["problems"] == []
    assert report["real"]["verified_mapping_rates"]["learned"]["rate"] is None

    arms = ("learned", "annealing")
    primary, first = "exhaust_configured_work", "first_verified_candidate"
    test = codec.decode_json(corpus.manifest(Split.TEST).canonical_bytes)
    assert report["configs"][primary] == dict(zip(arms, (test["config"], test["counterpart_config"])))
    for arm in arms:
        config = codec.decode_config(report["configs"][primary][arm])
        assert report["configs"][first][arm] == codec.config(config.first_verified_candidate())
        assert report["configs"][first][arm]["digest"] != report["configs"][primary][arm]["digest"]
        rerun = codec.decode_config(report["configs"][first][arm])
        assert config.descriptor == rerun.descriptor
        changes = [(before, after) for before, after in
                   zip(config.canonical_bytes, rerun.canonical_bytes, strict=True) if before != after]
        assert changes == [(0, 1)]
        bad_digest = native.ConfigBytes(config.descriptor, rerun.canonical_bytes, config.digest)
        refusal("digest", bad_digest.first_verified_candidate, ValueError)

    rows = {row["workloads"][0]["identity"]: row for row in report["synthetic_holdout"]["problems"]}
    assert rows.keys() == {"join", "wide", "absent", "pair"}
    assert rows["absent"]["runs"][primary]["learned"]["outcome"] == "Invalid"
    assert rows["wide"]["runs"][primary]["learned"]["outcome"] == "Unsupported"
    assert rows["pair"]["paired_objectives"] is not None, [
        result["outcome"] for result in rows["pair"]["runs"][primary].values()
    ]
    assert rows["wide"]["runs"][primary]["annealing"]["mapping_root"] is not None
    assert rows["wide"]["paired_objectives"] is None
    for arm in arms:
        rate = report["synthetic_holdout"]["verified_mapping_rates"][arm]
        assert rate["problems"] == 4
        assert rate["verified"] == sum(
            row["runs"][primary][arm]["mapping_root"] is not None for row in rows.values()
        )
    for row in rows.values():
        assert (row["paired_objectives"] is not None) == all(
            row["runs"][primary][arm]["mapping_root"] is not None for arm in arms
        )
        for goal, runs in row["runs"].items():
            for arm, result in runs.items():
                mapping = result["mapping_root"]
                if mapping:
                    subprocess.run([fixture, directory / "artifact-store",
                                    "--verify-spatial", mapping["artifact"]], check=True)
                    if goal == first:
                        elapsed = result["first_verified_candidate_wall_time_ns"]
                        assert 0 < elapsed <= result["wall_time_ns"]
                        assert elapsed < args["deadline_ms"] * 10**6
                elif goal == first:
                    assert result["first_verified_candidate_wall_time_ns"] is None
                assert "correction_steps" in result["work"]
                if arm == "annealing":
                    assert "trace_root" not in result
                    assert result["work"]["correction_steps"] == 0
                elif "trace_root" in result:
                    trace = directory / "artifact-store" / result["trace_root"]["artifact"]
                    assert sha256(trace.read_bytes()).hexdigest() == trace.name

    refusal("already exists", lambda: evaluation.run_test_claim(export, **args), error)
    # An immediate deadline exercises interruption with no Mapping.
    problem = codec.decode_problem(rows["join"]["problem"])
    learned = codec.decode_config(report["configs"][primary]["learned"])
    result, best = evaluation._test_run(
        problem, learned, native.ArtifactStore(str(directory / "artifact-store")),
        BlobStore(str(args["bundle_blob_store"])), export.bundle_root, 1, 0, first,
    )
    assert result["outcome"] == "Interrupted" and result["mapping_root"] is best is None
    assert result["first_verified_candidate_wall_time_ns"] is None

    # The first candidate rerun can be re-adopted independently and its
    # trace refuses the primary config, which has a different digest.
    cfg = codec.decode_config(report["configs"][first]["learned"])
    store = native.ArtifactStore(str(directory / "artifact-store"))
    blobs = BlobStore(str(args["bundle_blob_store"]))
    result = generate_spatial_mappings(problem, cfg, store, blobs, export.bundle_root)
    assert result.correction_trace is not None
    native.verify_spatial_correction_trace(result.correction_trace, problem, cfg,
                                           store, export.bundle_root, result)
    refusal("does not bind", lambda: native.verify_spatial_correction_trace(
        result.correction_trace, problem, learned, store, export.bundle_root, result), ValueError)

    identity = lambda byte: native.ArtifactRootReference("loom.mapping", (1, 0), bytes([byte]) * 32)
    low, high = (identity(1), [0], [(1, 0)]), (identity(2), [0], [(1, 0)])
    assert evaluation._paired_objectives(low, None) is None
    assert evaluation._paired_objectives(high, low)["better_arm"] == "annealing"
    assert evaluation._paired_objectives(low, high)["learned"]["weighted_levels"] == [2**64]
    assert evaluation._paired_objectives(low, low)["better_arm"] is None
    test_deadline_controls(corpus, export, blobs, store, rows["pair"], report)


def test_deadline_controls(corpus, export, blobs, store, pair, report):
    grant = 2
    elapsed_ns = 2_000_091
    first_ns = 1_999_999
    manifest = corpus.manifest(Split.TEST)
    problem = codec.decode_problem(pair["problem"])
    configs = {goal: {arm: codec.decode_config(config) for arm, config in arms.items()}
               for goal, arms in report["configs"].items()}
    native_runs = {}
    for goal, arms in configs.items():
        for arm, config in arms.items():
            bundle = export.bundle_root if arm == "learned" else None
            outcome, best, _, _ = native.evaluate_spatial_mappings(
                problem, config, store, blobs, bundle, 1, 10_000,
            )
            assert best is not None and best[0] in outcome.candidates
            native_runs[config.digest] = (arm, outcome, best)
    row = {key: pair[key] for key in ("problem", "workloads")}
    for on_time_arm in ("annealing", "learned"):
        def publications(problem, config, store, blobs, bundle, workers, deadline_ms):
            assert (workers, deadline_ms) == (1, grant)
            arm, outcome, best = native_runs[config.digest]
            if arm == on_time_arm:
                return outcome, best, first_ns, elapsed_ns
            return outcome, None, None, elapsed_ns

        with patch.object(native, "evaluate_spatial_mappings", side_effect=publications):
            claim = evaluation._test_claim(
                corpus, manifest, configs, [(evaluation.WorkloadKind.SYNTHETIC, row, problem)],
                store, blobs, export, grant, 1,
            )
        synthetic = claim["synthetic_holdout"]
        run, = synthetic["problems"]
        assert claim["comparison_budget"] == "equal_per_problem_wall_time"
        assert run["paired_objectives"] is None
        for goal, arms in configs.items():
            for arm, config in arms.items():
                accepted = arm == on_time_arm
                result = run["runs"][goal][arm]
                _, native_outcome, best = native_runs[config.digest]
                assert result["mapping_root"] == (codec.reference(best[0]) if accepted else None)
                assert result["outcome"] == evaluation._OUTCOMES[type(native_outcome)]
                assert result["wall_time_ns"] == elapsed_ns
                assert result["work"] == evaluation._work_accounting(native_outcome)
                if arm == "learned":
                    assert result["trace_root"] == codec.reference(native_outcome.correction_trace)
                if goal == evaluation._FIRST:
                    assert result["first_verified_candidate_wall_time_ns"] == (first_ns if accepted else None)
                else:
                    assert synthetic["verified_mapping_rates"][arm] == evaluation._rate(int(accepted), 1)
    print("Test publication admission passed (each arm late, first time and pairing excluded, "
          "outcome, work, trace and elapsed preserved)")


if __name__ == "__main__":
    fixture, mapping_fixture, author, work = map(Path, sys.argv[2:])
    directory = work / "corpus"
    view, test_start = fixture_corpus(directory, fixture, mapping_fixture, author, work)
    corpus, exports, args = fixture_exports(directory, work, view)
    selected = validation_controls(directory, corpus, exports, args, test_start, work)
    validation_deadline_control(corpus, directory, exports, args)
    test_controls(directory, corpus, selected, args, fixture, test_start, work)
    print("authenticated fixture Validation and synthetic Test evaluation passed")
