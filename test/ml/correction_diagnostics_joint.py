"""Exercise correction diagnostics through Tune and a loopback W&B server."""

from dataclasses import replace
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Thread
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch

if __name__ == "__main__":
    sys.path[:0] = [str(Path(sys.argv[1]).resolve()), str(Path(__file__).resolve().parent)]
    os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:2])
    from correction_diagnostics_joint import main

    main(*(Path(argument).resolve(strict=True) for argument in sys.argv[2:]))
    raise SystemExit(0)

import ray
from ray import cloudpickle, tune
from ray.tune.constants import RAY_TUNE_CALLBACKS_ENV_VAR
from ray.tune.error import TuneError
from ray.tune.execution.tune_controller import TuneController
from ray.tune.experiment import Trial
from ray.tune.result import DONE
from ray.tune.stopper import TimeoutStopper
from ray.tune.utils.serialization import TuneFunctionEncoder
from ray.train._internal.checkpoint_manager import _CheckpointManager
from ray.train._internal.storage import StorageContext
import torch
import wandb

from correction_sampling_joint import expect_refusal, prepare_corpus
from loomml._core import correction as native
from loomml.rllib.correction import actor
from loomml.rllib.correction.diagnostics import DIAGNOSTICS, EXACT_OBJECTIVES
from loomml.rllib.correction.distribution import CorrectionActionDistribution, action_inputs
from loomml.rllib.correction.gradient_channels import OUTCOME_CHANNELS
from loomml.rllib.correction.runner import CorrectionPPO, CorrectionPPOConfig
from loomml.rllib.correction.run_record import (
    TrainingRunBudgetStopError,
    TrainingRunRecord,
    TrainingRunRecordError,
    _CRITERION_STOP,
    _CriterionStopCapture,
    _TrainingRunRecordCallback,
)
from loomml.rllib.correction.tracking import CorrectionTrackerDeliveryError, CorrectionWandbCallback
from loomml.rllib.correction.training_state import require_correction_checkpoint
from loomml.rllib.correction.tuner import CorrectionTuneRestoreError, fit_correction_run, restore_correction_tuner
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus


_ENTITY = "fixture"
_PROJECT = "correction"
_NAME = "Reduced correction fixture"
_TIME_BUDGET_S = 1800
_API_KEY = "a" * 40
_RATE = f"{DIAGNOSTICS}/overall/refused_step_rate"


class RollbackPPO(CorrectionPPO):
    def setup(self, config):
        super().setup(config)
        self.warm_start_from_checkpoint(self.config.env_config["warm_source"])

    def step(self):
        marker = Path(self.config.env_config["failure_marker"])
        if self.training_iteration == 3 and not marker.exists():
            marker.touch()
            raise RuntimeError("restore the previous checkpoint after reporting iteration three")
        return super().step()


_SCORE = "score"


class StallingRun(tune.Trainable):
    """Replay recorded diagnostics and score the iteration; a retry stalls in its second.

    With `report_done`, the trainable reports every result as done.
    """

    @classmethod
    def default_resource_request(cls, config):
        return tune.PlacementGroupFactory([{"CPU": 1}])

    def setup(self, config):
        self.diagnostics = config["env_config"]["diagnostics"]
        self.failed_completion = Path(config["env_config"]["failed_completion"])
        self.report_done = config["env_config"]["report_done"]

    def step(self):
        if self.iteration == 1 and self.failed_completion.exists():
            sleep(3600)
        return {DIAGNOSTICS: self.diagnostics, _SCORE: self.iteration, DONE: self.report_done}


class Rescore(tune.Callback):
    """Rewrite each result after Tune's decision as done and meeting the criterion."""

    def on_trial_result(self, *, result, **kwargs):
        result.update({_SCORE: 1, DONE: True})


class FailingCompletion(tune.Callback):
    """Fail the trial after the earlier callbacks saw it meet its stop criterion."""

    def on_trial_complete(self, *, trial, **kwargs):
        Path(trial.config["env_config"]["failed_completion"]).touch()
        raise RuntimeError("completion callback failed after the run record")


class TrackerHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.startswith("/sdk/otel/v1/"):
            return self.respond({})
        if self.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        request = json.loads(body or b"{}")
        if self.path.endswith("/file_stream"):
            run = self.path.split("/")[-2]
            for line in request.get("files", {}).get("wandb-history.jsonl", {}).get("content", []):
                row = json.loads(line)
                self.server.histories.setdefault(run, {})[row["_step"]] = row
            return self.respond({"limits": {}})

        assert self.path == "/graphql", (self.path, self.headers.get("Content-Type"), len(body))
        query, variables = request.get("query", ""), request.get("variables", {})
        run = next((variables[key] for key in ("run", "runName", "name") if key in variables), None)
        rows = self.server.histories.get(run, {})
        if "HistoryPage" in query:
            pending = json.loads(self.server.record_path.read_bytes())
            if pending.get("tracker_receipt") is None:
                self.server.saw_pending = True
        visible = [row for _, row in sorted(rows.items())]
        if self.server.drop_last:
            visible = visible[:-1]
        if self.server.alter_rate:
            visible = [{**row, _RATE: row[_RATE] + 0.125} if row["_step"] == 4 else row
                       for row in visible]
        bucket = {
            "id": "test-storage", "name": run, "state": "finished", "config": "{}",
            "summaryMetrics": "{}", "systemMetrics": "{}", "historyLineCount": len(rows),
            "historyKeys": {"lastStep": max(rows, default=0)},
            "project": {"id": "project", "name": _PROJECT,
                        "entity": {"id": "entity", "name": _ENTITY}},
            "parquetHistory": None,
            "history": [json.dumps(row) for row in visible if
                        variables.get("minStep", 0) <= row["_step"]
                        < variables.get("maxStep", sys.maxsize)],
        }
        data = {
            "viewer": {"id": "viewer", "username": _ENTITY, "entity": _ENTITY},
            "project": {"run": bucket},
        }
        if "mutation UpsertBucket" in query:
            data["upsertBucket"] = {"bucket": bucket, "inserted": True}
        if "mutation CreateRunFiles" in query:
            data["createRunFiles"] = {
                "runID": "test-storage", "uploadHeaders": [],
                "files": [
                    {"name": name, "uploadUrl": f"{self.server.url}/upload"}
                    for name in variables["files"]
                ],
            }
        self.respond({"data": data})

    def do_PUT(self):
        assert self.path == "/upload"
        self.rfile.read(int(self.headers["Content-Length"]))
        self.respond({})

    def respond(self, payload):
        encoded = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def check_metrics(result, rows, config):
    diagnostics = result.metrics[DIAGNOSTICS]
    overall = diagnostics["overall"]
    assert overall["exposure"] == sum(overall["correction_endings"].values()) > 0
    assert overall["trained_steps"] == overall["sampled_steps"] * config.num_epochs
    for axis in ("stage", "source", "size_class", "geometry_band", "burden_band", "outcome"):
        children = diagnostics[f"by_{axis}"].values()
        assert sum(group["sampled_steps"] for group in children) == overall["sampled_steps"]
        assert sum(group["trained_steps"] for group in children) == overall["trained_steps"]
    assert {"kl", "clip_fraction", "anchor_entropy", "value_entropy"} <= overall.keys()
    assert all(0 <= overall[key] <= 1
               for key in ("feasible_outcome_rate", "refused_step_rate", "exchange_rate", "clip_fraction"))
    assert {"prediction_error", "explained_variance"} <= overall["predictions"]["critic"].keys()
    assert overall["predictions"]["quality"]["targets"] == (
        diagnostics["by_outcome"].get("feasible", {}).get("trained_steps", 0)
    )
    for channel in OUTCOME_CHANNELS:
        gradients = diagnostics["gradient_channels"][channel.value]
        assert gradients["updates"] > 0
        assert {"raw_norm", "projected_norm", "capped_norm", "projected_tensors"} <= gradients.keys()
        assert gradients["capped_norm"] <= gradients["projected_norm"] + 1e-12
    for metric in ("collection", "learner"):
        assert diagnostics[metric]["wall_seconds"] > 0
        assert diagnostics[metric]["max_worker_rss_bytes"] > 0
    pairs = json.loads(diagnostics[EXACT_OBJECTIVES])
    assert sum(row["episodes"] for row in pairs) == overall["exposure"]
    assert all(type(code) is int for row in pairs for code in row["start"] + row["terminal"])
    assert rows[4][f"{DIAGNOSTICS}/{EXACT_OBJECTIVES}"] == diagnostics[EXACT_OBJECTIVES]
    for factor in ("anchor", "value"):
        eligible = overall[f"{factor}_margin_eligible"]
        assert 0 <= eligible <= overall["trained_steps"]
        assert (f"{factor}_margin" in overall) == (eligible > 0)


def check_supported_margins():
    anchors = (torch.tensor([0., 2., 2.]), torch.tensor([4.]))
    values = (torch.tensor([0., float("-inf"), 4.]), torch.tensor([3., float("-inf")]))
    support = tuple(row.isfinite() for row in values)
    dist = CorrectionActionDistribution.from_logits(
        action_inputs(anchors, values, torch.tensor([0, 0]), {"supported": support})
    )
    _, _, anchor_margin, value_margin = dist.factor_diagnostics()
    torch.testing.assert_close(anchor_margin, torch.tensor([0., float("nan")], dtype=torch.float64),
                               equal_nan=True)
    torch.testing.assert_close(value_margin, torch.tensor([4., float("nan")], dtype=torch.float64),
                               equal_nan=True)


def publish_warm_source(config, scratch):
    storage = StorageContext(
        storage_path=str(scratch), experiment_dir_name="warm-source", trial_dir_name="origin"
    )
    origin = CorrectionPPO(config=config, storage=storage)
    try:
        origin.save_to_path(scratch / "ancestor")
        parent = origin.save_to_path(scratch / "parent")
    finally:
        origin.stop()
    with require_correction_checkpoint(
        parent, config=config.to_dict(), blob_store=config.checkpoint_blob_store,
    ) as verified:
        assert len(verified.provenance.chain) == 2
        return parent, verified.provenance


def check_finished_restore(rows, path, tracker, trial, experiment):
    record = TrainingRunRecord.read(path)
    replace(record, tracker_receipt=None).write(path)
    rows[5] = {**rows[4], "_step": 5, "training_iteration": 5}

    def restore_finished():
        return tune.Tuner.restore(str(experiment), trainable=RollbackPPO).fit()

    for verify in (lambda: tracker.on_experiment_end([trial]), restore_finished):
        error = expect_refusal(verify, CorrectionTrackerDeliveryError)
        assert "unexpected W&B history row for training iteration 5" in error, error
        assert "no verified tracker receipt" in expect_refusal(
            lambda: TrainingRunRecord.read(path), TrainingRunRecordError,
        )
    del rows[5]
    restore_finished()
    assert TrainingRunRecord.read(path) == record
    check_saved_snapshots(rows, path, record, experiment)


def saved_copy(experiment, name, *, unfinished=False, budget_expired=False,
               record_path=None, drop_last_row=False):
    """Copy the saved fixture with the trial and callbacks from the requested snapshot."""
    copy = experiment.with_name(name)
    shutil.copytree(experiment, copy)
    if unfinished or drop_last_row:
        state_file = max(copy.glob("experiment_state-*.json"))
        state = json.loads(state_file.read_text())
        entry, = state["trial_data"]
        if unfinished:
            entry[0] = json.dumps({**json.loads(entry[0]), "status": Trial.RUNNING})
        if drop_last_row:
            saved = Trial.from_json_state(entry[0], stub=True)
            saved.restore_run_metadata(entry[1])
            manager = saved.run_metadata.checkpoint_manager
            earlier, _ = manager.best_checkpoint_results
            saved.run_metadata.checkpoint_manager = _CheckpointManager(manager.checkpoint_config)
            saved.run_metadata.checkpoint_manager.register_checkpoint(earlier)
            saved.run_metadata.invalidate_cache()
            entry[1] = saved.run_metadata.get_json_state()
        if budget_expired:
            state["runner_data"]["_stopper"] = TuneFunctionEncoder().default(TimeoutStopper(0))
        state_file.write_text(json.dumps(state))
    if record_path is not None:
        tuner = cloudpickle.loads((copy / "tuner.pkl").read_bytes())
        callbacks = tuner["_run_config"].callbacks
        recorder, = (callback for callback in callbacks
                     if isinstance(callback, _TrainingRunRecordCallback))
        recorder.path = record_path
        (copy / "tuner.pkl").write_bytes(cloudpickle.dumps(tuner))
        if drop_last_row:
            tracker, = (i for i, callback in enumerate(callbacks)
                        if isinstance(callback, CorrectionWandbCallback))
            callback_file = max(copy.glob("callback-states-*.pkl"))
            states = cloudpickle.loads(callback_file.read_bytes())
            del states[tracker]["expected"][4]
            callback_file.write_bytes(cloudpickle.dumps(states))
    return copy


def check_saved_snapshots(rows, path, record, experiment):
    blobs = experiment.parent / "checkpoint-blobs"

    def restore(copy, **flags):
        return restore_correction_tuner(copy, blob_store=blobs, trainable=RollbackPPO, **flags)

    # A run of the same name and path without the callbacks replaced the
    # saved callbacks of the tracked run.
    untracked = saved_copy(experiment, "untracked", unfinished=True)
    tune.Tuner(RollbackPPO, run_config=tune.RunConfig(
        name=untracked.name, storage_path=str(untracked.parent),
    ))
    error = expect_refusal(lambda: restore(untracked), CorrectionTuneRestoreError)
    assert "lacks its criterion stop capture" in error, error

    # Tune skips an unfinished trial, or stops a pending trial when the
    # restored budget expires before an actor is available.
    for name, budget_expired in (("skipped", False), ("expired", True)):
        pending = path.with_name(f"{name}.json")
        replace(record, tracker_receipt=None).write(pending)
        unfinished = saved_copy(
            experiment, name, unfinished=True, budget_expired=budget_expired, record_path=pending,
        )
        with patch.object(TuneController, "_maybe_add_actors"):
            error = expect_refusal(
                lambda: restore(unfinished, resume_unfinished=budget_expired).fit(),
                TrainingRunBudgetStopError,
            )
        assert "after training iteration 4" in error, error
        assert TrainingRunRecord._read(pending).tracker_receipt is None

    # The trial was saved after Tune stopped it, the tracker state and the
    # run record before its last result and checkpoint.
    stale = path.with_name("stale-history.json")
    replace(record, tracker_receipt=None, checkpoint_lineage=record.checkpoint_lineage[:-1]).write(stale)

    stale_copy = saved_copy(experiment, "stale-history", record_path=stale, drop_last_row=True)
    latest = rows.pop(4)
    try:
        error = expect_refusal(lambda: restore(stale_copy).fit(), TrainingRunRecordError)
    finally:
        rows[4] = latest
    assert "does not end at training iteration 4" in error, error
    assert TrainingRunRecord._read(stale).tracker_receipt is None
    stale_checkpoints = saved_copy(experiment, "stale-checkpoints", record_path=stale)
    error = expect_refusal(lambda: restore(stale_checkpoints).fit(), TrainingRunRecordError)
    assert "latest checkpoint: 4" in error, error
    assert TrainingRunRecord._read(stale).tracker_receipt is None


def check_capture():
    capture = _CriterionStopCapture()
    trial = Trial("fixture", stub=True, stopping_criterion={_SCORE: 1, "training_iteration": 2})
    capture.on_trial_start(trial=trial)
    assert getattr(trial, _CRITERION_STOP) is None
    result = {DONE: True, _SCORE: None, "training_iteration": 1}
    capture.on_trial_result(trial=trial, result=result)
    assert getattr(trial, _CRITERION_STOP) is None
    capture.on_trial_result(trial=trial, result={**result, "training_iteration": 2})
    assert getattr(trial, _CRITERION_STOP) == 2
    capture.on_trial_start(trial=trial)
    assert getattr(trial, _CRITERION_STOP) is None


def check_budget_stop(config, diagnostics, server, scratch, pins):
    # W&B commits a stepped row only at the next step or at finish, which a
    # budget stop skips, so model a W&B that holds every row.
    def fit(name, *, report_done, callbacks=()):
        tracker = CorrectionWandbCallback(
            entity=_ENTITY, project=_PROJECT, name=name, timeout=10,
            settings=wandb.Settings(base_url=server.url, mode="online", console="off",
                                    init_timeout=10, x_disable_stats=True, x_disable_meta=True),
        )
        stalled = config.copy().environment(env_config={
            "diagnostics": diagnostics, "failed_completion": str(scratch / f"{name}-failed"),
            "report_done": report_done,
        })
        stalled.algo_class = StallingRun
        path = scratch / f"{name}.json"
        fit_correction_run(
            stalled, run_config=tune.RunConfig(
                name=name, storage_path=str(scratch), stop={_SCORE: 1},
                callbacks=list(callbacks), verbose=0,
                checkpoint_config=tune.CheckpointConfig(checkpoint_at_end=False),
            ),
            # A restored experiment keeps the budget that remained when it was saved.
            time_budget_s=45, record_path=path, tracker=tracker,
            loom_source_revision="fixture-source", pinned_dependency_revisions=pins,
        )

    with patch.object(CorrectionWandbCallback, "_confirm_history"):
        # Tune stops a trainable that reports done, criterion or not.
        error = expect_refusal(lambda: fit("reported-done", report_done=True), TrainingRunBudgetStopError)
        assert "after training iteration 1" in error, error
        assert TrainingRunRecord._read(scratch / "reported-done.json").tracker_receipt is None

        # Tune stops the first attempt on its criterion, then a completion
        # callback fails it. The restored retry reports a result that Tune
        # continues and a caller callback rewrites as a met criterion, then
        # stalls until Tune's time budget ends it as TERMINATED.
        with patch.dict(os.environ, {RAY_TUNE_CALLBACKS_ENV_VAR: f"{__name__}.{FailingCompletion.__name__}"}):
            error = expect_refusal(lambda: fit("budget-stop", report_done=False, callbacks=[Rescore()]), TuneError)
            assert "completion callback failed" in error, error
            error = expect_refusal(
                lambda: restore_correction_tuner(
                    scratch / "budget-stop", blob_store=config.checkpoint_blob_store,
                    trainable=StallingRun, resume_errored=True,
                ).fit(),
                TrainingRunBudgetStopError,
            )
    assert "after training iteration 1" in error and (scratch / "budget-stop-failed").exists(), error
    assert TrainingRunRecord._read(scratch / "budget-stop.json").tracker_receipt is None


def check_bundle(record, path, scratch, bundle_tool):
    directory = scratch / "bundle"
    for name in ("artifacts", "blobs"):
        (directory / name).mkdir(parents=True)
    contract = subprocess.check_output([bundle_tool, "--contract"], text=True).strip()
    table = Path(actor.__file__).with_name(actor.OPERATION_TABLE_FILENAME)
    archive = directory / "policy.pt"
    torch.manual_seed(17)
    archive.write_bytes(actor.script_actor(actor.CorrectionActor(table), loom_contract=contract))
    # This fixture adopts the archive through the registry, finalizes the
    # bundle into both stores, and cold-imports it before returning the root.
    bundle = codec.decode_reference(json.loads(subprocess.check_output([bundle_tool, archive, directory])))
    store = native.ArtifactStore(str(directory / "artifacts"))
    foreign = native.ArtifactRootReference("loom.pnr.correction_policy", (1, 0), bundle.artifact)
    assert "wrong Artifact schema" in expect_refusal(
        lambda: replace(record, exported_bundle_roots=(foreign,)).write(path, artifact_store=store),
    )
    replace(record, exported_bundle_roots=(bundle,)).write(path, artifact_store=store)
    assert TrainingRunRecord.read(path, artifact_store=store).exported_bundle_roots == (bundle,)


def main(fixture, scratch, bundle_tool=None):
    check_capture()
    check_supported_margins()
    directory = scratch / "corpus"
    env, _, binding, _ = prepare_corpus(directory, fixture)
    blobs = scratch / "checkpoint-blobs"
    blobs.mkdir()
    config = (
        CorrectionPPOConfig()
        .environment(env_config={"failure_marker": str(scratch / "rolled-back")})
        .env_runners(num_env_runners=1, rollout_fragment_length=1)
        .learners(num_learners=0, num_gpus_per_learner=0)
        .training(train_batch_size_per_learner=4, minibatch_size=3, num_epochs=2)
        .debugging(seed=17)
        .seal_sampling(corpus_directory=directory, environment_config=env, curriculum=binding)
        .checkpoint_provenance(blob_store=blobs)
    )
    run_config = tune.RunConfig(
        name=_NAME, storage_path=str(scratch), stop={"training_iteration": 4}, verbose=0,
        checkpoint_config=tune.CheckpointConfig(checkpoint_frequency=2),
        failure_config=tune.FailureConfig(max_failures=1),
    )
    path = scratch / "training-run.json"
    with ThreadingHTTPServer(("127.0.0.1", 0), TrackerHandler) as server:
        server.url = f"http://127.0.0.1:{server.server_port}"
        server.histories = {}
        server.drop_last = server.alter_rate = server.saw_pending = False
        server.record_path = path
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        fd = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with patch.dict(os.environ, {
                "WANDB_API_KEY": _API_KEY, "WANDB_BASE_URL": server.url, "WANDB_MODE": "online",
                "WANDB_DIR": str(scratch), "WANDB_SILENT": "true",
            }):
                ray.init(
                    address="local", num_cpus=3, num_gpus=0, object_store_memory=100 * 1024 * 1024,
                    include_dashboard=False, _temp_dir=f"/proc/{os.getpid()}/fd/{fd}/ray",
                )
                parent, warm_provenance = publish_warm_source(config, scratch)
                config = config.copy().environment(env_config={"warm_source": str(parent)})
                config.algo_class = RollbackPPO
                tracker = CorrectionWandbCallback(
                    entity=_ENTITY, project=_PROJECT, name=_NAME, timeout=25,
                    settings=wandb.Settings(base_url=server.url, mode="online", console="off",
                                            init_timeout=10, x_disable_stats=True, x_disable_meta=True),
                )
                pins = {"ray": "fixture-pin"}
                error = expect_refusal(
                    lambda: fit_correction_run(
                        config.copy().debugging(seed=None), run_config=run_config,
                        time_budget_s=_TIME_BUDGET_S, record_path=path, tracker=tracker, loom_source_revision="fixture-source",
                        pinned_dependency_revisions=pins,
                    ),
                    TrainingRunRecordError,
                )
                assert "explicit integer seed" in error and not path.exists()
                result = fit_correction_run(
                    config, run_config=run_config, time_budget_s=_TIME_BUDGET_S,
                    record_path=path, tracker=tracker,
                    loom_source_revision="fixture-source", pinned_dependency_revisions=pins,
                )
                initial, surviving = tracker.receipt.history
                assert (initial.first_iteration, initial.last_iteration) == (1, 2)
                assert (surviving.first_iteration, surviving.last_iteration) == (3, 4)
                rows = server.histories[surviving.run_id]
                assert sorted(server.histories[initial.run_id]) == [1, 2, 3]
                assert sorted(rows) == [3, 4] and tracker.history_rows == 4
                assert server.saw_pending
                check_metrics(result, rows, config)
                trial = SimpleNamespace(trial_id=result.metrics["trial_id"])
                receipt = tracker.receipt
                check_finished_restore(rows, path, tracker, trial, scratch / _NAME)
                check_budget_stop(config, result.metrics[DIAGNOSTICS], server, scratch, pins)
                server.alter_rate = True
                error = expect_refusal(lambda: tracker.on_experiment_end([trial]), CorrectionTrackerDeliveryError)
                assert "diagnostics differ for training iteration 4" in error, error
                server.alter_rate = False
                server.drop_last = True
                error = expect_refusal(
                    lambda: tracker.on_experiment_end([trial]),
                    CorrectionTrackerDeliveryError,
                )
                assert "expected 2 history rows, read 1" in error, error
                server.shutdown()
                server.server_close()
                tracker.timeout = 10
                assert "W&B history could not be confirmed" in expect_refusal(
                    lambda: tracker.on_experiment_end([trial]),
                    CorrectionTrackerDeliveryError,
                )
        finally:
            ray.shutdown()
            os.close(fd)
            server.shutdown()
            worker.join()

    record = TrainingRunRecord.read(path)
    assert record.run_name == _NAME and record.tracker_project == _PROJECT
    assert record.environment_fingerprint == binding.environment_fingerprint.hex()
    assert record.corpus_manifest_digests == {
        manifest.split.value: manifest.digest for manifest in CorrectionCorpus.open(directory).manifests
    }
    assert record.run_seed == 17 and record.recipe["num_epochs"] == 2
    assert record.loom_source_revision == "fixture-source"
    assert record.pinned_dependency_revisions == {"ray": "fixture-pin"}
    assert record.resources["bundles"] == config.algo_class.default_resource_request(config.to_dict()).bundles
    assert record.tracker_receipt == receipt
    first, last = record.checkpoint_lineage
    assert [first.training_iteration, last.training_iteration] == [2, 4]
    assert first.provenance.chain[1:] == warm_provenance.chain
    assert last.provenance.chain[1:] == first.provenance.chain
    assert all(Path(entry.checkpoint).is_dir() for entry in record.checkpoint_lineage)
    pending = scratch / "pending.json"
    replace(record, tracker_receipt=None).write(pending)
    assert "no verified tracker receipt" in expect_refusal(
        lambda: TrainingRunRecord.read(pending), TrainingRunRecordError,
    )
    callback = _TrainingRunRecordCallback(pending, tracker, blobs, _CriterionStopCapture())
    complete = SimpleNamespace(trial_id="complete", status=Trial.TERMINATED, **{_CRITERION_STOP: 4})
    assert "no verified tracker receipt" in expect_refusal(
        lambda: callback.on_experiment_end(trials=[complete]),
        TrainingRunRecordError,
    )
    assert json.loads(pending.read_bytes())["tracker_receipt"] is None
    with patch.object(callback, "_verified", side_effect=OSError("fixture append failure")):
        assert "append failure" in expect_refusal(
            lambda: callback.on_checkpoint(
                trial=SimpleNamespace(last_result={"training_iteration": 4}), checkpoint=None,
            ), OSError,
        )
    assert "checkpoint append failed" in expect_refusal(
        lambda: callback.on_experiment_end(trials=[]), TrainingRunRecordError,
    )
    assert "lineage is out of order" in expect_refusal(
        lambda: replace(record, checkpoint_lineage=(last, first)).canonical_bytes(),
        TrainingRunRecordError,
    )
    shortened = replace(last, provenance=replace(last.provenance, chain=last.provenance.chain[:-1]))
    assert "lineage is out of order" in expect_refusal(
        lambda: replace(record, checkpoint_lineage=(first, shortened)).canonical_bytes(),
        TrainingRunRecordError,
    )
    if bundle_tool is not None:
        check_bundle(record, path, scratch, bundle_tool)
    assert path.read_bytes() == codec.canonical_bytes(json.loads(path.read_bytes()))
