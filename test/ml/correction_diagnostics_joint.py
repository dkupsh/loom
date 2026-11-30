"""Exercise correction diagnostics through Tune and a loopback W&B server."""

from dataclasses import replace
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

if __name__ == "__main__":
    sys.path[:0] = [str(Path(sys.argv[1]).resolve()), str(Path(__file__).resolve().parent)]
    os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:2])
    from correction_diagnostics_joint import main

    main(*(Path(argument).resolve(strict=True) for argument in sys.argv[2:]))
    raise SystemExit(0)

import ray
from ray import tune
import torch
import wandb

from correction_sampling_joint import expect_refusal, prepare_corpus
from loomml._core import correction as native
from loomml.rllib.correction.diagnostics import DIAGNOSTICS, EXACT_OBJECTIVES
from loomml.rllib.correction.distribution import CorrectionActionDistribution, action_inputs
from loomml.rllib.correction.gradient_channels import OUTCOME_CHANNELS
from loomml.rllib.correction.runner import CorrectionPPOConfig
from loomml.rllib.correction.run_record import TrainingRunRecord
from loomml.rllib.correction.tracking import CorrectionTrackerDeliveryError, CorrectionWandbCallback
from loomml.rllib.correction.tuner import fit_correction_run
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus


_ENTITY = "fixture"
_PROJECT = "correction"
_NAME = "Reduced correction fixture"
_API_KEY = "a" * 40


class TrackerHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/sdk/otel/v1/metrics":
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
        visible = [row for _, row in sorted(rows.items())]
        if self.server.drop_last:
            visible = visible[:-1]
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
    assert rows[2][f"{DIAGNOSTICS}/{EXACT_OBJECTIVES}"] == diagnostics[EXACT_OBJECTIVES]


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


def main(fixture, scratch):
    check_supported_margins()
    directory = scratch / "corpus"
    env, _, binding, _ = prepare_corpus(directory, fixture)
    config = (
        CorrectionPPOConfig()
        .env_runners(num_env_runners=1, rollout_fragment_length=1)
        .learners(num_learners=0, num_gpus_per_learner=0)
        .training(train_batch_size_per_learner=4, minibatch_size=3, num_epochs=2)
        .debugging(seed=17)
        .seal_sampling(corpus_directory=directory, environment_config=env, curriculum=binding)
    )
    run_config = tune.RunConfig(
        name=_NAME, storage_path=str(scratch), stop={"training_iteration": 2}, verbose=0,
        checkpoint_config=tune.CheckpointConfig(checkpoint_frequency=1),
    )
    path = scratch / "training-run.json"
    with ThreadingHTTPServer(("127.0.0.1", 0), TrackerHandler) as server:
        server.url = f"http://127.0.0.1:{server.server_port}"
        server.histories, server.drop_last = {}, False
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
                tracker = CorrectionWandbCallback(
                    entity=_ENTITY, project=_PROJECT, name=_NAME, timeout=25,
                    settings=wandb.Settings(base_url=server.url, mode="online", console="off",
                                            init_timeout=10, x_disable_stats=True, x_disable_meta=True),
                )
                result = fit_correction_run(
                    config, run_config=run_config, record_path=path, tracker=tracker,
                    loom_source_revision="fixture-source", pinned_dependency_revisions={"ray": "fixture-pin"},
                )
                run, = server.histories
                rows = server.histories[run]
                assert sorted(rows) == [1, 2] and tracker.history_rows == 2
                check_metrics(result, rows, config)
                server.drop_last = True
                error = expect_refusal(
                    lambda: tracker.on_experiment_end([SimpleNamespace(trial_id=run)]),
                    CorrectionTrackerDeliveryError,
                )
                assert "expected 2 history rows, read 1" in error, error
                server.shutdown()
                server.server_close()
                tracker.timeout = 10
                assert "W&B history could not be confirmed" in expect_refusal(
                    lambda: tracker.on_experiment_end([SimpleNamespace(trial_id=run)]),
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
    assert [entry["training_iteration"] for entry in record.checkpoint_lineage] == [1, 2]
    assert all(Path(entry["checkpoint"]).is_dir() for entry in record.checkpoint_lineage)
    bundle = native.ArtifactRootReference("loom.pnr.correction_policy", (1, 0), b"x" * 32)
    replace(record, exported_bundle_roots=(bundle,)).write(path)
    assert path.read_bytes() == codec.canonical_bytes(json.loads(path.read_bytes()))
    assert TrainingRunRecord.read(path).exported_bundle_roots == (bundle,)
