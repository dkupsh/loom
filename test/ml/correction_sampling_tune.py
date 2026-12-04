"""Exercise Tune placement and restore from independent driver processes.

The trial trains on two learners. A learner fails after the first saved
checkpoint, which ends the trial; a fresh driver resumes it from that
checkpoint, and the resumed learners update and save matching weights.
"""

import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == "__main__":
    site = str(Path(sys.argv[1]).resolve(strict=True))
    sys.path[:0] = [site, str(Path(__file__).resolve().parent)]
    os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:2])
    from correction_sampling_tune import main

    main(Path(sys.argv[2]).resolve(strict=True), Path(sys.argv[3]).resolve(strict=True), sys.argv[4])
    raise SystemExit(0)

import ray
from ray import tune
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from correction_sampling_joint import (
    ActorWithTestValues,
    Audit,
    edit_checkpoint_file,
    expect_refusal,
    prepare_corpus,
)
from loomml.rllib.correction import sampling
from loomml.rllib.correction.runner import CorrectionPPO, CorrectionPPOConfig
from loomml.rllib.correction.training_state import CHECKPOINT_MANIFEST, require_correction_checkpoint
from loomml.rllib.correction.tuner import CorrectionTuneRestoreError, restore_correction_tuner
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus, Split


LEARNER_FAILURE = "learner failed after the saved checkpoint"


def fail_first_learner(learner):
    import torch

    if torch.distributed.get_rank() == 0:
        def fail(*args, **kwargs):
            raise RuntimeError(LEARNER_FAILURE)

        learner.before_gradient_based_update = fail


class ResumeCorrectionPPO(CorrectionPPO):
    def step(self):
        first_index, = self.episode_cursors.get_state()["next_indices"]
        if self.training_iteration == 1 and Path(self.config.env_config["interrupt"]).exists():
            self.learner_group.foreach_learner(fail_first_learner)
        result = super().step()
        next_index, = self.episode_cursors.get_state()["next_indices"]
        result.update(first_episode_index=first_index, next_episode_index=next_index)
        return result


def start(fixture, scratch):
    env_config, _, binding, _ = prepare_corpus(scratch / "tune_corpus", fixture, export_ready=True)
    blob_store = scratch / "tune_checkpoint_blobs"
    blob_store.mkdir()
    interrupt = scratch / "interrupt"
    interrupt.touch()
    config = (
        CorrectionPPOConfig()
        .environment(env_config={"interrupt": str(interrupt)})
        .env_runners(num_env_runners=1, rollout_fragment_length=1)
        .learners(num_learners=2, num_gpus_per_learner=0)
        .rl_module(rl_module_spec=RLModuleSpec(module_class=ActorWithTestValues))
        .training(train_batch_size_per_learner=4, minibatch_size=2, num_epochs=1)
        .callbacks(Audit)
        .debugging(seed=0)
        .checkpoint_provenance(blob_store=blob_store)
        .seal_sampling(corpus_directory=scratch / "tune_corpus",
                       environment_config=env_config, curriculum=binding)
    )
    result, = tune.Tuner(
        ResumeCorrectionPPO,
        param_space=config.to_dict(),
        run_config=tune.RunConfig(
            name="resume", storage_path=str(scratch), stop={"training_iteration": 2},
            checkpoint_config=tune.CheckpointConfig(checkpoint_frequency=1),
        ),
    ).fit()
    assert LEARNER_FAILURE in str(result.error), result.error
    assert result.checkpoint is not None
    assert result.metrics["first_episode_index"] == 0
    saved_index = result.metrics["next_episode_index"]
    assert saved_index > 0
    (scratch / "saved_index").write_text(str(saved_index))
    interrupt.unlink()
    print(f"Tune checkpoint saved cursor {saved_index}", flush=True)


def restore(scratch):
    return restore_correction_tuner(
        scratch / "resume", blob_store=scratch / "tune_checkpoint_blobs",
        trainable=ResumeCorrectionPPO, resume_errored=True,
    )


def refuse_invalid_corpus(scratch):
    directory = scratch / "tune_corpus"
    experiment = scratch / "resume"

    def snapshots():
        return {path.name: path.read_bytes() for path in experiment.iterdir() if path.is_file()}

    original = snapshots()
    assert any(name.startswith("experiment_state-") for name in original)
    with patch.object(tune.Tuner, "restore") as tune_restore:
        # Populate the process cache with the intact corpus.
        restore(scratch)
        tune_restore.assert_called_once()
        tune_restore.reset_mock()

        moved = directory.with_suffix(".saved")
        directory.rename(moved)
        try:
            assert "No such file" in expect_refusal(lambda: restore(scratch), CorrectionTuneRestoreError)
        finally:
            moved.rename(directory)
        assert snapshots() == original

        manifests = {path: path.read_bytes() for path in directory.glob("*.manifest.json")}
        try:
            for path, raw in manifests.items():
                manifest = codec.decode_json(raw)
                manifest["corpus_seed"] += 1
                path.write_bytes(codec.canonical_bytes(manifest))
            assert "differs from the sealed corpus digest" in expect_refusal(
                lambda: restore(scratch), CorrectionTuneRestoreError
            )
        finally:
            for path, raw in manifests.items():
                path.write_bytes(raw)
        assert snapshots() == original

        train = CorrectionCorpus.open(directory).manifest(Split.TRAIN)
        receipt = train._inputs(directory, None).location._receipt_path(train.digest)
        hidden = receipt.with_suffix(".hidden")
        receipt.rename(hidden)
        try:
            assert "loomml.train.verify_starts" in expect_refusal(
                lambda: restore(scratch), CorrectionTuneRestoreError
            )
        finally:
            hidden.rename(receipt)
        assert snapshots() == original
        checkpoint, = experiment.glob("*/checkpoint_*")
        manifest_file = checkpoint / CHECKPOINT_MANIFEST
        manifest = codec.decode_json(manifest_file.read_bytes())
        unanchored = codec.canonical_bytes({**manifest, "parent_checkpoint_identity": "0" * 64})
        with edit_checkpoint_file(manifest_file, unanchored):
            assert "cannot verify correction checkpoint" in expect_refusal(
                lambda: restore(scratch), CorrectionTuneRestoreError
            )
        # A run saved before the recipe recorded its sampling mode would
        # resume under the current default.
        state_file, = experiment.glob("experiment_state-*.json")
        state = json.loads(original[state_file.name])
        for trial in state["trial_data"]:
            trial_state = json.loads(trial[0])
            del trial_state["config"]["continuous_sampling"]
            trial[0] = json.dumps(trial_state)
        state_file.write_text(json.dumps(state))
        try:
            assert "predates its recorded sampling mode" in expect_refusal(
                lambda: restore(scratch), CorrectionTuneRestoreError
            )
        finally:
            state_file.write_bytes(original[state_file.name])
        tune_restore.assert_not_called()
        assert snapshots() == original
    print("Tune refused corpus changes, an unpublished checkpoint identity, and an unrecorded "
          "sampling mode", flush=True)


def resume(scratch):
    assert not sampling._sealed_curricula
    result, = restore(scratch).fit()
    # The resumed trial checkpoints after its update, which refuses learners
    # whose weights differ.
    assert result.error is None, result.error
    # An unset start directory is sealed as the resolved corpus directory.
    with require_correction_checkpoint(result.checkpoint.path, result.checkpoint.filesystem,
                                       config=result.config) as verified:
        saved = verified.saved_config
    assert saved["_sampling_start_directory"] == str((scratch / "tune_corpus").resolve(strict=True))
    assert result.metrics["training_iteration"] == 2
    saved_index = int((scratch / "saved_index").read_text())
    assert result.metrics["first_episode_index"] == saved_index
    assert result.metrics["next_episode_index"] > saved_index
    assert result.metrics["correction_sampling_identity"] == sampling.sampling_identity_metadata(
        result.config["_sampling_seal"]
    )
    print(f"Fresh Tune driver resumed cursor {saved_index}", flush=True)


def main(fixture, scratch, mode):
    if mode == "refuse":
        refuse_invalid_corpus(scratch)
        return
    fd = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY)
    try:
        ray.init(address="local", num_cpus=5, num_gpus=0, object_store_memory=100 * 1024 * 1024,
                 include_dashboard=False, _temp_dir=f"/proc/{os.getpid()}/fd/{fd}/ray-{mode}")
        if mode == "start":
            start(fixture, scratch)
        elif mode == "resume":
            resume(scratch)
        else:
            raise ValueError(mode)
    finally:
        ray.shutdown()
        os.close(fd)
