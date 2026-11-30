"""Exercise Tune placement and restore from independent driver processes."""

import os
from pathlib import Path
import sys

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

from correction_sampling_joint import ActorWithTestValues, Audit, prepare_corpus
from loomml.rllib.correction import sampling
from loomml.rllib.correction.runner import CorrectionPPO, CorrectionPPOConfig


class ResumeCorrectionPPO(CorrectionPPO):
    def step(self):
        first_index, = self.episode_cursors.get_state()["next_indices"]
        if self.training_iteration == 1 and Path(self.config.env_config["interrupt"]).exists():
            raise RuntimeError("interrupt after the saved checkpoint")
        result = super().step()
        next_index, = self.episode_cursors.get_state()["next_indices"]
        result.update(first_episode_index=first_index, next_episode_index=next_index)
        return result


def start(fixture, scratch):
    env_config, _, binding, roots = prepare_corpus(scratch / "tune_corpus", fixture)
    interrupt = scratch / "interrupt"
    interrupt.touch()
    config = (
        CorrectionPPOConfig()
        .environment(env_config={"test_roots": [root.hex() for root in roots],
                                 "interrupt": str(interrupt)})
        .env_runners(num_env_runners=1, rollout_fragment_length=1)
        .learners(num_learners=0, num_gpus_per_learner=0)
        .rl_module(rl_module_spec=RLModuleSpec(module_class=ActorWithTestValues))
        .training(train_batch_size_per_learner=4, minibatch_size=2, num_epochs=1)
        .callbacks(Audit)
        .debugging(seed=0)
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
    assert "interrupt after the saved checkpoint" in str(result.error), result.error
    assert result.checkpoint is not None
    assert result.metrics["first_episode_index"] == 0
    saved_index = result.metrics["next_episode_index"]
    assert saved_index > 0
    (scratch / "saved_index").write_text(str(saved_index))
    interrupt.unlink()
    print(f"Tune checkpoint saved cursor {saved_index}", flush=True)


def resume(scratch):
    assert not sampling._verified_sources
    result, = tune.Tuner.restore(
        str(scratch / "resume"), trainable=ResumeCorrectionPPO, resume_errored=True,
    ).fit()
    assert result.error is None, result.error
    assert (
        result.config["_sampling_seal"], result.config["_sampling_corpus_directory"]
    ) in sampling._verified_sources
    assert result.metrics["training_iteration"] == 2
    saved_index = int((scratch / "saved_index").read_text())
    assert result.metrics["first_episode_index"] == saved_index
    assert result.metrics["next_episode_index"] > saved_index
    assert result.metrics["correction_sampling_identity"] == sampling.sampling_identity_metadata(
        result.config["_sampling_seal"]
    )
    print(f"Fresh Tune driver resumed cursor {saved_index}", flush=True)


def main(fixture, scratch, mode):
    fd = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY)
    try:
        ray.init(address="local", num_cpus=3, num_gpus=0, object_store_memory=100 * 1024 * 1024,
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
