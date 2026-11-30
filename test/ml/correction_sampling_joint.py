"""Exercise correction sampling and two CPU PPO learners on the pinned fork."""

from itertools import count
import os
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == "__main__":
    site = str(Path(sys.argv[1]).resolve(strict=True))
    sys.path[:0] = [site, str(Path(__file__).resolve().parent)]
    os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:2])

import gymnasium as gym
import numpy as np
import ray
import torch
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.core import COMPONENT_RL_MODULE, DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.spaces.ragged import RaggedBatch
from ray.train._internal.storage import StorageContext
from ray.tune.registry import register_env

from correction_actor_joint import actor_cases
from loomml._core import correction as native
from loomml.env.correction import ACTION_SPACE, OBSERVATION_SPACE, ROOT_SHA256
from loomml.rllib.correction.distribution import CANDIDATE_SET, CorrectionActionDistribution
from loomml.rllib.correction.module import CorrectionRLModule
from loomml.rllib.correction.runner import CorrectionEnvRunner, CorrectionPPO, CorrectionPPOConfig


class BufferEnv(gym.Env):
    """Supply native-width observations as views invalidated by reset or step."""

    observation_space = OBSERVATION_SPACE
    action_space = ACTION_SPACE

    def __init__(self, config):
        super().__init__()

    def reset(self, *, seed=None, options=None):
        self.episode_id = next(self.episode_ids)
        self.rows = actor_cases()[self.episode_id % 2]
        self.rows["node_fan_in"][-1] = 0
        self.views = {name: column.view() for name, column in self.rows.items()}
        for view in self.views.values():
            view.setflags(write=False)
        self.t = 0
        return self.views, {ROOT_SHA256: self.episode_id}

    def step(self, action):
        anchor, value = action
        assert native.candidate_set(self.views, int(anchor))["supported"][value]
        self.t += 1
        self.rows["global"][0] = self.t
        self.rows["node_fan_in"][-1] = self.t
        terminated = self.t == 2 + self.episode_id % 2
        if terminated and self.episode_id == 0:
            raise native.OwnerInternalError("test repair-tail failure")
        return self.views, float(self.t), terminated, False, {}


class Audit(RLlibCallback):
    def __init__(self):
        self.episode_ids = count()
        self.started = set()
        self.finished = set()

    def on_environment_created(self, *, env, **kwargs):
        # Exercise Loom's copy with Gymnasium's defensive copy disabled.
        env.copy = False
        for sub_env in env.envs:
            sub_env.unwrapped.episode_ids = self.episode_ids

    def on_episode_start(self, *, episode, **kwargs):
        self.started.add(episode.get_infos(0)[ROOT_SHA256])

    def on_episode_end(self, *, episode, **kwargs):
        self.finished.add(episode.get_infos(0)[ROOT_SHA256])


class CpuMaskProbe(CorrectionEnvRunner):
    def __init__(self, **kwargs):
        os.environ["CUDA_VISIBLE_DEVICES"] = "invalid-device"
        super().__init__(**kwargs)


class ActorWithTestValues(CorrectionRLModule, ValueFunctionAPI):
    def compute_values(self, batch, embeddings=None):
        return 10 * (1 + batch[Columns.OBS]["global"][:, 0])

    def _forward_train(self, batch, **kwargs):
        behavior = CorrectionActionDistribution.from_logits(batch[Columns.ACTION_DIST_INPUTS])
        torch.testing.assert_close(
            behavior.logp(batch[Columns.ACTIONS]).float(), batch[Columns.ACTION_LOGP]
        )
        with patch.object(
            native, "candidate_set", side_effect=AssertionError("learner read native support")
        ):
            return super()._forward_train(batch, **kwargs)


def expect_refusal(call):
    try:
        call()
    except ValueError as error:
        return str(error)
    raise AssertionError("expected a refusal")


def check_seal(config):
    gpu_config = config.copy().learners(num_gpus_per_learner=1)
    assert "seal correction sampling" in expect_refusal(
        lambda: CorrectionPPO.default_resource_request(gpu_config)
    )
    assert "seal correction sampling" in expect_refusal(config.build_learner_group)
    curriculum = {"stage": 0}
    config.seal_sampling(
        corpus_digest="ab" * 32,
        curriculum=curriculum,
        environment_fingerprint=b"f" * 32,
    )
    curriculum["stage"] = 1
    assert config.sampling_seal.curriculum == {"stage": 0}
    gpu_config = config.copy().learners(num_gpus_per_learner=1)
    bundles = CorrectionPPO.default_resource_request(gpu_config).bundles
    assert sum(bundle.get("GPU", 0) for bundle in bundles) == 2


def sample_and_check_runner(runner):
    assert not torch.cuda.is_available()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert torch.get_num_threads() == 2
    assert next(runner.module.parameters()).device.type == "cpu"
    episodes = runner.sample(num_timesteps=6)
    assert 0 in runner._callbacks[0].started - runner._callbacks[0].finished
    runner.get_metrics()
    return episodes


def check_batch(config, episodes):
    assert sorted(map(len, episodes)) == [2, 2, 3, 3]
    for episode in episodes:
        assert episode.is_terminated and not episode.is_truncated and episode.t_started == 0
        assert episode.get_infos(0)[ROOT_SHA256] > 0
        observations = episode.get_observations()
        np.testing.assert_array_equal(observations["global"][:, 0], np.arange(len(episode) + 1))
        assert [row[-1] for row in observations["node_fan_in"]] == list(range(len(episode) + 1))

    module = config.get_multi_rl_module_spec(spaces={
        DEFAULT_MODULE_ID: (OBSERVATION_SPACE, ACTION_SPACE)
    }).build()
    connector = config.build_learner_connector(OBSERVATION_SPACE, ACTION_SPACE, device="cpu")
    assert "terminated episodes" in expect_refusal(
        lambda: connector(rl_module=module, batch={}, episodes=[episodes[0][:1]])
    )

    with patch.object(native, "candidate_set", side_effect=AssertionError("learner rebuilt support")):
        batch = connector(rl_module=module, batch={}, episodes=episodes)[DEFAULT_MODULE_ID]
        module[DEFAULT_MODULE_ID].forward_train(batch)
    assert all(batch[Columns.LOSS_MASK])
    inputs = batch[Columns.ACTION_DIST_INPUTS]
    assert isinstance(inputs["anchor"], RaggedBatch)
    assert isinstance(inputs["value"], RaggedBatch)
    assert isinstance(inputs[CANDIDATE_SET]["features"], RaggedBatch)
    assert torch.equal(inputs["taken_anchor"], batch[Columns.ACTIONS][:, 0])
    distribution = CorrectionActionDistribution.from_logits(inputs)
    torch.testing.assert_close(
        distribution.logp(batch[Columns.ACTIONS]).float(), batch[Columns.ACTION_LOGP]
    )

    row = 0
    for episode in episodes:
        # With gamma=lambda=1 the target is the return-to-go, even with
        # nonzero predictions at the next episode's first state.
        n = len(episode)
        expected = np.asarray(episode.get_rewards())[::-1].cumsum()[::-1].copy()
        np.testing.assert_array_equal(batch[Postprocessing.VALUE_TARGETS][row:row + n], expected)
        assert batch[Columns.TERMINATEDS][row:row + n].tolist() == [False] * (n - 1) + [True]
        obs = episode.get_observations(slice(0, n))
        for t in range(n):
            anchor, value = batch[Columns.ACTIONS][row].tolist()
            recorded = episode.get_extra_model_outputs(Columns.ACTION_DIST_INPUTS, t)
            raw = {key: np.asarray(column[t]) for key, column in obs.items()}
            expected = native.candidate_set(raw, anchor)
            assert inputs["anchor"][row].dtype == inputs["value"][row].dtype == torch.float32
            assert inputs["anchor"][row].numel() == np.count_nonzero(obs["node_movable"][t] == 1)
            for factor in ("anchor", "value"):
                np.testing.assert_array_equal(inputs[factor][row], recorded[factor])
            for key, column in inputs[CANDIDATE_SET].items():
                assert column[row].numpy().dtype == expected[key].dtype
                np.testing.assert_array_equal(column[row], expected[key])
            support = expected["supported"]
            np.testing.assert_array_equal(inputs["value"][row].isneginf(), ~support)
            assert support[value]
            row += 1
    assert row == len(batch[Columns.ACTIONS])


def sample_and_stop(runner):
    callbacks = runner._callbacks[0]
    previously_started = callbacks.started.copy()
    sample = runner.sample(num_episodes=1)
    interrupted = callbacks.started - previously_started - callbacks.finished
    assert interrupted
    runner.stop()
    assert interrupted.isdisjoint(callbacks.finished)
    assert all(episode.get_infos(0)[ROOT_SHA256] not in interrupted for episode in sample)
    return sample


def main(scratch):
    # Keep Ray's scratch directory local even when the checkout path would
    # exceed the length limit for Unix socket names.
    fd = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY)
    try:
        ray.init(
            address="local",
            num_cpus=3,
            num_gpus=0,
            object_store_memory=100 * 1024 * 1024,
            include_dashboard=False,
            _temp_dir=f"/proc/{os.getpid()}/fd/{fd}/ray",
        )
        check_training(scratch)
    finally:
        ray.shutdown()
        os.close(fd)


def check_training(scratch):
    register_env("loom-correction-sampling-test", BufferEnv)
    config = (
        CorrectionPPOConfig()
        .environment("loom-correction-sampling-test")
        .env_runners(
            env_runner_cls=CpuMaskProbe, num_env_runners=1,
            num_envs_per_env_runner=2, rollout_fragment_length=3,
        )
        .learners(num_learners=2, num_cpus_per_learner=1, num_gpus_per_learner=0)
        .rl_module(rl_module_spec=RLModuleSpec(module_class=ActorWithTestValues))
        .training(train_batch_size_per_learner=6, minibatch_size=2, num_epochs=1, gamma=1.0)
        .callbacks(Audit)
    )
    check_seal(config)
    storage = StorageContext(
        storage_path=str(scratch), experiment_dir_name="correction", trial_dir_name="cpu"
    )
    algo = CorrectionPPO(config=config, storage=storage)
    try:
        group = algo.env_runner_group
        episodes, = group.foreach_env_runner(sample_and_check_runner)
        check_batch(config, episodes)

        def runner_weights():
            state, = group.foreach_env_runner(
                lambda runner: runner.get_state(components=COMPONENT_RL_MODULE)
            )
            return state[COMPONENT_RL_MODULE]

        before = runner_weights()
        for _ in range(2):
            algo.train()
            after = runner_weights()
            trained = algo.learner_group.get_weights()[DEFAULT_MODULE_ID]
            for name, weights in after.items():
                np.testing.assert_array_equal(weights, trained[name])
            assert any(
                not np.array_equal(weights, before[name])
                for name, weights in after.items()
            )
            before = after
        samples, = group.foreach_env_runner(sample_and_stop)
        assert len(samples) == 1 and samples[0].is_terminated
    finally:
        algo.stop()


if __name__ == "__main__":
    main(Path(sys.argv[2]).resolve(strict=True))
