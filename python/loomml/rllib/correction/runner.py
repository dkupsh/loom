"""CPU sampling and whole-episode PPO configuration for correction."""

import os
from copy import deepcopy

import ray
from gymnasium.vector import VectorObservationWrapper
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.connectors.learner import (
    AddColumnsFromEpisodesToTrainBatch,
    AddObservationsFromEpisodesToBatch,
    BatchIndividualItems,
    GeneralAdvantageEstimation,
    NumpyToTensor,
)
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner

from .connectors import (
    PadPPOEpoch,
    WholeEpisodeLearnerGroup,
    WholeEpisodeLossMask,
    WholeEpisodePPOTorchLearner,
    require_complete_episodes,
)
from .cursors import COMPONENT_EPISODE_CURSORS, _CURSOR_HANDLE, CorrectionEpisodeCursors
from .module import CorrectionRLModule
from .sampling import SealedCorrectionEnv, _ENVIRONMENT_INPUTS, _SamplingSeal, require_sampling_seal


def _require_separate_validation(config):
    if (
        config.evaluation_num_env_runners
        or config.evaluation_interval
        or config.num_offline_eval_runners
        or config.offline_evaluation_interval is not None
    ):
        raise ValueError("correction evaluation uses the separate Validation path")


class _CopyObservations(VectorObservationWrapper):
    def observations(self, observations):
        # Copy at the Gym boundary, before RLlib inserts its reset and transition
        # observations into episodes. Native buffers can be overwritten in place.
        return deepcopy(observations)


class CorrectionEnvRunner(SingleAgentEnvRunner):
    """Sample correction trajectories in a CPU-only Ray actor."""

    def __init__(self, *, config, **kwargs):
        if config.num_envs_per_env_runner != 1:
            raise ValueError("correction sampling requires one environment per runner")
        seal = require_sampling_seal(config)
        if not ray.is_initialized() or ray.get_runtime_context().get_actor_id() is None:
            raise ValueError("correction sampling requires a separate Ray actor")
        if config.num_gpus_per_env_runner != 0:
            raise ValueError("correction env runners require zero GPUs")
        # The fork can leave inherited visibility unchanged for zero-device
        # actors. Set it here in the isolated process before module creation.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        self._episode_cursors = config.env_config[_CURSOR_HANDLE]
        self._environment_view, self._corpus = seal.adopt_environment()
        super().__init__(config=config.copy(), **kwargs)

    def make_env(self):
        if self.config.num_envs_per_env_runner != 1:
            raise ValueError("correction sampling requires one environment per runner")
        self.config.env_config[_ENVIRONMENT_INPUTS] = (
            self._environment_view, self._corpus, self._episode_cursors
        )
        try:
            super().make_env()
        finally:
            del self.config.env_config[_ENVIRONMENT_INPUTS]
        self.env = _CopyObservations(self.env)

    @property
    def next_episode(self):
        """The native episode cursor, available to runner callbacks."""
        return self.env.unwrapped.envs[0].unwrapped.next_episode

    def sample(
        self,
        *,
        num_timesteps=None,
        num_episodes=None,
        explore=None,
        random_actions=False,
        force_reset=False,
    ):
        if random_actions or (num_timesteps is not None and num_episodes is not None):
            raise ValueError("correction sampling requires policy actions and one sampling quota")
        if num_episodes is not None:
            episodes = super().sample(num_episodes=num_episodes, explore=explore)
            require_complete_episodes(episodes)
            return episodes

        minimum = (
            num_timesteps
            if num_timesteps is not None
            else self.config.get_rollout_fragment_length(self.worker_index)
        )
        # A timestep quota on the base runner would cut in-progress episodes.
        episodes, rows = [], 0
        while rows < minimum:
            complete = super().sample(explore=explore, force_reset=force_reset)
            require_complete_episodes(complete)
            episodes.extend(complete)
            rows += sum(map(len, complete))
        return episodes


class CorrectionPPO(PPO):
    @classmethod
    def get_default_config(cls):
        return CorrectionPPOConfig(algo_class=cls)

    def setup(self, config):
        self.episode_cursors = CorrectionEpisodeCursors(
            self.config.seed or 0, self.config.num_env_runners
        )
        # RLlib captures this config in the EnvRunnerGroup's constructor
        # arguments. Keep the handle out of the algorithm checkpoint config.
        self.config.env_config[_CURSOR_HANDLE] = self.episode_cursors.handle
        try:
            super().setup(config)
        except BaseException:
            self.episode_cursors.close()
            raise
        finally:
            del self.config.env_config[_CURSOR_HANDLE]

    def get_checkpointable_components(self):
        return [
            (COMPONENT_EPISODE_CURSORS, self.episode_cursors),
            *super().get_checkpointable_components(),
        ]

    def get_state(self, components=None, *, not_components=None, **kwargs):
        state = super().get_state(components, not_components=not_components, **kwargs)
        if self._check_component(COMPONENT_EPISODE_CURSORS, components, not_components):
            state[COMPONENT_EPISODE_CURSORS] = self.episode_cursors.get_state()
        return state

    def set_state(self, state):
        if COMPONENT_EPISODE_CURSORS in state:
            self.episode_cursors.set_state(state[COMPONENT_EPISODE_CURSORS])
        super().set_state(state)

    def restore_env_runners(self, env_runner_group):
        if (
            env_runner_group is not None
            and env_runner_group.num_healthy_remote_workers()
            != env_runner_group.num_remote_env_runners()
        ):
            self.episode_cursors.require_available()
        return super().restore_env_runners(env_runner_group)

    def training_step(self):
        self.episode_cursors.require_available()
        try:
            super().training_step()
        finally:
            # RLlib can treat a runner failure during sampling as a missing
            # batch. The shared cursor is the authority on whether to proceed.
            self.episode_cursors.require_available()

    def _before_evaluate(self):
        raise ValueError("correction evaluation uses the separate Validation path")

    def cleanup(self):
        try:
            super().cleanup()
        finally:
            self.episode_cursors.close()


class CorrectionPPOConfig(PPOConfig):
    """Wire correction sampling into RLlib before building the Tune trial."""

    artificial_rows_per_chunk = 0

    def __init__(self, algo_class=None):
        super().__init__(algo_class=algo_class or CorrectionPPO)
        self._sampling_seal = None
        self.environment(
            SealedCorrectionEnv,
            disable_env_checking=True,
            clip_actions=False,
            normalize_actions=False,
        )
        self.env_runners(
            env_runner_cls=CorrectionEnvRunner,
            create_local_env_runner=False,
            num_envs_per_env_runner=1,
            num_gpus_per_env_runner=0,
            gym_env_vectorize_mode="sync",
            batch_mode="complete_episodes",
            rollout_fragment_length=64,
        )
        self.learners(add_default_connectors_to_learner_pipeline=False)
        self.fault_tolerance(restart_failed_sub_environments=True)
        self.rl_module(rl_module_spec=RLModuleSpec(module_class=CorrectionRLModule))

    @property
    def sampling_seal(self):
        return self._sampling_seal

    def seal_sampling(self, *, corpus_directory, environment_config, curriculum):
        """Adopt the corpus and bind the prepared curriculum before requesting resources."""
        if self.sampling_seal is not None:
            raise ValueError("correction sampling inputs are already sealed")
        self._sampling_seal = _SamplingSeal(
            corpus_directory=corpus_directory,
            environment_config=environment_config,
            curriculum=curriculum,
        )
        return self

    def get_default_learner_class(self):
        return WholeEpisodePPOTorchLearner

    def validate(self):
        seal = require_sampling_seal(self)
        _require_separate_validation(self)
        if self.evaluation_config:
            _require_separate_validation(self.get_evaluation_config_object())
        if self.num_envs_per_env_runner != 1:
            raise ValueError("correction sampling requires one environment per runner")
        super().validate()
        seal.adopt_environment()
        if self.in_evaluation:
            return
        if (
            self.env_runner_cls is None
            or not issubclass(self.env_runner_cls, CorrectionEnvRunner)
            or self.create_local_env_runner
            or self.num_env_runners < 1
            or self.num_gpus_per_env_runner != 0
            or self.gym_env_vectorize_mode != "sync"
            or self.batch_mode != "complete_episodes"
            or not self.restart_failed_sub_environments
        ):
            raise ValueError("correction PPO requires complete-episode CPU env runners")
        if (
            not self.enable_rl_module_and_learner
            or not self.enable_env_runner_and_connector_v2
            or self.is_multi_agent
            or not self.use_gae
            or self.add_default_connectors_to_learner_pipeline
            or self.num_aggregator_actors_per_learner
            or not issubclass(self.learner_class, WholeEpisodePPOTorchLearner)
        ):
            raise ValueError("correction PPO requires its single-agent whole-episode pipeline")

    def build_learner_group(
        self, *, env=None, spaces=None, rl_module_spec=None, placement_group=None
    ):
        require_sampling_seal(self)
        if rl_module_spec is None:
            rl_module_spec = self.get_multi_rl_module_spec(env=env, spaces=spaces)
        return WholeEpisodeLearnerGroup(
            config=self, module_spec=rl_module_spec, placement_group=placement_group
        )

    def build_learner(self, **kwargs):
        require_sampling_seal(self).adopt_environment()
        return super().build_learner(**kwargs)

    def build_learner_connector(self, input_observation_space, input_action_space, device=None):
        pipeline = super().build_learner_connector(
            input_observation_space, input_action_space, device=device
        )
        pipeline.prepend(WholeEpisodeLossMask())
        pipeline.append(AddObservationsFromEpisodesToBatch(as_learner_connector=True))
        pipeline.append(AddColumnsFromEpisodesToTrainBatch())
        pipeline.append(BatchIndividualItems(multi_agent=False))
        pipeline.append(NumpyToTensor(as_learner_connector=True, device=device))
        # The fork's terminal flag gates both the bootstrap and the recurrence.
        # A real terminal transition needs no extra row for either calculation.
        pipeline.append(GeneralAdvantageEstimation(gamma=self.gamma, lambda_=self.lambda_))
        pipeline.append(PadPPOEpoch(minibatch_size=self.minibatch_size))
        return pipeline
