"""CPU sampling and whole-episode PPO configuration for correction."""

import os
from copy import deepcopy
from pathlib import Path
import pickle

import pyarrow.fs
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
from ray.rllib.core import COMPONENT_METRICS_LOGGER
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner
from ray.rllib.utils import force_list
from ray.rllib.utils.from_config import NotProvided
from ray.rllib.utils.metrics import ENV_RUNNER_SAMPLING_TIMER, LEARNER_UPDATE_TIMER, TIMERS
from ray.tune.result import STDERR_FILE, STDOUT_FILE, TRIAL_INFO

from .connectors import (
    PadPPOEpoch,
    WholeEpisodeLearnerGroup,
    WholeEpisodeLossMask,
    require_complete_episodes,
    whole_episode_ppo_loss,
)
from .cursors import COMPONENT_EPISODE_CURSORS, CorrectionEpisodeCursors
from .curriculum import CorrectionCurriculum
from .curriculum_callbacks import (
    COMPONENT_CURRICULUM,
    CorrectionCurriculumCallbacks,
    CorrectionCurriculumState,
)
from .diagnostics import AddCorrectionDiagnosticGroups, CorrectionDiagnosticsCallbacks
from .learner import (
    PPO_LOSS_WEIGHTING,
    _KL_COEFFICIENT_FLOOR,
    CorrectionPPOTorchLearner,
    validate_training_inputs,
)
from .module import CorrectionRLModule
from .outcome_targets import (
    OUTCOME_PRIORS,
    AddCorrectionOutcomeTargets,
    outcome_priors_from_manifest,
)
from .sampling import (
    SealedCorrectionEnv,
    TrainRunnerInputs,
    _environment_inputs,
    adopt_sampling_source,
    require_matching_sampling_identity,
    require_sampling_curriculum,
    require_sampling_identity,
    require_sampling_source,
    sampling_identity_metadata,
    seal_sampling,
)


def _require_separate_validation(config):
    if (
        config.evaluation_num_env_runners
        or config.evaluation_interval
        or config.num_offline_eval_runners
        or config.offline_evaluation_interval is not None
    ):
        raise ValueError("correction evaluation uses the separate Validation path")


_CORRECTION_CALLBACKS = (CorrectionCurriculumCallbacks, CorrectionDiagnosticsCallbacks)


def _correction_callbacks(callbacks):
    return [
        *_CORRECTION_CALLBACKS,
        *(cls for cls in force_list(callbacks) if cls not in _CORRECTION_CALLBACKS),
    ]


def _require_sampling_checkpoint(path, filesystem):
    path = os.fspath(path)
    if filesystem is None:
        filesystem, path = pyarrow.fs.FileSystem.from_uri(path)
    for name, cls in (
        (COMPONENT_EPISODE_CURSORS, CorrectionEpisodeCursors),
        (COMPONENT_CURRICULUM, CorrectionCurriculumState),
    ):
        state = Path(path) / name / cls.STATE_FILE_NAME
        candidates = [str(state.with_suffix(suffix)) for suffix in (".pkl", ".msgpack")]
        if not any(info.is_file for info in filesystem.get_file_info(candidates)):
            raise ValueError(f"full correction checkpoint requires {name} state")
    return path, filesystem


class _CopyObservations(VectorObservationWrapper):
    def observations(self, observations):
        # Copy at the Gym boundary, before RLlib inserts its reset and transition
        # observations into episodes. Native buffers can be overwritten in place.
        return deepcopy(observations)


class CorrectionEnvRunner(SingleAgentEnvRunner):
    """Sample correction trajectories in a CPU-only Ray actor."""

    def __init__(self, *, config, env_creator=None, **kwargs):
        if config.in_evaluation:
            raise ValueError("correction evaluation uses the separate Validation path")
        if config.num_envs_per_env_runner != 1:
            raise ValueError("correction sampling requires one environment per runner")
        identity = require_sampling_identity(config)
        if type(env_creator) is not TrainRunnerInputs or env_creator.identity != identity:
            raise ValueError("correction sampling requires verified Train runner inputs")
        if not ray.is_initialized() or ray.get_runtime_context().get_actor_id() is None:
            raise ValueError("correction sampling requires a separate Ray actor")
        if config.num_gpus_per_env_runner != 0:
            raise ValueError("correction env runners require zero GPUs")
        # The fork can leave inherited visibility unchanged for zero-device
        # actors. Set it here in the isolated process before module creation.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        self._episode_cursors = env_creator.cursor_handle
        self._environment_view, self._corpus, manifest = adopt_sampling_source(
            identity, env_creator.corpus_directory
        )
        self.curriculum = CorrectionCurriculum(manifest)
        super().__init__(config=config.copy(), **kwargs)

    def make_env(self):
        if self.config.num_envs_per_env_runner != 1:
            raise ValueError("correction sampling requires one environment per runner")
        # Gym constructs the sole synchronous environment in this call.
        token = _environment_inputs.set((
            self._environment_view, self._corpus, self._episode_cursors
        ))
        try:
            super().make_env()
        finally:
            _environment_inputs.reset(token)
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

    @classmethod
    def default_resource_request(cls, config):
        config = cls.get_default_config().update_from_dict(config)
        require_sampling_source(config)
        return super().default_resource_request(config)

    def setup(self, config):
        self.curriculum = require_sampling_curriculum(self.config)
        directory = self.config.sampling_corpus_directory
        self.episode_cursors = CorrectionEpisodeCursors(
            self.config.seed or 0, self.config.num_env_runners
        )
        self.curriculum_state = CorrectionCurriculumState(
            self.config.sampling_seal, self.config.num_env_runners, cursors=self.episode_cursors
        )
        # RLlib passes the creator only to the training runner group. The
        # live cursor handle never enters the config.
        self.env_creator = TrainRunnerInputs(
            self.config.sampling_seal, directory, self.episode_cursors.handle
        )
        try:
            super().setup(config)
            self.learner_group.check_cursor_available = self.episode_cursors.availability_check()
            self._configure_diagnostic_timers()
        except BaseException:
            self.episode_cursors.close()
            raise

    @classmethod
    def from_checkpoint(cls, path, filesystem=None, **kwargs):
        if not isinstance(path, (str, os.PathLike)):
            with path.as_directory() as directory:
                return cls.from_checkpoint(directory, **kwargs)
        if kwargs.get("component") is None:
            path, filesystem = _require_sampling_checkpoint(path, filesystem)
        return super().from_checkpoint(path, filesystem=filesystem, **kwargs)

    def restore_from_path(self, path, *, component=None, filesystem=None, **kwargs):
        if component is None:
            path, filesystem = _require_sampling_checkpoint(path, filesystem)
            ctor_file = Path(path) / self.CLASS_AND_CTOR_ARGS_FILE_NAME
            with filesystem.open_input_stream(ctor_file.as_posix()) as stream:
                (saved_config,), _ = pickle.load(stream)["ctor_args_and_kwargs"]
            require_matching_sampling_identity(
                self.config.sampling_seal, saved_config.get("_sampling_seal")
            )
            if saved_config.get("num_env_runners") != self.config.num_env_runners:
                raise ValueError("checkpoint correction logical runner slots differ from the run")
        else:
            kwargs["component"] = component
        return super().restore_from_path(path, filesystem=filesystem, **kwargs)

    def save_to_path(self, *args, **kwargs):
        with self.episode_cursors.checkpoint_snapshot():
            return super().save_to_path(*args, **kwargs)

    def get_checkpointable_components(self):
        return [
            (COMPONENT_CURRICULUM, self.curriculum_state),
            (COMPONENT_EPISODE_CURSORS, self.episode_cursors),
            *super().get_checkpointable_components(),
        ]

    def get_state(self, components=None, *, not_components=None, **kwargs):
        state = super().get_state(components, not_components=not_components, **kwargs)
        curriculum = self._check_component(COMPONENT_CURRICULUM, components, not_components)
        cursors = self._check_component(COMPONENT_EPISODE_CURSORS, components, not_components)
        if curriculum and cursors:
            with self.episode_cursors.checkpoint_snapshot():
                state[COMPONENT_CURRICULUM] = self.curriculum_state.get_state()
                state[COMPONENT_EPISODE_CURSORS] = self.episode_cursors.get_state()
        elif curriculum:
            state[COMPONENT_CURRICULUM] = self.curriculum_state.get_state()
        elif cursors:
            state[COMPONENT_EPISODE_CURSORS] = self.episode_cursors.get_state()
        return state

    def set_state(self, state):
        if COMPONENT_CURRICULUM in state:
            self.curriculum_state.set_state(state[COMPONENT_CURRICULUM])
        if COMPONENT_EPISODE_CURSORS in state:
            self.episode_cursors.set_state(state[COMPONENT_EPISODE_CURSORS])
        super().set_state(state)
        if COMPONENT_METRICS_LOGGER in state:
            self._configure_diagnostic_timers()

    def _configure_diagnostic_timers(self):
        for timer in (ENV_RUNNER_SAMPLING_TIMER, LEARNER_UPDATE_TIMER):
            key = (TIMERS, timer)
            self.metrics.delete(key, key_error=False)
            self.metrics.log_time(key, reduce="sum")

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

    def get_auto_filled_metrics(self, *args, **kwargs):
        result = super().get_auto_filled_metrics(*args, **kwargs)
        result["correction_sampling_identity"] = sampling_identity_metadata(self.config.sampling_seal)
        return result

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
        self._sampling_corpus_directory = None
        self.callbacks(_CORRECTION_CALLBACKS)
        self.training(
            gamma=1,
            lambda_=0.97,
            clip_param=0.1,
            num_epochs=6,
            use_kl_loss=True,
            kl_coeff=_KL_COEFFICIENT_FLOOR,
            kl_target=0.005,
            entropy_coeff=0,
            vf_loss_coeff=3,
            vf_clip_param=16,
            lr=[[0, 1e-7], [100_000, 3e-5]],
            grad_clip=40,
            grad_clip_by="global_norm",
            train_batch_size_per_learner=8192,
            minibatch_size=4096,
        )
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
        self.learners(
            add_default_connectors_to_learner_pipeline=False,
            learner_config_dict={PPO_LOSS_WEIGHTING: whole_episode_ppo_loss},
        )
        self.fault_tolerance(restart_failed_sub_environments=True)
        self.rl_module(rl_module_spec=RLModuleSpec(module_class=CorrectionRLModule))

    @property
    def sampling_seal(self):
        return self._sampling_seal

    @property
    def sampling_corpus_directory(self):
        return self._sampling_corpus_directory

    def seal_sampling(self, *, corpus_directory, environment_config, curriculum):
        """Adopt the corpus and bind the prepared curriculum before requesting resources."""
        if self.sampling_seal is not None:
            raise ValueError("correction sampling inputs are already sealed")
        identity, directory, manifest = seal_sampling(
            corpus_directory, environment_config, curriculum
        )
        priors = outcome_priors_from_manifest(manifest)
        self.rl_module(model_config={**self.model_config, OUTCOME_PRIORS: priors})
        self._sampling_seal = identity
        self._sampling_corpus_directory = directory
        return self

    def get_default_learner_class(self):
        return CorrectionPPOTorchLearner

    def callbacks(self, callbacks_class=NotProvided, **kwargs):
        if callbacks_class is not NotProvided:
            callbacks_class = _correction_callbacks(callbacks_class)
        return super().callbacks(callbacks_class, **kwargs)

    @classmethod
    def from_state(cls, state):
        # RLlib restores frozen config state without calling its callbacks setter.
        return super().from_state({
            **state, "callbacks_class": _correction_callbacks(state.get("callbacks_class")),
        })

    def update_from_dict(self, config_dict):
        # PPOConfig accepts arbitrary new attributes from a dict by default.
        # Restrict training settings while allowing Tune's runtime metadata.
        runtime_keys = {TRIAL_INFO, STDOUT_FILE, STDERR_FILE, "multiagent"}
        for key in config_dict.keys() - runtime_keys:
            if not hasattr(self, self._translate_special_keys(key, warn_deprecated=False)):
                raise ValueError(f"unknown correction training setting {key!r}")
        return super().update_from_dict(config_dict)

    def validate(self):
        validate_training_inputs(self)
        require_sampling_source(self)
        _require_separate_validation(self)
        if not all(cls in force_list(self.callbacks_class) for cls in _CORRECTION_CALLBACKS):
            raise ValueError("correction PPO requires the curriculum and diagnostics callbacks")
        if self.evaluation_config:
            _require_separate_validation(self.get_evaluation_config_object())
        if self.num_envs_per_env_runner != 1:
            raise ValueError("correction sampling requires one environment per runner")
        super().validate()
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
            or not issubclass(self.learner_class, CorrectionPPOTorchLearner)
            or self.learner_config_dict.get(PPO_LOSS_WEIGHTING) is not whole_episode_ppo_loss
        ):
            raise ValueError("correction PPO requires its single-agent whole-episode pipeline")

    def build_learner_group(
        self, *, env=None, spaces=None, rl_module_spec=None, placement_group=None
    ):
        require_sampling_source(self)
        if rl_module_spec is None:
            rl_module_spec = self.get_multi_rl_module_spec(env=env, spaces=spaces)
        return WholeEpisodeLearnerGroup(
            config=self, module_spec=rl_module_spec, placement_group=placement_group
        )

    def build_learner(self, **kwargs):
        require_sampling_source(self)
        return super().build_learner(**kwargs)

    def build_learner_connector(self, input_observation_space, input_action_space, device=None):
        pipeline = super().build_learner_connector(
            input_observation_space, input_action_space, device=device
        )
        pipeline.prepend(AddCorrectionOutcomeTargets())
        pipeline.prepend(AddCorrectionDiagnosticGroups())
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
