"""CPU sampling and whole-episode PPO configuration for correction."""

import ctypes
import logging
import os
from copy import deepcopy
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic, sleep

import pyarrow.fs
import ray
from ray.exceptions import ActorDiedError
from gymnasium.vector import VectorObservationWrapper
from ray._common.constants import HEAD_NODE_RESOURCE_NAME
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.algorithms.utils import _get_learner_bundles, _get_main_process_bundle
from ray.rllib.connectors.learner import (
    AddColumnsFromEpisodesToTrainBatch,
    AddObservationsFromEpisodesToBatch,
    BatchIndividualItems,
    GeneralAdvantageEstimation,
    NumpyToTensor,
)
from ray.rllib.core import (
    COMPONENT_LEARNER,
    COMPONENT_LEARNER_GROUP,
    COMPONENT_METRICS_LOGGER,
    COMPONENT_RL_MODULE,
    DEFAULT_MODULE_ID,
)
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner
from ray.rllib.utils import force_list
from ray.rllib.utils.checkpoints import Checkpointable
from ray.rllib.utils.from_config import NotProvided
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    ENV_RUNNER_SAMPLING_TIMER,
    LEARNER_UPDATE_TIMER,
    NUM_ENV_STEPS_SAMPLED_LIFETIME,
    TIMERS,
    WEIGHTS_SEQ_NO,
)
from ray.train._internal.checkpoint_manager import _TrainingResult
from ray.tune import Checkpoint
from ray.tune.result import STDERR_FILE, STDOUT_FILE, TRIAL_INFO

from .acting import LearnerActing, SamplingForward, acting_learner, require_sampling_forward
from .actor import rollout_kernels
from .connectors import (
    ACTING_WEIGHTS,
    CorrectionTrainingInputError,
    PadPPOEpoch,
    EpisodeShortageError,
    WholeEpisodeLearnerGroup,
    WholeEpisodeLossMask,
    acted_with,
    acting_weights_digest,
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
from .diagnostics import (
    SKIPPED_UPDATES,
    AddCorrectionDiagnosticGroups,
    CorrectionDiagnosticsCallbacks,
)
from .learner import (
    PPO_LOSS_WEIGHTING,
    _KL_COEFFICIENT_FLOOR,
    CorrectionPPOTorchLearner,
    validate_training_inputs,
)
from .module import CorrectionRLModule
from .observation_deltas import encode_episode_observations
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
    episode_steps,
    parse_sampling_identity,
    require_runner_weight_sync,
    require_sampling_curriculum,
    require_sampling_identity,
    require_sampling_source,
    require_untimed_sampling,
    rollout_fragment,
    runner_memory,
    sampling_identity_metadata,
    saved_sampling_source,
    seal_sampling,
)
from .training_state import (
    CHECKPOINT_MANIFEST,
    COMPONENT_TRAINING_STATE,
    CheckpointIdentity,
    CheckpointProvenance,
    CorrectionCheckpointError,
    CorrectionTrainingState,
    checkpoint_blob_store,
    checkpoint_payload_digests,
    checkpoint_record,
    learner_weights_digest,
    read_saved_learner_weights,
    require_correction_checkpoint,
    require_empty_checkpoint_directory,
    require_resume,
    resolve_checkpoint_path,
    verify_checkpoint_chain,
)


_WARM_START_REQUIRED = "use warm_start_from_checkpoint to restore correction module weights"
# Runner restorations and resamples after a training step skips its update
# for an episode shortage, before the step raises it. The first retry brings
# back a runner that Ray restarted after the last weight sync, waiting for one
# that is still restarting while too few runners serve the learners. The
# second covers a runner that fails during the first resample. A shortage that
# outlasts both is persistent, and the run resumes from its last checkpoint.
SAMPLE_SHORTAGE_RETRIES = 2
# The pause between health probes of a runner that Ray is restarting, for a
# probe that fails at once rather than waiting out its timeout.
RUNNER_RESTORE_POLL_S = 1


def _require_separate_validation(config):
    if (
        config.evaluation_num_env_runners
        or config.evaluation_interval
        or config.num_offline_eval_runners
        or config.offline_evaluation_interval is not None
    ):
        raise ValueError("correction evaluation uses the separate Validation path")


# Each env runner process starts with glibc tunables that keep a freed
# policy forward's pages for the next step: glibc serves every block from its
# heap and never trims it. Otherwise each activation above glibc's mmap
# threshold, at most 32 MiB, is freshly mapped and unmapped on free, so
# every forward faults its activations in as zeroed pages, which costs more
# than its arithmetic on large graphs. glibc reads tunables only at process
# start. The runner memory reservation is measured for glibc with them;
# glibc without them holds less. Other allocators ignore them: Ray preloads
# jemalloc into workers under RAY_LD_PRELOAD_ON_WORKERS=1, and jemalloc
# keeps such pages only with purging disabled, holding about twice glibc's
# memory on the largest graphs. Runners refuse any malloc but glibc's.
_GLIBC_TUNABLES = "GLIBC_TUNABLES"
_HEAP_RETENTION = "glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=18446744073709551615"
_GLIBC_LIBRARY_PREFIX = "libc.so"


class _SymbolInfo(ctypes.Structure):
    _fields_ = [("library", ctypes.c_char_p), ("base", ctypes.c_void_p),
                ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]


def _malloc_library():
    """The file of the library whose malloc this process calls."""
    process = ctypes.CDLL(None)
    process.dladdr.argtypes = (ctypes.c_void_p, ctypes.POINTER(_SymbolInfo))
    info = _SymbolInfo()
    if not process.dladdr(ctypes.cast(process.malloc, ctypes.c_void_p), ctypes.byref(info)):
        raise OSError("dladdr cannot locate malloc")
    return Path(os.fsdecode(info.library))


class CorrectionRunnerAllocatorError(RuntimeError):
    """An env runner's malloc is not the glibc its memory reservation measures."""


def _require_heap_retention():
    """Refuse a non-glibc malloc and log when glibc started without retention."""
    library = _malloc_library()
    if not library.name.startswith(_GLIBC_LIBRARY_PREFIX):
        raise CorrectionRunnerAllocatorError(
            f"correction env runners require glibc malloc, but malloc comes from {library}"
        )
    if os.environ.get(_GLIBC_TUNABLES) != _HEAP_RETENTION:
        logging.getLogger(__name__).warning(
            "correction env runner heap retention is inactive: glibc started with "
            "%s=%r, so each policy forward faults in its activations",
            _GLIBC_TUNABLES, os.environ.get(_GLIBC_TUNABLES),
        )


_CORRECTION_CALLBACKS = (CorrectionCurriculumCallbacks, CorrectionDiagnosticsCallbacks)


def _correction_callbacks(callbacks):
    return [
        *_CORRECTION_CALLBACKS,
        *(cls for cls in force_list(callbacks) if cls not in _CORRECTION_CALLBACKS),
    ]


class _CopyObservations(VectorObservationWrapper):
    def observations(self, observations):
        # Copy at the Gym boundary, before RLlib inserts its reset and transition
        # observations into episodes. Native buffers can be overwritten in place.
        return deepcopy(observations)


def _stored_episodes(episodes):
    # Complete episodes leave the runner with their later observations stored
    # as deltas against their first.
    require_complete_episodes(episodes)
    for episode in episodes:
        encode_episode_observations(episode)
    return episodes


class CorrectionEnvRunner(SingleAgentEnvRunner):
    """Sample correction trajectories in a CPU-only Ray actor."""

    def __init__(self, *, config, env_creator=None, **kwargs):
        if config.in_evaluation:
            raise ValueError("correction evaluation uses the separate Validation path")
        if config.num_envs_per_env_runner != 1:
            raise ValueError("correction sampling requires one environment per runner")
        if not config.episodes_to_numpy:
            raise CorrectionTrainingInputError(
                "correction env runners store each complete episode's observations as "
                "NumPy deltas, so they require episodes_to_numpy"
            )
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
        _require_heap_retention()
        self._episode_cursors = env_creator.cursor_handle
        self._environment_view, self._corpus, manifest = adopt_sampling_source(
            identity, env_creator.corpus_directory, env_creator.start_directory
        )
        self.curriculum = CorrectionCurriculum(manifest)
        self._episode_steps = episode_steps(self._environment_view, manifest)
        # Ray sized this actor from the fragment of the config it was created
        # with; a later change to the live config does not resize it.
        self._reserved_observations = self._episode_steps.held_observations(
            timesteps=rollout_fragment(config)
        )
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

    def make_module(self):
        super().make_module()
        # Under LEARNER the runner refuses to act until the algorithm binds a
        # learner.
        self._acting = (
            LearnerActing() if self.config.sampling_forward is SamplingForward.LEARNER else None
        )

    def bind_acting_learner(self, learner):
        """Act through `learner` from the next sampled forward on.

        Returns this runner's worker index, its id in the runner group, as
        the acknowledgement of the binding.
        """
        self._acting = LearnerActing(learner)
        return self.worker_index

    def _policy_forward(self, forward, batch, **kwargs):
        # Only the sampler's own action forward acts through a learner.
        # Callbacks that call the module keep its canonical CPU forward, and
        # only the runner's own forward takes the rollout kernels.
        if self._acting is None:
            with rollout_kernels():
                return forward(batch, **kwargs)
        return self._acting(batch[Columns.OBS])

    @property
    def next_episode(self):
        """The native episode cursor, available to runner callbacks."""
        return self.env.unwrapped.envs[0].unwrapped.next_episode

    def install_learner_weights(self, weights, weights_seq_no):
        # A missing sequence forces the update in RLlib. Adopt the learners'
        # sequence, which may be below this runner's, so that RLlib's later
        # syncs reach this runner.
        self.set_state({COMPONENT_RL_MODULE: weights})
        self._weights_seq_no = weights_seq_no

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
        if num_timesteps is None and num_episodes is None:
            num_timesteps = rollout_fragment(self.config, self.worker_index)
        quota = num_timesteps if num_episodes is None else num_episodes
        if type(quota) is not int or quota < 0:
            raise ValueError("a correction sampling quota must be a non-negative int")
        held = self._episode_steps.held_observations(
            timesteps=num_timesteps, episodes=num_episodes
        )
        if held > self._reserved_observations:
            raise ValueError(
                f"a sample call can hold {held} observations, but the runner's memory "
                f"reservation covers {self._reserved_observations}"
            )
        # A sample call collects only episodes that it starts. The acting
        # weights change only through installs, and the start digest names
        # the weights of every episode only if no install reached the module
        # during the call, which the end digest checks. Otherwise the episodes
        # name no weights and every learner drops them as stale.
        digest = acting_weights_digest(self.module)
        episodes = self._sample_complete_episodes(
            num_timesteps=num_timesteps, num_episodes=num_episodes, explore=explore
        )
        if acting_weights_digest(self.module) != digest:
            digest = None
        for episode in episodes:
            episode.custom_data[ACTING_WEIGHTS] = digest
        return episodes

    def _sample_complete_episodes(self, *, num_timesteps, num_episodes, explore):
        try:
            if num_episodes is not None:
                return _stored_episodes(super().sample(num_episodes=num_episodes, explore=explore))
            # A timestep quota on the base runner would cut in-progress episodes,
            # and a quota-free call would read the live batch mode and fragment.
            # Each episode sample resets the environment, as force_reset asks.
            episodes, rows = [], 0
            while rows < num_timesteps:
                complete = _stored_episodes(super().sample(num_episodes=1, explore=explore))
                episodes.extend(complete)
                rows += sum(map(len, complete))
            return episodes
        finally:
            # Keep only the metrics of the returned episodes. The env-to-module
            # cache keeps one observation until the next reset.
            self._log_done_episodes()


class CorrectionPPO(PPO):
    # A snapshot that from_checkpoint or restore() verified for resume, held
    # only until RLlib's nested restore_from_path of that snapshot.
    _verified_load = None

    @classmethod
    def get_default_config(cls):
        return CorrectionPPOConfig(algo_class=cls)

    @classmethod
    def default_resource_request(cls, config):
        config = cls.get_default_config().update_from_dict(config)
        # A driver that did not seal this source checks its persisted starts
        # before Tune places the trial.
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
        self.training_state = CorrectionTrainingState(self.config.sampling_seal)
        self._checkpoint_restore_failed = False
        # RLlib passes the creator only to the training runner group. The
        # live cursor handle never enters the config.
        self.env_creator = TrainRunnerInputs(
            self.config.sampling_seal, directory, self.config.sampling_start_directory,
            self.episode_cursors.handle,
        )
        try:
            super().setup(config)
            self.learner_group.check_cursor_available = self.episode_cursors.availability_check()
            self.learner_group.metrics = self.metrics
            self._bind_acting_learners()
            self._configure_diagnostic_timers()
        except BaseException:
            self.episode_cursors.close()
            raise

    @classmethod
    def from_checkpoint(cls, path, filesystem=None, *, blob_store, **kwargs):
        if isinstance(path, Checkpoint):
            path, filesystem = path.path, path.filesystem
        # The explicit blob store is resolved once: it authenticates the
        # snapshot, and the constructed algorithm records it.
        blob_store = str(Path(blob_store).resolve(strict=True))
        config = kwargs.pop("config", None)
        with require_correction_checkpoint(path, filesystem, blob_store=blob_store) as verified:
            # Like RLlib's from_checkpoint, construct the class the checkpoint
            # was saved by, and only a subclass of this one.
            algorithm_class = verified.saved_class
            if not issubclass(algorithm_class, cls):
                raise CorrectionCheckpointError(
                    f"checkpoint algorithm {algorithm_class.__qualname__} is not a {cls.__qualname__}")
            # One config, the caller's or else the saved one, prepared as the
            # saved class's constructor prepares it, is the config the resume
            # verification checks and the config the constructor receives.
            prepared = algorithm_class._prepared_config(
                verified.saved_config if config is None else config)
            prepared.checkpoint_provenance(blob_store=blob_store)
            verified = require_resume(verified, prepared.get_state())
            algorithm = algorithm_class(prepared)
            algorithm._resume_verified(verified, lambda: algorithm.restore_from_path(
                verified.path, **kwargs))
            return algorithm

    @classmethod
    def _prepared_config(cls, config):
        """Translate a config dict or AlgorithmConfig with this class's
        defaults, as RLlib's Algorithm constructor does. The constructor then
        copies the prepared config's state unchanged."""
        default = cls.get_default_config()
        if isinstance(config, dict):
            return default.from_state(config) if "class" in config else default.update_from_dict(config)
        if isinstance(config, type(default)):
            return default.from_state(config.get_state())
        return default.update_from_dict(config.to_dict())

    def _restore_config(self):
        return {
            "_sampling_seal": self.config.sampling_seal,
            "_sampling_corpus_directory": self.config.sampling_corpus_directory,
            "_sampling_start_directory": self.config.sampling_start_directory,
            "num_env_runners": self.config.num_env_runners,
            "continuous_sampling": self.config.continuous_sampling,
            "_checkpoint_blob_store": self.config.checkpoint_blob_store,
        }

    def restore(self, checkpoint_path):
        # Trainable.restore updates iteration counters before load_checkpoint.
        if isinstance(checkpoint_path, (str, os.PathLike)):
            checkpoint_path = Checkpoint.from_directory(os.fspath(checkpoint_path))
        if isinstance(checkpoint_path, Checkpoint):
            checkpoint_path = _TrainingResult(checkpoint=checkpoint_path, metrics={})
        checkpoint = checkpoint_path.checkpoint
        with require_correction_checkpoint(
            checkpoint.path, checkpoint.filesystem, config=self._restore_config(), resume=True,
        ) as verified:
            # Trainable.restore resets the counters, then RLlib's
            # load_checkpoint restores the snapshot through restore_from_path.
            return self._resume_verified(verified, lambda: super(CorrectionPPO, self).restore(
                _TrainingResult(checkpoint=Checkpoint.from_directory(str(verified.path)),
                                metrics=checkpoint_path.metrics)))

    def _resume_verified(self, verified, resume):
        self._verified_load = verified
        try:
            return resume()
        finally:
            self._verified_load = None

    def restore_from_path(self, path, *, component=None, filesystem=None, **kwargs):
        path, filesystem = resolve_checkpoint_path(path, filesystem)
        verified = self._verified_load
        if verified is not None and component is None and path == verified.path:
            self._verified_load = None
            # Only a resume verification of this run's own source may feed
            # a full restore; check that before changing any state.
            if verified.resume_source != saved_sampling_source(self._restore_config()):
                raise CorrectionCheckpointError("checkpoint was not verified to resume this run")
            return self._restore_verified_checkpoint(verified, **kwargs)
        if component is not None:
            # Accept an RLlib component path when it names that component
            # under its original Algorithm checkpoint.
            parts = component.split("/")
            if any(part in ("", ".", "..") for part in parts):
                raise CorrectionCheckpointError("invalid correction checkpoint component")
            if tuple(path.parts[-len(parts):]) == tuple(parts):
                path = path.parents[len(parts) - 1]
        with require_correction_checkpoint(
            path, filesystem, config=self._restore_config(), resume=component is None,
        ) as verified:
            if component is None:
                return self._restore_verified_checkpoint(verified, **kwargs)
            if parts[0] == COMPONENT_TRAINING_STATE:
                raise CorrectionCheckpointError("checkpoint provenance requires a verified learner restore")
            if parts[0] == COMPONENT_LEARNER_GROUP:
                raise CorrectionCheckpointError(_WARM_START_REQUIRED)
            return super().restore_from_path(verified.path.joinpath(*parts), component=component, **kwargs)

    def _restore_verified_checkpoint(self, verified, **kwargs):
        self._checkpoint_restore_failed = True
        self._restore_checkpoint_learners(verified, verified.learner_state)
        Checkpointable.restore_from_path(self, verified.path, **kwargs)
        self.env_runner_group.sync_env_runner_states(
            config=self.config,
            from_worker=None,
            env_steps_sampled=self.metrics.peek(
                (ENV_RUNNER_RESULTS, NUM_ENV_STEPS_SAMPLED_LIFETIME), default=0,
            ),
            env_to_module=self.env_to_module_connector,
            module_to_env=self.module_to_env_connector,
        )
        self._sync_checkpoint_weights()
        self.training_state.adopt_verified(verified.provenance)
        self._checkpoint_restore_failed = False

    def _restore_all_subcomponents_from_path(
        self, path, filesystem, only_comp_names=None, component=None, **kwargs,
    ):
        if component is None:
            names = (
                only_comp_names if only_comp_names is not None
                else (name for name, _ in self.get_checkpointable_components())
            )
            only_comp_names = set(names) - {COMPONENT_TRAINING_STATE, COMPONENT_LEARNER_GROUP}
        return super()._restore_all_subcomponents_from_path(
            path, filesystem, only_comp_names=only_comp_names, component=component, **kwargs,
        )

    def warm_start_from_checkpoint(self, path, *, filesystem=None):
        """Restore only the learner module after checking the source's ancestry."""
        self._require_usable_checkpoint_state()
        if isinstance(path, Checkpoint):
            path, filesystem = path.path, path.filesystem
        with require_correction_checkpoint(
            path, filesystem, config={
                "_sampling_seal": self.config.sampling_seal,
                "_checkpoint_blob_store": self.config.checkpoint_blob_store,
            },
        ) as verified:
            self._checkpoint_restore_failed = True
            self._restore_checkpoint_learners(verified, None)
            self._sync_checkpoint_weights()
            self.training_state.adopt_verified(verified.provenance)
            self._checkpoint_restore_failed = False

    def _restore_checkpoint_learners(self, verified, learner_state):
        payload = ray.put((learner_state, verified.weights, verified.weights_digest))

        def restore_learner(learner):
            try:
                learner.install_checkpoint(*ray.get(payload))
            except Exception as error:
                # A raised learner error would end the learner group. Report the
                # refusal to the driver so a valid full restore can still recover.
                return CorrectionCheckpointError(str(error))
            return True

        try:
            self._collect_learner_results(restore_learner)
        except Exception as error:
            raise CorrectionCheckpointError(f"correction learner checkpoint restore failed: {error}") from error

    def _collect_learner_results(self, call):
        results = list(self.learner_group.foreach_learner(call, healthy_only=False))
        if len(results) != max(1, len(self.learner_group)):
            raise CorrectionCheckpointError("checkpoint requires a result from every learner")
        responses = set()
        for result in results:
            response = result.get()
            if isinstance(response, CorrectionCheckpointError):
                raise response
            responses.add(response)
        return responses

    def _sync_checkpoint_weights(self):
        try:
            installed = self._install_learner_weights(
                healthy_only=False, timeout_seconds=self.config.env_runner_restore_timeout_s,
            )
            missing = set(self.env_runner_group._worker_manager.actor_ids()) - installed
            if missing:
                raise CorrectionCheckpointError(
                    f"checkpoint weight synchronization requires every runner, not {sorted(missing)}"
                )
        except Exception as error:
            raise CorrectionCheckpointError(f"correction checkpoint weight synchronization failed: {error}") from error

    def _install_learner_weights(self, *, healthy_only, timeout_seconds):
        """Install the learners' weights and sequence number on the runners.

        Returns the ids of the runners that acknowledged the install within
        the timeout.
        """
        state = self.learner_group.get_state(
            components=f"{COMPONENT_LEARNER}/{COMPONENT_RL_MODULE}", inference_only=True,
        )[COMPONENT_LEARNER]
        payload = ray.put(state[COMPONENT_RL_MODULE])
        weights_seq_no = state[WEIGHTS_SEQ_NO]
        results = self.env_runner_group._worker_manager.foreach_actor(
            lambda runner: runner.install_learner_weights(ray.get(payload), weights_seq_no),
            healthy_only=healthy_only, timeout_seconds=timeout_seconds,
        )
        return {result.actor_id for result in results if result.ok}

    def _require_usable_checkpoint_state(self):
        if self._checkpoint_restore_failed:
            raise CorrectionCheckpointError("a failed correction restore requires a successful full restore")

    def save_to_path(self, path=None, *, state=None, filesystem=None, use_msgpack=False):
        self._require_usable_checkpoint_state()
        if state is not None:
            raise CorrectionCheckpointError("correction checkpoints require the running algorithm state")
        store_path = self.config.checkpoint_blob_store
        if path is None:
            path = mkdtemp(prefix="loom-correction-checkpoint-")
        path, filesystem = resolve_checkpoint_path(path, filesystem)
        require_empty_checkpoint_directory(path, filesystem)
        store = checkpoint_blob_store(store_path, path, filesystem)
        seal = self.config.sampling_seal
        prior = self.training_state.provenance
        parent = prior.checkpoint_identity if prior is not None else None
        parents = verify_checkpoint_chain(store, parent, seal).chain if parent is not None else ()
        digests = self._collect_learner_results(
            lambda learner: learner_weights_digest(learner.module[DEFAULT_MODULE_ID].unwrapped().state_dict())
        )
        if len(digests) != 1:
            raise CorrectionCheckpointError("learner weights differ at checkpoint save")
        digest, = digests
        with TemporaryDirectory(prefix="loom-correction-save-") as scratch:
            saved_path, saved_fs = resolve_checkpoint_path(scratch)
            with self.episode_cursors.checkpoint_snapshot():
                super().save_to_path(saved_path, filesystem=saved_fs, use_msgpack=use_msgpack)
            weights = read_saved_learner_weights(saved_path, saved_fs, use_msgpack=use_msgpack)
            if learner_weights_digest(weights) != digest:
                raise CorrectionCheckpointError("saved learner weights differ from the checkpoint identity")
            record = checkpoint_record(seal, digest, parent, checkpoint_payload_digests(saved_path, saved_fs))
            filesystem.create_dir(str(path), recursive=True)
            pyarrow.fs.copy_files(
                str(saved_path), str(path), source_filesystem=saved_fs, destination_filesystem=filesystem,
            )
        identity = sha256(record).hexdigest()
        if store.put(record) != identity:
            raise CorrectionCheckpointError("BlobStore returned a different checkpoint identity")
        with filesystem.open_output_stream(str(path / CHECKPOINT_MANIFEST)) as stream:
            stream.write(record)
        entry = CheckpointIdentity(identity, parse_sampling_identity(seal).corpus_digest)
        self.training_state.adopt_verified(CheckpointProvenance((entry, *parents)))
        return str(path)

    def get_checkpointable_components(self):
        return [
            (COMPONENT_TRAINING_STATE, self.training_state),
            (COMPONENT_CURRICULUM, self.curriculum_state),
            (COMPONENT_EPISODE_CURSORS, self.episode_cursors),
            *super().get_checkpointable_components(),
        ]

    def get_state(self, components=None, *, not_components=None, **kwargs):
        state = super().get_state(components, not_components=not_components, **kwargs)
        if self._check_component(COMPONENT_TRAINING_STATE, components, not_components):
            state[COMPONENT_TRAINING_STATE] = self.training_state.get_state()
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
        if COMPONENT_LEARNER_GROUP in state:
            raise CorrectionCheckpointError(_WARM_START_REQUIRED)
        if COMPONENT_TRAINING_STATE in state:
            raise CorrectionCheckpointError("checkpoint provenance requires a verified learner restore")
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

    def restore_env_runners(self, env_runner_group, **kwargs):
        if (
            env_runner_group is not None
            and env_runner_group.num_healthy_remote_workers()
            != env_runner_group.num_remote_env_runners()
        ):
            self.episode_cursors.require_available()
        restored = super().restore_env_runners(env_runner_group, **kwargs)
        if restored and env_runner_group is self.env_runner_group:
            restored = self._bind_acting_learners(restored)
        return restored

    def _bind_acting_learners(self, runner_ids=None):
        """Bind runners to the learners that compute their forward.

        Binding is part of restoring a runner. Each runner acknowledges its
        binding with its id. A runner that fails or does not acknowledge
        within the restore timeout is taken out of service, so a later
        restore pings and binds it again. Ray runs the driver's calls on a
        runner in submission order, so a timed-out binding that completes
        late does so before that ping, and the new binding replaces it.
        Returns the ids of the runners now bound and in service.
        """
        runners = self.env_runner_group
        expected = runners.healthy_env_runner_ids() if runner_ids is None else list(runner_ids)
        if self.config.sampling_forward is not SamplingForward.LEARNER:
            return expected
        learners = [
            result.get() for result in self.learner_group.foreach_learner(
                lambda learner: ray.get_runtime_context().current_actor
            )
        ]
        acknowledged = set(runners.foreach_env_runner(
            lambda runner: runner.bind_acting_learner(acting_learner(runner.worker_index, learners)),
            local_env_runner=False, remote_worker_ids=expected,
            timeout_seconds=self.config.env_runner_restore_timeout_s,
        ))
        for runner_id in set(expected) - acknowledged:
            # RLlib has no public call that takes a runner out of service.
            runners._worker_manager.set_actor_state(runner_id, healthy=False)
        return [runner_id for runner_id in expected if runner_id in acknowledged]

    def training_step(self):
        self._require_usable_checkpoint_state()
        self.episode_cursors.require_available()
        try:
            for retry in range(SAMPLE_SHORTAGE_RETRIES + 1):
                if retry:
                    self._restore_sampling_runners()
                try:
                    self._train_on_current_episodes()
                    return
                except EpisodeShortageError as error:
                    # No learner started, so the step skips its update.
                    self.metrics.log_value(SKIPPED_UPDATES, 1, reduce="sum")
                    shortage = error
            raise EpisodeShortageError(
                f"{shortage}, after {SAMPLE_SHORTAGE_RETRIES} runner restorations and resamples"
            ) from shortage
        finally:
            # RLlib can treat a runner failure during sampling as a missing
            # batch. The shared cursor is the authority on whether to proceed.
            self.episode_cursors.require_available()

    def _train_on_current_episodes(self):
        before = self.learner_group.weights_seq_no()
        super().training_step()
        if self.learner_group.weights_seq_no() == before:
            # PPO returns without an update when no runner returned an
            # episode, which a lost cursor explains before any runner does.
            self.episode_cursors.require_available()
            raise EpisodeShortageError("no healthy runner returned an episode")

    def continuous_sample_filter(self):
        # Read once per attempt: no install changes the learners' weights
        # while the sample runs, and the learner group drops the episodes
        # that this filter refuses.
        return partial(acted_with, digest=self.learner_group.weights_digest())

    def _restore_sampling_runners(self):
        runners = self.env_runner_group
        manager = runners._worker_manager
        # RLlib's restoration, which also runs before every training step,
        # probes each runner out of service once. The retry's own probes mark
        # the runners that answer healthy, so the restoration syncs them with
        # the learners' state and probes no runner again.
        self._probe_runners_out_of_service(runners)
        restored = self.restore_env_runners(runners, probe_timeout_seconds=0)
        if restored:
            self._make_on_env_runners_recreated_callbacks(
                config=self.config,
                env_runner_group=runners,
                restored_env_runner_indices=restored,
            )
        # A runner that Ray restarted while RLlib still counts it healthy acts
        # with its constructor weights. RLlib's own sync is asynchronous and
        # can drop a request behind one in flight, so the retry installs the
        # learners' weights on every healthy runner. A runner that does not
        # acknowledge the install within a health probe may still be
        # installing, and a sample would queue behind it. It sits out this
        # attempt, and the next retry's probes or RLlib's next restoration
        # bring it back.
        installed = self._install_learner_weights(
            healthy_only=True, timeout_seconds=self.config.env_runner_health_probe_timeout_s,
        )
        for runner_id in set(manager.healthy_actor_ids()) - installed:
            manager.set_actor_state(runner_id, healthy=False)

    def _probe_runners_out_of_service(self, runners):
        """Probe, within the restoration timeout, the runners out of service.

        A runner is out of service while Ray restarts it, or after it missed
        a retry's install acknowledgement. While fewer runners are healthy
        than there are learners, or than configured runners if those are
        fewer, ping the runners out of service until enough answer, none can
        still answer, or the timeout passes. Each ping waits at most the
        probe timeout and the time left, and a runner that answers is marked
        healthy for RLlib's restoration.
        """
        manager = runners._worker_manager
        needed = max(1, min(len(self.learner_group), runners.num_remote_env_runners()))
        out_of_service = set(manager.actor_ids()) - set(manager.healthy_actor_ids())
        deadline = monotonic() + self.config.env_runner_restore_timeout_s
        while out_of_service and runners.num_healthy_remote_workers() < needed:
            remaining = deadline - monotonic()
            if remaining <= 0:
                return
            results = manager.foreach_actor(
                lambda actor: actor.ping(),
                remote_actor_ids=sorted(out_of_service),
                healthy_only=False,
                timeout_seconds=min(self.config.env_runner_health_probe_timeout_s, remaining),
                mark_healthy=True,
            )
            for result in results:
                # A ping to a runner that died for good fails at once.
                if result.ok or isinstance(result.get(), ActorDiedError):
                    out_of_service.discard(result.actor_id)
            if out_of_service:
                sleep(min(RUNNER_RESTORE_POLL_S, max(0.0, deadline - monotonic())))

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


# The driver's and each learner's bundle ask for this share of the head
# node's own resource, which only places them there, as Ray Train places its
# head-pinned actors. It also keeps a learner bundle without CPUs or GPUs
# from being empty, which Ray refuses.
_HEAD_NODE_SHARE = 0.001


class CorrectionPPOConfig(PPOConfig):
    """Wire correction sampling into RLlib before building the Tune trial."""

    artificial_rows_per_chunk = 0

    def __init__(self, algo_class=None):
        super().__init__(algo_class=algo_class or CorrectionPPO)
        self._sampling_seal = None
        self._sampling_corpus_directory = None
        self._sampling_start_directory = None
        self._checkpoint_blob_store = None
        self._sampling_forward = SamplingForward.RUNNER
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
            runtime_env_per_env_runner={"env_vars": {_GLIBC_TUNABLES: _HEAP_RETENTION}},
            create_local_env_runner=False,
            num_envs_per_env_runner=1,
            num_gpus_per_env_runner=0,
            gym_env_vectorize_mode="sync",
            batch_mode="complete_episodes",
            rollout_fragment_length=64,
            sample_timeout_s=None,
            continuous_sampling=True,
        )
        self.learners(
            num_cpus_per_learner=0,
            custom_resources_per_learner={HEAD_NODE_RESOURCE_NAME: _HEAD_NODE_SHARE},
            add_default_connectors_to_learner_pipeline=False,
            learner_config_dict={PPO_LOSS_WEIGHTING: whole_episode_ppo_loss},
        )
        # Acting and the learner update rarely contend for CPUs: learners and
        # the driver mostly wait while runners sample. Neither reserves CPUs,
        # so every CPU a node declares runs env runners. Both stay on the
        # head node, where Tune starts.
        self.resources(
            num_cpus_for_main_process=0,
            custom_resources_for_main_process={HEAD_NODE_RESOURCE_NAME: _HEAD_NODE_SHARE},
        )
        # Unset: the learner resolves it against its device.
        self.framework(torch_compile_learner=None)
        self.fault_tolerance(restart_failed_sub_environments=True)
        self.rl_module(rl_module_spec=RLModuleSpec(module_class=CorrectionRLModule))

    @property
    def sampling_seal(self):
        return self._sampling_seal

    @property
    def sampling_corpus_directory(self):
        return self._sampling_corpus_directory

    @property
    def sampling_start_directory(self):
        return self._sampling_start_directory

    @property
    def checkpoint_blob_store(self):
        return self._checkpoint_blob_store

    @property
    def memory_per_env_runner(self):
        # RLlib reads this for placement bundles and for every created,
        # recreated, or restored runner, so each derives it from the sealed
        # corpus and the current rollout fragment.
        if self.sampling_seal is None:
            return None
        return runner_memory(self)

    @memory_per_env_runner.setter
    def memory_per_env_runner(self, value):
        if value is not None:
            raise ValueError("correction env runner memory derives from the sealed corpus")

    @property
    def sampling_forward(self):
        return self._sampling_forward

    def place_sampling_forward(self, forward):
        """Choose where env runners compute the forward they act with."""
        self._sampling_forward = require_sampling_forward(forward)
        return self

    def checkpoint_provenance(self, *, blob_store):
        """Configure the independently provisioned Loom BlobStore for checkpoints."""
        store = Path(blob_store).resolve(strict=True)
        if not store.is_dir():
            raise ValueError("checkpoint BlobStore must be an existing directory")
        self._checkpoint_blob_store = str(store)
        return self

    def seal_sampling(self, *, corpus_directory, environment_config, curriculum,
                      start_directory=None):
        """Check the corpus and its persisted starts and bind the prepared curriculum.

        `start_directory` names where verification wrote the starts of a
        read-only corpus; by default they live inside the corpus directory.
        The config records the resolved absolute directory either way.
        """
        if self.sampling_seal is not None:
            raise ValueError("correction sampling inputs are already sealed")
        rollout_fragment(self)
        identity, directory, start_directory, manifest = seal_sampling(
            corpus_directory, environment_config, curriculum, start_directory
        )
        priors = outcome_priors_from_manifest(manifest)
        self.rl_module(model_config={**self.model_config, OUTCOME_PRIORS: priors})
        self._sampling_seal = identity
        self._sampling_corpus_directory = directory
        self._sampling_start_directory = start_directory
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
        rollout_fragment(self)
        _require_separate_validation(self)
        module_spec = self.rl_module_spec
        module_specs = (module_spec,) if isinstance(module_spec, RLModuleSpec) else (
            module_spec, *module_spec.rl_module_specs.values(),
        )
        if any(spec.load_state_path for spec in module_specs):
            raise ValueError(_WARM_START_REQUIRED)
        if not all(cls in force_list(self.callbacks_class) for cls in _CORRECTION_CALLBACKS):
            raise ValueError("correction PPO requires the curriculum and diagnostics callbacks")
        if self.evaluation_config:
            _require_separate_validation(self.get_evaluation_config_object())
        if self.num_envs_per_env_runner != 1:
            raise ValueError("correction sampling requires one environment per runner")
        require_runner_weight_sync(self)
        super().validate()
        if self.in_evaluation:
            return
        require_untimed_sampling(self.sample_timeout_s, saved=False)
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
        acting_cpus = 0
        if self.sampling_forward is SamplingForward.LEARNER:
            if self.num_learners < 1:
                raise ValueError("the learner sampling forward requires remote learners")
            acting_cpus = self.num_cpus_per_learner
            if type(acting_cpus) not in (int, float) or acting_cpus <= 0:
                raise ValueError(
                    "the learner sampling forward requires a positive num_cpus_per_learner "
                    "for its acting requests"
                )
        main_bundle = _get_main_process_bundle(self)
        learner_bundles = _get_learner_bundles(self)
        if (
            main_bundle.get("CPU")
            or any(bundle.get("CPU") != acting_cpus for bundle in learner_bundles)
            or not all(
                bundle.get(HEAD_NODE_RESOURCE_NAME) for bundle in (main_bundle, *learner_bundles)
            )
        ):
            raise ValueError(
                "correction learners and the driver hold the head-node share and no CPUs, "
                "except that learners acting for env runners hold num_cpus_per_learner: "
                "the other node CPUs belong to env runners"
            )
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
        # Before the module spec or the group copies the config.
        validate_training_inputs(self)
        require_sampling_source(self)
        if rl_module_spec is None:
            rl_module_spec = self.get_multi_rl_module_spec(env=env, spaces=spaces)
        return WholeEpisodeLearnerGroup(
            config=self, module_spec=rl_module_spec, placement_group=placement_group
        )

    def build_learner(self, **kwargs):
        # Before the module spec copies the config.
        validate_training_inputs(self)
        require_sampling_source(self)
        return super().build_learner(**kwargs)

    def build_learner_connector(self, input_observation_space, input_action_space, device=None):
        # Every learner builds its connector here.
        if self._learner_connector is not None:
            raise CorrectionTrainingInputError(
                "correction PPO refuses custom learner connectors: only its own "
                "learner pipeline reads the delta-stored episode observations"
            )
        pipeline = super().build_learner_connector(
            input_observation_space, input_action_space, device=device
        )
        pipeline.prepend(AddCorrectionOutcomeTargets())
        pipeline.prepend(AddCorrectionDiagnosticGroups())
        pipeline.prepend(WholeEpisodeLossMask())
        pipeline.append(AddObservationsFromEpisodesToBatch(as_learner_connector=True))
        pipeline.append(AddColumnsFromEpisodesToTrainBatch())
        pipeline.append(BatchIndividualItems(multi_agent=False))
        # The learner batch stays on the host. The learner's micro-batches
        # copy the rows they need to the device.
        pipeline.append(NumpyToTensor(as_learner_connector=True))
        # GAE reads the critic values that the env runners recorded with the
        # weights of this update; they sync after every update. The fork's
        # terminal flag gates both the bootstrap and the recurrence, so a real
        # terminal transition needs no extra row or value for either.
        pipeline.append(GeneralAdvantageEstimation(
            gamma=self.gamma, lambda_=self.lambda_, recorded_values=True
        ))
        pipeline.append(PadPPOEpoch(minibatch_size=self.minibatch_size))
        return pipeline
