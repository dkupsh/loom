"""Exercise native recovery and two CPU PPO learners on the pinned fork."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from copy import copy, deepcopy
import faulthandler
from enum import Enum, auto
import hashlib
import itertools
import json
import os
from pathlib import Path
import pickle
import shutil
import signal
import subprocess
import sys
from threading import Lock
import threading
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

if __name__ == "__main__":
    site = str(Path(sys.argv[1]).resolve(strict=True))
    sys.path[:0] = [site, str(Path(__file__).resolve().parent)]
    os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:2])
    # Full checkpoints use pickle for class references, including the
    # learner and callbacks instantiated in a Ray worker.
    from correction_sampling_joint import main

    main(*(Path(arg).resolve(strict=True) for arg in sys.argv[2:]))
    raise SystemExit(0)

import numpy as np
import ray
import torch
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.algorithms.ppo import ppo
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.algorithms.ppo.ppo_learner import COMPONENT_PPO_CONTROL
from ray.rllib.core import (
    COMPONENT_LEARNER_GROUP, COMPONENT_OPTIMIZER, COMPONENT_RL_MODULE, DEFAULT_MODULE_ID,
)
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner_group import LearnerGroup
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.rl_module import RLModule, RLModuleSpec
from ray.rllib.env.env_runner_group import EnvRunnerGroup
from ray.rllib.execution import rollout_ops
from ray.rllib.execution.rollout_ops import UnretiredSampleCallsError, synchronous_parallel_sample
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils import actor_manager
from ray.rllib.utils.actor_manager import (
    FaultTolerantActorManager,
    RemoteCallResults,
    ResultOrError,
)
from ray.rllib.utils.checkpoints import Checkpointable
from ray.rllib.utils.metrics import (
    ALL_MODULES,
    EPISODE_LEN_MEAN,
    LEARNER_RESULTS,
    NUM_ENV_STEPS_SAMPLED_LIFETIME,
    NUM_ENV_STEPS_TRAINED_LIFETIME,
    WEIGHTS_SEQ_NO,
)
from ray.rllib.utils.spaces.ragged import RaggedBatch
from ray.rllib.utils.torch_utils import materialize_on_device
from ray.train._internal.storage import StorageContext

from loomml._core import BlobStore, correction as native
from loomml.env.correction import (
    ACTION_SPACE,
    CLOCK,
    ENDING,
    OBJECTIVE,
    OBSERVATION_SPACE,
    QUALITY_TARGET_PRESENT,
    ROOT_SHA256,
    VIOLATIONS,
    contract_observation,
)
from loomml.rllib.correction.acting import (
    ACTING_GROUP,
    LearnerStateExclusion,
    LearnerStateReentryError,
    SamplingForward,
    SamplingForwardError,
    observation_arrays,
)
from loomml.rllib.correction import actor as correction_actor
from loomml.rllib.correction.actor import OPERATION_TABLE_FILENAME, CorrectionActor
from loomml.rllib.correction.connectors import (
    ACTING_WEIGHTS,
    EpisodeShortageError,
    WholeEpisodeLearnerGroup,
    acted_with,
    whole_episode_ppo_loss,
)
from loomml.rllib.correction.curriculum import CorrectionCurriculum, CurriculumBand, CurriculumStage
from loomml.rllib.correction.curriculum_callbacks import (
    COMPONENT_CURRICULUM,
    EPISODE_CURRICULUM_STAGE,
)
from loomml.rllib.correction.cursors import (
    COMPONENT_EPISODE_CURSORS,
    CorrectionCursorServiceError,
    CorrectionEpisodeCursors,
)
from loomml.rllib.correction.diagnostics import SKIPPED_UPDATES, STALE_EPISODES
from loomml.rllib.correction.distribution import CANDIDATE_SET, CorrectionActionDistribution
from loomml.rllib.correction.learner import (
    PPO_LOSS_WEIGHTING,
    CorrectionPPOTorchLearner,
    PartialUpdateError,
)
from loomml.rllib.correction import learner as correction_learner
from loomml.rllib.correction import module as correction_module
from loomml.rllib.correction.module import CorrectionRLModule
from loomml.rllib.correction.observation_deltas import ColumnDelta
from loomml.rllib.correction.runner import (
    SAMPLE_SHORTAGE_RETRIES,
    CorrectionEnvRunner,
    CorrectionPPO,
    CorrectionPPOConfig,
)
from loomml.rllib.correction import sampling
from loomml.rllib.correction.sampling import CorrectionCurriculumBinding
from loomml.rllib.correction.training_state import (
    CHECKPOINT_MANIFEST,
    COMPONENT_TRAINING_STATE,
    LEARNER_COMPONENT,
    MODULE_COMPONENT,
    CorrectionCheckpointError,
    learner_weights_digest,
    optimizer_state_digest,
    require_correction_checkpoint,
)
from loomml.rllib.correction.value import ScalarCritic
from loomml.train import _corpus_codec as codec
from loomml.train import corpus as corpus_module
from loomml.train.corpus import CorrectionCorpus, CorrectionCorpusManifest, Split, read_correction_root


EPISODE_INDEX = "episode_index"
# The runners' health probe timeout in the restoration scenarios.
PROBE_S = 2.0
# How long a test runner holds its pings while it stands in for a restart.
HELD_PING_S = 30 * PROBE_S
EPISODE_SLOT = "episode_slot"
# Bounds a held sample call in sampling that never refills a runner.
REFILL_DEADLINE_S = 60
# A restore that waits this long for a runner's binding acknowledgement.
RESTORE_TIMEOUT_S = 10
# The seed of the acting request that arrives while an update waits.
LATE_SEED = 7_777


def prepare_corpus(directory, fixture, start_directory=None, *, export_ready=False):
    store = directory / "artifact-store"
    roots = directory / "roots"
    roots.mkdir(parents=True)
    store.mkdir()
    fixture_data = json.loads(subprocess.check_output([fixture, store, "--corpus"]))
    for name in ("config", "counterpart", "unbounded_config"):
        value = fixture_data[name]
        value["canonical_bytes"] = value.pop("bytes")
    config = codec.decode_config(fixture_data["config"])
    view = native.EnvironmentView.project(config)
    artifact_store = native.ArtifactStore(str(store))
    correction_replay, annealing_replay = native.Corpus.current_replay()
    common = {
        "schema": "loom.ml.correction_corpus 1.1",
        "config": fixture_data["config"],
        "counterpart_config": fixture_data["counterpart"],
        "environment_descriptor_version": view.identity.environment_descriptor,
        "correction_replay_descriptor": correction_replay,
        "annealing_replay_descriptor": annealing_replay,
        "generator_revision": "",
        "corpus_seed": 7,
        "minimum_target_size": 10,
        "synthetic_manifests": [],
        "rejected": [],
    }
    admitted = []
    for key in ("problem", "small_crossbar"):
        problem = fixture_data[key]
        root = native.prepare_root(
            view, codec.decode_problem(problem), native.RootRecipe.empty(0), artifact_store
        )
        assert isinstance(root, native.PreparedRoot)
        record = root.record(native.FeasibilityLabel.UNKNOWN)
        data = codec.encode_root(record)
        digest = hashlib.sha256(data).hexdigest()
        (roots / digest).write_bytes(data)
        admitted.append({
            "problem": problem, "root_file_sha256": digest, "source": "Empty",
            "feasibility": codec.feasibility(record.feasibility),
            "anchor_count": root.facts.anchors,
            "net_count": root.facts.nets,
            "start_occupied_resident_occurrence_count": root.facts.occupied_resident_occurrences,
            "resident_occurrence_count": root.facts.resident_occurrences,
            "start_unplaced_count": root.facts.unplaced,
            "start_violation_counts": root.facts.violations,
        })
    for split in Split:
        rows = admitted if split is Split.TRAIN else []
        (directory / f"{split.value.lower()}.manifest.json").write_bytes(codec.canonical_bytes({
            **common, "split": split.value, "admitted": rows,
            "problems": [{"problem": row["problem"]} for row in rows],
        }))
    if export_ready:
        make_validation(directory, fixture_data, config)
    corpus = CorrectionCorpus.open(directory)
    # Its roots were prepared in this process, so verification replays none.
    corpus.verify_starts(directory, workers=1, start_directory=start_directory)
    binding = CorrectionCurriculumBinding(corpus.digest, view.identity.fingerprint)
    return config, codec.decode_config(fixture_data["unbounded_config"]), binding, tuple(
        bytes.fromhex(row["root_file_sha256"]) for row in admitted
    )


def make_validation(directory, data, config):
    # Partial assignments on the fixture's nine-anchor crossbar give different
    # native observations, including bound realizations that can exchange.
    store_path = directory / "artifact-store"
    store = native.ArtifactStore(str(store_path))
    problem = codec.decode_problem(data["crossbar"])
    manifest_path = directory / "validation.manifest.json"
    payload = codec.decode_json(manifest_path.read_bytes())
    view = native.EnvironmentView.project(config)
    counterpart = codec.decode_config(payload["counterpart_config"])
    witness = native.counterpart_witnesses(view, problem, store, counterpart)[0]
    assert len(witness.anchor_bindings) == 9
    choices = itertools.islice(itertools.combinations(witness.anchor_bindings, 4), 63)
    starts = [
        (data["crossbar"], native.RootRecipe.assignment([witness.bindings[i] for i in keep], 0))
        for keep in choices
    ]
    # Include a different Fabric and graph size in the learner's ragged input.
    starts.append((data["feedback"], native.RootRecipe.empty(0)))
    for problem_row, recipe in starts:
        prepared = native.prepare_root(view, codec.decode_problem(problem_row), recipe, store, counterpart)
        assert isinstance(prepared, native.PreparedRoot), prepared.reason
        record = prepared.record(native.FeasibilityLabel.UNKNOWN)
        raw = codec.encode_root(record)
        digest = hashlib.sha256(raw).hexdigest()
        (directory / "roots" / digest).write_bytes(raw)
        payload["admitted"].append({
            "root_file_sha256": digest, "problem": problem_row,
            "source": codec.SOURCE_NAMES[recipe.kind],
            "feasibility": codec.feasibility(record.feasibility),
            **corpus_module._manifest_start_facts(prepared.facts),
        })
    payload["problems"] = [{"problem": data[name]} for name in ("crossbar", "feedback")]
    manifest_path.write_bytes(codec.canonical_bytes(payload))


def starts_of(directory):
    """The explicit start directory this test verifies its corpus into."""
    return directory.parent / f"{directory.name}-starts"


def start_receipt(directory, split=Split.TRAIN):
    manifest = CorrectionCorpus.open(directory).manifest(split)
    return manifest._inputs(directory, starts_of(directory)).location._receipt_path(manifest.digest)


def choose_run_seed(directory, config, roots):
    view = native.EnvironmentView.project(config)
    manifest = CorrectionCorpus.open(directory).manifest(Split.TRAIN)
    corpus = manifest.adopt(directory, starts_of(directory))
    curriculum = CorrectionCurriculum(manifest)
    def draw_sequence(seed, stage, *, start=0, count=20):
        probe = native.Environment(
            view, corpus, native.Split.TRAIN, native.EpisodeId(seed, 1, 0, start), view.identity
        )
        probe.install_distribution(
            view.identity, native.Split.TRAIN, roots,
            lambda stream: curriculum.draw(stage, stream),
        )
        return tuple(probe.reset()[1] for _ in range(count))

    for seed in range(32):
        draws = draw_sequence(seed, CurriculumStage.FOUNDATION)
        if draws[0] != draws[1]:
            return seed, draws, draw_sequence
    raise AssertionError("fixture needs distinct roots at its first two native episode IDs")


class Audit(RLlibCallback):
    def __init__(self):
        self.started = []
        self.stages = []
        self.finished = []
        self.failed = False
        self.crash_on_draw = False
        self.native_draw = None
        self.callback_kernel_choices = []
        # Each observation's bytes as the environment emitted it.
        self.emitted = {}

    def on_environment_created(self, *, env, env_runner, **kwargs):
        # Exercise Loom's copy with Gymnasium's defensive copy disabled.
        env.copy = False
        native_env = env.envs[0].unwrapped
        if self.native_draw is None:
            self.native_draw = env_runner.curriculum.draw
        reset = native_env.reset
        advance = native_env.step
        columns = {}
        episode_index, start_objective, t = None, None, None

        def draw(stage, stream):
            root = self.native_draw(stage, stream)
            if self.crash_on_draw:
                os._exit(87)
            return root

        def observation(raw):
            # Expose reused read-only buffers with distinguishable transition
            # identities while retaining the native graph and its candidates.
            for key, array in raw.items():
                if key in columns and columns[key].shape == array.shape:
                    np.copyto(columns[key], array)
                else:
                    columns[key] = array.copy()
            columns["global"][:2] = (episode_index, t)
            columns["node_fan_in"][-1] = t
            self.emitted[episode_index, t] = {key: array.copy() for key, array in columns.items()}
            views = {key: array.view() for key, array in columns.items()}
            for view in views.values():
                view.setflags(write=False)
            return views

        def reset_observation(**kwargs):
            nonlocal episode_index, start_objective, t
            t = 0
            columns.clear()
            raw, info = reset(**kwargs)
            start_objective = tuple(read_correction_root(
                env_runner.config.sampling_corpus_directory, info[ROOT_SHA256],
            ).objective_codes)
            episode_index = native_env.next_episode.local_episode_index - 1
            return observation(raw), {**info, EPISODE_INDEX: episode_index}

        def transition(action):
            nonlocal t
            raw, reward, terminated, truncated, info = advance(action)
            t += 1
            if episode_index == 0 and not self.failed and terminated:
                self.failed = True
                raise native.OwnerInternalError("test repair-tail failure")
            # Choose unequal, deterministic lengths within the native fixture's
            # minimum horizon, independent of the sampled actions.
            done = terminated if episode_index == 0 else t == 2 + episode_index % 2
            if done and not terminated:
                info = {
                    **info,
                    ENDING: native.Ending.STEP_LIMIT_REACHED,
                    OBJECTIVE: start_objective,
                    VIOLATIONS: (0,) * len(native.mapping_violation_keys()),
                    QUALITY_TARGET_PRESENT: False,
                }
            return observation(raw), float(t), done, truncated, info

        env_runner.curriculum.draw = draw
        native_env.reset = reset_observation
        native_env.step = transition

    def on_episode_start(self, *, episode, env_runner, **kwargs):
        episode.custom_data[EPISODE_SLOT] = env_runner.worker_index
        info = episode.get_infos(0)
        self.started.append((info[EPISODE_INDEX], info[ROOT_SHA256]))
        self.stages.append(episode.custom_data[EPISODE_CURRICULUM_STAGE])
        if env_runner.__dict__.pop("install_on_episode_start", False):
            # Stand in for a weight install that reaches the module after the
            # sample call has started and before the episode's first action.
            weights = env_runner.module.get_state()
            env_runner.set_state({COMPONENT_RL_MODULE: {
                name: weight + 1 if name.startswith("critic.") else weight
                for name, weight in weights.items()
            }})

    def on_episode_step(self, *, env_runner, rl_module, **kwargs):
        # A callback gets the sampler's module but not its rollout kernels.
        with kernel_choices() as choices, torch.random.fork_rng():
            rl_module.forward_inference(env_runner._cached_to_module)
        self.callback_kernel_choices.append(choices)

    def on_episode_end(self, *, episode, **kwargs):
        self.finished.append(episode.get_infos(0)[EPISODE_INDEX])


class CpuMaskProbe(CorrectionEnvRunner):
    def __init__(self, **kwargs):
        os.environ["CUDA_VISIBLE_DEVICES"] = "invalid-device"
        super().__init__(**kwargs)


def runner_audit(runner):
    return next(callback for callback in runner._callbacks if isinstance(callback, Audit))


_ROLLOUT_CPU = correction_actor._rollout_cpu


@contextmanager
def kernel_choices():
    """The actor's rollout-kernel choices made in this context and outside any
    nested one."""
    choices = []

    def record(rows):
        choices.append(_ROLLOUT_CPU(rows))
        return choices[-1]

    with patch.object(correction_actor, "_rollout_cpu", record):
        yield choices


def runner_reservations(algo, state):
    """Memory that a trial's placement requests from its saved config `state`, and
    that each runner actor of `algo` holds."""

    @ray.remote(num_cpus=0)
    def placement_in_trial(state):
        # A trial process derives placement from the saved config alone.
        with (
            patch.object(sampling, "_sealed_curricula", {}),
            patch.object(sampling, "_runner_footprints", {}),
        ):
            bundles = CorrectionPPO.default_resource_request(state).bundles
        return {bundle["memory"] for bundle in bundles if "memory" in bundle}

    placement = ray.get(placement_in_trial.remote(state))
    actors = set(algo.env_runner_group.foreach_env_runner(
        lambda runner: ray.get_runtime_context().get_assigned_resources()["memory"]
    ))
    return placement, actors


class ActorWithTestValues(CorrectionRLModule, ValueFunctionAPI):
    def compute_values(self, batch, embeddings=None):
        # Include the critic parameters in DDP's backward graph while supplying
        # values with a known terminal bootstrap for this fixture.
        critic = super().compute_values(batch, embeddings=embeddings)
        return 10 * (1 + batch[Columns.OBS]["global"][:, 1]) + 0 * critic

    def _forward_train(self, batch, **kwargs):
        behavior = CorrectionActionDistribution.from_logits(batch[Columns.ACTION_DIST_INPUTS])
        torch.testing.assert_close(
            behavior.logp(batch[Columns.ACTIONS]).float(), batch[Columns.ACTION_LOGP]
        )
        with patch.object(
            native, "candidate_set", side_effect=AssertionError("learner read native support")
        ):
            return super()._forward_train(batch, **kwargs)


class AuditLearner(CorrectionPPOTorchLearner):
    def before_gradient_based_update(self, **kwargs):
        super().before_gradient_based_update(**kwargs)
        self.row_visits = Counter()
        self.valid_counts = []

    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        mask = batch[Columns.LOSS_MASK]
        self.row_visits.update(map(tuple, batch[Columns.OBS]["global"][mask, :2].tolist()))
        local_count = mask.sum()
        self.valid_counts.append(local_count.item())
        global_count = local_count.clone()
        torch.distributed.all_reduce(global_count)
        reference = None
        if local_count:
            reference = PPOTorchLearner.compute_loss_for_module(
                self, module_id=module_id, config=config, batch=batch, fwd_out=fwd_out
            ).detach() * (2 * local_count / global_count)
        def audit_ppo(learner, upstream, **kwargs):
            loss = whole_episode_ppo_loss(learner, upstream, **kwargs)
            torch.testing.assert_close(
                loss.detach(), reference if reference is not None else loss.new_zeros(())
            )
            return loss

        with patch.dict(config.learner_config_dict, {PPO_LOSS_WEIGHTING: audit_ppo}):
            return super().compute_loss_for_module(
                module_id=module_id, config=config, batch=batch, fwd_out=fwd_out
            )


class SavedCorrectionPPO(CorrectionPPO):
    """RLlib's Algorithm constructor, with defaults that differ from its base's."""

    @classmethod
    def get_default_config(cls):
        return super().get_default_config().env_runners(num_env_runners=1)


class SiblingCorrectionPPO(CorrectionPPO):
    pass


class CustomInitCorrectionPPO(SavedCorrectionPPO):
    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)


class CustomNewCorrectionPPO(SavedCorrectionPPO):
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)


def expect_refusal(call, error_type=ValueError):
    try:
        call()
    except error_type as error:
        return str(error)
    raise AssertionError("expected a refusal")


class UnpicklableFilter:
    """A policies_to_train filter that owns a lock, so that neither pickle nor
    deepcopy can copy it, and that fails if a learner consults it."""

    def __init__(self):
        self.lock = Lock()

    def __call__(self, *args):
        with self.lock:
            raise AssertionError("a correction learner consulted policies_to_train")


def check_seal(config, directory, environment_config, other_config, binding):
    def seal(target, env_config=environment_config, curriculum=binding):
        return target.seal_sampling(
            corpus_directory=directory, environment_config=env_config, curriculum=curriculum,
            start_directory=starts_of(directory),
        )

    gpu_config = config.copy().learners(num_gpus_per_learner=1)
    assert "seal correction sampling" in expect_refusal(
        lambda: CorrectionPPO.default_resource_request(gpu_config)
    )
    assert "seal correction sampling" in expect_refusal(config.build_learner_group)
    assert "seal correction sampling" in expect_refusal(
        lambda: WholeEpisodeLearnerGroup(config=config)
    )
    with patch("ray.rllib.core.learner.torch.torch_learner.get_device", side_effect=AssertionError):
        assert "seal correction sampling" in expect_refusal(lambda: gpu_config.learner_class(
            config=gpu_config
        ).build())
    expect_refusal(lambda: setattr(config, "sampling_seal", "forged"), AttributeError)
    expect_refusal(lambda: seal(config, curriculum={"corpus_digest": binding.corpus_digest}), TypeError)
    expect_refusal(lambda: CorrectionCurriculumBinding(binding.corpus_digest, b"short"))
    expect_refusal(lambda: seal(config, curriculum=CorrectionCurriculumBinding(
        "00" * 32, binding.environment_fingerprint
    )))
    expect_refusal(lambda: seal(config, curriculum=CorrectionCurriculumBinding(
        binding.corpus_digest, b"f" * 32
    )))
    expect_refusal(lambda: seal(config, env_config=other_config))
    corrupt = native.ConfigBytes(environment_config.descriptor, b"bad", environment_config.digest)
    expect_refusal(lambda: seal(config, env_config=corrupt), native.CorrectionError)
    root_path = next((directory / "roots").iterdir())
    saved = root_path.read_bytes()
    root_path.write_bytes(b"bad")
    try:
        assert "does not match digest" in expect_refusal(lambda: seal(config))
    finally:
        root_path.write_bytes(saved)
    # The fragment is every runner's default quota, so sealing owns its int rule.
    bool_fragment = config.copy().env_runners(rollout_fragment_length=True)
    assert "positive int" in expect_refusal(lambda: seal(bool_fragment))

    seal(config)
    assert sampling.parse_sampling_identity(config.sampling_seal) == binding
    expect_refusal(lambda: vars(config.sampling_seal).clear(), TypeError)
    override = config.to_dict()
    override["_sampling_seal"] = ()
    assert "invalid correction sampling seal identity" in expect_refusal(
        lambda: CorrectionPPO.default_resource_request(override)
    )
    # A Tune override bypasses sealing; PPO's batch validation would loop
    # forever on a zero fragment, so a regression fails within a deadline.
    override = config.to_dict()
    override["rollout_fragment_length"] = 0
    faulthandler.dump_traceback_later(120, exit=True)
    try:
        assert "positive int" in expect_refusal(
            lambda: CorrectionPPO.default_resource_request(override)
        )
    finally:
        faulthandler.cancel_dump_traceback_later()
    gpu_config = config.copy().learners(num_gpus_per_learner=1)
    bundles = CorrectionPPO.default_resource_request(gpu_config).bundles
    assert sum(bundle.get("GPU", 0) for bundle in bundles) == 2
    vector_config = config.copy().env_runners(num_envs_per_env_runner=2)
    assert "one environment per runner" in expect_refusal(vector_config.validate)
    assert "one environment per runner" in expect_refusal(
        lambda: CorrectionEnvRunner(config=vector_config)
    )
    # RLlib would drop the episodes of a call that outlasts the timeout.
    assert "waits for every sample call" in expect_refusal(
        config.copy().env_runners(sample_timeout_s=600).validate,
        sampling.CorrectionSampleTimeoutError,
    )
    # Without either, RLlib skips the startup sync of the learner's weights.
    assert "must stay enabled" in expect_refusal(
        config.copy().env_runners(
            merge_env_runner_states=False, broadcast_env_runner_states=False
        ).validate,
        sampling.CorrectionWeightSyncError,
    )
    # Without an in-flight request, RLlib drops every weight sync.
    assert "must be at least 1" in expect_refusal(
        config.copy().env_runners(max_requests_in_flight_per_env_runner=0).validate,
        sampling.CorrectionWeightSyncError,
    )
    # Without a window for the acknowledgement, a training step's own weight
    # install would take every runner out of service.
    assert "must be positive" in expect_refusal(
        config.copy().fault_tolerance(env_runner_health_probe_timeout_s=0).validate,
        sampling.CorrectionWeightSyncError,
    )
    # Only the correction pipeline reads the delta-stored observations.
    list_episodes = config.copy().env_runners(episodes_to_numpy=False)
    assert "require episodes_to_numpy" in expect_refusal(lambda: CorrectionEnvRunner(config=list_episodes))
    custom_connector = config.copy().training(learner_connector=lambda *args: [])
    assert "custom learner connectors" in expect_refusal(
        lambda: custom_connector.build_learner_connector(OBSERVATION_SPACE, ACTION_SPACE)
    )
    # Validation and every construction refuse policies_to_train before they
    # copy the config, which a filter that owns a lock would break, and refuse
    # a per-module config: the single module's config is the top-level one.
    with_filter = config.copy().multi_agent(policies_to_train=UnpicklableFilter())
    with_override = config.copy().rl_module(
        algorithm_config_overrides_per_module={DEFAULT_MODULE_ID: {"gamma": 0.99}}
    )
    spaces = {DEFAULT_MODULE_ID: (OBSERVATION_SPACE, ACTION_SPACE)}
    for refused, rule in (
        (with_filter, "policies_to_train"),
        (with_override, "algorithm_config_overrides_per_module"),
    ):
        for construct in (
            refused.validate,
            lambda: refused.build_learner(spaces=spaces),
            lambda: refused.build_learner_group(spaces=spaces),
        ):
            assert rule in expect_refusal(construct)
    # A checkpoint's config state drops a deprecated -1, and None would read
    # as an unrecorded mode, so the sampling mode must be a bool.
    for mode in (-1, None, 1):
        assert "must be a bool" in expect_refusal(
            config.copy().env_runners(continuous_sampling=mode).validate
        )
    expect_refusal(config.copy().environment("CartPole-v1").build_learner_group)
    unchecked_start = config.copy().rl_module(rl_module_spec=RLModuleSpec(
        module_class=ActorWithTestValues, load_state_path="unchecked-module",
    ))
    assert "use warm_start_from_checkpoint" in expect_refusal(unchecked_start.validate)
    for evaluation in (
        {"evaluation_num_env_runners": 1},
        {"evaluation_interval": 1},
        {"evaluation_config": {"offline_evaluation_interval": 1}},
    ):
        assert "separate Validation path" in expect_refusal(
            config.copy().evaluation(**evaluation).validate
        )
    check_seal_restore(config)


def check_seal_restore(config):
    sealed = config.sampling_seal
    expect_refusal(lambda: sealed.__setstate__([b"forged"]), AttributeError)
    assert type(sealed) is str
    assert copy(sealed) == deepcopy(sealed)
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        assert pickle.loads(pickle.dumps(sealed, protocol)) == sealed

    binding = sampling.parse_sampling_identity(sealed)
    forged = sampling.encode_sampling_identity(CorrectionCurriculumBinding(
        "0" * 64, binding.environment_fingerprint
    ))
    override = config.to_dict()
    override["_sampling_seal"] = pickle.loads(pickle.dumps(forged))
    assert "differs from the sealed corpus digest" in expect_refusal(
        lambda: CorrectionPPO.default_resource_request(override)
    )
    direct = config.copy()
    direct._sampling_seal = deepcopy(forged)
    assert "differs from the sealed corpus digest" in expect_refusal(
        lambda: WholeEpisodeLearnerGroup(config=direct)
    )

    @ray.remote(num_cpus=0)
    def lookup_in_trial(config):
        return sampling.require_sampling_source(config)

    assert ray.get(lookup_in_trial.remote(config)) == sampling.require_sampling_source(config)


def sample_and_check_runner(runner):
    assert not torch.cuda.is_available()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert torch.get_num_threads() == 2
    assert next(runner.module.parameters()).device.type == "cpu"
    with kernel_choices() as sampler_choices:
        episodes = runner.sample() + runner.sample() + runner.sample()
    # The runner keeps no returned episode, only its metrics.
    assert not runner._done_episodes_for_metrics
    assert abs(runner.get_metrics()[EPISODE_LEN_MEAN] - 8 / 3) < 1e-12
    audit = runner_audit(runner)
    assert sampler_choices and all(sampler_choices)
    assert audit.callback_kernel_choices and all(audit.callback_kernel_choices)
    assert not any(map(any, audit.callback_kernel_choices))
    draws = runner.config.env_config["test_draws"]
    assert audit.failed
    assert audit.started == list(enumerate(draws[:4]))
    assert audit.finished == [1, 2, 3]
    for episode in episodes:
        check_stored_observations(episode, audit.emitted)
    cursor = runner.next_episode
    assert (cursor.run_seed, cursor.env_runner_index, cursor.vector_index) == (
        runner.config.seed, 1, 0
    )
    assert cursor.local_episode_index == 4
    env = runner.env
    runner.config.env_runners(num_envs_per_env_runner=2)
    try:
        assert "one environment per runner" in expect_refusal(runner.make_env)
        assert runner.env is env
        assert not env.closed
    finally:
        runner.config.env_runners(num_envs_per_env_runner=1)
    return episodes


def check_quota_caller_errors(algo):
    """A quota that is not an int or exceeds the one-step fragment Ray sized the
    runner for, or a live fragment that is not positive, is a caller error:
    RLlib's fault-aware apply exits the runner before it draws an episode."""
    group = algo.env_runner_group

    def live_fragment(length):
        def call(runner):
            runner.config.update_from_dict({"rollout_fragment_length": length})
            return runner.sample()
        return call

    for call in (
        lambda runner: runner.sample(num_timesteps=6),
        lambda runner: runner.sample(num_episodes=0.5),
        live_fragment(6),
        live_fragment(0),
    ):
        assert group.num_healthy_remote_workers() == 1
        assert group.foreach_env_runner(call, timeout_seconds=30) == []
        assert group.num_healthy_remote_workers() == 0
        # Ray restarts the actor; RLlib brings it back once it answers a probe.
        deadline = monotonic() + 60
        while not algo.restore_env_runners(group):
            assert monotonic() < deadline
            sleep(0.5)


def whole(row):
    """A stored or batched observation row as a whole array."""
    return np.asarray(row.materialize() if isinstance(row, ColumnDelta) else row)


def check_stored_observations(episode, emitted):
    """The runner's stored deltas restore every observation's emitted bytes.

    A later ragged column equal to the first observation's is that stored
    array itself, and only a column that differs is a delta.
    """
    index = episode.get_infos(0)[EPISODE_INDEX]
    columns = episode.observations.data
    rows = {key: list(column) for key, column in columns.items()}
    deltas = 0
    for t in range(len(episode) + 1):
        assert rows.keys() == emitted[index, t].keys()
        for key, expected in emitted[index, t].items():
            stored = rows[key][t]
            actual = whole(stored)
            assert actual.dtype == expected.dtype and actual.shape == expected.shape, key
            assert actual.tobytes() == expected.tobytes(), key
            if t and isinstance(columns[key], RaggedBatch):
                initial = emitted[index, 0][key]
                if expected.shape == initial.shape and expected.tobytes() == initial.tobytes():
                    assert stored is rows[key][0], (key, t)
                else:
                    assert isinstance(stored, ColumnDelta), (key, t)
                    deltas += 1
    # The fixture's audit changes a node column at every step.
    assert deltas >= len(episode)
    # The cache of the last observation would carry a whole copy of it.
    assert episode._last_added_observation is None


def check_batch(config, episodes):
    assert [len(episode) for episode in episodes] == [3, 2, 3]
    for episode in episodes:
        assert episode.is_terminated and not episode.is_truncated and episode.t_started == 0
        assert episode.get_infos(0)[EPISODE_INDEX] > 0
        observations = episode.get_observations()
        np.testing.assert_array_equal(observations["global"][:, 1], np.arange(len(episode) + 1))
        assert [
            whole(row)[-1] for row in observations["node_fan_in"]
        ] == list(range(len(episode) + 1))

    module = config.get_multi_rl_module_spec(spaces={
        DEFAULT_MODULE_ID: (OBSERVATION_SPACE, ACTION_SPACE)
    }).build()
    connector = config.build_learner_connector(OBSERVATION_SPACE, ACTION_SPACE, device="cpu")
    assert "terminated episodes" in expect_refusal(
        lambda: connector(rl_module=module, batch={}, episodes=[episodes[0][:1]])
    )

    with patch.object(native, "candidate_set", side_effect=AssertionError("learner rebuilt support")):
        batch = connector(rl_module=module, batch={}, episodes=episodes)[DEFAULT_MODULE_ID]
        module[DEFAULT_MODULE_ID].forward_train(materialize_on_device(batch))
    assert all(batch[Columns.LOSS_MASK])
    inputs = batch[Columns.ACTION_DIST_INPUTS]
    assert isinstance(inputs["anchor"], RaggedBatch)
    assert isinstance(inputs["value"], RaggedBatch)
    assert isinstance(inputs[CANDIDATE_SET]["features"], RaggedBatch)
    assert torch.equal(inputs["taken_anchor"], batch[Columns.ACTIONS][:, 0])

    row = 0
    for episode in episodes:
        n = len(episode)
        expected = np.asarray(episode.get_rewards())[::-1].cumsum()[::-1].copy()
        np.testing.assert_array_equal(batch[Postprocessing.VALUE_TARGETS][row:row + n], expected)
        assert batch[Columns.TERMINATEDS][row:row + n].tolist() == [False] * (n - 1) + [True]
        obs = episode.get_observations(slice(0, n))
        for t in range(n):
            anchor, value = batch[Columns.ACTIONS][row].tolist()
            recorded = episode.get_extra_model_outputs(Columns.ACTION_DIST_INPUTS, t)
            raw = {key: whole(column[t]) for key, column in obs.items()}
            expected = native.candidate_set(contract_observation(raw), anchor)
            assert inputs["anchor"][row].dtype == inputs["value"][row].dtype == torch.float32
            assert inputs["anchor"][row].numel() == np.count_nonzero(raw["node_movable"] == 1)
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


def main(fixture, scratch):
    # Keep Ray's scratch directory local even when the checkout path would
    # exceed the length limit for Unix socket names.
    check_lossless_checkpoint_weights()
    check_continuous_dispatch()
    check_abandoned_writer()
    fd = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY)
    try:
        native_config, other_config, binding, roots = prepare_corpus(
            scratch / "corpus", fixture, starts_of(scratch / "corpus"), export_ready=True)
        ray.init(
            address="local", num_cpus=3, num_gpus=0, object_store_memory=100 * 1024 * 1024,
            include_dashboard=False, _temp_dir=f"/proc/{os.getpid()}/fd/{fd}/ray",
        )
        check_training(scratch, native_config, other_config, binding, roots)
        check_learner_acting(scratch, native_config, binding, roots)
        check_acting_exclusion(scratch, native_config, binding, roots)
    finally:
        ray.shutdown()
        os.close(fd)


def check_training(scratch, native_config, other_config, binding, roots):
    seed, draws, draw_sequence = choose_run_seed(scratch / "corpus", native_config, roots)
    blob_store = scratch / "checkpoint_blobs"
    blob_store.mkdir()
    config = (
        CorrectionPPOConfig()
        .environment(env_config={"test_draws": draws})
        .env_runners(env_runner_cls=CpuMaskProbe, num_env_runners=1, rollout_fragment_length=1)
        .learners(learner_class=AuditLearner, num_learners=2, num_gpus_per_learner=0)
        .rl_module(rl_module_spec=RLModuleSpec(module_class=ActorWithTestValues))
        .training(train_batch_size_per_learner=2, minibatch_size=2, num_epochs=2, lambda_=1.0)
        .reporting(min_train_timesteps_per_iteration=11)
        .fault_tolerance(restart_failed_env_runners=True, delay_between_env_runner_restarts_s=0)
        .callbacks(Audit)
        .debugging(seed=seed)
        .checkpoint_provenance(blob_store=blob_store)
    )
    check_seal(config, scratch / "corpus", native_config, other_config, binding)
    storage = StorageContext(
        storage_path=str(scratch), experiment_dir_name="correction", trial_dir_name="cpu"
    )
    algo = SavedCorrectionPPO(config=config, storage=storage)
    reserved = sampling.runner_memory(config)
    try:
        assert runner_reservations(algo, config.to_dict()) == ({reserved}, {reserved})
        check_evaluation_runner_refusal(algo)
        group = algo.env_runner_group
        episodes, = group.foreach_env_runner(sample_and_check_runner)
        check_batch(config, episodes)

        def runner_weights():
            state, = group.foreach_env_runner(
                lambda runner: runner.get_state(components=COMPONENT_RL_MODULE)
            )
            return state[COMPONENT_RL_MODULE]

        before = runner_weights()
        for first in (4, 8):
            trained_metric = (LEARNER_RESULTS, ALL_MODULES, NUM_ENV_STEPS_TRAINED_LIFETIME)
            previous_count = algo.metrics.peek(trained_metric, default=0)
            # The sampler drops any call that outlasts the timeout it receives.
            with patch.object(
                ppo, "synchronous_parallel_sample", wraps=ppo.synchronous_parallel_sample
            ) as sample:
                algo.train()
            assert sample.call_args_list and all(
                call.kwargs["sample_timeout_s"] is None for call in sample.call_args_list
            )
            # One update trains ten real rows and allocates sixteen tensor
            # rows. A threshold of eleven requires two updates.
            assert algo.metrics.peek(trained_metric) - previous_count == 20
            result = algo.learner_group.foreach_learner(
                lambda learner: (learner.row_visits, learner.valid_counts)
            )
            visits = [response.get() for response in result]
            counts = sum((counter for counter, _ in visits), Counter())
            assert counts == {
                (episode, t): 2
                for episode in (first + 2, first + 3)
                for t in range(2 + episode % 2)
            }
            sizes_by_rank = sorted((sizes for _, sizes in visits), key=sum)
            assert [sizes[:2] for sizes in sizes_by_rank] == [[2, 0], [2, 1]]
            assert [sum(sizes[2:]) for sizes in sizes_by_rank] == [2, 3]

            after = runner_weights()
            trained = algo.learner_group.get_weights()[DEFAULT_MODULE_ID]
            for name, weights in after.items():
                np.testing.assert_array_equal(weights, trained[name])
            assert any(not np.array_equal(weights, before[name]) for name, weights in after.items())
            before = after
        eligible = sum(
            cell.geometry_band is cell.burden_band is CurriculumBand.LOW
            for cell in (algo.curriculum.root(root).cell for root in draws[1:12])
        )
        assert algo.curriculum_state.window == (False,) * eligible
        check_restart(algo, scratch, draws)
        cursor_state = algo.get_state(components=COMPONENT_EPISODE_CURSORS)
        assert cursor_state[COMPONENT_EPISODE_CURSORS]["next_indices"] == [16]
        assert COMPONENT_EPISODE_CURSORS not in algo.get_state(
            not_components=COMPONENT_EPISODE_CURSORS
        )
        curriculum_state = {
            **algo.curriculum_state.get_state(),
            "stage": int(CurriculumStage.EXPANSION),
            "window": [False] * 59 + [True] * 340,
        }
        algo.set_state({COMPONENT_CURRICULUM: curriculum_state})
        assert algo.get_state(components=COMPONENT_CURRICULUM)[COMPONENT_CURRICULUM] == curriculum_state
        checkpoint = algo.save_to_path(scratch / "algorithm_checkpoint")
        check_checkpoint_requires_components(algo, Path(checkpoint), {
            COMPONENT_EPISODE_CURSORS: cursor_state[COMPONENT_EPISODE_CURSORS],
            COMPONENT_CURRICULUM: curriculum_state,
            COMPONENT_TRAINING_STATE: algo.training_state.get_state(),
        })
        check_checkpoint_authentication(algo, Path(checkpoint))
        check_reporting(algo, scratch / "corpus", roots[0])
        check_source_verification(config, scratch / "corpus", roots[0])
        weights = algo.learner_group.get_weights()[DEFAULT_MODULE_ID]
        iteration = algo.training_iteration
        check_failed_learner_restore(algo, checkpoint)
        # A successful restore clears the failed-restore flag. Then move the
        # curriculum window away from the checkpoint's, so a refused resume
        # that installed any saved state would change it.
        algo.restore_from_path(checkpoint)
        assert not algo._checkpoint_restore_failed
        curriculum = algo.curriculum_state.get_state()
        moved = [not success for success in curriculum["window"]] or [True]
        algo.curriculum_state.set_state({**curriculum, "window": moved})
        # Tune's Trainable.restore would reset this counter.
        assert algo.iteration > 0
        for resume in (lambda: algo.restore_from_path(checkpoint),
                       lambda: algo.restore(str(checkpoint))):
            check_resume_receipts(scratch / "corpus", resume, lambda: live_state(algo))
        checked_once(lambda: algo.restore(str(checkpoint)))
        checked_once(lambda: algo.restore_from_path(checkpoint))
        check_constructor_contract(algo, scratch / "constructor_shapes", blob_store)
    finally:
        algo.stop()

    with patch("ray.tune.trainable.trainable.DEFAULT_STORAGE_PATH", str(scratch / "resumed")), patch.object(
        sampling, "_sealed_curricula", {}
    ):
        # A standalone restore checks the saved source's starts before it
        # constructs the algorithm and RLlib builds runners, which would
        # hide a runner's refusal.
        with patch.object(CorrectionPPO, "setup",
                          side_effect=AssertionError("constructed before its source check")):
            check_resume_receipts(scratch / "corpus", lambda: CorrectionPPO.from_checkpoint(
                checkpoint, blob_store=blob_store))
            # Like RLlib, it constructs only a subclass of the class it is
            # called on.
            assert "SavedCorrectionPPO is not a SiblingCorrectionPPO" in expect_refusal(
                lambda: SiblingCorrectionPPO.from_checkpoint(checkpoint, blob_store=blob_store),
                CorrectionCheckpointError,
            )
            check_refused_configs(checkpoint, blob_store, config)
        check_prepared_configs(checkpoint, blob_store, config)
        # Without a caller config it resumes the saved one, and every caller
        # keyword reaches the restore.
        restored = []
        restore_from_path = SavedCorrectionPPO.restore_from_path

        def restore_with_option(self, path, *, restore_option=None, **kwargs):
            restored.append(restore_option)
            return restore_from_path(self, path, **kwargs)

        with patch.object(SavedCorrectionPPO, "restore_from_path", restore_with_option):
            resumed = checked_once(lambda: CorrectionPPO.from_checkpoint(
                checkpoint, blob_store=blob_store, restore_option="reached"))
    try:
        assert runner_reservations(resumed, config.to_dict()) == ({reserved}, {reserved})
        assert type(resumed) is SavedCorrectionPPO and restored == ["reached"]
        assert Path(resumed.config.checkpoint_blob_store) == blob_store.resolve()
        assert resumed.training_iteration == iteration
        assert resumed.episode_cursors.get_state() == cursor_state[COMPONENT_EPISODE_CURSORS]
        assert resumed.curriculum_state.get_state() == curriculum_state
        for name, weight in resumed.learner_group.get_weights()[DEFAULT_MODULE_ID].items():
            np.testing.assert_array_equal(weight, weights[name])
        resumed.train()
        (starts, stages), = resumed.env_runner_group.foreach_env_runner(
            lambda runner: (runner_audit(runner).started, runner_audit(runner).stages)
        )
        expected = (
            draw_sequence(seed, CurriculumStage.EXPANSION, start=16, count=1)
            + draw_sequence(seed, CurriculumStage.HARD, start=17, count=3)
        )
        assert starts == list(enumerate(expected, start=16))
        assert stages == [CurriculumStage.EXPANSION] + [CurriculumStage.HARD] * 3
        assert resumed.episode_cursors.get_state()["next_indices"] == [20]
        assert resumed.curriculum_state.stage is CurriculumStage.HARD
        assert resumed.curriculum_state.window == (False,) * 3

        def sample_stage(runner):
            episode, = runner.sample(num_episodes=1)
            return episode.custom_data[EPISODE_CURRICULUM_STAGE], episode.get_infos(0)

        (stage, info), = resumed.env_runner_group.foreach_env_runner(sample_stage)
        assert stage is CurriculumStage.HARD and info[EPISODE_INDEX] == 20
        expected, = draw_sequence(seed, CurriculumStage.HARD, start=20, count=1)
        assert info[ROOT_SHA256] == expected
        assert resumed.episode_cursors.get_state()["next_indices"] == [21]
        check_quota_caller_errors(resumed)
        assert resumed.episode_cursors.get_state()["next_indices"] == [21]

        ray.kill(resumed.episode_cursors.handle)
        assert resumed.env_runner_group.foreach_env_runner(
            lambda runner: runner.sample(num_episodes=1), timeout_seconds=30
        ) == []
        assert "cursor service is unavailable" in expect_refusal(
            resumed.train, CorrectionCursorServiceError
        )
        expect_refusal(resumed.training_step, CorrectionCursorServiceError)
    finally:
        resumed.stop()

    check_partial_batch_refusal(config, storage, Path(checkpoint), weights)
    check_continuous_sampling(config, storage)
    check_checkpoint_refuses_other_corpus(config, native_config, checkpoint, storage, scratch)


class ServingLearner(CorrectionPPOTorchLearner):
    served = 0

    @ray.method(concurrency_group=ACTING_GROUP)
    def act(self, observations, seed):
        ServingLearner.served += 1
        return super().act(observations, seed)


def check_abandoned_writer():
    """A learner call that gives up waiting for the lock lets queued requests in.

    One request holds the learner's lock and a learner call waits behind it.
    A second request arrives and waits behind the call. Then only the call
    is woken, and it gives up. The second request must then get in while the
    first still holds the lock.
    """
    exclusion = LearnerStateExclusion()
    gives_up = threading.Event()

    class CountingCondition(threading.Condition):
        waiting = 0

        def wait(self, timeout=None):
            self.waiting += 1
            try:
                woken = super().wait(timeout)
            finally:
                self.waiting -= 1
            if gives_up.is_set() and threading.current_thread() is writer:
                raise RuntimeError("the learner call gives up")
            return woken

    condition = exclusion._condition = CountingCondition()
    holding, release, late = threading.Event(), threading.Event(), threading.Event()

    def hold():
        with exclusion.acting():
            holding.set()
            release.wait()

    def write():
        with suppress(RuntimeError), exclusion.changing_state():
            pass

    def arrive_late():
        with exclusion.acting():
            late.set()

    def waiters(count):
        deadline = monotonic() + 10
        while condition.waiting != count:
            assert monotonic() < deadline, f"expected {count} waiters"
            sleep(0.001)

    # Daemon threads: a request left blocked must not keep the check alive.
    holder = threading.Thread(target=hold, daemon=True)
    writer = threading.Thread(target=write, daemon=True)
    queued = threading.Thread(target=arrive_late, daemon=True)
    holder.start()
    holding.wait()
    writer.start()
    waiters(1)
    queued.start()
    waiters(2)
    gives_up.set()
    with condition:
        # Waiters wake in arrival order: this wakes only the learner call.
        condition.notify(1)
    writer.join(10)
    try:
        assert late.wait(10), "a request queued behind an abandoned learner call stayed blocked"
    finally:
        release.set()
        holder.join(10)
        queued.join(10)


def check_learner_acting(scratch, native_config, binding, roots):
    """Runners act through their learner, and a restored runner is bound again."""
    seed, _, _ = choose_run_seed(scratch / "corpus", native_config, roots)
    blob_store = scratch / "acting_blobs"
    blob_store.mkdir()
    dies_when_bound = scratch / "acting_dies_when_bound"
    binds_late = scratch / "acting_binds_late"

    class RestoredRunner(CorrectionEnvRunner):
        def bind_acting_learner(self, learner):
            # A runner that dies again, or acknowledges only after the restore
            # timeout, while the algorithm restores it.
            if dies_when_bound.exists():
                os._exit(3)
            if binds_late.exists():
                sleep(3 * RESTORE_TIMEOUT_S)
            return super().bind_acting_learner(learner)

    config = (
        CorrectionPPOConfig()
        # Two runners, one per learner, so that every update has an episode
        # for each learner.
        .env_runners(env_runner_cls=RestoredRunner, num_env_runners=2, num_cpus_per_env_runner=0.5,
                     rollout_fragment_length=1, sample_timeout_s=None)
        .learners(learner_class=ServingLearner, num_learners=2, num_cpus_per_learner=1,
                  num_gpus_per_learner=0)
        .training(train_batch_size_per_learner=2, minibatch_size=2, num_epochs=1)
        .fault_tolerance(restart_failed_env_runners=True, delay_between_env_runner_restarts_s=0,
                         env_runner_restore_timeout_s=RESTORE_TIMEOUT_S)
        .debugging(seed=seed)
        .checkpoint_provenance(blob_store=blob_store)
        .place_sampling_forward(SamplingForward.LEARNER)
    )
    config.seal_sampling(
        corpus_directory=scratch / "corpus", environment_config=native_config, curriculum=binding,
        start_directory=starts_of(scratch / "corpus"),
    )
    assert "requires remote learners" in expect_refusal(config.copy().learners(num_learners=0).validate)
    assert "sample_timeout_s must be None" in expect_refusal(
        config.copy().env_runners(sample_timeout_s=60.0).validate
    )
    # Dict ingestion and saved state set the attribute without the setter.
    # Validation and learner construction both refuse it.
    as_string = {"_sampling_forward": SamplingForward.LEARNER.value}
    from_dict = config.copy(copy_frozen=False).update_from_dict(as_string)
    from_state = CorrectionPPOConfig.from_state({**config.get_state(), **as_string})
    for refused in (from_dict.validate, from_state.validate, from_dict.build_learner_group,
                    from_state.build_learner):
        assert "must be a SamplingForward" in expect_refusal(refused)
    storage = StorageContext(
        storage_path=str(scratch), experiment_dir_name="correction", trial_dir_name="acting"
    )
    algo = CorrectionPPO(config=config, storage=storage)
    try:
        group = algo.env_runner_group
        served = lambda: [r.get() for r in algo.learner_group.foreach_learner(lambda l: type(l).served)]
        episodes = group.foreach_env_runner(lambda runner: runner.sample(num_episodes=1)[0])
        assert served() == [len(episode) for episode in episodes]
        episode = episodes[0]

        # Each learner acts and records values as the CPU forward of its own
        # weights with the same seed.
        actor = CorrectionActor(Path(correction_module.__file__).with_name(OPERATION_TABLE_FILENAME))
        critic = ScalarCritic(actor.core.encoder.pool_width)
        weights = algo.learner_group.get_weights()[DEFAULT_MODULE_ID]
        for part, prefix in ((actor, "actor."), (critic, "critic.")):
            part.load_state_dict({
                name.removeprefix(prefix): torch.tensor(weight)
                for name, weight in weights.items() if name.startswith(prefix)
            })
        observations = {
            key: torch.from_numpy(np.array(whole(column)))[None] if key in ("global", CLOCK)
            else RaggedBatch([torch.from_numpy(np.array(whole(column)))])
            for key, column in episode.get_observations(1).items()
        }
        with torch.no_grad():
            local = correction_module.act(
                actor, critic, observations, torch.Generator().manual_seed(5)
            )
        for learner in algo.learner_group.foreach_learner(
            lambda learner: ray.get_runtime_context().current_actor
        ):
            remote = ray.get(learner.get().act.remote(observation_arrays(observations), 5))
            for key in (Columns.ACTIONS, Columns.ACTION_LOGP, Columns.VF_PREDS):
                assert torch.equal(remote[key], local[key])
            for factor in ("anchor", "value"):
                for row, expected in zip(remote[Columns.ACTION_DIST_INPUTS][factor],
                                         local[Columns.ACTION_DIST_INPUTS][factor], strict=True):
                    assert torch.equal(row, expected)
        algo.train()

        # Ray restarts a crashed runner without its learner. It refuses to act
        # until the algorithm restores it and it acknowledges its binding. A
        # runner that dies or does not acknowledge while it is restored is not
        # reported as restored, and stays out of service until a later restore
        # binds it.
        def crash_runner_2():
            assert group.foreach_env_runner(
                lambda runner: os._exit(3), remote_worker_ids=[2], timeout_seconds=30
            ) == []

        def restore_runner_2():
            deadline = monotonic() + 120
            while algo.restore_env_runners(group) != [2]:
                assert monotonic() < deadline, "the algorithm did not restore the crashed runner"
                sleep(0.1)

        def restore_unbound(failure):
            failure.touch()
            restored = algo._counters["total_num_restored_workers"]
            deadline = monotonic() + 120
            while algo._counters["total_num_restored_workers"] == restored:
                assert algo.restore_env_runners(group) == [], "an unbound runner was reported restored"
                assert monotonic() < deadline, "Ray did not restart the crashed runner"
                sleep(0.1)
            failure.unlink()
            assert group.num_healthy_remote_workers() == 1

        crash_runner_2()
        restore_unbound(dies_when_bound)
        restore_runner_2()
        crash_runner_2()
        restore_unbound(binds_late)
        # The late binding completes before the next restore's ping.
        restore_runner_2()
        assert group.num_healthy_remote_workers() == 2
        before = served()
        episode, = group.foreach_env_runner(
            lambda runner: runner.sample(num_episodes=1)[0], remote_worker_ids=[2]
        )
        assert [now - then for now, then in zip(served(), before)] == [0, len(episode)]

        def unbound(runner):
            runner.make_module()
            return expect_refusal(lambda: runner.sample(num_episodes=1), SamplingForwardError)

        message, = group.foreach_env_runner(unbound, remote_worker_ids=[1])
        assert "not been bound" in message

        # Only the sampler's action forward goes to the learner: the unbound
        # runner's module still acts on its own CPU, without a learner call.
        before = served()
        actions, = group.foreach_env_runner(
            lambda runner: runner.module.forward_exploration({Columns.OBS: observations})[
                Columns.ACTIONS
            ],
            remote_worker_ids=[1],
        )
        assert actions.shape == (1, 2) and served() == before

        # Acting is never called from inside a learner group call, which
        # reaches a learner through its `apply`. It fails instead of waiting
        # for the call that holds the learner.
        arrays = observation_arrays(observations)
        for learner in algo.learner_group.foreach_learner(
            lambda learner: ray.get_runtime_context().current_actor
        ):
            call = learner.get().apply.remote(lambda learner: learner.act(arrays, 5))
            expect_refusal(lambda: ray.get(call, timeout=60), LearnerStateReentryError)
    finally:
        algo.stop()


def check_acting_exclusion(scratch, native_config, binding, roots):
    """Two runners act inside one learner at once, and an update waits for both.

    Three runners share the learner, so it has three acting slots. While the
    driver holds them, the learner keeps each acting request inside its
    native candidate query until the driver releases that request. Runners 1
    and 2 sample, and both their requests must be held at once. One runner is then
    killed with its request still held, and an update is issued. The
    learner's lock reports each thread that waits on it. Once the update
    waits there, a new acting request arrives in the third slot and must
    wait behind it. The
    driver then releases the held requests one at a time. The update must
    begin only after the end of both protected forwards, and the late
    request only after the update.
    """
    directory = scratch / "acting_barrier"
    directory.mkdir()
    hold, armed = directory / "hold", directory / "armed"

    def update_markers():
        return sorted(path.name for path in directory.glob("update-*"))

    class ReportingCondition(threading.Condition):
        """The learner lock's condition, reporting each wait once armed."""

        def __init__(self, role):
            super().__init__()
            self._role = role

        def wait(self, timeout=None):
            if armed.exists():
                waiting = "writer" if getattr(self._role, "writer", False) else "reader"
                (directory / f"{waiting}-waiting").touch()
            return super().wait(timeout)

    class BarrierLearner(CorrectionPPOTorchLearner):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            query = correction_module._native_candidates
            forward = correction_learner.act
            requests = itertools.count()
            held = threading.local()

            def held_query(*args):
                if hold.exists():
                    held.request = next(requests)
                    (directory / f"inside-{held.request}").touch()
                    while not (directory / f"release-{held.request}").exists():
                        sleep(0.01)
                return query(*args)

            def protected_forward(*args, **kwargs):
                result = forward(*args, **kwargs)
                request = getattr(held, "request", None)
                if request is not None:
                    del held.request
                    (directory / f"done-{request}").touch()
                return result

            def reporting_forward(actor, critic, observations, generator):
                if generator.initial_seed() == LATE_SEED:
                    (directory / f"late-after-{'-'.join(update_markers())}").touch()
                return protected_forward(actor, critic, observations, generator)

            correction_module._native_candidates = held_query
            correction_learner.act = reporting_forward
            self._role = threading.local()
            self._state_exclusion._condition = ReportingCondition(self._role)

        def apply(self, func, *args, **kwargs):
            self._role.writer = True
            try:
                return super().apply(func, *args, **kwargs)
            finally:
                self._role.writer = False

        def update(self, **kwargs):
            inside = len(list(directory.glob("inside-*")))
            done = len(list(directory.glob("done-*")))
            (directory / f"update-{inside}-{done}").touch()
            return super().update(**kwargs)

    seed, _, _ = choose_run_seed(scratch / "corpus", native_config, roots)
    blob_store = scratch / "exclusion_blobs"
    blob_store.mkdir()
    config = (
        CorrectionPPOConfig()
        .env_runners(num_env_runners=3, num_cpus_per_env_runner=0.5, rollout_fragment_length=1,
                     sample_timeout_s=None)
        .learners(learner_class=BarrierLearner, num_learners=1, num_cpus_per_learner=1,
                  num_gpus_per_learner=0)
        .training(train_batch_size_per_learner=3, minibatch_size=3, num_epochs=1)
        .fault_tolerance(restart_failed_env_runners=True, delay_between_env_runner_restarts_s=0)
        .debugging(seed=seed)
        .checkpoint_provenance(blob_store=blob_store)
        .place_sampling_forward(SamplingForward.LEARNER)
    )
    config.seal_sampling(
        corpus_directory=scratch / "corpus", environment_config=native_config, curriculum=binding,
        start_directory=starts_of(scratch / "corpus"),
    )
    storage = StorageContext(
        storage_path=str(scratch), experiment_dir_name="correction", trial_dir_name="exclusion"
    )
    algo = CorrectionPPO(config=config, storage=storage)
    try:
        group = algo.env_runner_group
        sample = lambda worker: group.foreach_env_runner(
            lambda runner: runner.sample(num_episodes=1)[0], remote_worker_ids=[worker]
        )
        episodes = sample(1) + sample(2)
        learner_group_digest = algo.learner_group.weights_digest()
        pids = group.foreach_env_runner(lambda runner: os.getpid())
        (learner,) = [result.get() for result in algo.learner_group.foreach_learner(
            lambda learner: ray.get_runtime_context().current_actor
        )]
        arrays = observation_arrays({
            key: torch.from_numpy(np.array(whole(column)))[None] if key in ("global", CLOCK)
            else RaggedBatch([torch.from_numpy(np.array(whole(column)))])
            for key, column in episodes[0].get_observations(0).items()
        })

        def wait_for(name, refusal):
            deadline = monotonic() + 60
            while not (directory / name).exists():
                assert monotonic() < deadline, refusal
                sleep(0.01)

        hold.touch()
        with ThreadPoolExecutor(3) as pool:
            try:
                sampling = [pool.submit(sample, worker) for worker in (1, 2)]
                for request in (0, 1):
                    wait_for(f"inside-{request}", "the runners' requests were not inside act at once")
                # Later requests run without being held.
                hold.unlink()
                os.kill(pids[1], signal.SIGKILL)
                # The group's update reads the learners' weights digest in a
                # learner call of its own before the update call. That read
                # is answered here, so the update is the call that waits.
                algo.learner_group.weights_digest = lambda: learner_group_digest
                armed.touch()
                update = pool.submit(
                    algo.learner_group.update, episodes=episodes,
                    timesteps={NUM_ENV_STEPS_SAMPLED_LIFETIME: 0}, num_epochs=1,
                )
                wait_for("writer-waiting", "the update did not wait for the acting requests")
                late = learner.act.remote(arrays, LATE_SEED)
                wait_for("reader-waiting", "a request arriving after the update did not wait behind it")
                for request in (0, 1):
                    assert update_markers() == [], (
                        f"the update ran while acting requests were inside act: {update_markers()}"
                    )
                    (directory / f"release-{request}").touch()
                    wait_for(f"done-{request}", "a released acting request did not finish")
            finally:
                # Held requests would otherwise keep the pool from shutting down.
                hold.unlink(missing_ok=True)
                for request in (0, 1):
                    (directory / f"release-{request}").touch()
            update.result(timeout=120)
            ray.get(late, timeout=120)
            sampling[0].result(timeout=120)
            sampling[1].result(timeout=120)
        # update-{requests inside act}-{requests done} when the update began
        assert update_markers() == ["update-2-2"], (
            f"the update ran while acting requests were inside act: {update_markers()}"
        )
        late_markers = sorted(path.name for path in directory.glob("late-*"))
        assert late_markers == ["late-after-update-2-2"], (
            f"a request arriving after the waiting update ran before it: {late_markers}"
        )
    finally:
        algo.stop()


def check_checkpoint_refuses_other_corpus(config, native_config, checkpoint, storage, scratch):
    directory = scratch / "other_corpus"
    shutil.copytree(config.sampling_corpus_directory, directory)
    for split in Split:
        path = directory / f"{split.value.lower()}.manifest.json"
        manifest = codec.decode_json(path.read_bytes())
        manifest["corpus_seed"] += 1
        path.write_bytes(codec.canonical_bytes(manifest))
    expected = sampling.parse_sampling_identity(config.sampling_seal)
    corpus = CorrectionCorpus.open(directory)
    corpus.verify_starts(directory, workers=1)
    other_config = config.copy().learners(num_learners=0)
    other_config._sampling_seal = None
    other_config.seal_sampling(
        corpus_directory=directory,
        environment_config=native_config,
        curriculum=CorrectionCurriculumBinding(corpus.digest, expected.environment_fingerprint),
    )
    algo = CorrectionPPO(config=other_config, storage=storage)
    try:
        state = algo.episode_cursors.get_state()
        with patch.object(algo, "_restore_checkpoint_learners", side_effect=AssertionError("restored")):
            assert "differs from the running seal" in expect_refusal(
                lambda: algo.restore_from_path(checkpoint)
            )
            assert "differs from the running seal" in expect_refusal(
                lambda: algo.warm_start_from_checkpoint(checkpoint)
            )
            assert "differs from the running seal" in expect_refusal(
                lambda: algo.restore_from_path(
                    Path(checkpoint) / COMPONENT_EPISODE_CURSORS, component=COMPONENT_EPISODE_CURSORS,
                )
            )
        assert algo.episode_cursors.get_state() == state
    finally:
        algo.stop()


def check_evaluation_runner_refusal(algo):
    evaluation = algo.evaluation_config
    assert evaluation.in_evaluation
    assert evaluation.sampling_seal == algo.config.sampling_seal
    assert evaluation.env is sampling.SealedCorrectionEnv
    assert evaluation.env_config == algo.config.env_config
    cursor_state = algo.episode_cursors.get_state()
    actor = ray.remote(num_cpus=0)(CorrectionEnvRunner).remote(
        config=evaluation, worker_index=1, num_workers=1
    )
    try:
        assert "separate Validation path" in expect_refusal(
            lambda: ray.get(actor.sample.remote(num_episodes=1), timeout=30),
            ray.exceptions.RayActorError,
        )
        assert algo.episode_cursors.get_state() == cursor_state
    finally:
        ray.kill(actor)


def check_checkpoint_requires_components(algo, checkpoint, states):
    for name in (*states, COMPONENT_LEARNER_GROUP):
        directory = checkpoint / name
        moved = directory.with_suffix(".moved")
        directory.rename(moved)
        try:
            assert name in expect_refusal(lambda: algo.restore_from_path(checkpoint), CorrectionCheckpointError)
            assert name in expect_refusal(
                lambda: CorrectionPPO.from_checkpoint(
                    checkpoint, blob_store=algo.config.checkpoint_blob_store,
                )
            )
        finally:
            moved.rename(directory)
    for name in (COMPONENT_EPISODE_CURSORS, COMPONENT_CURRICULUM):
        algo.restore_from_path(checkpoint / name, component=name)
        assert algo.get_state(components=name)[name] == states[name]
    assert "requires a verified learner restore" in expect_refusal(
        lambda: algo.restore_from_path(
            checkpoint / COMPONENT_TRAINING_STATE, component=COMPONENT_TRAINING_STATE,
        ), CorrectionCheckpointError,
    )


@contextmanager
def edit_checkpoint_file(path, replacement):
    original = path.read_bytes() if path.exists() else None
    path.write_bytes(replacement)
    try:
        yield
    finally:
        if original is None:
            path.unlink()
        else:
            path.write_bytes(original)


def check_lossless_checkpoint_weights():
    module = torch.nn.Module()
    module.register_buffer("node_block", torch.tensor([0], dtype=torch.int64))
    original = learner_weights_digest(module.state_dict())
    module.node_block.fill_(2**32)
    changed = learner_weights_digest(module.state_dict())
    assert changed != original
    state = CorrectionRLModule.get_state(module)
    assert state["node_block"].dtype == np.int64
    module.node_block.zero_()
    module.inference_only = False
    CorrectionRLModule.set_state(module, pickle.loads(pickle.dumps(state)))
    assert module.node_block.item() == 2**32
    assert learner_weights_digest(module.state_dict()) == changed


def check_checkpoint_authentication(algo, checkpoint):
    manifest_file = checkpoint / CHECKPOINT_MANIFEST
    manifest = codec.decode_json(manifest_file.read_bytes())
    binding = sampling.parse_sampling_identity(algo.config.sampling_seal)
    foreign_digest = f"{int(binding.corpus_digest[0], 16) ^ 1:x}" + binding.corpus_digest[1:]
    fingerprint = binding.environment_fingerprint
    foreign_seal = sampling.encode_sampling_identity(CorrectionCurriculumBinding(
        binding.corpus_digest, bytes([fingerprint[0] ^ 1]) + fingerprint[1:],
    ))
    store_path = algo.config.checkpoint_blob_store
    store = BlobStore(store_path)
    provenance = algo.training_state.provenance
    weights_path = f"{MODULE_COMPONENT}/{RLModule.STATE_FILE_NAME}.pkl"
    learner_path = f"{LEARNER_COMPONENT}/{Checkpointable.STATE_FILE_NAME}.pkl"
    weights = pickle.loads((checkpoint / weights_path).read_bytes())
    assert weights["actor.core.encoder.node_block"].dtype == np.int64
    learner = pickle.loads((checkpoint / learner_path).read_bytes())
    foreign_parent = store.put(codec.canonical_bytes({
        **manifest, "sampling_identity": foreign_digest + fingerprint.hex(),
        "corpus_digest": foreign_digest,
    }))

    def refuse_before_decode(reason, unconfigured_reason=None):
        """`unconfigured_reason` is from_checkpoint's, which authenticates the
        snapshot before it prepares any run config."""
        with patch.object(pickle, "load", side_effect=AssertionError("decoded before authentication")) as load:
            calls = (
                (lambda: algo.restore_from_path(checkpoint), reason),
                (lambda: algo.restore(str(checkpoint)), reason),
                (lambda: CorrectionPPO.from_checkpoint(
                    checkpoint, config=algo.config, blob_store=store_path,
                ), unconfigured_reason or reason),
                (lambda: algo.warm_start_from_checkpoint(checkpoint), reason),
            )
            for call, expected in calls:
                message = expect_refusal(call, CorrectionCheckpointError)
                assert expected in message, (expected, message)
            load.assert_not_called()
        assert algo.training_state.provenance == provenance

    for updates, publish, reason, unconfigured_reason in (
        ({"sampling_identity": foreign_seal}, False, "differs from the running seal",
         "cannot verify correction checkpoint"),
        ({"parent_checkpoint_identity": foreign_parent}, False, "cannot verify correction checkpoint", None),
        ({"parent_checkpoint_identity": foreign_parent}, True, "lineage carries a different corpus", None),
        ({"parent_checkpoint_identity": foreign_digest}, True, foreign_digest, None),
    ):
        updated = codec.canonical_bytes({**manifest, **updates})
        if publish:
            store.put(updated)
        with edit_checkpoint_file(manifest_file, updated):
            refuse_before_decode(reason, unconfigured_reason)

    for relative_path in (
        Checkpointable.CLASS_AND_CTOR_ARGS_FILE_NAME,
        f"{COMPONENT_TRAINING_STATE}/{Checkpointable.STATE_FILE_NAME}.pkl",
        f"{COMPONENT_CURRICULUM}/{Checkpointable.STATE_FILE_NAME}.pkl",
        weights_path,
        learner_path,
        "_dict_checkpoint.pkl",
    ):
        with edit_checkpoint_file(checkpoint / relative_path, b"invalid pickle"):
            refuse_before_decode(relative_path)

    @contextmanager
    def edit_authenticated_learner(replacement):
        updated = codec.canonical_bytes({
            **manifest,
            "files": {**manifest["files"], learner_path: hashlib.sha256(replacement).hexdigest()},
        })
        store.put(updated)
        with edit_checkpoint_file(checkpoint / learner_path, replacement), edit_checkpoint_file(
            manifest_file, updated,
        ):
            yield

    for replacement, reason in (
        (b"invalid pickle", "cannot decode correction checkpoint payload"),
        (pickle.dumps({}), "requires optimizer state"),
        (pickle.dumps({**learner, COMPONENT_OPTIMIZER: {}}), "requires optimizer state"),
        (pickle.dumps({key: value for key, value in learner.items() if key != COMPONENT_PPO_CONTROL}),
         "requires PPO control state"),
    ):
        with edit_authenticated_learner(replacement), patch.object(
            algo, "_restore_checkpoint_learners", side_effect=AssertionError("restored"),
        ):
            assert reason in expect_refusal(lambda: algo.restore_from_path(checkpoint), CorrectionCheckpointError)

    def optimizer_registrations():
        return [
            result.get()
            for result in algo.learner_group.foreach_learner(
                lambda learner: {
                    module_id: tuple(names) for module_id, names in learner._module_optimizers.items()
                },
                healthy_only=False,
            )
        ]

    optimizers = learner[COMPONENT_OPTIMIZER]
    (name, entry), = optimizers.items()
    modified_buffer = deepcopy(entry)
    first_buffer = next(iter(modified_buffer["state"]["state"].values()))
    first_buffer["step"] = first_buffer["step"].astype(np.float64)
    registrations = optimizer_registrations()
    assert registrations
    for modified, reason in (
        ({"stale_optimizer": entry}, "optimizer names differ"),
        ({**optimizers, "stale_optimizer": entry}, "optimizer names differ"),
        ({name: {**entry, "module_id": "other_module"}}, "invalid correction checkpoint optimizer state"),
        ({name: modified_buffer}, f"restored optimizer {name!r} differs"),
    ):
        replacement = pickle.dumps({**learner, COMPONENT_OPTIMIZER: modified})
        with edit_authenticated_learner(replacement):
            assert reason in expect_refusal(lambda: algo.restore_from_path(checkpoint), CorrectionCheckpointError)
        assert optimizer_registrations() == registrations
        assert algo.training_state.provenance == provenance
    algo.restore_from_path(checkpoint)
    assert algo.training_state.provenance == provenance


def check_failed_learner_restore(algo, checkpoint):
    provenance = algo.training_state.provenance
    differing = RemoteCallResults()
    differing.add_result(1, ResultOrError(result=True), None)
    differing.add_result(2, ResultOrError(result=CorrectionCheckpointError(
        "restored learner weights differ from the checkpoint"
    )), None)
    # A learner group raises a learner's error. A learner returns its own
    # refusal, so that a valid full restore can still recover the group.
    for learners_call, restore, reason in (
        ({"side_effect": ValueError("state shape mismatch")}, algo.warm_start_from_checkpoint,
         "state shape mismatch"),
        ({"return_value": differing}, algo.restore_from_path, "restored learner weights differ"),
    ):
        with patch.object(algo.learner_group, "foreach_learner", **learners_call) as learners:
            assert reason in expect_refusal(lambda: restore(checkpoint), CorrectionCheckpointError)
            assert learners.call_args.kwargs == {"healthy_only": False}
        assert algo.training_state.provenance == provenance
        expect_refusal(algo.training_step, CorrectionCheckpointError)


def check_reporting(algo, directory, root):
    path = directory / "roots" / root.hex()
    moved = path.with_suffix(".hidden")
    path.rename(moved)
    try:
        with patch.object(CorrectionCorpusManifest, "adopt", side_effect=AssertionError("re-adopted")):
            result = deepcopy(algo.get_auto_filled_metrics())
            assert result["correction_sampling_identity"] == sampling.sampling_identity_metadata(
                algo.config.sampling_seal
            )
            assert pickle.loads(pickle.dumps(result["config"]))["_sampling_seal"] == algo.config.sampling_seal
    finally:
        moved.rename(path)


def checked_once(resume):
    """A resume reads its source once, including the algorithm's own setup;
    its nested RLlib restore adopts that verified snapshot."""
    with patch.object(sampling, "_open_sealed_corpus",
                      wraps=sampling._open_sealed_corpus) as read:
        result = resume()
    assert read.call_count == 1, read.call_count
    return result


def live_state(algo):
    """The counters and state a refused resume must leave unchanged."""
    optimizers = [result.get() for result in algo.learner_group.foreach_learner(
        lambda learner: {name: optimizer_state_digest(optimizer.state_dict())
                         for name, optimizer in learner._named_optimizers.items()},
        healthy_only=False,
    )]
    return (algo.iteration, algo._time_total, algo._timesteps_total,
            algo._checkpoint_restore_failed,
            learner_weights_digest(algo.learner_group.get_weights()[DEFAULT_MODULE_ID]),
            optimizers, algo.episode_cursors.get_state(), algo.curriculum_state.get_state(),
            algo.training_state.get_state())


def check_refused_configs(checkpoint, blob_store, config):
    """from_checkpoint refuses, before it constructs the algorithm, a caller
    config whose prepared form names a source without a receipt or other
    logical runner slots."""
    directory = Path(config.sampling_corpus_directory)
    relocated = directory.parent / "relocated-starts"
    shutil.copytree(starts_of(directory), relocated)
    try:
        receipt = start_receipt(directory, Split.VALIDATION)
        (relocated / receipt.relative_to(starts_of(directory))).unlink()
        message = expect_refusal(
            lambda: CorrectionPPO.from_checkpoint(checkpoint, blob_store=blob_store, config={
                **config.get_state(), "_sampling_start_directory": str(relocated),
            }))
        assert "no correction start receipt" in message, message
        assert f"--start-directory {relocated}" in message, message
    finally:
        shutil.rmtree(relocated)
    # Preparing a dict resolves a deprecated alias before the slots compare.
    plain = {key: value for key, value in config.get_state().items() if key != "class"}
    assert "logical runner slots differ" in expect_refusal(
        lambda: CorrectionPPO.from_checkpoint(checkpoint, blob_store=blob_store, config={
            **plain, "num_env_runners": 1, "num_workers": 2,
        }))


def check_prepared_configs(checkpoint, blob_store, config):
    """A caller's dict or AlgorithmConfig is prepared once, with the saved
    class's defaults and the explicit blob store, and the algorithm RLlib
    initializes from it resumes the start directory and blob store that
    verification checked."""
    directory = Path(config.sampling_corpus_directory)
    relocated = directory.parent / "relocated-starts"
    store = blob_store.parent / "relocated-blobs"
    shutil.copytree(starts_of(directory), relocated)
    shutil.copytree(blob_store, store)
    # A dict without its class or runner slots takes the saved class's
    # defaults, which match the checkpoint's slots where its base's do not.
    plain = {
        key: value for key, value in config.get_state().items()
        if key not in ("class", "num_env_runners")
    }
    moved = config.copy(copy_frozen=False)
    moved._sampling_start_directory = str(relocated)
    hidden = blob_store.with_suffix(".hidden")
    blob_store.rename(hidden)
    try:
        for caller in ({**plain, "_sampling_start_directory": str(relocated)}, moved):
            algorithm = CorrectionPPO.from_checkpoint(checkpoint, blob_store=store, config=caller)
            try:
                assert type(algorithm) is SavedCorrectionPPO
                assert Path(algorithm.config.sampling_start_directory) == relocated
                assert Path(algorithm.config.checkpoint_blob_store) == store.resolve()
            finally:
                algorithm.stop()
    finally:
        hidden.rename(blob_store)
        shutil.rmtree(relocated)
        shutil.rmtree(store)


def check_constructor_contract(algo, directory, blob_store):
    """Verification refuses any constructor other than RLlib Algorithm's
    own, naming that contract."""
    (config,), keywords = algo.get_ctor_args_and_kwargs()
    assert keywords == {}

    def refused(path):
        return "RLlib's Algorithm constructor" in expect_refusal(
            lambda: require_correction_checkpoint(path, blob_store=blob_store),
            CorrectionCheckpointError)

    for name, shape in (("keyword", ((config,), {"variant": "saved"})),
                        ("positional", ((config, "saved"), {})),
                        ("list", ([config], {}))):
        with patch.object(SavedCorrectionPPO, "get_ctor_args_and_kwargs", return_value=shape):
            assert refused(algo.save_to_path(directory / name))

    # Save as each class with another constructor, without constructing one.
    for constructor in (CustomInitCorrectionPPO, CustomNewCorrectionPPO):
        algo.__class__ = constructor
        try:
            saved = algo.save_to_path(directory / constructor.__name__)
        finally:
            algo.__class__ = SavedCorrectionPPO
        assert refused(saved)


def check_resume_receipts(directory, resume, state=lambda: None):
    """Like the seal, every resume requires the Train receipt and the
    Validation receipt that ranking restores from, and refuses a missing one
    before it changes any state."""
    for split in (Split.TRAIN, Split.VALIDATION):
        before = state()
        receipt = start_receipt(directory, split)
        hidden = receipt.with_suffix(".hidden")
        receipt.rename(hidden)
        try:
            assert "loomml.train.verify_starts" in expect_refusal(resume)
        finally:
            hidden.rename(receipt)
        assert state() == before


def check_source_verification(config, directory, root):
    """Every startup role refuses a changed root file, a changed start file,
    and a missing receipt, naming the verify command, and none replays."""
    receipt = start_receipt(directory)
    manifest = CorrectionCorpus.open(directory).manifest(Split.TRAIN)
    location = manifest._inputs(directory, starts_of(directory)).location
    start = location.directory / "starts" / json.loads(receipt.read_bytes())["starts"][root.hex()]
    roles = (
        # The trial's algorithm validates its config before RLlib builds
        # runners, which would hide a runner's refusal.
        lambda: config.copy(copy_frozen=False).validate(),
        lambda: CorrectionPPO.default_resource_request(config.to_dict()),
        lambda: sampling.adopt_sampling_source(
            config.sampling_seal, config.sampling_corpus_directory,
            config.sampling_start_directory),
    )

    def flip(path):
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        return lambda: path.write_bytes(original)

    def hide(path):
        hidden = path.with_suffix(".hidden")
        path.rename(hidden)
        return lambda: hidden.rename(path)

    replayed = AssertionError("replayed")
    with patch.object(sampling, "_sealed_curricula", {}), patch.object(
        corpus_module._AdmissionInputs, "verify", side_effect=replayed
    ), patch.object(native.Corpus, "replay", side_effect=replayed):
        for change, expected in ((lambda: flip(directory / "roots" / root.hex()),
                                  "does not match digest"),
                                 (lambda: flip(start), "verify_starts"),
                                 (lambda: hide(receipt), "verify_starts")):
            undo = change()
            try:
                for role in roles:
                    # Each role runs in a fresh process with nothing checked yet.
                    sampling._sealed_curricula.clear()
                    assert expected in expect_refusal(role)
            finally:
                undo()
            config.copy(copy_frozen=False).validate()


def check_partial_batch_refusal(config, storage, checkpoint, weights):
    # The audit learner reduces across two ranks; this run trains on one.
    target = (
        config.copy()
        .env_runners(num_env_runners=2, rollout_fragment_length=2)
        .learners(num_learners=0, learner_class=CorrectionPPOTorchLearner)
        .training(train_batch_size_per_learner=4)
        .fault_tolerance(env_runner_health_probe_timeout_s=PROBE_S)
    )
    algo = CorrectionPPO(config=target, storage=storage)
    try:
        reserved = sampling.runner_memory(target)
        assert reserved != sampling.runner_memory(config)
        assert runner_reservations(algo, target.to_dict()) == ({reserved}, {reserved})
        assert "logical runner slots differ" in expect_refusal(
            lambda: algo.restore_from_path(checkpoint)
        )
        # A full restore under the other sampling mode would switch the
        # saved run's mode.
        switched = {
            **algo._restore_config(), "num_env_runners": config.num_env_runners,
            "continuous_sampling": not config.continuous_sampling,
        }
        assert "resume it under the same sampling mode" in expect_refusal(
            lambda: require_correction_checkpoint(checkpoint, config=switched, resume=True),
            CorrectionCheckpointError,
        )
        unrecorded = {key: value for key, value in switched.items() if key != "continuous_sampling"}
        assert "does not record its sampling mode" in expect_refusal(
            lambda: require_correction_checkpoint(checkpoint, config=unrecorded, resume=True),
            CorrectionCheckpointError,
        )
        cursor_state = {"run_seed": config.seed, "next_indices": [1, 3]}
        algo.episode_cursors.set_state(cursor_state)
        curriculum_state = algo.curriculum_state.get_state()
        corpus = sampling.parse_sampling_identity(config.sampling_seal).corpus_digest
        def stale_runner_weights(runner):
            weights = runner.module.get_state()
            runner.set_state({COMPONENT_RL_MODULE: weights, WEIGHTS_SEQ_NO: 10_000})
            assert runner._weights_seq_no == 10_000
            return weights

        before = algo.env_runner_group.foreach_env_runner(stale_runner_weights)
        algo.warm_start_from_checkpoint(checkpoint)
        after = algo.env_runner_group.foreach_env_runner(lambda runner: runner.module.get_state())
        # The runners adopt the learners' lower sequence number with their weights.
        learner_seq, = (result.get() for result in algo.learner_group.foreach_learner(
            lambda learner: learner._weights_seq_no
        ))
        assert algo.env_runner_group.foreach_env_runner(
            lambda runner: runner._weights_seq_no
        ) == [learner_seq] * 2
        assert len(before) == len(after) == 2
        for old, installed in zip(before, after, strict=True):
            assert any(not np.array_equal(old[name], weight) for name, weight in installed.items())
            for name, weight in installed.items():
                np.testing.assert_array_equal(weight, weights[name])
        assert algo.training_iteration == 0
        assert algo.episode_cursors.get_state() == cursor_state
        assert algo.curriculum_state.get_state() == curriculum_state
        store = config.checkpoint_blob_store
        with require_correction_checkpoint(checkpoint, blob_store=store) as verified:
            source = verified.provenance
        assert algo.training_state.provenance == source
        for name, weight in algo.learner_group.get_weights()[DEFAULT_MODULE_ID].items():
            np.testing.assert_array_equal(weight, weights[name])

        restored_checkpoint = algo.save_to_path(checkpoint.parent / "two_slot_checkpoint")
        chain = algo.training_state.provenance.chain
        assert tuple(entry.corpus_digest for entry in chain) == (corpus, corpus)
        assert chain[1:] == source.chain
        assert "use warm_start_from_checkpoint" in expect_refusal(
            lambda: algo.restore_from_path(restored_checkpoint, component=COMPONENT_LEARNER_GROUP)
        )
        # The warm-started runners' episodes train without a skipped update.
        trained_metric = (LEARNER_RESULTS, ALL_MODULES, NUM_ENV_STEPS_TRAINED_LIFETIME)
        result = algo.train()
        assert algo.metrics.peek(trained_metric) > 0
        assert result.get(STALE_EPISODES, 0) == 0 and SKIPPED_UPDATES not in result

        runners = algo.env_runner_group
        manager = runners._worker_manager

        def record_samples(runner):
            sample = runner.sample
            runner.sampled_with = []

            def recorded(**kwargs):
                episodes = sample(**kwargs)
                runner.sampled_with.extend(episode.custom_data[ACTING_WEIGHTS] for episode in episodes)
                return episodes

            runner.sample = recorded

        def take_samples(runner):
            sampled, runner.sampled_with = runner.sampled_with, []
            return runner.worker_index, sampled

        def acted_with_current(digest):
            # Which runners sampled episodes with the learners' weights.
            return {
                index: digest in sampled
                for index, sampled in runners.foreach_env_runner(take_samples, healthy_only=False)
            }

        # Runners that Ray restarted after a weight sync act with their
        # constructor weights.
        def restarted(runner):
            with torch.no_grad():
                for param in runner.module.critic.parameters():
                    param.add_(1.0)
            runner._weights_seq_no = 0

        def counts():
            # Skipped updates and stale episodes since the last reduced
            # iteration, whose sums read as NaN.
            return [
                np.nan_to_num(algo.metrics.peek(key, default=0))
                for key in (SKIPPED_UPDATES, STALE_EPISODES)
            ]

        def train_one_step():
            # One training step, without the restorations of RLlib's other
            # steps in the same iteration.
            before = counts()
            algo.training_step()
            return [after - previous for after, previous in zip(counts(), before)]

        runners.foreach_env_runner(record_samples)
        # An install that races a sample call leaves episodes that name no
        # weights. The step skips its update for the shortage, installs the
        # learners' weights and resamples.
        def install_on_episode_start(runner):
            runner.install_on_episode_start = True

        trained = algo.metrics.peek(trained_metric)
        runners.foreach_env_runner(install_on_episode_start)
        result = algo.train()
        assert result[SKIPPED_UPDATES] == 1 and result[STALE_EPISODES] > 0
        trained, previous = algo.metrics.peek(trained_metric), trained
        assert trained > previous

        # A runner that does not acknowledge the retry's install within a
        # health probe sits out the attempt, so no sample queues behind the
        # install, and the other runner serves the learners.
        def install_slowly(runner):
            def install(*args):
                del runner.install_learner_weights
                sleep(2 * PROBE_S)
                return runner.install_learner_weights(*args)

            runner.install_learner_weights = install

        current = algo.learner_group.weights_digest()
        runners.foreach_env_runner(restarted)
        runners.foreach_env_runner(install_slowly, remote_worker_ids=[1])
        skipped, stale = train_one_step()
        assert skipped == 1 and stale > 0
        assert runners.healthy_env_runner_ids() == [2]
        assert acted_with_current(current) == {1: False, 2: True}
        trained, previous = algo.metrics.peek(trained_metric), trained
        assert trained > previous
        assert algo.restore_env_runners(runners) == [1]

        # Runners that Ray is still restarting leave PPO nothing to sample.
        # The retry probes them until one answers, and RLlib's restoration
        # then syncs it without waiting on another probe of the one still
        # restarting.
        restarting_until = checkpoint.parent / "runner_restarted"

        def restart(ready):
            def restart_runner(runner):
                restarted(runner)
                runner.pings = 0
                # The held pings release on their own deadline too, so a
                # failing scenario cannot hold the runner and the run's
                # shutdown.
                released_at = monotonic() + HELD_PING_S

                def ping():
                    runner.pings += 1
                    while not ready() and monotonic() < released_at:
                        sleep(0.05)
                    return "pong"

                runner.ping = ping

            return restart_runner

        answers_at = monotonic() + 2.5 * PROBE_S
        runners.foreach_env_runner(restart(lambda: monotonic() >= answers_at), remote_worker_ids=[2])
        runners.foreach_env_runner(restart(restarting_until.exists), remote_worker_ids=[1])
        for index in (1, 2):
            manager.set_actor_state(index, healthy=False)
        restorations = algo._counters["total_num_restored_workers"]
        restore = algo.restore_env_runners
        durations = []

        def timed_restore(*args, **kwargs):
            start = monotonic()
            try:
                return restore(*args, **kwargs)
            finally:
                durations.append(monotonic() - start)

        current = algo.learner_group.weights_digest()
        try:
            with patch.object(algo, "restore_env_runners", timed_restore):
                skipped, _ = train_one_step()
        finally:
            # The runner still restarting answers once the step has returned.
            restarting_until.touch()
        assert skipped == 1
        assert algo._counters["total_num_restored_workers"] == restorations + 1
        assert runners.healthy_env_runner_ids() == [2]
        assert durations and all(duration < PROBE_S / 2 for duration in durations)
        pings = dict(runners.foreach_env_runner(
            lambda runner: (runner.worker_index, runner.pings), healthy_only=False,
        ))
        # The answering runner's restart outlasted a probe. The other one
        # received the same probes and one more from RLlib's restoration,
        # which did not wait for it.
        assert pings[2] >= 2 and pings[1] == pings[2] + 1
        trained, previous = algo.metrics.peek(trained_metric), trained
        assert trained > previous
        assert acted_with_current(current) == {1: False, 2: True}
        assert algo.restore_env_runners(runners) == [1]

        # Without an install that reaches the restarted runners, the step
        # raises the shortage after its retries.
        runners.foreach_env_runner(restarted)
        skipped, _ = counts()
        with patch.object(
            algo, "_install_learner_weights",
            side_effect=lambda **kwargs: set(runners.healthy_env_runner_ids()),
        ) as install:
            assert f"after {SAMPLE_SHORTAGE_RETRIES} runner restorations" in expect_refusal(
                algo.train, EpisodeShortageError
            )
        assert install.call_count == SAMPLE_SHORTAGE_RETRIES
        assert counts()[0] - skipped == SAMPLE_SHORTAGE_RETRIES + 1
        assert algo.metrics.peek(trained_metric) == trained
    finally:
        algo.stop()

    # Without Ray's restarts, runners that missed an install acknowledgement
    # are still alive, and the next retry's probes bring them back.
    algo = CorrectionPPO(
        config=target.copy().fault_tolerance(restart_failed_env_runners=False), storage=storage,
    )
    try:
        runners = algo.env_runner_group
        runners.foreach_env_runner(restarted)
        runners.foreach_env_runner(install_slowly)
        skipped, stale = train_one_step()
        assert skipped == 2 and stale > 0
        assert algo.metrics.peek(trained_metric) > 0
    finally:
        algo.stop()

    algo = CorrectionPPO(config=target, storage=storage)
    try:
        assert algo.episode_cursors.get_state()["next_indices"] == [0, 0]
        # A learner holding a partial update has no checkpoint. Only a full
        # verified restore replaces its state, after which it saves again.
        def hold_partial_update(learner):
            learner._partial_update = "RuntimeError: injected after an optimizer step"

        algo.learner_group.foreach_learner(hold_partial_update)
        refused = checkpoint.parent / "partial_update_checkpoint"
        assert "injected after an optimizer step" in expect_refusal(
            lambda: algo.save_to_path(refused), PartialUpdateError
        )
        assert not refused.exists()
        # A warm start keeps the partial update's optimizer state, so it
        # refuses before installing any weights.
        def module_digest(learner):
            return learner_weights_digest(learner.module[DEFAULT_MODULE_ID].unwrapped().state_dict())

        held = [result.get() for result in algo.learner_group.foreach_learner(module_digest)]
        assert "partial update" in expect_refusal(
            lambda: algo.warm_start_from_checkpoint(restored_checkpoint), CorrectionCheckpointError
        )
        assert [result.get() for result in algo.learner_group.foreach_learner(module_digest)] == held
        algo.restore_from_path(restored_checkpoint)
        assert algo.training_state.provenance.chain == chain

        def first_episode_index(runner):
            episode, = runner.sample(num_episodes=1)
            return runner.worker_index, episode.get_infos(0)[EPISODE_INDEX]

        started = algo.env_runner_group.foreach_env_runner(first_episode_index)
        assert dict(started) == {1: 1, 2: 3}

        def sample_then_lose_cursor(*, worker_set, **kwargs):
            def sample(worker):
                return worker.sample(num_episodes=1), worker.get_metrics()

            (episodes, metrics), = worker_set.foreach_env_runner(sample, remote_worker_ids=[1])
            assert len(episodes) == 1 and episodes[0].is_terminated
            ray.kill(algo.episode_cursors.handle)
            assert worker_set.foreach_env_runner(sample, remote_worker_ids=[2]) == []
            return episodes, [metrics]

        with patch.object(ppo, "synchronous_parallel_sample", sample_then_lose_cursor), patch.object(
            LearnerGroup, "update", autospec=True
        ) as update:
            expect_refusal(algo.training_step, CorrectionCursorServiceError)
            update.assert_not_called()
    finally:
        algo.stop()


class ScriptExhausted(BaseException):
    """A sampler fetched past its script; a BaseException escapes its retries."""


class ScriptedSample:
    def __init__(self, worker, ordinal, rows, current=True):
        self.worker, self.ordinal, self.rows, self.current = worker, ordinal, rows, current

    def env_steps(self):
        return self.rows


class SampleEvent(Enum):
    """What one fetch of a scripted runner group does."""

    # (RETURN, worker, rows[, current]): the worker's call in flight returns
    # an episode, acted with the current weights unless `current` is false.
    RETURN = auto()
    # (FAIL, worker): the worker fails, which retires its call.
    FAIL = auto()
    # (RAISE,): the fetch fails without retiring a call.
    RAISE = auto()


class ScriptedClock:
    """Stands in for the sampler's clock; only scripted waits advance it."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class ScriptedRunnerGroup:
    """Runner group whose sample calls end in a fixed order, one event per fetch."""

    def __init__(self, workers, events):
        self.workers, self.healthy, self.events = tuple(workers), set(workers), list(events)
        self.issued, self.in_flight, self.calls = [], {}, Counter()
        self.clock = ScriptedClock()

    def num_remote_workers(self):
        return len(self.workers)

    def healthy_worker_ids(self):
        return sorted(self.healthy)

    def num_healthy_remote_workers(self):
        return len(self.healthy)

    def foreach_env_runner_async(self, func, *, tag, remote_worker_ids):
        for worker in remote_worker_ids:
            assert worker in self.healthy and (worker, tag) not in self.in_flight
            self.issued.append(worker)
            self.in_flight[worker, tag] = self.calls[worker]
            self.calls[worker] += 1
        return len(remote_worker_ids)

    def num_in_flight_async_reqs(self, tag):
        return sum(call_tag == tag for _, call_tag in self.in_flight)

    def in_flight_async_req_worker_ids(self, tag):
        return sorted(worker for worker, call_tag in self.in_flight if call_tag == tag)

    def fetch_ready_async_reqs(self, *, tags, timeout_seconds):
        if not self.events:
            raise ScriptExhausted(f"fetch past the script with {self.in_flight} in flight")
        event, *args = self.events.pop(0)
        if event is SampleEvent.RAISE:
            raise RuntimeError("scripted driver-side fetch failure")
        worker = args[0]
        ordinal = self.in_flight.pop((worker, tags))
        if event is SampleEvent.FAIL:
            self.healthy.discard(worker)
            return []
        return [(worker, ([ScriptedSample(worker, ordinal, *args[1:])], None))]


class ScriptedCall:
    """A submitted call, hashable like the ObjectRef it stands in for."""

    def __init__(self, outcome):
        self.outcome = outcome


class ScriptedActorHandle:
    """Actor handle whose calls resolve to `outcome` through `ScriptedRay`.

    An exception `outcome` is raised when the call's result is fetched, and a
    `submission_error` fails the submission itself.
    """

    def __init__(self, outcome=None, submission_error=None):
        self.outcome, self.submission_error = outcome, submission_error
        self.apply = SimpleNamespace(remote=self.submit)

    def submit(self, func, **kwargs):
        if self.submission_error is not None:
            raise self.submission_error
        return ScriptedCall(self.outcome)


class ScriptedRay:
    """Stands in for Ray inside the actor manager; every call is ready at once."""

    @staticmethod
    def wait(calls, *, num_returns, timeout, fetch_local):
        return list(calls), []

    @staticmethod
    def get(call):
        if isinstance(call.outcome, BaseException):
            raise call.outcome
        return call.outcome


def check_continuous_dispatch():
    RETURN, FAIL, RAISE = SampleEvent

    def sample(worker_set, clock, quota=10, is_current=None):
        with patch.object(rollout_ops, "time", clock):
            return synchronous_parallel_sample(
                worker_set=worker_set, max_env_steps=quota, sample_timeout_s=None,
                continuous=True, is_current=is_current, _uses_new_env_runners=True,
            )

    def expect_sample_error(worker_set, clock, error_type):
        try:
            sample(worker_set, clock)
        except error_type as error:
            return error
        raise AssertionError(f"the sample must raise {error_type.__name__}")

    # The second runner's first call stays out while the first runner's
    # third return meets the quota exactly; dispatch stops there and the
    # drain keeps the held call.
    group = ScriptedRunnerGroup((1, 2), (
        (RETURN, 1, 4), (RETURN, 1, 4), (RETURN, 1, 2), (RETURN, 2, 4),
    ))
    samples = sample(group, group.clock)
    assert group.issued == [1, 2, 1, 1]
    assert [(e.ordinal, e.worker) for e in samples] == [(0, 1), (0, 2), (1, 1), (2, 1)]

    # Only current rows count toward the quota, and the runner that returned
    # a stale episode receives no further call; the sample still holds it.
    group = ScriptedRunnerGroup((1, 2), (
        (RETURN, 1, 4), (RETURN, 2, 4, False), (RETURN, 1, 4), (RETURN, 1, 4),
    ))
    samples = sample(group, group.clock, is_current=lambda episode: episode.current)
    assert group.issued == [1, 2, 1, 1] and group.events == []
    assert [(e.ordinal, e.worker, e.current) for e in samples] == [
        (0, 1, True), (0, 2, False), (1, 1, True), (2, 1, True),
    ]

    # Cleanup retries fetches that fail without retiring a call until every
    # call retires, then raises the error that ended the sample.
    group = ScriptedRunnerGroup((1, 2), (
        (RETURN, 1, 4), (RAISE,), (RAISE,), (RAISE,), (RETURN, 2, 4), (RETURN, 1, 4),
    ))
    error = expect_sample_error(group, group.clock, RuntimeError)
    assert not isinstance(error, UnretiredSampleCallsError), error
    assert group.events == [] and group.in_flight == {}, (group.events, group.in_flight)

    # Through the runner group and its actor manager: runner 0 returns,
    # fetching runner 1's result fails on the driver, and runner 2 has died.
    # Each fetch retires every call it processes before raising, so cleanup
    # retries only runner 1's call until the deadline and names it alone.
    manager = FaultTolerantActorManager([
        ScriptedActorHandle(([ScriptedSample(0, 0, 4)], None)),
        ScriptedActorHandle(OSError("scripted driver-side fetch failure")),
        ScriptedActorHandle(ray.exceptions.RayActorError()),
    ], max_remote_requests_in_flight_per_actor=1)
    runners = object.__new__(EnvRunnerGroup)
    runners._worker_manager, runners._local_env_runner = manager, None
    runners._ignore_ray_errors_on_env_runners = True
    with (
        patch.object(actor_manager, "ray", ScriptedRay),
        patch.object(rollout_ops, "_CONTINUOUS_CLEANUP_S", 0.3),
    ):
        error = expect_sample_error(runners, ScriptedClock(), UnretiredSampleCallsError)
    assert "1 sample calls" in str(error) and str(error).endswith("EnvRunners [1]"), error
    assert isinstance(error.__context__, OSError)
    assert manager.healthy_actor_ids() == [0, 1]

    # Once every runner has failed, the sample holds what returned, below the quota.
    group = ScriptedRunnerGroup((1, 2), ((RETURN, 1, 3), (FAIL, 2), (FAIL, 1)))
    samples = sample(group, group.clock)
    assert group.issued == [1, 2, 1]
    assert [(e.ordinal, e.worker, e.rows) for e in samples] == [(0, 1, 3)]

    # A submission that raises leaves the calls submitted before it tracked,
    # so the cleanup above still owns them.
    manager = FaultTolerantActorManager(
        [ScriptedActorHandle(), ScriptedActorHandle(submission_error=RuntimeError("submission"))],
        max_remote_requests_in_flight_per_actor=1,
    )
    try:
        manager.foreach_actor_async(lambda runner: None, tag="sample")
    except RuntimeError:
        pass
    else:
        raise AssertionError("the failed submission must raise")
    assert manager.actor_ids_with_outstanding_async_reqs("sample") == [0]
    assert manager.num_outstanding_async_reqs("sample") == 1


@ray.remote(num_cpus=0)
class SampleCallCounter:
    def __init__(self):
        self.started = Counter()

    def start(self, slot):
        self.started[slot] += 1

    def count(self, slot):
        return self.started[slot]


def record_sample_calls(counter):
    def install(runner):
        sample = runner.sample
        runner.sampled_calls = []
        runner.refilled_while_held = None

        def recorded_sample(**kwargs):
            ray.get(counter.start.remote(runner.worker_index))
            if runner.worker_index == 2 and runner.refilled_while_held is None:
                # Hold the first call until the other runner starts its third.
                # Lockstep rounds never start a call while this one is out.
                deadline = monotonic() + REFILL_DEADLINE_S
                while ray.get(counter.count.remote(1)) < 3 and monotonic() < deadline:
                    sleep(0.05)
                runner.refilled_while_held = ray.get(counter.count.remote(1)) >= 3
            episodes = sample(**kwargs)
            runner.sampled_calls.append([episode.get_infos(0)[EPISODE_INDEX] for episode in episodes])
            return episodes

        runner.sample = recorded_sample

    return install


def stale_first_call(counter):
    """Make the second runner's first call stale and hold the first runner's
    first call until it has returned, so a quota that counted stale rows would
    refill the second runner."""
    def install(runner):
        sample = runner.sample
        runner.sampled_calls = []
        if runner.worker_index == 2:
            # An install races the call, so its episode names no weights.
            runner.install_on_episode_start = True

        def ordered_sample(**kwargs):
            if runner.worker_index == 1 and not runner.sampled_calls:
                deadline = monotonic() + REFILL_DEADLINE_S
                while ray.get(counter.count.remote(2)) < 1 and monotonic() < deadline:
                    sleep(0.05)
            episodes = sample(**kwargs)
            if runner.worker_index == 2:
                # Counts the second runner's returned calls.
                ray.get(counter.start.remote(2))
            return episodes

        runner.sample = ordered_sample

    return install


def check_continuous_sampling(config, storage):
    target = (
        config.copy().env_runners(num_env_runners=2).learners(num_learners=0)
        .training(train_batch_size_per_learner=12)
    )
    algo = CorrectionPPO(config=target, storage=storage)
    try:
        group = algo.env_runner_group
        group.foreach_env_runner(record_sample_calls(SampleCallCounter.remote()))
        # Stop the iteration at the update; only its input is under test.
        with patch.object(
            WholeEpisodeLearnerGroup, "update", autospec=True, side_effect=InterruptedError
        ) as update:
            expect_refusal(algo.training_step, InterruptedError)
        received = [
            (episode.custom_data[EPISODE_SLOT], episode.get_infos(0)[EPISODE_INDEX])
            for episode in update.call_args.kwargs["episodes"]
        ]
        slots = group.foreach_env_runner(
            lambda runner: (runner.worker_index, runner.sampled_calls, runner.refilled_while_held)
        )
        calls = {slot: slot_calls for slot, slot_calls, _ in slots}
        # The first runner refills while the second runner's call is out.
        assert dict((slot, held) for slot, _, held in slots) == {1: None, 2: True}
        # The batch holds every call, including those drained after the
        # quota, ordered by call ordinal, then by slot.
        assert received == [
            (slot, index)
            for ordinal in range(max(map(len, calls.values())))
            for slot in sorted(calls)
            if ordinal < len(calls[slot])
            for index in calls[slot][ordinal]
        ]

        # Only rows acted with the learners' weights count toward the quota, a
        # runner that returns a stale episode receives no further call in the
        # attempt, and the learner group receives every episode.
        group.foreach_env_runner(stale_first_call(SampleCallCounter.remote()))
        with patch.object(
            WholeEpisodeLearnerGroup, "update", autospec=True, side_effect=InterruptedError
        ) as update:
            expect_refusal(algo.training_step, InterruptedError)
        episodes = update.call_args.kwargs["episodes"]
        current = algo.learner_group.weights_digest()
        assert [
            episode.custom_data[EPISODE_SLOT] for episode in episodes
            if not acted_with(episode, current)
        ] == [2]
        assert sum(len(episode) for episode in episodes if acted_with(episode, current)) >= 12
        calls = dict(group.foreach_env_runner(
            lambda runner: (runner.worker_index, len(runner.sampled_calls))
        ))
        assert calls[2] == 1 and calls[1] >= 2, calls
    finally:
        algo.stop()


def crash_during_draw(runner):
    runner_audit(runner).crash_on_draw = True
    runner.sample(num_episodes=1)
    raise AssertionError("the env runner should have exited during its native draw")


def check_restart(algo, scratch, draws):
    group = algo.env_runner_group
    pid, = group.foreach_env_runner(lambda runner: os.getpid())
    assert algo.episode_cursors.get_state()["next_indices"] == [12]
    assert group.foreach_env_runner(crash_during_draw, timeout_seconds=30) == []
    assert algo.episode_cursors.get_state()["next_indices"] == [13]
    deadline = monotonic() + 45
    while not group.healthy_env_runner_ids():
        assert monotonic() < deadline, "Ray did not restart the crashed runner"
        group.probe_unhealthy_env_runners(timeout_seconds=5)
        sleep(0.1)

    def sample_in_replacement(runner):
        assert runner.next_episode.local_episode_index == 13
        episode, = runner.sample(num_episodes=1)
        check_stored_observations(episode, runner_audit(runner).emitted)
        return os.getpid(), episode.get_infos(0)

    (replacement_pid, info), = group.foreach_env_runner(sample_in_replacement)
    assert replacement_pid != pid
    assert info[EPISODE_INDEX] == 13
    assert info[ROOT_SHA256] == draws[13]
    cursor = dict(algo.get_checkpointable_components())[COMPONENT_EPISODE_CURSORS]
    checkpoint = cursor.save_to_path(scratch / "cursor_checkpoint")
    restored = CorrectionEpisodeCursors.from_checkpoint(checkpoint)
    try:
        state = cursor.get_state()
        assert restored.get_state() == state
        assert ray.get(restored.handle.reserve.remote(1)) == (state["run_seed"], 1, 0, 14)
    finally:
        restored.close()

    cursor.set_state({**state, "next_indices": [15]})
    episode, = group.foreach_env_runner(lambda runner: runner.sample(num_episodes=1)[0])
    assert episode.get_infos(0)[EPISODE_INDEX] == 15
    assert episode.get_infos(0)[ROOT_SHA256] == draws[15]
