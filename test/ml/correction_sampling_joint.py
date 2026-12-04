"""Exercise native recovery and two CPU PPO learners on the pinned fork."""

from collections import Counter
from contextlib import contextmanager
from copy import copy, deepcopy
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from time import monotonic, sleep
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
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.actor_manager import RemoteCallResults, ResultOrError
from ray.rllib.utils.checkpoints import Checkpointable
from ray.rllib.utils.metrics import (
    ALL_MODULES, LEARNER_RESULTS, NUM_ENV_STEPS_TRAINED_LIFETIME, WEIGHTS_SEQ_NO,
)
from ray.rllib.utils.spaces.ragged import RaggedBatch
from ray.train._internal.storage import StorageContext

from loomml._core import BlobStore, correction as native
from loomml.env.correction import (
    ACTION_SPACE,
    ENDING,
    OBJECTIVE,
    OBSERVATION_SPACE,
    QUALITY_TARGET_PRESENT,
    ROOT_SHA256,
    VIOLATIONS,
)
from loomml.rllib.correction.connectors import WholeEpisodeLearnerGroup, whole_episode_ppo_loss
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
from loomml.rllib.correction.distribution import CANDIDATE_SET, CorrectionActionDistribution
from loomml.rllib.correction.learner import PPO_LOSS_WEIGHTING, CorrectionPPOTorchLearner
from loomml.rllib.correction.module import CorrectionRLModule
from loomml.rllib.correction.runner import CorrectionEnvRunner, CorrectionPPO, CorrectionPPOConfig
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
from loomml.train import _corpus_codec as codec
from loomml.train import corpus as corpus_module
from loomml.train.corpus import CorrectionCorpus, CorrectionCorpusManifest, Split, read_correction_root


EPISODE_INDEX = "episode_index"


def prepare_corpus(directory, fixture, start_directory=None):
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
        "schema": "loom.ml.correction_corpus 1.0",
        "config": fixture_data["config"],
        "counterpart_config": fixture_data["counterpart"],
        "environment_descriptor_version": view.identity.environment_descriptor,
        "correction_replay_descriptor": correction_replay,
        "annealing_replay_descriptor": annealing_replay,
        "generator_revision": "",
        "corpus_seed": 7,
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
    corpus = CorrectionCorpus.open(directory)
    # Its roots were prepared in this process, so verification replays none.
    corpus.verify_starts(directory, workers=1, start_directory=start_directory)
    binding = CorrectionCurriculumBinding(corpus.digest, view.identity.fingerprint)
    return config, codec.decode_config(fixture_data["unbounded_config"]), binding, tuple(
        bytes.fromhex(row["root_file_sha256"]) for row in admitted
    )


def starts_of(directory):
    """The explicit start directory this test verifies its corpus into."""
    return directory.parent / f"{directory.name}-starts"


def start_receipt(directory, split=Split.TRAIN):
    digest = CorrectionCorpus.open(directory).manifest(split).digest
    receipt, = starts_of(directory).glob(f"*/{digest}.json")
    return receipt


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

    def on_episode_start(self, *, episode, **kwargs):
        info = episode.get_infos(0)
        self.started.append((info[EPISODE_INDEX], info[ROOT_SHA256]))
        self.stages.append(episode.custom_data[EPISODE_CURRICULUM_STAGE])

    def on_episode_end(self, *, episode, **kwargs):
        self.finished.append(episode.get_infos(0)[EPISODE_INDEX])


class CpuMaskProbe(CorrectionEnvRunner):
    def __init__(self, **kwargs):
        os.environ["CUDA_VISIBLE_DEVICES"] = "invalid-device"
        super().__init__(**kwargs)


def runner_audit(runner):
    return next(callback for callback in runner._callbacks if isinstance(callback, Audit))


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

    seal(config)
    assert sampling.parse_sampling_identity(config.sampling_seal) == binding
    expect_refusal(lambda: vars(config.sampling_seal).clear(), TypeError)
    override = config.to_dict()
    override["_sampling_seal"] = ()
    assert "invalid correction sampling seal identity" in expect_refusal(
        lambda: CorrectionPPO.default_resource_request(override)
    )
    gpu_config = config.copy().learners(num_gpus_per_learner=1)
    bundles = CorrectionPPO.default_resource_request(gpu_config).bundles
    assert sum(bundle.get("GPU", 0) for bundle in bundles) == 2
    vector_config = config.copy().env_runners(num_envs_per_env_runner=2)
    assert "one environment per runner" in expect_refusal(vector_config.validate)
    assert "one environment per runner" in expect_refusal(
        lambda: CorrectionEnvRunner(config=vector_config)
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
    episodes = runner.sample(num_timesteps=6)
    audit = runner_audit(runner)
    draws = runner.config.env_config["test_draws"]
    assert audit.failed
    assert audit.started == list(enumerate(draws[:4]))
    assert audit.finished == [1, 2, 3]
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
    runner.get_metrics()
    return episodes


def check_batch(config, episodes):
    assert [len(episode) for episode in episodes] == [3, 2, 3]
    for episode in episodes:
        assert episode.is_terminated and not episode.is_truncated and episode.t_started == 0
        assert episode.get_infos(0)[EPISODE_INDEX] > 0
        observations = episode.get_observations()
        np.testing.assert_array_equal(observations["global"][:, 1], np.arange(len(episode) + 1))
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


def main(fixture, scratch):
    # Keep Ray's scratch directory local even when the checkout path would
    # exceed the length limit for Unix socket names.
    check_lossless_checkpoint_weights()
    fd = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY)
    try:
        native_config, other_config, binding, roots = prepare_corpus(
            scratch / "corpus", fixture, starts_of(scratch / "corpus"))
        ray.init(
            address="local", num_cpus=3, num_gpus=0, object_store_memory=100 * 1024 * 1024,
            include_dashboard=False, _temp_dir=f"/proc/{os.getpid()}/fd/{fd}/ray",
        )
        check_training(scratch, native_config, other_config, binding, roots)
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
        .learners(learner_class=AuditLearner, num_learners=2, num_cpus_per_learner=1,
                  num_gpus_per_learner=0)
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
    try:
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
            algo.train()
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
        check_failed_learner_restore(algo, checkpoint, learner_weights_digest(weights))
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
    check_checkpoint_refuses_other_corpus(config, native_config, checkpoint, storage, scratch)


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


def check_failed_learner_restore(algo, checkpoint, digest):
    provenance = algo.training_state.provenance
    differing = RemoteCallResults()
    differing.add_result(1, ResultOrError(result=digest), None)
    differing.add_result(2, ResultOrError(result="0" * 64), None)
    # A learner group raises a learner's error and returns only results.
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
    start = receipt.parent / "starts" / json.loads(receipt.read_bytes())["starts"][root.hex()]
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
    target = config.copy().env_runners(num_env_runners=2).learners(num_learners=0)
    algo = CorrectionPPO(config=target, storage=storage)
    try:
        assert "logical runner slots differ" in expect_refusal(
            lambda: algo.restore_from_path(checkpoint)
        )
        cursor_state = {"run_seed": config.seed, "next_indices": [1, 3]}
        algo.episode_cursors.set_state(cursor_state)
        curriculum_state = algo.curriculum_state.get_state()
        corpus = sampling.parse_sampling_identity(config.sampling_seal).corpus_digest
        def stale_runner_weights(runner):
            runner.set_state({WEIGHTS_SEQ_NO: 10_000})
            return runner.module.get_state()

        before = algo.env_runner_group.foreach_env_runner(stale_runner_weights)
        algo.warm_start_from_checkpoint(checkpoint)
        after = algo.env_runner_group.foreach_env_runner(lambda runner: runner.module.get_state())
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
    finally:
        algo.stop()

    algo = CorrectionPPO(config=target, storage=storage)
    try:
        assert algo.episode_cursors.get_state()["next_indices"] == [0, 0]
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
