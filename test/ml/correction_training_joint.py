"""Compare the shipped two-rank correction update with unpadded PPO."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import gc
import os
import time
from pathlib import Path
import pickle
import sys
import weakref
from types import SimpleNamespace
from unittest.mock import patch

if __name__ == "__main__":
    sys.path[:0] = [str(Path(sys.argv[1]).resolve()), str(Path(__file__).resolve().parent)]
    os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:2])
    from correction_training_joint import main

    main(*(Path(arg).resolve(strict=True) for arg in sys.argv[2:]))
    raise SystemExit(0)

import numpy as np
import psutil
import ray
import torch
import tree
import ray.rllib.core.learner.torch.torch_learner as torch_learner
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core import COMPONENT_LEARNER, COMPONENT_RL_MODULE, DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.utils.checkpoints import Checkpointable
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger
from ray.rllib.utils.spaces import graph_space_utils
from ray.rllib.utils.spaces.ragged import RaggedBatch
from torch.nn import functional as F

from correction_actor_joint import actor_cases
from correction_learner_joint import recipe, sample_episode
from correction_sampling_joint import UnpicklableFilter
from loomml.env.correction import ACTION_SPACE, CLOCK, OBSERVATION_SPACE, QUALITY_TARGET_PRESENT
from loomml.rllib.correction.connectors import ACTING_WEIGHTS, EpisodeShortageError
from loomml.rllib.correction.diagnostics import STALE_EPISODES
from loomml.rllib.correction.gradient_channels import OUTCOME_CHANNELS
from loomml.rllib.correction import memory
from loomml.rllib.correction.connectors import CorrectionTrainingInputError, balanced_shards
from loomml.rllib.correction.memory import HostMemoryBudget, LearnerMemoryError
from loomml.rllib.correction.observation_deltas import ColumnDelta, encode_episode_observations
from loomml.rllib.correction.learner import (
    PPO_LOSS_WEIGHTING,
    CorrectionPPOTorchLearner,
)
from loomml.rllib.correction.outcome_targets import OUTCOME_TARGETS, OutcomeChannel


_SPACES = {DEFAULT_MODULE_ID: (OBSERVATION_SPACE, ACTION_SPACE)}


def _without_padding(batch):
    indices = batch[Columns.LOSS_MASK].nonzero().flatten()
    rows = indices.tolist()
    if not rows:
        return None
    return graph_space_utils.map_structure(
        lambda column: column[rows] if isinstance(column, RaggedBatch) else column[indices],
        batch,
    )


def _join_columns(*columns):
    if isinstance(columns[0], RaggedBatch):
        return RaggedBatch(row for column in columns for row in column)
    return torch.cat(columns)


def _reference_gradients(learner, module_id, batch, *, count_weight=1, quality_weight=1):
    module = learner.module[module_id].unwrapped()
    parameters = tuple(module.parameters())
    encoder = tuple(module.actor.core.encoder.parameters())
    fwd_out = module.forward_train(batch)
    ppo = PPOTorchLearner.compute_loss_for_module(
        learner, module_id=module_id, config=learner.config, batch=batch, fwd_out=fwd_out
    )
    ppo = ppo * count_weight
    gradients = dict(zip(
        parameters, torch.autograd.grad(ppo, parameters, allow_unused=True, retain_graph=True),
        strict=True,
    ))
    pooled = fwd_out[Columns.EMBEDDINGS]
    observations = batch[Columns.OBS]
    leaf, predictions = module.outcomes(pooled, observations["global"], observations[CLOCK])
    targets = batch[OUTCOME_TARGETS]
    raw_channels = {}
    outcome_losses = []
    for channel in OUTCOME_CHANNELS:
        name = channel.value
        prediction, target = predictions[name], targets[name]
        if channel is OutcomeChannel.QUALITY:
            present = targets[QUALITY_TARGET_PRESENT]
            if not present.any():
                continue
            loss = F.mse_loss(prediction[present], target[present])
        else:
            loss = F.mse_loss(prediction[:, 0], target[:, 0])
            loss = loss + F.binary_cross_entropy_with_logits(prediction[:, 1], target[:, 1])
        loss = loss * (quality_weight if channel is OutcomeChannel.QUALITY else count_weight)
        head = tuple(module.outcomes.heads[name].parameters())
        seed, *head_gradients = torch.autograd.grad(loss, (leaf, *head))
        gradients.update(zip(head, head_gradients, strict=True))
        raw_channels[channel] = torch.autograd.grad(
            pooled, encoder, seed, allow_unused=True, retain_graph=True
        )
        outcome_losses.append(loss.detach())
    return ppo.detach(), sum(outcome_losses), gradients, raw_channels


def _mean_gradient(gradients, rank_count):
    present = [gradient for gradient in gradients if gradient is not None]
    return sum(present) / rank_count if present else None


def _unpadded_shard_gradients(learner, module_id, shards):
    # Keep the rank partition for the reference used after projection. The
    # projector's sign certificate can distinguish float32 roundoff near a
    # tangent when a concatenated batch changes the summation order.
    populated = [shard for shard in shards if shard is not None]
    row_counts = [shard[Columns.LOSS_MASK].numel() for shard in populated]
    quality_counts = [int(shard[OUTCOME_TARGETS][QUALITY_TARGET_PRESENT].sum())
                      for shard in populated]
    rank_count = len(shards)
    results = [
        _reference_gradients(
            learner, module_id, shard,
            count_weight=rank_count * rows / sum(row_counts),
            quality_weight=rank_count * quality / max(sum(quality_counts), 1),
        )
        for shard, rows, quality in zip(populated, row_counts, quality_counts, strict=True)
    ]
    gradients = {
        param: _mean_gradient((result[2][param] for result in results), rank_count)
        for param in results[0][2]
    }
    encoder = tuple(learner.module[module_id].unwrapped().actor.core.encoder.parameters())
    channels = {}
    for channel in OUTCOME_CHANNELS:
        present = [result[3][channel] for result in results if channel in result[3]]
        channels[channel] = {
            param: gradient
            for param, values in zip(encoder, zip(*present, strict=True), strict=True)
            if (gradient := _mean_gradient(values, rank_count)) is not None
        } if present else {}
    return gradients, channels


def _mean_across_ranks(loss):
    average = loss.detach().clone()
    torch.distributed.all_reduce(average)
    return average / torch.distributed.get_world_size()


def _check_gradient(actual, expected, parameter):
    torch.testing.assert_close(
        actual if actual is not None else torch.zeros_like(parameter),
        expected if expected is not None else torch.zeros_like(parameter),
        rtol=4e-5, atol=2e-6,
    )


class _LearnerAudit:
    """Observe the shipped learner methods on the remote instance."""

    def __init__(self, learner):
        self.learner = learner
        local_config = learner.config.copy().learners(num_learners=0)
        self.reference = local_config.build_learner(spaces=_SPACES)
        self.compute_loss = learner.compute_loss_for_module
        self.postprocess = learner.postprocess_gradients_for_module
        self.weighted_ppo = learner.config.learner_config_dict[PPO_LOSS_WEIGHTING]
        self.visits = []
        self.quality_rows = []
        self.checked = 0
        learner.compute_loss_for_module = self.compute_and_compare
        learner.postprocess_gradients_for_module = self.compare_gradients
        learner.config.learner_config_dict[PPO_LOSS_WEIGHTING] = self.compare_ppo

    def compare_ppo(self, learner, upstream, **kwargs):
        result = self.weighted_ppo(learner, upstream, **kwargs)
        torch.testing.assert_close(_mean_across_ranks(result), self.ppo, rtol=2e-6, atol=2e-6)
        return result

    def compute_and_compare(self, *, module_id, config, batch, fwd_out):
        mask = batch[Columns.LOSS_MASK]
        self.visits.append(batch[Columns.OBS]["global"][mask, :2].tolist())
        self.quality_rows.append((mask & batch[OUTCOME_TARGETS][QUALITY_TARGET_PRESENT]).sum().item())
        ranks = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(ranks, _without_padding(batch))
        self.shards = ranks
        unpadded = graph_space_utils.map_structure(_join_columns, *(rank for rank in ranks if rank))

        actual = self.learner.module[module_id].unwrapped()
        reference = self.reference.module[module_id].unwrapped()
        reference.load_state_dict(actual.state_dict())
        self.reference.curr_kl_coeffs_per_module[module_id].copy_(
            self.learner.curr_kl_coeffs_per_module[module_id]
        )
        self.ppo, outcome, self.gradients, self.channels = _reference_gradients(
            self.reference, module_id, unpadded
        )
        loss = self.compute_loss(module_id=module_id, config=config, batch=batch, fwd_out=fwd_out)
        torch.testing.assert_close(_mean_across_ranks(loss), self.ppo + outcome, rtol=2e-6, atol=2e-6)
        return loss

    def compare_gradients(self, *, module_id, config, module_gradients_dict):
        actual = self.learner.module[module_id].unwrapped()
        reference = self.reference.module[module_id].unwrapped()
        channels, active = self.learner._outcome_gradients[module_id]
        assert active == self.channels.keys()
        for parameter, oracle in zip(actual.parameters(), reference.parameters(), strict=True):
            _check_gradient(module_gradients_dict.get(parameter), self.gradients[oracle], parameter)
        encoder = tuple(actual.actor.core.encoder.parameters())
        # The channels are the ranks' sums; postprocessing averages them.
        world_size = torch.distributed.get_world_size()
        channels = {
            channel: {param: grad / world_size for param, grad in grads.items()}
            for channel, grads in channels.items()
        }
        for channel in OUTCOME_CHANNELS:
            if channel not in active:
                assert not channels[channel]
                continue
            expected = self.channels[channel]
            assert any(gradient is not None and gradient.count_nonzero() for gradient in expected)
            for parameter, gradient in zip(encoder, expected, strict=True):
                _check_gradient(channels[channel].get(parameter), gradient, parameter)
        self.checked += 1
        raw_reference, reference_channels = _unpadded_shard_gradients(
            self.reference, module_id, self.shards
        )
        self.reference._outcome_gradients[module_id] = (reference_channels, active)
        expected = self.reference.postprocess_gradients_for_module(
            module_id=module_id, config=self.reference.config,
            module_gradients_dict={
                param: gradient for param, gradient in raw_reference.items() if gradient is not None
            },
        )
        applied = self.postprocess(
            module_id=module_id, config=config, module_gradients_dict=module_gradients_dict
        )
        for parameter, oracle in zip(actual.parameters(), reference.parameters(), strict=True):
            _check_gradient(applied.get(parameter), expected.get(oracle), parameter)
        return applied


def _install_audit(learner):
    assert isinstance(learner, CorrectionPPOTorchLearner)
    assert torch.distributed.get_backend() == "gloo"
    module = learner.module[DEFAULT_MODULE_ID].unwrapped()
    with torch.no_grad():
        # A fresh zero-weight readout would make the first encoder gradient
        # trivially zero even if its reduction used the wrong denominator.
        for head in module.outcomes.heads.values():
            weight = head.readout.weight
            weight.copy_(torch.linspace(-0.1, 0.1, weight.numel()).reshape_as(weight))
    learner.reference_audit = _LearnerAudit(learner)


def _receipt(learner):
    audit = learner.reference_audit
    return audit.visits, audit.quality_rows, audit.checked


def check_update(config):
    config.validate()
    assert config.learner_class is CorrectionPPOTorchLearner
    group = config.build_learner_group(spaces=_SPACES)
    try:
        installed = [result.get() for result in group.foreach_learner(_install_audit)]
        assert len(installed) == 2
        module = config.get_rl_module_spec(spaces=_SPACES).build()
        module.set_state(group.get_weights()[DEFAULT_MODULE_ID])
        episodes, whole_bytes = [], {}
        for index, (obs, rewards, quality) in enumerate(zip(
            actor_cases(), ([0.2, -0.6, 1.5], [0.8, -0.2]), (None, 0.75), strict=True
        )):
            episode = sample_episode(module, obs, rewards, quality, episode_index=index)
            # Each observation's size as the environment emitted it, whole.
            whole_bytes[id(episode)] = [
                sum(np.asarray(leaf).nbytes for leaf in tree.flatten(episode.get_observations(t)))
                for t in range(len(episode.observations))
            ]
            # Train on episodes in the form the env runners store.
            encode_episode_observations(episode)
            episodes.append(episode)

        assert any(
            isinstance(row, ColumnDelta)
            for episode in episodes for row in episode.observations.data["node_overuse"]
        )

        # The host budget holds the stored batch's copies and one rebuilt pass
        # per learner. One byte less is refused before any shard is built, so
        # neither learner computes anything; the exact budget trains.
        shards = balanced_shards(episodes, 2)
        driver = memory.resident_observation_bytes(episodes)
        stored = driver + 2 * sum(map(memory.serialized_observation_bytes, shards))
        # A CPU learner's pass holds one minibatch of observations rebuilt whole.
        rebuilt = sum(
            sum(sorted(
                (size for episode in shard for size in whole_bytes[id(episode)]), reverse=True
            )[:config.minibatch_size])
            for shard in shards
        )
        assert rebuilt > 0

        @contextmanager
        def host_budget(limit):
            available = SimpleNamespace(available=limit - driver)
            with (
                patch("loomml.rllib.correction.connectors.LEARNER_HOST_MEMORY",
                      HostMemoryBudget(held_fraction=1.0)),
                patch.object(memory, "psutil", SimpleNamespace(virtual_memory=lambda: available)),
            ):
                yield

        with host_budget(stored + rebuilt - 1):
            try:
                group.update(episodes=episodes, num_epochs=2, shuffle_batch_per_epoch=False)
            except LearnerMemoryError as error:
                assert "host memory budget" in str(error), error
            else:
                raise AssertionError("the host memory budget did not refuse the batch")
        assert all(not visits for visits, _, _ in
                   (result.get() for result in group.foreach_learner(_receipt)))

        # A runner that Ray restarted after the weight sync acts with its
        # constructor weights. Its episodes never reach GAE. Fewer current
        # episodes than learners is one shortage, whether dropping stale
        # episodes leaves them or the sampled batch was already short.
        restarted = config.get_rl_module_spec(spaces=_SPACES).build()
        stale = sample_episode(restarted, actor_cases()[0], [0.4, 0.1], 0.5, episode_index=2)
        assert stale.custom_data[ACTING_WEIGHTS] != episodes[0].custom_data[ACTING_WEIGHTS]
        group.metrics = MetricsLogger()
        for short, accepted in (([episodes[0], stale], "1 of 2"), ([stale], "0 of 1")):
            try:
                group.update(episodes=short, num_epochs=2, shuffle_batch_per_epoch=False)
            except EpisodeShortageError as error:
                assert f"{accepted} sampled episodes" in str(error), error
            else:
                raise AssertionError("the learner group trained without one current episode per learner")
        assert all(not visits for visits, _, _ in
                   (result.get() for result in group.foreach_learner(_receipt)))
        # Episodes are current by the content of the weights that acted them,
        # so a change to the learners' critic through any install, here
        # RLlib's `set_weights`, which keeps the weights sequence number,
        # leaves them stale until the same weights return.
        weights = group.get_weights()
        changed = {name: value + 1 if name.startswith("critic.") else value
                   for name, value in weights[DEFAULT_MODULE_ID].items()}
        group.set_weights({DEFAULT_MODULE_ID: changed})
        try:
            group.update(episodes=episodes, num_epochs=2, shuffle_batch_per_epoch=False)
        except EpisodeShortageError as error:
            assert "0 of 2 sampled episodes" in str(error), error
        else:
            raise AssertionError("the learner group trained episodes acted with other weights")
        group.set_weights(weights)
        with host_budget(stored + rebuilt):
            group.update(episodes=episodes + [stale], num_epochs=2, shuffle_batch_per_epoch=False)
        assert group.metrics.peek(STALE_EPISODES) == 5
        receipts = [result.get() for result in group.foreach_learner(_receipt)]
        assert sorted([len(rows) for rows in visits] for visits, _, _ in receipts) == [
            [2, 0, 2, 0], [2, 1, 2, 1],
        ]
        assert sorted(quality for _, quality, _ in receipts) == [[0, 0, 0, 0], [2, 0, 2, 0]]
        assert all(checked == 4 for _, _, checked in receipts)
        for start in (0, 2):
            assert Counter(
                tuple(row) for visits, _, _ in receipts for mini in visits[start:start + 2] for row in mini
            ) == {(index, t): 1 for index, episode in enumerate(episodes) for t in range(len(episode))}
        print("Two CPU ranks matched unpadded losses and gradients across both epochs", flush=True)
        return episodes
    finally:
        group.shutdown()


def _install_filter(learner):
    learner.config.multi_agent(policies_to_train=UnpicklableFilter())


def _refused_module_changes(owner, module_id):
    """Adding a module and removing the trained one, each refused."""
    refusals = []
    for change in (
        lambda: owner.add_module(module_id=f"{module_id}_added", module_spec=None),
        lambda: owner.remove_module(module_id),
    ):
        try:
            change()
        except CorrectionTrainingInputError as error:
            refusals.append(str(error))
    return len(refusals) == 2 and all("adding or removing modules" in refusal for refusal in refusals)


def _without_filter(learner):
    """The learner's state and constructor arguments omit its installed filter,
    and a module change is refused before it changes the learner."""
    _, kwargs = learner.get_ctor_args_and_kwargs()
    return (
        learner.config.policies_to_train is not None,
        "should_module_be_updated" not in learner.get_state(),
        kwargs["config"].policies_to_train is None,
        _refused_module_changes(learner, DEFAULT_MODULE_ID),
        set(learner.module.keys()) == {DEFAULT_MODULE_ID},
    )


def _saved_policies_to_train(checkpoint):
    """policies_to_train in each constructor config a checkpoint saved."""
    saved = []
    for path in sorted(checkpoint.rglob(Checkpointable.CLASS_AND_CTOR_ARGS_FILE_NAME)):
        _, kwargs = pickle.loads(path.read_bytes())["ctor_args_and_kwargs"]
        if "config" in kwargs:
            saved.append(kwargs["config"].policies_to_train)
    return saved


def _direct_updates(episodes):
    """On one learner, called directly: an update with another minibatch size
    is refused before its weights change, and an update with an installed
    filter trains without consulting it."""

    def updates(learner):
        module = learner.module[DEFAULT_MODULE_ID].unwrapped()

        def weights():
            return {name: value.clone() for name, value in module.state_dict().items()}

        def changed(before):
            return any(not torch.equal(value, before[name]) for name, value in module.state_dict().items())

        before = weights()
        try:
            learner.update(episodes=episodes, minibatch_size=learner.config.minibatch_size + 1)
        except CorrectionTrainingInputError as error:
            refusal = str(error)
        else:
            refusal = None
        refused_unchanged = not changed(before)
        before = weights()
        learner.update(episodes=episodes)
        return refusal, refused_unchanged, changed(before)

    return updates


class _PassLifetimes:
    """Record, on one learner, rebuilt rows and device copies that outlive their pass.

    Each materialized row, and each tensor a training micro-batch's device
    copy made, is weakly referenced with its pass. When a pass starts, one of
    an earlier pass still alive is recorded. Cyclic garbage collection is
    disabled during the update, so one that a reference cycle keeps counts as
    alive.
    """

    def __init__(self):
        self.passes = 0
        self.rebuilding = set()
        self.live = []
        self.outlived = []
        self.current = None

    def start(self):
        self.live = [(owner, rebuilt) for owner, rebuilt in self.live if rebuilt() is not None]
        if self.live:
            self.outlived.append((self.passes + 1, sorted({owner for owner, _ in self.live})))
        self.passes += 1
        self.current = self.passes

    def record(self, rebuilt):
        self.rebuilding.add(self.current)
        self.live.append((self.current, weakref.ref(rebuilt)))


def _track_pass_lifetimes(learner):
    tracker = learner.pass_lifetimes = _PassLifetimes()
    materialize = ColumnDelta.materialize

    def recorded(delta):
        row = materialize(delta)
        tracker.record(row)
        return row

    def items(batch):
        for leaf in tree.flatten(batch):
            yield from leaf if isinstance(leaf, RaggedBatch) else (leaf,)

    def starting(copy):
        def start(batch, device=None):
            tracker.start()
            stored = {id(item) for item in items(batch)}
            copied = copy(batch, device)
            # On a CUDA learner every copied tensor is new; on a CPU learner
            # only the rebuilt rows are.
            for item in items(copied):
                if torch.is_tensor(item) and id(item) not in stored:
                    tracker.record(item)
            return copied
        return start

    ColumnDelta.materialize = recorded
    torch_learner.materialize_on_device = starting(torch_learner.materialize_on_device)
    # One row per part: a minibatch is several training micro-batches, so a
    # part that outlives its pass is still alive when the next one starts.
    memory.LearnerMemoryBudget.partition = lambda self, observations, rows, *args: [[row] for row in rows]
    update = learner.update

    def collected_after(*args, **kwargs):
        enabled = gc.isenabled()
        gc.disable()
        try:
            return update(*args, **kwargs)
        finally:
            if enabled:
                gc.enable()

    learner.update = collected_after


def _pass_lifetimes(learner):
    tracker = learner.pass_lifetimes
    return len(tracker.rebuilding), tracker.outlived


def check_one_pass_rebuilt(config, episodes, scratch):
    """Each learner releases a training micro-batch, its device copy, and the
    rows it rebuilt, before it builds the next."""
    # One minibatch per rank, in episode order: the longer shard's later rows
    # are consecutive micro-batches, each with rows to rebuild.
    group = config.copy(copy_frozen=False).training(minibatch_size=4).build_learner_group(
        spaces=_SPACES
    )
    try:
        # The filter stays installed through every update and weight fetch below.
        for result in group.foreach_learner(_install_filter):
            result.get()
        updates = [result.get() for result in group.foreach_learner(_direct_updates(episodes))]
        for refusal, refused_unchanged, trained in updates:
            assert refusal and "configured size" in refusal and refused_unchanged, updates
            assert trained, updates
        weights = group.get_state(
            components=f"{COMPONENT_LEARNER}/{COMPONENT_RL_MODULE}/{DEFAULT_MODULE_ID}", inference_only=True,
        )[COMPONENT_LEARNER][COMPONENT_RL_MODULE][DEFAULT_MODULE_ID]
        assert weights
        omitted = [result.get() for result in group.foreach_learner(_without_filter)]
        assert omitted and all(all(receipt) for receipt in omitted), omitted
        print("Each learner refused another minibatch size and ignored an installed filter", flush=True)
        for result in group.foreach_learner(_track_pass_lifetimes):
            result.get()
        # The direct updates moved the learners' weights, so the tracked pass
        # trains copies stamped as acted with the weights they now hold.
        current = group.weights_digest()
        tracked = deepcopy(episodes)
        for episode in tracked:
            episode.custom_data[ACTING_WEIGHTS] = current
        group.update(episodes=tracked, shuffle_batch_per_epoch=False)
        receipts = [result.get() for result in group.foreach_learner(_pass_lifetimes)]

        # A checkpoint saved with a filter on the group and on its learners
        # carries none, and the group refuses a module change.
        assert _refused_module_changes(group, DEFAULT_MODULE_ID)
        group.config.multi_agent(policies_to_train=UnpicklableFilter())
        try:
            checkpoint = Path(group.save_to_path(scratch / "learner-group-checkpoint"))
        finally:
            group.config.multi_agent(policies_to_train=None)
        saved = _saved_policies_to_train(checkpoint)
        assert len(saved) == 2 and saved == [None, None], saved
        print("A checkpoint saved with filters installed carries none", flush=True)
    finally:
        group.shutdown()
    for _, outlived in receipts:
        assert not outlived, outlived
    assert any(rebuilding >= 2 for rebuilding, _ in receipts), receipts
    print("Each learner held the rebuilt rows and device copies of one pass at a time", flush=True)


_INJECTED = "injected on rank 0"


def _inject(learner, *, where):
    """Fail rank 0 at one rank-local step of the correction update."""
    import loomml.rllib.correction.learner as learner_module

    if torch.distributed.get_rank() == 0:
        def oom(*args, **kwargs):
            raise torch.OutOfMemoryError(_INJECTED)

        if where == "training":
            learner.module[DEFAULT_MODULE_ID].unwrapped().compute_values = oom
        elif where == "channels":
            learner_module.flatten_channels = oom
        else:
            def refuse(*args, **kwargs):
                raise LearnerMemoryError(_INJECTED)

            learner_module.LEARNER_MEMORY = SimpleNamespace(admit=refuse)
    return os.getpid()


def check_failures_end_the_learner_group(config, episodes):
    """A failure in one rank's training pass, outcome-channel buffers, or admission
    ends the learner group: the driver raises it promptly and no learner survives."""
    expected = {
        "training": (LearnerMemoryError, "a training pass over"),
        "channels": (torch.OutOfMemoryError, _INJECTED),
        "admission": (LearnerMemoryError, _INJECTED),
    }
    for where, (kind, message) in expected.items():
        group = config.build_learner_group(spaces=_SPACES)
        try:
            pids = [result.get() for result in group.foreach_learner(_inject, where=where)]
            started = time.monotonic()
            try:
                group.update(episodes=episodes)
            except kind as error:
                assert message in str(error), error
            else:
                raise AssertionError(f"{where}: the update did not fail")
            assert time.monotonic() - started < 120
            deadline = time.monotonic() + 60
            while any(psutil.pid_exists(pid) for pid in pids) and time.monotonic() < deadline:
                time.sleep(0.5)
            assert not any(psutil.pid_exists(pid) for pid in pids), pids
        finally:
            group.shutdown()
    print("A failure on one rank ended the learner group", flush=True)


def main(fixture, scratch):
    config = (
        recipe(fixture, scratch / "distributed-corpus")
        .env_runners(rollout_fragment_length=4)
        .learners(num_learners=2, num_gpus_per_learner=0)
        .training(train_batch_size_per_learner=4, minibatch_size=2)
        .debugging(seed=30)
    )
    fd = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY)
    try:
        ray.init(
            address="local", num_cpus=2, num_gpus=0, object_store_memory=100 * 1024 * 1024,
            include_dashboard=False, _temp_dir=f"/proc/{os.getpid()}/fd/{fd}/ray",
        )
        episodes = check_update(config)
        check_one_pass_rebuilt(config, episodes, scratch)
        check_failures_end_the_learner_group(config, episodes)
    finally:
        ray.shutdown()
        os.close(fd)
