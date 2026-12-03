"""Compare the shipped two-rank correction update with unpadded PPO."""

from collections import Counter
import os
import time
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

if __name__ == "__main__":
    sys.path[:0] = [str(Path(sys.argv[1]).resolve()), str(Path(__file__).resolve().parent)]
    os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:2])
    from correction_training_joint import main

    main(*(Path(arg).resolve(strict=True) for arg in sys.argv[2:]))
    raise SystemExit(0)

import psutil
import ray
import torch
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core import COMPONENT_LEARNER, COMPONENT_RL_MODULE, DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger
from ray.rllib.utils.spaces import graph_space_utils
from ray.rllib.utils.spaces.ragged import RaggedBatch
from torch.nn import functional as F

from correction_actor_joint import actor_cases
from correction_learner_joint import recipe, sample_episode
from loomml.env.correction import ACTION_SPACE, OBSERVATION_SPACE, QUALITY_TARGET_PRESENT
from loomml.rllib.correction.connectors import EpisodeShortageError, WeightsSequenceError
from loomml.rllib.correction.diagnostics import STALE_EPISODES
from loomml.rllib.correction.gradient_channels import OUTCOME_CHANNELS
from loomml.rllib.correction.memory import HostMemoryBudget, LearnerMemoryError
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
    leaf, predictions = module.outcomes(pooled)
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
            weight = head[-1].weight
            weight.copy_(torch.linspace(-0.1, 0.1, weight.numel()).reshape_as(weight))
    learner.reference_audit = _LearnerAudit(learner)


def _receipt(learner):
    audit = learner.reference_audit
    return audit.visits, audit.quality_rows, audit.checked


def check_update(config, scratch):
    config.validate()
    assert config.learner_class is CorrectionPPOTorchLearner
    group = config.build_learner_group(spaces=_SPACES)
    try:
        installed = [result.get() for result in group.foreach_learner(_install_audit)]
        assert len(installed) == 2
        module = config.get_rl_module_spec(spaces=_SPACES).build()
        module.set_state(group.get_weights()[DEFAULT_MODULE_ID])
        episodes = []
        for index, (obs, rewards, quality) in enumerate(zip(
            actor_cases(), ([0.2, -0.6, 1.5], [0.8, -0.2]), (None, 0.75), strict=True
        )):
            episodes.append(sample_episode(module, obs, rewards, quality, episode_index=index))

        # A batch above the host memory budget is refused before any shard is
        # built, so neither learner computes anything.
        with patch("loomml.rllib.correction.connectors.LEARNER_HOST_MEMORY",
                   HostMemoryBudget(held_fraction=1e-9)):
            try:
                group.update(episodes=episodes, num_epochs=2, shuffle_batch_per_epoch=False)
            except LearnerMemoryError as error:
                assert "host memory budget" in str(error), error
            else:
                raise AssertionError("the host memory budget did not refuse the batch")
        assert all(not visits for visits, _, _ in
                   (result.get() for result in group.foreach_learner(_receipt)))

        # A runner that Ray restarted after the weight sync acts with its
        # constructor weights, sequence 0. Its episodes never reach GAE. Fewer
        # current episodes than learners is one shortage, whether dropping
        # stale episodes leaves them or the sampled batch was already short.
        stale = sample_episode(module, actor_cases()[0], [0.4, 0.1], 0.5, episode_index=2,
                               weights_seq_no=0)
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
        # `set_weights` sends a module without a sequence number, which would
        # let these episodes train weights other than those that acted them.
        # The group refuses it before any learner sees it, so they live on.
        try:
            group.set_weights(group.get_weights())
        except WeightsSequenceError:
            pass
        else:
            raise AssertionError("the learner group installed weights without a new number")
        # RLlib's checkpoint restore installs each learner's module before its
        # state, and `load_module_state` restores only the module. The group
        # refuses both before any learner reads the checkpoint.
        saved = Path(group.save_to_path(scratch / "learner_group"))
        for restore in (
            lambda: group.restore_from_path(saved),
            lambda: group.load_module_state(
                multi_rl_module_ckpt_dir=str(saved / COMPONENT_LEARNER / COMPONENT_RL_MODULE)
            ),
        ):
            try:
                restore()
            except WeightsSequenceError:
                pass
            else:
                raise AssertionError("the learner group restored weights without a new number")
        group.update(episodes=episodes + [stale], num_epochs=2, shuffle_batch_per_epoch=False)
        assert group.metrics.peek(STALE_EPISODES) == 3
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
        .learners(num_learners=2, num_cpus_per_learner=1, num_gpus_per_learner=0)
        .training(train_batch_size_per_learner=4, minibatch_size=2)
        .debugging(seed=30)
    )
    fd = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY)
    try:
        ray.init(
            address="local", num_cpus=2, num_gpus=0, object_store_memory=100 * 1024 * 1024,
            include_dashboard=False, _temp_dir=f"/proc/{os.getpid()}/fd/{fd}/ray",
        )
        episodes = check_update(config, scratch)
        check_failures_end_the_learner_group(config, episodes)
    finally:
        ray.shutdown()
        os.close(fd)
