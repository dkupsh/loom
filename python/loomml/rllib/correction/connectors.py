"""Correction's learner-side episode and batch boundary."""

from math import ceil

import numpy as np
import torch
from ray.rllib.algorithms.ppo.ppo_learner import LEARNER_RESULTS_KL_KEY
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core import DEFAULT_AGENT_ID
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner_group import LearnerGroup
from ray.rllib.core.learner.training_data import TrainingData
from ray.rllib.policy.sample_batch import MultiAgentBatch, SampleBatch
from ray.rllib.utils.metrics import NUM_AGENT_STEPS_TRAINED, NUM_AGENT_STEPS_TRAINED_LIFETIME
from ray.rllib.utils.spaces import graph_space_utils
from ray.rllib.utils.spaces.ragged import RaggedBatch

from .sampling import require_sampling_source


def require_complete_episodes(episodes):
    for episode in episodes:
        if (
            not episode.is_terminated
            or episode.is_truncated
            or episode.t_started != 0
            or len(episode) == 0
        ):
            raise ValueError("correction training requires complete, terminated episodes")


class WholeEpisodeLossMask(ConnectorV2):
    """Mark each real transition for RLlib's GAE and PPO connectors."""

    def __call__(self, *, batch, episodes, **kwargs):
        require_complete_episodes(episodes)
        for episode in episodes:
            self.add_n_batch_items(
                batch, Columns.LOSS_MASK, [True] * len(episode), len(episode), episode
            )
        return batch


class PadPPOEpoch(ConnectorV2):
    """Give RLlib's cyclic iterator equally sized, aligned epochs."""

    def __init__(self, *, minibatch_size, **kwargs):
        super().__init__(**kwargs)
        self.minibatch_size = minibatch_size

    def __call__(self, *, batch, **kwargs):
        if not self.minibatch_size:
            return batch

        # One trainable module per rank. Pad after GAE and any outcome
        # connectors so synthetic rows never enter trajectory computations.
        module_id, = batch
        data = batch[module_id]
        mask = data[Columns.LOSS_MASK]
        row_count = mask.numel()
        max_rows = mask.new_tensor(row_count, dtype=torch.int64)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(max_rows, op=torch.distributed.ReduceOp.MAX)
        padding = ceil(max_rows.item() / self.minibatch_size) * self.minibatch_size - row_count
        if padding == 0:
            return batch

        def repeat_row(column):
            if isinstance(column, RaggedBatch):
                return column + RaggedBatch([column[0]] * padding)
            if column is None:
                return None
            return torch.cat((column, column[:1].expand((padding,) + column.shape[1:])))

        data = graph_space_utils.map_structure(repeat_row, data)
        data[Columns.LOSS_MASK][row_count:] = False
        batch[module_id] = data
        return batch


class WholeEpisodePPOTorchLearner(PPOTorchLearner):
    """Keep padding out of PPO and reduce losses by valid rows across ranks."""

    def __init__(self, *, config, **kwargs):
        require_sampling_source(config)
        super().__init__(config=config, **kwargs)

    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        valid_rows = batch[Columns.LOSS_MASK].sum()
        has_rows = bool(valid_rows)
        if not has_rows:
            # RLlib's masked mean needs a nonzero denominator. Run one
            # placeholder through the loss graph so every rank participates
            # in DDP, then give that rank zero weight.
            mask = batch[Columns.LOSS_MASK].clone()
            mask[0] = True
            batch = {**batch, Columns.LOSS_MASK: mask}
        loss = super().compute_loss_for_module(
            module_id=module_id, config=config, batch=batch, fwd_out=fwd_out
        )
        if not torch.distributed.is_initialized():
            return loss

        with torch.no_grad():
            kl_key = (module_id, LEARNER_RESULTS_KL_KEY)
            totals = loss.new_zeros(2)
            totals[0] = valid_rows
            if config.use_kl_loss and has_rows:
                totals[1] = self.metrics.peek(kl_key) * valid_rows
            torch.distributed.all_reduce(totals)
            if config.use_kl_loss:
                self.metrics.log_value(kl_key, totals[1] / totals[0], window=1)
        # DDP averages gradients across ranks. Undo that division and take
        # the mean over valid transitions instead.
        return loss * (torch.distributed.get_world_size() * valid_rows / totals[0])

    @staticmethod
    def _trained_metric_batch(batch):
        # RLlib's metric hooks read only batch sizes. Preserve its counters
        # without copying or slicing any of the graph data.
        sizes = {
            mid: data[Columns.LOSS_MASK].count_nonzero().item()
            for mid, data in batch.policy_batches.items()
        }
        return MultiAgentBatch(
            {
                mid: SampleBatch({Columns.LOSS_MASK: np.ones(size, dtype=bool)})
                for mid, size in sizes.items()
            },
            env_steps=sum(sizes.values()),
        )

    def _log_metrics(self, batch):
        trained = self._trained_metric_batch(batch)
        if trained.env_steps():
            super()._log_metrics(trained)

    def _log_steps_trained_metrics(self, batch):
        trained = self._trained_metric_batch(batch)
        super()._log_steps_trained_metrics(trained)
        self.metrics.log_value(
            (NUM_AGENT_STEPS_TRAINED, DEFAULT_AGENT_ID), trained.env_steps(), reduce="sum"
        )
        self.metrics.log_value(
            (NUM_AGENT_STEPS_TRAINED_LIFETIME, DEFAULT_AGENT_ID),
            trained.env_steps(),
            reduce="lifetime_sum",
        )


class _WholeEpisodeTrainingData(TrainingData):
    def shard(self, num_shards, **kwargs):
        if len(self.episodes) < num_shards:
            raise ValueError("correction PPO needs at least one episode per learner")

        # RLlib's default sharder slices episodes at exact transition counts.
        # Balance the row counts while keeping each trajectory on one learner.
        shards = [[] for _ in range(num_shards)]
        lengths = [0] * num_shards
        for episode in sorted(self.episodes, key=len, reverse=True):
            index = lengths.index(min(lengths))
            shards[index].append(episode)
            lengths[index] += len(episode)

        return [(TrainingData(episodes=shard), {}) for shard in shards]


class WholeEpisodeLearnerGroup(LearnerGroup):
    """Send intact correction trajectories through RLlib's learner pipeline."""

    def __init__(self, *, config, **kwargs):
        # The base destructor also runs if validation refuses construction.
        self._is_shut_down = True
        require_sampling_source(config)
        self.check_cursor_available = None
        super().__init__(config=config, **kwargs)

    def update(self, *, episodes=None, minibatch_size=None, **kwargs):
        if episodes is None:
            raise ValueError("correction PPO updates require sampled episodes")
        if minibatch_size is not None and minibatch_size != self.config.minibatch_size:
            raise ValueError("correction PPO minibatches must use the configured size")
        if self.check_cursor_available is not None:
            self.check_cursor_available()
        require_complete_episodes(episodes)
        return super().update(
            training_data=_WholeEpisodeTrainingData(episodes=episodes),
            minibatch_size=self.config.minibatch_size,
            **kwargs,
        )
