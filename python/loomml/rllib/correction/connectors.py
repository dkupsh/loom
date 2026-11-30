"""Correction's learner-side episode and batch boundary."""

from math import ceil

import torch
from ray.rllib.algorithms.ppo.ppo_learner import LEARNER_RESULTS_KL_KEY
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner_group import LearnerGroup
from ray.rllib.core.learner.training_data import TrainingData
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


def whole_episode_ppo_loss(learner, upstream, *, module_id, config, batch, fwd_out):
    """Weight RLlib's PPO loss by each rank's number of real transitions."""
    valid_rows = batch[Columns.LOSS_MASK].sum()
    has_rows = bool(valid_rows)
    if not has_rows:
        # Keep the PPO graph alive for DDP on a rank that has only padding.
        mask = batch[Columns.LOSS_MASK].clone()
        mask[0] = True
        batch = {**batch, Columns.LOSS_MASK: mask}
    loss = upstream(module_id=module_id, config=config, batch=batch, fwd_out=fwd_out)
    if not learner.distributed:
        return loss if has_rows else loss * 0

    with torch.no_grad():
        kl_key = (module_id, LEARNER_RESULTS_KL_KEY)
        totals = loss.new_zeros(2)
        totals[0] = valid_rows
        if config.use_kl_loss and has_rows:
            totals[1] = learner.metrics.peek(kl_key) * valid_rows
        torch.distributed.all_reduce(totals)
        denominator = totals[0].clamp_min(1)
        if config.use_kl_loss:
            learner.metrics.log_value(kl_key, totals[1] / denominator, window=1)
    return loss * (torch.distributed.get_world_size() * valid_rows / denominator)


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
        self.observe_episodes = None
        super().__init__(config=config, **kwargs)

    def update(self, *, episodes=None, minibatch_size=None, **kwargs):
        if episodes is None:
            raise ValueError("correction PPO updates require sampled episodes")
        if minibatch_size is not None and minibatch_size != self.config.minibatch_size:
            raise ValueError("correction PPO minibatches must use the configured size")
        if self.check_cursor_available is not None:
            self.check_cursor_available()
        require_complete_episodes(episodes)
        result = super().update(
            training_data=_WholeEpisodeTrainingData(episodes=episodes),
            minibatch_size=self.config.minibatch_size,
            **kwargs,
        )
        if self.observe_episodes is not None:
            self.observe_episodes(episodes)
        return result
